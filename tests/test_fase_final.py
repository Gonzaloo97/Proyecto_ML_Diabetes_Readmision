"""Tests del paso 0 de la fase final (pre-registro, escenarios y script de E1/E2).

Solo usan datos SINTÉTICOS: no entrenan con los datos del proyecto ni leen el test.
"""
import hashlib
import importlib.util
import json
import os

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import fbeta_score

from diabetes_readmision import configuraciones as CF
from diabetes_readmision import modeling as M
from diabetes_readmision import variables as V

pytest.importorskip("catboost")
pytest.importorskip("interpret")

RAIZ = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))


def _cargar(nombre, ruta):
    spec = importlib.util.spec_from_file_location(nombre, os.path.join(RAIZ, ruta))
    modulo = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(modulo)
    return modulo


EXP = _cargar("experimento_fase_final", "experiments/7_fase_final/experimento.py")
C = EXP.C


def _datos(n=400, semilla=0):
    """Encuentros sintéticos con todas las columnas del compacto."""
    rng = np.random.default_rng(semilla)
    df = pd.DataFrame({c: rng.integers(0, 4, n) for c in V.RECUENTOS_ASIMETRICOS + V.NUMERICAS})
    df["age"] = rng.choice(V.ORDEN_EDAD, n)
    for c in V.CATEGORICAS:
        df[c] = rng.choice(["a", "b", "c"], n)
    y = (rng.random(n) < 0.2 + 0.1 * df["number_inpatient"]).astype(int).to_numpy()
    return df, y


# --- Escenarios y pre-registro -------------------------------------------------

def test_escenarios_son_subconjuntos_del_compacto_en_su_orden():
    tamanos = {nombre: len(columnas) for nombre, columnas in V.ESCENARIOS.items()}
    assert tamanos == {"al_alta": 24, "sin_historial": 20, "al_ingreso": 11}
    for columnas in V.ESCENARIOS.values():
        assert columnas == [c for c in V.COMPACTO if c in columnas]        # mismo orden
    assert set(V.ESCENARIOS["al_ingreso"]) == set(V.AL_INGRESO)
    assert not set(V.ESCENARIOS["sin_historial"]) & set(V.BLOQUES["historial"])


def test_reglas_solo_donde_estan_sus_variables():
    for escenario, reglas in C.REGLAS_POR_ESCENARIO.items():
        columnas = C.ESCENARIOS[escenario]
        assert ("number_inpatient" in reglas) == ("number_inpatient" in columnas)
        usa_lace = ["time_in_hospital", "admission_type_id", "diag_1_grupo", "number_emergency"]
        assert ("lace" in reglas) == all(c in columnas for c in usa_lace)


def test_preregistro_coincide_con_las_configuraciones_elegidas():
    with open(os.path.join(RAIZ, "results/4_ebm_catboost/mc_elegidas.json")) as f:
        elegidas = json.load(f)
    assert C.CATBOOST == elegidas["CatBoost"]["params"]
    assert C.CATBOOST["iterations"] == C.ITERACIONES_REFERENCIA == 922
    assert {k: v for k, v in C.EBM_I3.items() if k != "interactions"} == elegidas["EBM_i3"]["params"]
    assert C.EBM_I3["interactions"] == 3
    assert C.HGB == CF.HGB_OPTIMIZADO and C.LR == CF.LR_ORIGINAL
    assert C.PUNTOS_CONTROL == [50 * i for i in range(1, 19)] + [922]
    assert C.MARGEN_AP == 0.002 and C.ESCENARIO_TEST == "al_alta"
    assert C.B_BOOTSTRAP == 2000 and C.SEMILLA_MODELO_FINAL == 0


# --- E1 ------------------------------------------------------------------------

def test_regla_de_iteraciones_elige_el_menor_k_dentro_del_margen():
    ap = {k: 0.24 for k in C.PUNTOS_CONTROL}
    ap.update({50: 0.20, 100: 0.2379, 150: 0.2380})              # 150 está justo en el límite
    resumen = pd.DataFrame({"k": list(ap), "pr_auc": list(ap.values())})
    assert EXP.seleccionar_k(resumen) == 150
    solo_922 = resumen.assign(pr_auc=np.where(resumen.k == 922, 0.24, 0.20))
    assert EXP.seleccionar_k(solo_922) == 922                    # si nada más cumple, 922


def test_catboost_truncado_y_probabilidades_en_pipeline():
    """predict_proba con ntree_end=k usa los k primeros árboles; con todos
    coincide con la predicción normal del pipeline."""
    X, y = _datos()
    columnas = C.ESCENARIOS["al_alta"]
    pipeline = EXP.construir("CatBoost", columnas, 0, iteraciones=30).fit(X[columnas], y)
    completo = pipeline.predict_proba(X[columnas])[:, 1]
    np.testing.assert_array_equal(EXP.probabilidades_truncadas(pipeline, X[columnas], 30), completo)
    assert not np.array_equal(EXP.probabilidades_truncadas(pipeline, X[columnas], 10), completo)


def test_construir_usa_los_hiperparametros_fijos():
    columnas = C.ESCENARIOS["al_ingreso"]
    cb = EXP.construir("CatBoost", columnas, 3).named_steps["m"]
    assert cb.iterations == 922 and cb.depth == 7 and cb.random_seed == 3
    assert EXP.construir("CatBoost", columnas, 3, iteraciones=400).named_steps["m"].iterations == 400
    ebm = EXP.construir("EBM_i3", columnas, 3).named_steps["m"]
    assert ebm.interactions == 3 and ebm.early_stopping_rounds == 0 and list(ebm.feature_names) == columnas
    assert EXP.construir("HGB", columnas, 3).named_steps["m"].early_stopping is False


def test_escenario_reducido_entrena_solo_con_sus_columnas():
    X, y = _datos()
    columnas = C.ESCENARIOS["al_ingreso"]
    pipeline = EXP.construir("CatBoost", columnas, 0, iteraciones=5).fit(X[columnas], y)
    assert list(pipeline.named_steps["m"].modelo_.feature_names_) == columnas


# --- Métricas, umbral F2 y salidas ---------------------------------------------

def test_metricas_fold_igual_que_evaluar_fold_y_mismo_orden_de_columnas():
    X, y = _datos()
    tr, va = np.arange(300), np.arange(300, 400)
    pipeline = EXP.construir("LR", V.COMPACTO, 0)
    fila = M.evaluar_fold(pipeline, X.iloc[tr][V.COMPACTO], y[tr], X.iloc[va][V.COMPACTO], y[va])
    assert list(fila)[-3:] == ["t_fit_s", "t_pred_s", "brecha_train_val"]   # como en los CSV guardados
    p_tr = pipeline.predict_proba(X.iloc[tr][V.COMPACTO])[:, 1]
    p_va = pipeline.predict_proba(X.iloc[va][V.COMPACTO])[:, 1]
    otra = M.metricas_fold(y[tr], p_tr, y[va], p_va)
    assert {k: fila[k] for k in otra} == otra


def test_umbral_f2_desempate_determinista_menor_umbral():
    """El umbral devuelto maximiza F2 (marcando p >= umbral) y, si hay empate
    exacto, es el menor de los umbrales empatados."""
    rng = np.random.default_rng(1)
    for _ in range(20):
        y = rng.integers(0, 2, 60)
        p = rng.integers(1, 6, 60) / 6                     # pocos valores: empates probables
        f2 = {u: fbeta_score(y, (p >= u).astype(int), beta=2.0, zero_division=0.0) for u in np.unique(p)}
        mejor = max(f2.values())
        esperado = min(u for u, v in f2.items() if np.isclose(v, mejor))
        assert M.umbral_max_fbeta(y, p, beta=2.0) == pytest.approx(esperado)


def test_control_de_fugas_detecta_pacientes_del_test():
    del_test = M.pacientes_test_guardados()[:3]
    with pytest.raises(AssertionError):
        EXP.comprobar_sin_test(del_test)
    EXP.comprobar_sin_test([-1, -2])                       # pacientes inexistentes: sin error


def test_oof_separa_probabilidades_de_puntuaciones_y_su_huella_es_estable(tmp_path, monkeypatch):
    monkeypatch.setattr(EXP, "OOF", str(tmp_path))
    train = pd.DataFrame({"encounter_id": [1, 2, 3], V.GRUPO: [-1, -2, -3], V.TARGET: [0, 1, 0]})
    modelo = EXP.filas_oof(train, np.array([0, 2]), 0, 1, "al_alta", "LR", [0.1, 0.3], "p")
    regla = EXP.filas_oof(train, np.array([0, 2]), 0, 1, "al_alta", "trivial", [0.0, 0.0], "puntuacion")
    assert list(modelo.columns) == ["encounter_id", "patient_nbr", "semilla", "fold", "escenario", "modelo", "y", "p"]
    assert "puntuacion" in regla.columns and "p" not in regla.columns
    huellas = set()
    for _ in range(2):                                     # misma tabla -> mismo fichero comprimido
        ruta = EXP.guardar_oof([modelo], "al_alta", "LR")
        huellas.add(hashlib.sha256(open(ruta, "rb").read()).hexdigest())
    assert len(huellas) == 1
