"""Tests del protocolo de modelado (`diabetes_readmision.modeling` y `variables`).

Cubren lo que, si falla, invalida los resultados sin dar ningún error:
pacientes repartidos entre train y test o entre folds, el umbral elegido con
los datos equivocados, y la regla tipo LACE.
"""

import os

import numpy as np
import pandas as pd
import pytest

from diabetes_readmision import modeling as M
from diabetes_readmision import variables as V


def _dataset(n_pacientes=600, semilla=0):
    rng = np.random.default_rng(semilla)
    encuentros = rng.integers(1, 4, size=n_pacientes)
    pac = np.repeat(np.arange(n_pacientes), encuentros)
    n = len(pac)
    return pd.DataFrame({
        "encounter_id": np.arange(n),
        "patient_nbr": pac,
        "target_readm_30d": (rng.random(n) < 0.12).astype(int),
        "time_in_hospital": rng.integers(1, 15, size=n),
        "admission_type_id": rng.choice(["Emergency", "Elective", "Urgent"], size=n),
        "number_emergency": rng.integers(0, 6, size=n),
        "diag_1_grupo": rng.choice(["Circulatorio", "Diabetes", "Otros"], size=n),
        "diag_2_grupo": rng.choice(["Respiratorio", "Neoplasias", "Otros"], size=n),
        "diag_3_grupo": rng.choice(["Genitourinario", "Lesiones", "Otros"], size=n),
    })


def test_test_y_train_no_comparten_pacientes():
    df = _dataset()
    train, test = M.dividir(df, M.separar_test(df))
    assert set(train.patient_nbr).isdisjoint(test.patient_nbr)
    assert len(train) + len(test) == len(df)
    assert 0.15 < test.patient_nbr.nunique() / df.patient_nbr.nunique() < 0.25


def test_separar_test_es_reproducible():
    df = _dataset()
    assert np.array_equal(M.separar_test(df), M.separar_test(df))


def test_folds_agrupados_por_paciente_y_completos():
    df = _dataset()
    folds = list(M.folds_cv(df, semillas=(0, 1)))
    assert len(folds) == 10
    for s in (0, 1):
        vistos = []
        for _, _, tr, va in [f for f in folds if f[0] == s]:
            assert set(df.patient_nbr.iloc[tr]).isdisjoint(df.patient_nbr.iloc[va])
            vistos.extend(va)
        assert sorted(vistos) == list(range(len(df)))  # cada fila valida exactamente una vez


def test_semillas_distintas_dan_folds_distintos():
    df = _dataset()
    val_0 = [set(va) for s, _, _, va in M.folds_cv(df, semillas=(0,))]
    val_1 = [set(va) for s, _, _, va in M.folds_cv(df, semillas=(1,))]
    assert val_0 != val_1


def test_lace_adaptada_casos_conocidos():
    df = pd.DataFrame({
        "time_in_hospital": [1, 5, 14],
        "admission_type_id": ["Elective", "Emergency", "Urgent"],
        "number_emergency": [0, 2, 9],
        "diag_1_grupo": ["Otros", "Circulatorio", "Circulatorio"],
        "diag_2_grupo": ["Otros", "Diabetes", "Respiratorio"],
        "diag_3_grupo": ["Lesiones", "Diabetes", "Neoplasias"],
    })
    # L + A + C + E
    assert M.puntuacion_lace_adaptada(df).tolist() == [1 + 0 + 0 + 0, 4 + 3 + 2 + 2, 7 + 3 + 3 + 4]


def test_umbral_fbeta_y_metricas():
    y = np.array([0, 0, 0, 1, 1, 0, 1, 0])
    p = np.array([.1, .2, .3, .8, .7, .4, .35, .05])
    u = M.umbral_max_fbeta(y, p, beta=2)
    m = M.metricas_umbral(y, p, u)
    assert m["recall"] == 1.0  # con F2 el umbral óptimo aquí captura los 3 positivos
    assert m["tp"] + m["fn"] == 3 and m["tp"] + m["fp"] + m["fn"] + m["tn"] == len(y)


def test_recall_a_capacidad():
    y = np.array([1, 0, 1, 0, 0, 0, 0, 0, 0, 1])
    p = np.linspace(1, 0, 10)  # el primero es el de más riesgo
    r = M.recall_a_capacidad(y, p, 0.20)
    assert r["recall_cap"] == pytest.approx(1 / 3) and r["precision_cap"] == pytest.approx(0.5)


def test_recall_a_capacidad_no_depende_del_orden_de_las_filas_con_empates():
    # 1.000 filas con la misma puntuación: el recall al 20 % debe ser ≈ 20 %
    # aunque todos los positivos estén al principio del fichero
    y = np.r_[np.ones(100), np.zeros(900)]
    p = np.zeros(1000)
    assert M.recall_a_capacidad(y, p, 0.20)["recall_cap"] == pytest.approx(0.20, abs=0.08)


def test_agrupador_raras_aprende_solo_del_fit():
    fit = pd.DataFrame({"race": ["A"] * 95 + ["B"] * 4 + ["Desconocida"] * 1})
    nuevo = pd.DataFrame({"race": ["A", "B", "Desconocida", "C"]})
    ag = M.AgrupadorRaras(columnas=["race"], umbral=0.05).fit(fit)
    # B (4 %) es rara en el fit; C no se vio en el fit; Desconocida nunca se agrupa
    assert ag.transform(nuevo).race.tolist() == ["A", "Otras", "Desconocida", "Otras"]
    # Con otros datos de fit, B deja de ser rara: la decisión depende solo del fit
    fit2 = pd.DataFrame({"race": ["A"] * 80 + ["B"] * 20})
    assert M.AgrupadorRaras(columnas=["race"], umbral=0.05).fit(fit2).transform(nuevo).race.tolist()[1] == "B"


def test_preprocesador_ajusta_raras_dentro_del_pipeline():
    pre = M.preprocesador(["race", "gender"], lineal=True)
    X = pd.DataFrame({"race": ["A"] * 995 + ["B"] * 5, "gender": ["F", "M"] * 500})  # B = 0,5 % < 1 %
    pre.fit(X)
    assert pre.named_steps["raras"].frecuentes_["race"] == {"A", "Desconocida"}


def test_conjuntos_de_variables_coherentes():
    assert len(V.TODAS) == 49
    assert set(V.AL_INGRESO).isdisjoint(V.AL_ALTA)
    assert set(V.AL_INGRESO) | set(V.AL_ALTA) == set(V.TODAS)
    assert set(V.REDUCIDO) < set(V.TODAS)
    assert not set(V.EXCLUIDAS) & set(V.TODAS)


def test_disponibilidad_documentada_para_todas_las_predictoras_sin_farmacos():
    compacto = [c for c in V.TODAS if c not in V.BLOQUES["farmacos"]]
    assert set(V.DISPONIBILIDAD_AL_ALTA) == set(compacto)


def test_la_particion_guardada_es_la_referencia():
    """Los experimentos leen splits/test_patient_nbr.csv; el fichero existe,
    no tiene duplicados y es el que se usa por defecto."""
    pacientes = M.pacientes_test_guardados()
    assert len(pacientes) == len(set(pacientes)) > 10_000
    assert M.RUTA_SPLIT_TEST.endswith(os.path.join("splits", "test_patient_nbr.csv"))


def test_evaluar_fold_devuelve_todas_las_metricas():
    from sklearn.linear_model import LogisticRegression
    rng = np.random.default_rng(0)
    X = pd.DataFrame({"a": rng.normal(size=400), "b": rng.normal(size=400)})
    y = (X.a + rng.normal(size=400) > 1).astype(int).to_numpy()
    fila = M.evaluar_fold(LogisticRegression(), X[:300], y[:300], X[300:], y[300:])
    for clave in ["pr_auc", "roc_auc", "pr_auc_train", "recall_cap", "precision_cap", "brier",
                  "pendiente_cal", "ece", "t_fit_s", "brecha_train_val"]:
        assert clave in fila
    assert fila["brecha_train_val"] == fila["pr_auc_train"] - fila["pr_auc"]
