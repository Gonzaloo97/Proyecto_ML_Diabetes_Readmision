"""Fase final — E1 (iteraciones de CatBoost) y E2 (escenarios de información).

Protocolo: docs/protocolo_fase_final.md. Pre-registro: config_fase_final.py.
Solo usa el conjunto de DESARROLLO (partición guardada en splits/); no lee el test.

Pasos, en este orden (cada uno se detiene si falla un control):

    python experiments/7_fase_final/experimento.py iteraciones   # E1
    python experiments/7_fase_final/experimento.py comprobar_k    # E1: truncado = reentrenado
    python experiments/7_fase_final/experimento.py escenarios     # E2

Salidas en results/7_fase_final/ (las predicciones OOF, comprimidas en oof/,
no se versionan en Git: sí sus huellas en oof_huellas_sha256.txt).
"""
import hashlib
import json
import os
import sys
import time

import numpy as np
import pandas as pd

RAIZ = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, os.path.join(RAIZ, "src"))
sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.join(RAIZ, "experiments", "1_modelos_base"))
import config_fase_final as C  # noqa: E402
import diabetes_readmision.modeling as M  # noqa: E402
import diabetes_readmision.modelos as MO  # noqa: E402
import diabetes_readmision.variables as V  # noqa: E402
import reglas_base  # noqa: E402  (puntuaciones de las reglas, sin entrenamiento)

RUTA_RAW = os.path.join(RAIZ, "data", "raw")
SALIDA = os.path.join(RAIZ, "results", "7_fase_final")
OOF = os.path.join(SALIDA, "oof")
CACHE = os.path.join(SALIDA, "cache")
NOMBRE_REGLA = {"trivial": "trivial (tasa base)", "number_inpatient": "regla: number_inpatient",
                "lace": "regla tipo LACE adaptada"}


# ---------------------------------------------------------------------------
# Utilidades comunes
# ---------------------------------------------------------------------------
def construir(modelo, columnas, semilla, iteraciones=None):
    """Pipeline (sin entrenar) de cada modelo, con los hiperparámetros fijos."""
    if modelo == "CatBoost":
        params = dict(C.CATBOOST, iterations=iteraciones or C.ITERACIONES_REFERENCIA)
        return MO.catboost(columnas, semilla=semilla, n_jobs=C.N_JOBS, **params)
    if modelo == "EBM_i3":
        return MO.ebm(columnas, semilla=semilla, n_jobs=C.N_JOBS, **C.EBM_I3)
    if modelo == "HGB":
        return MO.pipeline_hgb(columnas, C.HGB, semilla)
    if modelo == "LR":
        return MO.pipeline_logistica(columnas, C.LR)
    raise ValueError(modelo)


def comprobar_sin_test(pacientes):
    """Control de fugas: ningún paciente de una salida puede estar en el test."""
    en_test = np.isin(np.asarray(pacientes), M.pacientes_test_guardados())
    assert not en_test.any(), f"{en_test.sum()} filas de pacientes del test en una salida"


def comparar_con_guardado(nuevo, modelo):
    """Diferencia máxima por fold entre `nuevo` y los resultados guardados."""
    fichero, filtro = C.REFERENCIAS[modelo]
    guardado = pd.read_csv(os.path.join(RAIZ, fichero))
    for columna, valor in filtro.items():
        guardado = guardado[guardado[columna] == valor]
    unido = nuevo.merge(guardado, on=["semilla", "fold"], suffixes=("", "_guardado"))
    assert len(unido) == 25, f"{modelo}: {len(unido)} folds emparejados"
    diferencias = {m: float((unido[m] - unido[m + "_guardado"]).abs().max()) for m in C.METRICAS_REPRODUCCION}
    return {"modelo": modelo, "folds": len(unido), **diferencias,
            "reproduce": max(diferencias.values()) <= C.TOLERANCIA_REPRODUCCION}


def guardar_oof(filas, escenario, nombre):
    """Guarda predicciones OOF comprimidas (gzip sin fecha: mismo fichero, misma huella)."""
    os.makedirs(OOF, exist_ok=True)
    tabla = pd.concat(filas, ignore_index=True)
    comprobar_sin_test(tabla.patient_nbr)
    ruta = os.path.join(OOF, f"oof_{escenario}_{nombre}.csv.gz")
    tabla.to_csv(ruta, index=False, compression={"method": "gzip", "mtime": 0})
    return ruta


def filas_oof(train, idx_val, semilla, fold, escenario, nombre, valores, columna):
    """Filas OOF de un fold. `columna` = "p" (probabilidad de un modelo) o
    "puntuacion" (puntuación de una regla, que no es una probabilidad)."""
    return pd.DataFrame({
        "encounter_id": train["encounter_id"].to_numpy()[idx_val],
        "patient_nbr": train[V.GRUPO].to_numpy()[idx_val],
        "semilla": semilla, "fold": fold, "escenario": escenario, "modelo": nombre,
        "y": train[V.TARGET].to_numpy()[idx_val], columna: valores})


def reingresos_por_1000(fila, y_val):
    return fila["recall_cap"] * np.mean(y_val) * 1000


def guardar_json(datos, nombre):
    with open(os.path.join(SALIDA, nombre), "w") as f:
        json.dump(datos, f, indent=2, ensure_ascii=False)


def leer_json(nombre):
    with open(os.path.join(SALIDA, nombre)) as f:
        return json.load(f)


# ---------------------------------------------------------------------------
# E1. Curva de iteraciones de CatBoost
# ---------------------------------------------------------------------------
def probabilidades_truncadas(pipeline, X, k):
    """Probabilidad con solo los primeros k árboles del CatBoost ya entrenado."""
    X_transformado = pipeline[:-1].transform(X)          # raras + formato nativo, ya ajustados
    return pipeline.named_steps["m"].modelo_.predict_proba(X_transformado, ntree_end=k)[:, 1]


def seleccionar_k(resumen):
    """Regla pre-registrada: menor k con AP media de validación >= AP(922) - margen."""
    ap = resumen.set_index("k")["pr_auc"]
    limite = ap.loc[C.ITERACIONES_REFERENCIA] - C.MARGEN_AP
    return int(min(k for k in C.PUNTOS_CONTROL if ap.loc[k] >= limite))


def iteraciones(train):
    """E1: un CatBoost de 922 iteraciones por fold, evaluado en 19 puntos de control."""
    columnas = C.ESCENARIOS["al_alta"]
    y = train[V.TARGET].to_numpy()
    os.makedirs(CACHE, exist_ok=True)
    filas = []
    for semilla, fold, idx_tr, idx_va in M.folds_cv(train):
        X_tr, X_va = train.iloc[idx_tr][columnas], train.iloc[idx_va][columnas]
        pipeline = construir("CatBoost", columnas, semilla)
        inicio = time.time()
        pipeline.fit(X_tr, y[idx_tr])
        t_fit = time.time() - inicio                          # tiempo REAL de entrenar 922 árboles
        predicciones_val = {}
        for k in C.PUNTOS_CONTROL:
            inicio = time.time()
            p_va = probabilidades_truncadas(pipeline, X_va, k)
            t_pred = time.time() - inicio                     # tiempo de PREDECIR con k árboles
            p_tr = probabilidades_truncadas(pipeline, X_tr, k)
            fila = {"semilla": semilla, "fold": fold, "k": k,
                    **M.metricas_fold(y[idx_tr], p_tr, y[idx_va], p_va),
                    "t_fit_922_s": t_fit, "t_pred_truncado_s": t_pred}
            fila["reingresos_1000"] = reingresos_por_1000(fila, y[idx_va])
            filas.append(fila)
            predicciones_val[f"k{k}"] = p_va
        np.savez_compressed(os.path.join(CACHE, f"e1_val_s{semilla}_f{fold}.npz"),
                            indices=idx_va, **predicciones_val)
        print(f"semilla {semilla} fold {fold}: AP(922) = {filas[-1]['pr_auc']:.4f}  ({t_fit:.0f} s)")
    por_fold = pd.DataFrame(filas)
    por_fold.to_csv(os.path.join(SALIDA, "e1_iteraciones_por_fold.csv"), index=False)

    # Control: con 922 árboles debe reproducir los resultados guardados de la fase 4
    reproduccion = comparar_con_guardado(por_fold[por_fold.k == C.ITERACIONES_REFERENCIA], "CatBoost")
    pd.DataFrame([reproduccion]).to_csv(os.path.join(SALIDA, "e1_reproduccion.csv"), index=False)
    if not reproduccion["reproduce"]:
        raise SystemExit("E1 NO reproduce los resultados guardados de CatBoost: se detiene la fase.")

    resumen = resumir_iteraciones(por_fold)
    resumen.to_csv(os.path.join(SALIDA, "e1_iteraciones_resumen.csv"), index=False)
    k = seleccionar_k(resumen)
    ap = resumen.set_index("k")["pr_auc"]
    guardar_json({"k_elegido": k, "ap_val_k": float(ap.loc[k]),
                  "ap_val_922": float(ap.loc[C.ITERACIONES_REFERENCIA]), "margen": C.MARGEN_AP,
                  "regla": "menor k con AP_val_media(k) >= AP_val_media(922) - margen"},
                 "e1_decision.json")
    print(resumen.round(4).to_string(index=False))
    print("k elegido:", k)


def resumir_iteraciones(por_fold):
    """Media y desviación entre folds por punto de control, y nº de folds en
    los que la AP cae menos de MARGEN_AP respecto a 922."""
    metricas = ["pr_auc", "pr_auc_train", "brecha_train_val", "roc_auc", "recall_cap",
                "precision_cap", "reingresos_1000", "brier", "pendiente_cal", "ece", "t_pred_truncado_s"]
    resumen = por_fold.groupby("k")[metricas].agg(["mean", "std"])
    resumen.columns = [f"{m}_{e}" if e == "std" else m for m, e in resumen.columns]
    referencia = por_fold[por_fold.k == C.ITERACIONES_REFERENCIA].set_index(["semilla", "fold"]).pr_auc
    caida = {k: int(((referencia - g.set_index(["semilla", "fold"]).pr_auc) < C.MARGEN_AP).sum())
             for k, g in por_fold.groupby("k")}
    resumen["folds_dentro_del_margen"] = pd.Series(caida)
    resumen["arboles_relativos"] = resumen.index / C.ITERACIONES_REFERENCIA
    return resumen.reset_index()


# ---------------------------------------------------------------------------
# E1 (final). CatBoost reentrenado con k frente al truncado
# ---------------------------------------------------------------------------
def entrenar_modelo_en_folds(train, modelo, escenario, iteraciones_cb=None):
    """Entrena `modelo` en los 25 folds de un escenario; devuelve (métricas, filas OOF)."""
    columnas = C.ESCENARIOS[escenario]
    y = train[V.TARGET].to_numpy()
    filas, oof = [], []
    for semilla, fold, idx_tr, idx_va in M.folds_cv(train):
        X_tr, X_va = train.iloc[idx_tr][columnas], train.iloc[idx_va][columnas]
        pipeline = construir(modelo, columnas, semilla, iteraciones_cb)
        inicio = time.time()
        pipeline.fit(X_tr, y[idx_tr])                        # 1) entrenar
        t_fit = time.time() - inicio
        inicio = time.time()
        p_va = pipeline.predict_proba(X_va)[:, 1]            # 2) predecir validación
        t_pred = time.time() - inicio
        p_tr = pipeline.predict_proba(X_tr)[:, 1]            #    y el propio train
        fila = {"escenario": escenario, "modelo": modelo, "n_variables": len(columnas),
                "semilla": semilla, "fold": fold, **M.metricas_fold(y[idx_tr], p_tr, y[idx_va], p_va),
                "t_fit_s": t_fit, "t_pred_s": t_pred}
        fila["reingresos_1000"] = reingresos_por_1000(fila, y[idx_va])
        filas.append(fila)
        oof.append(filas_oof(train, idx_va, semilla, fold, escenario, modelo, p_va, "p"))
    print(f"{escenario:14s} {modelo:9s} AP = {pd.DataFrame(filas).pr_auc.mean():.4f}")
    return pd.DataFrame(filas), oof


def catboost_922_desde_e1(train):
    """CatBoost al alta con 922 iteraciones: son los mismos modelos de E1, así que
    se reutilizan sus métricas y predicciones (sin volver a entrenar)."""
    e1 = pd.read_csv(os.path.join(SALIDA, "e1_iteraciones_por_fold.csv"))
    metricas = e1[e1.k == C.ITERACIONES_REFERENCIA].drop(columns=["k", "t_pred_truncado_s"])
    metricas = metricas.rename(columns={"t_fit_922_s": "t_fit_s"})
    metricas.insert(0, "n_variables", len(C.ESCENARIOS["al_alta"]))
    metricas.insert(0, "modelo", "CatBoost")
    metricas.insert(0, "escenario", "al_alta")
    oof = []
    for semilla, fold in metricas[["semilla", "fold"]].itertuples(index=False):
        guardado = np.load(os.path.join(CACHE, f"e1_val_s{semilla}_f{fold}.npz"))
        oof.append(filas_oof(train, guardado["indices"], semilla, fold, "al_alta", "CatBoost",
                             guardado[f"k{C.ITERACIONES_REFERENCIA}"], "p"))
    return metricas, oof


def comprobar_k(train):
    """Reentrena CatBoost (al alta) con el k de E1 y lo compara con el truncado.
    Si las predicciones no coinciden, el reentrenado debe cumplir el margen; si
    no lo cumple, se mantienen 922 iteraciones (sin otra búsqueda).
    Se ejecuta ANTES de los demás escenarios de E2."""
    decision = leer_json("e1_decision.json")
    k = decision["k_elegido"]
    if k == C.ITERACIONES_REFERENCIA:
        metricas, oof = catboost_922_desde_e1(train)
        final = {**decision, "k_final": k, "motivo": "la regla eligió 922: no hay truncado que comprobar"}
    else:
        metricas, oof = entrenar_modelo_en_folds(train, "CatBoost", "al_alta", k)   # tiempos REALES con k
        diferencia = 0.0
        for fila, parte in zip(metricas.itertuples(), oof):
            guardado = np.load(os.path.join(CACHE, f"e1_val_s{fila.semilla}_f{fila.fold}.npz"))
            diferencia = max(diferencia, float(np.abs(guardado[f"k{k}"] - parte["p"].to_numpy()).max()))
        coinciden = diferencia <= C.TOLERANCIA_PREDICCIONES
        ap_reentrenado = float(metricas.pr_auc.mean())
        cumple = ap_reentrenado >= decision["ap_val_922"] - C.MARGEN_AP
        if coinciden:
            k_final, motivo = k, "predicciones idénticas a las del truncado"
        elif cumple:
            k_final, motivo = k, "no coinciden con el truncado, pero el reentrenado cumple el margen"
        else:
            k_final, motivo = C.ITERACIONES_REFERENCIA, "no coinciden y el reentrenado no cumple el margen: 922"
            metricas, oof = catboost_922_desde_e1(train)
        final = {**decision, "diferencia_max_predicciones": diferencia, "coinciden": coinciden,
                 "ap_val_reentrenado_k": ap_reentrenado, "cumple_margen_reentrenado": cumple,
                 "k_final": k_final, "motivo": motivo}
    metricas.to_csv(os.path.join(SALIDA, "e2_catboost_al_alta_por_fold.csv"), index=False)
    guardar_oof(oof, "al_alta", "CatBoost")
    guardar_json(final, "e1_decision_final.json")
    print(json.dumps(final, indent=2, ensure_ascii=False))


# ---------------------------------------------------------------------------
# E2. Escenarios de información
# ---------------------------------------------------------------------------
def evaluar_reglas(train, escenario):
    """Reglas aplicables al escenario: solo métricas de ordenación (no son probabilidades)."""
    y = train[V.TARGET].to_numpy()
    puntuaciones = reglas_base.puntuaciones(train)
    filas, oof = [], {r: [] for r in C.REGLAS_POR_ESCENARIO[escenario]}
    for semilla, fold, _, idx_va in M.folds_cv(train):
        for regla in C.REGLAS_POR_ESCENARIO[escenario]:
            s = puntuaciones[NOMBRE_REGLA[regla]][idx_va]
            fila = {"escenario": escenario, "modelo": regla, "semilla": semilla, "fold": fold,
                    **M.metricas_ranking(y[idx_va], s), **M.recall_a_capacidad(y[idx_va], s, C.CAPACIDAD)}
            fila["reingresos_1000"] = reingresos_por_1000(fila, y[idx_va])
            filas.append(fila)
            oof[regla].append(filas_oof(train, idx_va, semilla, fold, escenario, regla, s, "puntuacion"))
    for regla, partes in oof.items():
        guardar_oof(partes, escenario, regla)
    return pd.DataFrame(filas)


def umbrales_f2():
    """Umbral F2 de cada modelo con sus OOF al alta (5 repeticiones juntas).
    Empate exacto en F2 -> el menor umbral (primer máximo); se marca si p >= umbral."""
    umbrales = {}
    for modelo in C.MODELOS:
        oof = pd.read_csv(os.path.join(OOF, f"oof_al_alta_{modelo}.csv.gz"))
        umbral = M.umbral_max_fbeta(oof.y, oof.p, beta=C.BETA_F)
        umbrales[modelo] = {"umbral": umbral, **{k: v for k, v in M.metricas_umbral(oof.y, oof.p, umbral).items()
                                                  if k in ("recall", "precision", "f2", "pct_marcados")}}
    guardar_json(umbrales, "umbrales_f2.json")


def escenarios(train):
    """E2: 4 modelos × 3 escenarios × 25 folds, más las reglas aplicables."""
    k_final = leer_json("e1_decision_final.json")["k_final"]
    resultados = [pd.read_csv(os.path.join(SALIDA, "e2_catboost_al_alta_por_fold.csv"))]

    # 1) Al alta: HGB, EBM y LR deben reproducir exactamente lo guardado (control)
    reproduccion = []
    for modelo in ["HGB", "EBM_i3", "LR"]:
        metricas, oof = entrenar_modelo_en_folds(train, modelo, "al_alta")
        reproduccion.append(comparar_con_guardado(metricas, modelo))
        resultados.append(metricas)
        guardar_oof(oof, "al_alta", modelo)
    pd.DataFrame(reproduccion).to_csv(os.path.join(SALIDA, "e2_reproduccion.csv"), index=False)
    if not all(r["reproduce"] for r in reproduccion):
        raise SystemExit("E2 NO reproduce los resultados guardados al alta: se detiene la fase.")

    # 2) Los otros dos escenarios, mismos modelos e hiperparámetros
    for escenario in ["sin_historial", "al_ingreso"]:
        for modelo in C.MODELOS:
            metricas, oof = entrenar_modelo_en_folds(train, modelo, escenario, k_final)
            resultados.append(metricas)
            guardar_oof(oof, escenario, modelo)

    # 3) Reglas (puntuaciones, sin entrenamiento)
    resultados += [evaluar_reglas(train, e) for e in C.ESCENARIOS]

    por_fold = pd.concat(resultados, ignore_index=True)
    por_fold.to_csv(os.path.join(SALIDA, "e2_escenarios_por_fold.csv"), index=False)
    resumir_escenarios(por_fold)
    umbrales_f2()
    escribir_huellas_oof()


def resumir_escenarios(por_fold):
    """Resumen por escenario y modelo, y pérdidas pareadas por fold frente al alta."""
    metricas = ["pr_auc", "roc_auc", "recall_cap", "precision_cap", "reingresos_1000",
                "pr_auc_train", "brecha_train_val", "brier", "pendiente_cal", "ece", "t_fit_s"]
    resumen = por_fold.groupby(["escenario", "modelo"])[metricas].agg(["mean", "std"])
    resumen.columns = [f"{m}_{e}" if e == "std" else m for m, e in resumen.columns]
    resumen.reset_index().to_csv(os.path.join(SALIDA, "e2_escenarios_resumen.csv"), index=False)

    clave = ["semilla", "fold"]
    trivial = por_fold[(por_fold.modelo == "trivial") & (por_fold.escenario == "al_alta")].set_index(clave).pr_auc
    filas = []
    for (escenario, modelo), g in por_fold.groupby(["escenario", "modelo"]):
        base = por_fold[(por_fold.escenario == "al_alta") & (por_fold.modelo == modelo)]
        if escenario == "al_alta" or base.empty:
            continue
        g, base = g.set_index(clave), base.set_index(clave)
        d_ap = g.pr_auc - base.pr_auc
        filas.append({"escenario": escenario, "modelo": modelo,
                      "delta_ap": d_ap.mean(), "delta_ap_sd": d_ap.std(), "folds_con_perdida": int((d_ap < 0).sum()),
                      "delta_recall_cap": (g.recall_cap - base.recall_cap).mean(),
                      "delta_reingresos_1000": (g.reingresos_1000 - base.reingresos_1000).mean(),
                      "perdida_relativa": (-d_ap / (base.pr_auc - trivial)).mean()})
    pd.DataFrame(filas).to_csv(os.path.join(SALIDA, "e2_perdidas.csv"), index=False)


def escribir_huellas_oof():
    """Huellas SHA-256 de las predicciones OOF (los ficheros no van a Git)."""
    lineas = []
    for nombre in sorted(os.listdir(OOF)):
        with open(os.path.join(OOF, nombre), "rb") as f:
            lineas.append(f"{hashlib.sha256(f.read()).hexdigest()}  results/7_fase_final/oof/{nombre}")
    with open(os.path.join(SALIDA, "oof_huellas_sha256.txt"), "w") as f:
        f.write("\n".join(lineas) + "\n")


def guardar_entorno():
    import catboost, interpret, sklearn  # noqa: E401
    guardar_json({"python": sys.version.split()[0], "numpy": np.__version__, "pandas": pd.__version__,
                  "scikit-learn": sklearn.__version__, "catboost": catboost.__version__,
                  "interpret": interpret.__version__}, "entorno.json")


if __name__ == "__main__":
    paso = sys.argv[1]
    os.makedirs(SALIDA, exist_ok=True)
    guardar_entorno()
    train = M.cargar_train(RUTA_RAW)          # desarrollo, con la partición guardada
    comprobar_sin_test(train[V.GRUPO])
    {"iteraciones": iteraciones, "comprobar_k": comprobar_k, "escenarios": escenarios}[paso](train)
