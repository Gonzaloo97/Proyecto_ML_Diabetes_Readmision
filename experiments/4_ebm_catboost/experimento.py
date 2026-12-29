"""Fase 4 — EBM y CatBoost frente a HGB y regresión logística.

Uso (desde la raíz del proyecto), en tres pasos:
    python experiments/4_ebm_catboost/experimento.py buscar  data/raw CARPETA_SALIDA   # ≈ 75 min
    python experiments/4_ebm_catboost/experimento.py evaluar data/raw CARPETA_SALIDA   # ≈ 90 min
    python experiments/4_ebm_catboost/experimento.py resumir data/raw CARPETA_SALIDA   # segundos

Escribe en CARPETA_SALIDA:
    mc_busqueda_<modelo>.csv   todas las configuraciones probadas en la búsqueda
    mc_elegidas.json           la configuración elegida de cada modelo
    mc_cv_25folds.csv          métricas por fold de las configuraciones elegidas
    mc_resumen.csv, mc_deltas.csv (comparación con HGB y logística), mc_entorno.json

Los criterios (pre-registro) están en config_ebm_catboost.py, en esta carpeta.
"""
import json
import os
import platform
import sys
import time

import numpy as np
import pandas as pd
from sklearn.model_selection import RandomizedSearchCV, StratifiedGroupKFold

CARPETA = os.path.dirname(os.path.abspath(__file__))
RAIZ = os.path.dirname(os.path.dirname(CARPETA))
sys.path.insert(0, os.path.join(RAIZ, "src"))
sys.path.insert(0, CARPETA)

import diabetes_readmision.modeling as M
import diabetes_readmision.modelos as MO
import diabetes_readmision.variables as V
import config_ebm_catboost as C

COLS = list(V.COMPACTO)
MODELOS = ["EBM_i0", "EBM_i3", "EBM_i10", "CatBoost"]   # EBM con 0, 3 y 10 interacciones


def construir(nombre, semilla, params):
    """Pipeline (sin entrenar) de cada modelo con sus hiperparámetros."""
    if nombre == "CatBoost":
        return MO.catboost(COLS, semilla=semilla, **params)
    interacciones = {"EBM_i0": 0, "EBM_i3": 3, "EBM_i10": 10}[nombre]
    return MO.ebm(COLS, semilla=semilla, interactions=interacciones, **params)


def buscar(train, salida):
    """Búsqueda aleatoria de hiperparámetros con 3 folds agrupados por paciente
    (distintos de los 25 de evaluación) y la AP como criterio."""
    y = train[V.TARGET].to_numpy()
    grupos = train[V.GRUPO].to_numpy()
    cv_busqueda = StratifiedGroupKFold(C.N_SPLITS_BUSQUEDA, shuffle=True, random_state=C.SEMILLA_CV_BUSQUEDA)
    elegidas = {}
    for nombre in MODELOS:
        espacio = C.ESPACIO_CATBOOST if nombre == "CatBoost" else C.ESPACIO_EBM
        n_configuraciones = C.N_ITER_CATBOOST if nombre == "CatBoost" else C.N_ITER_EBM
        inicio = time.time()
        busqueda = RandomizedSearchCV(construir(nombre, 0, {}), espacio, n_iter=n_configuraciones,
                                      scoring="average_precision", cv=cv_busqueda,
                                      random_state=C.SEMILLA_MUESTREO, n_jobs=1, refit=False, error_score="raise")
        busqueda.fit(train[COLS], y, groups=grupos)

        # Guardar todas las configuraciones probadas y la mejor
        pd.DataFrame(busqueda.cv_results_).sort_values("rank_test_score").to_csv(
            os.path.join(salida, f"mc_busqueda_{nombre}.csv"), index=False)
        mejor = {}
        for clave, valor in busqueda.best_params_.items():          # "m__depth" -> "depth"
            mejor[clave.replace("m__", "")] = valor.item() if hasattr(valor, "item") else valor
        elegidas[nombre] = {"params": mejor, "ap_busqueda": float(busqueda.best_score_),
                            "minutos": (time.time() - inicio) / 60}
        print(f"{nombre}: AP búsqueda {busqueda.best_score_:.4f} {mejor}", flush=True)
    json.dump(elegidas, open(os.path.join(salida, "mc_elegidas.json"), "w"), indent=2)
    return elegidas


def evaluar(train, salida):
    """La configuración elegida de cada modelo en los 25 folds."""
    elegidas = json.load(open(os.path.join(salida, "mc_elegidas.json")))
    y = train[V.TARGET].to_numpy()
    filas = []
    for nombre in MODELOS:
        for semilla, fold, idx_train, idx_val in M.folds_cv(train):
            fila = M.evaluar_fold(construir(nombre, semilla, elegidas[nombre]["params"]),
                                  train.iloc[idx_train][COLS], y[idx_train],
                                  train.iloc[idx_val][COLS], y[idx_val])
            filas.append({"modelo": nombre, "conjunto": "compacto", "semilla": semilla, "fold": fold, **fila})
        print(f"{nombre}: AP={pd.DataFrame(filas[-25:]).pr_auc.mean():.4f}", flush=True)
    cv = pd.DataFrame(filas)
    cv.to_csv(os.path.join(salida, "mc_cv_25folds.csv"), index=False)
    return cv


def resumir(salida):
    """Compara cada modelo con el HGB, fold a fold, y aplica las reglas A, B y C."""
    mc = pd.read_csv(os.path.join(salida, "mc_cv_25folds.csv"))
    fe = pd.read_csv(os.path.join(RAIZ, "results", "3_caracteristicas", "fe_cv_25folds.csv"))

    # Referencias de la fase 3: HGB y LR con el compacto, y LR enriquecida
    es_compacto = fe.modelo.isin(["HGB", "LR"]) & (fe.conjunto == "compacto")
    es_lr_enriquecida = (fe.modelo == "LR") & (fe.conjunto == "enriquecido")
    referencias = fe[es_compacto | es_lr_enriquecida].copy()
    referencias["modelo"] = referencias.modelo.where(referencias.conjunto == "compacto", "LR_enriquecida")
    todo = pd.concat([referencias, mc], ignore_index=True)

    metricas = ["pr_auc", "roc_auc", "recall_cap", "precision_cap", "brier", "pendiente_cal", "ece",
                "pr_auc_train", "brecha_train_val", "t_fit_s"]
    resumen = todo.groupby("modelo")[metricas].agg(["mean", "std"]).round(4)

    hgb = todo[todo.modelo == "HGB"].set_index(["semilla", "fold"])
    filas = []
    for nombre in todo.modelo.unique():
        if nombre == "HGB":
            continue
        otro = todo[todo.modelo == nombre].set_index(["semilla", "fold"]).loc[hgb.index]
        dif_ap = otro.pr_auc - hgb.pr_auc
        r = {"modelo": nombre, "ap": otro.pr_auc.mean(), "delta_ap": dif_ap.mean(), "delta_ap_sd": dif_ap.std(),
             "folds_mejora": int((dif_ap > 0).sum()), "delta_roc": (otro.roc_auc - hgb.roc_auc).mean(),
             "delta_recall_cap": (otro.recall_cap - hgb.recall_cap).mean(),
             "delta_abs_pend_menos_1": (abs(otro.pendiente_cal - 1) - abs(hgb.pendiente_cal - 1)).mean(),
             "delta_ece": (otro.ece - hgb.ece).mean(),
             "delta_brecha": (otro.brecha_train_val - hgb.brecha_train_val).mean(),
             "peor_fold_ap": otro.pr_auc.min()}
        calibracion_ok = r["delta_abs_pend_menos_1"] <= C.MAX_DELTA_PENDIENTE and r["delta_ece"] <= C.MAX_DELTA_ECE
        r["calibracion_comparable"] = calibracion_ok
        # Regla A: sustituir al HGB
        r["regla_A_sustituye_HGB"] = bool(r["delta_ap"] >= C.UMBRAL_SUSTITUCION
                                          and r["folds_mejora"] >= C.MIN_FOLDS_SUSTITUCION and calibracion_ok)
        # Regla B: EBM como alternativa interpretable
        if nombre.startswith("EBM"):
            r["regla_B_EBM_alternativa"] = bool(r["delta_ap"] >= C.MARGEN_AP_EBM
                                                and r["delta_recall_cap"] >= C.MARGEN_RECALL_EBM and calibracion_ok)
        else:
            r["regla_B_EBM_alternativa"] = None
        filas.append(r)
    deltas = pd.DataFrame(filas)

    # Regla C: entre las EBM, la de MENOS interacciones a <= 0,002 de AP de la mejor
    ebms = deltas[deltas.modelo.str.startswith("EBM")].copy()
    ebms["n_interacciones"] = ebms.modelo.str.split("_i").str[1].astype(int)
    candidatas = ebms[ebms.ap >= ebms.ap.max() - C.TOLERANCIA_ENTRE_EBMS]
    elegida = candidatas.sort_values("n_interacciones").iloc[0].modelo
    deltas["regla_C_EBM_elegida"] = deltas.modelo == elegida

    resumen.to_csv(os.path.join(salida, "mc_resumen.csv"))
    deltas.to_csv(os.path.join(salida, "mc_deltas.csv"), index=False)
    return resumen, deltas


def guardar_entorno(salida):
    """Versiones de Python y de las librerías usadas."""
    import catboost, interpret, sklearn
    entorno = {"python": platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__,
               "scikit-learn": sklearn.__version__, "interpret": interpret.__version__,
               "catboost": catboost.__version__, "nucleos": os.cpu_count()}
    json.dump(entorno, open(os.path.join(salida, "mc_entorno.json"), "w"), indent=2)


if __name__ == "__main__":
    paso, ruta_raw, salida = sys.argv[1], sys.argv[2], sys.argv[3]
    os.makedirs(salida, exist_ok=True)
    guardar_entorno(salida)
    if paso == "buscar":
        buscar(M.cargar_train(ruta_raw), salida)
    elif paso == "evaluar":
        evaluar(M.cargar_train(ruta_raw), salida)
    else:
        print(resumir(salida)[1].round(4).to_string())
