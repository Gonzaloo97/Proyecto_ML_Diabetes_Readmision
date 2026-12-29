"""Fase 5 — Ronda final: ablación de CatBoost, XGBoost (configuración inspirada en
Afridi et al., 2026), ponderación de clases y SMOTENC.

Uso (desde la raíz del proyecto):
    python experiments/5_ronda_final/experimento.py data/raw CARPETA_SALIDA      # ≈ 60 min

Evalúa en los 25 folds las variantes de config_ronda_final.EVALUAR; lanza la
búsqueda acotada de XGBoost solo si se alcanza el umbral pre-registrado;
compara con CatBoost nativo (results/4_ebm_catboost/mc_cv_25folds.csv) y repite
2 folds de cada variante para comprobar la reproducibilidad. Escribe:
    ur_cv_25folds.csv, ur_resumen.csv, ur_deltas.csv, ur_reproducibilidad.csv, ur_entorno.json
"""
import json
import os
import platform
import sys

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
import config_ronda_final as C

COLS = MO.COLS


def construir(nombre, semilla, y_train, params_xgb=None):
    """Pipeline (sin entrenar) de cada variante. y_train solo se usa para el
    peso de la clase positiva de la estrategia "peso"."""
    if nombre == "CB_onehot_interno":
        return MO.catboost_onehot_interno(semilla)
    if nombre == "CB_onehot_externo":
        return MO.catboost_onehot_externo(semilla)
    if nombre == "CB_nativo_smotenc":
        return MO.catboost_nativo(semilla, smote=True)
    if nombre == "XGB_optimizado":                       # solo si se activó la búsqueda
        return MO.xgboost(semilla, peso_positivos=MO.peso_clase_positiva(y_train), **params_xgb)
    estrategia = nombre.replace("XGB_afridi_", "")       # ninguna, peso, smotenc, smotenc30, smotenc_ingenuo
    return MO.xgboost(semilla, estrategia, peso_positivos=MO.peso_clase_positiva(y_train))


def evaluar_variante(nombre, train, folds, params_xgb=None):
    """Una variante en los folds indicados. Devuelve una lista de filas."""
    y = train[V.TARGET].to_numpy()
    filas = []
    for semilla, fold, idx_train, idx_val in folds:
        pipeline = construir(nombre, semilla, y[idx_train], params_xgb)
        fila = M.evaluar_fold(pipeline, train.iloc[idx_train][COLS], y[idx_train],
                              train.iloc[idx_val][COLS], y[idx_val])
        filas.append({"modelo": nombre, "conjunto": "compacto", "semilla": semilla, "fold": fold, **fila})
    return filas


def buscar_xgb(train, salida, estrategia):
    """Búsqueda acotada de XGBoost (solo si se activa): 16 configuraciones,
    3 folds agrupados por paciente, criterio AP."""
    y = train[V.TARGET].to_numpy()
    cv_busqueda = StratifiedGroupKFold(3, shuffle=True, random_state=C.SEMILLA_CV_BUSQUEDA)
    base = MO.xgboost(0, estrategia, peso_positivos=MO.peso_clase_positiva(y))
    busqueda = RandomizedSearchCV(base, C.ESPACIO_XGB, n_iter=C.N_ITER_XGB, scoring="average_precision",
                                  cv=cv_busqueda, random_state=C.SEMILLA_MUESTREO, n_jobs=1,
                                  refit=False, error_score="raise")
    busqueda.fit(train[COLS], y, groups=train[V.GRUPO].to_numpy())
    pd.DataFrame(busqueda.cv_results_).sort_values("rank_test_score").to_csv(
        os.path.join(salida, "ur_busqueda_XGB.csv"), index=False)
    mejor = {}
    for clave, valor in busqueda.best_params_.items():
        mejor[clave.replace("m__", "")] = valor.item() if hasattr(valor, "item") else valor
    json.dump({"estrategia": estrategia, "params": mejor, "ap_busqueda": busqueda.best_score_},
              open(os.path.join(salida, "ur_xgb_elegida.json"), "w"), indent=2)
    return {"estrategia": estrategia, **mejor}


def resumir(salida):
    """Compara cada variante con CatBoost nativo, fold a fold, y aplica las reglas."""
    ur = pd.read_csv(os.path.join(salida, "ur_cv_25folds.csv"))
    mc = pd.read_csv(os.path.join(RAIZ, "results", "4_ebm_catboost", "mc_cv_25folds.csv"))
    fe = pd.read_csv(os.path.join(RAIZ, "results", "3_caracteristicas", "fe_cv_25folds.csv"))

    es_compacto = fe.modelo.isin(["HGB", "LR"]) & (fe.conjunto == "compacto")
    es_lr_enriquecida = (fe.modelo == "LR") & (fe.conjunto == "enriquecido")
    referencias = fe[es_compacto | es_lr_enriquecida].copy()
    referencias["modelo"] = referencias.modelo.where(referencias.conjunto == "compacto", "LR_enriquecida")
    mc["modelo"] = mc.modelo.replace({"CatBoost": "CB_nativo"})
    todo = pd.concat([referencias, mc, ur], ignore_index=True)

    metricas = ["pr_auc", "roc_auc", "recall_cap", "precision_cap", "brier", "pendiente_cal", "ece",
                "pr_auc_train", "brecha_train_val", "t_fit_s"]
    resumen = todo.groupby("modelo")[metricas].agg(["mean", "std"]).round(4)

    catboost = todo[todo.modelo == "CB_nativo"].set_index(["semilla", "fold"])
    hgb_ap = todo[todo.modelo == "HGB"].set_index(["semilla", "fold"]).pr_auc.loc[catboost.index]
    filas = []
    for nombre in todo.modelo.unique():
        if nombre == "CB_nativo":
            continue
        otro = todo[todo.modelo == nombre].set_index(["semilla", "fold"]).loc[catboost.index]
        dif_ap = otro.pr_auc - catboost.pr_auc
        r = {"modelo": nombre, "ap": otro.pr_auc.mean(), "delta_ap_vs_CB": dif_ap.mean(), "sd": dif_ap.std(),
             "folds_mejora": int((dif_ap > 0).sum()), "delta_roc": (otro.roc_auc - catboost.roc_auc).mean(),
             "delta_recall_cap": (otro.recall_cap - catboost.recall_cap).mean(),
             "delta_precision_cap": (otro.precision_cap - catboost.precision_cap).mean(),
             "delta_abs_pend_menos_1": (abs(otro.pendiente_cal - 1) - abs(catboost.pendiente_cal - 1)).mean(),
             "delta_ece": (otro.ece - catboost.ece).mean(),
             "delta_brecha": (otro.brecha_train_val - catboost.brecha_train_val).mean(),
             "ratio_t_fit": otro.t_fit_s.mean() / catboost.t_fit_s.mean()}
        calibracion_ok = r["delta_abs_pend_menos_1"] <= C.MAX_DELTA_PENDIENTE and r["delta_ece"] <= C.MAX_DELTA_ECE
        r["calibracion_comparable"] = calibracion_ok
        r["sustituye_CB"] = bool(r["delta_ap_vs_CB"] >= C.UMBRAL_SUSTITUCION
                                 and r["folds_mejora"] >= C.MIN_FOLDS_SUSTITUCION and calibracion_ok)
        if nombre.startswith("CB_onehot"):                         # ablación de la codificación
            r["fraccion_ventaja_explicada"] = -r["delta_ap_vs_CB"] / C.VENTAJA_CB_SOBRE_HGB
            r["delta_ap_vs_HGB"] = (otro.pr_auc - hgb_ap).mean()
            r["folds_mejora_vs_HGB"] = int((otro.pr_auc - hgb_ap > 0).sum())
            r["alternativa_simple"] = bool(r["delta_ap_vs_CB"] >= C.TOLERANCIA_SIMPLICIDAD and calibracion_ok)
        filas.append(r)
    deltas = pd.DataFrame(filas).sort_values("ap", ascending=False)
    resumen.to_csv(os.path.join(salida, "ur_resumen.csv"))
    deltas.to_csv(os.path.join(salida, "ur_deltas.csv"), index=False)
    return resumen, deltas


def comprobar_reproducibilidad(train, folds, salida, nombres, params_xgb=None):
    """Repite 2 de los 25 folds de cada variante y compara la AP con la guardada."""
    guardado = pd.read_csv(os.path.join(salida, "ur_cv_25folds.csv"))
    filas = []
    for nombre in nombres:
        for fila in evaluar_variante(nombre, train, [folds[0], folds[17]], params_xgb):
            original = guardado[(guardado.modelo == nombre) & (guardado.semilla == fila["semilla"])
                                & (guardado.fold == fila["fold"])].pr_auc.item()
            filas.append({"modelo": nombre, "semilla": fila["semilla"], "fold": fila["fold"],
                          "ap_guardada": original, "ap_repetida": fila["pr_auc"],
                          "dif_abs": abs(original - fila["pr_auc"])})
    tabla = pd.DataFrame(filas)
    tabla.to_csv(os.path.join(salida, "ur_reproducibilidad.csv"), index=False)
    return tabla


def guardar_entorno(salida):
    import catboost, imblearn, sklearn, xgboost
    entorno = {"python": platform.python_version(), "scikit-learn": sklearn.__version__,
               "catboost": catboost.__version__, "xgboost": xgboost.__version__,
               "imbalanced-learn": imblearn.__version__, "pandas": pd.__version__, "numpy": np.__version__}
    json.dump(entorno, open(os.path.join(salida, "ur_entorno.json"), "w"), indent=2)


if __name__ == "__main__":
    ruta_raw, salida = sys.argv[1], sys.argv[2]
    os.makedirs(salida, exist_ok=True)
    guardar_entorno(salida)
    train = M.cargar_train(ruta_raw)
    folds = M.folds_cv(train)

    # 1) Variantes pre-registradas en los 25 folds
    nombres = [nombre for nombre, _, _ in C.EVALUAR]
    filas = []
    for nombre in nombres:
        filas += evaluar_variante(nombre, train, folds)
        print(f"{nombre:28s} AP={pd.DataFrame(filas[-25:]).pr_auc.mean():.4f}", flush=True)
    pd.DataFrame(filas).to_csv(os.path.join(salida, "ur_cv_25folds.csv"), index=False)

    # 2) Búsqueda de XGBoost solo si alguna variante alcanza el umbral
    cv = pd.DataFrame(filas)
    ap_xgb = cv[cv.modelo.str.startswith("XGB_afridi")].groupby("modelo").pr_auc.mean()
    params_xgb = None
    if ap_xgb.max() >= C.UMBRAL_BUSQUEDA_XGB:
        estrategia = ap_xgb.idxmax().replace("XGB_afridi_", "")
        params_xgb = buscar_xgb(train, salida, estrategia)
        filas += evaluar_variante("XGB_optimizado", train, folds, params_xgb)
        nombres.append("XGB_optimizado")
        pd.DataFrame(filas).to_csv(os.path.join(salida, "ur_cv_25folds.csv"), index=False)
    else:
        print("Búsqueda de XGBoost NO activada (umbral no alcanzado).", flush=True)

    # 3) Resumen y reproducibilidad
    print(resumir(salida)[1].round(4).to_string())
    print(comprobar_reproducibilidad(train, folds, salida, nombres, params_xgb).to_string())
