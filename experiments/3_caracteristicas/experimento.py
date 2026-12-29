"""Fase 3 — Ingeniería de características: compacto vs completo vs enriquecido.

Uso (desde la raíz del proyecto):
    python experiments/3_caracteristicas/experimento.py data/raw CARPETA_SALIDA

Entrena 15 configuraciones (modelo x conjunto de variables) en los 25 folds
(≈ 32 min con 2 núcleos) y escribe en CARPETA_SALIDA:
    fe_cv_25folds.csv   una fila por configuración y fold
    fe_resumen.csv      media y desviación de cada métrica
    fe_deltas.csv       diferencias pareadas frente al conjunto compacto y regla de decisión

Los criterios (pre-registro) están en config_caracteristicas.py, en esta carpeta.
"""
import os
import sys

import pandas as pd

# Rutas: el código del proyecto está en src/ y el pre-registro en esta carpeta
CARPETA = os.path.dirname(os.path.abspath(__file__))
RAIZ = os.path.dirname(os.path.dirname(CARPETA))
sys.path.insert(0, os.path.join(RAIZ, "src"))
sys.path.insert(0, CARPETA)

import diabetes_readmision.features as F
import diabetes_readmision.modeling as M
import diabetes_readmision.modelos as MO
import diabetes_readmision.variables as V
import config_caracteristicas as C


def conjuntos():
    """Conjuntos de variables que se comparan."""
    compacto = list(V.COMPACTO)
    resultado = {"compacto": compacto, "completo": list(V.TODAS), "enriquecido": compacto + F.NUEVAS}
    for grupo, columnas in F.GRUPOS.items():           # compacto + cada grupo de variables nuevas
        resultado[f"compacto+{grupo}"] = compacto + columnas
    return resultado


def plan():
    """Lista de (modelo, conjunto) a evaluar: LR y HGB optimizado en todos los
    conjuntos, y HGB original solo en los tres principales."""
    configuraciones = []
    for nombre in conjuntos():
        configuraciones.append(("LR", nombre))
        configuraciones.append(("HGB", nombre))
        if nombre in ["compacto", "completo", "enriquecido"]:
            configuraciones.append(("HGB_orig", nombre))
    return configuraciones


def pipeline(modelo, columnas, semilla):
    """Construye (sin entrenar) el pipeline de cada modelo."""
    if modelo == "LR":
        return MO.pipeline_logistica(columnas, C.LR)
    if modelo == "HGB":
        return MO.pipeline_hgb(columnas, C.HGB_OPTIMIZADA, semilla)
    return MO.pipeline_hgb(columnas, C.HGB_ORIGINAL, semilla)       # "HGB_orig"


def cargar_train(ruta_raw):
    """Conjunto de desarrollo con las 11 variables nuevas añadidas.
    El test se separa con la partición guardada (splits/test_patient_nbr.csv)."""
    limpio = M.cargar_dataset_modelado(f"{ruta_raw}/diabetic_data.csv", f"{ruta_raw}/IDS_mapping.csv")
    enriquecido = F.anadir_caracteristicas(limpio, pd.read_csv(f"{ruta_raw}/diabetic_data.csv"))
    train, _ = M.dividir(enriquecido, M.pacientes_test_guardados())
    return train


def evaluar(train, folds):
    """Entrena y evalúa cada configuración en cada fold. Devuelve una tabla
    con una fila por (modelo, conjunto, fold)."""
    folds = list(folds)          # si llegara un generador, se agotaría tras la primera configuración
    y = train[V.TARGET].to_numpy()
    filas = []
    for modelo, nombre in plan():
        columnas = conjuntos()[nombre]
        for semilla, fold, idx_train, idx_val in folds:
            fila = M.evaluar_fold(pipeline(modelo, columnas, semilla),
                                  train.iloc[idx_train][columnas], y[idx_train],
                                  train.iloc[idx_val][columnas], y[idx_val])
            filas.append({"modelo": modelo, "conjunto": nombre, "n_vars": len(columnas),
                          "semilla": semilla, "fold": fold, **fila})
        ap_media = pd.DataFrame(filas[-len(folds):]).pr_auc.mean()
        print(f"{modelo:8s} {nombre:28s} AP={ap_media:.4f}", flush=True)
    return pd.DataFrame(filas)


def resumir(cv):
    """Media y desviación de cada métrica, y diferencias PAREADAS frente al
    conjunto compacto (mismo modelo, mismo fold) con la regla pre-registrada."""
    metricas = ["pr_auc", "roc_auc", "recall_cap", "precision_cap", "brier", "pendiente_cal", "ece",
                "pr_auc_train", "brecha_train_val", "t_fit_s"]
    resumen = cv.groupby(["modelo", "conjunto"])[metricas].agg(["mean", "std"]).round(4)

    filas = []
    for modelo in cv.modelo.unique():
        base = cv[(cv.modelo == modelo) & (cv.conjunto == "compacto")].set_index(["semilla", "fold"])
        for nombre in cv[cv.modelo == modelo].conjunto.unique():
            if nombre == "compacto":
                continue
            otro = cv[(cv.modelo == modelo) & (cv.conjunto == nombre)].set_index(["semilla", "fold"]).loc[base.index]
            dif_ap = otro.pr_auc - base.pr_auc
            filas.append({"modelo": modelo, "conjunto": nombre,
                          "delta_ap_media": dif_ap.mean(), "delta_ap_sd": dif_ap.std(),
                          "folds_mejora": int((dif_ap > 0).sum()), "delta_ap_min": dif_ap.min(), "delta_ap_max": dif_ap.max(),
                          "delta_roc": (otro.roc_auc - base.roc_auc).mean(),
                          "delta_recall_cap": (otro.recall_cap - base.recall_cap).mean(),
                          "delta_abs_pend_menos_1": (abs(otro.pendiente_cal - 1) - abs(base.pendiente_cal - 1)).mean(),
                          "delta_ece": (otro.ece - base.ece).mean(),
                          "delta_brecha": (otro.brecha_train_val - base.brecha_train_val).mean()})
    deltas = pd.DataFrame(filas)

    # Regla pre-registrada (solo para el HGB): ver config_caracteristicas.py
    delta_lr = deltas[deltas.modelo == "LR"].set_index("conjunto").delta_ap_media
    decisiones = []
    for _, r in deltas.iterrows():
        if r.modelo != "HGB":
            decisiones.append("")
            continue
        util = (r.delta_ap_media >= C.UMBRAL_DELTA_AP and r.folds_mejora >= C.MIN_FOLDS_MEJORA
                and delta_lr.get(r.conjunto, 0) >= 0
                and r.delta_abs_pend_menos_1 <= C.MAX_DELTA_PENDIENTE and r.delta_ece <= C.MAX_DELTA_ECE)
        decisiones.append("ÚTIL" if util else "no cumple")
    deltas["regla_preregistrada"] = decisiones
    return resumen, deltas


if __name__ == "__main__":
    ruta_raw, salida = sys.argv[1], sys.argv[2]
    os.makedirs(salida, exist_ok=True)
    train = cargar_train(ruta_raw)
    folds = M.folds_cv(train, semillas=C.SEMILLAS)
    cv = evaluar(train, folds)
    cv.to_csv(os.path.join(salida, "fe_cv_25folds.csv"), index=False)
    resumen, deltas = resumir(cv)
    resumen.to_csv(os.path.join(salida, "fe_resumen.csv"))
    deltas.to_csv(os.path.join(salida, "fe_deltas.csv"), index=False)
    print(deltas.round(4).to_string())
