"""Fase 1 — reglas de referencia (baselines). NO entrena ningún modelo.

Tres puntuaciones fijas, sin parámetros aprendidos:
  - trivial: la misma puntuación para todos (equivale a la tasa base);
  - number_inpatient: más ingresos previos = más riesgo (desempate por urgencias);
  - tipo LACE adaptada: suma de puntos (estancia, urgencias, comorbilidad).

Se evalúan en los mismos 25 folds de validación que los modelos, para que la
comparación sea justa. Como no se ajusta nada, el resultado debe coincidir con
el guardado en results/1_modelos_base/cv_fase1_baselines_y_lr.csv.

Uso (desde la raíz del repositorio):
    python experiments/1_modelos_base/reglas_base.py
"""
import os
import sys

import numpy as np
import pandas as pd

RAIZ = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, os.path.join(RAIZ, "src"))
import diabetes_readmision.modeling as M  # noqa: E402
import diabetes_readmision.variables as V  # noqa: E402

RUTA_RAW = os.path.join(RAIZ, "data", "raw")
SALIDA = os.path.join(RAIZ, "results", "1_modelos_base", "reglas_base_recalculadas.csv")
GUARDADO = os.path.join(RAIZ, "results", "1_modelos_base", "cv_fase1_baselines_y_lr.csv")


def puntuaciones(train):
    """Devuelve un diccionario nombre -> puntuación de riesgo por encuentro."""
    return {
        "trivial (tasa base)": np.zeros(len(train)),
        "regla: number_inpatient": train["number_inpatient"].to_numpy()
        + 1e-6 * train["number_emergency"].to_numpy(),
        "regla tipo LACE adaptada": M.puntuacion_lace_adaptada(train).astype(float),
    }


def evaluar_reglas(train):
    """Calcula AP, ROC-AUC y recall/precisión al 20 % en los 25 folds."""
    y = train[V.TARGET].to_numpy()
    reglas = puntuaciones(train)
    filas = []
    for semilla, fold, _, idx_val in M.folds_cv(train):
        for nombre, p in reglas.items():
            fila = {"modelo": nombre, "semilla": semilla, "fold": fold}
            fila.update(M.metricas_ranking(y[idx_val], p[idx_val]))
            fila.update(M.recall_a_capacidad(y[idx_val], p[idx_val], 0.20))
            filas.append(fila)
    return pd.DataFrame(filas)


def comparar_con_guardado(nuevo):
    """Diferencia máxima, por métrica, frente a los resultados guardados."""
    guardado = pd.read_csv(GUARDADO)
    guardado = guardado[guardado.modelo.isin(nuevo.modelo.unique())]
    claves = ["modelo", "semilla", "fold"]
    unido = nuevo.merge(guardado, on=claves, suffixes=("", "_guardado"))
    print(f"filas comparadas: {len(unido)} de {len(nuevo)}")
    for metrica in ["pr_auc", "roc_auc", "recall_cap", "precision_cap"]:
        diferencia = (unido[metrica] - unido[metrica + "_guardado"]).abs().max()
        print(f"  {metrica:14s} diferencia máxima = {diferencia:.2e}")


if __name__ == "__main__":
    train = M.cargar_train(RUTA_RAW)   # usa splits/test_patient_nbr.csv
    resultados = evaluar_reglas(train)
    resultados.to_csv(SALIDA, index=False)
    print(resultados.groupby("modelo")[["pr_auc", "roc_auc", "recall_cap"]].mean().round(4))
    comparar_con_guardado(resultados)
