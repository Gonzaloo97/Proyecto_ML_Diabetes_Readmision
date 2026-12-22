"""Protocolo de modelado: split por paciente, validación cruzada, pipeline,
baselines y métricas.

Protocolo (acordado con el profesor):
- Test final: 20 % de los PACIENTES, apartado una vez con semilla fija y
  guardado en `splits/test_patient_nbr.csv`. No se usa hasta la evaluación final.
- Validación: `StratifiedGroupKFold` por `patient_nbr`, 5 folds x 5 semillas
  (25 evaluaciones) sobre el 80 % restante.
- Todo el preprocesado va dentro de un `Pipeline`, así que se ajusta solo con
  el train de cada fold (sin fuga).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    fbeta_score,
    precision_recall_curve,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, OrdinalEncoder, StandardScaler

from diabetes_readmision import variables as V

SEMILLA_TEST = 2026
SEMILLAS_CV = (0, 1, 2, 3, 4)
N_FOLDS = 5

# ---------------------------------------------------------------------------
# Splits
# ---------------------------------------------------------------------------


def separar_test(df: pd.DataFrame, semilla: int = SEMILLA_TEST) -> np.ndarray:
    """Devuelve los `patient_nbr` del test (≈20 % de pacientes), estratificado
    por el target y agrupado por paciente: todos los encuentros de un paciente
    caen del mismo lado."""
    sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=semilla)
    _, idx_test = next(sgkf.split(df, df[V.TARGET], groups=df[V.GRUPO]))
    return np.sort(df.iloc[idx_test][V.GRUPO].unique())


def dividir(df: pd.DataFrame, pacientes_test) -> tuple[pd.DataFrame, pd.DataFrame]:
    es_test = df[V.GRUPO].isin(set(pacientes_test))
    return df.loc[~es_test].reset_index(drop=True), df.loc[es_test].reset_index(drop=True)


def folds_cv(train: pd.DataFrame, semillas=SEMILLAS_CV, n_folds: int = N_FOLDS):
    """Genera (semilla, fold, idx_train, idx_val) para todas las semillas.
    Cada semilla baraja a los pacientes de forma distinta."""
    for s in semillas:
        sgkf = StratifiedGroupKFold(n_splits=n_folds, shuffle=True, random_state=s)
        for k, (tr, va) in enumerate(sgkf.split(train, train[V.TARGET], groups=train[V.GRUPO])):
            yield s, k, tr, va


# ---------------------------------------------------------------------------
# Preprocesado
# ---------------------------------------------------------------------------


def preprocesador(columnas, lineal: bool = True, min_frecuencia: int = 50) -> ColumnTransformer:
    """ColumnTransformer para una lista de columnas.

    - edad -> ordinal 0..9
    - recuentos asimétricos -> log1p (solo modelos lineales)
    - numéricas -> escaladas (solo modelos lineales)
    - categóricas -> one-hot; las categorías con menos de `min_frecuencia` filas
      en el train del fold se agrupan en una columna "infrecuente" (se calcula
      dentro del fold, sin fuga).
    """
    edad, asim, num, cat = V.tipos(columnas)
    escala = StandardScaler() if lineal else "passthrough"
    pasos = []
    if edad:
        pasos.append(("edad", Pipeline([("ord", OrdinalEncoder(categories=[V.ORDEN_EDAD])), ("esc", escala)]), edad))
    if asim:
        log = FunctionTransformer(np.log1p, feature_names_out="one-to-one") if lineal else "passthrough"
        pasos.append(("recuentos", Pipeline([("log", log), ("esc", escala)]), asim))
    if num:
        pasos.append(("numericas", escala, num))
    if cat:
        ohe = OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=min_frecuencia,
                            sparse_output=False)
        pasos.append(("categoricas", ohe, cat))
    return ColumnTransformer(pasos, verbose_feature_names_out=False)


# ---------------------------------------------------------------------------
# Baselines sin entrenamiento
# ---------------------------------------------------------------------------

_FAMILIAS_CRONICAS = {"Circulatorio", "Respiratorio", "Diabetes", "Genitourinario", "Neoplasias"}


def puntuacion_lace_adaptada(df: pd.DataFrame) -> np.ndarray:
    """Regla clínica tipo LACE (van Walraven et al., 2010), ADAPTADA a las
    variables disponibles. No es el índice LACE validado:

    - L (estancia, días): 1→1, 2→2, 3→3, 4-6→4, 7-13→5, ≥14→7
    - A (ingreso agudo): 3 puntos si el tipo de ingreso es Emergency o Urgent
    - C (comorbilidad): sustituto del índice de Charlson, que no está en los
      datos: nº de familias crónicas distintas entre diag_1/2/3
      (circulatoria, respiratoria, diabetes, genitourinaria, neoplasias);
      0→0, 1→1, 2→2, 3→3, ≥4→5
    - E (urgencias previas): number_emergency, con tope en 4
    """
    t = df["time_in_hospital"].to_numpy()
    L = np.select([t < 1, t == 1, t == 2, t == 3, t <= 6, t <= 13], [0, 1, 2, 3, 4, 5], default=7)
    A = np.where(df["admission_type_id"].isin(["Emergency", "Urgent"]), 3, 0)
    grupos = df[["diag_1_grupo", "diag_2_grupo", "diag_3_grupo"]].to_numpy()
    n_cron = np.array([len(set(fila) & _FAMILIAS_CRONICAS) for fila in grupos])
    C = np.where(n_cron >= 4, 5, n_cron)
    E = np.minimum(df["number_emergency"].to_numpy(), 4)
    return L + A + C + E


# ---------------------------------------------------------------------------
# Métricas
# ---------------------------------------------------------------------------


def metricas_ranking(y, p) -> dict:
    """Métricas que no dependen del umbral."""
    return {
        "pr_auc": average_precision_score(y, p),
        "roc_auc": roc_auc_score(y, p),
    }


def umbral_max_fbeta(y, p, beta: float = 2.0) -> float:
    """Umbral que maximiza F-beta sobre (y, p). Se debe calcular con datos de
    entrenamiento (o de un split interno), nunca con el conjunto que se evalúa."""
    prec, rec, thr = precision_recall_curve(y, p)
    prec, rec = prec[:-1], rec[:-1]
    b2 = beta ** 2
    f = (1 + b2) * prec * rec / np.clip(b2 * prec + rec, 1e-12, None)
    return float(thr[np.nanargmax(f)])


def metricas_umbral(y, p, umbral: float) -> dict:
    y = np.asarray(y)
    pred = (np.asarray(p) >= umbral).astype(int)
    tp = int(((pred == 1) & (y == 1)).sum()); fp = int(((pred == 1) & (y == 0)).sum())
    fn = int(((pred == 0) & (y == 1)).sum()); tn = int(((pred == 0) & (y == 0)).sum())
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "umbral": umbral,
        "recall": recall,
        "precision": precision,
        "f1": f1,
        "f2": fbeta_score(y, pred, beta=2.0, zero_division=0.0),
        "especificidad": tn / (tn + fp) if tn + fp else 0.0,
        "pct_marcados": pred.mean(),
        "tp": tp, "fp": fp, "fn": fn, "tn": tn,
    }


def recall_a_capacidad(y, p, capacidad: float = 0.20) -> dict:
    """Si solo se puede hacer seguimiento al `capacidad` x 100 % de pacientes de
    mayor riesgo: qué fracción de los reingresos se captura y qué precisión hay."""
    y = np.asarray(y); p = np.asarray(p)
    n = int(np.ceil(capacidad * len(p)))
    top = np.argsort(-p, kind="stable")[:n]
    tp = y[top].sum()
    return {"capacidad": capacidad, "recall_cap": tp / y.sum(), "precision_cap": tp / n}


def brier(y, p) -> float:
    return brier_score_loss(y, p)
