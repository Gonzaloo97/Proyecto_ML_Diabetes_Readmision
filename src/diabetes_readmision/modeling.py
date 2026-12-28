"""Protocolo de modelado: split por paciente, validación cruzada, pipeline,
baselines y métricas.

Protocolo (acordado con el profesor):
- Test final: 20 % de los PACIENTES, apartado una vez con semilla fija y
  guardado en `splits/test_patient_nbr.csv`. No se usa hasta la evaluación final.
- Validación: `StratifiedGroupKFold` por `patient_nbr`, 5 folds x 5 semillas
  (25 evaluaciones) sobre el 80 % restante.
- Todo el preprocesado va dentro de un `Pipeline`, así que se ajusta solo con
  el train de cada fold (sin fuga). Esto incluye la agrupación de categorías
  raras: el dataset de modelado se genera con
  `cargar_dataset_modelado`, que NO agrupa raras, y la agrupación la hace
  `AgrupadorRaras` dentro del pipeline.
"""

from __future__ import annotations

import numpy as np
from sklearn.linear_model import LogisticRegression as _LR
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
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, OrdinalEncoder, StandardScaler

from diabetes_readmision import variables as V
from diabetes_readmision.cleaning import COLUMNAS_CATEGORICAS_PARA_AGRUPAR_RARAS as COLUMNAS_RARAS

SEMILLA_TEST = 2026
SEMILLAS_CV = (0, 1, 2, 3, 4)
N_FOLDS = 5

# ---------------------------------------------------------------------------
# Datos
# ---------------------------------------------------------------------------


def cargar_dataset_modelado(ruta_csv: str, ruta_ids: str) -> pd.DataFrame:
    """Dataset limpio para MODELAR: el mismo pipeline de limpieza que el EDA,
    pero sin la agrupación de categorías raras por frecuencia (umbral 0 %),
    que pasa al pipeline de cada fold para no usar frecuencias del test.
    Siguen aplicándose los pasos que no dependen de frecuencias: NaN ->
    "Desconocida" y la fusión de "Other" con "Otras"."""
    from diabetes_readmision.cleaning import cargar_mapas_ids, limpiar_dataset
    return limpiar_dataset(pd.read_csv(ruta_csv), cargar_mapas_ids(ruta_ids), umbral_raras_pct=0.0)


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


class AgrupadorRaras(BaseEstimator, TransformerMixin):
    """Agrupa en "Otras" las categorías con menos del `umbral` (fracción) de
    las filas, aprendiendo cuáles son raras SOLO con los datos de `fit`.

    Sustituye al paso de `cleaning.agrupar_desconocidas_y_raras` que calculaba
    el umbral con todo el dataset (pequeña fuga de frecuencias del test).
    "Desconocida" nunca se agrupa. Una categoría que no aparezca en `fit`
    (vista por primera vez en validación o test) también pasa a "Otras".
    """

    def __init__(self, columnas=COLUMNAS_RARAS, umbral: float = 0.01):
        self.columnas = columnas
        self.umbral = umbral

    def fit(self, X, y=None):
        self.cols_ = [c for c in self.columnas if c in X.columns]
        self.frecuentes_ = {}
        for c in self.cols_:
            f = X[c].value_counts(normalize=True)
            self.frecuentes_[c] = set(f[f >= self.umbral].index) | {"Desconocida"}
        self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        return self

    def transform(self, X):
        X = X.copy()
        for c in self.cols_:
            X[c] = X[c].where(X[c].isin(self.frecuentes_[c]), "Otras")
        return X

    def get_feature_names_out(self, input_features=None):
        return self.feature_names_in_


def preprocesador(columnas, lineal: bool = True, min_frecuencia: int = 50, agrupar_raras: bool = True):
    """Preprocesado para una lista de columnas (se ajusta dentro de cada fold).

    - (opcional, por defecto) categorías raras (<1 % en el train del fold) de
      race, payer_code, medical_specialty, admission_source_id y
      admission_type_id -> "Otras", con `AgrupadorRaras`
    - edad -> ordinal 0..9
    - recuentos asimétricos -> log1p (solo modelos lineales)
    - numéricas -> escaladas (solo modelos lineales)
    - categóricas -> one-hot; las categorías con menos de `min_frecuencia` filas
      en el train del fold se agrupan en una columna "infrecuente" (se calcula
      dentro del fold, sin fuga).
    """
    ct = _column_transformer(columnas, lineal, min_frecuencia)
    if not agrupar_raras:
        return ct
    return Pipeline([("raras", AgrupadorRaras()), ("ct", ct)])


def preprocesador_ordinal(columnas):
    """Preprocesado para el HGB con categóricas nativas: categorías raras ->
    "Otras" (ajustado en el fold), edad ordinal, numéricas sin transformar y
    categóricas codificadas como enteros. Devuelve (preprocesador, máscara de
    columnas categóricas para `categorical_features`)."""
    edad, asim, num, cat = V.tipos(columnas)
    ct = ColumnTransformer([
        ("edad", OrdinalEncoder(categories=[V.ORDEN_EDAD]), edad),
        ("resto", "passthrough", asim + num),
        ("cat", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=np.nan,
                               encoded_missing_value=np.nan), cat),
    ], verbose_feature_names_out=False)
    mascara = [False] * (len(edad) + len(asim) + len(num)) + [True] * len(cat)
    return Pipeline([("raras", AgrupadorRaras()), ("ct", ct)]), mascara


def _column_transformer(columnas, lineal, min_frecuencia):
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


def recall_a_capacidad(y, p, capacidad: float = 0.20, semilla: int = 0) -> dict:
    """Si solo se puede hacer seguimiento al `capacidad` x 100 % de pacientes de
    mayor riesgo: qué fracción de los reingresos se captura y qué precisión hay.

    Los empates en `p` (frecuentes en reglas como "nº de hospitalizaciones
    previas") se rompen al azar con una semilla fija, no por el orden de las
    filas, que haría depender el resultado de cómo está ordenado el fichero.
    """
    y = np.asarray(y); p = np.asarray(p)
    n = int(np.ceil(capacidad * len(p)))
    desempate = np.random.default_rng(semilla).random(len(p))
    top = np.lexsort((desempate, -p))[:n]
    tp = y[top].sum()
    return {"capacidad": capacidad, "recall_cap": tp / y.sum(), "precision_cap": tp / n}


def brier(y, p) -> float:
    return brier_score_loss(y, p)


# ---------------------------------------------------------------------------
# Calibración (movidas aquí desde experiments/3_caracteristicas sin cambios)
# ---------------------------------------------------------------------------
# pendiente_calibracion: pendiente de una regresión logística de y sobre el
#   logit de p. 1 = bien calibrado; < 1 = probabilidades demasiado extremas;
#   > 1 = demasiado comprimidas.
# ece: error de calibración esperado. Ordena las predicciones, las parte en 10
#   grupos de igual tamaño y promedia |media de p - tasa real| en cada grupo.

def pendiente_calibracion(y, p):
    z = np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6)))
    return _LR(C=1e6, max_iter=1000).fit(z.reshape(-1, 1), y).coef_[0, 0]


def ece(y, p, n=10):
    """ECE con 10 intervalos de igual frecuencia."""
    bins = np.array_split(np.argsort(p), n)
    return sum(len(b) / len(p) * abs(p[b].mean() - y[b].mean()) for b in bins)



# ---------------------------------------------------------------------------
# Carga del conjunto de desarrollo (train), movida desde experiments/4_ebm_catboost
# ---------------------------------------------------------------------------

def cargar_train(ruta_raw):
    limpio = cargar_dataset_modelado(f"{ruta_raw}/diabetic_data.csv", f"{ruta_raw}/IDS_mapping.csv")
    train, _ = dividir(limpio, separar_test(limpio))  # el test no se vuelve a tocar
    return train
