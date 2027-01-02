"""Protocolo de modelado: datos, partición por paciente, validación cruzada,
preprocesado y métricas.

Resumen del protocolo
---------------------
- Test: el 20 % de los PACIENTES, apartado una sola vez y guardado en
  `splits/test_patient_nbr.csv`. Todos los experimentos leen ese fichero
  (`cargar_train`), así nunca se genera por accidente otra partición.
- Validación: StratifiedGroupKFold por paciente, 5 folds x 5 semillas
  (25 evaluaciones) sobre el 80 % restante (el "conjunto de desarrollo").
- Todo el preprocesado va dentro de un Pipeline: se ajusta solo con el train
  de cada fold, así la validación no influye en él (sin fuga de información).
"""
import os
import time

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, brier_score_loss, confusion_matrix,
                             fbeta_score, precision_recall_curve, roc_auc_score)
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, OrdinalEncoder, StandardScaler

from diabetes_readmision import variables as V
from diabetes_readmision.cleaning import COLUMNAS_CATEGORICAS_PARA_AGRUPAR_RARAS, cargar_mapas_ids, limpiar_dataset

SEMILLA_TEST = 2026          # semilla con la que se generó la partición de test
SEMILLAS_CV = (0, 1, 2, 3, 4)
N_FOLDS = 5

RAIZ_PROYECTO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
RUTA_SPLIT_TEST = os.path.join(RAIZ_PROYECTO, "splits", "test_patient_nbr.csv")


# ===========================================================================
# 1. Datos
# ===========================================================================

def cargar_dataset_modelado(ruta_csv, ruta_ids):
    """Dataset limpio para modelar (el mismo que guarda el notebook 02).

    Usa la limpieza del EDA con umbral_raras_pct=0.0: NO agrupa todavía las
    categorías poco frecuentes, porque eso se aprende dentro de cada fold
    (AgrupadorRaras, más abajo)."""
    return limpiar_dataset(pd.read_csv(ruta_csv), cargar_mapas_ids(ruta_ids), umbral_raras_pct=0.0)


def pacientes_test_guardados(ruta=RUTA_SPLIT_TEST):
    """patient_nbr de los pacientes del test, leídos del fichero guardado."""
    return pd.read_csv(ruta)["patient_nbr"].to_numpy()


def separar_test(df, semilla=SEMILLA_TEST):
    """Cómo se GENERÓ la partición de test (solo se usó una vez, para crear
    splits/test_patient_nbr.csv). StratifiedGroupKFold con 5 particiones:
    la primera es el test (≈ 20 % de los pacientes), estratificada por el
    target y sin repartir los encuentros de un paciente entre train y test.
    Los experimentos NO llaman a esta función: leen el fichero guardado."""
    sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=semilla)
    _, idx_test = next(sgkf.split(df, df[V.TARGET], groups=df[V.GRUPO]))
    return np.sort(df.iloc[idx_test][V.GRUPO].unique())


def dividir(df, pacientes_test):
    """Separa df en (train, test) según la lista de pacientes del test."""
    es_test = df[V.GRUPO].isin(set(pacientes_test))
    train = df.loc[~es_test].reset_index(drop=True)
    test = df.loc[es_test].reset_index(drop=True)
    return train, test


def cargar_train(ruta_raw, ruta_split=RUTA_SPLIT_TEST):
    """Conjunto de desarrollo (train): dataset limpio sin los pacientes del test."""
    limpio = cargar_dataset_modelado(f"{ruta_raw}/diabetic_data.csv", f"{ruta_raw}/IDS_mapping.csv")
    train, _ = dividir(limpio, pacientes_test_guardados(ruta_split))   # el test no se usa
    return train


def folds_cv(train, semillas=SEMILLAS_CV, n_folds=N_FOLDS):
    """Lista de los 25 folds: (semilla, fold, índices de train, índices de validación).

    StratifiedGroupKFold: los encuentros de un paciente caen todos del mismo
    lado y la tasa de reingreso es parecida en cada fold. Cada semilla baraja
    a los pacientes de forma distinta."""
    folds = []
    for semilla in semillas:
        sgkf = StratifiedGroupKFold(n_splits=n_folds, shuffle=True, random_state=semilla)
        particiones = sgkf.split(train, train[V.TARGET], groups=train[V.GRUPO])
        for fold, (idx_train, idx_val) in enumerate(particiones):
            folds.append((semilla, fold, idx_train, idx_val))
    return folds


# ===========================================================================
# 2. Preprocesado (dentro del Pipeline)
# ===========================================================================

class AgrupadorRaras(BaseEstimator, TransformerMixin):
    """Agrupa en "Otras" las categorías con menos del 1 % de las filas.

    POR QUÉ ES UNA CLASE: tiene que APRENDER (en fit) qué categorías son
    raras usando solo el train del fold, y aplicar después (en transform) esa
    misma lista a la validación. Una función sin memoria no puede hacerlo, y
    calcular las frecuencias con todo el dataset sería una fuga de información.

    "Desconocida" nunca se agrupa. Una categoría que no apareció en fit pasa a "Otras".
    """

    def __init__(self, columnas=COLUMNAS_CATEGORICAS_PARA_AGRUPAR_RARAS, umbral=0.01):
        self.columnas = columnas
        self.umbral = umbral

    def fit(self, X, y=None):
        self.cols_ = [c for c in self.columnas if c in X.columns]
        self.frecuentes_ = {}
        for c in self.cols_:
            frecuencias = X[c].value_counts(normalize=True)
            self.frecuentes_[c] = set(frecuencias[frecuencias >= self.umbral].index) | {"Desconocida"}
        self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        return self

    def transform(self, X):
        X = X.copy()
        for c in self.cols_:
            X[c] = X[c].where(X[c].isin(self.frecuentes_[c]), "Otras")
        return X

    def get_feature_names_out(self, input_features=None):
        return self.feature_names_in_


def preprocesador(columnas, lineal=True, min_frecuencia=50):
    """Pipeline de preprocesado para una lista de columnas.

    1. AgrupadorRaras: categorías < 1 % -> "Otras" (aprendido en el fold).
    2. ColumnTransformer, según el tipo de cada columna (variables.tipos):
       - edad -> número 0..9
       - recuentos asimétricos -> log1p (solo si lineal=True)
       - edad, recuentos y numéricas -> estandarizadas (solo si lineal=True;
         los árboles no lo necesitan)
       - categóricas -> one-hot; las categorías con menos de `min_frecuencia`
         filas en el train del fold van a una columna "infrecuente".
    """
    edad, recuentos, numericas, categoricas = V.tipos(columnas)
    escalado = StandardScaler() if lineal else "passthrough"
    log1p = FunctionTransformer(np.log1p, feature_names_out="one-to-one") if lineal else "passthrough"

    pasos = []
    if edad:
        pasos.append(("edad", Pipeline([("ord", OrdinalEncoder(categories=[V.ORDEN_EDAD])), ("esc", escalado)]), edad))
    if recuentos:
        pasos.append(("recuentos", Pipeline([("log", log1p), ("esc", escalado)]), recuentos))
    if numericas:
        pasos.append(("numericas", escalado, numericas))
    if categoricas:
        one_hot = OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=min_frecuencia, sparse_output=False)
        pasos.append(("categoricas", one_hot, categoricas))

    columnas_transformadas = ColumnTransformer(pasos, verbose_feature_names_out=False)
    return Pipeline([("raras", AgrupadorRaras()), ("ct", columnas_transformadas)])


# ===========================================================================
# 3. Baseline sin entrenamiento
# ===========================================================================

FAMILIAS_CRONICAS = {"Circulatorio", "Respiratorio", "Diabetes", "Genitourinario", "Neoplasias"}


def puntuacion_lace_adaptada(df):
    """Regla clínica tipo LACE (van Walraven et al., 2010), ADAPTADA a las
    variables disponibles (no es el índice LACE validado):

    - L (días de estancia): 1->1, 2->2, 3->3, 4-6->4, 7-13->5, >=14->7
    - A (ingreso agudo): 3 puntos si el ingreso es Emergency o Urgent
    - C (comorbilidad, sustituto del índice de Charlson, que no está en los
      datos): nº de familias crónicas distintas en diag_1/2/3; >=4 -> 5 puntos
    - E (urgencias previas): number_emergency, con tope en 4
    """
    dias = df["time_in_hospital"].to_numpy()
    L = np.select([dias < 1, dias == 1, dias == 2, dias == 3, dias <= 6, dias <= 13], [0, 1, 2, 3, 4, 5], default=7)
    A = np.where(df["admission_type_id"].isin(["Emergency", "Urgent"]), 3, 0)
    diagnosticos = df[["diag_1_grupo", "diag_2_grupo", "diag_3_grupo"]].to_numpy()
    n_cronicas = np.array([len(set(fila) & FAMILIAS_CRONICAS) for fila in diagnosticos])
    C = np.where(n_cronicas >= 4, 5, n_cronicas)
    E = np.minimum(df["number_emergency"].to_numpy(), 4)
    return L + A + C + E


# ===========================================================================
# 4. Métricas
# ===========================================================================

def metricas_ranking(y, p):
    """Métricas que solo dependen del ORDEN de los pacientes (no del umbral).
    AP (PR-AUC): referencia del azar = prevalencia. ROC-AUC: azar = 0,5."""
    return {"pr_auc": average_precision_score(y, p), "roc_auc": roc_auc_score(y, p)}


def recall_a_capacidad(y, p, capacidad=0.20, semilla=0):
    """Escenario HIPOTÉTICO de evaluación: si se pudiera hacer seguimiento solo
    al `capacidad` x 100 % de los encuentros de mayor riesgo, ¿qué fracción de
    los reingresos se capturaría (recall) y con qué precisión?

    Los empates en p se rompen al azar con una semilla fija (no por el orden de
    las filas, que haría depender el resultado de cómo está ordenado el fichero)."""
    y = np.asarray(y)
    p = np.asarray(p)
    n_seleccionados = int(np.ceil(capacidad * len(p)))
    desempate = np.random.default_rng(semilla).random(len(p))
    orden = np.lexsort((desempate, -p))          # de mayor a menor riesgo
    seleccionados = orden[:n_seleccionados]
    reingresos_captados = y[seleccionados].sum()
    return {"capacidad": capacidad,
            "recall_cap": reingresos_captados / y.sum(),
            "precision_cap": reingresos_captados / n_seleccionados}


def umbral_max_fbeta(y, p, beta=2.0):
    """Umbral de probabilidad que maximiza F-beta (F2 da más peso al recall).
    Debe calcularse con datos de entrenamiento o de un split interno, nunca con
    los datos que se van a evaluar."""
    precision, recall, umbrales = precision_recall_curve(y, p)
    precision, recall = precision[:-1], recall[:-1]
    b2 = beta ** 2
    fbeta = (1 + b2) * precision * recall / np.clip(b2 * precision + recall, 1e-12, None)
    return float(umbrales[np.nanargmax(fbeta)])


def metricas_umbral(y, p, umbral):
    """Clasifica como "reingreso" si p >= umbral y calcula las métricas."""
    y = np.asarray(y)
    prediccion = (np.asarray(p) >= umbral).astype(int)
    tn, fp, fn, tp = (int(v) for v in confusion_matrix(y, prediccion, labels=[0, 1]).ravel())
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"umbral": umbral, "recall": recall, "precision": precision, "f1": f1,
            "f2": fbeta_score(y, prediccion, beta=2.0, zero_division=0.0),
            "especificidad": tn / (tn + fp) if tn + fp else 0.0,
            "pct_marcados": prediccion.mean(), "tp": tp, "fp": fp, "fn": fn, "tn": tn}


def brier(y, p):
    """Error cuadrático medio de las probabilidades (menor = mejor)."""
    return brier_score_loss(y, p)


def pendiente_calibracion(y, p):
    """Pendiente de una regresión logística de y sobre el logit de p.
    1 = bien calibrado; < 1 = probabilidades demasiado extremas; > 1 = demasiado comprimidas."""
    p_recortada = np.clip(p, 1e-6, 1 - 1e-6)
    logit = np.log(p_recortada / (1 - p_recortada))
    regresion = LogisticRegression(C=1e6, max_iter=1000).fit(logit.reshape(-1, 1), y)
    return regresion.coef_[0, 0]


def ece(y, p, n=10):
    """Error de calibración esperado: ordena las predicciones, las parte en 10
    grupos de igual tamaño y promedia |media de p − tasa real| en cada grupo."""
    grupos = np.array_split(np.argsort(p), n)
    return sum(len(g) / len(p) * abs(p[g].mean() - y[g].mean()) for g in grupos)


# ===========================================================================
# 5. Evaluación de un modelo en un fold (la usan todos los experimentos)
# ===========================================================================

def metricas_fold(y_train, p_train, y_val, p_val):
    """Todas las métricas de un fold a partir de probabilidades ya calculadas
    (en validación y en el propio train, para medir el sobreajuste).
    La usan evaluar_fold y la fase final (p. ej., CatBoost truncado en E1)."""
    fila = {**metricas_ranking(y_val, p_val),
            "pr_auc_train": metricas_ranking(y_train, p_train)["pr_auc"],
            **recall_a_capacidad(y_val, p_val, 0.20),
            "brier": brier(y_val, p_val),
            "pendiente_cal": pendiente_calibracion(y_val, p_val),
            "ece": ece(y_val, p_val),
            "media_p_menos_tasa": np.mean(p_val) - np.mean(y_val)}
    fila["brecha_train_val"] = fila["pr_auc_train"] - fila["pr_auc"]
    return fila


def evaluar_fold(pipeline, X_train, y_train, X_val, y_val):
    """Entrena `pipeline` con el train del fold y calcula todas las métricas en
    la validación. También predice sobre el propio train, para medir el
    sobreajuste (brecha = AP en train − AP en validación).

    Devuelve un diccionario con una fila de resultados."""
    inicio = time.time()
    pipeline.fit(X_train, y_train)                      # 1) entrenar (incluye el preprocesado)
    t_fit = time.time() - inicio

    inicio = time.time()
    p_val = pipeline.predict_proba(X_val)[:, 1]         # 2) probabilidad de reingreso en validación
    t_pred = time.time() - inicio
    p_train = pipeline.predict_proba(X_train)[:, 1]     #    y en el propio train

    fila = metricas_fold(y_train, p_train, y_val, p_val)  # 3) métricas
    brecha = fila.pop("brecha_train_val")                 # mismo orden de columnas que en
    fila.update({"t_fit_s": t_fit, "t_pred_s": t_pred,    # los CSV guardados de las fases 3-5
                 "brecha_train_val": brecha})
    return fila
