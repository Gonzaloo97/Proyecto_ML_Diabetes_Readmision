"""Definición de TODOS los modelos del proyecto.

Cada función devuelve un Pipeline SIN entrenar: preprocesado + modelo. El
entrenamiento (fit) se hace después, en cada fold (modeling.evaluar_fold).
Los hiperparámetros están en configuraciones.py.

Por qué todo va dentro del Pipeline: al llamar a pipeline.fit(X_train, y_train),
cada paso (agrupación de categorías raras, one-hot, escalado, SMOTENC) aprende
solo con el train del fold. La validación nunca influye en el preprocesado.

Índice
  1. Logística, Random Forest y HGB (entrada one-hot)          -> sklearn.Pipeline
  2. Formato "nativo" (sin one-hot) para EBM y CatBoost
  3. Última ronda: CatBoost (ablación), XGBoost y SMOTENC       -> imblearn.Pipeline
"""
import numpy as np
import pandas as pd
from imblearn import FunctionSampler
from imblearn.over_sampling import SMOTENC
from imblearn.pipeline import Pipeline as PipelineImb
from sklearn.base import BaseEstimator, ClassifierMixin, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder
from xgboost import XGBClassifier

import diabetes_readmision.variables as V
import diabetes_readmision.modeling as M
from diabetes_readmision.configuraciones import CATBOOST_OPTIMIZADO, XGB_AFRIDI

COLS = list(V.COMPACTO)                   # conjunto de referencia (24 variables)


# ===========================================================================
# 1. Modelos con entrada one-hot
# ===========================================================================
# M.preprocesador(columnas, lineal) = agrupación de raras + edad ordinal +
# one-hot; con lineal=True además log1p de los recuentos y estandarización.

def pipeline_logistica(columnas, params):
    """Regresión logística. Ejemplo: pipeline_logistica(COLS, CF.LR_ORIGINAL)."""
    return Pipeline([("pre", M.preprocesador(columnas, lineal=True)),
                     ("m", LogisticRegression(**params))])


def pipeline_random_forest(columnas, params, semilla=0):
    """Random Forest. Ejemplo: pipeline_random_forest(COLS, CF.RF_ORIGINAL)."""
    return Pipeline([("pre", M.preprocesador(columnas, lineal=False)),
                     ("m", RandomForestClassifier(**params, n_jobs=2, random_state=semilla))])


def pipeline_hgb(columnas, params, semilla=0):
    """HistGradientBoosting. Ejemplo: pipeline_hgb(COLS, CF.HGB_OPTIMIZADO)."""
    return Pipeline([("pre", M.preprocesador(columnas, lineal=False)),
                     ("m", HistGradientBoostingClassifier(**params, random_state=semilla))])


# ===========================================================================
# 2. Formato "nativo" para EBM y CatBoost (categóricas como texto, sin one-hot)
# ===========================================================================

def a_formato_nativo(X, columnas):
    """Edad -> 0..9; categóricas -> texto ("Desconocida" si falta); el resto igual."""
    _, _, _, categoricas = V.tipos(columnas)
    X = X[list(columnas)].copy()
    if V.EDAD in X:
        X[V.EDAD] = X[V.EDAD].map({tramo: i for i, tramo in enumerate(V.ORDEN_EDAD)}).astype(int)
    for c in categoricas:
        X[c] = X[c].astype(object).where(X[c].notna(), "Desconocida").astype(str)
    return X


def formato_nativo(columnas):
    """Paso de Pipeline que aplica a_formato_nativo (no aprende nada en fit)."""
    return FunctionTransformer(a_formato_nativo, kw_args={"columnas": list(columnas)})


# --- EBM ---------------------------------------------------------------------

def ebm(columnas, semilla=0, n_jobs=2, **params):
    """Explainable Boosting Machine. early_stopping_rounds=0: sin parada
    anticipada (que usaría una validación interna aleatoria POR FILAS, mezclando
    encuentros de un mismo paciente); entrena exactamente max_rounds."""
    from interpret.glassbox import ExplainableBoostingClassifier
    _, _, _, categoricas = V.tipos(columnas)
    tipos = ["nominal" if c in categoricas else "continuous" for c in columnas]
    opciones = dict(early_stopping_rounds=0, validation_size=0.15, outer_bags=8, inner_bags=0)
    opciones.update(params)
    modelo = ExplainableBoostingClassifier(feature_names=list(columnas), feature_types=tipos,
                                           random_state=semilla, n_jobs=n_jobs, **opciones)
    return Pipeline([("raras", M.AgrupadorRaras()), ("nativo", formato_nativo(columnas)), ("m", modelo)])


# --- CatBoost --------------------------------------------------------------------

class CatBoostNativo(ClassifierMixin, BaseEstimator):
    """CatBoost con categóricas nativas.

    POR QUÉ ES UNA CLASE: scikit-learn copia (clone) cada modelo antes de
    entrenarlo en un fold o en la búsqueda de hiperparámetros, y un
    CatBoostClassifier al que se le pasan las columnas categóricas NO se deja
    copiar (da error). Esta clase guarda solo los hiperparámetros y crea el
    CatBoostClassifier dentro de fit.

    No recibe ningún conjunto de validación (sin eval_set ni early stopping):
    entrena exactamente `iterations` árboles y nunca ve las etiquetas de
    validación, tampoco para codificar las categóricas."""

    def __init__(self, depth=6, learning_rate=0.05, iterations=800, l2_leaf_reg=3.0,
                 one_hot_max_size=2, random_seed=0, thread_count=2):
        self.depth = depth
        self.learning_rate = learning_rate
        self.iterations = iterations
        self.l2_leaf_reg = l2_leaf_reg
        self.one_hot_max_size = one_hot_max_size
        self.random_seed = random_seed
        self.thread_count = thread_count

    def fit(self, X, y):
        from catboost import CatBoostClassifier
        categoricas = [c for c in X.columns if not pd.api.types.is_numeric_dtype(X[c])]
        self.modelo_ = CatBoostClassifier(
            depth=self.depth, learning_rate=self.learning_rate, iterations=self.iterations,
            l2_leaf_reg=self.l2_leaf_reg, one_hot_max_size=self.one_hot_max_size,
            random_seed=self.random_seed, thread_count=self.thread_count, cat_features=categoricas,
            loss_function="Logloss", use_best_model=False, verbose=0, allow_writing_files=False)
        self.modelo_.fit(X, np.asarray(y))
        self.classes_ = self.modelo_.classes_
        return self

    def predict_proba(self, X):
        return self.modelo_.predict_proba(X)

    def predict(self, X):
        return self.modelo_.predict(X)


def catboost(columnas, semilla=0, n_jobs=2, **params):
    """CatBoost con categóricas nativas (fase 4)."""
    modelo = CatBoostNativo(random_seed=semilla, thread_count=n_jobs, **params)
    return Pipeline([("raras", M.AgrupadorRaras()), ("nativo", formato_nativo(columnas)), ("m", modelo)])


# ===========================================================================
# 3. Última ronda: ablación de CatBoost, XGBoost y SMOTENC
# ===========================================================================
# Se usa el Pipeline de imbalanced-learn porque admite pasos que REMUESTREAN
# (SMOTENC). Esos pasos solo actúan en fit, nunca al predecir la validación.

_, _, _, NOMINALES = V.tipos(COLS)
BINARIAS = ["a1cresult_medido", "max_glu_serum_medido"]
ENTERAS = [c for c in COLS if c not in NOMINALES + BINARIAS]     # edad, recuentos, numéricas
DERIVADAS = {"a1cresult_medido": "A1Cresult", "max_glu_serum_medido": "max_glu_serum"}


def smotenc_revisado(X, y, ratio="auto", random_state=0):
    """SMOTENC con las decisiones de preprocesado revisadas (el que se evaluó):

    1. Las variables enteras se estandarizan con la media y la desviación del
       train del fold para buscar vecinos e interpolar, y después se deshace el
       escalado (imblearn las usa SIN escalar, y las de más rango dominaban).
    2. Los indicadores *_medido no se sintetizan: se recalculan a partir de su
       categoría, así ningún registro sintético es incoherente.
    3. Los enteros se redondean de forma estocástica (sube con probabilidad
       igual a la parte decimal), que conserva la media, y se recortan al rango.
    """
    X = X.drop(columns=list(DERIVADAS))
    media, desviacion = X[ENTERAS].mean(), X[ENTERAS].std().replace(0, 1)
    minimo, maximo = X[ENTERAS].min(), X[ENTERAS].max()

    X_escalado = X.copy()
    X_escalado[ENTERAS] = (X[ENTERAS] - media) / desviacion
    smote = SMOTENC(categorical_features=NOMINALES, sampling_strategy=ratio, k_neighbors=5, random_state=random_state)
    X_nuevo, y_nuevo = smote.fit_resample(X_escalado, y)

    X_nuevo = X_nuevo.copy()
    valores = X_nuevo[ENTERAS] * desviacion + media                       # deshacer el escalado
    rng = np.random.default_rng(random_state)
    parte_entera = np.floor(valores)
    valores = parte_entera + (rng.random(valores.shape) < (valores - parte_entera))   # redondeo estocástico
    X_nuevo[ENTERAS] = valores.clip(minimo, maximo, axis=1).astype(int)
    for indicador, categoria in DERIVADAS.items():
        X_nuevo[indicador] = (X_nuevo[categoria] != "No medido").astype(int)
    return X_nuevo[COLS], y_nuevo


def paso_smotenc_revisado(ratio, semilla):
    """Paso de Pipeline (imblearn) que aplica smotenc_revisado solo en fit."""
    return FunctionSampler(func=smotenc_revisado, kw_args={"ratio": ratio, "random_state": semilla}, validate=False)


class RedondeoEnteros(BaseEstimator, TransformerMixin):
    """Tras el SMOTENC por defecto: redondea los enteros y los RECORTA al rango
    (mínimo y máximo) visto en el train del fold; las binarias pasan a int.

    POR QUÉ ES UNA CLASE: el rango se aprende en fit con el train del fold
    (igual que AgrupadorRaras), y transform lo aplica después. Una función sin
    fit no podría recordarlo. En las filas reales no cambia nada (ya son
    enteras y están dentro del rango); solo actúa sobre las sintéticas."""

    def fit(self, X, y=None):
        self.minimo_ = X[ENTERAS].min()
        self.maximo_ = X[ENTERAS].max()
        return self

    def transform(self, X):
        X = X.copy()
        X[ENTERAS] = X[ENTERAS].round().clip(self.minimo_, self.maximo_, axis=1).astype(int)
        for c in BINARIAS:
            X[c] = X[c].astype(int)
        return X


def pasos_smotenc_por_defecto(ratio, semilla):
    """SMOTENC por defecto de imblearn (continuas sin escalar, indicadores
    sintetizados por separado). Solo se usó como DIAGNÓSTICO."""
    smote = SMOTENC(categorical_features=NOMINALES + BINARIAS, sampling_strategy=ratio,
                    k_neighbors=5, random_state=semilla)
    return [("smotenc", smote), ("redondeo", RedondeoEnteros())]


def onehot_nativo(min_frecuencia=50):
    """One-hot de las nominales sobre el formato nativo (el resto pasa tal cual).
    Mismo criterio que el HGB: min_frequency=50; categorías nuevas -> infrecuentes."""
    one_hot = OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=min_frecuencia, sparse_output=False)
    return ColumnTransformer([("cat", one_hot, NOMINALES)], remainder="passthrough", verbose_feature_names_out=False)


def primeros_pasos(semilla, smotenc=None, ratio="auto"):
    """Pasos comunes: agrupar raras -> formato nativo -> (SMOTENC opcional).
    smotenc: None | "revisado" | "por_defecto"."""
    pasos = [("raras", M.AgrupadorRaras()), ("nativo", formato_nativo(COLS))]
    if smotenc == "revisado":
        pasos.append(("smotenc", paso_smotenc_revisado(ratio, semilla)))
    elif smotenc == "por_defecto":
        pasos += pasos_smotenc_por_defecto(ratio, semilla)
    return pasos


# --- CatBoost: variantes de la ablación -------------------------------------------

def catboost_nativo(semilla, smote=False, n_jobs=2, ratio="auto"):
    """CatBoost optimizado con categóricas nativas (referencia); smote=True añade SMOTENC revisado."""
    modelo = CatBoostNativo(random_seed=semilla, thread_count=n_jobs, **CATBOOST_OPTIMIZADO)
    return PipelineImb(primeros_pasos(semilla, "revisado" if smote else None, ratio) + [("m", modelo)])


def catboost_onehot_interno(semilla, n_jobs=2):
    """Mismos hiperparámetros, pero one_hot_max_size=255: CatBoost hace one-hot
    de todas las categóricas (sin estadísticas del target ni combinaciones)."""
    params = dict(CATBOOST_OPTIMIZADO, one_hot_max_size=255)
    return PipelineImb(primeros_pasos(semilla) + [("m", CatBoostNativo(random_seed=semilla, thread_count=n_jobs, **params))])


def catboost_onehot_externo(semilla, n_jobs=2):
    """Mismos hiperparámetros, recibiendo la misma matriz one-hot que el HGB.
    Sin categóricas, CatBoostClassifier se puede usar directamente."""
    from catboost import CatBoostClassifier
    params = {k: v for k, v in CATBOOST_OPTIMIZADO.items() if k != "one_hot_max_size"}
    modelo = CatBoostClassifier(**params, random_seed=semilla, thread_count=n_jobs, loss_function="Logloss",
                                use_best_model=False, verbose=0, allow_writing_files=False)
    return PipelineImb(primeros_pasos(semilla) + [("ohe", onehot_nativo()), ("m", modelo)])


# --- XGBoost -------------------------------------------------------------------------

class XGBoostPesoEnFold(XGBClassifier):
    """XGBClassifier que calcula scale_pos_weight DENTRO de fit, con la y que
    recibe: negativos / positivos del train del fold.

    POR QUÉ ES UNA CLASE: en la búsqueda de hiperparámetros, RandomizedSearchCV
    entrena el pipeline en folds internos que no conocemos de antemano. Si el
    peso se fijara al construir el modelo, se calcularía con el train completo
    (información de fuera del fold interno). Calcularlo en fit garantiza que
    cada entrenamiento usa solo su propia y."""

    def fit(self, X, y, **kwargs):
        self.set_params(scale_pos_weight=peso_clase_positiva(y))
        return super().fit(X, y, **kwargs)


def xgboost(semilla, estrategia="ninguna", n_jobs=2, **params):
    """XGBoost con una aproximación a la configuración de Afridi et al. (2026)
    y entrada one-hot.

    estrategia:
      "ninguna"         sin tratamiento del desbalance
      "peso"            scale_pos_weight = negativos / positivos, calculado en
                        cada fit con el train del fold (XGBoostPesoEnFold)
      "smotenc"         SMOTENC revisado hasta igualar las clases (1:1)
      "smotenc30"       SMOTENC revisado hasta que la minoría sea el 30 % de la mayoría
      "smotenc_ingenuo" SMOTENC por defecto de imblearn (diagnóstico)
    """
    opciones = dict(XGB_AFRIDI)
    opciones.update(params)
    clase = XGBoostPesoEnFold if estrategia == "peso" else XGBClassifier
    modelo = clase(**opciones, tree_method="hist", random_state=semilla, n_jobs=n_jobs, eval_metric="logloss")

    smotenc = {"smotenc": "revisado", "smotenc30": "revisado", "smotenc_ingenuo": "por_defecto"}.get(estrategia)
    ratio = 0.3 if estrategia == "smotenc30" else "auto"
    return PipelineImb(primeros_pasos(semilla, smotenc, ratio) + [("ohe", onehot_nativo()), ("m", modelo)])


def peso_clase_positiva(y_train):
    """scale_pos_weight de la estrategia "peso": negativos / positivos del train del fold."""
    y_train = np.asarray(y_train)
    return (y_train == 0).sum() / max((y_train == 1).sum(), 1)
