"""Definición de TODOS los modelos del proyecto (dónde se construye cada uno).

Cada función devuelve un Pipeline sin entrenar: preprocesado + modelo. El
entrenamiento (fit) se hace después, dentro de cada fold, en los scripts de
experiments/. Los hiperparámetros están en configuraciones.py.

Idea clave: TODO el preprocesado (agrupación de categorías raras, one-hot,
escalado, SMOTENC) va DENTRO del Pipeline. Así, cuando se llama a
pipeline.fit(X_train, y_train), cada paso aprende solo con el train del fold,
y la validación nunca influye en el preprocesado (sin fuga de información).

Modelos:
- pipeline_logistica, pipeline_random_forest, pipeline_hgb  -> entrada one-hot
- ebm, catboost (formato "nativo": categóricas como texto, sin one-hot)
- catboost_nativo / catboost_onehot_interno / catboost_onehot_externo (ablación)
- xgboost (configuración de Afridi et al.; con o sin pesos / SMOTENC)

El código de EBM, CatBoost, XGBoost y SMOTENC procede sin cambios de lógica de
experiments/mc_modelos.py y experiments/ur_modelos.py (rama modelado); solo se
han unido en un fichero y comentado.
"""
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

import diabetes_readmision.variables as V
import diabetes_readmision.modeling as M
from diabetes_readmision.configuraciones import CATBOOST_OPTIMIZADO, XGB_AFRIDI


# ===========================================================================
# 1. Modelos con entrada one-hot: regresión logística, Random Forest y HGB
# ===========================================================================
# M.preprocesador(columnas, lineal) construye: agrupación de categorías raras
# (aprendida en el fold) + edad ordinal + one-hot de las categóricas; si
# lineal=True, además log1p de los recuentos y estandarización (la logística
# lo necesita; los árboles no).

def pipeline_logistica(columnas, params):
    """Regresión logística, p. ej. params = configuraciones.LR_ORIGINAL."""
    return Pipeline([("pre", M.preprocesador(columnas, lineal=True)),
                     ("m", LogisticRegression(**params))])


def pipeline_random_forest(columnas, params, semilla=0):
    """Random Forest, p. ej. params = configuraciones.RF_ORIGINAL."""
    return Pipeline([("pre", M.preprocesador(columnas, lineal=False)),
                     ("m", RandomForestClassifier(**params, n_jobs=2, random_state=semilla))])


def pipeline_hgb(columnas, params, semilla=0):
    """HistGradientBoosting, p. ej. params = configuraciones.HGB_OPTIMIZADO."""
    return Pipeline([("pre", M.preprocesador(columnas, lineal=False)),
                     ("m", HistGradientBoostingClassifier(**params, random_state=semilla))])


# ===========================================================================
# 2. Formato "nativo" (sin one-hot) para EBM y CatBoost
# ===========================================================================

class FormatoNativo(BaseEstimator):
    """Edad -> 0..9; categóricas -> texto (NaN -> 'Desconocida'); resto numérico.
    Es una clase (y no una función) porque scikit-learn exige que cada paso de
    un Pipeline tenga fit y transform."""

    def __init__(self, columnas):
        self.columnas = columnas

    def fit(self, X, y=None):
        e, a, n, c = V.tipos(self.columnas)
        self.cat_ = c
        self.orden_ = list(self.columnas)
        return self

    def transform(self, X):
        X = X[self.orden_].copy()
        if V.EDAD in X:
            X[V.EDAD] = X[V.EDAD].map({t: i for i, t in enumerate(V.ORDEN_EDAD)}).astype(int)
        for c in self.cat_:
            X[c] = X[c].astype(object).where(X[c].notna(), "Desconocida").astype(str)
        return X

    def fit_transform(self, X, y=None):
        return self.fit(X, y).transform(X)


def pipeline_nativo(modelo, columnas):
    return Pipeline([("raras", M.AgrupadorRaras()), ("nativo", FormatoNativo(columnas)), ("m", modelo)])


# --- EBM (Explainable Boosting Machine) ----------------------------------------

def tipos_ebm(columnas):
    _, _, _, cat = V.tipos(columnas)
    return ["nominal" if c in cat else "continuous" for c in columnas]


def ebm(columnas, semilla=0, n_jobs=2, **params):
    """EBM sin early stopping (early_stopping_rounds=0): entrena exactamente
    max_rounds. El bagging externo (outer_bags) solo submuestrea filas."""
    from interpret.glassbox import ExplainableBoostingClassifier
    base = dict(early_stopping_rounds=0, validation_size=0.15, outer_bags=8, inner_bags=0)
    base.update(params)
    m = ExplainableBoostingClassifier(feature_names=list(columnas), feature_types=tipos_ebm(columnas),
                                      random_state=semilla, n_jobs=n_jobs, **base)
    return pipeline_nativo(m, columnas)


# --- CatBoost ---------------------------------------------------------------------

class CatBoostNativo(ClassifierMixin, BaseEstimator):
    """Envoltorio de CatBoost. Hace falta porque scikit-learn no puede copiar
    (clone) un CatBoostClassifier al que se le pasan las categóricas. Crea el
    modelo en fit; las categóricas son las columnas de texto. Entrena exactamente
    `iterations` árboles: sin eval_set ni early stopping, así que la validación
    nunca se ve (tampoco para las codificaciones de categóricas)."""

    def __init__(self, depth=6, learning_rate=0.05, iterations=800, l2_leaf_reg=3.0,
                 one_hot_max_size=2, random_seed=0, thread_count=2):
        self.depth = depth; self.learning_rate = learning_rate; self.iterations = iterations
        self.l2_leaf_reg = l2_leaf_reg; self.one_hot_max_size = one_hot_max_size
        self.random_seed = random_seed; self.thread_count = thread_count

    def fit(self, X, y):
        from catboost import CatBoostClassifier
        cat = [c for c in X.columns if not pd.api.types.is_numeric_dtype(X[c])]
        self.modelo_ = CatBoostClassifier(
            depth=self.depth, learning_rate=self.learning_rate, iterations=self.iterations,
            l2_leaf_reg=self.l2_leaf_reg, one_hot_max_size=self.one_hot_max_size,
            random_seed=self.random_seed, thread_count=self.thread_count, cat_features=cat,
            loss_function="Logloss", use_best_model=False, verbose=0, allow_writing_files=False)
        self.modelo_.fit(X, np.asarray(y))  # sin eval_set: validación nunca vista
        self.classes_ = self.modelo_.classes_
        return self

    def predict_proba(self, X):
        return self.modelo_.predict_proba(X)

    def predict(self, X):
        return self.modelo_.predict(X)


def catboost(columnas, semilla=0, n_jobs=2, **params):
    return pipeline_nativo(CatBoostNativo(random_seed=semilla, thread_count=n_jobs, **params), columnas)


# ===========================================================================
# 3. Última ronda: ablación de CatBoost, XGBoost y SMOTENC
# ===========================================================================
# Se usa el Pipeline de imbalanced-learn porque permite pasos que remuestrean
# (SMOTENC): esos pasos solo actúan en fit, nunca al predecir.
from imblearn.pipeline import Pipeline as PipelineImb  # noqa: E402

COLS = list(V.COMPACTO)
_, _, _, NOMINALES = V.tipos(COLS)
BINARIAS = ["a1cresult_medido", "max_glu_serum_medido"]
CATEGORICAS_SMOTENC = NOMINALES + BINARIAS
ENTERAS = [c for c in COLS if c not in CATEGORICAS_SMOTENC]   # edad, recuentos, numéricas


class Redondeo(BaseEstimator, TransformerMixin):
    """Tras el SMOTENC 'ingenuo': enteros al entero más próximo dentro del rango
    visto en fit. Sin efecto sobre filas reales (ya son enteras)."""

    def fit(self, X, y=None):
        self.min_ = X[ENTERAS].min(); self.max_ = X[ENTERAS].max()
        return self

    def transform(self, X):
        X = X.copy()
        X[ENTERAS] = X[ENTERAS].round().clip(self.min_, self.max_, axis=1).astype(int)
        for c in BINARIAS:
            X[c] = X[c].astype(int)
        return X


def smotenc(semilla, ratio="auto"):
    """SMOTENC 'ingenuo' (por defecto de imblearn): continuas SIN escalar al buscar
    vecinos e indicadores *_medido como categóricas independientes. Solo diagnóstico."""
    from imblearn.over_sampling import SMOTENC
    return SMOTENC(categorical_features=CATEGORICAS_SMOTENC, sampling_strategy=ratio,
                   k_neighbors=5, random_state=semilla)


DERIVADAS = {"a1cresult_medido": "A1Cresult", "max_glu_serum_medido": "max_glu_serum"}


class SMOTENCCuidado(BaseEstimator):
    """SMOTENC revisado (el que se evaluó):
    1. Continuas estandarizadas con media y desviación del train del fold para
       buscar vecinos e interpolar; después se deshace el escalado.
    2. Los indicadores *_medido no se sintetizan: se recalculan desde su
       categoría, así nunca hay registros incoherentes.
    3. Redondeo estocástico de enteros (conserva la media) y recorte al rango.
    Solo actúa en fit_resample (dentro del train del fold)."""

    def __init__(self, ratio="auto", k_neighbors=5, random_state=0):
        self.ratio = ratio; self.k_neighbors = k_neighbors; self.random_state = random_state

    def fit_resample(self, X, y):
        from imblearn.over_sampling import SMOTENC
        X = X.drop(columns=list(DERIVADAS))
        cont = [c for c in ENTERAS]
        mu, sd = X[cont].mean(), X[cont].std().replace(0, 1)
        lo, hi = X[cont].min(), X[cont].max()
        Xs = X.copy(); Xs[cont] = (X[cont] - mu) / sd
        sm = SMOTENC(categorical_features=NOMINALES, sampling_strategy=self.ratio,
                     k_neighbors=self.k_neighbors, random_state=self.random_state)
        Xr, yr = sm.fit_resample(Xs, y)
        Xr = Xr.copy()
        v = Xr[cont] * sd + mu
        rng = np.random.default_rng(self.random_state)
        piso = np.floor(v)
        v = piso + (rng.random(v.shape) < (v - piso))
        Xr[cont] = v.clip(lo, hi, axis=1).astype(int)
        for ind, cat in DERIVADAS.items():
            Xr[ind] = (Xr[cat] != "No medido").astype(int)
        return Xr[[c for c in COLS]], yr


def onehot_nativo(min_frecuencia=50):
    """One-hot de las nominales sobre el formato nativo (enteros pasan tal cual).
    Mismo criterio que el HGB: min_frequency=50, desconocidas -> infrecuentes."""
    return ColumnTransformer(
        [("cat", OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=min_frecuencia,
                               sparse_output=False), NOMINALES)],
        remainder="passthrough", verbose_feature_names_out=False)


def _base(semilla, con_smotenc, ratio="auto"):
    """Primeros pasos comunes. con_smotenc: False | 'ingenuo' | True (revisado)."""
    pasos = [("raras", M.AgrupadorRaras()), ("nativo", FormatoNativo(COLS))]
    if con_smotenc == "ingenuo":
        pasos += [("smotenc", smotenc(semilla, ratio)), ("redondeo", Redondeo())]
    elif con_smotenc:
        pasos += [("smotenc", SMOTENCCuidado(ratio=ratio, random_state=semilla))]
    return pasos


# --- CatBoost: variantes de la ablación -------------------------------------------

CATBOOST_OPT = CATBOOST_OPTIMIZADO   # nombre histórico


def catboost_nativo(semilla, smote=False, n_jobs=2, ratio="auto"):
    return PipelineImb(_base(semilla, smote, ratio) + [("m", CatBoostNativo(random_seed=semilla, thread_count=n_jobs, **CATBOOST_OPT))])


def catboost_onehot_interno(semilla, n_jobs=2):
    """one_hot_max_size=255: CatBoost hace one-hot de todas las categóricas y no
    usa target statistics ni combinaciones de categóricas."""
    p = dict(CATBOOST_OPT, one_hot_max_size=255)
    return PipelineImb(_base(semilla, False) + [("m", CatBoostNativo(random_seed=semilla, thread_count=n_jobs, **p))])


class CatBoostNumerico(CatBoostNativo):
    """CatBoost sin categóricas: recibe la matriz one-hot ya numérica."""

    def fit(self, X, y):
        from catboost import CatBoostClassifier
        p = {k: getattr(self, k) for k in ("depth", "learning_rate", "iterations", "l2_leaf_reg", "random_seed", "thread_count")}
        self.modelo_ = CatBoostClassifier(**p, loss_function="Logloss", use_best_model=False,
                                          verbose=0, allow_writing_files=False)
        self.modelo_.fit(np.asarray(X, dtype=float), np.asarray(y))
        self.classes_ = self.modelo_.classes_
        return self

    def predict_proba(self, X):
        return self.modelo_.predict_proba(np.asarray(X, dtype=float))


def catboost_onehot_externo(semilla, n_jobs=2):
    """Misma entrada one-hot que el HGB (min_frequency=50), mismos hiperparámetros."""
    p = {k: v for k, v in CATBOOST_OPT.items() if k != "one_hot_max_size"}
    return PipelineImb(_base(semilla, False) + [("ohe", onehot_nativo()),
                                                ("m", CatBoostNumerico(random_seed=semilla, thread_count=n_jobs, **p))])


# --- XGBoost -------------------------------------------------------------------------

def xgboost(semilla, estrategia="ninguna", n_jobs=2, **params):
    """estrategia: 'ninguna' | 'peso' (scale_pos_weight = negativos/positivos del
    train del fold) | 'smotenc' (1:1, revisado) | 'smotenc30' (minoría = 0,3 x
    mayoría) | 'smotenc_ingenuo' (diagnóstico)."""
    from xgboost import XGBClassifier

    # Subclase mínima: calcula el peso con la y del fold dentro de fit y pasa
    # los datos a float (el one-hot devuelve un array mixto).
    class XGBFold(XGBClassifier):
        def fit(self, X, y, **kw):
            if estrategia == "peso":
                y_ = np.asarray(y)
                self.set_params(scale_pos_weight=(y_ == 0).sum() / max((y_ == 1).sum(), 1))
            return super().fit(np.asarray(X, dtype=float), y, **kw)

        def predict_proba(self, X, **kw):
            return super().predict_proba(np.asarray(X, dtype=float), **kw)

    p = dict(XGB_AFRIDI); p.update(params)
    m = XGBFold(**p, tree_method="hist", random_state=semilla, n_jobs=n_jobs, eval_metric="logloss")
    modo = {"smotenc": (True, "auto"), "smotenc30": (True, 0.3), "smotenc_ingenuo": ("ingenuo", "auto")}.get(estrategia, (False, "auto"))
    return PipelineImb(_base(semilla, modo[0], modo[1]) + [("ohe", onehot_nativo()), ("m", m)])
