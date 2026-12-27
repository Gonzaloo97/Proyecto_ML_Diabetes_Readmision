"""Modelos de la última comparación (EBM y CatBoost) sobre el conjunto compacto.

Ambos reciben las variables en formato nativo (sin one-hot): edad como entero
0-9, recuentos y numéricas tal cual, categóricas como texto. La agrupación de
categorías raras (AgrupadorRaras) se ajusta DENTRO de cada fold, igual que en
el resto del proyecto.

Garantías de no fuga:
- Ningún modelo recibe un eval_set ni usa validación interna para parar:
  EBM con early_stopping_rounds=0 (entrena exactamente max_rounds) y CatBoost
  sin eval_set ni use_best_model (entrena exactamente `iterations`).
- CatBoost aprende sus codificaciones de categóricas (ordered target
  statistics) solo con las filas que recibe en fit (el train del fold). Al
  predecir el fold de validación usa las estadísticas del train; las
  etiquetas de validación nunca entran en fit.
"""
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.pipeline import Pipeline

import diabetes_readmision.variables as V
import diabetes_readmision.modeling as M


class FormatoNativo(BaseEstimator):
    """Edad -> 0..9; categóricas -> str (NaN -> 'Desconocida'); resto numérico."""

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


def tipos_ebm(columnas):
    _, _, _, cat = V.tipos(columnas)
    return ["nominal" if c in cat else "continuous" for c in columnas]


def ebm(columnas, semilla=0, n_jobs=2, **params):
    from interpret.glassbox import ExplainableBoostingClassifier
    base = dict(early_stopping_rounds=0, validation_size=0.15, outer_bags=8, inner_bags=0)
    base.update(params)
    m = ExplainableBoostingClassifier(feature_names=list(columnas), feature_types=tipos_ebm(columnas),
                                      random_state=semilla, n_jobs=n_jobs, **base)
    return pipeline_nativo(m, columnas)


class CatBoostNativo(ClassifierMixin, BaseEstimator):
    """Envoltorio clonable por scikit-learn (CatBoostClassifier con `cat_features`
    no lo es). Crea el modelo en `fit`; las categóricas son las columnas de texto
    que recibe. Entrena exactamente `iterations` árboles: sin eval_set,
    sin use_best_model y sin detector de sobreajuste."""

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
