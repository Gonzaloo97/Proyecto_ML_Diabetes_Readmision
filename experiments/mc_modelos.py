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


def catboost(columnas, semilla=0, n_jobs=2, **params):
    from catboost import CatBoostClassifier
    _, _, _, cat = V.tipos(columnas)
    m = CatBoostClassifier(cat_features=cat, random_seed=semilla, thread_count=n_jobs,
                           verbose=0, allow_writing_files=False, loss_function="Logloss",
                           use_best_model=False, **params)
    return pipeline_nativo(m, columnas)
