"""Modelos de la última ronda (ablación de CatBoost, XGBoost, SMOTENC).

Todo se ajusta dentro del train de cada fold mediante pipelines de
imbalanced-learn: los muestreadores (SMOTENC) solo actúan en `fit`, nunca al
predecir la validación.

Tipos de variable para SMOTENC (conjunto compacto, 24):
- nominales (categóricas de texto) y los dos indicadores binarios
  `*_medido` -> categóricas de SMOTENC (se copian de un vecino, no se interpolan);
- edad (ordinal 0-9), recuentos y numéricas enteras -> se interpolan y después
  se redondean al entero más próximo, dentro de su rango observado.
"""
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from imblearn.pipeline import Pipeline as PipelineImb

import diabetes_readmision.variables as V
import diabetes_readmision.modeling as M
from mc_modelos import FormatoNativo, CatBoostNativo

COLS = list(V.COMPACTO)
_, _, _, NOMINALES = V.tipos(COLS)
BINARIAS = ["a1cresult_medido", "max_glu_serum_medido"]
CATEGORICAS_SMOTENC = NOMINALES + BINARIAS
ENTERAS = [c for c in COLS if c not in CATEGORICAS_SMOTENC]   # edad, recuentos, numéricas


class Redondeo(BaseEstimator, TransformerMixin):
    """Tras SMOTENC: enteros (edad, recuentos) al entero más próximo dentro del
    rango visto en fit. Sin efecto sobre filas reales (ya son enteras)."""

    def fit(self, X, y=None):
        self.min_ = X[ENTERAS].min(); self.max_ = X[ENTERAS].max()
        return self

    def transform(self, X):
        X = X.copy()
        X[ENTERAS] = X[ENTERAS].round().clip(self.min_, self.max_, axis=1).astype(int)
        for c in BINARIAS:
            X[c] = X[c].astype(int)
        return X


def smotenc(semilla):
    from imblearn.over_sampling import SMOTENC
    return SMOTENC(categorical_features=CATEGORICAS_SMOTENC, sampling_strategy="auto",
                   k_neighbors=5, random_state=semilla)


def onehot_nativo(min_frecuencia=50):
    """One-hot de las nominales sobre el formato nativo (enteros pasan tal cual).
    Mismo criterio que el HGB: min_frequency=50, desconocidas -> infrecuentes."""
    return ColumnTransformer(
        [("cat", OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=min_frecuencia,
                               sparse_output=False), NOMINALES)],
        remainder="passthrough", verbose_feature_names_out=False)


def _base(semilla, con_smotenc):
    pasos = [("raras", M.AgrupadorRaras()), ("nativo", FormatoNativo(COLS))]
    if con_smotenc:
        pasos += [("smotenc", smotenc(semilla)), ("redondeo", Redondeo())]
    return pasos


# --- CatBoost -----------------------------------------------------------------

CATBOOST_OPT = dict(depth=7, iterations=922, l2_leaf_reg=5.453489294234646,
                    learning_rate=0.053617305417345835, one_hot_max_size=2)


def catboost_nativo(semilla, smote=False, n_jobs=2):
    return PipelineImb(_base(semilla, smote) + [("m", CatBoostNativo(random_seed=semilla, thread_count=n_jobs, **CATBOOST_OPT))])


def catboost_onehot_interno(semilla, n_jobs=2):
    """Mismas categóricas nativas, pero one_hot_max_size=255: CatBoost hace one-hot
    de todas (ninguna supera 255 categorías) y no usa target statistics ni
    combinaciones de categóricas."""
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


# --- XGBoost ------------------------------------------------------------------

XGB_AFRIDI = dict(n_estimators=100, max_depth=5, learning_rate=0.05, subsample=0.8,
                  objective="binary:logistic")


class PesoClasePositiva(BaseEstimator):
    """Marcador: scale_pos_weight = negativos/positivos del train del fold."""


def xgboost(semilla, estrategia="ninguna", n_jobs=2, **params):
    """estrategia: 'ninguna' | 'peso' (scale_pos_weight calculado en el fold) | 'smotenc'."""
    from xgboost import XGBClassifier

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
    return PipelineImb(_base(semilla, estrategia == "smotenc") + [("ohe", onehot_nativo()), ("m", m)])
