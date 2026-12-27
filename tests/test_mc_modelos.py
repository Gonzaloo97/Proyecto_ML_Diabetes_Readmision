"""Tests de los modelos de la comparación final (EBM / CatBoost)."""
import os, sys
import numpy as np
import pandas as pd
import pytest
from sklearn.base import clone

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "experiments"))
from diabetes_readmision import variables as V

catboost = pytest.importorskip("catboost")
pytest.importorskip("interpret")
import mc_modelos as MM


def _datos(n=300, semilla=0):
    rng = np.random.default_rng(semilla)
    df = pd.DataFrame({c: rng.integers(0, 4, n) for c in V.RECUENTOS_ASIMETRICOS + V.NUMERICAS})
    df["age"] = rng.choice(V.ORDEN_EDAD, n)
    for c in V.CATEGORICAS:
        df[c] = rng.choice(["a", "b", "c"], n)
    df.loc[:5, "race"] = np.nan
    y = rng.integers(0, 2, n)
    return df[V.COMPACTO], y


def test_catboost_es_clonable_y_entrena_exactamente_iterations():
    pipe = MM.catboost(V.COMPACTO, iterations=7, depth=3)
    pipe2 = clone(pipe).set_params(m__iterations=5)
    X, y = _datos()
    pipe2.fit(X, y)
    m = pipe2.named_steps["m"].modelo_
    assert m.tree_count_ == 5                      # sin parada anticipada
    cats = set(np.array(m.feature_names_)[m.get_cat_feature_indices()])
    assert cats == set(V.tipos(V.COMPACTO)[3])     # categóricas nativas


def test_catboost_no_depende_de_las_etiquetas_de_validacion():
    X, y = _datos(400)
    tr, va = np.arange(300), np.arange(300, 400)
    p1 = MM.catboost(V.COMPACTO, iterations=20, depth=3).fit(X.iloc[tr], y[tr]).predict_proba(X.iloc[va])
    y2 = y.copy(); y2[va] = 1 - y2[va]             # cambiar etiquetas de validación
    p2 = MM.catboost(V.COMPACTO, iterations=20, depth=3).fit(X.iloc[tr], y2[tr]).predict_proba(X.iloc[va])
    np.testing.assert_array_equal(p1, p2)


def test_ebm_sin_early_stopping_y_tipos():
    pipe = MM.ebm(V.COMPACTO, interactions=0, max_rounds=20, outer_bags=2)
    m = pipe.named_steps["m"]
    assert m.early_stopping_rounds == 0
    X, y = _datos()
    pipe.fit(X, y)
    assert len(m.term_names_) == len(V.COMPACTO)  # sin interacciones: un término por variable


def test_catboost_se_reconoce_como_clasificador_para_el_scorer():
    from sklearn.base import is_classifier
    from sklearn.metrics import get_scorer
    pipe = MM.catboost(V.COMPACTO, iterations=5, depth=3)
    assert is_classifier(pipe)
    X, y = _datos()
    s = get_scorer("average_precision")(pipe.fit(X, y), X, y)
    assert 0 <= s <= 1
