"""Tests de los modelos de la comparación final (EBM / CatBoost)."""
import os, sys
import numpy as np
import pandas as pd
import pytest
from sklearn.base import clone

from diabetes_readmision import variables as V

catboost = pytest.importorskip("catboost")
pytest.importorskip("interpret")
import diabetes_readmision.modelos as MM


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


def test_smotenc_revisado_solo_en_fit_y_registros_coherentes():
    import diabetes_readmision.modelos as U
    X, y = _datos(400)
    y = np.r_[np.ones(60, int), np.zeros(340, int)]
    X = X.copy(); X["A1Cresult"] = np.where(np.arange(400) % 3 == 0, "No medido", ">8")
    X["a1cresult_medido"] = (X["A1Cresult"] != "No medido").astype(int)
    X["max_glu_serum"] = "No medido"; X["max_glu_serum_medido"] = 0
    Xn = U.a_formato_nativo(X, U.COLS)
    Xr, yr = U.smotenc_revisado(Xn, y, random_state=0)
    assert yr.mean() == 0.5 and list(Xr.columns) == U.COLS
    assert ((Xr.A1Cresult != "No medido").astype(int) == Xr.a1cresult_medido).all()
    for c in U.ENTERAS:
        assert (Xr[c] == Xr[c].round()).all() and Xr[c].between(Xn[c].min(), Xn[c].max()).all()
    # en predicción la pipeline no remuestrea: misma nº de filas
    pipe = U.xgboost(0, "smotenc", n_estimators=5).fit(X, y)
    assert pipe.predict_proba(X).shape == (400, 2)


def test_peso_de_xgboost_se_calcula_dentro_de_cada_fold():
    """Con la estrategia "peso", scale_pos_weight se calcula en fit con la y que
    recibe el modelo (la del train del fold), no al construir el pipeline."""
    assert MM.peso_clase_positiva([0, 0, 0, 1]) == 3
    rng = np.random.default_rng(0)
    X = pd.DataFrame({c: rng.integers(0, 3, 60) for c in ["a", "b"]})
    modelo = MM.XGBoostPesoEnFold(n_estimators=2)
    assert modelo.get_params()["scale_pos_weight"] is None           # sin entrenar: aún no hay peso
    y1 = np.array([1] * 10 + [0] * 50)
    assert modelo.fit(X, y1).get_params()["scale_pos_weight"] == 5     # 50 / 10
    y2 = np.array([1] * 20 + [0] * 40)
    assert modelo.fit(X, y2).get_params()["scale_pos_weight"] == 2     # otro fold, otro peso
    assert isinstance(MM.xgboost(0, "peso").named_steps["m"], MM.XGBoostPesoEnFold)
    assert MM.xgboost(0, "ninguna").named_steps["m"].get_params()["scale_pos_weight"] is None


def test_redondeo_recorta_al_rango_del_train():
    """Tras el SMOTENC por defecto, los enteros se redondean y se recortan al
    rango aprendido en fit (comportamiento original)."""
    columnas = MM.ENTERAS + MM.BINARIAS
    X_train = pd.DataFrame({c: [0, 1, 2] for c in columnas})
    X_nuevo = pd.DataFrame({c: [-0.7, 1.4, 5.2] for c in columnas})
    redondeo = MM.RedondeoEnteros().fit(X_train)
    resultado = redondeo.transform(X_nuevo)
    for c in MM.ENTERAS:
        assert list(resultado[c]) == [0, 1, 2]
