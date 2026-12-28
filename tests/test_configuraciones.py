"""Comprueba que configuraciones.py es una COPIA fiel de los hiperparámetros
usados en los experimentos (configs de cada fase y resultados de búsqueda)."""
import importlib.util
import json
import os

import pandas as pd
import pytest

from diabetes_readmision import configuraciones as CF

RAIZ = os.path.join(os.path.dirname(__file__), "..")


def _config(fase, nombre):
    ruta = os.path.join(RAIZ, "experiments", fase, nombre + ".py")
    spec = importlib.util.spec_from_file_location(nombre, ruta)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_logistica_y_hgb_igual_que_en_la_fase_3():
    c = _config("3_caracteristicas", "config_caracteristicas")
    assert CF.LR_ORIGINAL == c.LR
    assert CF.HGB_ORIGINAL == c.HGB_ORIGINAL
    assert CF.HGB_OPTIMIZADO == c.HGB_OPTIMIZADA


def test_ebm_y_catboost_igual_que_las_configuraciones_elegidas():
    el = json.load(open(os.path.join(RAIZ, "results", "4_ebm_catboost", "mc_elegidas.json")))
    for i in CF.EBM_INTERACCIONES:
        assert el[f"EBM_i{i}"]["params"] == CF.EBM_COMUN
    assert el["CatBoost"]["params"] == CF.CATBOOST_OPTIMIZADO
    assert _config("4_ebm_catboost", "config_ebm_catboost").FIJOS_EBM == CF.EBM_FIJOS


def test_lr_rf_hgb_optimizados_igual_que_la_mejor_fila_de_la_busqueda():
    def mejor(nombre):
        d = pd.read_csv(os.path.join(RAIZ, "results", "2_auditoria_optimizacion", f"busqueda_hiperparametros_{nombre}.csv"))
        return d.sort_values("mean_test_score", ascending=False).iloc[0]
    lr, rf, hgb = mejor("LR"), mejor("RF"), mejor("HGB")
    # El CSV guarda 15 cifras significativas; los valores usados tienen 17.
    igual = lambda a, b: a == pytest.approx(float(b), rel=1e-12)
    assert igual(CF.LR_OPTIMIZADA["C"], lr.param_m__C) and igual(CF.LR_OPTIMIZADA["l1_ratio"], lr.param_m__l1_ratio)
    assert igual(CF.RF_OPTIMIZADO["max_features"], rf.param_m__max_features)
    assert igual(CF.RF_OPTIMIZADO["max_samples"], rf.param_m__max_samples)
    assert igual(CF.RF_OPTIMIZADO["min_samples_leaf"], rf.param_m__min_samples_leaf)
    for k in ("learning_rate", "max_iter", "max_leaf_nodes", "min_samples_leaf", "l2_regularization", "max_features"):
        assert igual(CF.HGB_OPTIMIZADO[k], hgb[f"param_m__{k}"])


def test_xgboost_afridi():
    assert CF.XGB_AFRIDI == dict(n_estimators=100, max_depth=5, learning_rate=0.05, subsample=0.8,
                                 objective="binary:logistic")
