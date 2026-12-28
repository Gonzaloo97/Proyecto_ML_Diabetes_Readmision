"""Hiperparámetros de todos los modelos, en un solo sitio.

Cada diccionario se pasa tal cual al modelo, p. ej.
    LogisticRegression(**LR_ORIGINAL)
o a las funciones de modelos.py, p. ej.
    modelos.pipeline_hgb(columnas, HGB_OPTIMIZADO, semilla)

Los valores son COPIA de los usados en los experimentos originales (que
siguen en experiments/<fase>/config.py y en results/<fase>/). Un test
(tests/test_configuraciones.py) comprueba que coinciden. Nada de este fichero
elige el modelo definitivo: esa decisión sigue abierta.
"""

# ---------------------------------------------------------------------------
# Regresión logística (sklearn.linear_model.LogisticRegression)
#   C        : inversa de la regularización (C pequeño = coeficientes más pequeños)
#   l1_ratio : 0 = regularización L2 (ridge), 1 = L1 (lasso, pone coeficientes a 0)
#   solver   : algoritmo de optimización ("saga" admite L1)
#   max_iter : iteraciones máximas del optimizador
#   class_weight : no se usa. La comparación de la fase 1 mostró que
#                  "balanced" no mejora la AP y descalibra (ver REGISTRO).
# ---------------------------------------------------------------------------
LR_ORIGINAL = dict(C=1.0, max_iter=3000)                      # L2, la de referencia
LR_OPTIMIZADA = dict(solver="saga", max_iter=3000, C=0.3833332156156664, l1_ratio=1.0)

# ---------------------------------------------------------------------------
# Random Forest (sklearn.ensemble.RandomForestClassifier)
#   n_estimators     : nº de árboles
#   min_samples_leaf : mínimo de filas por hoja (más alto = árboles más simples)
#   max_features     : fracción de variables candidatas en cada división
#   max_samples      : fracción de filas con que se entrena cada árbol
# ---------------------------------------------------------------------------
RF_ORIGINAL = dict(n_estimators=300, min_samples_leaf=20, max_features="sqrt")
RF_OPTIMIZADO = dict(n_estimators=300, class_weight=None, max_depth=None, max_features=0.5,
                     max_samples=0.5300649112954666, min_samples_leaf=44)

# ---------------------------------------------------------------------------
# HistGradientBoosting (sklearn.ensemble.HistGradientBoostingClassifier)
#   learning_rate     : cuánto corrige cada árbol nuevo
#   max_iter          : nº de árboles (iteraciones de boosting)
#   max_leaf_nodes    : hojas por árbol (complejidad de cada árbol)
#   min_samples_leaf  : mínimo de filas por hoja
#   l2_regularization : penalización de los valores de las hojas
#   max_features      : fracción de variables por división
#   early_stopping    : el ORIGINAL paraba con una validación interna aleatoria
#                       POR FILAS (mezcla encuentros de un mismo paciente); el
#                       OPTIMIZADO no usa early stopping.
# ---------------------------------------------------------------------------
HGB_ORIGINAL = dict(learning_rate=0.05, max_leaf_nodes=31, min_samples_leaf=100,
                    l2_regularization=1.0, max_iter=400, early_stopping=True)
HGB_OPTIMIZADO = dict(learning_rate=0.05892222927384725, max_iter=588, max_leaf_nodes=10,
                      min_samples_leaf=47, l2_regularization=0.025659408735897102,
                      max_features=0.8887980908499196, early_stopping=False)

# ---------------------------------------------------------------------------
# EBM (interpret.glassbox.ExplainableBoostingClassifier)
#   interactions     : nº de interacciones por pares (0 = modelo aditivo puro)
#   learning_rate, max_rounds : como en boosting; sin early stopping
#   max_bins         : nº de tramos en que se discretiza cada variable continua
#   min_samples_leaf, max_leaves : complejidad de cada paso
#   smoothing_rounds : rondas iniciales que suavizan las curvas de efecto
#   outer_bags       : nº de modelos promediados (bagging de filas)
# La configuración elegida fue la misma para 0, 3 y 10 interacciones.
# ---------------------------------------------------------------------------
EBM_COMUN = dict(learning_rate=0.006204555733744681, max_bins=1024, max_leaves=2,
                 max_rounds=4239, min_samples_leaf=50, smoothing_rounds=0)
EBM_FIJOS = dict(early_stopping_rounds=0, validation_size=0.15, outer_bags=8, inner_bags=0)
EBM_INTERACCIONES = (0, 3, 10)

# ---------------------------------------------------------------------------
# CatBoost (catboost.CatBoostClassifier, mediante modelos.CatBoostNativo)
#   depth            : profundidad de los árboles (simétricos)
#   iterations       : nº de árboles (sin early stopping)
#   learning_rate    : tasa de aprendizaje
#   l2_leaf_reg      : regularización L2 de las hojas
#   one_hot_max_size : categóricas con <= este nº de valores van a one-hot; el
#                      resto se codifican con estadísticas ordenadas del target
# ---------------------------------------------------------------------------
CATBOOST_OPTIMIZADO = dict(depth=7, iterations=922, l2_leaf_reg=5.453489294234646,
                           learning_rate=0.053617305417345835, one_hot_max_size=2)

# ---------------------------------------------------------------------------
# XGBoost (xgboost.XGBClassifier): configuración publicada por Afridi et al. (2026)
#   n_estimators, max_depth, learning_rate : como en boosting
#   subsample : fracción de filas por árbol
# ---------------------------------------------------------------------------
XGB_AFRIDI = dict(n_estimators=100, max_depth=5, learning_rate=0.05, subsample=0.8,
                  objective="binary:logistic")
