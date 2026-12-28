"""Configuración PRE-REGISTRADA de la última comparación de modelos
(27-dic-2026, escrita y versionada en git ANTES de ejecutar la búsqueda).

Modelos: EBM (InterpretML 0.7.8) y CatBoost (1.2.10). XGBoost y LightGBM
excluidos por decisión del proyecto (ver docs/propuesta_comparacion_modelos.md).
Referencia: HGB optimizado, compacto (24 variables), AP = 0,2312 en 25 folds.

Protocolo
---------
- Conjunto compacto (24), solo train; test sin consultar.
- Búsqueda: RandomizedSearchCV con StratifiedGroupKFold(3, shuffle, 123)
  agrupado por paciente, criterio AP; preprocesado dentro del fold.
- Sin early stopping con validación interna por filas: EBM con
  early_stopping_rounds=0 (exactamente max_rounds); CatBoost sin eval_set ni
  use_best_model (exactamente `iterations`). El nº de iteraciones se optimiza.
- CatBoost: target statistics ordenadas aprendidas solo con el train del fold.
- EBM: una búsqueda por nivel de interacciones (0, 3 y 10 pares) para
  responder si un modelo aditivo puro o con pocas interacciones es competitivo.
- Evaluación: las configuraciones elegidas en los MISMOS 25 folds, pareadas
  con los resultados guardados de HGB y LR (results/fe_cv_25folds.csv).

Reglas de decisión
------------------
A. Sustituir al HGB (cualquier modelo): ΔAP medio ≥ +0,002, mejora en ≥ 18/25
   folds y calibración comparable.
B. EBM como alternativa interpretable (criterio práctico del proyecto, no una
   prueba estadística de no inferioridad): ΔAP medio ≥ −0,005, Δrecall@20 %
   medio ≥ −0,01 y calibración comparable.
   Calibración comparable = |pendiente − 1| no aumenta más de 0,05 y el ECE
   no aumenta más de 0,002 (medias sobre los 25 folds, frente al HGB).
C. Elección entre EBMs: dentro de cada nivel de interacciones, la mejor
   puntuación de búsqueda; entre niveles, el de MENOS interacciones cuya AP
   media en 25 folds esté a menos de 0,002 de la mejor EBM.
"""
from scipy.stats import loguniform, randint

SEMILLA_CV_BUSQUEDA = 123
SEMILLA_MUESTREO = 7
N_SPLITS_BUSQUEDA = 3

INTERACCIONES_EBM = (0, 3, 10)
N_ITER_EBM = 5            # por nivel de interacciones -> 15 configuraciones
ESPACIO_EBM = {
    "m__learning_rate": loguniform(0.005, 0.1),
    "m__max_rounds": randint(1000, 8001),
    "m__max_bins": [64, 256, 1024],
    "m__min_samples_leaf": [2, 4, 10, 25, 50],
    "m__max_leaves": [2, 3],
    "m__smoothing_rounds": [0, 75, 200, 500],
}
FIJOS_EBM = dict(early_stopping_rounds=0, validation_size=0.15, outer_bags=8, inner_bags=0)

N_ITER_CATBOOST = 16
ESPACIO_CATBOOST = {
    "m__depth": randint(4, 9),
    "m__learning_rate": loguniform(0.02, 0.15),
    "m__iterations": randint(300, 1501),
    "m__l2_leaf_reg": loguniform(1, 10),
    "m__one_hot_max_size": [2, 10],
}

UMBRAL_SUSTITUCION = 0.002
MIN_FOLDS_SUSTITUCION = 18
MARGEN_AP_EBM = -0.005
MARGEN_RECALL_EBM = -0.01
MAX_DELTA_PENDIENTE = 0.05
MAX_DELTA_ECE = 0.002
TOLERANCIA_ENTRE_EBMS = 0.002
