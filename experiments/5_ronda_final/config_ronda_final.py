"""Configuración de la ÚLTIMA ronda de experimentación (27-dic-2026).
Estado: APROBADA el 27-dic-2026 (con los cambios indicados abajo); versionada antes de ejecutar.

Referencia: CatBoost optimizado (categóricas nativas), compacto (24),
AP = 0,2399 en 25 folds (results/mc/mc_cv_25folds.csv, reproducible).
Población, 24 variables, folds (5 semillas x 5 folds agrupados por paciente)
y métricas idénticos. Todo preprocesado y remuestreo dentro del train del fold
(imblearn.Pipeline: SMOTENC solo actúa en fit). Test sin consultar.

E1. Ablación de la codificación de CatBoost (mismos hiperparámetros)
    CB_nativo            referencia (target statistics ordenadas)
    CB_onehot_interno    one_hot_max_size=255: one-hot interno de todas las
                         categóricas, sin target statistics ni combinaciones
    CB_onehot_externo    la misma matriz one-hot que el HGB (min_frequency=50)
    Lectura (descriptiva, no es una regla de selección):
      fracción de la ventaja CatBoost−HGB (0,0087) explicada por la codificación
      = (AP_nativo − AP_onehot) / 0,0087, para cada variante one-hot.
      CB_onehot_externo − HGB aísla el algoritmo con entrada idéntica.

E2. XGBoost con la configuración publicada por Afridi et al. (2026)
    n_estimators=100, max_depth=5, learning_rate=0.05, subsample=0.8,
    objective=binary:logistic; one-hot como el HGB; tree_method=hist.
    Estrategias: ninguna | peso (scale_pos_weight = neg/pos del fold) |
                 SMOTENC 1:1 | SMOTENC 0,3 (sensibilidad) | SMOTENC ingenuo (diagnóstico).
    Búsqueda acotada (automática) SOLO si alguna variante alcanza AP media ≥ 0,2349:
      16 configuraciones, StratifiedGroupKFold(3, 123), semilla de muestreo 7,
      sin early stopping, sobre la mejor estrategia:
      n_estimators 100–1500, max_depth 3–8, learning_rate 0,02–0,15 (log),
      subsample 0,6–1, colsample_bytree 0,5–1, min_child_weight 1–20,
      reg_lambda 1–10 (log). Después, la elegida en los 25 folds.

E3. CatBoost optimizado + SMOTENC (sampling_strategy="auto", implementación cuidada)

Cambios incorporados DESPUÉS del piloto de un fold (se declaran como tales):
  - SMOTENC 0,3 añadido como análisis de sensibilidad (XGBoost).
  - Revisión de SMOTENC: imblearn 0.14.2 no escala las continuas al buscar
    vecinos y los indicadores *_medido se sintetizaban por separado de su
    categoría (1,6 % de registros incoherentes). La versión evaluada
    (SMOTENCCuidado) estandariza las continuas dentro del fold, recalcula los
    indicadores a partir de su categoría y redondea los enteros de forma
    estocástica (conserva la media). La versión por defecto se evalúa también
    con XGBoost como diagnóstico ('smotenc_ingenuo').
    Diagnóstico en results/ur/ur_diagnostico_smotenc.csv.
  - Umbral de activación de la búsqueda de XGBoost fijado en AP media ≥ 0,2349.

SMOTENC respeta los tipos: nominales y los dos indicadores binarios como
categóricas (se copian de vecinos); edad ordinal, recuentos y numéricas
enteras se interpolan y se redondean al entero, dentro del rango del fold.

Reglas de decisión (frente a CB_nativo, medias en 25 folds)
  Sustituir a CatBoost: ΔAP ≥ +0,002, mejora en ≥ 18/25 folds y calibración
  comparable (|pendiente−1| no sube más de 0,05; ECE no sube más de 0,002),
  sobre probabilidades SIN recalibrar. Las variantes con remuestreo o pesos
  descalibran por construcción: si alguna cumpliera el criterio de AP pero no
  el de calibración, se documenta y se propone recalibrar dentro del fold como
  paso posterior; no se recalibra en esta ronda.
  Simplicidad (a decidir conjuntamente, no automática): una variante one-hot de
  CatBoost con ΔAP ≥ −0,002 y calibración comparable se señala como alternativa
  más simple y rápida.
"""
SEMILLA_CV_BUSQUEDA = 123
SEMILLA_MUESTREO = 7
UMBRAL_SUSTITUCION = 0.002
MIN_FOLDS_SUSTITUCION = 18
MAX_DELTA_PENDIENTE = 0.05
MAX_DELTA_ECE = 0.002
TOLERANCIA_SIMPLICIDAD = -0.002
UMBRAL_COMPETITIVO_XGB = -0.005
VENTAJA_CB_SOBRE_HGB = 0.0087
SMOTENC_SENSIBILIDAD = 0.3
UMBRAL_BUSQUEDA_XGB = 0.2349
N_ITER_XGB = 16
from scipy.stats import loguniform, randint, uniform
ESPACIO_XGB = {
    "m__n_estimators": randint(100, 1501), "m__max_depth": randint(3, 9),
    "m__learning_rate": loguniform(0.02, 0.15), "m__subsample": uniform(0.6, 0.4),
    "m__colsample_bytree": uniform(0.5, 0.5), "m__min_child_weight": randint(1, 21),
    "m__reg_lambda": loguniform(1, 10),
}
EVALUAR = [  # (nombre, fábrica en ur_modelos [hoy src/diabetes_readmision/modelos.py], kwargs)
    ("CB_onehot_interno", "catboost_onehot_interno", {}),
    ("CB_onehot_externo", "catboost_onehot_externo", {}),
    ("XGB_afridi_ninguna", "xgboost", {"estrategia": "ninguna"}),
    ("XGB_afridi_peso", "xgboost", {"estrategia": "peso"}),
    ("XGB_afridi_smotenc", "xgboost", {"estrategia": "smotenc"}),
    ("XGB_afridi_smotenc30", "xgboost", {"estrategia": "smotenc30"}),
    ("XGB_afridi_smotenc_ingenuo", "xgboost", {"estrategia": "smotenc_ingenuo"}),
    ("CB_nativo_smotenc", "catboost_nativo", {"smote": True}),
]
