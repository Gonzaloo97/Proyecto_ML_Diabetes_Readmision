"""Configuración de la ÚLTIMA ronda de experimentación (27-dic-2026).
Estado: PROPUESTA pendiente de aprobación; se versiona en git antes de ejecutar.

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
                 SMOTENC (sampling_strategy="auto", 1:1) | SMOTENC 0,3 (sensibilidad).
    Búsqueda acotada SOLO si la mejor variante alcanza AP ≥ CB_nativo − 0,005:
      16 configuraciones, StratifiedGroupKFold(3, 123), semilla de muestreo 7,
      sin early stopping, sobre la mejor estrategia:
      n_estimators 100–1500, max_depth 3–8, learning_rate 0,02–0,15 (log),
      subsample 0,6–1, colsample_bytree 0,5–1, min_child_weight 1–20,
      reg_lambda 1–10 (log). Después, la elegida en los 25 folds.

E3. CatBoost optimizado + SMOTENC (sampling_strategy="auto")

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
