"""Configuración PRE-REGISTRADA de la fase de ingeniería de características
(escrita el 26-dic-2026 antes de ejecutar ningún experimento con las nuevas
variables). Cualquier cambio posterior debe quedar en el historial de git.

Protocolo
---------
- Mismos 25 folds (5 semillas x 5 folds, StratifiedGroupKFold por paciente)
  que el resto del proyecto, solo sobre train. El test no se usa.
- Pipeline corregido: agrupación de categorías raras dentro del fold.
- Modelos con las configuraciones ya fijadas (sin reajustar hiperparámetros):
    * LR  : regresión logística L2, C=1 (original; la optimizada no aportaba).
    * HGB : configuración optimizada (sin early stopping por filas). Modelo principal.
    * HGB_orig : configuración original, solo en los 3 conjuntos principales.

Conjuntos
---------
- compacto (24), completo (49), enriquecido (compacto + 11 nuevas = 35)
- ablación: compacto + cada grupo por separado (trayectoria, complicaciones_dm,
  comorbilidades)

Regla de decisión (por grupo, frente a compacto, modelo principal HGB)
----------------------------------------------------------------------
Un grupo se considera ÚTIL solo si se cumplen las tres condiciones:
  1. ΔAP medio >= +0.002 (≈ 1/5 de la desviación entre folds),
  2. mejora en >= 18 de 25 folds,
  3. no empeora la LR (ΔAP medio >= 0) ni la calibración del HGB
     (|pendiente − 1| no aumenta más de 0.05; ECE no aumenta más de 0.002).
Si ningún grupo la cumple, el conjunto compacto se mantiene y el resultado
se documenta como negativo.
"""

SEMILLAS = (0, 1, 2, 3, 4)
UMBRAL_DELTA_AP = 0.002
MIN_FOLDS_MEJORA = 18
MAX_DELTA_PENDIENTE = 0.05
MAX_DELTA_ECE = 0.002

HGB_OPTIMIZADA = dict(learning_rate=0.05892222927384725, max_iter=588, max_leaf_nodes=10,
                      min_samples_leaf=47, l2_regularization=0.025659408735897102,
                      max_features=0.8887980908499196, early_stopping=False)
HGB_ORIGINAL = dict(learning_rate=0.05, max_leaf_nodes=31, min_samples_leaf=100,
                    l2_regularization=1.0, max_iter=400, early_stopping=True)
LR = dict(C=1.0, max_iter=3000)
