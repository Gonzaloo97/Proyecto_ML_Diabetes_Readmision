# Propuesta: última comparación de modelos (pendiente de aprobación)

> **Ejecutada el 27-dic-2026** con EBM y CatBoost (XGBoost y LightGBM descartados por decisión del proyecto). Resultados en `comparacion_modelos_final.md`.

Estado: **propuesta, no ejecutada.** Candidato principal provisional: HGB
optimizado con el conjunto compacto (24 variables), AP = 0,2312 ± 0,0105 en
los 25 folds. Test sin consultar.

## Hipótesis

- **H1 (predictiva).** Ningún algoritmo de boosting alternativo supera al HGB
  por encima del ruido entre folds. La fase anterior indica que el techo lo
  pone la información del dataset: tres familias convergen en una AP de
  0,21–0,23, y ni los hiperparámetros ni las variables nuevas mueven el HGB más de 0,0015.
- **H2 (CatBoost).** Su codificación ordenada de categóricas (target statistics)
  podría extraer algo más de `medical_specialty` (70 categorías),
  `payer_code` y `discharge_disposition_id` que el one-hot con
  `min_frequency=50`. Es la única vía plausible de ganancia predictiva.
- **H3 (EBM, la más relevante para ML + XAI).** Un modelo aditivo interpretable
  por construcción (GA²M) puede quedar a una distancia no relevante del HGB.
  Si es así, ofrece explicaciones exactas, sin aproximaciones post-hoc tipo
  SHAP, y sería preferible para el stakeholder.

## Qué modelos y por qué

| Modelo | ¿Probarlo? | Justificación |
|---|---|---|
| **EBM** (InterpretML) | **Sí, prioridad 1** | Interpretable por construcción: una función de forma por variable más unas pocas interacciones por pares, todas visualizables y editables. Sus contribuciones locales son exactas (el logit es la suma de términos). Permite contrastar sus funciones de forma con la dependencia SHAP del HGB como validación cruzada de la XAI. Suele acercarse mucho al boosting en datos tabulares. |
| **CatBoost** | **Sí, prioridad 2** | Única diferencia algorítmica relevante frente al HGB: categóricas con target statistics ordenadas (sin fuga) y árboles simétricos, que regularizan mucho. |
| XGBoost | Opcional, una sola configuración | Mismo tipo de modelo que el HGB (boosting de árboles por histogramas). Cabe esperar Δ ≈ 0. Solo aporta como referencia estándar que los revisores esperan ver. |
| LightGBM | **No** | El `HistGradientBoostingClassifier` de scikit-learn es una reimplementación de LightGBM (histogramas, crecimiento por hojas, categóricas nativas). Ya probamos el HGB con categóricas nativas (0,2297 frente a 0,2301 con one-hot en la búsqueda). No añadiría información nueva; se documenta como exclusión justificada. |

## Espacio de hiperparámetros

Mismo presupuesto y protocolo de búsqueda que se usó para HGB, RF y LR,
para que la comparación sea justa en esfuerzo de ajuste.

**EBM** (`ExplainableBoostingClassifier`; ≈ 12 configuraciones aleatorias):
- `interactions`: 0, 5, 10, 20 (0 = GAM puro, el más interpretable)
- `learning_rate`: 0,005–0,05 (log-uniforme)
- `max_bins`: 64, 256, 1024
- `min_samples_leaf`: 2–50
- `max_leaves`: 2, 3
- `outer_bags`: 8 (fijo, para acotar el coste) y `inner_bags`: 0
- `smoothing_rounds`: 0–500 (suaviza las funciones de forma)
- Además la **EBM por defecto**, como referencia de sensibilidad al ajuste.

**CatBoost** (≈ 20 configuraciones):
- `depth`: 4–8
- `learning_rate`: 0,02–0,15
- `l2_leaf_reg`: 1–10
- `iterations`: 300–1500
- `one_hot_max_size`: 2 o 10
- Categóricas nativas (`cat_features`), sin one-hot.

**XGBoost** (si se aprueba): una configuración equivalente a la del HGB
optimizado (`tree_method="hist"`, `max_leaves=10`, `eta≈0,06`, 588 árboles).

## Early stopping

EBM y CatBoost paran por defecto con una validación interna aleatoria
**por filas**, que mezcla encuentros del mismo paciente: es el mismo problema
que ya corregimos en el HGB. Propuesta: desactivarlo y fijar el número de
iteraciones dentro de la búsqueda, que usa folds agrupados. En la EBM,
`validation_size` solo controla el early stopping, así que se elige
`max_rounds` en la búsqueda con `early_stopping_rounds` desactivado.
Alternativa más barata, a decidir: dejar el early stopping interno y
declararlo como limitación menor (afecta a la parada, no a la evaluación).

## Protocolo

1. **Búsqueda.** `RandomizedSearchCV` con el mismo
   `StratifiedGroupKFold(3, semilla 123)` que la búsqueda anterior, sobre el
   conjunto compacto y solo en train, con AP como criterio. Preprocesado
   dentro del fold (agrupación de raras incluida).
2. **Evaluación.** La mejor configuración de cada modelo, más la EBM por
   defecto, en los **mismos 25 folds**. Se comparan de forma pareada con los
   resultados ya guardados del HGB optimizado y de la logística (compacta y
   enriquecida), que usan exactamente las mismas particiones.
3. **Métricas** (las mismas): AP (PR-AUC), ROC-AUC, recall y precisión al
   20 %, Brier, pendiente de calibración, ECE, brecha train − validación y
   tiempo de entrenamiento y predicción.
4. **Registro.** `experiments/4_ebm_catboost/config_ebm_catboost.py` con la regla pre-registrada,
   `experiments/4_ebm_catboost/experimento.py`, y CSV por fold y de resumen en `results/`.

## Regla de decisión (a pre-registrar)

- **Sustituir al HGB como modelo principal:** ΔAP ≥ +0,002 y mejora en
  ≥ 18/25 folds, sin empeorar la calibración (la misma regla que en la fase de
  características).
- **EBM como alternativa interpretable (no inferioridad):** ΔAP ≥ −0,005
  (≈ media desviación entre folds), recall al 20 % no peor en más de 0,01 y
  calibración comparable. Si la cumple, se propone la EBM como modelo para el
  stakeholder y el HGB como referencia de máximo rendimiento. El margen es
  una decisión del proyecto.

## Coste estimado (2 núcleos, sin GPU)

| Fase | EBM | CatBoost | XGBoost |
|---|---|---|---|
| Búsqueda | ≈ 1–1,5 h | ≈ 45 min | — |
| 25 folds | ≈ 40–60 min (×2 con la EBM por defecto) | ≈ 20–30 min | ≈ 5 min |

Total ≈ 3–4 h. Se puede lanzar en segundo plano, con resultados guardados por fold.

Paquetes a instalar: `interpret`, `catboost` (y `xgboost` si se aprueba).
Instalarlos reinicia los kernels, así que se hará con el entorno parado.
