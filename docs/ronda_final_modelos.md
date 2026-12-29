# Última ronda de experimentación predictiva (27-dic-2026)

> **Nota (29-dic-2026).** Documento de fase, conservado como se escribió. Precisiones posteriores: (1) "test sin consultar" se refiere a esta fase; el EDA inicial usó todos los datos y la validación adversaria usó las variables del test (no sus etiquetas); desde su separación, el test no se ha usado para entrenar, seleccionar ni evaluar. (2) Las comparaciones en los 25 folds son descriptivas: los folds no son independientes y la búsqueda de hiperparámetros no es anidada. (3) El recall al 20 % es un escenario hipotético de capacidad, no un requisito. (4) El conjunto compacto se eligió con LR y HGB; no necesariamente es el óptimo para otros modelos. (5) La configuración de XGBoost "de Afridi et al." es una aproximación con la información disponible, no una reproducción verificada. Ver `REGISTRO_EXPERIMENTOS.md`.


Ablación de la codificación de CatBoost, XGBoost con la configuración de
Afridi et al. (2026) y SMOTENC. Solo desarrollo (train), conjunto compacto
(24 variables), los mismos 25 folds agrupados por paciente y las mismas
métricas. **Test sin consultar.** Configuración y reglas en
`experiments/5_ronda_final/config_ronda_final.py`, versionadas antes de ejecutar (commit `a92f699`).
Reproducir: `python experiments/5_ronda_final/experimento.py <carpeta raw> results/5_ronda_final`
(≈ 60 min en 2 núcleos). Entorno de ejecución: `results/5_ronda_final/ur_entorno.json`
(Python 3.13, scikit-learn 1.9.1, catboost 1.2.10, xgboost 3.5.0,
imbalanced-learn 0.14.2).

## Diseño

| Experimento | Variantes | Pregunta |
|---|---|---|
| E1. Ablación de CatBoost (mismos hiperparámetros) | nativo (referencia); one-hot interno (`one_hot_max_size=255`, sin target statistics ni combinaciones); one-hot externo (la misma matriz que el HGB) | ¿Cuánto cambia el rendimiento al cambiar solo la codificación? |
| E2. XGBoost (Afridi et al.: 100 árboles, profundidad 5, lr 0,05, subsample 0,8, one-hot) | sin tratamiento; `scale_pos_weight` calculado en el fold; SMOTENC 1:1; SMOTENC 0,3*; SMOTENC por defecto de imblearn* | ¿Es competitiva la configuración publicada? ¿Ayuda tratar el desbalance? |
| E3. CatBoost optimizado + SMOTENC 1:1 | — | ¿Mejora el remuestreo al modelo de referencia? |

\* Añadidos después del piloto de un fold y declarados como tales: SMOTENC
0,3 como análisis de sensibilidad; la versión por defecto de imblearn solo
como diagnóstico.

Búsqueda acotada de XGBoost (16 configuraciones, agrupada por paciente) solo
si alguna variante alcanzaba una AP media ≥ 0,2349. **No se activó:** la
mejor fue 0,2307.

## Revisión de SMOTENC (antes de evaluar)

imbalanced-learn 0.14.2 **no escala las variables continuas** al buscar
vecinos: `num_lab_procedures` (0–132) dominaba la distancia y
`number_inpatient`, la más predictiva, apenas contaba. Además, los indicadores
`*_medido` se sintetizaban por separado de su categoría. La versión evaluada
(`SMOTENCCuidado`, en `src/diabetes_readmision/modelos.py`):

1. estandariza las continuas con media y desviación del train del fold, y
   deshace el escalado después;
2. trata las nominales como categóricas y no sintetiza los indicadores, sino
   que los recalcula a partir de su categoría;
3. redondea la edad, los recuentos y las numéricas enteras de forma
   estocástica (conserva la media) y los recorta al rango del fold;
4. actúa solo en `fit` (pipeline de imblearn), nunca al predecir.

Diagnóstico en el fold piloto (`results/5_ronda_final/ur_diagnostico_smotenc.csv`):

| Comprobación | SMOTENC por defecto | Revisado |
|---|---|---|
| Media de `number_inpatient` de las sintéticas (positivas reales: 1,22) | 0,89 | 1,19 |
| Media de `number_emergency` (reales: 0,34) | 0,17 | 0,30 |
| Distancia de variación total en `medical_specialty` | 0,236 | 0,160 |
| Registros incoherentes entre A1C y su indicador | 1,63 % | 0 % |
| AUC para distinguir positivas sintéticas de reales | 0,886 | 0,811 |

La revisión corrige lo evitable: los sesgos de las numéricas y las
incoherencias. Lo que queda es propio del método: SMOTENC asigna a cada
sintética la categoría más frecuente entre sus vecinos, lo que concentra las
categóricas en sus modas, y las sintéticas siguen siendo distinguibles de las
reales.

## Comparación global (25 folds, media)

| Modelo | AP (± sd) | ROC-AUC | Recall al 20 % | Precisión al 20 % | Pendiente cal. | ECE | Brecha train−val | Entrenamiento por fold |
|---|---|---|---|---|---|---|---|---|
| **CatBoost nativo (referencia)** | **0,2399 ± 0,012** | **0,678** | **0,398** | **0,227** | 0,98 | 0,0066 | 0,150 | 58 s |
| CatBoost one-hot interno | 0,2360 ± 0,011 | 0,676 | 0,397 | 0,226 | 0,93 | 0,0075 | 0,297 | 6,2 s |
| CatBoost one-hot externo | 0,2350 ± 0,011 | 0,675 | 0,397 | 0,226 | 0,92 | 0,0072 | 0,305 | 6,6 s |
| HGB optimizado | 0,2312 ± 0,011 | 0,674 | 0,395 | 0,225 | 0,97 | 0,0065 | 0,109 | 6,6 s |
| XGBoost Afridi | 0,2307 ± 0,011 | 0,674 | 0,390 | 0,222 | 1,10 | 0,0082 | 0,065 | 1,0 s |
| XGBoost Afridi + pesos | 0,2240 ± 0,011 | 0,673 | 0,388 | 0,221 | 1,13 | 0,344 | 0,060 | 1,0 s |
| EBM, 3 interacciones | 0,2152 ± 0,008 | 0,665 | 0,385 | 0,219 | 0,92 | 0,0066 | 0,021 | 41 s |
| EBM, 10 interacciones | 0,2144 ± 0,009 | 0,664 | 0,381 | 0,217 | 0,88 | 0,0078 | 0,039 | 78 s |
| Logística enriquecida (35) | 0,2119 ± 0,008 | 0,665 | 0,383 | 0,218 | 0,96 | 0,0078 | 0,006 | 1,3 s |
| EBM, sin interacciones | 0,2116 ± 0,009 | 0,660 | 0,380 | 0,216 | 0,94 | 0,0076 | 0,014 | 34 s |
| Logística (24) | 0,2078 ± 0,008 | 0,661 | 0,377 | 0,215 | 0,97 | 0,0077 | 0,005 | 1,2 s |
| XGBoost + SMOTENC 0,3 | 0,1884 ± 0,008 | 0,634 | 0,344 | 0,196 | 0,75 | 0,098 | 0,039 | 4,0 s |
| CatBoost + SMOTENC 1:1 | 0,1616 ± 0,007 | 0,594 | 0,292 | 0,166 | 0,23 | 0,205 | 0,115 | 99 s |
| XGBoost + SMOTENC 1:1 | 0,1592 ± 0,006 | 0,598 | 0,303 | 0,173 | 0,41 | 0,287 | 0,020 | 6,2 s |
| XGBoost + SMOTENC por defecto (diagnóstico) | 0,1395 ± 0,003 | 0,568 | 0,267 | 0,152 | 0,26 | 0,252 | 0,012 | 6,3 s |

`results/5_ronda_final/comparacion_global.csv`, `results/5_ronda_final/ur_deltas.csv`.

![Comparación global frente a CatBoost nativo](../figures/fig_ur_comparacion_global.png)

**Reproducibilidad:** dos folds de cada variante nueva (semilla 0 fold 0 y
semilla 3 fold 2) reentrenados en un proceso nuevo dan la misma AP, con
diferencias ≤ 10⁻¹⁶ (`results/5_ronda_final/ur_reproducibilidad.csv`).

## Resultados por pregunta

**E1. Ablación (sin atribuir todavía una causa).**
- Con los mismos hiperparámetros, el one-hot reduce la AP en 0,0039
  (interno) y 0,0049 (externo); el nativo gana en 21 de 25 folds frente a cada
  una. En términos de la ventaja de CatBoost sobre el HGB (0,0087), es un
  45 % y un 56 %.
- Las dos variantes one-hot siguen por encima del HGB: +0,0048 en 22/25 folds
  y +0,0039 en 21/25.
- **El recall al 20 % prácticamente no cambia** (0,397 frente a 0,398).
- Sí cambian la calibración (pendiente 0,92–0,93 frente a 0,98, aún dentro del
  criterio de "comparable") y el sobreajuste nominal (brecha 0,30 frente a 0,15).
- El one-hot entrena unas 9 veces más rápido.
- No cumplen el criterio de alternativa más simple (ΔAP ≥ −0,002).
- **Limitación:** los hiperparámetros se ajustaron para la versión nativa, lo
  que favorece a esa versión en la comparación. Por eso no se atribuye la
  diferencia solo a la codificación.

**E2. XGBoost.** La configuración publicada sin tratamiento del desbalance
(0,2307) iguala al HGB y queda 0,009 por debajo de CatBoost (mejora en 1 de
25 folds). Es un modelo poco entrenado, con 100 árboles: la pendiente de 1,10
indica probabilidades demasiado comprimidas. Ponderar las clases empeora la
AP (−0,007 frente a sin tratamiento) y destruye la calibración (ECE 0,34),
porque las probabilidades dejan de estimar el riesgo real. No se activó la
búsqueda.

**SMOTENC (E2 y E3): resultado negativo claro y robusto.**
- Con XGBoost, SMOTENC 1:1 baja la AP de 0,231 a 0,159 y el recall al 20 % de
  0,390 a 0,303.
- La proporción 0,3 daña menos (0,188), pero sigue muy por debajo.
- Con CatBoost, SMOTENC baja la AP de 0,240 a 0,162 y el recall de 0,398 a 0,292.
- Todas las variantes descalibran (pendiente 0,23–0,75).
- La versión revisada es mejor que la de imblearn por defecto (0,159 frente a
  0,140), así que la revisión importaba, pero no cambia la conclusión.
- Dentro de la variabilidad de los datos y de los modelos probados, el daño se
  debe al método y no a una decisión de preprocesamiento evitable.

**Relación con Afridi et al. (2026).** Según el resumen del artículo que
aportó Gonzalo (el PDF no se pudo leer en esta sesión), los autores usan
one-hot, aplican SMOTENC solo dentro de los folds de entrenamiento y
seleccionan 18 variables con RFE. Sus ablaciones del tratamiento del
desbalance son del CNN-LSTM, no de XGBoost. Nuestros resultados con XGBoost no
contradicen ninguna ablación suya. Las diferencias de población, variables
(24 frente a 18), métricas y partición (la nuestra agrupa por paciente) impiden
comparar los valores directamente.

## Reglas pre-registradas

| Regla | Resultado |
|---|---|
| Sustituir a CatBoost (ΔAP ≥ +0,002, ≥ 18/25, calibración comparable) | Ninguna variante la cumple. La más cercana, CatBoost one-hot interno, pierde 0,0039 |
| Alternativa más simple (CatBoost one-hot con ΔAP ≥ −0,002 y calibración comparable) | No se cumple (−0,0039 y −0,0049) |
| Activar la búsqueda de XGBoost (AP ≥ 0,2349) | No se activa (0,2307) |

## Recomendación

**Modelo definitivo: CatBoost con categóricas nativas y 24 variables.**

- **ML:** es el mejor en AP, ROC-AUC, recall y precisión al 20 %, con la mejor
  calibración del grupo de boosting (pendiente 0,98) y sin sustituto según las
  reglas pre-registradas. Su desventaja es el tiempo de entrenamiento (58 s por
  fold), irrelevante para un modelo que se entrena una vez; la predicción es
  inmediata.
- **XAI:** con categóricas nativas, el SHAP exacto de CatBoost se calcula
  directamente por variable original (una contribución por
  `medical_specialty`, no una por cada columna one-hot). Las variantes one-hot
  obligarían a agregar columnas y añadirían una capa de aproximación a la
  explicación.
- **Referencias:** EBM con 3 interacciones como modelo interpretable de
  contraste; HGB y regresión logística (compacta y enriquecida) como
  comparadores; XGBoost de Afridi y las variantes con SMOTENC como
  resultados negativos documentados.
- **Siguiente fase, tras la aprobación:** fijar el umbral de CatBoost dentro de
  los folds, evaluar una sola vez en test, y rehacer la XAI sobre CatBoost
  contrastándola con la EBM.
