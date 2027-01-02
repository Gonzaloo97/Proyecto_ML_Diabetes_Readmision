# Registro de experimentos

Cada experimento del proyecto con su **hipótesis, configuración, método, resultado, conclusión** y **estado de reproducibilidad**. La selección del modelo definitivo sigue **abierta**.

**Uso del test** (20 % de los pacientes, `splits/test_patient_nbr.csv`). El EDA inicial se hizo con todos los datos, test incluido, y la validación adversaria del experimento 7 usó las **variables** del test (no sus etiquetas). Desde que se separó, el test no se ha usado para entrenar, elegir hiperparámetros o variables, ni para medir el rendimiento: todos los experimentos de modelado se hicieron solo con el conjunto de desarrollo (train). La valoración de esta limitación queda pendiente del profesor. Todos los experimentos cargan la partición guardada (`modeling.pacientes_test_guardados`), no la regeneran.

Métrica principal: AP (PR-AUC, `average_precision_score`). Validación: 25 folds (5 × 5 semillas) agrupados por paciente; los mismos para todos los modelos. El **recall al 20 %** es un escenario hipotético de capacidad de seguimiento (el 20 % de encuentros de mayor riesgo), elegido para interpretar las métricas; no es un requisito de ninguna parte interesada ni tiene relación con el 20 % de pacientes del test.

**Alcance estadístico.** Los 25 folds no son independientes (5 repeticiones sobre los mismos pacientes) y las búsquedas de hiperparámetros no son validaciones cruzadas anidadas (usan otros 3 folds del mismo train). Las diferencias y los recuentos "mejor en k/25 folds" son **descriptivos**; las reglas pre-registradas son criterios de decisión, no pruebas de significación.

## Leyenda

**Versión del pipeline**
- 🟠 **Anterior**: antes de las correcciones del 25-dic: (1) la agrupación de categorías raras (< 1 %) se calculaba con todo el dataset antes del split (efecto medido: −0,0001 de AP); (2) `recall_a_capacidad` rompía los empates por el orden de las filas; (3) el HGB usaba early stopping con una validación interna aleatoria por filas. **No son directamente comparables** con los resultados del pipeline actual.
- 🟢 **Actual**: agrupación de raras dentro de cada fold (`AgrupadorRaras`), desempate aleatorio con semilla fija y sin early stopping por filas.

**Estado de reproducibilidad**
- **Recuperado**: el código es una copia literal de las celdas del registro de Claude Science (`experiments/<fase>/registro_celdas.py`). No se ha re-ejecutado en este repositorio; sus resultados son los guardados en su día. Las celdas dependen unas de otras y de rutas de aquella máquina, así que no se ejecutan tal cual.
- **Comprobado (completo)**: se ejecutó de nuevo el script desde cero y todos los resultados coincidieron exactamente.
- **Comprobado (parcial)**: se repitieron 2 de los 25 folds de cada modelo en un proceso nuevo y coincidieron exactamente; el resto no se ha repetido.
- **Pendiente de reproducir**: aún no se ha comprobado que el código recuperado reproduzca sus resultados. Requiere volver a entrenar, lo que no está permitido en esta fase.

Que los tests pasen **no** equivale a reproducir un experimento: los tests comprueban piezas del código, no los resultados.

## Resumen

| # | Experimento | Pipeline | Código | Resultados | Estado |
|---|---|---|---|---|---|
| 1 | Baselines | 🟢 recalculadas | `1_modelos_base/reglas_base.py` (autónomo) + `registro_celdas.py` (celdas 3, 5, 6) | `cv_fase1_baselines_y_lr.csv`, `reglas_base_recalculadas.csv` | **Comprobado** (sin entrenar) |
| 2 | Logística con y sin `class_weight` | 🟠 | ídem (celda 6) | ídem | Recuperado; pendiente |
| 3 | Logística: C, conjuntos de variables, umbral F2 | 🟠 | ídem (celda 7) | `cv_fase2_lr_conjuntos.csv` | Recuperado; pendiente |
| 4 | Random Forest y HGB | 🟠 | ídem (celdas 8–11) | `cv_fase2_ajuste_arboles.csv`, `cv_fase2_arboles.csv`, `tabla_modelos_cv.csv`, `figures/fig_modelos_pr_auc.png` | Recuperado; pendiente |
| 5 | Bloques clínicos y umbral F2 del HGB | 🟠 | ídem (celda 12) | `cv_fase2_bloques.csv`, `cv_fase2_hgb_umbral_f2.csv` | Recuperado; pendiente |
| 6 | Conjunto compacto (HGB, LR) y XAI preliminar del HGB | 🟠 | `6_xai_preliminar_hgb/registro_celdas.py` (celdas 13–18) | `results/6_xai_preliminar_hgb/`, `figures/fig_xai_*.png` | Recuperado; pendiente |
| 7 | Auditoría del pipeline | mixta | `2_auditoria_optimizacion/registro_celdas.py` (celda 19) | `auditoria_salida_celda19.txt` | Recuperado; pendiente |
| 8 | Búsqueda de hiperparámetros (LR, RF, HGB) | 🟠 datos | ídem (celdas 20, 21, 23) | `busqueda_hiperparametros_*.csv` | Recuperado; pendiente |
| 9 | Original frente a optimizada (LR, RF, HGB) | 🟢 | ídem (celda 22) | `cv_optimizacion_25folds.csv`*, `comparacion_*.csv` | Recuperado; pendiente |
| 10 | Ingeniería de características | 🟢 | `3_caracteristicas/experimento.py` + `registro_celdas.py` | `results/3_caracteristicas/` | **Comprobado (completo)** |
| 11 | EBM y CatBoost | 🟢 | `4_ebm_catboost/experimento.py` | `results/4_ebm_catboost/` | **Comprobado (parcial)** |
| 12 | Ronda final: ablación de CatBoost, XGBoost, ponderación y SMOTENC | 🟢 | `5_ronda_final/experimento.py` | `results/5_ronda_final/` | **Comprobado (parcial)** |
| 13 | Reorganización del repositorio | — | `results/verificacion_reorganizacion.csv` | — | Equivalencia comprobada sin entrenar |
| 14 | Simplificación del código y tabla global | 🟢 | `src/`, `experiments/*/experimento.py`, `experiments/tabla_comparacion_global.py` | `results/verificacion_simplificacion.csv`, `results/tabla_comparacion_global.csv`, `figures/fig_compromisos_modelos.png` | Equivalencia comprobada sin entrenar |

\* `cv_optimizacion_25folds.csv` lo escribió la celda 20 (con los datos anteriores); la comparación válida es la de la celda 22 (`comparacion_original_vs_optimizada.csv` y `comparacion_resumen.csv`).

---

## 1. Baselines 🟢 — Comprobado (sin entrenar)

- **Hipótesis:** un modelo solo vale la pena si supera a reglas simples sin entrenamiento.
- **Configuración:** trivial (tasa base); regla por `number_inpatient`; regla tipo LACE adaptada (`modeling.puntuacion_lace_adaptada`; sin el índice de Charlson, que no está en los datos).
- **Método:** 25 folds.
- **Resultado (AP):** trivial 0,114; LACE adaptada 0,134; `number_inpatient` 0,180.
- **Conclusión:** la regla de hospitalizaciones previas es la referencia que cualquier modelo debe superar.
- **Reproducibilidad (29-dic):** como las reglas no se entrenan, se recalcularon con `experiments/1_modelos_base/reglas_base.py` en la partición guardada. AP y ROC-AUC coinciden con los de 2026 (diferencia máxima 8·10⁻¹⁷). El recall al 20 % cambia (diferencia máxima por fold 0,037) porque en la fase 1 los empates se rompían por orden de filas y ahora al azar con semilla fija; los valores actuales (trivial 0,200, LACE 0,253, `number_inpatient` 0,343) están en `reglas_base_recalculadas.csv` y son los comparables con el pipeline actual.

## 2. Regresión logística con y sin `class_weight` 🟠

- **Hipótesis:** con un 11 % de positivos, ponderar las clases (`class_weight="balanced"`, peso ≈ 8 para los reingresos) mejora la detección.
- **Configuración:** `LogisticRegression(C=1, max_iter=3000)`, 49 variables, con y sin `class_weight="balanced"`.
- **Método:** mismos 25 folds; diferencia pareada fold a fold; decisión por AP (indicación del profesor).
- **Resultado:** AP 0,2085 sin ponderar frente a 0,2068 con ponderación (−0,0017; peor en los 25 folds). ROC-AUC 0,663 frente a 0,664. Probabilidad media 0,114 (igual a la tasa real) frente a 0,466; Brier 0,097 frente a 0,227.
- **Conclusión:** ponderar no mejora el orden de los pacientes (lo que miden AP, ROC-AUC y recall al 20 %) y destruye la calibración. **No se usa `class_weight`**; el desbalance se trata eligiendo umbral o capacidad. Confirmado después con XGBoost (`scale_pos_weight`) y SMOTENC (experimento 12).

## 3. Logística: regularización, conjuntos de variables y umbral F2 🟠

- **Hipótesis:** ¿cuánto se pierde con solo las variables del ingreso o quitando las redundantes?
- **Configuración:** logística sin ponderar; conjuntos `TODAS` (49), `REDUCIDO` (38), `AL_INGRESO` (11); umbral F2 elegido con una validación interna de 3 folds dentro del train de cada fold.
- **Resultado (AP):** 0,2085 / 0,2086 / 0,1922. Con el umbral F2 (≈ 0,08): recall ≈ 0,81, precisión ≈ 0,14, marca ≈ 64 % de los pacientes.
- **Conclusión:** las variables redundantes no aportan; lo conocido al ingreso pierde ≈ 0,016. Un recall alto exige marcar a mucha gente.

## 4. Random Forest y HistGradientBoosting 🟠

- **Hipótesis:** los árboles, que captan no linealidades e interacciones, mejoran a la logística.
- **Configuración:** ajuste pequeño con la semilla 0 (HGB con 15 o 31 hojas; RF con hoja mínima 20 o 50), después el mejor en los 25 folds. HGB con early stopping por filas.
- **Resultado (AP):** RF 0,222 (AP en train 0,406: mucho sobreajuste); HGB 0,229.
- **Conclusión:** los árboles mejoran a la logística (+0,014 a +0,020). El HGB es el mejor de esta fase.

## 5. Bloques clínicos y umbral F2 del HGB 🟠

- **Hipótesis:** la señal se concentra en algunos bloques de variables.
- **Método:** (semilla 0, 5 folds; LR y HGB) añadir los bloques de forma acumulada (historial → demografía → contexto → estancia → diagnósticos → laboratorio → fármacos) y quitar cada bloque del total; umbral F2 del HGB con validación interna.
- **Resultado:** quitar el historial cuesta ≈ 0,04 de AP al HGB; añadir la estancia sobre los bloques anteriores, +0,026; quitar laboratorio, fármacos o demografía apenas cambia la AP (≤ 0,001). HGB con umbral F2: recall 0,78, precisión 0,15, marca el 59 %.
- **Conclusión:** historial y estancia concentran la señal. Motivó el conjunto compacto sin fármacos.

## 6. Conjunto compacto y XAI preliminar del HGB 🟠

- **Hipótesis:** (a) 24 variables (sin fármacos) rinden igual que 49; (b) las explicaciones SHAP del HGB son fieles y estables.
- **Configuración:** HGB **original** y logística con el conjunto compacto; TreeSHAP agregado por variable original; permutación agrupada (semilla 0); fidelidad por borrado; control con etiquetas barajadas; estabilidad global (25 folds) y local (1.000 encuentros × 5 modelos).
- **Resultado:** (a) compacto ≈ completo (HGB 0,2283, LR 0,2079). (b) Variables principales: `number_inpatient`, `discharge_disposition_id`, `n_encuentros_previos`, `diag_1_grupo`, `payer_code`. Borrado: AOPC 0,433 con SHAP frente a 0,154 al azar. Etiquetas barajadas: SHAP casi nulo (cociente 0,09). Estabilidad global: Spearman medio 0,963. Estabilidad local: 0,82.
- **Conclusión:** el método de explicación es fiable para este modelo. **Es XAI preliminar**: el modelo (HGB original) y el pipeline no son los definitivos. Ver el notebook 05, Parte A.

## 7. Auditoría del pipeline (25-dic)

- **Hipótesis:** descartar fugas y errores antes de optimizar.
- **Método:** solapes de pacientes; AUC univariante de cada variable; modelos con etiquetas barajadas; validación adversaria train frente a test (**usa las variables del test, no sus etiquetas**); efecto de la agrupación de raras.
- **Resultado:** sin solapes; AUC univariante máx. 0,606; con etiquetas barajadas AP 0,106 (LR) y 0,120 (HGB); validación adversaria AUC 0,502. La agrupación de raras con todo el dataset afectaba a 5 categorías.
- **Conclusión y correcciones:** agrupación de raras dentro del fold (`AgrupadorRaras`; efecto −0,0001 de AP), desempate aleatorio en `recall_a_capacidad` y sin early stopping por filas en el HGB.
- **Nota:** no se guardó ningún CSV; la salida impresa está en `results/2_auditoria_optimizacion/auditoria_salida_celda19.txt`.

## 8. Búsqueda de hiperparámetros (LR, RF, HGB) 🟠 datos anteriores

- **Hipótesis:** ¿están los modelos limitados por sus hiperparámetros?
- **Configuración:** `RandomizedSearchCV` con `StratifiedGroupKFold(3, shuffle=True, random_state=123)` y AP como criterio; LR 12 configuraciones (C, l1_ratio), RF 15, HGB 30 (one-hot o categóricas nativas). Ejecutada con el dataset **anterior** a la corrección de raras.
- **Resultado (AP de búsqueda):** LR 0,2072; RF 0,2175; HGB 0,2301 (one-hot; con categóricas nativas, 0,2297).
- **Celda 21:** comprueba que `l1_ratio` tiene efecto en scikit-learn 1.9. **Celda 23:** corrige una etiqueta mal puesta en las tablas de LR y RF.

## 9. Original frente a optimizada (LR, RF, HGB) 🟢

- **Método:** las configuraciones original y optimizada en los 25 folds, ya con el pipeline corregido.
- **Resultado (AP):** HGB 0,2281 → 0,2312 (+0,003, mejor en 21/25 folds); LR 0,2078 → 0,2080; RF 0,2243 → 0,2203. Calibración buena en todos salvo el RF original (pendiente 1,26).
- **Conclusión:** optimizar mueve la AP ≤ 0,004, menos que la variación entre folds (≈ 0,010). El rendimiento parece limitado sobre todo por la información disponible. El HGB optimizado (sin early stopping por filas) pasa a ser la referencia.
- **Nota:** el ECE de esta comparación usa `pd.qcut` en 10 grupos; el de las fases 10–12 usa `modeling.ece`. Valores parecidos, no idénticos.

## 10. Ingeniería de características 🟢 — Comprobado (completo)

- **Hipótesis:** las variables de trayectoria, las complicaciones de la diabetes y las comorbilidades aportan información nueva.
- **Configuración:** reglas pre-registradas en `config_caracteristicas.py`; 11 variables nuevas en `src/diabetes_readmision/features.py`, con tests que comprueban que solo usan encuentros anteriores. Se verificó que `encounter_id` ordena cronológicamente (`fe_verificacion_orden_encounter_id.csv`).
- **Método:** compacto (24), completo (49), enriquecido (35) y cada grupo por separado; LR y HGB; 25 folds.
- **Resultado:** HGB: ningún grupo cumple la regla (+0,002 en ≥ 18/25 folds); trayectoria +0,0011 (17/25). LR: enriquecido +0,0041 (24/25).
- **Conclusión:** conjunto compacto como referencia común; logística enriquecida como experimento complementario.
- **Reproducibilidad:** reejecutado desde cero el 27-dic; las 375 filas coinciden exactamente (`fe_reproducibilidad.csv`). Al hacerlo se encontró y corrigió un fallo del script (agotaba el generador de folds), que no afectaba a los resultados guardados.
- **Extra:** la replicación en solo train de las decisiones del EDA está en `eda_replicacion_solo_train.csv`.

## 11. EBM y CatBoost 🟢 — Comprobado (parcial)

- **Hipótesis:** (H1) ningún boosting alternativo supera al HGB; (H2) CatBoost podría ganar por su codificación de categóricas; (H3) una EBM podría quedar cerca siendo interpretable.
- **Configuración:** reglas A (sustituir al HGB), B (EBM como alternativa interpretable) y C (elección entre EBM), pre-registradas en `config_ebm_catboost.py`; sin early stopping; búsqueda agrupada (EBM: 5 configuraciones × 3 niveles de interacciones; CatBoost: 16).
- **Resultado (AP):** CatBoost 0,2399 (+0,0087 frente al HGB, 24/25 folds); EBM 0,2116 / 0,2152 / 0,2144 (0, 3 y 10 interacciones).
- **Conclusión:** CatBoost cumple la regla A; ninguna EBM cumple la B; por la regla C, la EBM de referencia es la de 3 interacciones.
- **Reproducibilidad:** 2 folds de cada modelo repetidos con resultado exacto (`mc_reproducibilidad.csv`).

## 12. Ronda final: ablación de CatBoost, XGBoost, ponderación y SMOTENC 🟢 — Comprobado (parcial)

- **Hipótesis:** ¿depende la ventaja de CatBoost de su codificación? ¿Es competitiva la configuración de Afridi et al. (2026)? ¿Ayuda tratar el desbalance?
- **Nota sobre XGBoost:** la configuración "de Afridi" es una **aproximación** construida con la información disponible del artículo; no se ha verificado que reproduzca exactamente su configuración, preprocesado ni partición.
- **Nota sobre las variables:** todos los modelos usan el conjunto compacto de 24 variables, elegido con logística y HGB (experimentos 5, 6 y 10); no está demostrado que sea el óptimo para CatBoost, EBM o XGBoost.
- **Configuración:** `config_ronda_final.py`, con los cambios posteriores al piloto declarados (SMOTENC al 30 % como sensibilidad; SMOTENC revisado).
- **Resultado (AP):** CatBoost nativo 0,2399; one-hot interno 0,2360 y externo 0,2350; XGBoost sin tratamiento 0,2307, con pesos 0,2240, con SMOTENC 1:1 0,1592, al 30 % 0,1884, SMOTENC por defecto 0,1395; CatBoost + SMOTENC 0,1616.
- **Conclusión:** ninguna variante sustituye a CatBoost; la búsqueda de XGBoost no se activó (umbral 0,2349). Ponderar y remuestrear empeoran o descalibran, en línea con el experimento 2. La ablación no permite atribuir la ventaja de CatBoost a una sola causa.
- **Reproducibilidad:** 2 folds de cada variante repetidos con resultado exacto (`ur_reproducibilidad.csv`).

## 13. Reorganización del repositorio (28-dic)

- **Cambios:** experimentos y resultados en carpetas por fase; modelos en `modelos.py`, hiperparámetros en `configuraciones.py`, métricas de calibración y `cargar_train` en `modeling.py`; notebook 02 alineado con el dataset de modelado.
- **Comprobaciones sin entrenar** (`results/verificacion_reorganizacion.csv`): los 27 pipelines de las fases 10–12 tienen exactamente los mismos parámetros que con el código anterior; las funciones de métricas dan los mismos valores; los resúmenes recalculados desde los CSV por fold coinciden con los guardados; `cargar_train` produce el mismo conjunto; SMOTENC genera las mismas filas sintéticas. Los 52 ficheros de resultados y figuras conservan su contenido (`results/huellas_sha256.txt`).
- **Lo que esto no comprueba:** que entrenar con el código reorganizado dé los mismos resultados; para eso habría que volver a entrenar (pendiente).

## 14. Simplificación del código y tabla global (29-dic)

- **Objetivo:** que todo el código se pueda entender, explicar y defender sin cambiar resultados ni metodología.
- **Cambios:** de 7 clases propias a 4. Se conservan las que tienen que aprender algo en `fit` con el train del fold o que scikit-learn exige: `AgrupadorRaras` (qué categorías son raras), `RedondeoEnteros` (rango de los enteros tras el SMOTENC por defecto), `XGBoostPesoEnFold` (`scale_pos_weight` calculado en cada `fit`, también en los folds internos de la búsqueda) y `CatBoostNativo` (scikit-learn no puede clonar un `CatBoostClassifier` con columnas categóricas). Las demás pasaron a funciones (`formato_nativo`, `smotenc_revisado`) o se eliminaron (`CatBoostNumerico`: se usa `CatBoostClassifier` directamente). Nueva función `modeling.evaluar_fold` para el bucle común; los experimentos cargan la partición guardada; scripts de las fases 3–5 sin caché ni reanudación.
- **Comprobaciones sin entrenar con datos del proyecto** (`results/verificacion_simplificacion.csv`, 18 comprobaciones, todas iguales): predicciones de las 27 configuraciones de las fases 3–5 entrenadas en 600 filas **sintéticas** con el código anterior y el nuevo; XGBoost con pesos entrenado en un subconjunto con otra proporción de positivos (como un fold interno de la búsqueda); redondeo con valores fuera de rango; conjunto de desarrollo y folds; formato nativo, SMOTENC revisado y por defecto, y preprocesado en un fold real; funciones de métricas; resúmenes y reglas recalculados desde los CSV por fold guardados.
- **Metodología sin cambios:** una primera versión simplificada calculaba el peso de XGBoost con el train completo en la búsqueda y no recortaba el redondeo al rango; se restauró el comportamiento original (29-dic) y se comprobó la equivalencia.
- **Pendiente:** comprobar que reentrenar con el código simplificado en los datos reales reproduce los resultados guardados; y crear scripts autónomos para los experimentos 2–9 (ver la tabla del README), que entrenan modelos.
- **Notebooks:** en esta fase se reejecutaron solo el 03, el 04 y el 05 (no entrenan; usan el conjunto de desarrollo y resultados guardados). El 01 (EDA) **no se ha reejecutado**: sus salidas son las de su ejecución original de octubre–noviembre, sobre **todo el dataset, test incluido**; solo se comprobó que no contienen errores. El 02 se reejecutó por última vez el 28-dic, también sobre todo el dataset, aplicando reglas de limpieza fijas que no aprenden de los datos ni usan el target.
- **Tabla global:** `experiments/tabla_comparacion_global.py` reúne 26 filas (reglas, logística, RF, HGB, XGBoost, EBM, CatBoost y variantes) **solo desde resultados guardados**, con marca de versión del pipeline y de comparabilidad. Figura: `figures/fig_compromisos_modelos.png`.
- **Huellas:** `tests/test_huellas.py` verifica `results/huellas_sha256.txt` normalizando CRLF→LF, y `.gitattributes` impide la conversión de finales de línea en `results/`, `splits/` y `figures/`.

## 15. Fase final: protocolo y paso 0 (2-ene-2027)

- **Protocolo prospectivo aprobado:** `docs/protocolo_fase_final.md`. Pre-registro en `experiments/7_fase_final/config_fase_final.py`, escrito antes de ejecutar nada.
- **Experimentos:** E1 (iteraciones de CatBoost, regla del menor *k* a menos de 0,002 de AP de 922), E2 (escenarios al alta 24, sin historial 20 y al ingreso 11, con CatBoost, EBM_i3, HGB y LR, hiperparámetros fijos), E3 (explicabilidad CatBoost frente a EBM y modelos finales) y E4 (evaluación única en test, solo al alta, bootstrap agrupado por paciente y pareado).
- **Paso 0 (sin entrenar con datos del proyecto):** `variables.SIN_HISTORIAL` y `variables.ESCENARIOS`; `modeling.metricas_fold` (misma salida de `evaluar_fold`); script de E1/E2 (`experiments/7_fase_final/experimento.py`); 11 tests con datos sintéticos; `.gitignore` de artefactos pesados.
- **Comprobaciones:** 145 tests; `evaluar_fold` igual que la versión anterior; ejecución completa del script con datos sintéticos (el truncado de CatBoost coincide exactamente con el reentrenado en esos datos).
- **Estado:** E1 pendiente de aprobación. Ningún modelo evaluado en test.
