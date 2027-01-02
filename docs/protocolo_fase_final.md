# Protocolo experimental de la fase final

Versión aprobada el 2 ene 2027 · Gonzalo Vizoso Marchena

## Estado y alcance

Versión definitiva, aprobada el 2-ene-2027. Este protocolo fija, antes de ejecutar nada, los cuatro experimentos que cierran el proyecto: E1 (iteraciones de CatBoost), E2 (escenarios de información), E3 (explicabilidad final) y E4 (evaluación única en test). Recoge las decisiones consensuadas con el profesor (Charlie) y con la dirección metodológica del proyecto.

**Estado de partida.**

- Rama `reorganizacion`, commit `6bdd006`. Los 134 tests pasan.
- Ningún modelo se ha evaluado en test.
- El modelo definitivo no se ha elegido.

**Reglas que rigen toda la fase.**

- No se exploran modelos nuevos ni se busca subir la AP.
- No se vuelven a buscar hiperparámetros, salvo el número de iteraciones de CatBoost en E1.
- El test se usa una sola vez (E4), con todo fijado de antemano y con el código y la configuración congelados en un commit.

### Papel de cada modelo

| Modelo | Papel | Configuración |
| --- | --- | --- |
| CatBoost nativo | Candidato predictivo principal | `mc_elegidas.json`; nº de iteraciones según E1 |
| EBM, 3 interacciones | Referencia interpretable por construcción | `mc_elegidas.json` (EBM\_i3) |
| HGB optimizado | Comparador predictivo | `configuraciones.HGB_OPTIMIZADO` |
| Regresión logística | Referencia estadística sencilla | `configuraciones.LR_ORIGINAL` |
| Reglas (trivial, tipo LACE, `number_inpatient`) | Referencias sin entrenamiento | `modeling.py` y `reglas_base.py` |
| Resto (RF, XGBoost, SMOTENC, EBM 0 y 10, variantes de CatBoost) | Evidencia experimental histórica | Sin cambios; no se vuelven a ejecutar |

### Decisiones aprobadas

Además de lo que recoge cada experimento, quedan aprobadas estas decisiones de diseño:

1. **Orden E1 → E2.** Los escenarios usan la configuración de CatBoost que salga de E1, con el nº de iteraciones ya decidido.
2. **E2 incluye el escenario al alta para los cuatro modelos.** Además, sirve de control: HGB, EBM y logística deben reproducir exactamente sus resultados guardados.
3. **Truncado frente a reentrenado.** Se comprueba con un paso propio (`comprobar_k`) antes de los demás escenarios de E2. El detalle y la regla están en E1.
4. **Reglas por escenario.**
   - La regla trivial vale en los tres escenarios.
   - `number_inpatient`, al alta y al ingreso.
   - Tipo LACE, solo al alta: usa la estancia, los diagnósticos y `number_emergency`, que es historial.
   - Las reglas dan puntuaciones, no probabilidades, y se guardan y evalúan aparte.
5. **Test solo al alta.** Los escenarios se comparan únicamente en desarrollo.
6. **Umbral F2 como análisis secundario.** Se fija solo con las predicciones OOF de desarrollo, con desempate determinista, y se informa el % de encuentros señalados.
7. **Un único ajuste final por modelo, con semilla 0.**
8. **E3 antes de E4.** Un problema que aparezca en la explicabilidad se puede corregir antes de tocar el test.
9. **Sin notebook nuevo.** E1, E2 y E4 van al notebook 04 y E3 al 05.
10. **Artefactos pesados fuera de Git.**
    - No se versionan las predicciones OOF, las predicciones intermedias de E1 ni los modelos finales.
    - Sí se versionan el código que los genera, los resultados agregados y las huellas SHA-256 de cada artefacto.
    - Los artefactos se conservan como adjuntos de una release de GitHub del repositorio. Si el entorno no lo permite, se entregan al autor para que los guarde. En ambos casos se comprueban con sus huellas.

## Marco común a E1–E3

E1, E2 y E3 usan solo el conjunto de desarrollo y el mismo protocolo de validación de las fases 3–5. Así sus resultados son comparables con los ya guardados.

### Datos y particiones

- **Conjunto de desarrollo:** 79.472 encuentros de 56.014 pacientes, cargados con `modeling.cargar_train`. Esta función lee la partición guardada en `splits/test_patient_nbr.csv`; ningún script la regenera.
- **Validación:** los 25 folds de `modeling.folds_cv` (`StratifiedGroupKFold` por paciente, 5 semillas × 5 folds). Son los mismos folds, en el mismo orden, para todos los modelos y escenarios.
- **Limitación:** los folds no son independientes. Todas las diferencias en desarrollo se informan como descriptivas: media, desviación estándar entre folds y nº de folds a favor.

### Métricas en desarrollo

Se calculan por fold con `modeling.evaluar_fold`, sin cambios respecto a las fases 3–5:

| Métrica | Función | Papel |
| --- | --- | --- |
| AP (PR-AUC), validación y train | `metricas_ranking` | Principal; la brecha train − validación mide el sobreajuste |
| ROC-AUC | `metricas_ranking` | Secundaria |
| Recall y precisión al 20 % | `recall_a_capacidad` (empates al azar, semilla 0) | Escenario hipotético de capacidad, no un requisito |
| Brier, pendiente de calibración, ECE, media de p − tasa | `brier`, `pendiente_calibracion`, `ece` | Calibración |
| Tiempo de ajuste y de predicción | `evaluar_fold` | Coste |

Para leer las diferencias en términos clínicos se añade una unidad derivada: **reingresos captados por cada 1.000 encuentros** = recall al 20 % × tasa de reingreso × 1.000.

### Controles frente a fugas de información

| Riesgo | Control |
| --- | --- |
| Pacientes del test en desarrollo | `cargar_train` excluye los pacientes de `splits/`. Además, cada script comprueba con un `assert` que ningún `patient_nbr` de sus salidas está en la lista del test |
| Un paciente en train y validación | Folds agrupados por paciente |
| Preprocesado aprendido fuera del fold | Categorías raras, one-hot, escalado y formato nativo dentro del pipeline, ajustados solo con el train de cada fold |
| Early stopping con el fold de evaluación | CatBoost sin `eval_set` (entrena exactamente las iteraciones indicadas); EBM con `early_stopping_rounds=0`; HGB optimizado con `early_stopping=False` |
| Validación interna de EBM por filas | Con `early_stopping_rounds=0`, la partición interna de EBM no se usa para seleccionar nada, así que no filtra información del fold de evaluación |
| Variables no disponibles en el momento de predecir | Disponibilidad documentada en `variables.DISPONIBILIDAD_AL_ALTA`. `n_encuentros_previos` usa solo encuentros anteriores (tests en `test_features.py`), suponiendo que `encounter_id` sigue el orden temporal (verificado en `fe_verificacion_orden_encounter_id.csv`) |
| Selección de iteraciones sobre los mismos folds | Se acepta y se documenta como sesgo de selección (C8); el test queda como estimación final |
| Umbral elegido con el test | Cualquier umbral (F2) se fija con predicciones OOF de desarrollo antes de E4 |
| Decisiones tomadas a la vista del test | Todo congelado en un commit antes de E4; el script de E4 registra ese commit y se niega a sobrescribir resultados |

### Reproducibilidad

- Versiones del entorno guardadas en `entorno.json`, como en las fases 4–5.
- `n_jobs=2` en todos los modelos, igual que en las ejecuciones originales: CatBoost puede variar con el nº de hilos.
- Semillas fijas: la de los folds, la de cada modelo (= semilla de la repetición) y la del desempate (0).

### Probabilidades y puntuaciones

- **Los modelos dan probabilidades.** Se evalúan con todas las métricas, incluidas la calibración y el umbral F2.
- **Las reglas dan puntuaciones** (recuentos o puntos). No son probabilidades, así que solo se evalúan con métricas de ordenación: AP, ROC-AUC y recall y precisión al 20 %. No se calcula su Brier, su calibración ni su umbral F2.
- **Ficheros OOF separados:** la columna `p` solo aparece en los ficheros de modelos y la columna `puntuacion` solo en los de reglas.

### Artefactos y su conservación

| Artefacto | En Git | Conservación |
| --- | --- | --- |
| Código, pre-registro y tests | Sí | Repositorio |
| Resultados agregados (CSV por fold, resúmenes, decisiones en JSON) y figuras | Sí | Repositorio, con huellas en `results/huellas_sha256.txt` |
| Predicciones OOF (`results/7_fase_final/oof/*.csv.gz`) | No (`.gitignore`) | Release de GitHub; huellas en `oof_huellas_sha256.txt`, versionado |
| Predicciones de E1 por punto de control (`cache/`) | No | Intermedias; se regeneran con E1 |
| Modelos finales (`modelos_finales/`) | No | Release de GitHub; huellas en `modelos_huellas_sha256.txt`, versionado |

- **Huella reproducible:** los `csv.gz` se escriben con gzip sin fecha, así que el mismo contenido produce el mismo fichero y la misma huella.
- **Comprobación:** los tests verifican cada artefacto presente contra su huella.

## E1. Número de iteraciones de CatBoost

E1 decide con cuántas iteraciones se queda CatBoost, con una regla escrita antes de ver la curva.

**Objetivo.** Ver cómo evolucionan la AP de train y la de validación al aumentar las iteraciones, y elegir el modelo más pequeño que rinda prácticamente igual que el de 922 (recomendación C3 de Charlie).

**Hipótesis.**

- H1a: la AP de validación se estabiliza antes de 922 iteraciones.
- H1b: la AP de train sigue subiendo, y con ella la brecha.

### Método

- **Modelo:** CatBoost nativo, 24 variables, hiperparámetros de `mc_elegidas.json` (profundidad 7, `learning_rate` 0,0536, `l2_leaf_reg` 5,45, `one_hot_max_size` 2, 922 iteraciones). Sin `eval_set` ni early stopping.
- **Un ajuste por fold** en los 25 folds. Sobre ese modelo se predice en train y en validación usando solo los primeros *k* árboles (`predict_proba(X, ntree_end=k)`), sin reentrenar.
- **Puntos de control:** *k* = 50, 100, …, 900 y 922, en total 19.
- **En cada punto y fold:** AP de train, AP de validación, brecha y recall al 20 %, más ROC-AUC, Brier, pendiente y ECE, que salen con el mismo cálculo.

### Regla de decisión (pre-registrada)

Se elige el **menor *k*** de los 19 puntos que cumpla:

```latex
\overline{AP}_{val}(k) \geq \overline{AP}_{val}(922) - 0{,}002
```

- Las medias son sobre los 25 folds. El margen de 0,002 es un criterio práctico, no una prueba de equivalencia.
- Si solo lo cumple *k* = 922, se mantienen las 922 iteraciones.
- La regla no se revisa después de ver la curva.

### Controles

- **Reproducción:** con *k* = 922, las métricas por fold deben coincidir con las guardadas en `results/4_ebm_catboost/mc_cv_25folds.csv` (diferencia ≤ 1e-10). Si no coinciden, se detiene la fase y se investiga antes de seguir. Esta es, además, la comprobación pendiente de que el código simplificado reproduce los resultados al reentrenar.
- **Truncado frente a reentrenado** (paso `comprobar_k`, antes de los demás escenarios de E2):
  1. Si *k* = 922, no hay nada que comprobar. Los modelos de E1 son los de 922 iteraciones y se reutilizan sus predicciones, sin reentrenar.
  2. Si *k* < 922, se reentrena CatBoost al alta con *k* iteraciones en los 25 folds y se comparan sus predicciones de validación con las del modelo truncado.
  3. Si coinciden (diferencia máxima ≤ 1e-12), se adopta *k*.
  4. Si no coinciden, el reentrenado debe cumplir por sí mismo la regla: AP media de validación ≥ AP(922) − 0,002. Si la cumple, se adopta *k* con el modelo reentrenado; si no, se mantienen 922 iteraciones. No se abre otra búsqueda.
  5. La decisión y su motivo quedan en `e1_decision_final.json`.
- **Tiempos:**
  - `t_fit_922_s`: tiempo real de entrenar 922 árboles.
  - `t_pred_truncado_s`: tiempo de predecir con *k* árboles sobre ese modelo. No es un tiempo de entrenamiento.
  - El tiempo real de entrenar con *k* iteraciones se mide en el reentrenamiento (`e2_catboost_al_alta_por_fold.csv`).

### Resultados

- **Tabla** `results/7_fase_final/e1_iteraciones_resumen.csv`: una fila por *k*, con media y desviación estándar de cada métrica, nº de folds en los que la AP de validación cae menos de 0,002 frente a 922, y tiempo relativo.
- **Datos por fold** en `e1_iteraciones_por_fold.csv` (25 × 19 filas).
- **Figura** `fig_e1_iteraciones.png`, dos paneles:
  - (a) AP de train y de validación frente a *k*, con banda de ± 1 desviación estándar entre folds y el *k* elegido marcado;
  - (b) brecha y recall al 20 % frente a *k*.
- **Decisión registrada** en `e1_decision.json`: *k* elegido, AP en *k* y en 922, y la regla aplicada.

## E2. Escenarios de información y predicciones fuera de fold

E2 mide cuánta capacidad predictiva se pierde al quitar el historial asistencial y al predecir en el ingreso en lugar de al alta. Son las dos preguntas del profesor (C7). Los cuatro modelos usan los mismos encuentros, folds e hiperparámetros en los tres escenarios.

**Hipótesis** (orientativas, a partir de los experimentos de bloques con el pipeline anterior):

- H2a: quitar el historial reduce la AP más de lo que la reduce predecir al ingreso. En la fase 2, con HGB, sin historial −0,039 y al ingreso −0,032.
- H2b: la pérdida relativa es parecida en los cuatro modelos; el orden entre modelos se mantiene.
- H2c: al ingreso, los modelos siguen superando a la regla `number_inpatient`.

### Escenarios

| Escenario | Variables | Cuáles | Reglas aplicables |
| --- | --- | --- | --- |
| Al alta | 24 | `V.COMPACTO` | Trivial, tipo LACE, `number_inpatient` |
| Sin historial asistencial | 20 | `V.COMPACTO` sin `number_outpatient`, `number_emergency`, `number_inpatient` ni `n_encuentros_previos` | Trivial |
| Al ingreso | 11 | `V.AL_INGRESO`: demografía (3), contexto del ingreso (4) e historial (4); las 11 están en el compacto | Trivial, `number_inpatient` |

Las listas se definen una sola vez en `variables.py` (`SIN_HISTORIAL`, `AL_INGRESO`), y un test comprueba que son subconjuntos del compacto del tamaño indicado.

### Método

- **Modelos:** CatBoost (con el *k* de E1), EBM con 3 interacciones, HGB optimizado y logística. Hiperparámetros fijos, los mismos en los tres escenarios.
- **Folds:** los 25 de referencia. Las categorías raras se recalculan en cada fold, solo con las columnas del escenario.
- **Métricas:** las del marco común.
- **Comparación principal, descriptiva:** diferencia pareada por fold frente al escenario al alta (ΔAP, Δrecall al 20 %, Δ reingresos captados por 1.000), con media, desviación estándar y nº de folds con pérdida. También la pérdida relativa: ΔAP / (AP al alta − AP trivial).
- **Alcance:** es una comparación controlada entre conjuntos de información con hiperparámetros fijos. No estima el mejor rendimiento alcanzable en cada escenario, ni como techo ni como suelo.
- **No hay regla de decisión:** E2 no cambia el modelo ni las variables del modelo final. Solo responde a las dos preguntas.

### Controles

- **Orden fijo:** `comprobar_k` (E1) se ejecuta antes que cualquier otro escenario. E2 no empieza sin `e1_decision_final.json`.
- **Reproducción** (escenario al alta): HGB, EBM y logística deben reproducir por fold sus métricas guardadas, con diferencia ≤ 1e-10. Si no lo hacen, el script se detiene antes de los otros dos escenarios.
  - Referencias: `fe_cv_25folds.csv` (HGB y logística, conjunto compacto) y `mc_cv_25folds.csv` (EBM\_i3).
- **Sin fugas:** cada script comprueba con un `assert` que ningún paciente de sus salidas está en el test. Cada pipeline recibe solo las columnas de su escenario; un test lo comprueba con CatBoost.

### Predicciones fuera de fold (OOF)

- **Qué se guarda:** para cada escenario × modelo, y para cada regla aplicable, un fichero `results/7_fase_final/oof/oof_<escenario>_<modelo o regla>.csv.gz`. No va a Git: se conserva como se indica en el marco común, con sus huellas en `oof_huellas_sha256.txt`.
- **Columnas:** `encounter_id`, `patient_nbr`, `semilla`, `fold`, `escenario`, `modelo`, `y`, y
  - `p`, la probabilidad, en los ficheros de modelos;
  - `puntuacion`, en los ficheros de reglas. No es una probabilidad y no se usa para calibración ni para el umbral F2.
- **Cada encuentro tiene 5 predicciones**, una por repetición. No son observaciones independientes.
- **Uso en las figuras:** las curvas (recall según capacidad, calibración) se calculan por repetición —en cada una, cada encuentro aparece una sola vez— y se resumen con la media ± la desviación estándar de las 5 repeticiones. Nunca se promedian las 5 predicciones de un encuentro: eso sería un conjunto de modelos distinto de los evaluados.
- **Umbral F2** (para E4), con las OOF al alta de cada modelo, las 5 repeticiones juntas:
  - candidatos: los valores distintos de probabilidad; se señala un encuentro si p ≥ umbral;
  - se elige el que maximiza F2;
  - desempate determinista: si varios umbrales empatan exactamente en F2, el menor, que señala más encuentros y da prioridad al recall;
  - se guarda en `umbrales_f2.json` con el recall, la precisión, F2 y el % de encuentros señalados en desarrollo.

### Resultados

- **Tablas:**
  - `e2_escenarios_por_fold.csv`;
  - `e2_escenarios_resumen.csv` (escenario × modelo, con reglas);
  - `e2_perdidas.csv` (Δ frente al alta, con las unidades clínicas).
- **Figuras:**
  - `fig_e2_escenarios.png`: AP y recall al 20 % por modelo en cada escenario, puntos con ± 1 desviación estándar entre folds y las reglas como líneas de referencia;
  - `fig_e2_capacidad.png`: recall según el % de encuentros seguidos (5–50 %), modelos al alta y regla `number_inpatient`;
  - `fig_e2_calibracion.png`: calibración por deciles, modelos al alta.
- **Tabla de ganancias** en reingresos captados por 1.000 encuentros: CatBoost frente a HGB, EBM, logística y reglas (recomendación C4).

## E3. Explicabilidad final: CatBoost frente a EBM

E3 compara cómo explica sus predicciones el modelo de caja negra (CatBoost, con SHAP) frente al modelo interpretable por construcción (EBM, con sus contribuciones por término). También deja entrenados y congelados los modelos finales que se usarán en E4. Todo con el conjunto de desarrollo, escenario al alta (24 variables).

**Objetivos.**

1. ¿Coinciden CatBoost y EBM en qué variables pesan y en qué sentido?
2. ¿Son fieles y estables las explicaciones de cada uno?
3. ¿Qué interacciones usa cada modelo?
4. ¿Son coherentes con la pérdida al eliminar bloques en E2?

Se evitan las interpretaciones causales: una atribución describe cómo usa el modelo una variable, no su efecto clínico.

### Atribuciones comparables

- **CatBoost:** TreeSHAP nativo (`get_feature_importance(type="ShapValues")`). Con categóricas nativas, da directamente un valor por variable original, sin agregar columnas one-hot.
- **EBM:** contribución de cada término (`eval_terms`): 24 términos de una variable y 3 de interacción.
- **No son equivalentes, aunque compartan la escala log-odds.**
  - SHAP reparte la predicción de un modelo de caja negra según un criterio de teoría de juegos y depende de la distribución de referencia.
  - Las contribuciones de EBM son las piezas del propio modelo.
  - Por eso no se comparan magnitudes como si fueran la misma cantidad. Se comparan **rankings** (Spearman, coincidencia del top *k*), **direcciones** (signo de la relación entre valor de la variable y contribución) y **patrones** (forma de la curva de EBM frente a la nube de valores SHAP).
- **Interacciones:**
  - Comparación por variable: la contribución de cada interacción de EBM se reparte a partes iguales entre sus dos variables. Es un criterio convencional, no una propiedad del modelo.
  - Se informa también sin repartir: efecto principal e interacción por separado.
  - En CatBoost, los valores SHAP ya incluyen su parte de las interacciones. Las interacciones explícitas se estudian aparte con `ShapInteractionValues`.
- **Reconstrucción aditiva** (control, los dos modelos): por encuentro, la suma de las atribuciones más el término base (valor esperado de SHAP; intercepto de EBM) debe igualar el log-odds predicho, con diferencia ≤ 1e-6. Si no, no se usan esas atribuciones hasta aclarar la causa.

### Análisis

Mismo diseño que la XAI preliminar, para poder compararlos:

| Análisis | Datos | Qué se calcula |
| --- | --- | --- |
| Importancia global | 25 folds, validación | Media de \|atribución\| por variable y fold |
| Acuerdo global CatBoost–EBM | 25 folds | Spearman entre rankings y coincidencia del top 5 (Jaccard), por fold |
| Acuerdo local | 1.000 encuentros fijos del fold (semilla 0, fold 0) | Spearman de las atribuciones por encuentro y coincidencia del top 3 |
| Estabilidad global | 25 folds | Spearman entre todos los pares de folds, por modelo |
| Estabilidad local | 1.000 encuentros de desarrollo, cada uno explicado por los 5 modelos en cuya validación cae | Spearman medio entre las 5 explicaciones y coincidencia del top 3 |
| Fidelidad (borrado) | Semilla 0, fold 0 | AOPC al sustituir las variables más importantes (por atribución local) por su moda o mediana del train del fold, frente a un orden al azar |
| Control de cordura | Semilla 0, fold 0 | Cociente entre la importancia media con etiquetas barajadas y con las reales |
| Interacciones | 25 folds (EBM); 500 encuentros del fold 0 (CatBoost) | Pares que elige EBM en cada fold y su estabilidad; pares con mayor interacción SHAP en CatBoost (`ShapInteractionValues`); coincidencia entre ambos |
| Coherencia con E2 | E2 + importancia global | Parte de la importancia que recae en el historial frente a la pérdida de AP al quitarlo |

### Criterios de calidad (pre-registrados)

Son **criterios diagnósticos orientativos**, no pruebas concluyentes de fiabilidad, y no deciden el modelo. Se señala con una alerta la explicación de un modelo que cumpla cualquiera de estos:

- AOPC no superior al del orden al azar;
- cociente de cordura (etiquetas barajadas / reales) > 0,2;
- estabilidad global media (Spearman entre folds) < 0,8.

Los umbrales son convencionales: superarlos no garantiza que una explicación sea correcta, y quedarse cerca no la invalida.

La prueba de borrado sustituye variables por su moda o mediana, así que puede crear combinaciones de valores poco realistas (por ejemplo, muchos procedimientos con una estancia de un día). Mide cómo reacciona el modelo fuera de la distribución de los datos, y se documenta como limitación.

### Modelos finales

- **Entrenamiento:** CatBoost (*k* de E1), EBM con 3 interacciones, HGB optimizado y logística, cada uno con **un ajuste sobre los 79.472 encuentros de desarrollo**, semilla 0.
- **Congelado:** se guardan en `results/7_fase_final/modelos_finales/`, con su huella SHA-256. E4 los carga sin reentrenar.
- **Explicación descriptiva sobre desarrollo:**
  - curvas de forma de EBM de las 6 variables más importantes, con los valores SHAP de CatBoost superpuestos en los mismos ejes;
  - importancia global de los dos modelos finales.

### Resultados

- **Tablas** en `results/8_xai_final/`: `xai_global_por_fold.csv`, `xai_acuerdo.csv`, `xai_estabilidad.csv`, `xai_fidelidad.csv`, `xai_cordura.csv`, `xai_interacciones.csv`.
- **Figuras:**
  - `fig_e3_importancia.png`: CatBoost frente a EBM, media ± 1 desviación estándar entre folds;
  - `fig_e3_formas.png`: curva de EBM frente a puntos SHAP de CatBoost, 6 variables;
  - `fig_e3_fidelidad.png`;
  - `fig_e3_interacciones.png`.
- **Notebook 05:** la XAI preliminar del HGB queda como parte A (histórica); E3 se añade como parte C.

## E4. Evaluación única en test

E4 mide una sola vez, con los modelos finales congelados, el rendimiento en los pacientes reservados para test, con intervalos bootstrap agrupados por paciente. Sus resultados se informan tal como salgan y no se usan para modificar modelos ni para tomar nuevas decisiones de selección.

### Congelado previo (condición para ejecutar)

Antes de E4 se hace un commit con:

- este protocolo;
- `config_fase_final.py`;
- los resultados de E1–E3;
- los modelos finales con sus huellas;
- los umbrales F2.

Se etiqueta como `congelado-test`. El script de E4:

- se niega a ejecutarse si hay cambios sin confirmar en el repositorio;
- registra el commit y la huella de cada modelo en `e4_registro.json`;
- se niega a sobrescribir `results/9_test/`.

### Qué se evalúa

- **Datos:** los encuentros de los pacientes de `splits/test_patient_nbr.csv`, con la misma limpieza que el desarrollo. Se informa su tasa de reingreso.
- **Modelos:** CatBoost, EBM con 3 interacciones, HGB optimizado y logística (los finales de E3, sin reentrenar), y las tres reglas. **Solo el escenario al alta.**
- **Umbral F2** (análisis secundario): el de `umbrales_f2.json`, fijado con las OOF de desarrollo y el desempate de E2. Se aplica sin cambios y se informa el % de encuentros de test señalados. Solo para los modelos: las reglas no dan probabilidades.

### Métricas

| Métrica | Papel |
| --- | --- |
| AP | Principal |
| ROC-AUC | Secundaria |
| Recall y precisión al 20 % (20 % de encuentros de test con más riesgo; empates al azar, semilla 0) y reingresos captados por 1.000 encuentros | Escenario hipotético de capacidad |
| Brier, pendiente de calibración, media de p − tasa, ECE | Calibración |
| Recall, precisión, F2 y % de encuentros marcados con el umbral F2 de desarrollo | Secundaria |

Las reglas no dan probabilidades: solo se informan AP, ROC-AUC y las métricas al 20 %.

### Incertidumbre y comparaciones

- **Bootstrap agrupado por paciente:** B = 2.000 remuestreos de pacientes con reemplazo, cada uno con todos sus encuentros; semilla 2027. Intervalos de percentiles al 95 %. En cada remuestreo se recalcula todo, también el 20 % de más riesgo.
- **Comparaciones pareadas:** los mismos remuestreos para todos los modelos, de modo que las diferencias son pareadas.
  - Principales: **CatBoost − EBM** (precio de la interpretabilidad) y **CatBoost − HGB** (valor añadido de CatBoost).
  - Secundarias: CatBoost − logística, y cada modelo − regla `number_inpatient`.
  - Se informan ΔAP, Δrecall al 20 % y Δ reingresos captados por 1.000, con su intervalo.
- **Lectura:** sin p-valores ni corrección por comparaciones múltiples. Un intervalo que excluye el 0 se lee como compatible con una diferencia en ese sentido. Uno que incluye el 0 indica incertidumbre sobre la diferencia, no que los modelos sean equivalentes.
- **Optimismo de la validación** (descriptivo): AP de validación cruzada de cada modelo frente a su AP en test con intervalo. La diferencia no se atribuye solo al sesgo de selección, porque también hay variación de muestreo.

### Reglas fijadas antes de ver el test

- Los papeles de los modelos no cambian con el resultado. CatBoost sigue siendo el candidato predictivo principal y EBM la referencia interpretable. Si CatBoost rinde peor que otro modelo en test, se informa y se discute, sin reemplazarlo.
- No se recalibra ni se reajusta ningún umbral con el test.
- Si un error de código obliga a repetir E4, se documenta el error, la corrección y ambos resultados.

El resultado del test es una **estimación final interna**: mismos hospitales y mismo periodo que el desarrollo. No es una validación externa ni temporal.

### Resultados

- **Tablas** en `results/9_test/`:
  - `e4_metricas.csv`: modelo × métrica, con estimación e intervalo;
  - `e4_diferencias.csv`: comparaciones pareadas;
  - `e4_registro.json`: commit, fecha, huellas, nº de encuentros y pacientes, tasa de reingreso.
- **Figuras:**
  - `fig_e4_metricas.png`: AP y recall al 20 % por modelo, con intervalo;
  - `fig_e4_diferencias.png`: diferencias pareadas con intervalo;
  - `fig_e4_capacidad.png`;
  - `fig_e4_calibracion.png`.

## Limitaciones que se documentan

Las limitaciones se documentan en `docs/REGISTRO_EXPERIMENTOS.md` y en el trabajo escrito, sin ejecutar nada nuevo salvo lo indicado en cada experimento.

1. **EDA con todo el dataset.** El EDA inicial (notebook 01) se hizo antes de separar el test y miró relaciones con la variable objetivo.
   - Se completa `eda_replicacion_solo_train.csv`: la columna del dataset completo se rellena **solo con las salidas guardadas** del notebook 01, sin reejecutarlo.
   - Se indica, decisión por decisión, si se mantuvo con solo el train.
   - Se recoge la valoración del profesor: no hace falta empezar de nuevo, porque las decisiones se mantienen y el test no se ha evaluado.
2. **Validación adversaria.** La auditoría (experimento 7) usó las variables del test, no sus etiquetas. Se documenta qué se calculó, que no condujo a ninguna decisión de modelado y que es un uso del test anterior a E4.
3. **Sesgo de selección de hiperparámetros.** La búsqueda y la validación cruzada posterior usan el mismo conjunto de desarrollo, y E1 añade una selección más (las iteraciones). Que la AP de la búsqueda y la de la validación cruzada se parezcan no permite descartar ni cuantificar ese sesgo. No se hace validación cruzada anidada; la estimación final es la del test.
4. **Folds no independientes.** Las diferencias en desarrollo son descriptivas.
5. **Conjunto de variables.** Las 24 variables se eligieron con logística y HGB; no está demostrado que sean las óptimas para CatBoost o EBM.
6. **Escenarios con hiperparámetros fijos.** E2 compara conjuntos de información, no el mejor modelo posible para cada uno.
7. **Disponibilidad temporal.** Los diagnósticos pueden cerrarse después del alta; `n_encuentros_previos` supone que `encounter_id` sigue el orden temporal.
8. **Un solo ajuste final por modelo** (semilla 0). No se estima la variabilidad debida a la semilla del modelo final.
9. **Estimación final interna, no externa.** El test sale de los mismos hospitales y del mismo periodo (1999–2008, EE. UU.) que el desarrollo. Su resultado no es una validación externa ni temporal, y puede no trasladarse a otros periodos o sistemas sanitarios.
10. **Sin interpretación causal de las diferencias entre modelos.** Que EBM rinda menos que CatBoost no mide un “efecto causal” de la interpretabilidad: los modelos difieren en muchas cosas a la vez. La pérdida al quitar un bloque de variables tampoco es el efecto clínico de ese bloque.
11. **Atribuciones no causales.** SHAP y las curvas de EBM describen cómo usa cada modelo las variables, no su efecto clínico. Con variables correlacionadas, la atribución puede repartirse de forma arbitraria entre ellas. SHAP y las contribuciones de EBM no son la misma cantidad.
12. **Perturbaciones poco realistas.** La prueba de borrado de E3 puede generar combinaciones de valores que no aparecen en la práctica; mide la reacción del modelo fuera de la distribución de los datos.
13. **Criterios diagnósticos orientativos.** Los umbrales de estabilidad, AOPC y cordura son convenciones, no pruebas de fiabilidad.

## Código, orden de ejecución y coste

La fase añade tres carpetas de experimentos con la misma forma que las fases 3–5 y solo dos cambios pequeños en `src/`. El cómputo total estimado es de unas 4 horas con 2 núcleos, con tres puntos de parada para revisar antes de seguir.

### Cambios en el código

| Archivo | Cambio | Estado |
| --- | --- | --- |
| `src/.../variables.py` | `SIN_HISTORIAL` y `ESCENARIOS` (al alta 24, sin historial 20, al ingreso 11), en el mismo orden de columnas que el compacto | Hecho (paso 0) |
| `src/.../modeling.py` | `metricas_fold`: las métricas de un fold a partir de probabilidades ya calculadas; la usan `evaluar_fold` y E1 (modelo truncado). `evaluar_fold` da los mismos valores con el mismo orden de columnas | Hecho (paso 0) |
| `src/.../modelos.py` | Sin cambios: `modelos.catboost`, `ebm`, `pipeline_hgb` y `pipeline_logistica` ya reciben las columnas | — |
| `experiments/7_fase_final/config_fase_final.py` | Pre-registro completo de E1–E4 | Hecho (paso 0) |
| `experiments/7_fase_final/experimento.py` | Pasos `iteraciones` (E1), `comprobar_k` (E1 final) y `escenarios` (E2), con sus controles | Hecho (paso 0); figuras de E1 y E2 en un paso posterior sin entrenamiento |
| `tests/test_fase_final.py` | 11 tests con datos sintéticos | Hecho (paso 0) |
| `.gitignore` | `oof/`, `cache/` y `modelos_finales/` de `results/7_fase_final/` | Hecho (paso 0) |
| `experiments/8_xai_final/experimento.py` | E3 y modelos finales | Antes de E3, para revisar |
| `experiments/9_evaluacion_test/evaluacion_test.py` | E4; el único script que lee las etiquetas del test | Antes de E4, para revisar |
| `notebooks/04` y `notebooks/05` | Leen los resultados; celdas de entrenamiento desactivadas | Tras cada experimento |
| `docs/` | Este protocolo como `protocolo_fase_final.md`; registro §15 | Hecho (paso 0) |

Los umbrales F2 no se escriben a mano: `experimento.py escenarios` los calcula con la regla del config y los guarda en `results/7_fase_final/umbrales_f2.json`.

### Orden de ejecución

| Paso | Qué | Entrena | Coste estimado (2 núcleos) | Parada |
| --- | --- | --- | --- | --- |
| 0 | Aprobar el protocolo; commit del protocolo, el config, los cambios de código y los tests | No | — | Aprobación |
| 1 | E1: 25 ajustes de CatBoost con 922 iteraciones, 19 puntos de control | Sí | ≈ 30 min | **Sí**: se informa el *k* elegido y la reproducción con 922 |
| 2 | Documentar las limitaciones (EDA, validación adversaria, sesgo de selección) | No | — | — |
| 3 | E2: 3 escenarios × 4 modelos × 25 folds, más reglas, predicciones OOF y umbrales F2 | Sí | ≈ 2 h (menos si *k* < 922) | **Sí**: controles de reproducción y de truncado |
| 4 | E3: explicaciones en 25 folds, fidelidad, cordura, interacciones y modelos finales | Sí | ≈ 1 h | **Sí**: revisión antes del congelado |
| 5 | Congelado: commit, etiqueta `congelado-test`, huellas de los modelos | No | — | Aprobación explícita para E4 |
| 6 | E4: predicción en test y bootstrap de 2.000 remuestreos | No (carga modelos) | ≈ 10 min | — |
| 7 | Notebooks 04 y 05, documentación, tests y huellas; push a `reorganizacion` | No | — | — |

El coste de E1 y E2 se ha estimado con los tiempos guardados: CatBoost 58 s por fold con 922 iteraciones, EBM 41 s, HGB 6,6 s y logística 1,2 s. Los escenarios con menos variables deberían ser más rápidos. Cabe holgadamente antes de la entrega del 8 de enero.

### Estado del paso 0

Las cinco decisiones pendientes están resueltas (ver Decisiones aprobadas). El paso 0 está hecho y comprobado sin entrenar con los datos del proyecto:

- los 145 tests pasan, entre ellos los 11 nuevos y las huellas de los resultados históricos;
- `evaluar_fold` da los mismos valores, con el mismo orden de columnas, que la versión anterior (datos sintéticos);
- ejecución de principio a fin de `iteraciones`, `comprobar_k` y `escenarios` con datos sintéticos y modelos diminutos: todas las salidas se generan, el truncado coincide exactamente con el reentrenado y la huella de los `csv.gz` es estable.

El siguiente paso es E1, pendiente de vuestra aprobación.
