# Última comparación de modelos: EBM y CatBoost (27-dic-2026)

> **Nota (29-dic-2026).** Documento de fase, conservado como se escribió. Precisiones posteriores: (1) "test sin consultar" se refiere a esta fase; el EDA inicial usó todos los datos y la validación adversaria usó las variables del test (no sus etiquetas); desde su separación, el test no se ha usado para entrenar, seleccionar ni evaluar. (2) Las comparaciones en los 25 folds son descriptivas: los folds no son independientes y la búsqueda de hiperparámetros no es anidada. (3) El recall al 20 % es un escenario hipotético de capacidad, no un requisito. (4) El conjunto compacto se eligió con LR y HGB; no necesariamente es el óptimo para otros modelos. Ver `REGISTRO_EXPERIMENTOS.md`.


Solo train, conjunto compacto (24 variables), mismos 25 folds y mismas
métricas que el resto del proyecto. **Test sin consultar.** Criterios
pre-registrados en `experiments/4_ebm_catboost/config_ebm_catboost.py` (commit `dd618fe`, anterior a
cualquier ejecución).

Reproducir: `python experiments/4_ebm_catboost/experimento.py {buscar|evaluar|resumir} <carpeta raw> results/4_ebm_catboost`
(búsqueda ≈ 1 h 15 min; evaluación ≈ 1 h 30 min en 2 núcleos). Versiones en
`results/4_ebm_catboost/mc_entorno.json` y `pyproject.toml` (interpret 0.7.8, catboost
1.2.10, scikit-learn 1.9.1). Semillas: búsqueda CV 123, muestreo 7, modelos =
semilla del fold.

## Protocolo

- **Sin early stopping por filas.** EBM con `early_stopping_rounds=0`, que
  entrena exactamente `max_rounds` (el bagging externo solo submuestrea filas).
  CatBoost sin `eval_set` ni `use_best_model`, que entrena exactamente
  `iterations`. El número de iteraciones se optimizó en los dos.
- **CatBoost sin fuga de categóricas.** Las target statistics ordenadas se
  aprenden solo con el train del fold y la validación nunca entra en `fit`.
  Un test lo comprueba: invertir las etiquetas de validación no cambia
  ninguna predicción (`tests/test_modelos.py`).
- **Búsqueda:** `RandomizedSearchCV` con 3 folds agrupados por paciente.
  EBM: 5 configuraciones por nivel de interacciones (0, 3 y 10 pares), las
  mismas en los tres niveles. CatBoost: 16 configuraciones.
- **Evaluación:** la configuración elegida de cada modelo en los 25 folds,
  pareada con los resultados guardados del HGB y la logística.

## Resultados de la búsqueda (AP, 3 folds)

| Modelo | Mejor AP | Configuración elegida |
|---|---|---|
| EBM, 0 interacciones | 0,2112 | lr 0,0062, 4.239 iteraciones, max_bins 1024, min_samples_leaf 50, max_leaves 2, smoothing 0 |
| EBM, 3 interacciones | 0,2130 | ídem |
| EBM, 10 interacciones | 0,2126 | ídem |
| CatBoost | 0,2385 | depth 7, 922 iteraciones, lr 0,054, l2_leaf_reg 5,45, one_hot_max_size 2 |
| *HGB (búsqueda anterior)* | *0,2301* | |

En CatBoost, 11 de las 16 configuraciones superan la mejor del HGB
(mediana 0,2349): la ventaja no depende de haber dado con una configuración
afortunada. En la EBM, las cinco configuraciones quedan entre 0,207 y 0,213
y la mejor está en el borde inferior del rango de learning rate. Es una
limitación del espacio explorado, pero la variación entre configuraciones
(≤ 0,007) es pequeña frente a la distancia al HGB (≈ 0,016).

## Resultados en los 25 folds

| Modelo | AP (± sd) | ΔAP frente a HGB (folds que mejora) | ROC-AUC | Recall al 20 % | Pendiente cal. | ECE | Brecha train−val | Peor fold | Entrenamiento por fold |
|---|---|---|---|---|---|---|---|---|---|
| **CatBoost** | **0,2399 ± 0,012** | **+0,0087 (24/25)** | 0,678 | 0,398 | 0,98 | 0,0066 | 0,150 | 0,216 | 58 s |
| HGB optimizado (referencia) | 0,2312 ± 0,011 | — | 0,674 | 0,395 | 0,97 | 0,0065 | 0,109 | 0,212* | 6,6 s |
| EBM, 3 interacciones | 0,2152 ± 0,008 | −0,0160 (0/25) | 0,665 | 0,385 | 0,92 | 0,0066 | 0,021 | 0,197 | 41 s |
| EBM, 10 interacciones | 0,2144 ± 0,009 | −0,0167 (0/25) | 0,664 | 0,381 | 0,88 | 0,0078 | 0,039 | 0,193 | 78 s |
| EBM, 0 interacciones | 0,2116 ± 0,009 | −0,0195 (0/25) | 0,660 | 0,380 | 0,94 | 0,0076 | 0,014 | 0,196 | 34 s |
| Logística enriquecida (35) | 0,2119 ± 0,008 | −0,0193 (0/25) | 0,665 | 0,383 | 0,96 | 0,0078 | 0,006 | 0,197 | 1,3 s |
| Logística (24) | 0,2078 ± 0,008 | −0,0234 (0/25) | 0,661 | 0,377 | 0,97 | 0,0077 | 0,005 | 0,196 | 1,2 s |

\* Peor fold del HGB, calculado a partir de `results/3_caracteristicas/fe_cv_25folds.csv`.

![Comparación de modelos](../figures/fig_mc_comparacion_modelos.png)

**Reproducibilidad:** dos folds de cada modelo (semilla 0 fold 0 y
semilla 3 fold 2) reentrenados en un proceso nuevo dan la misma AP, con
diferencias ≤ 10⁻¹⁶ (`results/4_ebm_catboost/mc_reproducibilidad.csv`).

## Aplicación de las reglas pre-registradas

| Regla | Resultado |
|---|---|
| A. Sustituir al HGB (ΔAP ≥ +0,002, ≥ 18/25 folds, calibración comparable) | **CatBoost la cumple**: +0,0087, 24/25, Δ\|pendiente−1\| = −0,0002, ΔECE = +0,0001 |
| B. EBM como alternativa interpretable (ΔAP ≥ −0,005, Δrecall ≥ −0,01, calibración comparable) | **Ninguna EBM la cumple.** La mejor, con 3 interacciones, pierde 0,016 de AP. EBM con 10 interacciones: además, calibración no comparable (pendiente 0,88) |
| C. Elección entre EBMs (menos interacciones a ≤ 0,002 de la mejor) | EBM con 3 interacciones. La de 10 no mejora y la de 0 pierde 0,0036 |

## Lectura

1. **CatBoost es el primer cambio del proyecto que mejora claramente por
   encima del ruido** (+0,009 de AP, ≈ 2 desviaciones de la diferencia
   pareada, en 24/25 folds). También mejora la ROC-AUC (+0,003) y el recall
   al 20 % (+0,003), con la misma calibración. Esto matiza la conclusión
   anterior: ni los hiperparámetros del HGB ni las variables nuevas mejoraban,
   pero una codificación distinta de las categóricas sí extrae información
   adicional. La hipótesis H2 (target statistics ordenadas frente al one-hot
   con raras agrupadas) es la explicación más plausible. Confirmarla
   requeriría una ablación (CatBoost con one-hot de todas las categóricas)
   que no se ha ejecutado.
2. **Coste de CatBoost:** más sobreajuste nominal (brecha 0,150 frente a
   0,109, sin pérdida en validación) y unas 9 veces más tiempo de
   entrenamiento (58 s frente a 6,6 s por fold). La predicción sigue siendo
   instantánea.
3. **Las EBM son tan buenas como la logística enriquecida, no como el
   boosting.** La EBM sin interacciones (0,2116) iguala a la logística
   enriquecida (0,2119): sus funciones de forma capturan automáticamente las no
   linealidades que en la logística hubo que construir a mano. Tres
   interacciones añaden +0,0036 y diez no añaden nada más. La distancia
   restante al boosting (≈ 0,016–0,025) indica que la señal útil depende de
   interacciones de orden superior y de la codificación de categóricas.
4. **La calibración de las EBM es algo peor** (pendiente 0,88–0,94, probabilidades
   algo extremas), aunque el ECE es similar.

## Recomendación (pendiente de decisión conjunta)

- **Modelo principal: CatBoost (24 variables).** Lo determina la regla A
  pre-registrada, y además gana en ROC-AUC, recall al 20 % y peor fold,
  con la misma calibración.
- **XAI con CatBoost:** CatBoost calcula SHAP exacto (TreeSHAP) de forma nativa
  sobre las **variables originales**, sin agregar columnas one-hot, y también
  valores de interacción SHAP. Hay que **rehacer la XAI** (importancia global,
  fidelidad, cordura, estabilidad) sobre CatBoost, porque la actual es del HGB.
- **Modelo interpretable de referencia: EBM con 3 interacciones**, no como
  alternativa (no cumple la regla B), sino como contraste "caja blanca": sus
  funciones de forma son exactas y sirven para validar que las explicaciones
  SHAP de CatBoost cuentan la misma historia clínica. Supera a la logística
  enriquecida (+0,003) con explicaciones igual de directas. La logística se
  mantiene como baseline clásico.
- **HGB:** pasa a ser una referencia más de la tabla comparativa.
- **Antes del test:** fijar el umbral (F2 o capacidad del 20 %) con CatBoost
  dentro de los folds, igual que se hizo con el HGB.
