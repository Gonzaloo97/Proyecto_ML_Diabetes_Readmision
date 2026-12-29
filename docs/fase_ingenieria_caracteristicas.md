# Fase de ingeniería de características (26-dic-2026)

> **Nota (29-dic-2026).** Documento de fase, conservado como se escribió. Precisiones posteriores: (1) "test sin consultar" se refiere a esta fase; el EDA inicial usó todos los datos y la validación adversaria usó las variables del test (no sus etiquetas); desde su separación, el test no se ha usado para entrenar, seleccionar ni evaluar. (2) Las comparaciones en los 25 folds son descriptivas: los folds no son independientes y la búsqueda de hiperparámetros no es anidada. (3) El recall al 20 % es un escenario hipotético de capacidad, no un requisito. (4) El conjunto compacto se eligió con LR y HGB; no necesariamente es el óptimo para otros modelos. Ver `REGISTRO_EXPERIMENTOS.md`.


Todo se ha hecho **solo con train** (79.472 encuentros, 56.014 pacientes) y
con los mismos 25 folds (5 semillas × 5 folds, agrupados por paciente) que el
resto del proyecto. El test no se ha consultado. La regla de decisión se fijó
antes de ejecutar los experimentos (`experiments/3_caracteristicas/config_caracteristicas.py`).

Reproducir: `python experiments/3_caracteristicas/experimento.py <carpeta con diabetic_data.csv e IDS_mapping.csv> results/`
(≈ 31 min en 2 núcleos). Tests: `pytest` (62 tests).

## 1. ¿Es `encounter_id` un orden cronológico fiable?

El dataset no tiene fechas. Se comprobó la hipótesis en los pares de encuentros
consecutivos de un mismo paciente (24.162 pares de train, contados sobre el
CSV en crudo, ver sección 6), comparando con un
orden aleatorio dentro de cada paciente (`results/3_caracteristicas/fe_verificacion_orden_encounter_id.csv`):

| Comprobación | Orden por `encounter_id` | Orden aleatorio |
|---|---|---|
| El tramo de edad **baja** respecto al encuentro anterior | 0,06 % | 3,65 % |
| Encuentros que no son el último del paciente con etiqueta "NO" (sin reingreso) | 1,65 % | 23,2 % |
| Último encuentro del paciente con etiqueta "NO" | 69,3 % | 30,5 % |
| `number_inpatient` ≥ 1 cuando el encuentro anterior fue "<30" | 98,2 % | 82,2 % |

Las tres señales son las esperables si el orden es cronológico: la edad casi
nunca retrocede, un encuentro seguido de otro casi siempre está etiquetado como
reingreso, y si el anterior fue un reingreso precoz, el actual registra una
hospitalización en el último año. **Conclusión:** `encounter_id` es un
indicador fiable del orden temporal dentro de cada paciente (no de la fecha exacta).

## 2. Disponibilidad temporal y ausencia de fuga de cada nueva variable

| Grupo | Variable | Definición | Disponible al alta | Argumento de no-fuga |
|---|---|---|---|---|
| Trayectoria | `reingreso_precoz_previo` | El encuentro anterior tiene etiqueta "<30" | Sí, desde el ingreso | Ver abajo |
| | `n_reingresos_precoces_previos` | Nº de encuentros anteriores con "<30" | Sí | Sus ventanas de 30 días ya están cerradas |
| | `estancia_previa` | Días de estancia del encuentro anterior | Sí | Dato de un alta pasada |
| | `alta_previa_a_centro` | El anterior terminó en traslado a un centro | Sí | Dato de un alta pasada |
| Complicaciones DM | `dm_descompensacion_aguda` | 250.1x–250.3x | Con reservas | Igual que `diag_*_grupo` |
| | `n_complicaciones_cronicas_dm` | Tipos distintos 250.4x–250.7x | Con reservas | Ídem |
| | `dm_no_controlada` | 5.º dígito 2 o 3 | Con reservas | Ídem |
| Comorbilidades | `insuficiencia_cardiaca`, `enfermedad_renal_cronica`, `epoc` | 428; 585–586, 403–404; 490–496 | Con reservas | Ídem |
| | `n_comorbilidades` | Nº de categorías Charlson (Deyo) en los 3 diagnósticos | Con reservas | Ídem |

**La etiqueta del encuentro anterior.** La etiqueta del encuentro *k−1* dice si
hubo reingreso < 30 días tras su alta. Como el encuentro *k* es el siguiente
ingreso del paciente (sección 1), en el momento del ingreso *k* esa etiqueta ya
está determinada: o han pasado más de 30 días (la ventana está cerrada), o el
propio ingreso *k* es el reingreso. Operativamente equivale a "el ingreso actual
ocurre menos de 30 días después del alta anterior", que un hospital conoce por
las fechas. **No es la etiqueta del encuentro actual**, que depende del encuentro
*siguiente*. Las variables se calculan con `shift`/suma acumulada que excluyen
el encuentro actual y todos los posteriores. Un test comprueba que cambiar la
etiqueta o la estancia de encuentros posteriores no altera las variables de los
anteriores (`tests/test_features.py`).

**Reserva.** La etiqueta "<30" del dataset puede referirse a un reingreso en
otro hospital de la red. Si el hospital no lo supiera, la variable operativa
sería la calculada con sus propias fechas. Queda documentado como limitación.

**Descartadas antes de evaluar:** cualquier variable con información de
encuentros posteriores (p. ej. "nº total de encuentros del paciente"), que
fue precisamente la fuga corregida en el EDA.

## 3. Resultados (25 folds, media)

| Modelo | Conjunto | Nº vars | AP (PR-AUC) | ROC-AUC | Recall al 20 % | Pendiente cal. | ECE | Brecha train−val | Entrenamiento por fold |
|---|---|---|---|---|---|---|---|---|---|
| HGB (optimizado) | compacto | 24 | 0,2312 | 0,674 | 0,395 | 0,97 | 0,0065 | 0,109 | 6,6 s |
| | completo | 49 | 0,2327 | 0,675 | 0,394 | 0,98 | 0,0062 | 0,112 | 11,1 s |
| | enriquecido | 35 | 0,2321 | 0,677 | 0,397 | 0,97 | 0,0064 | 0,117 | 7,2 s |
| HGB (original) | compacto | 24 | 0,2285 | 0,675 | 0,390 | 1,05 | 0,0070 | 0,066 | 2,5 s |
| | completo | 49 | 0,2299 | 0,676 | 0,392 | 1,04 | 0,0063 | 0,074 | 4,5 s |
| | enriquecido | 35 | 0,2306 | 0,678 | 0,394 | 1,05 | 0,0074 | 0,069 | 2,7 s |
| Regresión logística | compacto | 24 | 0,2078 | 0,661 | 0,377 | 0,97 | 0,0077 | 0,005 | 1,2 s |
| | completo | 49 | 0,2084 | 0,663 | 0,378 | 0,96 | 0,0079 | 0,007 | 2,7 s |
| | enriquecido | 35 | 0,2119 | 0,665 | 0,383 | 0,96 | 0,0078 | 0,006 | 1,3 s |

Diferencias pareadas frente al compacto (`results/3_caracteristicas/fe_deltas.csv`):

| Conjunto | HGB ΔAP (folds que mejora) | Regla pre-registrada | LR ΔAP (folds que mejora) |
|---|---|---|---|
| + trayectoria | +0,0011 (17/25) | no cumple | +0,0018 (24/25) |
| + complicaciones DM | +0,0003 (15/25) | no cumple | +0,0020 (23/25) |
| + comorbilidades | −0,0001 (10/25) | no cumple | +0,0006 (18/25) |
| enriquecido (las tres) | +0,0009 (16/25) | no cumple | +0,0041 (24/25) |
| completo (fármacos) | +0,0015 (16/25) | no cumple | +0,0006 (16/25) |

![Δ AP por fold frente al compacto](../figures/fig_fe_delta_ap.png)

## 4. Lectura

- **Para el HGB, ningún grupo cumple la regla pre-registrada.** Las ganancias
  (≤ 0,0015) son una décima parte de la variación entre folds (≈ 0,010) y
  mejoran en 10–17 de 25 folds: indistinguibles del ruido. El HGB ya extrae de
  `number_inpatient`, `n_encuentros_previos` y `diag_*_grupo` la información
  que las nuevas variables hacen explícita.
- **Para la regresión logística, el enriquecimiento sí ayuda de forma
  consistente** (+0,004, 24/25 folds), sobre todo trayectoria y complicaciones:
  hacen explícitas no linealidades e interacciones que un modelo lineal no
  construye solo. Aun así la LR enriquecida (0,212) sigue por debajo del HGB compacto (0,231).
- **Comorbilidades:** resultado negativo en los dos modelos.
- **Calibración:** no cambia de forma apreciable en ningún caso. El sobreajuste
  del HGB crece algo con más variables (brecha 0,109 → 0,117).
- **Completo (49):** con el pipeline sin fuga, añadir los fármacos da +0,0015
  al HGB (16/25), dentro del ruido; la estimación anterior era −0,0005. La
  elección del compacto sigue siendo por parsimonia, no por rendimiento.
- **Conclusión:** la ingeniería de características confirma el diagnóstico de
  la fase anterior. El rendimiento está limitado por la información del
  dataset; ni hiperparámetros ni nuevas variables derivadas mueven la AP del
  HGB más allá del ruido.

## 5. El EDA se hizo con todo el dataset (test incluido)

**Qué se vio del test.** El EDA (notebook 01) se hizo antes de separar el
test. Hay dos tipos de decisiones:

1. *Sin mirar el target* (cardinalidad, porcentaje de valores perdidos,
   fármacos casi constantes, códigos de missing ocultos). Usan la
   distribución de X del test, no su etiqueta. Es una información marginal
   que no sesga la estimación del rendimiento; la única que dependía de
   frecuencias, la agrupación de categorías raras, ya se aprende dentro de cada fold.
2. *Mirando el target* (eliminar `weight`, crear los indicadores "¿se midió?",
   corregir `n_encuentros_previos`, agrupar los diagnósticos por separado).

**Comprobación.** Se repitieron en solo train los estadísticos que motivaron
las decisiones del tipo 2 (`results/3_caracteristicas/eda_replicacion_solo_train.csv`):

| Estadístico | Solo train | Dataset completo (notebook 01) |
|---|---|---|
| Tasa <30 con / sin `weight` | 11,81 % / 11,10 % (p = 0,28; n = 2.575 con peso) | 11,17 % / 11,16 % (p ≈ 1) |
| V de Cramér `medical_specialty` | 0,058 | 0,058 |
| V de Cramér `insulin` | 0,041 | 0,043 |
| r rango-biserial `number_inpatient` | 0,211 | 0,21 |
| Tasa <30 por nº de encuentros previos 0/1/2/3+ | 8,8 / 13,8 / 17,0 / 22,7 % | monótona creciente |
| `diag_1/2/3_grupo` | p ≤ 8·10⁻⁸ los tres | p ≈ 0 los tres |

Todas las decisiones se habrían tomado igual con solo train. Son decisiones
gruesas (eliminar, agrupar, crear indicadores), no ajustes finos sobre el
test, y ninguna decisión de modelado (algoritmo, hiperparámetros, conjunto de
variables, umbral) ha usado el test.

**Cómo abordarlo en el artículo.** (i) Declararlo como limitación en una
frase; (ii) citar esta replicación en solo train como evidencia de que no
cambia ninguna decisión; (iii) mantener la evaluación en test única y al
final, con el modelo y el umbral congelados antes; (iv) como buena práctica
para el futuro: separar el test antes de cualquier EDA que mire el target.

## 6. Verificaciones de cierre (27-dic)

**Reproducibilidad desde cero.** `experiments/3_caracteristicas/experimento.py` se volvió a
ejecutar en un proceso nuevo, regenerando los folds con `folds_cv` y sin
ninguna caché (31,6 min). Resultado: las 375 filas (15 configuraciones × 25
folds) coinciden exactamente con las guardadas, con diferencia máxima 0 en AP,
ROC-AUC, AP de train, recall y precisión al 20 %, Brier, pendiente y ECE
(`results/3_caracteristicas/fe_reproducibilidad.csv`). Solo cambian los tiempos de entrenamiento.

**Fallo encontrado y corregido.** El primer intento de reejecución falló:
`__main__` pasaba a `evaluar()` el generador de `folds_cv`, que se agotaba
tras la primera configuración. Los resultados guardados no estaban afectados,
porque en la ejecución original se pasó la lista de folds; el script, ejecutado
tal cual, no los habría reproducido. Ahora `evaluar()` convierte los folds a
lista, comprueba que hay 25 y que cada configuración evalúa los 25, y un test
de regresión lo cubre (63 tests).

**Cobertura.** Las 15 configuraciones tienen sus 25 folds: LR y HGB optimizado
en los 6 conjuntos, y HGB original en los 3 principales, como se pre-registró.

**Pares de encuentros: 24.162 frente a 23.458** (`results/3_caracteristicas/fe_conciliacion_pares.csv`).

| Base | Encuentros | Pacientes | Pares consecutivos |
|---|---|---|---|
| CSV en crudo, pacientes de train | 81.707 | 57.545 | 24.162 |
| Dataset limpio de train | 79.472 | 56.014 | 23.458 |

La verificación de la sección 1 y las variables de trayectoria usan el CSV en
crudo, antes de las exclusiones, a propósito: el historial de un paciente debe
incluir también los encuentros que luego se excluyen. La limpieza quita 2.235
encuentros de train (2.232 por fallecimiento u hospicio y 3 por `gender`
inválido). Con ello desaparecen por completo 1.531 pacientes, y se pierden 704
pares (2.235 − 1.531).
