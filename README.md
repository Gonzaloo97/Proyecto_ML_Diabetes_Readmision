# Predicción de readmisión hospitalaria precoz en pacientes con diabetes

Proyecto de la asignatura Aprendizaje Automático + XAI (1MUIAP, ICAI — Comillas).

**Pregunta:** ¿qué información clínica y asistencial permite predecir el reingreso hospitalario en menos de 30 días en pacientes con diabetes, cuánto aporta cada grupo de variables, y cómo se explican las predicciones para que sean útiles a una enfermera gestora de casos?

Para que las métricas sean interpretables se evalúa, entre otras, el **recall al 20 % de capacidad**: qué fracción de los reingresos estaría entre el 20 % de encuentros con mayor riesgo. Es un **escenario hipotético** de evaluación, no un requisito de ningún hospital ni de ninguna parte interesada. No hay que confundirlo con el 20 % de pacientes reservado para el test ni con un umbral de probabilidad (ver notebook 03, sección 7).

**Datos:** [Diabetes 130-US hospitals 1999–2008](https://archive.ics.uci.edu/dataset/296/diabetes+130-us+hospitals+for+years+1999-2008) (ver `data/raw/README.md`).

**Fase final (2-ene-2027):** protocolo prospectivo aprobado (`docs/protocolo_fase_final.md`) y paso 0 hecho (pre-registro, escenarios y script de E1/E2, sin entrenar). CatBoost es el candidato predictivo principal y EBM con 3 interacciones la referencia interpretable; E1 está pendiente de aprobación y el test sigue sin evaluar.

**Estado (29-dic-2026):** fase de modelado terminada en validación cruzada y código simplificado. **Selección del modelo definitivo abierta** (candidatos: CatBoost y HGB; EBM como referencia interpretable), pendiente de la valoración del profesor. La explicabilidad disponible es preliminar (HGB).

**Uso del conjunto de test.** El EDA inicial (notebook 01) se hizo con todos los datos, test incluido, y la validación adversaria de la auditoría usó las variables del test (no sus etiquetas). Desde que se separó, el test **no se ha usado** para entrenar, elegir hiperparámetros o variables, ni para medir el rendimiento. La valoración de esta limitación queda pendiente del profesor (detalle en `docs/fase_ingenieria_caracteristicas.md` y en el notebook 03, sección 2).

**Cómo leer los resultados.** Todas las cifras son medias en 25 folds de validación del train. Esos folds **no son independientes** y la búsqueda de hiperparámetros **no es una validación cruzada anidada**, así que las comparaciones ("mejor en 24/25 folds") son **descriptivas**, no diferencias demostradas estadísticamente. El conjunto compacto de 24 variables se eligió con logística y HGB; no está demostrado que sea el óptimo para CatBoost. La configuración de XGBoost "de Afridi et al." es una aproximación con la información disponible, no una reproducción verificada.

## Cómo estudiar el proyecto (orden recomendado)

| Paso | Notebook | Qué aprenderás |
|---|---|---|
| 1 | `notebooks/01_eda.ipynb` | Las variables, los valores perdidos, el target y las decisiones de limpieza |
| 2 | `notebooks/02_limpieza.ipynb` | Cómo se aplican esas decisiones (`cleaning.py`) y qué dataset sale |
| 3 | `notebooks/03_modelado.ipynb` | X e y, split por paciente, validación cruzada, preprocesado sin fuga, modelos, `fit`/`predict_proba`, métricas y experimentos de las fases 1–3 |
| 4 | `notebooks/04_comparacion_modelos.ipynb` | EBM, CatBoost, XGBoost, ponderación de clases, SMOTENC y comparación global |
| 5 | `notebooks/05_explicabilidad.ipynb` | XAI preliminar del HGB (Parte A) y plan para el modelo definitivo (Parte B) |

Después, `docs/REGISTRO_EXPERIMENTOS.md` resume cada experimento (hipótesis, configuración, método, resultado, conclusión y estado de reproducibilidad), y `docs/INDICE.md` dice qué documento leer para cada tema.

Los notebooks 03–05 **no entrenan modelos**: leen los resultados guardados en `results/` y muestran el código real de los módulos, con ejemplos de cómo se define, entrena y evalúa un modelo (las celdas de entrenamiento están desactivadas con `EJECUTAR_ENTRENAMIENTO = False`). Se ejecutan en uno o dos minutos.

La tabla con **todos los modelos y baselines** (AP en train y validación, brecha, ROC-AUC, recall y precisión al 20 %, Brier, calibración, tiempo, nº de variables, complejidad, interpretabilidad, ventajas e inconvenientes, y si cada fila es comparable) está en `results/tabla_comparacion_global.csv`, y la figura de compromisos en `figures/fig_compromisos_modelos.png` (notebook 04, sección 6).

## Estructura

```
├── data/raw/                 CSV originales (no versionados; ver data/raw/README.md)
├── data/processed/           dataset limpio que genera 02_limpieza (no versionado)
├── notebooks/                01–05, en orden de estudio
├── src/diabetes_readmision/  código reutilizable
│   ├── variables.py          listas de variables, tipos y disponibilidad temporal
│   ├── cleaning.py           limpieza (una función por decisión del EDA)
│   ├── eda_utils.py          funciones del EDA (p. ej. agrupar_icd9)
│   ├── features.py           variables de la fase de ingeniería de características
│   ├── modeling.py           carga, partición guardada, folds, preprocesado, métricas, evaluar_fold
│   ├── modelos.py            DEFINICIÓN de todos los modelos (pipelines)
│   └── configuraciones.py    HIPERPARÁMETROS de todos los modelos
├── experiments/              un subdirectorio por fase
│   ├── tabla_comparacion_global.py  tabla y figura de todos los modelos (solo lee results/)
│   ├── 1_modelos_base/       reglas_base.py (ejecutable), registro_celdas.py (histórico)
│   ├── 2_auditoria_optimizacion/  registro_celdas.py
│   ├── 3_caracteristicas/    config_caracteristicas.py, experimento.py, registro_celdas.py
│   ├── 4_ebm_catboost/       config_ebm_catboost.py, experimento.py, registro_celdas.py
│   ├── 5_ronda_final/        config_ronda_final.py, experimento.py, registro_celdas.py
│   └── 6_xai_preliminar_hgb/ registro_celdas.py
├── results/                  resultados, con la misma numeración que experiments/,
│                             más tabla_comparacion_global.csv y las verificaciones
├── figures/                  figuras para el artículo y la presentación
├── splits/test_patient_nbr.csv   pacientes del test: la REFERENCIA que cargan todos los experimentos
├── docs/                     registro de experimentos, índice, documentos de cada fase
└── tests/                    tests de limpieza, variables, modelos, configuraciones y huellas
```

**¿Dónde está cada cosa del modelado?**
- **Dónde se definen los modelos:** `src/diabetes_readmision/modelos.py`.
- **Sus hiperparámetros:** `src/diabetes_readmision/configuraciones.py`, comentados uno a uno.
- **Dónde se entrenan:** en la función `evaluar()` de cada `experiments/<fase>/experimento.py`, con un bucle sobre los 25 folds que llama a `modeling.evaluar_fold` (`fit`, `predict_proba` y métricas).
- **La partición de test:** `splits/test_patient_nbr.csv`, leída con `modeling.pacientes_test_guardados()` o `modeling.cargar_train()`. Ningún experimento la vuelve a generar; `modeling.separar_test` solo documenta cómo se generó.
- **La validación cruzada:** `modeling.folds_cv` (`StratifiedGroupKFold` por paciente, 5 folds × 5 semillas).
- **La búsqueda de hiperparámetros:** `RandomizedSearchCV` con 3 folds agrupados (funciones `buscar` de las fases 4 y 5; celda 20 del registro de la fase 2).

## Instalación

Requisitos: Python 3.11 o posterior y [uv](https://docs.astral.sh/uv/). Las dependencias están en `pyproject.toml` y fijadas en `uv.lock` (también exportadas a `requirements.txt` para `pip install -r requirements.txt`). Las principales: pandas 3, scikit-learn 1.9, catboost 1.2.10, interpret 0.7.8 (EBM), xgboost, imbalanced-learn 0.14.2 (SMOTENC), shap y matplotlib.

```bash
uv sync                                   # crea .venv con las dependencias fijadas en uv.lock
uv run python -m ipykernel install --user --name diabetes-readmision --display-name "Python (diabetes-readmision)"
uv run jupyter lab                        # abrir los notebooks con ese kernel
```

**Datos.** Descarga `diabetic_data.csv` e `IDS_mapping.csv` (ver `data/raw/README.md`) y colócalos en `data/raw/`. Todas las rutas del proyecto son relativas a la raíz del repositorio: los scripts se ejecutan desde la raíz y los notebooks desde `notebooks/`.

## Reproducir

Todos los comandos, desde la raíz del repositorio.

**1. Comprobaciones (no entrenan, segundos):**

```bash
uv run pytest                             # tests del código y huellas SHA-256 de los resultados
```

`tests/test_huellas.py` comprueba que ningún fichero de `results/huellas_sha256.txt` ha cambiado. Normaliza los finales de línea, así que no da falsos errores en Windows (y `.gitattributes` evita que git los convierta al clonar). En Linux o macOS también vale `sha256sum -c results/huellas_sha256.txt`.

**2. Tablas y figuras a partir de los resultados guardados (no entrenan, segundos):**

```bash
uv run python experiments/1_modelos_base/reglas_base.py      # reglas de referencia -> results/1_modelos_base/reglas_base_recalculadas.csv
uv run python experiments/tabla_comparacion_global.py        # -> results/tabla_comparacion_global.csv y figures/fig_compromisos_modelos.png
```

`reglas_base.py` no entrena nada (las reglas no tienen parámetros); necesita los datos en `data/raw/` y comprueba que la AP y el ROC-AUC coinciden con los guardados en la fase 1.

**3. Notebooks (no entrenan; 1–2 min cada uno):**

```bash
cd notebooks
uv run jupyter nbconvert --to notebook --execute --inplace 03_modelado.ipynb   # y 04, 05
```

**Qué notebooks se han reejecutado y con qué datos:**

| Notebook | Última ejecución | Datos que usa |
|---|---|---|
| 01_eda | Octubre–noviembre de 2026 (ejecución original). **No se ha reejecutado** en la reorganización ni en la simplificación: solo se añadió una nota en Markdown y se comprobó que sus salidas guardadas no contienen errores | **Todo el dataset, test incluido** (es el EDA inicial, anterior a la separación del test) |
| 02_limpieza | 28-dic-2026 | Todo el dataset: aplica reglas de limpieza fijas, sin aprender nada de los datos ni usar el target |
| 03–05 | 29-dic-2026 | Solo el conjunto de desarrollo y resultados guardados; del test solo se cuentan las filas (03) |

Si reejecutas el 01, vuelves a hacer el EDA con todo el dataset; la replicación de sus decisiones con solo el train está en `results/3_caracteristicas/eda_replicacion_solo_train.csv`.

**4. Experimentos (SÍ entrenan; usa una carpeta de salida nueva para no sobrescribir `results/`):**

```bash
uv run python experiments/3_caracteristicas/experimento.py data/raw /tmp/salida_fase3              # ≈ 32 min
uv run python experiments/4_ebm_catboost/experimento.py buscar  data/raw /tmp/salida_fase4         # ≈ 75 min
uv run python experiments/4_ebm_catboost/experimento.py evaluar data/raw /tmp/salida_fase4         # ≈ 90 min
uv run python experiments/5_ronda_final/experimento.py data/raw /tmp/salida_fase5                  # ≈ 60 min
```

Tiempos con 2 núcleos. Después, compara la carpeta de salida con `results/<fase>/`.

**Estado de reproducibilidad** (detalle en `docs/REGISTRO_EXPERIMENTOS.md`):

| Fase | Código | Estado |
|---|---|---|
| 1. Reglas de referencia | `reglas_base.py` (autónomo) | **Comprobado**: AP y ROC-AUC idénticos; recall recalculado con el desempate actual |
| 1–2. Logística, RF, HGB, bloques, auditoría, búsqueda y original frente a optimizada | `registro_celdas.py` (histórico) | Recuperado; reproducción **pendiente** (requiere reentrenar) |
| 3. Ingeniería de características | `experimento.py` | Reproducida desde cero; resultados idénticos |
| 4. EBM y CatBoost · 5. Ronda final | `experimento.py` | 2 folds por modelo repetidos; resultados idénticos |
| 6. XAI preliminar | `registro_celdas.py` (histórico) | Recuperado; reproducción pendiente |

Los `registro_celdas.py` son **registros históricos** y se conservan sin cambios: copia literal de las celdas que se ejecutaron, que dependen unas de otras y de rutas de aquella máquina. No están pensados para ejecutarse tal cual.

**Scripts autónomos de las fases históricas (1, 2 y 6):**

| Experimento histórico | Script autónomo | Estado |
|---|---|---|
| Reglas de referencia (fase 1, exp. 1) | `experiments/1_modelos_base/reglas_base.py` | **Creado y comprobado** (no entrena) |
| Tabla comparativa de todas las fases | `experiments/tabla_comparacion_global.py` | **Creado** (solo lee resultados guardados) |
| Logística con y sin `class_weight` (exp. 2) | — | **Pendiente**: solo `registro_celdas.py` |
| Logística: conjuntos y umbral F2 (exp. 3) | — | **Pendiente** |
| Random Forest y HGB de la fase 1 (exp. 4) | — | **Pendiente** |
| Bloques clínicos y umbral F2 del HGB (exp. 5) | — | **Pendiente** |
| Conjunto compacto y XAI preliminar (exp. 6) | — | **Pendiente** |
| Auditoría (exp. 7) | — | **Pendiente** |
| Búsqueda y original frente a optimizada (exp. 8–9) | — | **Pendiente** |

Los pendientes entrenan modelos: convertirlos sin poder comprobar que reproducen los resultados guardados dejaría scripts sin verificar, así que se dejan para cuando se pueda reentrenar.

**Código simplificado (29-dic).** `modeling.py`, `modelos.py` y los scripts de las fases 3–5 se reescribieron para que sean más simples (cuatro clases propias en lugar de siete, funciones en lugar de envoltorios). Las cuatro que quedan existen porque tienen que aprender algo en `fit` con el train de cada fold o porque scikit-learn lo exige. La metodología no cambia: el peso de XGBoost se sigue calculando dentro de cada fold y el redondeo tras SMOTENC sigue recortando al rango del train. La equivalencia se comprobó **sin entrenar con datos del proyecto** (`results/verificacion_simplificacion.csv`): mismas predicciones en datos sintéticos para las 27 configuraciones, el peso de XGBoost en un fold interno y el redondeo fuera de rango, mismos datos, folds, transformaciones y métricas en los datos reales, y mismos resúmenes recalculados desde los CSV guardados. Que el código simplificado dé los mismos resultados al reentrenar con los datos reales queda pendiente.

## Reglas del proyecto

- El test se usa **una sola vez**, al final, con el modelo y el umbral ya fijados, y siempre con la partición guardada en `splits/test_patient_nbr.csv`.
- Todo el preprocesado y el remuestreo se ajustan **dentro de cada fold**.
- Los criterios de cada ronda de experimentos se fijan por escrito **antes** de ejecutarla (`experiments/<fase>/config_*.py`).
