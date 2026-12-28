# Predicción de readmisión hospitalaria precoz en pacientes con diabetes

Proyecto de la asignatura Aprendizaje Automático + XAI (1MUIAP, ICAI — Comillas).

**Pregunta:** ¿qué información clínica y asistencial permite predecir el reingreso hospitalario en menos de 30 días en pacientes con diabetes, cuánto aporta cada grupo de variables, y cómo se explican las predicciones para que sean útiles a una enfermera gestora de casos que puede hacer seguimiento al 20 % de los pacientes de mayor riesgo?

**Datos:** [Diabetes 130-US hospitals 1999–2008](https://archive.ics.uci.edu/dataset/296/diabetes+130-us+hospitals+for+years+1999-2008) (ver `data/raw/README.md`).

**Estado (28-dic-2026):** fase de modelado terminada en validación cruzada. **Selección del modelo definitivo abierta** (candidatos: CatBoost y HGB; EBM como referencia interpretable). **El conjunto de test no se ha consultado.** La explicabilidad disponible es preliminar (HGB).

## Cómo estudiar el proyecto (orden recomendado)

| Paso | Notebook | Qué aprenderás |
|---|---|---|
| 1 | `notebooks/01_eda.ipynb` | Las variables, los valores perdidos, el target y las decisiones de limpieza |
| 2 | `notebooks/02_limpieza.ipynb` | Cómo se aplican esas decisiones (`cleaning.py`) y qué dataset sale |
| 3 | `notebooks/03_modelado.ipynb` | X e y, split por paciente, validación cruzada, preprocesado sin fuga, modelos, `fit`/`predict_proba`, métricas y experimentos de las fases 1–3 |
| 4 | `notebooks/04_comparacion_modelos.ipynb` | EBM, CatBoost, XGBoost, ponderación de clases, SMOTENC y comparación global |
| 5 | `notebooks/05_explicabilidad.ipynb` | XAI preliminar del HGB (Parte A) y plan para el modelo definitivo (Parte B) |

Después, `docs/REGISTRO_EXPERIMENTOS.md` resume cada experimento (hipótesis, configuración, método, resultado, conclusión y estado de reproducibilidad), y `docs/INDICE.md` dice qué documento leer para cada tema.

Los notebooks 03–05 **no entrenan modelos**: leen los resultados guardados en `results/` y muestran el código real de los módulos. Se ejecutan en menos de un minuto.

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
│   ├── modeling.py           carga, split por paciente, folds, preprocesado, métricas
│   ├── modelos.py            DEFINICIÓN de todos los modelos (pipelines)
│   └── configuraciones.py    HIPERPARÁMETROS de todos los modelos
├── experiments/              un subdirectorio por fase
│   ├── 1_modelos_base/       registro_celdas.py (código histórico recuperado)
│   ├── 2_auditoria_optimizacion/  registro_celdas.py
│   ├── 3_caracteristicas/    config_caracteristicas.py, experimento.py, registro_celdas.py
│   ├── 4_ebm_catboost/       config_ebm_catboost.py, experimento.py, registro_celdas.py
│   ├── 5_ronda_final/        config_ronda_final.py, experimento.py, registro_celdas.py
│   └── 6_xai_preliminar_hgb/ registro_celdas.py
├── results/                  resultados, con la misma numeración que experiments/
├── figures/                  figuras para el artículo y la presentación
├── splits/test_patient_nbr.csv   pacientes del test (no se usan hasta la evaluación final)
├── docs/                     registro de experimentos, índice, documentos de cada fase
└── tests/                    tests de limpieza, variables, modelos y configuraciones
```

**¿Dónde está cada cosa del modelado?**
- **Dónde se definen los modelos:** `src/diabetes_readmision/modelos.py`.
- **Sus hiperparámetros:** `src/diabetes_readmision/configuraciones.py`, comentados uno a uno.
- **Dónde se entrenan:** en la función `evaluar()` de cada `experiments/<fase>/experimento.py`, con un bucle sobre los 25 folds que llama a `fit` y `predict_proba`.
- **La validación cruzada:** `modeling.folds_cv` (`StratifiedGroupKFold` por paciente, 5 folds × 5 semillas).
- **La búsqueda de hiperparámetros:** `RandomizedSearchCV` con 3 folds agrupados (funciones `buscar` de las fases 4 y 5; celda 20 del registro de la fase 2).

## Instalación

Con [uv](https://docs.astral.sh/uv/):

```bash
uv sync                                   # crea .venv con las dependencias fijadas en uv.lock
uv run python -m ipykernel install --user --name diabetes-readmision --display-name "Python (diabetes-readmision)"
uv run jupyter lab                        # abrir los notebooks con ese kernel
```

Descarga `diabetic_data.csv` e `IDS_mapping.csv` y colócalos en `data/raw/`.

## Reproducir

```bash
uv run pytest                             # 72 tests (no necesitan los datos)

# Notebooks (no entrenan; leen results/)
uv run jupyter nbconvert --to notebook --execute --inplace notebooks/02_limpieza.ipynb   # y 03, 04, 05

# Experimentos (SÍ entrenan; sobrescriben results/<fase>/ si se indica esa carpeta)
uv run python experiments/3_caracteristicas/experimento.py data/raw /tmp/salida_fase3              # ≈ 32 min
uv run python experiments/4_ebm_catboost/experimento.py buscar  data/raw /tmp/salida_fase4         # ≈ 75 min
uv run python experiments/4_ebm_catboost/experimento.py evaluar data/raw /tmp/salida_fase4         # ≈ 90 min
uv run python experiments/5_ronda_final/experimento.py data/raw /tmp/salida_fase5                  # ≈ 60 min
```

Tiempos con 2 núcleos. Para no sobrescribir los resultados originales, usa una carpeta de salida nueva y compara con `results/`. Las fases 1, 2 y 6 solo tienen el código histórico recuperado (`registro_celdas.py`): sus celdas dependen unas de otras y no se ejecutan tal cual (ver el registro de experimentos).

**Estado de reproducibilidad** (detalle en `docs/REGISTRO_EXPERIMENTOS.md`):

| Fase | Estado |
|---|---|
| 3. Ingeniería de características | Reproducida desde cero; resultados idénticos |
| 4. EBM y CatBoost · 5. Ronda final | 2 folds por modelo repetidos; resultados idénticos |
| 1, 2 y 6 (modelos base, auditoría y optimización, XAI preliminar) | Código recuperado; reproducción pendiente |

`results/huellas_sha256.txt` guarda la huella de cada fichero de resultados, para comprobar que no cambian: `sha256sum -c results/huellas_sha256.txt`.

## Reglas del proyecto

- El test se usa **una sola vez**, al final, con el modelo y el umbral ya fijados.
- Todo el preprocesado y el remuestreo se ajustan **dentro de cada fold**.
- Los criterios de cada ronda de experimentos se fijan por escrito **antes** de ejecutarla (`experiments/<fase>/config_*.py`).
