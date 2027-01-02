# Índice de la documentación

## Orden de lectura

1. `README.md` (raíz): qué es el proyecto, cómo está organizado y cómo se reproduce.
2. `notebooks/01_eda.ipynb` → `05_explicabilidad.ipynb`: el recorrido completo, con código y resultados.
3. `docs/REGISTRO_EXPERIMENTOS.md`: todos los experimentos en una página, con su estado de reproducibilidad.
4. Documentos de detalle de cada fase (abajo), cuando necesites justificar una decisión concreta.

## Mapa: fase → código → resultados → documento → notebook

| Fase | Código | Resultados | Documento | Notebook |
|---|---|---|---|---|
| EDA | `src/diabetes_readmision/eda_utils.py` | — | `Conclusiones_EDA_y_plan_de_preprocesamiento.pdf`, `EDA_documento_explicativo.pdf` | 01 |
| Limpieza | `src/diabetes_readmision/cleaning.py` | `data/processed/` (no versionado) | (en el notebook) | 02 |
| 1. Modelos base | `experiments/1_modelos_base/reglas_base.py` (reglas, ejecutable) y `registro_celdas.py` (histórico) | `results/1_modelos_base/` | `REGISTRO_EXPERIMENTOS.md` §1–5 | 03 §9.1–9.6 |
| 2. Auditoría y optimización | `experiments/2_auditoria_optimizacion/registro_celdas.py` | `results/2_auditoria_optimizacion/` | `REGISTRO_EXPERIMENTOS.md` §7–9 | 03 §9.7–9.8 |
| 3. Ingeniería de características | `experiments/3_caracteristicas/` + `src/.../features.py` | `results/3_caracteristicas/` | `fase_ingenieria_caracteristicas.md` | 03 §9.9 |
| 4. EBM y CatBoost | `experiments/4_ebm_catboost/` | `results/4_ebm_catboost/` | `comparacion_modelos_final.md` | 04 §1–4 |
| 5. Ronda final | `experiments/5_ronda_final/` | `results/5_ronda_final/` | `ronda_final_modelos.md` | 04 §5–7 |
| 6. XAI preliminar (HGB) | `experiments/6_xai_preliminar_hgb/registro_celdas.py` | `results/6_xai_preliminar_hgb/` | `REGISTRO_EXPERIMENTOS.md` §6 | 05, Parte A |
| Reorganización | — | `results/verificacion_reorganizacion.csv`, `results/huellas_sha256.txt` | `REGISTRO_EXPERIMENTOS.md` §13 | — |
| Simplificación y tabla global | `experiments/tabla_comparacion_global.py`, `experiments/1_modelos_base/reglas_base.py` | `results/verificacion_simplificacion.csv`, `results/tabla_comparacion_global.csv`, `figures/fig_compromisos_modelos.png` | `REGISTRO_EXPERIMENTOS.md` §14 | 03 §9.1, 04 §6 |
| Fase final (protocolo y paso 0) | `experiments/7_fase_final/` (config y E1/E2) | `results/7_fase_final/` (tras E1 y E2) | `protocolo_fase_final.md`, `REGISTRO_EXPERIMENTOS.md` §15 | 04 y 05 (tras cada experimento) |

## Documentos

| Documento | Contenido |
|---|---|
| `REGISTRO_EXPERIMENTOS.md` | Todos los experimentos: hipótesis, configuración, método, resultado, conclusión, versión del pipeline y estado de reproducibilidad |
| `fase_ingenieria_caracteristicas.md` | Verificación de `encounter_id`, disponibilidad temporal de las nuevas variables, resultados y limitación del EDA con el test |
| `comparacion_modelos_final.md` | Comparación EBM / CatBoost frente a HGB y logística (fase 4) |
| `ronda_final_modelos.md` | Ablación de CatBoost, XGBoost, ponderación y SMOTENC (fase 5) |
| `Conclusiones_EDA_y_plan_de_preprocesamiento.pdf`, `EDA_documento_explicativo.pdf` | EDA (octubre-noviembre) |
| `historial/propuesta_comparacion_modelos.md` | Propuesta ya ejecutada (fase 4); se conserva como registro |

**Recomendaciones de modelo en los documentos de fase.** `comparacion_modelos_final.md` y `ronda_final_modelos.md` terminan con la recomendación que se hizo en su momento. Son propuestas, no decisiones: la selección del modelo definitivo sigue abierta.

**Rutas antiguas.** Los ficheros `experiments/<fase>/config_*.py` son pre-registros: se conservan tal como se escribieron, así que dentro pueden citar rutas anteriores a la reorganización (p. ej. `results/fe_cv_25folds.csv`, hoy en `results/3_caracteristicas/`). Las celdas de `registro_celdas.py` también usan las rutas de la máquina donde se ejecutaron.

**Scripts ejecutables y registros históricos.** Los `experimento.py`, `reglas_base.py` y `tabla_comparacion_global.py` se ejecutan solos (ver el README). Los `registro_celdas.py` se conservan sin cambios y son registros: la copia literal de las celdas que se ejecutaron en su día, que no se ejecutan tal cual.
