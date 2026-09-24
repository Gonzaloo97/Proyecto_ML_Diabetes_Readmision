# Predicción de readmisión hospitalaria precoz en pacientes con diabetes

Proyecto de la asignatura Aprendizaje Automático (1MUIAP, ICAI — Comillas).

Pregunta principal: *¿Qué información clínica y asistencial permite predecir la
readmisión hospitalaria precoz (`<30` días) en pacientes con diabetes, cuánto
aporta cada grupo de variables —organizadas por dominio clínico y por momento
de disponibilidad— a la capacidad predictiva, y cómo se sostiene esa capacidad
al evaluar sobre pacientes completamente no vistos?*

Dataset: [Diabetes 130-US hospitals for years 1999-2008](https://www.kaggle.com/datasets/brandao/diabetes) (ver `data/raw/README.md`).

## Estructura del proyecto

```
diabetes-readmision/
├── data/
│   ├── raw/            # CSV original, sin modificar (no versionado en git)
│   └── processed/      # Datasets limpios/derivados generados por los notebooks
├── notebooks/
│   └── 01_eda.ipynb    # Análisis exploratorio (8 fases)
├── src/diabetes_readmision/
│   └── eda_utils.py    # Funciones reutilizables entre notebooks
├── reports/figures/    # Gráficos exportados para la memoria/presentación
├── models/             # Modelos entrenados serializados (fase de modelado)
└── pyproject.toml      # Dependencias gestionadas con uv
```

## Entorno (uv)

Este proyecto usa [uv](https://docs.astral.sh/uv/) para gestionar el entorno
y las dependencias de forma reproducible.

```bash
# Instalar dependencias (crea .venv/ automáticamente)
uv sync

# Registrar el kernel de Jupyter de este proyecto (una sola vez)
uv run python -m ipykernel install --user --name diabetes-readmision \
    --display-name "Python (diabetes-readmision)"

# Lanzar Jupyter
uv run jupyter lab
```

Al abrir un notebook, seleccionar el kernel **Python (diabetes-readmision)**.

## Datos

Descarga `diabetic_data.csv` desde Kaggle/UCI (enlace en `data/raw/README.md`)
y colócalo en `data/raw/`. No se versiona en git por tamaño (~19 MB).
