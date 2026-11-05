# Predicción de readmisión hospitalaria precoz en pacientes con diabetes

Proyecto de la asignatura Aprendizaje Automático (1MUIAP, ICAI — Comillas).

Pregunta principal: *¿Qué información clínica y asistencial permite predecir la
readmisión hospitalaria precoz (`<30` días) en pacientes con diabetes, cuánto
aporta cada grupo de variables —organizadas por dominio clínico y por momento
de disponibilidad— a la capacidad predictiva, y cómo se sostiene esa capacidad
al evaluar sobre pacientes completamente no vistos?*

Dataset: [Diabetes 130-US hospitals for years 1999-2008](https://archive.ics.uci.edu/dataset/296/diabetes+130-us+hospitals+for+years+1999-2008) (ver `data/raw/README.md`).

## Estructura del proyecto

```
diabetes-readmision/
├── data/
│   ├── raw/                  # CSV originales, sin modificar (no versionados en git)
│   └── processed/            # Dataset limpio generado por 02_limpieza (no versionado)
├── docs/                     # Conclusiones del EDA y documento explicativo (PDF)
├── notebooks/
│   ├── 01_eda.ipynb          # Análisis exploratorio (10 fases, 0–9)
│   └── 02_limpieza.ipynb     # Aplica y verifica el pipeline de limpieza
├── src/diabetes_readmision/
│   ├── eda_utils.py          # Funciones reutilizables del EDA
│   └── cleaning.py           # Pipeline de limpieza (una función por decisión del EDA)
├── tests/
│   ├── test_cleaning.py      # Tests del pipeline de limpieza (datos sintéticos)
│   └── test_eda_utils.py     # Tests de la agrupación ICD-9 (agrupar_icd9)
├── reports/figures/          # Gráficos exportados para la memoria/presentación
├── models/                   # Modelos entrenados serializados (fase de modelado)
└── pyproject.toml            # Dependencias gestionadas con uv
```

## Entorno (uv)

Este proyecto usa [uv](https://docs.astral.sh/uv/) para gestionar el entorno
y las dependencias de forma reproducible.

```bash
# Instalar dependencias, incluidas las de desarrollo (crea .venv/ automáticamente)
uv sync

# Registrar el kernel de Jupyter de este proyecto (una sola vez)
uv run python -m ipykernel install --user --name diabetes-readmision \
    --display-name "Python (diabetes-readmision)"

# Lanzar Jupyter
uv run jupyter lab
```

Al abrir un notebook, seleccionar el kernel **Python (diabetes-readmision)**.

## Datos

Descarga `diabetic_data.csv` e `IDS_mapping.csv` desde UCI/Kaggle (enlaces en
`data/raw/README.md`) y colócalos en `data/raw/`. No se versionan en git.

## Reproducir los resultados

Desde la raíz del proyecto:

```bash
# 1. Tests del pipeline de limpieza (no necesitan los datos reales)
uv run pytest

# 2. Ejecutar los notebooks de principio a fin, guardando las salidas
uv run jupyter nbconvert --to notebook --execute --inplace notebooks/01_eda.ipynb
uv run jupyter nbconvert --to notebook --execute --inplace notebooks/02_limpieza.ipynb
```

`02_limpieza.ipynb` genera `data/processed/diabetic_data_limpio.csv`, el punto
de partida de la fase de modelado.
