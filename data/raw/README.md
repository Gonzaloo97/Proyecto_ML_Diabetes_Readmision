# Datos crudos

Este proyecto usa el dataset **Diabetes 130-US hospitals for years 1999-2008**.

- Fuente: [Kaggle (brandao/diabetes)](https://www.kaggle.com/datasets/brandao/diabetes?select=diabetic_data.csv) / [UCI ML Repository](https://archive.ics.uci.edu/dataset/296/diabetes+130-us+hospitals+for+years+1999-2008)
- Ficheros esperados en esta carpeta (no versionados en git — ver `.gitignore`):
  - `diabetic_data.csv`: el dataset (101.766 encuentros, 50 columnas).
  - `IDS_mapping.csv`: descripción oficial de los códigos de `admission_type_id`, `discharge_disposition_id` y `admission_source_id`. Viene en el mismo zip/descarga que el CSV principal; lo usan la Fase 9 del EDA y `cleaning.py`.
- Referencia original: Strack, B. et al. (2014). *"Impact of HbA1c Measurement on Hospital Readmission Rates: Analysis of 70,000 Clinical Database Patient Records"*. BioMed Research International.

Para reproducir el proyecto, descarga ambos ficheros desde el enlace de Kaggle/UCI y colócalos aquí con esos nombres.
