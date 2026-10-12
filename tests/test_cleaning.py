"""Tests del pipeline de limpieza (`diabetes_readmision.cleaning`).

Usan un dataset sintético pequeño con la misma estructura que
`diabetic_data.csv` (no hace falta el CSV real para ejecutarlos). Cubren,
sobre todo, los fallos SILENCIOSOS detectados en la revisión externa: los
que no lanzan ningún error pero estropean una variable sin avisar.

Ejecutar desde la raíz del proyecto:  uv run pytest
"""

import numpy as np
import pandas as pd
import pytest

from diabetes_readmision.cleaning import (
    anadir_encuentros_previos,
    cargar_mapas_ids,
    limpiar_dataset,
    marcar_no_medido,
)

# -----------------------------------------------------------------------
# Datos sintéticos
# -----------------------------------------------------------------------

IDS_MAPPING_CSV = """admission_type_id,description
1,Emergency
2,Urgent
3,Elective
4,Newborn
5,Not Available
6,NULL
7,Trauma Center
8,Not Mapped
,
discharge_disposition_id,description
1,Discharged to home
3,Discharged/transferred to SNF
7,Left AMA
11,Expired
13,Hospice / home
14,Hospice / medical facility
18,NULL
,
admission_source_id,description
1, Physician Referral
4,Transfer from a hospital
7, Emergency Room
8, Court/Law Enforcement
9,Not Available
"""


@pytest.fixture
def mapas_ids(tmp_path):
    ruta = tmp_path / "IDS_mapping.csv"
    ruta.write_text(IDS_MAPPING_CSV, encoding="utf-8")
    return cargar_mapas_ids(str(ruta))


def _dataset_sintetico(n: int = 300, semilla: int = 0) -> pd.DataFrame:
    """~300 encuentros de ~150 pacientes, con los mismos formatos de valor
    perdido que el CSV real ('?' y el texto 'None'), y con suficiente
    volumen en las categorías "normales" para que no caigan bajo el 1%."""
    rng = np.random.default_rng(semilla)
    df = pd.DataFrame({
        "encounter_id": rng.permutation(np.arange(1000, 1000 + n)),
        "patient_nbr": rng.integers(0, n // 2, size=n),
        "race": rng.choice(["Caucasian", "AfricanAmerican", "?"], size=n, p=[0.6, 0.3, 0.1]),
        "gender": rng.choice(["Female", "Male"], size=n),
        "weight": "?",
        "payer_code": rng.choice(["MC", "HM", "?"], size=n),
        "medical_specialty": rng.choice(["InternalMedicine", "Cardiology", "?"], size=n),
        "admission_type_id": rng.choice([1, 2, 3, 5], size=n),
        "discharge_disposition_id": rng.choice([1, 3, 18], size=n),
        "admission_source_id": rng.choice([1, 7, 9], size=n),
        "A1Cresult": rng.choice(["None", ">8", "Norm", ">7"], size=n, p=[0.7, 0.1, 0.1, 0.1]),
        "max_glu_serum": rng.choice(["None", ">200", "Norm"], size=n, p=[0.8, 0.1, 0.1]),
        "diag_1": rng.choice(["428", "250.83", "V57", "?"], size=n),
        "diag_2": rng.choice(["401", "786", "?"], size=n),
        "diag_3": rng.choice(["250", "E888", "?"], size=n),
        "readmitted": rng.choice(["NO", ">30", "<30"], size=n, p=[0.55, 0.35, 0.10]),
    })
    return df


def _leer_como_csv(df: pd.DataFrame, tmp_path, **kwargs) -> pd.DataFrame:
    """Escribe y vuelve a leer el dataframe, para reproducir exactamente lo
    que pasa al cargar `diabetic_data.csv` con una u otra configuración."""
    ruta = tmp_path / "diabetic_data.csv"
    df.to_csv(ruta, index=False)
    return pd.read_csv(ruta, **kwargs)


# -----------------------------------------------------------------------
# 1. "None" / "?" — el resultado no depende de cómo se lea el CSV
# -----------------------------------------------------------------------

def test_resultado_identico_con_y_sin_keep_default_na(tmp_path, mapas_ids):
    df = _dataset_sintetico()
    lectura_por_defecto = _leer_como_csv(df, tmp_path)
    lectura_literal = _leer_como_csv(df, tmp_path, keep_default_na=False)

    # Comprobación del supuesto del test: con keep_default_na=False el
    # texto 'None' llega como string, no como NaN
    assert (lectura_literal["A1Cresult"] == "None").any()

    limpio_defecto = limpiar_dataset(lectura_por_defecto, mapas_ids)
    limpio_literal = limpiar_dataset(lectura_literal, mapas_ids)
    pd.testing.assert_frame_equal(limpio_defecto, limpio_literal)


def test_indicadores_medido_correctos_con_keep_default_na_false(tmp_path, mapas_ids):
    df = _dataset_sintetico()
    limpio = limpiar_dataset(_leer_como_csv(df, tmp_path, keep_default_na=False), mapas_ids)

    for columna in ["A1Cresult", "max_glu_serum"]:
        indicador = limpio[f"{columna.lower()}_medido"]
        assert set(indicador.unique()) == {0, 1}
        # medido == 0 exactamente cuando la categoría es "No medido"
        assert ((indicador == 0) == (limpio[columna] == "No medido")).all()
        assert "None" not in set(limpio[columna])


def test_indicador_medido_constante_lanza_error():
    # Simula el fallo antiguo: 'None' sin convertir -> notna() es siempre True
    df = pd.DataFrame({
        "A1Cresult": ["None", ">8", "None"],
        "max_glu_serum": ["None", "Norm", "None"],
    })
    with pytest.raises(ValueError, match="constante"):
        marcar_no_medido(df)


def test_no_quedan_marcadores_de_texto(tmp_path, mapas_ids):
    df = _dataset_sintetico()
    limpio = limpiar_dataset(_leer_como_csv(df, tmp_path, keep_default_na=False), mapas_ids)
    columnas_texto = limpio.select_dtypes(exclude="number").columns
    for marcador in ["?", "None", ""]:
        assert not (limpio[columnas_texto] == marcador).any().any(), marcador


# -----------------------------------------------------------------------
# 2. n_encuentros_previos — sin fuga de futuro y antes de las exclusiones
# -----------------------------------------------------------------------

def _paciente_con_hospicio_previo() -> pd.DataFrame:
    """Paciente 999999 con 3 encuentros. El primero (id más bajo) acaba en
    alta a hospicio, así que se excluye; aun así, ocurrió y debe contar en
    el historial de los dos siguientes. Las filas van desordenadas a
    propósito: el orden lo da `encounter_id`, no la posición de la fila."""
    base = _dataset_sintetico(n=3, semilla=1).assign(
        patient_nbr=999999,
        encounter_id=[5003, 5001, 5002],
        discharge_disposition_id=[1, 13, 1],
        gender="Female",
    )
    return base


def test_encuentros_previos_cuenta_encuentros_luego_excluidos(mapas_ids):
    df = pd.concat([_dataset_sintetico(), _paciente_con_hospicio_previo()], ignore_index=True)
    limpio = limpiar_dataset(df, mapas_ids).set_index("encounter_id")

    assert 5001 not in limpio.index  # el de hospicio se excluye...
    assert limpio.loc[5002, "n_encuentros_previos"] == 1  # ...pero cuenta
    assert limpio.loc[5003, "n_encuentros_previos"] == 2


def test_encuentros_previos_solo_mira_hacia_atras():
    df = pd.DataFrame({
        "patient_nbr":  [1, 1, 2, 1, 2],
        "encounter_id": [30, 10, 50, 20, 40],
    })
    resultado = anadir_encuentros_previos(df)
    esperado = {10: 0, 20: 1, 30: 2, 40: 0, 50: 1}
    assert dict(zip(resultado["encounter_id"], resultado["n_encuentros_previos"])) == esperado
    # No reordena ni reindexa (las máscaras posteriores dependen de ello)
    assert resultado.index.equals(df.index)
    assert resultado["encounter_id"].tolist() == df["encounter_id"].tolist()


# -----------------------------------------------------------------------
# 3. Exclusiones — se quitan exactamente las filas correctas
# -----------------------------------------------------------------------

def test_excluye_exactamente_fallecimiento_y_hospicio(mapas_ids):
    df = _dataset_sintetico()
    df.loc[:9, "discharge_disposition_id"] = [11, 13, 14, 11, 13, 14, 11, 13, 14, 11]
    df.loc[10, "gender"] = "Unknown/Invalid"
    # Índice no estándar a la entrada, para comprobar que no rompe la alineación
    df.index = df.index * 7 + 3

    ids_esperados_fuera = set(df["encounter_id"].iloc[:11])
    limpio = limpiar_dataset(df, mapas_ids)

    assert len(limpio) == len(df) - 11
    assert ids_esperados_fuera.isdisjoint(limpio["encounter_id"])


# -----------------------------------------------------------------------
# 4. Categorías raras y códigos administrativos
# -----------------------------------------------------------------------

def test_admission_type_raras_se_agrupan_en_otras(mapas_ids):
    df = _dataset_sintetico(n=400)
    df.loc[0, "admission_type_id"] = 7  # Trauma Center: 1 fila de 400 (<1%)
    df.loc[1, "admission_type_id"] = 4  # Newborn
    limpio = limpiar_dataset(df, mapas_ids)

    categorias = set(limpio["admission_type_id"])
    assert {"Trauma Center", "Newborn"}.isdisjoint(categorias)
    assert "Otras" in categorias
    # Los códigos "no disponible" acaban en "Desconocida", nunca en "Otras"
    assert "Desconocida" in categorias


def test_race_other_oficial_se_fusiona_con_otras(mapas_ids):
    df = _dataset_sintetico(n=400)
    df.loc[:49, "race"] = "Other"  # categoría oficial, frecuente (>1%)
    df.loc[50, "race"] = "Asian"   # rara (<1%) -> "Otras"
    limpio = limpiar_dataset(df, mapas_ids)

    assert "Other" not in set(limpio["race"])
    assert "Asian" not in set(limpio["race"])
    assert (limpio["race"] == "Otras").sum() >= 50


def test_codigo_administrativo_sin_mapear_lanza_error(mapas_ids):
    df = _dataset_sintetico()
    df.loc[0, "admission_source_id"] = 99
    with pytest.raises(ValueError, match="IDS_mapping"):
        limpiar_dataset(df, mapas_ids)


# -----------------------------------------------------------------------
# 5. Target
# -----------------------------------------------------------------------

def test_target_binario_y_readmitted_eliminada(mapas_ids):
    df = _dataset_sintetico()
    limpio = limpiar_dataset(df, mapas_ids)

    assert "readmitted" not in limpio.columns
    assert set(limpio["target_readm_30d"].unique()) <= {0, 1}

    originales = df.set_index("encounter_id")["readmitted"]
    esperado = (originales.loc[limpio["encounter_id"]] == "<30").astype(int).to_numpy()
    assert (limpio["target_readm_30d"].to_numpy() == esperado).all()
