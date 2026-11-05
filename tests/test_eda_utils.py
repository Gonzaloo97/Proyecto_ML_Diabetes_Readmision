"""Tests de `agrupar_icd9` (`diabetes_readmision.eda_utils`).

Los errores típicos de esta función están en los bordes de los rangos ICD-9
y en las excepciones sueltas (785-788), que no se ven en un simple recuento
por grupo. Cada caso de abajo es un código concreto con su familia esperada.

Ejecutar desde la raíz del proyecto:  uv run pytest
"""

import numpy as np
import pytest

from diabetes_readmision.eda_utils import agrupar_icd9


@pytest.mark.parametrize(
    "codigo, familia",
    [
        # Circulatorio: 390-459 y la excepción 785
        ("390", "Circulatorio"),
        ("428", "Circulatorio"),
        ("459", "Circulatorio"),
        ("785", "Circulatorio"),
        # Respiratorio: 460-519 y 786
        ("460", "Respiratorio"),
        ("519", "Respiratorio"),
        ("786", "Respiratorio"),
        # Digestivo: 520-579 y 787
        ("520", "Digestivo"),
        ("579", "Digestivo"),
        ("787", "Digestivo"),
        # Diabetes: 250.xx (cualquier subcódigo, pero no 249 ni 251)
        ("250", "Diabetes"),
        ("250.83", "Diabetes"),
        ("250.9", "Diabetes"),
        ("249", "Otros"),
        ("251", "Otros"),
        # Lesiones: 800-999
        ("800", "Lesiones"),
        ("996", "Lesiones"),
        # Musculoesquelético: 710-739
        ("710", "Musculoesquelético"),
        ("739", "Musculoesquelético"),
        # Genitourinario: 580-629 y 788
        ("580", "Genitourinario"),
        ("629", "Genitourinario"),
        ("788", "Genitourinario"),
        # Neoplasias: 140-239
        ("140", "Neoplasias"),
        ("239", "Neoplasias"),
        # Fuera de las 8 familias -> "Otros" (por exclusión clínica)
        ("38", "Otros"),       # infecciosas
        ("296", "Otros"),      # trastornos mentales
        ("780", "Otros"),      # síntomas generales (780 no es una excepción)
        ("789", "Otros"),
        ("630", "Otros"),      # embarazo
        # Códigos suplementarios
        ("V57", "Otros (V/E)"),
        ("E888", "Otros (V/E)"),
        # Valor perdido
        ("?", "Desconocido"),
        (np.nan, "Desconocido"),
        (None, "Desconocido"),
    ],
)
def test_agrupar_icd9(codigo, familia):
    assert agrupar_icd9(codigo) == familia


def test_agrupar_icd9_acepta_numeros_ademas_de_texto():
    # Por si una columna de diagnóstico llegara como número al leer el CSV
    assert agrupar_icd9(428) == "Circulatorio"
    assert agrupar_icd9(250.01) == "Diabetes"
