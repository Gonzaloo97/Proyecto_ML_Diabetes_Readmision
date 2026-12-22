"""Tests del protocolo de modelado (`diabetes_readmision.modeling` y `variables`).

Cubren lo que, si falla, invalida los resultados sin dar ningún error:
pacientes repartidos entre train y test o entre folds, el umbral elegido con
los datos equivocados, y la regla tipo LACE.
"""

import numpy as np
import pandas as pd
import pytest

from diabetes_readmision import modeling as M
from diabetes_readmision import variables as V


def _dataset(n_pacientes=600, semilla=0):
    rng = np.random.default_rng(semilla)
    encuentros = rng.integers(1, 4, size=n_pacientes)
    pac = np.repeat(np.arange(n_pacientes), encuentros)
    n = len(pac)
    return pd.DataFrame({
        "encounter_id": np.arange(n),
        "patient_nbr": pac,
        "target_readm_30d": (rng.random(n) < 0.12).astype(int),
        "time_in_hospital": rng.integers(1, 15, size=n),
        "admission_type_id": rng.choice(["Emergency", "Elective", "Urgent"], size=n),
        "number_emergency": rng.integers(0, 6, size=n),
        "diag_1_grupo": rng.choice(["Circulatorio", "Diabetes", "Otros"], size=n),
        "diag_2_grupo": rng.choice(["Respiratorio", "Neoplasias", "Otros"], size=n),
        "diag_3_grupo": rng.choice(["Genitourinario", "Lesiones", "Otros"], size=n),
    })


def test_test_y_train_no_comparten_pacientes():
    df = _dataset()
    train, test = M.dividir(df, M.separar_test(df))
    assert set(train.patient_nbr).isdisjoint(test.patient_nbr)
    assert len(train) + len(test) == len(df)
    assert 0.15 < test.patient_nbr.nunique() / df.patient_nbr.nunique() < 0.25


def test_separar_test_es_reproducible():
    df = _dataset()
    assert np.array_equal(M.separar_test(df), M.separar_test(df))


def test_folds_agrupados_por_paciente_y_completos():
    df = _dataset()
    folds = list(M.folds_cv(df, semillas=(0, 1)))
    assert len(folds) == 10
    for s in (0, 1):
        vistos = []
        for _, _, tr, va in [f for f in folds if f[0] == s]:
            assert set(df.patient_nbr.iloc[tr]).isdisjoint(df.patient_nbr.iloc[va])
            vistos.extend(va)
        assert sorted(vistos) == list(range(len(df)))  # cada fila valida exactamente una vez


def test_semillas_distintas_dan_folds_distintos():
    df = _dataset()
    val_0 = [set(va) for s, _, _, va in M.folds_cv(df, semillas=(0,))]
    val_1 = [set(va) for s, _, _, va in M.folds_cv(df, semillas=(1,))]
    assert val_0 != val_1


def test_lace_adaptada_casos_conocidos():
    df = pd.DataFrame({
        "time_in_hospital": [1, 5, 14],
        "admission_type_id": ["Elective", "Emergency", "Urgent"],
        "number_emergency": [0, 2, 9],
        "diag_1_grupo": ["Otros", "Circulatorio", "Circulatorio"],
        "diag_2_grupo": ["Otros", "Diabetes", "Respiratorio"],
        "diag_3_grupo": ["Lesiones", "Diabetes", "Neoplasias"],
    })
    # L + A + C + E
    assert M.puntuacion_lace_adaptada(df).tolist() == [1 + 0 + 0 + 0, 4 + 3 + 2 + 2, 7 + 3 + 3 + 4]


def test_umbral_fbeta_y_metricas():
    y = np.array([0, 0, 0, 1, 1, 0, 1, 0])
    p = np.array([.1, .2, .3, .8, .7, .4, .35, .05])
    u = M.umbral_max_fbeta(y, p, beta=2)
    m = M.metricas_umbral(y, p, u)
    assert m["recall"] == 1.0  # con F2 el umbral óptimo aquí captura los 3 positivos
    assert m["tp"] + m["fn"] == 3 and m["tp"] + m["fp"] + m["fn"] + m["tn"] == len(y)


def test_recall_a_capacidad():
    y = np.array([1, 0, 1, 0, 0, 0, 0, 0, 0, 1])
    p = np.linspace(1, 0, 10)  # el primero es el de más riesgo
    r = M.recall_a_capacidad(y, p, 0.20)
    assert r["recall_cap"] == pytest.approx(1 / 3) and r["precision_cap"] == pytest.approx(0.5)


def test_conjuntos_de_variables_coherentes():
    assert len(V.TODAS) == 49
    assert set(V.AL_INGRESO).isdisjoint(V.AL_ALTA)
    assert set(V.AL_INGRESO) | set(V.AL_ALTA) == set(V.TODAS)
    assert set(V.REDUCIDO) < set(V.TODAS)
    assert not set(V.EXCLUIDAS) & set(V.TODAS)
