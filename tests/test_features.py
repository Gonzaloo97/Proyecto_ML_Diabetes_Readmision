"""Tests de las características nuevas (features.py): sin fuga de futuro."""
import numpy as np
import pandas as pd

from diabetes_readmision import features as F
from diabetes_readmision import variables as V


def _raw():
    # paciente 1: tres encuentros desordenados en el CSV; paciente 2: uno
    return pd.DataFrame({
        "encounter_id": [30, 10, 20, 5],
        "patient_nbr": [1, 1, 1, 2],
        "readmitted": ["NO", "<30", ">30", "<30"],
        "time_in_hospital": [7, 3, 5, 9],
        "discharge_disposition_id": [1, 3, 1, 1],
    })


def test_trayectoria_solo_usa_encuentros_anteriores():
    t = F.caracteristicas_trayectoria(_raw())
    assert t.loc[10].tolist() == [0, 0, 0, 0]          # primer encuentro: sin historial
    assert t.loc[20].tolist() == [1, 1, 3, 1]          # anterior = 10 (<30, 3 días, SNF)
    assert t.loc[30].tolist() == [0, 1, 5, 0]          # anterior = 20 (>30, 5 días, casa)
    assert t.loc[5].tolist() == [0, 0, 0, 0]           # su propia etiqueta <30 no se usa


def test_trayectoria_no_cambia_si_se_altera_el_futuro():
    base = F.caracteristicas_trayectoria(_raw())
    r = _raw()
    r.loc[r.encounter_id == 30, ["readmitted", "time_in_hospital"]] = ["<30", 14]  # el último
    r.loc[r.encounter_id == 20, "readmitted"] = "NO"  # cambia la etiqueta del 2.º
    otra = F.caracteristicas_trayectoria(r)
    # el encuentro 20 no puede depender de su propia etiqueta ni del 30
    pd.testing.assert_series_equal(base.loc[20], otra.loc[20])
    pd.testing.assert_series_equal(base.loc[10], otra.loc[10])


def test_diagnosticos_complicaciones_y_comorbilidades():
    df = pd.DataFrame({"diag_1": ["250.13", "428", "250"], "diag_2": ["250.4", "585", "V45"],
                       "diag_3": ["250.62", "491", np.nan]})
    d = F.caracteristicas_diagnosticos(df)
    assert d.loc[0, ["dm_descompensacion_aguda", "n_complicaciones_cronicas_dm", "dm_no_controlada"]].tolist() == [1, 2, 1]
    assert d.loc[1, ["insuficiencia_cardiaca", "enfermedad_renal_cronica", "epoc", "n_comorbilidades"]].tolist() == [1, 1, 1, 3]
    assert d.loc[2].sum() == 0


def test_nuevas_tienen_tipo_y_disponibilidad():
    assert set(V.DISPONIBILIDAD_NUEVAS) == set(F.NUEVAS)
    e, a, n, c = V.tipos(V.COMPACTO + F.NUEVAS)
    assert len(e) + len(a) + len(n) + len(c) == 24 + len(F.NUEVAS)


def test_experimento_acepta_generador_de_folds(monkeypatch):
    """Regresión: evaluar() recibía un generador y solo evaluaba la 1.ª configuración."""
    import sys, os
    import importlib.util
    ruta = os.path.join(os.path.dirname(__file__), "..", "experiments", "3_caracteristicas", "experimento.py")
    spec = importlib.util.spec_from_file_location("experimento_fase3", ruta)
    FE = importlib.util.module_from_spec(spec); spec.loader.exec_module(FE)
    rng = np.random.default_rng(0)
    n = 400
    df = pd.DataFrame({c: rng.integers(0, 3, n) for c in V.RECUENTOS_ASIMETRICOS + V.NUMERICAS})
    df["age"] = rng.choice(V.ORDEN_EDAD, n)
    for c in V.CATEGORICAS:
        df[c] = rng.choice(["a", "b"], n)
    for c in F.NUEVAS:
        df[c] = rng.integers(0, 2, n)
    df[V.TARGET] = rng.integers(0, 2, n)
    df[V.GRUPO] = np.arange(n) // 2
    monkeypatch.setattr(FE, "plan", lambda: [("LR", "compacto"), ("LR", "enriquecido")])
    def gen():
        for s in (0, 1, 2, 3, 4):
            for k in range(5):
                idx = rng.permutation(n)
                yield s, k, idx[:300], idx[300:]
    cv = FE.evaluar(df, gen())
    assert cv.groupby("conjunto").size().tolist() == [25, 25]
