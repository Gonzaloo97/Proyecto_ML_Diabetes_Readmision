"""Ingeniería de características de la fase controlada (26-dic).

Tres grupos, definidos ANTES de evaluarlos (ver
``experiments/3_caracteristicas/config_caracteristicas.py`` para la regla de decisión pre-registrada):

1. TRAYECTORIA (historial del paciente dentro del dataset)
   Se calculan sobre el CSV en crudo, antes de cualquier exclusión, con los
   encuentros del mismo ``patient_nbr`` ordenados por ``encounter_id``.
   Solo se usan encuentros ANTERIORES al actual (``shift``/``cumsum``
   desplazado), nunca el propio ni los posteriores.

   - ``reingreso_precoz_previo``: el encuentro anterior tiene etiqueta "<30".
     Como el encuentro actual es el siguiente ingreso del paciente, esto
     equivale operativamente a "el ingreso actual ocurre < 30 días después
     del alta anterior", algo que el hospital conoce desde el ingreso. No es
     la etiqueta del encuentro actual (esa depende del encuentro SIGUIENTE).
   - ``n_reingresos_precoces_previos``: nº de encuentros anteriores con "<30".
   - ``estancia_previa``: ``time_in_hospital`` del encuentro anterior (0 si no hay).
   - ``alta_previa_a_centro``: el encuentro anterior terminó en traslado a
     un centro (residencia, rehabilitación, otro hospital…), no a domicilio.

2. COMPLICACIONES DE LA DIABETES (subcódigos ICD-9 250.xy de diag_1/2/3)
   - ``dm_descompensacion_aguda``: 4.º dígito 1-3 (cetoacidosis,
     hiperosmolar, coma).
   - ``n_complicaciones_cronicas_dm``: nº de tipos distintos con 4.º dígito
     4-7 (renal, oftálmica, neurológica, circulatoria periférica).
   - ``dm_no_controlada``: 5.º dígito 2 o 3 ("uncontrolled").

3. COMORBILIDADES (categorías tipo Charlson con los 3 diagnósticos)
   - ``insuficiencia_cardiaca`` (428), ``enfermedad_renal_cronica``
     (585, 586, 403, 404), ``epoc`` (490-496).
   - ``n_comorbilidades``: nº de categorías Charlson presentes (sin contar
     la propia diabetes).

Disponibilidad: el grupo 1 se conoce al ingreso; los grupos 2 y 3 heredan
la reserva de los diagnósticos (la codificación definitiva puede cerrarse
tras el alta).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

TRAYECTORIA = ["reingreso_precoz_previo", "n_reingresos_precoces_previos",
               "estancia_previa", "alta_previa_a_centro"]
COMPLICACIONES_DM = ["dm_descompensacion_aguda", "n_complicaciones_cronicas_dm", "dm_no_controlada"]
COMORBILIDADES = ["insuficiencia_cardiaca", "enfermedad_renal_cronica", "epoc", "n_comorbilidades"]
GRUPOS = {"trayectoria": TRAYECTORIA, "complicaciones_dm": COMPLICACIONES_DM,
          "comorbilidades": COMORBILIDADES}
NUEVAS = TRAYECTORIA + COMPLICACIONES_DM + COMORBILIDADES

# Códigos originales de discharge_disposition_id que suponen traslado a un
# centro (no a domicilio). Ver IDS_mapping.csv.
ALTA_A_CENTRO = {2, 3, 4, 5, 10, 14, 15, 22, 23, 24, 27, 28, 29, 30}


def caracteristicas_trayectoria(raw: pd.DataFrame) -> pd.DataFrame:
    """Devuelve un DataFrame indexado por ``encounter_id`` con TRAYECTORIA.

    ``raw`` es el CSV original sin excluir filas (necesita encounter_id,
    patient_nbr, readmitted, time_in_hospital y discharge_disposition_id
    con los códigos originales).
    """
    if not raw["encounter_id"].is_unique:
        raise ValueError("`encounter_id` debe ser único.")
    d = raw[["encounter_id", "patient_nbr", "readmitted", "time_in_hospital",
             "discharge_disposition_id"]].sort_values(["patient_nbr", "encounter_id"])
    g = d.groupby("patient_nbr", sort=False)
    precoz = (d["readmitted"] == "<30").astype(int)
    a_centro = d["discharge_disposition_id"].astype(int).isin(ALTA_A_CENTRO).astype(int)
    out = pd.DataFrame(index=d["encounter_id"].to_numpy())
    out.index.name = "encounter_id"
    out["reingreso_precoz_previo"] = g["readmitted"].shift().eq("<30").astype(int).to_numpy()
    # suma acumulada EXCLUYENDO el encuentro actual
    out["n_reingresos_precoces_previos"] = (precoz.groupby(d["patient_nbr"]).cumsum() - precoz).to_numpy()
    out["estancia_previa"] = g["time_in_hospital"].shift().fillna(0).astype(int).to_numpy()
    out["alta_previa_a_centro"] = a_centro.groupby(d["patient_nbr"]).shift().fillna(0).astype(int).to_numpy()
    return out


def _codigo(c):
    if c is None or (isinstance(c, float) and np.isnan(c)):
        return None
    s = str(c).strip()
    return None if s in ("", "?", "nan") else s


def _num(s):
    try:
        return float(s)
    except (TypeError, ValueError):
        return None


def _charlson(s) -> set:
    """Categorías Charlson (Deyo, ICD-9) detectables con un código."""
    if s is None or s[0] in "VE":
        return set()
    x = _num(s)
    if x is None:
        return set()
    cats = set()
    if 410 <= x < 411 or 412 <= x < 413: cats.add("infarto")
    if 428 <= x < 429: cats.add("insuf_cardiaca")
    if 440 <= x < 442 or 443.9 <= x < 444: cats.add("vascular_periferica")
    if 430 <= x < 439: cats.add("cerebrovascular")
    if 290 <= x < 291: cats.add("demencia")
    if 490 <= x < 497 or 500 <= x < 506: cats.add("pulmonar_cronica")
    if 710 <= x < 711 or 714 <= x < 715 or 725 <= x < 726: cats.add("reumatologica")
    if 531 <= x < 535: cats.add("ulcera_peptica")
    if 571 <= x < 572: cats.add("hepatica")
    if 342 <= x < 345: cats.add("hemiplejia")
    if 582 <= x < 584 or 585 <= x < 587 or 403 <= x < 405: cats.add("renal")
    if 140 <= x < 196 or 200 <= x < 209: cats.add("cancer")
    if 196 <= x < 200: cats.add("metastasis")
    if 42 <= x < 45: cats.add("vih")
    return cats


def caracteristicas_diagnosticos(df: pd.DataFrame) -> pd.DataFrame:
    """COMPLICACIONES_DM + COMORBILIDADES a partir de diag_1/2/3 en crudo.
    Devuelve un DataFrame con el mismo índice que ``df``."""
    filas = []
    for codigos in df[["diag_1", "diag_2", "diag_3"]].itertuples(index=False):
        cods = [_codigo(c) for c in codigos]
        aguda = no_ctrl = 0
        cronicas, charl = set(), set()
        cards = renal = epoc = 0
        for s in cods:
            if s is None:
                continue
            if s.startswith("250"):
                dec = s[4:] if len(s) > 4 else ""
                d4 = dec[0] if len(dec) >= 1 else "0"
                d5 = dec[1] if len(dec) >= 2 else "0"
                if d4 in "123": aguda = 1
                if d4 in "4567": cronicas.add(d4)
                if d5 in "23": no_ctrl = 1
            x = _num(s) if s[0] not in "VE" else None
            if x is not None:
                if 428 <= x < 429: cards = 1
                if 585 <= x < 587 or 403 <= x < 405: renal = 1
                if 490 <= x < 497: epoc = 1
            charl |= _charlson(s)
        filas.append((aguda, len(cronicas), no_ctrl, cards, renal, epoc, len(charl)))
    return pd.DataFrame(filas, index=df.index, columns=COMPLICACIONES_DM + COMORBILIDADES)


def anadir_caracteristicas(limpio: pd.DataFrame, raw: pd.DataFrame) -> pd.DataFrame:
    """Añade NUEVAS al dataset limpio sin cambiar el orden ni el nº de filas."""
    tray = caracteristicas_trayectoria(raw)
    out = limpio.copy()
    t = tray.reindex(out["encounter_id"].to_numpy())
    if t.isna().any().any():
        raise ValueError("Hay encuentros del dataset limpio sin trayectoria calculada.")
    for c in TRAYECTORIA:
        out[c] = t[c].to_numpy().astype(int)
    diag = caracteristicas_diagnosticos(out)
    for c in diag.columns:
        out[c] = diag[c].to_numpy().astype(int)
    return out
