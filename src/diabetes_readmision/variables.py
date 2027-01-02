"""Definición única de columnas y conjuntos de variables para el modelado.

Todos los experimentos (regresión logística, Random Forest, Gradient Boosting,
XAI) importan las listas de aquí, para que cada modelo use exactamente las
mismas variables y los mismos bloques.

Las listas se refieren al dataset LIMPIO que genera `cleaning.limpiar_dataset`
(99.340 encuentros, 55 columnas).
"""

TARGET = "target_readm_30d"
GRUPO = "patient_nbr"  # unidad de agrupación para los splits (paciente)

# Columnas que nunca entran al modelo
EXCLUIDAS = [
    "encounter_id",            # identificador del encuentro
    "patient_nbr",             # identificador del paciente (solo para agrupar)
    "diag_1", "diag_2", "diag_3",  # códigos ICD-9 en crudo; se usan las *_grupo
    TARGET,
]

# ---------------------------------------------------------------------------
# Tipo de variable (determina el preprocesamiento)
# ---------------------------------------------------------------------------

# Edad: tramos de 10 años -> se codifica como ordinal 0..9
EDAD = "age"
ORDEN_EDAD = [f"[{10 * i}-{10 * (i + 1)})" for i in range(10)]

# Recuentos muy asimétricos (cola larga): log1p antes de escalar en modelos lineales
RECUENTOS_ASIMETRICOS = [
    "number_outpatient", "number_emergency", "number_inpatient", "n_encuentros_previos",
]

NUMERICAS = [
    "time_in_hospital", "num_lab_procedures", "num_procedures", "num_medications",
    "number_diagnoses", "a1cresult_medido", "max_glu_serum_medido",
]

FARMACOS = [
    "metformin", "repaglinide", "nateglinide", "chlorpropamide", "glimepiride",
    "acetohexamide", "glipizide", "glyburide", "tolbutamide", "pioglitazone",
    "rosiglitazone", "acarbose", "miglitol", "troglitazone", "tolazamide",
    "examide", "citoglipton", "insulin", "glyburide-metformin", "glipizide-metformin",
    "glimepiride-pioglitazone", "metformin-rosiglitazone", "metformin-pioglitazone",
]

# Fármacos casi constantes (>99 % "No"), señalados en la Fase 4 del EDA.
# Se mantienen en el dataset por indicación del profesor; el conjunto
# "reducido" los quita.
FARMACOS_CASI_CONSTANTES = [
    "examide", "citoglipton", "acetohexamide", "troglitazone",
    "glimepiride-pioglitazone", "metformin-rosiglitazone", "metformin-pioglitazone",
]

CATEGORICAS = [
    "race", "gender", "admission_type_id", "discharge_disposition_id",
    "admission_source_id", "payer_code", "medical_specialty",
    "max_glu_serum", "A1Cresult", "change", "diabetesMed",
    "diag_1_grupo", "diag_2_grupo", "diag_3_grupo",
] + FARMACOS

TODAS = [EDAD] + RECUENTOS_ASIMETRICOS + NUMERICAS + CATEGORICAS

# ---------------------------------------------------------------------------
# Bloques clínicos (para los experimentos de añadir / quitar bloques)
# ---------------------------------------------------------------------------

BLOQUES = {
    "demografia": ["race", "gender", EDAD],
    "contexto_ingreso": ["admission_type_id", "admission_source_id", "payer_code", "medical_specialty"],
    "historial": ["number_outpatient", "number_emergency", "number_inpatient", "n_encuentros_previos"],
    "estancia": ["time_in_hospital", "num_lab_procedures", "num_procedures", "num_medications",
                 "number_diagnoses", "discharge_disposition_id"],
    "diagnosticos": ["diag_1_grupo", "diag_2_grupo", "diag_3_grupo"],
    "laboratorio": ["max_glu_serum", "A1Cresult", "a1cresult_medido", "max_glu_serum_medido"],
    "farmacos": FARMACOS + ["change", "diabetesMed"],
}

# ---------------------------------------------------------------------------
# Momento de disponibilidad (Fase 8 del EDA)
# ---------------------------------------------------------------------------

# Conocidas al INGRESO. En el dataset limpio: las 11 del EDA sin `weight`
# (eliminada) y con `n_encuentros_previos` (solo cuenta encuentros anteriores).
AL_INGRESO = BLOQUES["demografia"] + BLOQUES["contexto_ingreso"] + BLOQUES["historial"]
AL_ALTA = [c for c in TODAS if c not in AL_INGRESO]

# ---------------------------------------------------------------------------
# Conjunto reducido (sin redundancias, Fase 6 del EDA)
# ---------------------------------------------------------------------------

# - `change` y `diabetesMed` se deducen casi por completo de las columnas de fármacos
# - `*_medido` es redundante con la categoría "No medido" de A1Cresult / max_glu_serum
# - fármacos casi constantes
REDUNDANTES = ["change", "diabetesMed", "a1cresult_medido", "max_glu_serum_medido"] + FARMACOS_CASI_CONSTANTES
REDUCIDO = [c for c in TODAS if c not in REDUNDANTES]


# ---------------------------------------------------------------------------
# Disponibilidad en el momento real de la predicción (al ALTA)
# ---------------------------------------------------------------------------
# El caso de uso predice en el momento del alta, para decidir el seguimiento.
# "Sí": se conoce con certeza al alta. "Sí, con reservas": se conoce al alta,
# pero su valor definitivo puede fijarse después (codificación administrativa).

DISPONIBILIDAD_AL_ALTA = {
    "age": "Sí (ingreso)", "race": "Sí (ingreso)", "gender": "Sí (ingreso)",
    "admission_type_id": "Sí (ingreso)", "admission_source_id": "Sí (ingreso)",
    "payer_code": "Sí (ingreso)", "medical_specialty": "Sí (ingreso: médico que ingresa)",
    "number_outpatient": "Sí (historia del año previo)", "number_emergency": "Sí (historia del año previo)",
    "number_inpatient": "Sí (historia del año previo)",
    "n_encuentros_previos": "Sí (solo encuentros anteriores; supone que encounter_id sigue el orden temporal)",
    "time_in_hospital": "Sí (al alta)", "num_lab_procedures": "Sí (al alta)", "num_procedures": "Sí (al alta)",
    "num_medications": "Sí (al alta)", "discharge_disposition_id": "Sí (se decide al alta)",
    "a1cresult_medido": "Sí (durante la estancia)", "max_glu_serum_medido": "Sí (durante la estancia)",
    "A1Cresult": "Sí (durante la estancia)", "max_glu_serum": "Sí (durante la estancia)",
    "number_diagnoses": "Sí, con reservas (la codificación final puede cerrarse tras el alta)",
    "diag_1_grupo": "Sí, con reservas (la codificación final puede cerrarse tras el alta)",
    "diag_2_grupo": "Sí, con reservas (la codificación final puede cerrarse tras el alta)",
    "diag_3_grupo": "Sí, con reservas (la codificación final puede cerrarse tras el alta)",
}


# ---------------------------------------------------------------------------
# Fase de ingeniería de características (26-dic): ver features.py
# ---------------------------------------------------------------------------

COMPACTO = [c for c in TODAS if c not in BLOQUES["farmacos"]]  # 24 variables

# ---------------------------------------------------------------------------
# Escenarios de información de la fase final (E2 del protocolo)
# ---------------------------------------------------------------------------
# Subconjuntos del compacto, en el MISMO orden de columnas que el compacto.
SIN_HISTORIAL = [c for c in COMPACTO if c not in BLOQUES["historial"]]   # 20 variables
ESCENARIOS = {
    "al_alta": COMPACTO,                                          # 24 variables
    "sin_historial": SIN_HISTORIAL,                               # 20 variables
    "al_ingreso": [c for c in COMPACTO if c in AL_INGRESO],       # 11 variables
}

# Tipos de las nuevas variables (no entran en TODAS, que es el dataset limpio)
NUEVAS_ASIMETRICAS = ["n_reingresos_precoces_previos"]
NUEVAS_NUMERICAS = [
    "reingreso_precoz_previo", "estancia_previa", "alta_previa_a_centro",
    "dm_descompensacion_aguda", "n_complicaciones_cronicas_dm", "dm_no_controlada",
    "insuficiencia_cardiaca", "enfermedad_renal_cronica", "epoc", "n_comorbilidades",
]

DISPONIBILIDAD_NUEVAS = {
    "reingreso_precoz_previo": "Sí (ingreso): equivale a 'ingreso actual < 30 días tras el alta anterior'",
    "n_reingresos_precoces_previos": "Sí (ingreso): ventanas de 30 días de encuentros anteriores ya cerradas",
    "estancia_previa": "Sí (ingreso): dato de un alta anterior",
    "alta_previa_a_centro": "Sí (ingreso): dato de un alta anterior",
    "dm_descompensacion_aguda": "Sí, con reservas (deriva de diag_1/2/3)",
    "n_complicaciones_cronicas_dm": "Sí, con reservas (deriva de diag_1/2/3)",
    "dm_no_controlada": "Sí, con reservas (deriva de diag_1/2/3)",
    "insuficiencia_cardiaca": "Sí, con reservas (deriva de diag_1/2/3)",
    "enfermedad_renal_cronica": "Sí, con reservas (deriva de diag_1/2/3)",
    "epoc": "Sí, con reservas (deriva de diag_1/2/3)",
    "n_comorbilidades": "Sí, con reservas (deriva de diag_1/2/3)",
}


def tipos(columnas):
    """Reparte una lista de columnas en (edad, recuentos asimétricos, numéricas, categóricas)."""
    columnas = list(columnas)
    desconocidas = [c for c in columnas if c not in TODAS and c not in NUEVAS_ASIMETRICAS + NUEVAS_NUMERICAS]
    if desconocidas:
        raise ValueError(f"Columnas sin tipo definido: {desconocidas}")
    return (
        [c for c in columnas if c == EDAD],
        [c for c in columnas if c in RECUENTOS_ASIMETRICOS + NUEVAS_ASIMETRICAS],
        [c for c in columnas if c in NUMERICAS + NUEVAS_NUMERICAS],
        [c for c in columnas if c in CATEGORICAS],
    )


assert len(set(TODAS)) == len(TODAS) == 49, "TODAS debe tener 49 predictoras únicas"
assert set(sum(BLOQUES.values(), [])) == set(TODAS), "los bloques deben cubrir todas las predictoras"
assert len(AL_INGRESO) == 11
