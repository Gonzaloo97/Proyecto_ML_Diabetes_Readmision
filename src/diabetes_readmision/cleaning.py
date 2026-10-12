"""Pipeline de limpieza del dataset, construido directamente sobre las
decisiones documentadas en el EDA (`notebooks/01_eda.ipynb`, fases 0-9).

Cada función de este módulo corresponde a UNA fila del "Plan de
preprocesamiento" (documento de conclusiones del EDA). El orden en que se
aplican en `limpiar_dataset` es el orden en el que tiene sentido hacerlas
(por ejemplo, hay que convertir '?' en NaN antes de poder tratarlo como
missing en cualquier otro paso).

Decisión explícita pendiente de Fase 4 del plan (columnas de fármacos casi
constantes): el profesor pidió NO eliminarlas en esta fase de limpieza,
porque agrupaciones/clusters posteriores podrían aprovechar justamente esa
poca variabilidad (por ejemplo, el propio hecho de que casi nadie tome un
fármaco puede ser una señal útil para un cluster, aunque no lo sea para un
modelo supervisado aislado). Se dejan intactas; la decisión de quitarlas o
no se revisa más adelante, cuando se sepa qué tipo de modelo se va a usar.
"""

import re
import warnings

import numpy as np
import pandas as pd

from diabetes_readmision.eda_utils import agrupar_icd9

# -----------------------------------------------------------------------
# Columnas afectadas por cada paso (nombradas aquí, una sola vez, para que
# no haya que ir a buscarlas dentro de cada función ni repetirlas sueltas)
# -----------------------------------------------------------------------

COLUMNAS_CON_SIMBOLO_INTERROGACION = ["race", "payer_code", "medical_specialty"]

COLUMNAS_CODIGOS_ADMINISTRATIVOS = [
    "admission_type_id",
    "discharge_disposition_id",
    "admission_source_id",
]

# Descripciones de IDS_mapping.csv que en realidad significan "no disponible"
# (ver Fase 9 del EDA — "un tercer formato de valor perdido")
ETIQUETAS_MISSING_OCULTO = {"NULL", "Not Available", "Not Mapped", "Unknown/Invalid"}

COLUMNAS_CATEGORICAS_PARA_AGRUPAR_RARAS = [
    "race", "payer_code", "medical_specialty", "admission_source_id",
]
# Corregido tras revisión externa: `admission_source_id` tiene 17 valores
# distintos (ver IDS_mapping.csv) y varios son residuales (<1% de las filas)
# — se había dejado fuera de esta lista por error, igual que race/payer_code/
# medical_specialty sí lo necesita.

# Etiquetas que, tras traducir los códigos a texto, significan lo mismo que
# la categoría "Otras" que crea `agrupar_desconocidas_y_raras` pero con otro
# nombre -- se fusionan para no tener dos categorías distintas con el mismo
# significado ("Other" ya viene así en el CSV original de `race`; detectado
# en una revisión externa: antes de esta corrección, "race" terminaba con
# "Other" (categoría oficial, frecuencia >=1%) Y "Otras" (nuestra categoría
# para razas poco frecuentes, p. ej. Asian) como dos cosas distintas).
ETIQUETAS_EQUIVALENTES_A_OTRAS = {"Other", "Others"}

# discharge_disposition_id: 11/19/20/21 = fallecimiento, 13/14 = hospicio (Fase 7/9)
CODIGOS_FALLECIMIENTO = [11, 19, 20, 21]
CODIGOS_HOSPICIO = [13, 14]


# -----------------------------------------------------------------------
# Paso 1 — IDS_mapping.csv: cargar y traducir los códigos administrativos
# -----------------------------------------------------------------------

def cargar_mapas_ids(ruta_csv: str) -> dict:
    """Parsea `IDS_mapping.csv` (3 tablas concatenadas en un único CSV,
    separadas por líneas en blanco) y devuelve un diccionario:
    {nombre_columna: {codigo: descripcion}}.

    Misma lógica que en la Fase 9 del EDA — se repite aquí en vez de
    importarla porque en el notebook estaba escrita como celda suelta,
    no como función reutilizable.
    """
    with open(ruta_csv, encoding="utf-8") as f:
        lineas = [linea.rstrip("\n").rstrip("\r") for linea in f]

    mapas_ids: dict = {}
    clave_actual = None
    for linea in lineas:
        if linea.strip().strip(",") == "":
            clave_actual = None
            continue
        if linea.split(",")[1:2] == ["description"]:
            clave_actual = linea.split(",")[0]
            mapas_ids[clave_actual] = {}
            continue
        codigo_str, descripcion = linea.split(",", 1)
        if codigo_str.strip() == "":
            continue
        mapas_ids[clave_actual][int(codigo_str.strip())] = descripcion.strip().strip('"')

    return mapas_ids


# -----------------------------------------------------------------------
# Paso 2 — símbolo '?' -> NaN real (tiene que ir antes que cualquier otro
# tratamiento de missing, si no pandas no lo reconoce como perdido)
# -----------------------------------------------------------------------

def convertir_signo_interrogacion_a_nan(df: pd.DataFrame) -> pd.DataFrame:
    """Sustituye el símbolo de texto '?' por NaN real en todo el dataframe.

    No hace falta limitarlo a columnas concretas: '?' nunca es un valor
    válido en ninguna columna de este dataset, así que aplicarlo global
    es seguro y evita tener que mantener la lista de columnas afectadas
    actualizada si en el futuro apareciera en otra columna.
    """
    return df.replace("?", np.nan)


# -----------------------------------------------------------------------
# Paso 3 — eliminar weight
# -----------------------------------------------------------------------

def eliminar_weight(df: pd.DataFrame) -> pd.DataFrame:
    """Elimina `weight`: 96,9% de valores perdidos y, según la Fase 2 del
    EDA, la falta de ese dato no está relacionada con el target — no
    aporta señal, solo ruido y una columna casi vacía."""
    return df.drop(columns=["weight"])


# -----------------------------------------------------------------------
# Paso 4 — A1Cresult / max_glu_serum: NO imputar, dejar "No medido"
# -----------------------------------------------------------------------

def marcar_no_medido(df: pd.DataFrame) -> pd.DataFrame:
    """Para `A1Cresult` y `max_glu_serum`:
    1. Añade un indicador binario explícito "¿se midió?" (`a1cresult_medido`,
       `max_glu_serum_medido`), ANTES de rellenar el NaN — así la señal más
       fuerte del bloque (que se haya hecho la prueba, no el resultado en
       sí — Fase 5 del EDA) queda disponible como columna propia, sin que
       el modelo tenga que "redescubrirla" dentro de la categórica.
    2. Convierte el NaN real en la categoría explícita "No medido".

    Importante (Fase 5 del EDA): lo informativo aquí no es el resultado
    del análisis, es si se llegó a hacer la prueba — por eso el paso 2 NO
    es una imputación (no se inventa un valor dentro del rango de la
    variable), es una categoría más, igual de válida que "Norm" o ">200".
    """
    df = df.copy()
    for columna in ["A1Cresult", "max_glu_serum"]:
        df[f"{columna.lower()}_medido"] = df[columna].notna().astype(int)
        df[columna] = df[columna].fillna("No medido")
    return df


# -----------------------------------------------------------------------
# Paso 4bis — nº de encuentros PREVIOS del paciente (sin fuga de futuro)
# -----------------------------------------------------------------------

def anadir_encuentros_previos(df: pd.DataFrame) -> pd.DataFrame:
    """Añade `n_encuentros_previos`: cuántos encuentros tiene ya ese
    paciente ANTES de este, usando `encounter_id` (dentro de cada
    `patient_nbr`) como aproximación del orden temporal — el dataset no
    tiene fechas reales, así que esto es una suposición razonable pero no
    demostrada (ver Fase 3 del EDA).

    Corregido tras revisión externa: la primera versión de este feature en
    el EDA contaba TODOS los encuentros del paciente, incluidos los
    futuros — fuga de información, porque un reingreso <30d es, en sí
    mismo, otro encuentro. Contar solo los anteriores quita esa fuga (V de
    Cramér de la versión categorizada baja de 0,267 a 0,133; sigue siendo
    una señal real, solo que más moderada).

    Se guarda sin categorizar (recuento entero), a diferencia del EDA, para
    que el notebook/modelo decida si la categoriza o la usa tal cual.
    """
    df = df.sort_values(["patient_nbr", "encounter_id"]).reset_index(drop=True)
    df["n_encuentros_previos"] = df.groupby("patient_nbr").cumcount()
    return df


# -----------------------------------------------------------------------
# Paso 5 — códigos administrativos: missing oculto -> "Desconocida",
# resto de códigos -> texto legible
# -----------------------------------------------------------------------

def traducir_codigos_administrativos(df: pd.DataFrame, mapas_ids: dict) -> pd.DataFrame:
    """Para `admission_type_id`, `discharge_disposition_id` y
    `admission_source_id`: traduce cada código numérico a su descripción
    oficial (`IDS_mapping.csv`), y agrupa bajo "Desconocida" los códigos
    cuya descripción oficial es en realidad una marca de "no disponible"
    (`NULL`, `Not Available`, `Not Mapped`, `Unknown/Invalid` — Fase 9).

    Se hace ANTES de descartar las filas de fallecimiento/hospicio (paso
    siguiente), porque ese paso necesita los códigos numéricos originales
    de `discharge_disposition_id`, no el texto ya traducido.

    Corregido tras revisión externa: `.map()` convierte en NaN, en
    silencio, cualquier código que no esté en `IDS_mapping.csv` — eso
    disfrazaría un código real sin traducir como si fuera missing
    "normal". Por eso aquí se comprueba primero que todos los códigos
    presentes en el dataframe están en el mapa, y si no lo están se
    lanza un error explícito en vez de dejar que `.map()` los convierta
    en NaN sin avisar.
    """
    df = df.copy()
    for columna in COLUMNAS_CODIGOS_ADMINISTRATIVOS:
        mapping = mapas_ids[columna]

        codigos_presentes = set(df[columna].dropna().unique())
        codigos_sin_traduccion = codigos_presentes - set(mapping.keys())
        if codigos_sin_traduccion:
            raise ValueError(
                f"'{columna}' tiene códigos que no aparecen en IDS_mapping.csv "
                f"y `.map()` los convertiría en NaN en silencio: "
                f"{sorted(codigos_sin_traduccion)}"
            )

        etiquetas = {
            codigo: ("Desconocida" if desc in ETIQUETAS_MISSING_OCULTO else desc)
            for codigo, desc in mapping.items()
        }
        df[columna] = df[columna].map(etiquetas)
    return df


# -----------------------------------------------------------------------
# Paso 6 — excluir filas de fallecimiento y de hospicio
# -----------------------------------------------------------------------

def excluir_fallecimiento_y_hospicio(df: pd.DataFrame, codigo_discharge_original: pd.Series) -> pd.DataFrame:
    """Excluye los encuentros en los que el paciente falleció (códigos
    11/19/20/21) o fue dado de alta a un centro de hospicio (13/14).

    Recibe `codigo_discharge_original` (la columna `discharge_disposition_id`
    ANTES de traducirla a texto) porque este filtro se basa en los códigos
    numéricos, no en el texto traducido del paso anterior.
    """
    codigos_a_excluir = CODIGOS_FALLECIMIENTO + CODIGOS_HOSPICIO
    mascara_excluir = codigo_discharge_original.isin(codigos_a_excluir)
    return df.loc[~mascara_excluir].copy()


# -----------------------------------------------------------------------
# Paso 7 — eliminar filas con gender inválido
# -----------------------------------------------------------------------

def eliminar_gender_invalido(df: pd.DataFrame) -> pd.DataFrame:
    """Elimina las ~3 filas con `gender == 'Unknown/Invalid'` — volumen
    insignificante y sin patrón (Fase 7 del EDA)."""
    return df.loc[df["gender"] != "Unknown/Invalid"].copy()


# -----------------------------------------------------------------------
# Paso 8 — '?' (ya convertido a NaN) -> "Desconocida"; categorías raras
# -> "Otras"
# -----------------------------------------------------------------------

def agrupar_desconocidas_y_raras(
    df: pd.DataFrame, umbral_pct: float = 1.0
) -> pd.DataFrame:
    """Para `race`, `payer_code`, `medical_specialty`, `admission_source_id`:

    1. El NaN que venía del símbolo '?' -> categoría explícita "Desconocida".
    2. Cualquier categoría (que no sea ya "Desconocida") con menos del
       `umbral_pct`% de las filas -> "Otras".
    3. Si la columna ya trae de fábrica una categoría equivalente a "Otras"
       (p. ej. `race` tiene un "Other" oficial del CSV), se fusiona con la
       "Otras" que creamos aquí — si no, quedarían dos categorías distintas
       con el mismo significado (corregido tras revisión externa: antes
       `race` acababa con "Other" Y "Otras" a la vez).

    `umbral_pct` por defecto es 1% — umbral de convención (no hay una regla
    matemática única), elegido porque con ~100.000 filas, 1% son ~1.000
    filas: suficiente volumen para que una categoría tenga un patrón
    fiable; por debajo de eso, el EDA (Fase 4) mostró categorías con solo
    2-3 filas que no generalizarían a nada.
    """
    df = df.copy()
    for columna in COLUMNAS_CATEGORICAS_PARA_AGRUPAR_RARAS:
        df[columna] = df[columna].fillna("Desconocida")

        # Paso 3: fusionar equivalentes de "Otras" que ya vinieran en los
        # datos originales, ANTES de calcular frecuencias, para que no
        # cuenten como dos categorías separadas al decidir qué es "rara"
        equivalentes_presentes = [
            c for c in df[columna].unique() if c in ETIQUETAS_EQUIVALENTES_A_OTRAS
        ]
        if equivalentes_presentes:
            df[columna] = df[columna].replace(equivalentes_presentes, "Otras")

        frecuencias = df[columna].value_counts(normalize=True) * 100
        categorias_raras = frecuencias[frecuencias < umbral_pct].index
        # "Desconocida" nunca se re-agrupa en "Otras", aunque sea minoritaria:
        # son conceptos distintos (dato perdido vs. categoría real poco común)
        categorias_raras = [c for c in categorias_raras if c != "Desconocida"]

        df[columna] = df[columna].replace(categorias_raras, "Otras")
    return df


# -----------------------------------------------------------------------
# Paso 9 — diag_1/2/3: agrupación ICD-9 (las 3 columnas por separado)
# -----------------------------------------------------------------------

def agrupar_diagnosticos_icd9(df: pd.DataFrame) -> pd.DataFrame:
    """Añade `diag_1_grupo`, `diag_2_grupo`, `diag_3_grupo`, aplicando
    `agrupar_icd9` a cada una de las tres columnas de diagnóstico por
    separado (nunca combinadas en un único indicador — Fase 7/8 del EDA:
    combinarlas se probó y diluía la señal, p=0,29).

    Se mantienen también las columnas originales `diag_1/2/3` (código ICD-9
    en crudo) por trazabilidad — quien entrene el modelo decide si las usa
    o solo usa la versión agrupada.
    """
    df = df.copy()
    df["diag_1_grupo"] = df["diag_1"].apply(agrupar_icd9)
    df["diag_2_grupo"] = df["diag_2"].apply(agrupar_icd9)
    df["diag_3_grupo"] = df["diag_3"].apply(agrupar_icd9)
    return df


# -----------------------------------------------------------------------
# Paso 10 — target
# -----------------------------------------------------------------------

def crear_target(df: pd.DataFrame) -> pd.DataFrame:
    """Crea `target_readm_30d` (0/1) a partir de `readmitted`
    ('<30' -> 1, resto -> 0), y elimina la columna de texto original para
    no dejar dos versiones de lo mismo en el dataset limpio."""
    df = df.copy()
    df["target_readm_30d"] = (df["readmitted"] == "<30").astype(int)
    df = df.drop(columns=["readmitted"])
    return df


# -----------------------------------------------------------------------
# Pipeline completo
# -----------------------------------------------------------------------

def limpiar_dataset(df: pd.DataFrame, mapas_ids: dict, umbral_raras_pct: float = 1.0) -> pd.DataFrame:
    """Aplica, en orden, todas las decisiones de limpieza del EDA.

    NO incluye (a propósito, quedan para una fase posterior, ya que
    dependen de decisiones de modelado todavía no tomadas):
    - Eliminar las 7 columnas de fármacos casi constantes (el profesor
      pidió mantenerlas: pueden servir para clustering más adelante).
    - Separar train/val/test por `patient_nbr` (Fase 3 del EDA) — eso se
      hace al preparar los datos para un modelo concreto, no al limpiar.
    - Codificar variables categóricas a números (one-hot / target
      encoding) — depende de qué modelo se use.
    """
    codigo_discharge_original = df["discharge_disposition_id"].copy()

    df = convertir_signo_interrogacion_a_nan(df)
    df = eliminar_weight(df)
    df = marcar_no_medido(df)
    df = traducir_codigos_administrativos(df, mapas_ids)
    df = excluir_fallecimiento_y_hospicio(df, codigo_discharge_original)
    df = eliminar_gender_invalido(df)
    df = agrupar_desconocidas_y_raras(df, umbral_pct=umbral_raras_pct)
    df = agrupar_diagnosticos_icd9(df)
    df = anadir_encuentros_previos(df)
    df = crear_target(df)

    return df.reset_index(drop=True)
