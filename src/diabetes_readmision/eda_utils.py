"""Funciones reutilizables para el EDA.

Se van añadiendo a medida que las necesitamos en más de un notebook o en
más de una fase del EDA (por ejemplo, la función de comparación de tasas
de la Fase 2 se reutiliza en la Fase 3, y se volverá a usar en la Fase 5).
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats


def es_valor_perdido(serie: pd.Series) -> pd.Series:
    """Marca como perdido tanto el NaN "de verdad" de pandas como el
    símbolo de texto '?' que usa este dataset como su propio marcador
    de valor perdido (ver Fase 0: no todas las columnas usan el mismo).

    Devuelve una Serie de True/False, del mismo tamaño que `serie`.
    """
    return serie.isna() | (serie == "?")


def resumen_missing(df: pd.DataFrame, columnas=None) -> pd.DataFrame:
    """Tabla resumen de missingness (contando NaN y '?' como lo mismo)
    para las columnas indicadas, o para todas si no se especifica.

    Solo incluye en el resultado las columnas que tienen AL MENOS un
    valor perdido — las que no tienen ninguno no aparecen en la tabla.
    """
    columnas = columnas if columnas is not None else df.columns
    filas = []
    for col in columnas:
        n_missing = es_valor_perdido(df[col]).sum()
        if n_missing > 0:
            filas.append({
                "columna": col,
                "n_missing": n_missing,
                "pct_missing": round(100 * n_missing / len(df), 2),
            })
    tabla = pd.DataFrame(filas)
    return tabla.sort_values("pct_missing", ascending=False).reset_index(drop=True)


def tasa_target_por_grupo(df: pd.DataFrame, grupo, target: str, orden=None):
    """Función genérica: compara la tasa media del target entre los
    distintos valores de `grupo`, y aplica un test chi-cuadrado de
    independencia para saber si esa diferencia es estadísticamente
    significativa o podría deberse simplemente al azar.

    `grupo` puede ser el nombre (str) de una columna categórica de `df`,
    o directamente una Serie ya calculada (por ejemplo, una Serie de
    True/False, o de categorías construidas a mano).

    `orden`, opcional, fija el orden de las filas en la tabla devuelta
    (por defecto, pandas las ordena alfabéticamente).

    Devuelve una tupla: (tabla_resumen, p_valor).
    """
    # Si nos pasan el nombre de una columna (texto), la buscamos en el df.
    # Si ya nos pasan una Serie calculada, la usamos tal cual.
    if isinstance(grupo, str):
        grupo = df[grupo]

    # Para cada valor distinto de "grupo", calculamos la tasa media del
    # target (mean, porque el target es 0/1: la media ES la proporción de
    # unos) y cuántas filas hay en ese grupo (count)
    tabla = df.groupby(grupo)[target].agg(["mean", "count"])
    tabla = tabla.rename(columns={"mean": "tasa_target", "count": "n_filas"})

    # Si se pidió un orden concreto de filas, lo aplicamos
    if orden is not None:
        tabla = tabla.reindex(orden)

    # Tabla de contingencia: cuántas filas hay en cada combinación de
    # (categoría de "grupo") x (target 0/1) -> es lo que necesita el chi2
    tabla_contingencia = pd.crosstab(grupo, df[target])
    chi2, p_valor, _, _ = stats.chi2_contingency(tabla_contingencia)

    return tabla, p_valor


def tasa_target_segun_missing(df: pd.DataFrame, columna: str, target: str):
    """Caso particular de `tasa_target_por_grupo`: compara la tasa del
    target entre "valor presente" y "valor perdido" para una columna
    concreta (usada en la Fase 2).

    Devuelve una tupla: (tabla_resumen, p_valor).
    """
    # Convertimos el True/False de "está perdido" en etiquetas legibles
    perdido = es_valor_perdido(df[columna]).map({
        False: "Valor presente",
        True: "Valor perdido",
    })
    orden = ["Valor presente", "Valor perdido"]
    return tasa_target_por_grupo(df, perdido, target, orden=orden)


def resumen_numerica(df: pd.DataFrame, columna: str):
    """Resumen univariante de una variable numérica (Fase 4):
    histograma + boxplot lado a lado, y su asimetría (skewness).

    La asimetría (skew) mide si la distribución es simétrica (≈0),
    tiene cola larga hacia la derecha (positiva: unos pocos valores muy
    altos) o hacia la izquierda (negativa). No devuelve nada: solo
    imprime el número y dibuja los gráficos.
    """
    skew = df[columna].skew()

    fig, (ax_hist, ax_box) = plt.subplots(1, 2, figsize=(10, 3.5))

    df[columna].plot(kind="hist", bins=30, ax=ax_hist, color="#4C72B0")
    ax_hist.set_title(f"{columna} — histograma")
    ax_hist.set_xlabel(columna)

    df[columna].plot(kind="box", ax=ax_box, color="#4C72B0")
    ax_box.set_title(f"{columna} — boxplot")

    plt.tight_layout()
    plt.show()

    print(f"Asimetría (skew) de {columna}: {skew:.2f}")


def resumen_categorica(df: pd.DataFrame, columna: str, top_n: int = 10):
    """Resumen univariante de una variable categórica (Fase 4): cuántos
    valores distintos tiene (cardinalidad) y gráfico de barras con las
    `top_n` categorías más frecuentes.
    """
    cardinalidad = df[columna].nunique()
    print(f"{columna}: {cardinalidad} valores distintos")

    conteo = df[columna].value_counts().head(top_n)

    fig, ax = plt.subplots(figsize=(7, 3.5))
    conteo.plot(kind="bar", ax=ax, color="#4C72B0")
    ax.set_title(f"{columna} — {top_n} categorías más frecuentes")
    ax.set_ylabel("Número de encuentros")
    ax.tick_params(axis="x", rotation=45)
    plt.tight_layout()
    plt.show()


def comparar_numerica_por_target(df: pd.DataFrame, columna: str, target: str):
    """Compara la distribución de una variable numérica entre las dos
    clases del target (0 y 1), usando la mediana de cada grupo y un test
    de Mann-Whitney U.

    Se usa Mann-Whitney en vez de un t-test clásico porque no asume que
    los datos sigan una distribución normal — imprescindible aquí, dado
    lo asimétricas que son la mayoría de estas variables (ver Fase 4).

    Devuelve una tupla: (mediana_target_0, mediana_target_1, p_valor).
    """
    grupo_0 = df.loc[df[target] == 0, columna]
    grupo_1 = df.loc[df[target] == 1, columna]

    _, p_valor = stats.mannwhitneyu(grupo_0, grupo_1, alternative="two-sided")

    return grupo_0.median(), grupo_1.median(), p_valor


def cramers_v(serie_a: pd.Series, serie_b: pd.Series) -> float:
    """V de Cramér: mide la fuerza de asociación entre dos variables
    CATEGÓRICAS (el equivalente a una correlación, pero para categorías
    en vez de números). Va de 0 (nada asociadas) a 1 (asociación total).

    Se basa en el mismo test chi-cuadrado que ya usamos en
    `tasa_target_por_grupo`, pero lo normaliza por el tamaño de la
    muestra y el número de categorías, para que el resultado se pueda
    comparar entre pares de variables con distinta cardinalidad.
    """
    tabla_contingencia = pd.crosstab(serie_a, serie_b)
    chi2, _, _, _ = stats.chi2_contingency(tabla_contingencia)

    n = tabla_contingencia.sum().sum()
    n_filas, n_columnas = tabla_contingencia.shape

    return np.sqrt((chi2 / n) / (min(n_filas, n_columnas) - 1))


def agrupar_icd9(codigo) -> str:
    """Agrupa un código de diagnóstico ICD-9 (como los de `diag_1/2/3`)
    en una de 9 grandes familias clínicas, siguiendo el agrupamiento
    estándar usado en la literatura sobre este dataset (Strack et al.,
    2014, y la mayoría de trabajos posteriores).

    Reduce la cardinalidad de cientos de códigos distintos a un puñado
    de categorías manejables e interpretables.
    """
    # Sin código, o marcado como perdido ('?')
    if pd.isna(codigo) or codigo == "?":
        return "Desconocido"

    codigo_str = str(codigo)

    # Los códigos que empiezan por V o E son "códigos suplementarios"
    # (causas externas, factores que influyen en el estado de salud),
    # no encajan en ninguna familia de enfermedad concreta
    if codigo_str.startswith("V") or codigo_str.startswith("E"):
        return "Otros (V/E)"

    try:
        numero = float(codigo_str)
    except ValueError:
        return "Otros (V/E)"

    if 390 <= numero <= 459 or numero == 785:
        return "Circulatorio"
    if 460 <= numero <= 519 or numero == 786:
        return "Respiratorio"
    if 520 <= numero <= 579 or numero == 787:
        return "Digestivo"
    if 250 <= numero < 251:
        return "Diabetes"
    if 800 <= numero <= 999:
        return "Lesiones"
    if 710 <= numero <= 739:
        return "Musculoesquelético"
    if 580 <= numero <= 629 or numero == 788:
        return "Genitourinario"
    if 140 <= numero <= 239:
        return "Neoplasias"

    return "Otros"
