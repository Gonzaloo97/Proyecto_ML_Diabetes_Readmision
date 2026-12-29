"""Tabla global de todos los modelos y baselines, y figuras de compromisos.

NO entrena nada: solo lee los CSV de resultados ya guardados en results/.
Escribe:
    results/tabla_comparacion_global.csv
    figures/fig_compromisos_modelos.png

Uso (desde la raíz del repositorio):
    python experiments/tabla_comparacion_global.py

Cómo leer la tabla
------------------
- Las medias son sobre los 25 folds de validación. Esos folds NO son
  independientes (5 repeticiones de 5 folds sobre los mismos pacientes), así que
  la desviación típica describe la variación entre folds, no es un error estándar.
- `pipeline` = "actual" si el resultado se obtuvo con el pipeline corregido del
  25-dic (raras dentro del fold, desempate aleatorio, sin early stopping por
  filas). "anterior" = resultados de las fases 1-2, no directamente comparables.
- `comparable` = "sí" para las filas del pipeline actual con las mismas métricas.
  Las reglas se recalcularon (sin entrenar) con experiments/1_modelos_base/
  reglas_base.py: AP y ROC-AUC coinciden con la fase 1 y el recall al 20 % usa ya
  el desempate aleatorio actual.
- `ece_definicion`: el ECE de la fase 2 se calculó con pd.qcut; el de las fases
  3-5, con modeling.ece. Son parecidos, no idénticos.
- `complejidad` e `interpretabilidad` son valoraciones cualitativas por familia
  (no medidas); `ventajas` e `inconvenientes` son específicos de cada modelo y
  se apoyan en las cifras de los resultados guardados.
"""
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

RAIZ = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
RES = os.path.join(RAIZ, "results")
SALIDA_TABLA = os.path.join(RES, "tabla_comparacion_global.csv")
SALIDA_FIGURA = os.path.join(RAIZ, "figures", "fig_compromisos_modelos.png")

# ---------------------------------------------------------------------------
# Complejidad e interpretabilidad: valoración cualitativa por familia
# ---------------------------------------------------------------------------
FAMILIAS = {
    "regla": dict(complejidad="mínima (sin entrenamiento)",
                  interpretabilidad="transparente: se puede calcular a mano"),
    "lineal": dict(complejidad="baja (un coeficiente por columna one-hot)",
                   interpretabilidad="alta: coeficientes (con variables escaladas)"),
    "aditivo": dict(complejidad="media (una función por variable + pocas interacciones)",
                    interpretabilidad="alta: curva de forma de cada variable (glass-box)"),
    "arboles": dict(complejidad="alta (cientos de árboles)",
                    interpretabilidad="baja: caja negra; requiere SHAP o permutación"),
}

# ---------------------------------------------------------------------------
# Ventajas e inconvenientes de CADA modelo y configuración. Las cifras salen de
# los resultados guardados (medias en 25 folds; ver results/ y el registro).
# ---------------------------------------------------------------------------
VENTAJAS_INCONVENIENTES = {
    # reglas (recalculadas sin entrenar)
    "Regla trivial (tasa base)": (
        "referencia del azar: AP = prevalencia (0,114)",
        "no aporta información; solo sirve de suelo"),
    "Regla tipo LACE adaptada": (
        "regla clínica conocida; se calcula a mano con 6 variables",
        "AP 0,134, por debajo de la regla number_inpatient; adaptada (sin índice de Charlson en los datos)"),
    "Regla number_inpatient": (
        "una sola variable (más urgencias para desempatar); AP 0,180 y recall al 20 % 0,343",
        "0,03–0,06 de AP por debajo de los modelos entrenados; muchos empates"),
    # pipeline anterior (fases 1-2, 49 variables)
    "LR, 49 variables": (
        "AP 0,2085; base de la decisión sobre class_weight",
        "pipeline anterior (no comparable); el conjunto compacto de 24 variables rinde igual"),
    "LR, 49 variables, class_weight": (
        "ROC-AUC prácticamente igual (0,664 frente a 0,663)",
        "AP peor en 25/25 folds (0,2068); probabilidad media 0,466 frente a una tasa real de 0,114; Brier 0,227"),
    "RF, 49 variables": (
        "ROC-AUC 0,676, entre los más altos de la fase 1",
        "AP en train 0,41 frente a 0,22 en validación (gran sobreajuste); pipeline anterior"),
    "HGB, 49 variables (early stopping)": (
        "mejor AP de la fase 1 (0,229)",
        "early stopping con una validación interna por filas (mezcla encuentros de un paciente; corregido en la fase 2); pipeline anterior"),
    # fase 2 (pipeline actual, 24 variables)
    "HGB original": (
        "configuración de partida: 2,6 s por fold, brecha 0,072, pendiente 1,04",
        "AP 0,228; el HGB optimizado lo mejora en 21/25 folds (+0,003)"),
    "RF original": (
        "ROC-AUC 0,677, de los más altos",
        "brecha 0,17 (AP en train 0,40); el peor calibrado sin tratamiento (pendiente 1,26, ECE 0,012); AP 0,224, por debajo del HGB"),
    "RF optimizado": (
        "reduce la brecha a 0,076 y mejora la calibración (pendiente 1,04)",
        "AP 0,220, menor que el RF original; el más lento de los modelos one-hot (14 s por fold)"),
    "LR optimizada": (
        "pendiente 0,98, la más cercana a 1 de las logísticas",
        "no mejora a la original (+0,0002 de AP) y tarda unas 9 veces más (9 s por fold)"),
    # fases 3-5 (pipeline actual)
    "CatBoost (categóricas nativas)": (
        "mejor AP (0,240), ROC-AUC (0,678) y recall al 20 % (0,398); buena calibración (pendiente 0,98, ECE 0,007); cumplió la regla de sustitución frente al HGB (mejor en 24/25 folds)",
        "el más lento de los candidatos (58 s por fold); brecha 0,15; 16 configuraciones en una búsqueda no anidada; el conjunto de 24 variables no se eligió para él"),
    "CatBoost one-hot interno": (
        "AP 0,236 entrenando unas 9 veces más rápido que el nativo (6 s por fold); mejor que el HGB en 22/25 folds",
        "brecha 0,30, el doble que el nativo; pendiente 0,93; hiperparámetros ajustados para la versión nativa"),
    "CatBoost one-hot externo": (
        "recibe la misma matriz one-hot que el HGB, así que separa el efecto del algoritmo del de la codificación; mejor que el HGB en 21/25 folds",
        "brecha 0,31, la mayor de la tabla; pendiente 0,92; AP 0,235, por debajo del nativo"),
    "HGB optimizado": (
        "AP 0,231 con 6,6 s por fold; buena calibración (pendiente 0,97, ECE 0,007)",
        "−0,009 de AP frente a CatBoost nativo (peor en 24/25 folds); brecha 0,11; la XAI preliminar se hizo con el HGB original, no con este"),
    "XGBoost (aprox. Afridi)": (
        "el boosting más rápido (1,0 s por fold); AP 0,231, al nivel del HGB, con brecha 0,065",
        "pendiente 1,10 (probabilidades comprimidas); recall al 20 % 0,390; aproximación no verificada a la configuración publicada"),
    "XGBoost (aprox. Afridi) + pesos": (
        "ordena casi igual que sin pesos (ROC-AUC 0,673 frente a 0,674)",
        "AP 0,224 (−0,007 frente a sin pesos, peor en 25/25 folds); descalibrado: ECE 0,344 y Brier 0,219"),
    "XGBoost + SMOTENC 30 %": (
        "el remuestreo menos dañino de los probados",
        "AP 0,188 (−0,042 frente a sin tratamiento); pendiente 0,75 y ECE 0,098"),
    "XGBoost + SMOTENC 1:1": (
        "usa la implementación revisada de SMOTENC (escalado y coherencia de indicadores)",
        "AP 0,159; muy descalibrado (pendiente 0,41, ECE 0,287)"),
    "XGBoost + SMOTENC por defecto": (
        "diagnóstico: muestra por qué hacía falta revisar SMOTENC",
        "el peor modelo de la tabla (AP 0,140); pendiente 0,26 y ECE 0,252"),
    "CatBoost + SMOTENC": (
        "comprueba que el daño de SMOTENC no depende del algoritmo",
        "AP 0,162 (−0,078 frente a CatBoost nativo); pendiente 0,23; 99 s por fold"),
    "EBM sin interacciones": (
        "modelo aditivo puro: una curva por variable, la EBM más fácil de leer; brecha 0,014",
        "AP 0,212, igual que la logística enriquecida pero unas 25 veces más lenta (34 s por fold)"),
    "EBM, 3 interacciones": (
        "interpretable por construcción (24 curvas y 3 interacciones visibles); brecha 0,021; EBM de referencia por la regla C",
        "−0,025 de AP frente a CatBoost nativo; no cumple el margen de alternativa interpretable (regla B); 41 s por fold"),
    "EBM, 10 interacciones": (
        "AP 0,214, prácticamente la misma que con 3 interacciones",
        "la más lenta (78 s por fold); peor calibrada (pendiente 0,88); 10 interacciones son más difíciles de leer"),
    "LR (original)": (
        "máxima transparencia (coeficientes); casi sin sobreajuste (brecha 0,005); 1,2 s por fold",
        "la AP más baja de los modelos entrenados (0,208)"),
    "LR enriquecida": (
        "+0,004 de AP sobre la logística original (mejor en 24/25 folds) sin perder interpretabilidad",
        "AP 0,212; necesita 11 variables construidas (35 en total)"),
}


def leer_resumen(ruta):
    """Lee un resumen con dos filas de cabecera (métrica, mean/std)."""
    tabla = pd.read_csv(ruta, header=[0, 1], index_col=0)
    medias = tabla.xs("mean", axis=1, level=1)
    medias["ap_sd"] = tabla[("pr_auc", "std")]
    return medias


def filas_reglas():
    """Reglas de referencia, recalculadas sin entrenar con reglas_base.py.
    AP y ROC-AUC coinciden con los de la fase 1; el recall al 20 % ya usa el
    desempate aleatorio del pipeline actual, así que son comparables."""
    cv = pd.read_csv(os.path.join(RES, "1_modelos_base", "reglas_base_recalculadas.csv"))
    medias = cv.groupby("modelo").mean(numeric_only=True)
    medias["ap_sd"] = cv.groupby("modelo").pr_auc.std()
    nombres = {"trivial (tasa base)": ("Regla trivial (tasa base)", 0),
               "regla tipo LACE adaptada": ("Regla tipo LACE adaptada", 6),
               "regla: number_inpatient": ("Regla number_inpatient", 2)}
    filas = []
    for original, (nombre, n_var) in nombres.items():
        m = medias.loc[original]
        filas.append(dict(
            modelo=nombre, familia="regla", fase="1 (exp. 1), recalculada", pipeline="actual",
            comparable="sí (sin probabilidades: sin Brier ni calibración)", n_variables=n_var,
            ap_val=m.pr_auc, ap_sd=m.ap_sd, roc_auc=m.roc_auc, recall20=m.recall_cap,
            precision20=m.precision_cap, ece_definicion="no aplica",
            fuente="results/1_modelos_base/reglas_base_recalculadas.csv"))
    return filas


def filas_fase1():
    """Logística de la fase 1 y RF/HGB de la fase 2, con el pipeline anterior y
    las 49 variables. No son directamente comparables con el resto."""
    cv1 = pd.read_csv(os.path.join(RES, "1_modelos_base", "cv_fase1_baselines_y_lr.csv"))
    cv2 = pd.read_csv(os.path.join(RES, "1_modelos_base", "cv_fase2_arboles.csv"))
    nombres = {
        "LR sin class_weight": ("LR, 49 variables", "lineal", cv1),
        "LR con class_weight": ("LR, 49 variables, class_weight", "lineal", cv1),
        "RF hoja20": ("RF, 49 variables", "arboles", cv2),
        "HGB lr0.05 hojas31": ("HGB, 49 variables (early stopping)", "arboles", cv2),
    }
    filas = []
    for original, (nombre, familia, cv) in nombres.items():
        sub = cv[cv.modelo == original]
        filas.append(dict(
            modelo=nombre, familia=familia, fase="1 (exp. 2 y 4)", pipeline="anterior",
            comparable="no", n_variables=49, ap_train=sub.pr_auc_train.mean(),
            ap_val=sub.pr_auc.mean(), ap_sd=sub.pr_auc.std(), roc_auc=sub.roc_auc.mean(),
            recall20=sub.recall_cap.mean(), precision20=sub.precision_cap.mean(),
            brier=sub.brier.mean(), ece_definicion="no calculado",
            fuente="results/1_modelos_base/" + ("cv_fase1_baselines_y_lr.csv" if cv is cv1
                                                 else "cv_fase2_arboles.csv")))
    return filas


def filas_fase2():
    """Original frente a optimizada (LR, RF, HGB), ya con el pipeline actual."""
    # Aquí el índice tiene dos niveles (modelo, configuración)
    tabla = pd.read_csv(os.path.join(RES, "2_auditoria_optimizacion", "comparacion_resumen.csv"),
                        header=[0, 1], index_col=[0, 1])
    medias = tabla.xs("mean", axis=1, level=1)
    medias["ap_sd"] = tabla[("pr_auc", "std")]
    filas = []
    # LR original y HGB optimizado ya están en la fase 5 (mismas cifras): no se repiten.
    elegidas = {("RF", "original"): "RF original", ("RF", "optimizada"): "RF optimizado",
                ("HGB", "original"): "HGB original", ("LR", "optimizada"): "LR optimizada"}
    for (modelo, config), nombre in elegidas.items():
        m = medias.loc[(modelo, config)]
        filas.append(dict(
            modelo=nombre, familia="lineal" if modelo == "LR" else "arboles", fase="2 (exp. 9)",
            pipeline="actual", comparable="sí (ECE con otra definición)", n_variables=24,
            ap_train=m.pr_auc_train, ap_val=m.pr_auc, ap_sd=m.ap_sd, roc_auc=m.roc_auc,
            recall20=m.recall_cap, precision20=m.precision_cap, brier=m.brier,
            pendiente_cal=m.pendiente_cal, ece=m.ece, ece_definicion="pd.qcut (10 grupos)",
            t_fit_s=m.t_fit_s, fuente="results/2_auditoria_optimizacion/comparacion_resumen.csv"))
    return filas


def filas_fase5():
    """Fases 3-5: todas las variantes de la ronda final (incluye EBM y CatBoost)."""
    medias = leer_resumen(os.path.join(RES, "5_ronda_final", "ur_resumen.csv"))
    nombres = {
        "CB_nativo": ("CatBoost (categóricas nativas)", "arboles"),
        "CB_onehot_interno": ("CatBoost one-hot interno", "arboles"),
        "CB_onehot_externo": ("CatBoost one-hot externo", "arboles"),
        "CB_nativo_smotenc": ("CatBoost + SMOTENC", "arboles"),
        "HGB": ("HGB optimizado", "arboles"),
        "XGB_afridi_ninguna": ("XGBoost (aprox. Afridi)", "arboles"),
        "XGB_afridi_peso": ("XGBoost (aprox. Afridi) + pesos", "arboles"),
        "XGB_afridi_smotenc": ("XGBoost + SMOTENC 1:1", "arboles"),
        "XGB_afridi_smotenc30": ("XGBoost + SMOTENC 30 %", "arboles"),
        "XGB_afridi_smotenc_ingenuo": ("XGBoost + SMOTENC por defecto", "arboles"),
        "EBM_i0": ("EBM sin interacciones", "aditivo"),
        "EBM_i3": ("EBM, 3 interacciones", "aditivo"),
        "EBM_i10": ("EBM, 10 interacciones", "aditivo"),
        "LR": ("LR (original)", "lineal"),
        "LR_enriquecida": ("LR enriquecida", "lineal"),
    }
    filas = []
    for original, (nombre, familia) in nombres.items():
        m = medias.loc[original]
        filas.append(dict(
            modelo=nombre, familia=familia, fase="3-5 (exp. 10-12)", pipeline="actual",
            comparable="sí", n_variables=35 if original == "LR_enriquecida" else 24,
            ap_train=m.pr_auc_train, ap_val=m.pr_auc, ap_sd=m.ap_sd, roc_auc=m.roc_auc,
            recall20=m.recall_cap, precision20=m.precision_cap, brier=m.brier,
            pendiente_cal=m.pendiente_cal, ece=m.ece, ece_definicion="modeling.ece (10 grupos)",
            t_fit_s=m.t_fit_s, fuente="results/5_ronda_final/ur_resumen.csv"))
    return filas


def construir_tabla():
    tabla = pd.DataFrame(filas_reglas() + filas_fase1() + filas_fase2() + filas_fase5())
    tabla["brecha_train_val"] = tabla.ap_train - tabla.ap_val
    for clave in ["complejidad", "interpretabilidad"]:
        tabla[clave] = tabla.familia.map(lambda f: FAMILIAS[f][clave])
    tabla["ventajas"] = tabla.modelo.map(lambda m: VENTAJAS_INCONVENIENTES[m][0])
    tabla["inconvenientes"] = tabla.modelo.map(lambda m: VENTAJAS_INCONVENIENTES[m][1])
    columnas = ["modelo", "familia", "fase", "pipeline", "comparable", "n_variables",
                "ap_train", "ap_val", "ap_sd", "brecha_train_val", "roc_auc", "recall20",
                "precision20", "brier", "pendiente_cal", "ece", "ece_definicion", "t_fit_s",
                "complejidad", "interpretabilidad", "ventajas", "inconvenientes", "fuente"]
    tabla = tabla[columnas].sort_values(["pipeline", "ap_val"], ascending=[True, False])
    return tabla.round(4).reset_index(drop=True)


# ---------------------------------------------------------------------------
# Figura: rendimiento frente a sobreajuste y frente a coste/interpretabilidad
# ---------------------------------------------------------------------------
ESTILO = {  # familia -> (color, marcador, etiqueta)
    "lineal": ("#4C72B0", "s", "Lineal (coeficientes)"),
    "aditivo": ("#55A868", "D", "Aditivo, EBM (curvas por variable)"),
    "arboles": ("#C44E52", "o", "Conjunto de árboles (caja negra)"),
}


LINEA_GUIA = dict(arrowstyle="-", lw=0.4, color="0.5", shrinkA=0, shrinkB=3)


# Principales candidatos que se dibujan (uno o dos por familia). El resto de
# filas, incluidas las variantes con pesos o SMOTENC, están en la tabla.
CANDIDATOS = {  # modelo -> (etiqueta, desplazamiento en el panel a, en el panel b)
    "CatBoost (categóricas nativas)": ("CatBoost nativo", (6, 3), (-20, 8)),
    "CatBoost one-hot interno": ("CatBoost one-hot", (-40, 10), (6, 4)),
    "HGB optimizado": ("HGB optimizado", (6, -10), (6, -9)),
    "XGBoost (aprox. Afridi)": ("XGBoost (aprox. Afridi)", (-30, 40), (6, 3)),
    "RF original": ("RF original", (6, -2), (6, -2)),
    "RF optimizado": ("RF optimizado", (8, -6), (6, 3)),
    "EBM, 3 interacciones": ("EBM, 3 interacciones", (6, 5), (-70, -16)),
    "LR enriquecida": ("LR enriquecida", (10, -3), (6, 3)),
    "LR (original)": ("LR", (8, -8), (6, -8)),
}


def figura_compromisos(tabla):
    datos = tabla[tabla.modelo.isin(CANDIDATOS) & (tabla.pipeline == "actual")]
    plt.rcParams.update({"font.size": 8, "axes.labelsize": 8, "xtick.labelsize": 7,
                         "ytick.labelsize": 7, "legend.fontsize": 7,
                         "axes.spines.top": False, "axes.spines.right": False})
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.2, 3.8), layout="constrained")
    for familia, (color, marcador, etiqueta) in ESTILO.items():
        sub = datos[datos.familia == familia]
        ax1.errorbar(sub.brecha_train_val, sub.ap_val, yerr=sub.ap_sd, fmt=marcador, color=color,
                     ms=5, elinewidth=0.5, capsize=0, ecolor=color + "80", label=etiqueta)
        ax2.scatter(sub.t_fit_s, sub.ap_val, marker=marcador, color=color, s=22)
    for _, fila in datos.iterrows():
        texto, desp_a, desp_b = CANDIDATOS[fila.modelo]
        ax1.annotate(texto, (fila.brecha_train_val, fila.ap_val), xytext=desp_a,
                     textcoords="offset points", fontsize=7, arrowprops=LINEA_GUIA)
        ax2.annotate(texto, (fila.t_fit_s, fila.ap_val), xytext=desp_b,
                     textcoords="offset points", fontsize=7, arrowprops=LINEA_GUIA)
    ax1.set_xlabel("Brecha AP train − AP validación (sobreajuste)")
    ax1.set_ylabel("AP en validación (media de 25 folds)")
    ax1.set_title("a  Rendimiento frente a sobreajuste", loc="left", fontsize=8)
    ax2.set_xscale("log")
    ax2.set_xticks([1, 2, 5, 10, 20, 50, 100])
    ax2.set_xticklabels(["1", "2", "5", "10", "20", "50", "100"])
    ax2.set_xlabel("Tiempo de entrenamiento por fold (s, escala log)")
    ax2.set_title("b  Rendimiento frente a coste", loc="left", fontsize=8)
    ax2.sharey(ax1)
    ax2.tick_params(labelleft=False)
    fig.suptitle("Principales candidatos seleccionados (pipeline actual; todos los modelos en "
                 "results/tabla_comparacion_global.csv)", fontsize=8, x=0.01, ha="left")
    fig.legend(*ax1.get_legend_handles_labels(), loc="outside lower center", ncols=3, frameon=False,
               title="Barras verticales del panel a: ± 1 desviación estándar entre los 25 folds "
                     "(no independientes); no son intervalos de confianza",
               title_fontsize=7)
    return fig


if __name__ == "__main__":
    tabla = construir_tabla()
    tabla.to_csv(SALIDA_TABLA, index=False)
    print(tabla[["modelo", "pipeline", "ap_train", "ap_val", "brecha_train_val", "roc_auc",
                 "recall20", "pendiente_cal", "ece", "t_fit_s"]].to_string())
    fig = figura_compromisos(tabla)
    fig.savefig(SALIDA_FIGURA, dpi=300, bbox_inches="tight")
    print("figura:", SALIDA_FIGURA)
