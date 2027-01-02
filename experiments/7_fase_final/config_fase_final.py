"""PRE-REGISTRO de la fase final (E1-E4), fijado ANTES de ejecutar nada.

Protocolo completo: docs/protocolo_fase_final.md (aprobado el 2-ene-2027).
Este fichero reúne TODO lo que decide algo en la fase final. No se modifica
después de ver resultados; si hubiera que cambiarlo, se documenta el cambio,
el motivo y ambos resultados en docs/REGISTRO_EXPERIMENTOS.md.
"""
from diabetes_readmision import configuraciones as CF
from diabetes_readmision import variables as V

# ---------------------------------------------------------------------------
# Papel de cada modelo (ver protocolo, "Papel de cada modelo")
# ---------------------------------------------------------------------------
MODELOS = {
    "CatBoost": "candidato predictivo principal (nº de iteraciones según E1)",
    "EBM_i3": "referencia interpretable por construcción",
    "HGB": "comparador predictivo",
    "LR": "referencia estadística sencilla",
}
REGLAS = {
    "trivial": "regla trivial (tasa base)",
    "number_inpatient": "regla: number_inpatient",
    "lace": "regla tipo LACE adaptada",
}

# Hiperparámetros FIJOS (los mismos en todos los escenarios; no se vuelven a buscar)
CATBOOST = dict(CF.CATBOOST_OPTIMIZADO)          # 922 iteraciones; E1 solo decide `iterations`
EBM_I3 = dict(CF.EBM_COMUN, interactions=3)      # + EBM_FIJOS dentro de modelos.ebm
HGB = dict(CF.HGB_OPTIMIZADO)
LR = dict(CF.LR_ORIGINAL)
N_JOBS = 2                                       # igual que en las ejecuciones originales

# ---------------------------------------------------------------------------
# E1. Iteraciones de CatBoost
# ---------------------------------------------------------------------------
ITERACIONES_REFERENCIA = 922
PUNTOS_CONTROL = list(range(50, 901, 50)) + [922]      # 19 puntos
MARGEN_AP = 0.002                                      # criterio práctico, no prueba de equivalencia
# Regla: el MENOR k de PUNTOS_CONTROL con AP_val_media(k) >= AP_val_media(922) - MARGEN_AP.
# Comprobación posterior (antes de los demás escenarios de E2): CatBoost reentrenado
# con k iteraciones. Si sus predicciones no coinciden con las del truncado
# (TOLERANCIA_PREDICCIONES), debe cumplir él mismo el margen; si no, se mantienen
# 922 iteraciones, sin abrir otra búsqueda.
TOLERANCIA_PREDICCIONES = 1e-12

# ---------------------------------------------------------------------------
# E2. Escenarios de información (hiperparámetros fijos, mismos folds)
# ---------------------------------------------------------------------------
ESCENARIOS = V.ESCENARIOS                              # al_alta 24, sin_historial 20, al_ingreso 11
REGLAS_POR_ESCENARIO = {
    "al_alta": ["trivial", "number_inpatient", "lace"],
    "sin_historial": ["trivial"],                      # number_inpatient ES historial
    "al_ingreso": ["trivial", "number_inpatient"],     # LACE usa estancia y diagnósticos
}
# Las reglas dan PUNTUACIONES, no probabilidades: solo métricas de ordenación
# (AP, ROC-AUC, recall y precisión al 20 %). Sin Brier ni calibración.

# Reproducción de resultados guardados (escenario al alta), diferencia máxima por fold
TOLERANCIA_REPRODUCCION = 1e-10
METRICAS_REPRODUCCION = ["pr_auc", "roc_auc", "pr_auc_train", "recall_cap", "precision_cap",
                         "brier", "pendiente_cal", "ece"]
REFERENCIAS = {   # modelo -> (fichero, filtro) con los resultados guardados a reproducir
    "CatBoost": ("results/4_ebm_catboost/mc_cv_25folds.csv", {"modelo": "CatBoost"}),
    "EBM_i3": ("results/4_ebm_catboost/mc_cv_25folds.csv", {"modelo": "EBM_i3"}),
    "HGB": ("results/3_caracteristicas/fe_cv_25folds.csv", {"modelo": "HGB", "conjunto": "compacto"}),
    "LR": ("results/3_caracteristicas/fe_cv_25folds.csv", {"modelo": "LR", "conjunto": "compacto"}),
}

# ---------------------------------------------------------------------------
# Métricas comunes
# ---------------------------------------------------------------------------
CAPACIDAD = 0.20            # escenario HIPOTÉTICO de capacidad, no un requisito
SEMILLA_DESEMPATE = 0       # desempate aleatorio fijo en el 20 % de mayor riesgo
# Unidad clínica derivada: reingresos captados por 1.000 encuentros = recall_cap × tasa × 1.000

# Umbral F2 (análisis secundario). Regla determinista:
#  - se calcula con las predicciones OOF de DESARROLLO del escenario al alta de
#    cada modelo, con las 5 repeticiones juntas (modeling.umbral_max_fbeta);
#  - candidatos = los valores distintos de probabilidad; se marca si p >= umbral;
#  - empate exacto en F2 entre varios umbrales -> el MENOR (marca más encuentros,
#    prioriza el recall); es el primer máximo de precision_recall_curve;
#  - se informa también el % de encuentros marcados.
BETA_F = 2.0

# ---------------------------------------------------------------------------
# E3. Explicabilidad (criterios DIAGNÓSTICOS ORIENTATIVOS, no pruebas de fiabilidad)
# ---------------------------------------------------------------------------
N_ENCUENTROS_LOCALES = 1000
N_ENCUENTROS_INTERACCIONES = 500
FOLD_DIAGNOSTICO = (0, 0)          # (semilla, fold) para fidelidad, cordura y acuerdo local
SEMILLA_MUESTRA = 0
ALERTA_COCIENTE_CORDURA = 0.2      # importancia con etiquetas barajadas / con reales
ALERTA_ESTABILIDAD_GLOBAL = 0.8    # Spearman medio entre folds
TOLERANCIA_RECONSTRUCCION = 1e-6   # suma de atribuciones + término base = log-odds predicho

# ---------------------------------------------------------------------------
# Modelos finales y E4 (test)
# ---------------------------------------------------------------------------
SEMILLA_MODELO_FINAL = 0
ESCENARIO_TEST = "al_alta"
B_BOOTSTRAP = 2000                 # remuestreos de PACIENTES con reemplazo
SEMILLA_BOOTSTRAP = 2027
NIVEL_INTERVALO = 0.95             # intervalos de percentiles
COMPARACIONES_PRINCIPALES = [("CatBoost", "EBM_i3"), ("CatBoost", "HGB")]
COMPARACIONES_SECUNDARIAS = [("CatBoost", "LR"), ("CatBoost", "number_inpatient"),
                             ("EBM_i3", "number_inpatient"), ("HGB", "number_inpatient"),
                             ("LR", "number_inpatient")]
# Un intervalo que incluye 0 indica incertidumbre sobre la diferencia, NO equivalencia.

# ---------------------------------------------------------------------------
# Artefactos pesados (no se versionan en Git; sí sus huellas)
# ---------------------------------------------------------------------------
# results/7_fase_final/oof/*.csv.gz        -> huellas en results/7_fase_final/oof_huellas_sha256.txt
# results/7_fase_final/cache/              -> predicciones de E1 por punto de control (intermedias)
# results/7_fase_final/modelos_finales/    -> huellas en results/7_fase_final/modelos_huellas_sha256.txt
# Copia persistente: adjuntos de una release de GitHub del repositorio (o, si no es
# posible, entrega al autor); se comprueban siempre con sus huellas SHA-256.
