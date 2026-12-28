"""REGISTRO HISTÓRICO de celdas de Claude Science — 2_auditoria_optimizacion

Auditoría del pipeline y optimización de hiperparámetros (25-dic-2026).
Celda 19: auditoría (solapes, chequeo univariante, etiquetas barajadas,
validación adversaria, cuantificación de la fuga de raras).
Celda 20: búsqueda aleatoria de hiperparámetros (LR, RF, HGB) -- se ejecutó
  con los datos ANTIGUOS (agrupación de raras con todo el dataset).
Celda 22: comparación original frente a optimizada en 25 folds con el pipeline
  YA CORREGIDO (sin fuga de raras): es la comparación válida.
Celda 23: corrige una etiqueta mal puesta en las tablas de búsqueda de LR y RF.

Qué es este fichero
-------------------
Copia LITERAL (sin modificar la lógica) de las celdas 19–23 del registro de
Claude Science (notebook.ipynb de la sesión de cómputo), en el orden en que se
ejecutaron. Las rutas absolutas (/home/claude/..., /mnt/user-data/...,
$CS_WORKDIR/.cache) son las de aquella máquina, y las celdas dependen de
variables creadas por celdas anteriores del mismo kernel, así que este fichero
NO se puede ejecutar de principio a fin tal cual: es un registro para leer,
auditar y, si hace falta, adaptar.

ESTADO DE REPRODUCIBILIDAD: código RECUPERADO. Ver docs/REGISTRO_EXPERIMENTOS.md.
"""

# ============================================================================
# Celda 19 · 10:21 · 19 s
# Pipeline audit: overlaps, univariate feature check, label permutation, adversarial validation, rare-category leakage …
# ============================================================================
import os
exec(open(os.path.join(os.environ["CS_WORKDIR"], ".cache", "setup_modelado.py")).read())
from sklearn.metrics import roc_auc_score, average_precision_score
from diabetes_readmision.cleaning import COLUMNAS_CATEGORICAS_PARA_AGRUPAR_RARAS
t0 = time.time()
print("1) Identificadores únicos:", limpio.encounter_id.is_unique, "| pacientes train∩test:", len(set(train.patient_nbr) & set(test.patient_nbr)))
sol = max(len(set(train.patient_nbr.iloc[tr]) & set(train.patient_nbr.iloc[va])) for _, _, tr, va in folds)
cobertura = all(sorted(np.concatenate([va for s2, _, _, va in folds if s2 == s])) == list(range(len(train))) for s in range(5))
print("   máx. pacientes compartidos train/val en un fold:", sol, "| cada fila valida 1 vez por semilla:", cobertura)
# 2) Variables sospechosas de fuga: AUC univariante de cada variable en el train
aucs = {}
for c in V.TODAS:
    x = train[c]
    if pd.api.types.is_numeric_dtype(x):
        a = roc_auc_score(y, x); aucs[c] = max(a, 1 - a)
    else:
        tasa = train.groupby(c)[V.TARGET].mean(); a = roc_auc_score(y, x.map(tasa)); aucs[c] = a
au = pd.Series(aucs).sort_values(ascending=False)
print("2) AUC univariante (en train, optimista para categóricas) — top 6:", au.head(6).round(3).to_dict(), "| máximo:", round(au.max(), 3))
# 3) Permutación de etiquetas en todo el pipeline (LR y HGB, fold 0): debe dar PR-AUC ≈ tasa base
s, k, tr, va = folds[0]
rng = np.random.default_rng(5)
for tipo in ["LR", "HGB"]:
    yb = rng.permutation(y[tr])
    p = mk_pipe(tipo, COMPACTO).fit(train[COMPACTO].iloc[tr], yb).predict_proba(train[COMPACTO].iloc[va])[:, 1]
    print(f"3) {tipo} con etiquetas barajadas: PR-AUC {average_precision_score(y[va], p):.4f} (tasa base {y[va].mean():.4f}), ROC-AUC {roc_auc_score(y[va], p):.4f}")
# 4) Validación adversarial: ¿se distingue el train del test? (AUC ≈ 0,5 = misma distribución)
adv = pd.concat([train[COMPACTO], test[COMPACTO]], ignore_index=True); ya = np.r_[np.zeros(len(train)), np.ones(len(test))]
ga = pd.concat([train.patient_nbr, test.patient_nbr], ignore_index=True)
from sklearn.model_selection import StratifiedGroupKFold
pa = np.zeros(len(adv))
for itr, iva in StratifiedGroupKFold(3, shuffle=True, random_state=0).split(adv, ya, groups=ga):
    pa[iva] = mk_pipe("HGB", COMPACTO).fit(adv.iloc[itr], ya[itr]).predict_proba(adv.iloc[iva])[:, 1]
print(f"4) Validación adversarial train vs test: ROC-AUC {roc_auc_score(ya, pa):.4f}")
# 5) Tamaño de la fuga conocida: categorías raras decididas con todo el dataset vs solo con train
raw = pd.read_csv(f"{UP}/raw/diabetic_data.csv")
from diabetes_readmision.cleaning import convertir_marcadores_missing_a_nan, traducir_codigos_administrativos
r2 = traducir_codigos_administrativos(convertir_marcadores_missing_a_nan(raw), cargar_mapas_ids(f"{UP}/raw/IDS_mapping.csv"))
r2 = r2[r2.encounter_id.isin(limpio.encounter_id)]
r2_tr = r2[r2.encounter_id.isin(train.encounter_id)]
dif = {}
for c in COLUMNAS_CATEGORICAS_PARA_AGRUPAR_RARAS:
    f_all = r2[c].value_counts(normalize=True); f_tr = r2_tr[c].value_counts(normalize=True)
    raras_all = set(f_all[f_all < 0.01].index); raras_tr = set(f_tr[f_tr < 0.01].index)
    if raras_all != raras_tr: dif[c] = {"solo_con_todo": sorted(map(str, raras_all - raras_tr)), "solo_con_train": sorted(map(str, raras_tr - raras_all))}
print("5) Categorías que cambiarían de 'rara' a 'no rara' (o al revés) si el 1 % se calculase solo con train:", dif if dif else "ninguna")
# 6) Early stopping del HGB: su validación interna es aleatoria por fila (no por paciente)
m = mk_pipe("HGB", COMPACTO).fit(train[COMPACTO].iloc[tr], y[tr]).named_steps["m"]
print("6) HGB: iteraciones elegidas por early stopping:", m.n_iter_, "| validation_fraction", m.validation_fraction)
print("tiempo", round(time.time() - t0), "s")


# ============================================================================
# Celda 20 · 10:22 · 40 min
# Randomized hyperparameter search (grouped 3-fold CV) for LR, RF and HGB on the compact set, then 25-fold re-evaluation
# ============================================================================
if "train" not in globals(): exec(open(os.path.join(os.environ["CS_WORKDIR"], ".cache", "setup_modelado.py")).read())
import warnings; warnings.filterwarnings("ignore", category=FutureWarning)
from scipy.stats import loguniform, randint, uniform
from sklearn.model_selection import RandomizedSearchCV, StratifiedGroupKFold
from sklearn.ensemble import RandomForestClassifier
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OrdinalEncoder
t0 = time.time()
X = train[COMPACTO]; g = train[V.GRUPO]
cv_busqueda = StratifiedGroupKFold(3, shuffle=True, random_state=123)   # distinta de los 25 folds de evaluación
edad, asim, num, cat = V.tipos(COMPACTO)
pre_ord = ColumnTransformer([("edad", OrdinalEncoder(categories=[V.ORDEN_EDAD]), edad), ("rest", "passthrough", asim + num),
                             ("cat", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=np.nan, encoded_missing_value=np.nan), cat)],
                            verbose_feature_names_out=False)
mask_cat = [False] * (len(edad) + len(asim) + len(num)) + [True] * len(cat)
busquedas = {
    "HGB": (Pipeline([("pre", M.preprocesador(COMPACTO, lineal=False)), ("m", HistGradientBoostingClassifier(early_stopping=False, random_state=0))]),
            [{"pre": [M.preprocesador(COMPACTO, lineal=False)], "m__categorical_features": ["from_dtype"]},
             {"pre": [pre_ord], "m__categorical_features": [mask_cat]}], 30,
            {"m__learning_rate": loguniform(0.02, 0.2), "m__max_iter": randint(100, 700), "m__max_leaf_nodes": randint(8, 64),
             "m__min_samples_leaf": randint(20, 500), "m__l2_regularization": loguniform(1e-3, 10), "m__max_features": uniform(0.3, 0.7)}),
    "RF": (Pipeline([("pre", M.preprocesador(COMPACTO, lineal=False)), ("m", RandomForestClassifier(n_estimators=300, n_jobs=2, random_state=0))]),
           None, 15,
           {"m__max_features": ["sqrt", 0.1, 0.2, 0.3, 0.5], "m__min_samples_leaf": randint(5, 200), "m__max_depth": [None, 10, 20, 30],
            "m__max_samples": uniform(0.3, 0.6), "m__class_weight": [None, "balanced_subsample"]}),
    "LR": (Pipeline([("pre", M.preprocesador(COMPACTO, lineal=True)), ("m", LogisticRegression(solver="saga", max_iter=3000))]),
           None, 12, {"m__C": loguniform(1e-3, 10), "m__l1_ratio": [0.0, 0.25, 0.5, 0.75, 1.0]}),
}
mejores = {}
for nombre, (pipe, variantes, n_iter, dist) in busquedas.items():
    if variantes:
        dists = [{**dist, **v} for v in variantes]
    else:
        dists = dist
    rs = RandomizedSearchCV(pipe, dists, n_iter=n_iter, scoring="average_precision", cv=cv_busqueda, random_state=0, n_jobs=1, refit=False)
    rs.fit(X, y, groups=g)
    cvr = pd.DataFrame(rs.cv_results_)
    keep = [c for c in cvr.columns if c.startswith("param_m__")] + ["mean_test_score", "std_test_score", "mean_fit_time"]
    cvr["codificacion"] = ["one-hot" if str(p) == "from_dtype" else "nativa" for p in cvr.get("param_m__categorical_features", ["one-hot"] * len(cvr))]
    cvr[keep + ["codificacion"]].sort_values("mean_test_score", ascending=False).to_csv(f"busqueda_hiperparametros_{nombre}.csv", index=False)
    mejores[nombre] = (rs.best_params_, rs.best_score_)
    print(f"{nombre}: mejor PR-AUC en la búsqueda {rs.best_score_:.4f} | {round(time.time()-t0)} s")
    print("   ", {k: (v if not hasattr(v, 'transform') else 'pre_ordinal' if v is pre_ord else 'pre_onehot') for k, v in rs.best_params_.items() if k != 'pre'},
          "| codificación:", "nativa" if rs.best_params_.get("m__categorical_features") is mask_cat else "one-hot")
pickle.dump({k: ({p: (v if p != "pre" else ("ordinal" if v is pre_ord else "onehot")) for p, v in bp.items()}, sc) for k, (bp, sc) in mejores.items()},
            open(os.path.join(CACHE, "mejores_hiperparametros.pkl"), "wb"))
# ---- reevaluación en los 25 folds: configuración optimizada frente a la actual ----
def construir(nombre, optimizado):
    if not optimizado:
        if nombre == "HGB": return mk_pipe("HGB", COMPACTO)
        if nombre == "LR": return mk_pipe("LR", COMPACTO)
        return Pipeline([("pre", M.preprocesador(COMPACTO, lineal=False)), ("m", RandomForestClassifier(n_estimators=300, min_samples_leaf=20, max_features="sqrt", n_jobs=2, random_state=0))])
    base = busquedas[nombre][0]
    from sklearn.base import clone
    p = clone(base); p.set_params(**mejores[nombre][0]); return p
res = []
for nombre in ["LR", "RF", "HGB"]:
    for optim in ([False, True] if nombre == "RF" else [True]):
        for s, k, tr, va in folds:
            m = construir(nombre, optim).fit(X.iloc[tr], y[tr])
            pv = m.predict_proba(X.iloc[va])[:, 1]; pt = m.predict_proba(X.iloc[tr])[:, 1]
            res.append({"modelo": nombre, "config": "optimizada" if optim else "actual", "semilla": s, "fold": k,
                        **M.metricas_ranking(y[va], pv), "pr_auc_train": M.metricas_ranking(y[tr], pt)["pr_auc"],
                        "brier": M.brier(y[va], pv), **M.recall_a_capacidad(y[va], pv, 0.20)})
        print(nombre, "reevaluado", round(time.time()-t0), "s")
res = pd.DataFrame(res)
prev = pd.read_csv("cv_compacto_hgb_lr.csv").assign(config="actual").replace({"modelo": {"HGB compacto": "HGB", "LR compacto": "LR"}})
todo = pd.concat([prev, res], ignore_index=True); todo.to_csv("cv_optimizacion_25folds.csv", index=False)
print(todo.groupby(["modelo", "config"])[["pr_auc", "pr_auc_train", "roc_auc", "brier", "recall_cap"]].agg(["mean", "std"]).round(4).to_string())
for nombre in ["LR", "RF", "HGB"]:
    a = todo[(todo.modelo == nombre) & (todo.config == "optimizada")].set_index(["semilla", "fold"]).pr_auc
    b = todo[(todo.modelo == nombre) & (todo.config == "actual")].set_index(["semilla", "fold"]).pr_auc
    d = a - b
    print(f"{nombre} optimizada − actual: {d.mean():+.4f} (desv {d.std():.4f}); mejora en {int((d > 0).sum())}/25 folds")


# ============================================================================
# Celda 21 · 10:27 · 1.5 s
# Check whether l1_ratio takes effect in LogisticRegression (sklearn 1.9) without penalty
# ============================================================================
import warnings, numpy as np, sklearn
from sklearn.linear_model import LogisticRegression
from sklearn.datasets import make_classification
X, y = make_classification(2000, 40, n_informative=5, random_state=0)
print("sklearn", sklearn.__version__, "| penalty por defecto:", LogisticRegression().get_params().get("penalty"))
for l1 in [0.0, 1.0]:
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        m = LogisticRegression(solver="saga", C=0.05, l1_ratio=l1, max_iter=5000).fit(X, y)
    print(f"l1_ratio={l1}: coeficientes a cero {int((np.abs(m.coef_) < 1e-8).sum())}/40 | avisos: {[str(x.message)[:90] for x in w]}")


# ============================================================================
# Celda 22 · 11:02 · 18 min
# Leak-free final comparison of original vs tuned LR, RF, HGB on 25 folds: performance, stability, overfitting, calibra…
# ============================================================================
import os, sys, time, pickle, importlib, warnings
import numpy as np, pandas as pd
warnings.filterwarnings("ignore", category=FutureWarning)
REPO = "/home/claude/proyecto_ml_diabetes_readmision"
if f"{REPO}/src" not in sys.path: sys.path.insert(0, f"{REPO}/src")
import diabetes_readmision.cleaning as Cl, diabetes_readmision.variables as V, diabetes_readmision.modeling as M
for mod in (Cl, V, M): importlib.reload(mod)
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.metrics import auc, precision_recall_curve
CACHE = os.path.join(os.environ["CS_WORKDIR"], ".cache"); UP = "/mnt/user-data/uploads/diabetes-readmision/data"
t0 = time.time()
# ---- datos SIN agrupación de raras por frecuencia (se hace dentro de cada fold) ----
dlf = M.cargar_dataset_modelado(f"{UP}/raw/diabetic_data.csv", f"{UP}/raw/IDS_mapping.csv")
pac = M.separar_test(dlf)
assert np.array_equal(pac, np.sort(pd.read_csv(f"{REPO}/splits/test_patient_nbr.csv").patient_nbr.to_numpy())), "el test ha cambiado"
tr_lf, te_lf = M.dividir(dlf, pac)
folds = pickle.load(open(os.path.join(CACHE, "folds_5x5.pkl"), "rb"))
assert len(tr_lf) == sum(len(va) for s, _, _, va in folds if s == 0)
COMPACTO = [c for c in V.TODAS if c not in V.BLOQUES["farmacos"]]
X = tr_lf[COMPACTO]; y = tr_lf[V.TARGET].to_numpy()
print("categorías de medical_specialty en el dataset de modelado:", tr_lf.medical_specialty.nunique(), "(antes, agrupadas: 11)")
best = pickle.load(open(os.path.join(CACHE, "mejores_hiperparametros.pkl"), "rb"))
print("mejores hiperparámetros:", {k: v[0] for k, v in best.items()})
def strip(params): return {k.replace("m__", ""): v for k, v in params.items() if k.startswith("m__") and k != "m__categorical_features"}
def config(modelo, tipo):
    if modelo == "LR":
        if tipo == "original": return Pipeline([("pre", M.preprocesador(COMPACTO, True)), ("m", LogisticRegression(C=1.0, max_iter=3000))])
        return Pipeline([("pre", M.preprocesador(COMPACTO, True)), ("m", LogisticRegression(solver="saga", max_iter=3000, **strip(best["LR"][0])))])
    if modelo == "RF":
        if tipo == "original": return Pipeline([("pre", M.preprocesador(COMPACTO, False)), ("m", RandomForestClassifier(n_estimators=300, min_samples_leaf=20, max_features="sqrt", n_jobs=2, random_state=0))])
        return Pipeline([("pre", M.preprocesador(COMPACTO, False)), ("m", RandomForestClassifier(n_estimators=300, n_jobs=2, random_state=0, **strip(best["RF"][0])))])
    if tipo == "original":
        return Pipeline([("pre", M.preprocesador(COMPACTO, False)), ("m", HistGradientBoostingClassifier(learning_rate=0.05, max_leaf_nodes=31, min_samples_leaf=100, l2_regularization=1.0, max_iter=400, early_stopping=True, random_state=0))])
    p = best["HGB"][0]
    if p.get("pre") == "ordinal":
        pre, mask = M.preprocesador_ordinal(COMPACTO)
        return Pipeline([("pre", pre), ("m", HistGradientBoostingClassifier(early_stopping=False, random_state=0, categorical_features=mask, **strip(p)))])
    return Pipeline([("pre", M.preprocesador(COMPACTO, False)), ("m", HistGradientBoostingClassifier(early_stopping=False, random_state=0, **strip(p)))])
def calibracion(y_, p_):
    lo = np.log(np.clip(p_, 1e-6, 1 - 1e-6) / (1 - np.clip(p_, 1e-6, 1 - 1e-6)))
    pendiente = LogisticRegression(C=1e6, max_iter=1000).fit(lo.reshape(-1, 1), y_).coef_[0, 0]
    bins = pd.qcut(p_, 10, labels=False, duplicates="drop")
    ece = sum((bins == b).mean() * abs(y_[bins == b].mean() - p_[bins == b].mean()) for b in np.unique(bins))
    return {"pendiente_cal": pendiente, "media_p_menos_tasa": p_.mean() - y_.mean(), "ece": ece}
res = []
for modelo in ["LR", "RF", "HGB"]:
    for tipo in ["original", "optimizada"]:
        for s, k, tr, va in folds:
            m = config(modelo, tipo)
            a = time.perf_counter(); m.fit(X.iloc[tr], y[tr]); t_fit = time.perf_counter() - a
            a = time.perf_counter(); pv = m.predict_proba(X.iloc[va])[:, 1]; t_pred = time.perf_counter() - a
            pt = m.predict_proba(X.iloc[tr])[:, 1]
            pr, rc, _ = precision_recall_curve(y[va], pv)
            res.append({"modelo": modelo, "config": tipo, "semilla": s, "fold": k, **M.metricas_ranking(y[va], pv),
                        "pr_auc_trapecio": auc(rc, pr), "pr_auc_train": M.metricas_ranking(y[tr], pt)["pr_auc"],
                        "brier": M.brier(y[va], pv), **calibracion(y[va], pv), **M.recall_a_capacidad(y[va], pv, 0.20),
                        "t_fit_s": t_fit, "t_pred_s": t_pred})
        print(modelo, tipo, "listo", round(time.time() - t0), "s")
res = pd.DataFrame(res); res["brecha_train_val"] = res.pr_auc_train - res.pr_auc
res.to_csv("comparacion_original_vs_optimizada.csv", index=False)
cols = ["pr_auc", "pr_auc_trapecio", "roc_auc", "recall_cap", "precision_cap", "pr_auc_train", "brecha_train_val", "brier", "pendiente_cal", "media_p_menos_tasa", "ece", "t_fit_s", "t_pred_s"]
resumen = res.groupby(["modelo", "config"])[cols].agg(["mean", "std"])
resumen.round(4).to_csv("comparacion_resumen.csv")
print(resumen.round(4).T.to_string())
print("\npeor fold (PR-AUC mínima) por configuración:", res.groupby(["modelo", "config"]).pr_auc.min().round(4).to_dict())
for modelo in ["LR", "RF", "HGB"]:
    a = res[(res.modelo == modelo) & (res.config == "optimizada")].set_index(["semilla", "fold"]).pr_auc
    b = res[(res.modelo == modelo) & (res.config == "original")].set_index(["semilla", "fold"]).pr_auc
    d = a - b
    print(f"{modelo}: optimizada − original PR-AUC {d.mean():+.4f} (desv {d.std():.4f}, mín {d.min():+.4f}, máx {d.max():+.4f}); mejora en {int((d > 0).sum())}/25")
# efecto de quitar la fuga de raras (configuración original, mismos folds)
old = pd.read_csv("cv_compacto_hgb_lr.csv").replace({"modelo": {"HGB compacto": "HGB", "LR compacto": "LR"}})
for modelo in ["LR", "HGB"]:
    d = res[(res.modelo == modelo) & (res.config == "original")].set_index(["semilla", "fold"]).pr_auc - old[old.modelo == modelo].set_index(["semilla", "fold"]).pr_auc
    print(f"{modelo} original, sin fuga − con fuga: {d.mean():+.4f} (desv {d.std():.4f})")
# optimismo de la búsqueda: mejor puntuación en la búsqueda (3 folds) frente a los 25 folds
for modelo in ["LR", "RF", "HGB"]:
    print(f"{modelo}: PR-AUC en la búsqueda {best[modelo][1]:.4f} | en los 25 folds {res[(res.modelo == modelo) & (res.config == 'optimizada')].pr_auc.mean():.4f}")
print("tiempo total", round(time.time() - t0), "s")


# ============================================================================
# Celda 23 · 11:22 · 0.0 s
# Fix mislabeled encoding column in LR and RF search tables
# ============================================================================
for n in ["LR", "RF"]:
    f = f"busqueda_hiperparametros_{n}.csv"
    d = pd.read_csv(f).drop(columns=["codificacion"]); d["codificacion"] = "one-hot (única opción)"; d.to_csv(f, index=False)
    print(n, d.shape, d.codificacion.unique())
h = pd.read_csv("busqueda_hiperparametros_HGB.csv"); print("HGB codificaciones probadas:", h.codificacion.value_counts().to_dict())
print(h.groupby("codificacion").mean_test_score.agg(["max", "mean"]).round(4).to_string())


