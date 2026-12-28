"""REGISTRO HISTÓRICO de celdas de Claude Science — 1_modelos_base

Fases 1-2 (22-dic-2026): protocolo, baselines, regresión logística con y sin
class_weight, conjuntos de variables, umbral F2, Random Forest, HistGradientBoosting
y experimentos por bloques clínicos.

VERSIÓN DEL PIPELINE: ANTERIOR a dos correcciones del 25-dic:
  (1) la agrupación de categorías raras se hacía con TODO el dataset antes de
      separar (fuga leve de frecuencias; efecto medido: -0,0001 de AP);
  (2) recall_a_capacidad rompía los empates por el orden de las filas (afecta
      sobre todo a los baselines con muchos empates, p. ej. number_inpatient).
  Además, el HGB usaba early stopping con una validación interna aleatoria por filas.
Estos resultados NO son equivalentes a los del pipeline actual.

Qué es este fichero
-------------------
Copia LITERAL (sin modificar la lógica) de las celdas 1–12 del registro de
Claude Science (notebook.ipynb de la sesión de cómputo), en el orden en que se
ejecutaron. Las rutas absolutas (/home/claude/..., /mnt/user-data/...,
$CS_WORKDIR/.cache) son las de aquella máquina, y las celdas dependen de
variables creadas por celdas anteriores del mismo kernel, así que este fichero
NO se puede ejecutar de principio a fin tal cual: es un registro para leer,
auditar y, si hace falta, adaptar.

ESTADO DE REPRODUCIBILIDAD: código RECUPERADO. Ver docs/REGISTRO_EXPERIMENTOS.md.
"""

# ============================================================================
# Celda 1 · 16:59 · 4.2 s
# Check environment, repo import and reproduce the clean dataset from raw
# ============================================================================
import sys, os, hashlib, platform
import numpy as np, pandas as pd, sklearn
print(platform.python_version(), "numpy", np.__version__, "pandas", pd.__version__, "sklearn", sklearn.__version__)
print("cwd", os.getcwd())
REPO = "/home/claude/proyecto_ml_diabetes_readmision"
print("repo visible:", os.path.isdir(REPO))
sys.path.insert(0, f"{REPO}/src")
from diabetes_readmision.cleaning import cargar_mapas_ids, limpiar_dataset
UP = "/mnt/user-data/uploads/diabetes-readmision/data"
raw = pd.read_csv(f"{UP}/raw/diabetic_data.csv")
mapas = cargar_mapas_ids(f"{UP}/raw/IDS_mapping.csv")
limpio = limpiar_dataset(raw, mapas)
suyo = pd.read_csv(f"{UP}/processed/diabetic_data_limpio.csv")
print("regenerado", limpio.shape, "| el de Gonzalo", suyo.shape)
a = limpio.sort_values("encounter_id").reset_index(drop=True)
b = suyo.sort_values("encounter_id").reset_index(drop=True)[a.columns] if set(a.columns)==set(suyo.columns) else None
print("mismas columnas:", b is not None)
if b is not None:
    a2 = a.astype(str); b2 = b.astype(str).replace("nan", "nan")
    dif = (a2 != b2).sum()
    print("celdas distintas por columna (solo >0):", dif[dif>0].to_dict())
print("target %:", round(limpio.target_readm_30d.mean()*100, 2), "| pacientes:", limpio.patient_nbr.nunique())


# ============================================================================
# Celda 2 · 17:03 · 0.2 s
# Inspect clean dataset columns, types and cardinalities
# ============================================================================
df = limpio.copy()
info = pd.DataFrame({"dtype": df.dtypes.astype(str), "n_unique": df.nunique(), "nulos": df.isna().sum()})
pd.set_option("display.width", 200, "display.max_rows", 100)
print(info.to_string())
for c in ["age", "medical_specialty", "payer_code", "admission_source_id", "discharge_disposition_id", "race", "A1Cresult", "insulin"]:
    print(c, df[c].value_counts().head(12).to_dict())


# ============================================================================
# Celda 3 · 17:05 · 35 s
# Phase 1: test split by patient, check leakage, baselines on CV folds
# ============================================================================
import importlib, time
import diabetes_readmision.variables as V, diabetes_readmision.modeling as M
importlib.reload(V); importlib.reload(M)

df = limpio.copy()
pac_test = M.separar_test(df)
train, test = M.dividir(df, pac_test)
pd.DataFrame({"patient_nbr": pac_test}).to_csv("test_patient_nbr.csv", index=False)
print(f"train: {len(train)} encuentros, {train.patient_nbr.nunique()} pacientes, target {train[V.TARGET].mean():.4f}")
print(f"test : {len(test)} encuentros, {test.patient_nbr.nunique()} pacientes, target {test[V.TARGET].mean():.4f}")
print("pacientes compartidos train/test:", len(set(train.patient_nbr) & set(test.patient_nbr)))

folds = list(M.folds_cv(train))
# comprobaciones de los folds
filas = []
for s, k, tr, va in folds:
    solap = len(set(train.patient_nbr.iloc[tr]) & set(train.patient_nbr.iloc[va]))
    filas.append({"semilla": s, "fold": k, "n_val": len(va), "pct_pos_val": train[V.TARGET].iloc[va].mean(), "pacientes_solapados": solap})
chk = pd.DataFrame(filas)
print("folds:", len(folds), "| max pacientes solapados:", chk.pacientes_solapados.max(),
      "| % positivos en validación: min", round(chk.pct_pos_val.min()*100,2), "max", round(chk.pct_pos_val.max()*100,2))

# Baselines (sin entrenamiento: puntuaciones fijas, evaluadas en cada fold de validación)
y = train[V.TARGET].to_numpy()
punt = {
    "trivial (tasa base)": np.zeros(len(train)),
    "regla: number_inpatient": train["number_inpatient"].to_numpy() + 1e-6*train["number_emergency"].to_numpy(),
    "regla tipo LACE adaptada": M.puntuacion_lace_adaptada(train).astype(float),
}
res_base = []
for s, k, tr, va in folds:
    for nombre, p in punt.items():
        r = {"modelo": nombre, "semilla": s, "fold": k, **M.metricas_ranking(y[va], p[va]), **M.recall_a_capacidad(y[va], p[va], 0.20)}
        res_base.append(r)
res_base = pd.DataFrame(res_base)
print(res_base.groupby("modelo")[["pr_auc", "roc_auc", "recall_cap", "precision_cap"]].agg(["mean", "std"]).round(4).to_string())


# ============================================================================
# Celda 4 · 21:46 · failed after 1.6 s
# Logistic regression with and without class_weight, 5x5 grouped CV, PR-AUC
# ============================================================================
from sklearn.linear_model import LogisticRegression
import warnings, os
os.makedirs(os.path.join(os.environ.get("CS_WORKDIR", "/tmp"), ".cache"), exist_ok=True)
X = train[V.TODAS]
def pipe_lr(cw, C=1.0, cols=V.TODAS):
    return Pipeline([("pre", M.preprocesador(cols, lineal=True)),
                     ("lr", LogisticRegression(C=C, class_weight=cw, max_iter=3000))])
from sklearn.pipeline import Pipeline
res_lr, oof = [], {}
t0 = time.time()
for cw in [None, "balanced"]:
    nombre = "LR sin class_weight" if cw is None else "LR con class_weight"
    for s, k, tr, va in folds:
        m = pipe_lr(cw).fit(X.iloc[tr], y[tr])
        p_va = m.predict_proba(X.iloc[va])[:, 1]
        p_tr = m.predict_proba(X.iloc[tr])[:, 1]
        oof[(nombre, s, k)] = p_va
        res_lr.append({"modelo": nombre, "semilla": s, "fold": k,
                       **M.metricas_ranking(y[va], p_va),
                       "pr_auc_train": M.metricas_ranking(y[tr], p_tr)["pr_auc"],
                       "brier": M.brier(y[va], p_va), "media_p": p_va.mean(),
                       **M.recall_a_capacidad(y[va], p_va, 0.20)})
    print(nombre, "listo", round(time.time() - t0), "s")
res_lr = pd.DataFrame(res_lr)
n_feat = len(m.named_steps["pre"].get_feature_names_out())
print("nº de columnas tras el preprocesado:", n_feat)
print(res_lr.groupby("modelo")[["pr_auc", "pr_auc_train", "roc_auc", "brier", "media_p", "recall_cap", "precision_cap"]].agg(["mean", "std"]).round(4).T.to_string())
# comparación pareada fold a fold
a = res_lr[res_lr.modelo == "LR con class_weight"].set_index(["semilla", "fold"]).pr_auc
b = res_lr[res_lr.modelo == "LR sin class_weight"].set_index(["semilla", "fold"]).pr_auc
d = (a - b)
print(f"\nPR-AUC (con − sin): media {d.mean():+.4f}, desv {d.std():.4f}, min {d.min():+.4f}, max {d.max():+.4f}; gana 'con' en {int((d>0).sum())}/25 folds")
from scipy.stats import wilcoxon
print("Wilcoxon pareado (25 folds, no independientes):", wilcoxon(a, b))
pd.to_pickle(oof, os.path.join(os.environ["CS_WORKDIR"], ".cache", "oof_lr_classweight.pkl"))
res_all = pd.concat([res_base, res_lr], ignore_index=True)
res_all.to_csv("cv_fase1_baselines_y_lr.csv", index=False)


# ============================================================================
# Celda 5 · 21:46 · 34 s
# Rebuild setup (data, split, cached folds, baselines) after kernel restart
# ============================================================================
import sys, os, time, importlib, pickle
import numpy as np, pandas as pd
REPO = "/home/claude/proyecto_ml_diabetes_readmision"
sys.path.insert(0, f"{REPO}/src")
import diabetes_readmision.variables as V, diabetes_readmision.modeling as M
from diabetes_readmision.cleaning import cargar_mapas_ids, limpiar_dataset
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
CACHE = os.path.join(os.environ["CS_WORKDIR"], ".cache"); os.makedirs(CACHE, exist_ok=True)
UP = "/mnt/user-data/uploads/diabetes-readmision/data"

def setup():
    g = globals()
    g["limpio"] = limpiar_dataset(pd.read_csv(f"{UP}/raw/diabetic_data.csv"), cargar_mapas_ids(f"{UP}/raw/IDS_mapping.csv"))
    g["pac_test"] = M.separar_test(limpio)
    g["train"], g["test"] = M.dividir(limpio, pac_test)
    fpath = os.path.join(CACHE, "folds_5x5.pkl")
    if os.path.exists(fpath):
        g["folds"] = pickle.load(open(fpath, "rb"))
    else:
        g["folds"] = list(M.folds_cv(train)); pickle.dump(folds, open(fpath, "wb"))
    g["y"] = train[V.TARGET].to_numpy()

t0 = time.time(); setup()
print("setup", round(time.time()-t0), "s | train", train.shape, "test", test.shape, "folds", len(folds))
# comprobar que el test coincide con el guardado
guardado = pd.read_csv("test_patient_nbr.csv").patient_nbr.to_numpy()
print("test igual al guardado:", np.array_equal(np.sort(guardado), pac_test))


# ============================================================================
# Celda 6 · 21:47 · 4 min 39 s
# Baselines and logistic regression with/without class_weight on the 25 grouped folds
# ============================================================================
if "train" not in globals(): setup()
from scipy.stats import wilcoxon
X = train[V.TODAS]
# --- baselines (puntuaciones fijas) ---
punt = {
    "trivial (tasa base)": np.zeros(len(train)),
    "regla: number_inpatient": train["number_inpatient"].to_numpy() + 1e-6 * train["number_emergency"].to_numpy(),
    "regla tipo LACE adaptada": M.puntuacion_lace_adaptada(train).astype(float),
}
res = []
for s, k, tr, va in folds:
    for nombre, p in punt.items():
        res.append({"modelo": nombre, "semilla": s, "fold": k, **M.metricas_ranking(y[va], p[va]),
                    "brier": np.nan, **M.recall_a_capacidad(y[va], p[va], 0.20)})
# --- regresión logística ---
def pipe_lr(cw, C=1.0, cols=V.TODAS):
    return Pipeline([("pre", M.preprocesador(cols, lineal=True)),
                     ("lr", LogisticRegression(C=C, class_weight=cw, max_iter=3000))])
oof = {}
t0 = time.time()
for cw in [None, "balanced"]:
    nombre = "LR sin class_weight" if cw is None else "LR con class_weight"
    for s, k, tr, va in folds:
        m = pipe_lr(cw).fit(X.iloc[tr], y[tr])
        p_va = m.predict_proba(X.iloc[va])[:, 1]; p_tr = m.predict_proba(X.iloc[tr])[:, 1]
        oof[(nombre, s, k)] = p_va
        res.append({"modelo": nombre, "semilla": s, "fold": k, **M.metricas_ranking(y[va], p_va),
                    "pr_auc_train": M.metricas_ranking(y[tr], p_tr)["pr_auc"],
                    "brier": M.brier(y[va], p_va), "media_p": p_va.mean(),
                    **M.recall_a_capacidad(y[va], p_va, 0.20)})
    print(nombre, "listo", round(time.time() - t0), "s")
res = pd.DataFrame(res)
res.to_csv("cv_fase1_baselines_y_lr.csv", index=False)
pickle.dump(oof, open(os.path.join(CACHE, "oof_lr_classweight.pkl"), "wb"))
print("columnas tras preprocesado:", len(m.named_steps["pre"].get_feature_names_out()))
cols = ["pr_auc", "pr_auc_train", "roc_auc", "brier", "media_p", "recall_cap", "precision_cap"]
print(res.groupby("modelo")[cols].agg(["mean", "std"]).round(4).to_string())
a = res[res.modelo == "LR con class_weight"].set_index(["semilla", "fold"]).pr_auc
b = res[res.modelo == "LR sin class_weight"].set_index(["semilla", "fold"]).pr_auc
d = a - b
print(f"\nPR-AUC (con − sin): media {d.mean():+.4f}, desv {d.std():.4f}, min {d.min():+.4f}, max {d.max():+.4f}; 'con' gana en {int((d > 0).sum())}/25 folds")
print("Wilcoxon pareado:", wilcoxon(a, b))
r = res[res.modelo == "LR con class_weight"].set_index(["semilla", "fold"]).roc_auc - res[res.modelo == "LR sin class_weight"].set_index(["semilla", "fold"]).roc_auc
print(f"ROC-AUC (con − sin): media {r.mean():+.4f}")


# ============================================================================
# Celda 7 · 21:52 · 15 min
# Phase 2 LR: tune C, F2 threshold via inner CV, variable sets (ingreso, reducido, blocks)
# ============================================================================
if "train" not in globals(): setup()
from sklearn.model_selection import StratifiedGroupKFold
def pipe_lr(cw=None, C=1.0, cols=V.TODAS):
    return Pipeline([("pre", M.preprocesador(cols, lineal=True)),
                     ("lr", LogisticRegression(C=C, class_weight=cw, max_iter=3000))])
t0 = time.time()
# ---------- 1) C con la semilla 0 (5 folds) ----------
f_s0 = [f for f in folds if f[0] == 0]
resC = []
for C in [0.01, 0.1, 1.0]:
    for s, k, tr, va in f_s0:
        m = pipe_lr(C=C).fit(train[V.TODAS].iloc[tr], y[tr])
        resC.append({"C": C, "fold": k, "pr_auc": M.metricas_ranking(y[va], m.predict_proba(train[V.TODAS].iloc[va])[:, 1])["pr_auc"]})
resC = pd.DataFrame(resC); print(resC.groupby("C").pr_auc.agg(["mean", "std"]).round(4).to_string(), "|", round(time.time()-t0), "s")
C_BEST = float(resC.groupby("C").pr_auc.mean().idxmax()); print("C elegido:", C_BEST)

# ---------- 2) umbral por F2 con CV interna (3 folds por paciente dentro del train de cada fold) ----------
def umbral_interno(cols, tr, C):
    sub = train.iloc[tr]; ys = y[tr]; p_in = np.zeros(len(tr))
    for itr, iva in StratifiedGroupKFold(3, shuffle=True, random_state=99).split(sub, ys, groups=sub[V.GRUPO]):
        mm = pipe_lr(C=C, cols=cols).fit(sub[cols].iloc[itr], ys[itr]); p_in[iva] = mm.predict_proba(sub[cols].iloc[iva])[:, 1]
    return M.umbral_max_fbeta(ys, p_in, beta=2.0)

def evaluar(cols, nombre, lista_folds, con_umbral=True):
    out = []
    for s, k, tr, va in lista_folds:
        m = pipe_lr(C=C_BEST, cols=cols).fit(train[cols].iloc[tr], y[tr])
        p_va = m.predict_proba(train[cols].iloc[va])[:, 1]; p_tr = m.predict_proba(train[cols].iloc[tr])[:, 1]
        r = {"conjunto": nombre, "n_vars": len(cols), "semilla": s, "fold": k, **M.metricas_ranking(y[va], p_va),
             "pr_auc_train": M.metricas_ranking(y[tr], p_tr)["pr_auc"], **M.recall_a_capacidad(y[va], p_va, 0.20)}
        if con_umbral:
            r.update(M.metricas_umbral(y[va], p_va, umbral_interno(cols, tr, C_BEST)))
        out.append(r)
    return out

res2 = []
for cols, nombre in [(V.TODAS, "todas"), (V.AL_INGRESO, "solo ingreso"), (V.REDUCIDO, "reducido")]:
    res2 += evaluar(cols, nombre, folds, con_umbral=True)
    print(nombre, "listo", round(time.time()-t0), "s")
res2 = pd.DataFrame(res2); res2.to_csv("cv_fase2_lr_conjuntos.csv", index=False)
cols_show = ["n_vars", "pr_auc", "pr_auc_train", "roc_auc", "recall_cap", "umbral", "recall", "precision", "f1", "f2", "especificidad", "pct_marcados"]
print(res2.groupby("conjunto")[cols_show].agg(["mean", "std"]).round(4).T.to_string())


# ============================================================================
# Celda 8 · 22:07 · 10 min
# Random Forest and HistGradientBoosting: small tuning on seed 0, then 25 grouped folds
# ============================================================================
if "train" not in globals(): setup()
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
X = train[V.TODAS]
def pipe_arbol(modelo):
    return Pipeline([("pre", M.preprocesador(V.TODAS, lineal=False)), ("m", modelo)])
f_s0 = [f for f in folds if f[0] == 0]
t0 = time.time()
cands = {
    "HGB lr0.05 hojas15": lambda: HistGradientBoostingClassifier(learning_rate=0.05, max_leaf_nodes=15, min_samples_leaf=100, l2_regularization=1.0, max_iter=400, early_stopping=True, random_state=0),
    "HGB lr0.05 hojas31": lambda: HistGradientBoostingClassifier(learning_rate=0.05, max_leaf_nodes=31, min_samples_leaf=100, l2_regularization=1.0, max_iter=400, early_stopping=True, random_state=0),
    "RF hoja20": lambda: RandomForestClassifier(n_estimators=300, min_samples_leaf=20, max_features="sqrt", n_jobs=2, random_state=0),
    "RF hoja50": lambda: RandomForestClassifier(n_estimators=300, min_samples_leaf=50, max_features="sqrt", n_jobs=2, random_state=0),
}
tun = []
for nombre, mk in cands.items():
    for s, k, tr, va in f_s0:
        m = pipe_arbol(mk()).fit(X.iloc[tr], y[tr])
        tun.append({"cand": nombre, "fold": k, "pr_auc": M.metricas_ranking(y[va], m.predict_proba(X.iloc[va])[:, 1])["pr_auc"]})
    print(nombre, round(time.time()-t0), "s")
tun = pd.DataFrame(tun); print(tun.groupby("cand").pr_auc.agg(["mean", "std"]).round(4).to_string())
best_hgb = tun[tun.cand.str.startswith("HGB")].groupby("cand").pr_auc.mean().idxmax()
best_rf = tun[tun.cand.str.startswith("RF")].groupby("cand").pr_auc.mean().idxmax()
print("elegidos:", best_hgb, "|", best_rf)
res3, oof3 = [], {}
for nombre in [best_hgb, best_rf]:
    for s, k, tr, va in folds:
        m = pipe_arbol(cands[nombre]()).fit(X.iloc[tr], y[tr])
        p_va = m.predict_proba(X.iloc[va])[:, 1]; p_tr = m.predict_proba(X.iloc[tr])[:, 1]
        oof3[(nombre, s, k)] = p_va
        res3.append({"modelo": nombre, "semilla": s, "fold": k, **M.metricas_ranking(y[va], p_va),
                     "pr_auc_train": M.metricas_ranking(y[tr], p_tr)["pr_auc"], "brier": M.brier(y[va], p_va),
                     **M.recall_a_capacidad(y[va], p_va, 0.20)})
    print(nombre, "25 folds", round(time.time()-t0), "s")
res3 = pd.DataFrame(res3); res3.to_csv("cv_fase2_arboles.csv", index=False); tun.to_csv("cv_fase2_ajuste_arboles.csv", index=False)
pickle.dump(oof3, open(os.path.join(CACHE, "oof_arboles.pkl"), "wb"))
print(res3.groupby("modelo")[["pr_auc", "pr_auc_train", "roc_auc", "brier", "recall_cap", "precision_cap"]].agg(["mean", "std"]).round(4).T.to_string())


# ============================================================================
# Celda 9 · 22:19 · 0.0 s
# Summary table of all models on the 25 folds and paired HGB vs LR comparison
# ============================================================================
r1 = pd.read_csv("cv_fase1_baselines_y_lr.csv"); r3 = pd.read_csv("cv_fase2_arboles.csv")
allr = pd.concat([r1, r3], ignore_index=True)
nombres = {"trivial (tasa base)": "Trivial (tasa base)", "regla tipo LACE adaptada": "Regla tipo LACE adaptada",
           "regla: number_inpatient": "Regla: hospitalizaciones previas", "LR con class_weight": "Reg. logística (class_weight)",
           "LR sin class_weight": "Reg. logística", "RF hoja20": "Random Forest", "HGB lr0.05 hojas31": "Gradient Boosting (HGB)"}
allr["modelo_es"] = allr.modelo.map(nombres)
orden = list(nombres.values())
tab = allr.groupby("modelo_es")[["pr_auc", "roc_auc", "recall_cap", "precision_cap", "pr_auc_train"]].agg(["mean", "std"]).reindex(orden)
tab.columns = [f"{a}_{b}" for a, b in tab.columns]
tab.round(4).to_csv("tabla_modelos_cv.csv")
print(tab.round(4).to_string())
piv = allr.pivot_table(index=["semilla", "fold"], columns="modelo_es", values="pr_auc")
for a, b in [("Gradient Boosting (HGB)", "Reg. logística"), ("Gradient Boosting (HGB)", "Random Forest"), ("Reg. logística", "Regla: hospitalizaciones previas")]:
    d = piv[a] - piv[b]
    print(f"{a} − {b}: media {d.mean():+.4f} (desv {d.std():.4f}), gana en {int((d>0).sum())}/25")
print("medianas PR-AUC:", piv.median().reindex(orden).round(4).to_dict())


# ============================================================================
# Celda 10 · 22:19 · 0.2 s
# Figure: PR-AUC of baselines and models across the 25 grouped validation folds
# ============================================================================
import glob as _glob, os, pathlib
_plugins = os.environ.get("CS_PLUGINS") or (os.environ["CS_WORKDIR"].rpartition("/claude-science-work/")[0] if os.environ.get("CS_WORKDIR") else os.environ.get("HOME", "")) + "/.claude/plugins/synced/*"
try:
    _helper_files = [f for g in ("", "~g*") for f in _glob.glob(_plugins + "/claude-science" + g + "/skills/sci-core-figure-style/kernel.py") if os.path.isfile(f) and os.access(f, os.R_OK) and (_plugins == os.environ.get("CS_PLUGINS") or os.name == "posix" and all(not s.st_mode & (0o22 if s.st_gid else 2) and s.st_uid in (0, os.getuid()) for s in map(os.stat, [f, *list(pathlib.Path(f).parents)[:8]])))]
    exec(pathlib.Path(max(_helper_files, key=os.path.getctime) if len({f.rpartition("/claude-science")[0] for f in _helper_files}) == 1 else "/helpers-not-found").read_text(encoding="utf-8"))
except OSError:
    print("figure helpers not loaded")
    apply_figure_style = lambda **k: None
    set_frame = panel_letter = goodness_arrow = check_figure = lambda *a, **k: None
    panel_crops = lambda *a, **k: {}
    render_check = lambda *a, **k: dict.fromkeys(("overlaps", "outside", "cut", "small", "on_data"), ())
import matplotlib.pyplot as plt
apply_figure_style(sizes=(9, 8, 7))
orden_fig = orden[::-1]  # mejor arriba
colores = {m: "#9A9A9A" for m in orden}
colores["Reg. logística"] = "#3B6EA8"; colores["Reg. logística (class_weight)"] = "#8FB0D6"
colores["Random Forest"] = "#B07A2A"; colores["Gradient Boosting (HGB)"] = "#C0392B"
fig, ax = plt.subplots(figsize=(6.3, 3.0))
rng = np.random.default_rng(0)
for i, mname in enumerate(orden_fig):
    v = piv[mname].to_numpy()
    yy = i + np.linspace(-0.22, 0.22, len(v))[np.argsort(np.argsort(v))]  # repartidos, no aleatorios
    ax.scatter(v, yy, s=9, color=colores[mname], alpha=0.75, linewidths=0, zorder=2)
    med = np.median(v)
    ax.plot([med, med], [i - 0.32, i + 0.32], color="black", lw=1.6, zorder=3)
ax.set_yticks(range(len(orden_fig))); ax.set_yticklabels(orden_fig)
ax.set_xlabel("PR-AUC en validación (25 folds por paciente)")
ax.grid(axis="x", color="#E3E3E3", lw=0.6, zorder=0); ax.set_axisbelow(True)
ax.margins(x=0.04, y=0.06)
goodness_arrow(ax, text="higher = better" if False else "mayor = mejor", loc="lower right", axis="x")
# Shows: PR-AUC por modelo: puntos de 25 folds y mediana; modelos en el eje vertical. Medianas 0,114 (trivial), 0,135 (LACE adaptada), 0,180 (hospitalizaciones previas), 0,207 (logística), 0,221 (RF) y 0,228 (HGB).
# Methods:
# 1. Dataset limpio (99.340 encuentros); 20 % de pacientes apartado como test, no usado aquí.
# 2. Resto (79.472 encuentros) en 5 folds por paciente x 5 semillas (StratifiedGroupKFold).
# 3. Baselines sin entrenamiento; modelos con preprocesado ajustado dentro de cada fold.
# 4. Cada punto: PR-AUC (average precision) en un fold de validación; raya negra: mediana de los 25.
fig.savefig("fig_modelos_pr_auc.png")
check_figure(fig, "fig_modelos_pr_auc.png", final_width_in=6.3, min_pt=7)
plt.close(fig)


# ============================================================================
# Celda 11 · 22:19 · 0.2 s
# Redraw model-comparison figure at final width with the cue moved off the data
# ============================================================================
apply_figure_style(sizes=(9, 8, 7))
fig, ax = plt.subplots(figsize=(5.85, 3.0))
for i, mname in enumerate(orden_fig):
    v = piv[mname].to_numpy()
    yy = i + np.linspace(-0.22, 0.22, len(v))[np.argsort(np.argsort(v))]
    ax.scatter(v, yy, s=9, color=colores[mname], alpha=0.75, linewidths=0, zorder=2)
    med = np.median(v)
    ax.plot([med, med], [i - 0.32, i + 0.32], color="black", lw=1.6, zorder=3)
ax.set_yticks(range(len(orden_fig))); ax.set_yticklabels(orden_fig)
ax.set_xlabel("PR-AUC en validación (25 folds por paciente)")
ax.grid(axis="x", color="#E3E3E3", lw=0.6, zorder=0); ax.set_axisbelow(True)
ax.margins(x=0.04, y=0.06)
goodness_arrow(ax, text="mayor = mejor", loc="upper right", axis="x")
# Shows: PR-AUC por modelo: puntos de 25 folds y mediana; modelos en el eje vertical. Medianas 0,114 (trivial), 0,135 (LACE adaptada), 0,180 (hospitalizaciones previas), 0,207 (logística), 0,221 (RF) y 0,228 (HGB).
# Changed: ancho final ajustado a 6,3 in y la indicación «mayor = mejor» movida fuera de los datos.
# Methods:
# 1. Dataset limpio (99.340 encuentros); 20 % de pacientes apartado como test, no usado aquí.
# 2. Resto (79.472 encuentros) en 5 folds por paciente x 5 semillas (StratifiedGroupKFold).
# 3. Baselines sin entrenamiento; modelos con preprocesado ajustado dentro de cada fold.
# 4. Cada punto: PR-AUC (average precision) en un fold de validación; raya negra: mediana de los 25.
fig.savefig("fig_modelos_pr_auc.png")
check_figure(fig, "fig_modelos_pr_auc.png", final_width_in=6.3, min_pt=7)
plt.close(fig)


# ============================================================================
# Celda 12 · 22:19 · 11 min
# HGB F2-threshold metrics via inner CV (25 folds) and clinical block experiments (seed 0)
# ============================================================================
if "train" not in globals(): setup()
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import StratifiedGroupKFold
def mk_hgb():
    return HistGradientBoostingClassifier(learning_rate=0.05, max_leaf_nodes=31, min_samples_leaf=100, l2_regularization=1.0, max_iter=400, early_stopping=True, random_state=0)
def mk_pipe(tipo, cols):
    if tipo == "HGB":
        return Pipeline([("pre", M.preprocesador(cols, lineal=False)), ("m", mk_hgb())])
    return Pipeline([("pre", M.preprocesador(cols, lineal=True)), ("m", LogisticRegression(C=1.0, max_iter=3000))])
def umbral_interno(tipo, cols, tr):
    sub = train.iloc[tr]; ys = y[tr]; p_in = np.zeros(len(tr))
    for itr, iva in StratifiedGroupKFold(3, shuffle=True, random_state=99).split(sub, ys, groups=sub[V.GRUPO]):
        p_in[iva] = mk_pipe(tipo, cols).fit(sub[cols].iloc[itr], ys[itr]).predict_proba(sub[cols].iloc[iva])[:, 1]
    return M.umbral_max_fbeta(ys, p_in, beta=2.0)
t0 = time.time()
# ---- 1) HGB: umbral por F2 en cada uno de los 25 folds ----
resH = []
for s, k, tr, va in folds:
    m = mk_pipe("HGB", V.TODAS).fit(train[V.TODAS].iloc[tr], y[tr]); p_va = m.predict_proba(train[V.TODAS].iloc[va])[:, 1]
    resH.append({"modelo": "HGB", "semilla": s, "fold": k, **M.metricas_ranking(y[va], p_va), **M.recall_a_capacidad(y[va], p_va, 0.20),
                 **M.metricas_umbral(y[va], p_va, umbral_interno("HGB", V.TODAS, tr))})
resH = pd.DataFrame(resH); resH.to_csv("cv_fase2_hgb_umbral_f2.csv", index=False)
print("HGB umbral F2 listo", round(time.time()-t0), "s")
print(resH[["pr_auc", "umbral", "recall", "precision", "f1", "f2", "especificidad", "pct_marcados", "recall_cap"]].agg(["mean", "std"]).round(4).T.to_string())
# ---- 2) bloques clínicos: añadir de forma acumulada y quitar uno a uno (semilla 0, 5 folds) ----
f_s0 = [f for f in folds if f[0] == 0]
orden_bloques = ["historial", "demografia", "contexto_ingreso", "estancia", "diagnosticos", "laboratorio", "farmacos"]
conjuntos = []
acum = []
for b in orden_bloques:
    acum = acum + V.BLOQUES[b]; conjuntos.append(("añadir", "+ " + b, list(acum)))
for b in orden_bloques:
    conjuntos.append(("quitar", "todas − " + b, [c for c in V.TODAS if c not in V.BLOQUES[b]]))
resB = []
for tipo in ["LR", "HGB"]:
    for exp, nombre, cols in conjuntos:
        for s, k, tr, va in f_s0:
            p_va = mk_pipe(tipo, cols).fit(train[cols].iloc[tr], y[tr]).predict_proba(train[cols].iloc[va])[:, 1]
            resB.append({"modelo": tipo, "experimento": exp, "conjunto": nombre, "n_vars": len(cols), "fold": k,
                         **M.metricas_ranking(y[va], p_va), **M.recall_a_capacidad(y[va], p_va, 0.20)})
    print(tipo, "bloques listo", round(time.time()-t0), "s")
resB = pd.DataFrame(resB); resB.to_csv("cv_fase2_bloques.csv", index=False)
print(resB.groupby(["modelo", "experimento", "conjunto"], sort=False)[["n_vars", "pr_auc", "recall_cap"]].mean().round(4).to_string())


