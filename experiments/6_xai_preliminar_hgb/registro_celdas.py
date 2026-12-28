"""REGISTRO HISTÓRICO de celdas de Claude Science — 6_xai_preliminar_hgb

XAI preliminar (22-dic-2026) sobre el HGB ORIGINAL con el conjunto compacto:
SHAP por fold, permutación agrupada, fidelidad por borrado, control con
etiquetas barajadas y estabilidad global/local. También la comparación
compacto (24) frente a completo (49) para HGB y LR.

VERSIÓN DEL PIPELINE: ANTERIOR a las correcciones del 25-dic (fuga de raras,
desempates, early stopping por filas). Modelo NO definitivo: explicabilidad
PRELIMINAR. Hay que rehacerla con el modelo que se elija.

Qué es este fichero
-------------------
Copia LITERAL (sin modificar la lógica) de las celdas 13–18 del registro de
Claude Science (notebook.ipynb de la sesión de cómputo), en el orden en que se
ejecutaron. Las rutas absolutas (/home/claude/..., /mnt/user-data/...,
$CS_WORKDIR/.cache) son las de aquella máquina, y las celdas dependen de
variables creadas por celdas anteriores del mismo kernel, así que este fichero
NO se puede ejecutar de principio a fin tal cual: es un registro para leer,
auditar y, si hace falta, adaptar.

ESTADO DE REPRODUCIBILIDAD: código RECUPERADO. Ver docs/REGISTRO_EXPERIMENTOS.md.
"""

# ============================================================================
# Celda 13 · 23:52 · 8.6 s
# Rebuild setup after restart and save a reusable setup script
# ============================================================================
import os
CACHE = os.path.join(os.environ["CS_WORKDIR"], ".cache"); os.makedirs(CACHE, exist_ok=True)
SETUP = r'''
import sys, os, time, pickle
import numpy as np, pandas as pd
REPO = "/home/claude/proyecto_ml_diabetes_readmision"
if f"{REPO}/src" not in sys.path: sys.path.insert(0, f"{REPO}/src")
import diabetes_readmision.variables as V, diabetes_readmision.modeling as M
from diabetes_readmision.cleaning import cargar_mapas_ids, limpiar_dataset
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
CACHE = os.path.join(os.environ["CS_WORKDIR"], ".cache")
UP = "/mnt/user-data/uploads/diabetes-readmision/data"
limpio = limpiar_dataset(pd.read_csv(f"{UP}/raw/diabetic_data.csv"), cargar_mapas_ids(f"{UP}/raw/IDS_mapping.csv"))
pac_test = M.separar_test(limpio)
assert np.array_equal(pac_test, np.sort(pd.read_csv(f"{REPO}/splits/test_patient_nbr.csv").patient_nbr.to_numpy()))
train, test = M.dividir(limpio, pac_test)
folds = pickle.load(open(os.path.join(CACHE, "folds_5x5.pkl"), "rb"))
y = train[V.TARGET].to_numpy()
COMPACTO = [c for c in V.TODAS if c not in V.BLOQUES["farmacos"]]
def mk_hgb(seed=0):
    return HistGradientBoostingClassifier(learning_rate=0.05, max_leaf_nodes=31, min_samples_leaf=100, l2_regularization=1.0, max_iter=400, early_stopping=True, random_state=seed)
def mk_pipe(tipo, cols, seed=0):
    if tipo == "HGB":
        return Pipeline([("pre", M.preprocesador(cols, lineal=False)), ("m", mk_hgb(seed))])
    return Pipeline([("pre", M.preprocesador(cols, lineal=True)), ("m", LogisticRegression(C=1.0, max_iter=3000))])
'''
open(os.path.join(CACHE, "setup_modelado.py"), "w").write(SETUP)
exec(SETUP)
print("train", train.shape, "test", test.shape, "folds", len(folds), "| compacto:", len(COMPACTO), "variables")
print(COMPACTO)


# ============================================================================
# Celda 14 · 23:53 · 2.5 s
# Quick check that TreeSHAP works on the HGB pipeline and maps to original variables
# ============================================================================
import shap
s, k, tr, va = folds[0]
pipe = mk_pipe("HGB", COMPACTO).fit(train[COMPACTO].iloc[tr], y[tr])
pre, mdl = pipe.named_steps["pre"], pipe.named_steps["m"]
Xv = pre.transform(train[COMPACTO].iloc[va[:500]])
nombres_t = pre.get_feature_names_out()
expl = shap.TreeExplainer(mdl)
sv = expl.shap_values(Xv)
sv = sv[1] if isinstance(sv, list) else sv
print("shap shape", np.shape(sv), "| expected_value", expl.expected_value)
# aditividad: suma de SHAP + base = margen (log-odds) del modelo
marg = mdl.decision_function(Xv)
print("error de aditividad máx:", float(np.abs(sv.sum(1) + np.ravel(expl.expected_value)[0] - marg).max()))
def mapa_original(nombres_t, cols):
    cols_ord = sorted(cols, key=len, reverse=True)
    return np.array([next(c for c in cols_ord if n == c or n.startswith(c + "_")) for n in nombres_t])
orig = mapa_original(nombres_t, COMPACTO)
print(len(nombres_t), "columnas transformadas ->", len(set(orig)), "variables originales")


# ============================================================================
# Celda 15 · 23:53 · 3 min 5 s
# Compact set on 25 folds (HGB, LR) + SHAP per fold, local stability, grouped permutation, deletion faithfulness, shuff…
# ============================================================================
if "train" not in globals(): exec(open(os.path.join(os.environ["CS_WORKDIR"], ".cache", "setup_modelado.py")).read())
import shap
from sklearn.inspection import permutation_importance
from scipy.stats import spearmanr
t0 = time.time()
def mapa_original(nombres_t, cols):
    cols_ord = sorted(cols, key=len, reverse=True)
    return np.array([next(c for c in cols_ord if n == c or n.startswith(c + "_")) for n in nombres_t])
def shap_original(pipe, Xraw, cols):
    pre, mdl = pipe.named_steps["pre"], pipe.named_steps["m"]
    Xt = pre.transform(Xraw); sv = shap.TreeExplainer(mdl).shap_values(Xt)
    sv = sv[1] if isinstance(sv, list) else sv
    orig = mapa_original(pre.get_feature_names_out(), cols)
    return pd.DataFrame(sv, columns=orig).T.groupby(level=0).sum().T.reindex(columns=cols)  # suma por variable original (log-odds)
rng = np.random.default_rng(7)
muestra_local = set(rng.choice(len(train), 1000, replace=False).tolist())
res, imp_folds, coefs_lr, local = [], [], [], {}
Xc = train[COMPACTO]
for s, k, tr, va in folds:
    # ---- HGB compacto ----
    p_hgb = mk_pipe("HGB", COMPACTO).fit(Xc.iloc[tr], y[tr])
    pv = p_hgb.predict_proba(Xc.iloc[va])[:, 1]; pt = p_hgb.predict_proba(Xc.iloc[tr])[:, 1]
    res.append({"modelo": "HGB compacto", "semilla": s, "fold": k, **M.metricas_ranking(y[va], pv),
                "pr_auc_train": M.metricas_ranking(y[tr], pt)["pr_auc"], "brier": M.brier(y[va], pv), **M.recall_a_capacidad(y[va], pv, 0.20)})
    sub = rng.choice(va, 2000, replace=False)
    extra = np.array(sorted(set(va.tolist()) & muestra_local))
    filas = np.unique(np.concatenate([sub, extra]))
    S = shap_original(p_hgb, Xc.iloc[filas], COMPACTO)
    S_sub = S.loc[np.isin(filas, sub)]
    imp_folds.append({"semilla": s, "fold": k, **S_sub.abs().mean().to_dict()})
    for r_i, fila in enumerate(filas):
        if fila in muestra_local: local[(int(fila), s)] = S.iloc[r_i].to_numpy()
    # ---- LR compacto ----
    p_lr = mk_pipe("LR", COMPACTO).fit(Xc.iloc[tr], y[tr])
    pv = p_lr.predict_proba(Xc.iloc[va])[:, 1]; pt = p_lr.predict_proba(Xc.iloc[tr])[:, 1]
    res.append({"modelo": "LR compacto", "semilla": s, "fold": k, **M.metricas_ranking(y[va], pv),
                "pr_auc_train": M.metricas_ranking(y[tr], pt)["pr_auc"], "brier": M.brier(y[va], pv), **M.recall_a_capacidad(y[va], pv, 0.20)})
    coefs_lr.append(pd.Series(p_lr.named_steps["m"].coef_[0], index=p_lr.named_steps["pre"].get_feature_names_out()).rename((s, k)))
    # ---- permutación agrupada por variable original (solo semilla 0) ----
    if s == 0:
        pi = permutation_importance(p_hgb, Xc.iloc[va], y[va], scoring="average_precision", n_repeats=5, random_state=0, n_jobs=1)
        for j, c in enumerate(COMPACTO):
            imp_folds[-1]["perm_" + c] = pi.importances_mean[j]
        if k == 0: modelo_f0, va_f0, tr_f0 = p_hgb, va, tr
print("25 folds listos", round(time.time()-t0), "s")
res = pd.DataFrame(res); res.to_csv("cv_compacto_hgb_lr.csv", index=False)
imp = pd.DataFrame(imp_folds); imp.to_csv("xai_importancias_por_fold.csv", index=False)
pd.DataFrame(coefs_lr).to_csv("lr_coeficientes_por_fold.csv")
pickle.dump(local, open(os.path.join(CACHE, "shap_local_muestra.pkl"), "wb"))
print(res.groupby("modelo")[["pr_auc", "pr_auc_train", "roc_auc", "brier", "recall_cap"]].agg(["mean", "std"]).round(4).T.to_string())
# comparación con el conjunto completo (mismos folds)
full = pd.concat([pd.read_csv("cv_fase1_baselines_y_lr.csv"), pd.read_csv("cv_fase2_arboles.csv")])
for a, b in [("HGB compacto", "HGB lr0.05 hojas31"), ("LR compacto", "LR sin class_weight")]:
    d = res[res.modelo == a].set_index(["semilla", "fold"]).pr_auc - full[full.modelo == b].set_index(["semilla", "fold"]).pr_auc
    print(f"{a} − completo: media {d.mean():+.4f} (desv {d.std():.4f}); compacto ≥ completo en {int((d >= 0).sum())}/25")


# ============================================================================
# Celda 16 · 23:56 · 5.4 s
# XAI quality: deletion faithfulness vs random, shuffled-label sanity check, global and local SHAP stability
# ============================================================================
from itertools import combinations
from scipy.stats import spearmanr, kendalltau
t0 = time.time()
cols = COMPACTO
rng = np.random.default_rng(11)
# ---------- 1) Fidelidad por borrado (deletion) en el fold 0 ----------
filas = rng.choice(va_f0, 3000, replace=False)
X0 = train[cols].iloc[filas].reset_index(drop=True)
Xtr0 = train[cols].iloc[tr_f0]
base = {c: (Xtr0[c].median() if pd.api.types.is_numeric_dtype(Xtr0[c]) else Xtr0[c].mode().iloc[0]) for c in cols}
S0 = shap_original(modelo_f0, X0, cols).to_numpy()
f_orig = modelo_f0.decision_function(X0)
def borrar(orden_rank, k):
    Xm = X0.copy()
    for j, c in enumerate(cols):
        mask = orden_rank[:, j] < k
        if mask.any(): Xm.loc[mask, c] = base[c]
    return modelo_f0.decision_function(Xm)
rank_shap = np.argsort(np.argsort(-np.abs(S0), axis=1), axis=1)           # 0 = variable más importante de esa fila
rank_pos = np.argsort(np.argsort(-S0, axis=1), axis=1)                     # por contribución positiva al riesgo
ks = list(range(0, 11))
curvas = []
for k in ks:
    d_shap = np.abs(f_orig - borrar(rank_shap, k)).mean()
    d_pos = (f_orig - borrar(rank_pos, k)).mean()                          # >0: el riesgo baja
    d_rand = np.mean([np.abs(f_orig - borrar(np.argsort(rng.random(S0.shape), axis=1), k)).mean() for _ in range(5)])
    curvas.append({"k": k, "cambio_abs_shap": d_shap, "cambio_abs_aleatorio": d_rand, "bajada_riesgo_top_positivas": d_pos})
curvas = pd.DataFrame(curvas); curvas.to_csv("xai_fidelidad_borrado.csv", index=False)
print("borrado listo", round(time.time()-t0), "s"); print(curvas.round(4).to_string(index=False))
print("AOPC (k=1..10): SHAP", round(curvas.cambio_abs_shap[1:].mean(), 4), "| aleatorio", round(curvas.cambio_abs_aleatorio[1:].mean(), 4))
# ---------- 2) Control de cordura: etiquetas barajadas ----------
y_bar = rng.permutation(y[tr_f0])
m_bar = mk_pipe("HGB", cols).fit(Xtr0, y_bar)
p_bar = m_bar.predict_proba(train[cols].iloc[va_f0])[:, 1]
imp_real = np.abs(S0).mean(0); imp_bar = np.abs(shap_original(m_bar, X0, cols).to_numpy()).mean(0)
rho_bar = spearmanr(imp_real, imp_bar).statistic
print(f"cordura: PR-AUC con etiquetas barajadas {M.metricas_ranking(y[va_f0], p_bar)['pr_auc']:.4f} | "
      f"suma |SHAP| barajado/real {imp_bar.sum()/imp_real.sum():.3f} | Spearman ranking real vs barajado {rho_bar:.3f}")
pd.DataFrame({"variable": cols, "shap_real": imp_real, "shap_barajado": imp_bar}).to_csv("xai_cordura_barajado.csv", index=False)
# ---------- 3) Estabilidad global entre los 25 folds ----------
I = imp[cols].to_numpy()
pares = list(combinations(range(len(I)), 2))
rhos = [spearmanr(I[a], I[b]).statistic for a, b in pares]; taus = [kendalltau(I[a], I[b]).statistic for a, b in pares]
consenso = pd.Series(I.mean(0), index=cols).sort_values(ascending=False)
def jacc(a, b): return len(set(a) & set(b)) / len(set(a) | set(b))
top5 = [jacc(pd.Series(r, index=cols).nlargest(5).index, consenso.index[:5]) for r in I]
top10 = [jacc(pd.Series(r, index=cols).nlargest(10).index, consenso.index[:10]) for r in I]
print(f"estabilidad global (300 pares de folds): Spearman media {np.mean(rhos):.3f} (mín {np.min(rhos):.3f}); Kendall media {np.mean(taus):.3f} (mín {np.min(taus):.3f})")
print(f"Jaccard top-5 vs consenso: media {np.mean(top5):.3f} (mín {np.min(top5):.3f}); top-10: media {np.mean(top10):.3f} (mín {np.min(top10):.3f})")
# acuerdo SHAP vs permutación (semilla 0)
perm = imp[imp.semilla == 0][["perm_" + c for c in cols]].mean().to_numpy()
shap_s0 = imp[imp.semilla == 0][cols].mean().to_numpy()
print(f"acuerdo SHAP vs permutación (semilla 0): Spearman {spearmanr(shap_s0, perm).statistic:.3f}")
glob = pd.DataFrame({"variable": cols, "shap_media": I.mean(0), "shap_desv": I.std(0), "perm_pr_auc_media": perm}).sort_values("shap_media", ascending=False)
glob.to_csv("xai_importancia_global.csv", index=False); print(glob.round(4).to_string(index=False))
# ---------- 4) Estabilidad local: misma fila explicada por los 5 modelos (una por semilla) ----------
filas_loc = sorted({f for f, _ in local}); rl, tl = [], []
for f in filas_loc:
    vecs = [local[(f, s)] for s in range(5) if (f, s) in local]
    if len(vecs) < 5: continue
    rl.append(np.mean([spearmanr(a, b).statistic for a, b in combinations(vecs, 2)]))
    tops = [set(np.argsort(-np.abs(v))[:3]) for v in vecs]
    tl.append(np.mean([len(a & b) / 3 for a, b in combinations(tops, 2)]))
print(f"estabilidad local ({len(rl)} encuentros, 5 modelos cada uno): Spearman media {np.mean(rl):.3f} (p10 {np.percentile(rl,10):.3f}); "
      f"coincidencia del top-3: media {np.mean(tl):.3f} (p10 {np.percentile(tl,10):.3f})")
pd.DataFrame({"spearman_local": rl, "top3_coincidencia": tl}).to_csv("xai_estabilidad_local.csv", index=False)
print("listo", round(time.time()-t0), "s")


# ============================================================================
# Celda 17 · 23:57 · 0.4 s
# XAI figures: global importance (SHAP and permutation) and deletion faithfulness curve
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
glob = pd.read_csv("xai_importancia_global.csv"); curvas = pd.read_csv("xai_fidelidad_borrado.csv"); imp = pd.read_csv("xai_importancias_por_fold.csv")
etiq = {"number_inpatient": "Hospitalizaciones año previo", "discharge_disposition_id": "Destino al alta",
        "n_encuentros_previos": "Encuentros previos (dataset)", "diag_1_grupo": "Diagnóstico principal",
        "payer_code": "Pagador", "number_diagnoses": "Nº de diagnósticos", "time_in_hospital": "Días de estancia",
        "age": "Edad", "num_medications": "Nº de medicamentos", "num_lab_procedures": "Nº de pruebas de laboratorio",
        "diag_2_grupo": "Diagnóstico secundario", "medical_specialty": "Especialidad", "number_emergency": "Visitas a urgencias",
        "diag_3_grupo": "Diagnóstico terciario", "num_procedures": "Nº de procedimientos"}
top = glob.head(15).iloc[::-1]
cols_top = top.variable.tolist()
smin, smax = imp[cols_top].min(), imp[cols_top].max()
perm_s0 = imp[imp.semilla == 0][["perm_" + c for c in cols_top]]
apply_figure_style(sizes=(9, 8, 7))
fig, (a1, a2) = plt.subplots(1, 2, figsize=(5.85, 3.6), sharey=True, gridspec_kw={"wspace": 0.06, "width_ratios": [1.15, 1]})
yy = np.arange(len(cols_top))
a1.hlines(yy, smin.values, smax.values, color="#E6A39B", lw=3, zorder=1, label="rango en 25 folds")
a1.scatter(top.shap_media, yy, color="#C0392B", s=16, zorder=2, label="media")
a1.set_yticks(yy); a1.set_yticklabels([etiq.get(c, c) for c in cols_top])
a1.set_xlabel("Media de |SHAP| (log-odds)"); a1.set_title("SHAP (TreeSHAP)", loc="left")
a1.legend(loc="lower right", fontsize=7)
pm, pmin, pmax = perm_s0.mean().values, perm_s0.min().values, perm_s0.max().values
a2.hlines(yy, pmin, pmax, color="#9BB5D6", lw=3, zorder=1)
a2.scatter(pm, yy, color="#3B6EA8", s=16, zorder=2)
a2.axvline(0, color="#6B6B6B", lw=0.6, zorder=0)
a2.set_xlabel("Caída de PR-AUC al permutar"); a2.set_title("Permutación agrupada", loc="left")
for a in (a1, a2): a.grid(axis="x", color="#E3E3E3", lw=0.6, zorder=0); a.set_axisbelow(True); a.margins(x=0.05, y=0.03)
panel_letter(a1, "a"); panel_letter(a2, "b", dx=-0.04)
# Shows: fig_xai_importancia_global.png: Importancia de 15 variables del HGB: a) media de |SHAP| con rango en 25 folds, b) caída de PR-AUC al permutar (5 folds). Lideran hospitalizaciones previas (0,242 / 0,057) y destino al alta (0,201 / 0,046).
# Methods: fig_xai_importancia_global.png
# 1. HGB con el conjunto compacto (24 variables), entrenado en cada uno de los 25 folds por paciente; el test no se usa.
# 2. a) TreeSHAP en 2.000 encuentros de validación por fold; SHAP de columnas one-hot sumado por variable original; media de |SHAP| por fold.
# 3. a) Punto: media de los 25 folds; barra: mínimo a máximo entre folds.
# 4. b) Importancia por permutación de cada variable original (5 repeticiones) en la validación de los 5 folds de la semilla 0, medida como caída de PR-AUC; punto: media; barra: rango.
# 5. Se muestran las 15 variables con mayor media de |SHAP|.
fig.savefig("fig_xai_importancia_global.png")
check_figure(fig, "fig_xai_importancia_global.png", final_width_in=6.3, min_pt=7)
plt.close(fig)

apply_figure_style(sizes=(9, 8, 7))
fig, ax = plt.subplots(figsize=(3.3, 2.5))
ax.plot(curvas.k, curvas.cambio_abs_shap, "-o", color="#C0392B", ms=3.5, lw=1.4)
ax.plot(curvas.k, curvas.cambio_abs_aleatorio, "--s", color="#7A7A7A", ms=3, lw=1.2)
ax.text(10.2, curvas.cambio_abs_shap.iloc[-1], "orden SHAP", color="#A93226", va="center", fontsize=8)
ax.text(10.2, curvas.cambio_abs_aleatorio.iloc[-1], "orden aleatorio", color="#5A5A5A", va="center", fontsize=8)
ax.set_xlabel("Variables borradas por paciente (k)"); ax.set_ylabel("Cambio medio |Δ log-odds|")
ax.set_xticks(range(0, 11, 2)); ax.set_xlim(-0.3, 10.3); ax.margins(y=0.05)
ax.grid(color="#E3E3E3", lw=0.6); ax.set_axisbelow(True)
# Shows: fig_xai_fidelidad_borrado.png: Curva de borrado: líneas, k variables borradas en el eje horizontal, cambio de la predicción en el vertical, orden SHAP frente a aleatorio. Con k=1 cambia 0,246 frente a 0,038; AOPC 0,433 frente a 0,154.
# Methods: fig_xai_fidelidad_borrado.png
# 1. HGB compacto entrenado en el fold 0 de la semilla 0; 3.000 encuentros de su validación.
# 2. Para cada encuentro se ordenan sus variables por |SHAP| local (o al azar, 5 órdenes).
# 3. Las k primeras se sustituyen por un valor de referencia del train del fold (mediana o moda).
# 4. Se mide la media del cambio absoluto de la salida del modelo (log-odds) frente a la original.
fig.savefig("fig_xai_fidelidad_borrado.png")
check_figure(fig, "fig_xai_fidelidad_borrado.png", final_width_in=3.5, min_pt=7)
plt.close(fig)


# ============================================================================
# Celda 18 · 23:57 · 0.3 s
# Fix overlap in importance figure and width of deletion figure
# ============================================================================
apply_figure_style(sizes=(9, 8, 7))
fig, (a1, a2) = plt.subplots(1, 2, figsize=(5.85, 3.6), sharey=True, gridspec_kw={"wspace": 0.06, "width_ratios": [1.15, 1]})
a1.hlines(yy, smin.values, smax.values, color="#E6A39B", lw=3, zorder=1, label="rango en 25 folds")
a1.scatter(top.shap_media, yy, color="#C0392B", s=16, zorder=2, label="media")
a1.set_yticks(yy); a1.set_yticklabels([etiq.get(c, c) for c in cols_top])
a1.set_xlabel("Media de |SHAP| (log-odds)"); a1.set_title("SHAP (TreeSHAP)", loc="center")
a1.legend(loc="lower right", fontsize=7)
a2.hlines(yy, pmin, pmax, color="#9BB5D6", lw=3, zorder=1)
a2.scatter(pm, yy, color="#3B6EA8", s=16, zorder=2)
a2.axvline(0, color="#6B6B6B", lw=0.6, zorder=0)
a2.set_xlabel("Caída de PR-AUC al permutar"); a2.set_title("Permutación agrupada", loc="center")
for a in (a1, a2): a.grid(axis="x", color="#E3E3E3", lw=0.6, zorder=0); a.set_axisbelow(True); a.margins(x=0.05, y=0.03)
panel_letter(a1, "a"); panel_letter(a2, "b", dx=-0.04)
# Shows: fig_xai_importancia_global.png: Importancia de 15 variables del HGB: a) media de |SHAP| con rango en 25 folds, b) caída de PR-AUC al permutar (5 folds). Lideran hospitalizaciones previas (0,242 / 0,057) y destino al alta (0,201 / 0,046).
# Changed: títulos de panel centrados para no chocar con la letra b.
# Methods: fig_xai_importancia_global.png
# 1. HGB con el conjunto compacto (24 variables), entrenado en cada uno de los 25 folds por paciente; el test no se usa.
# 2. a) TreeSHAP en 2.000 encuentros de validación por fold; SHAP de columnas one-hot sumado por variable original; media de |SHAP| por fold.
# 3. a) Punto: media de los 25 folds; barra: mínimo a máximo entre folds.
# 4. b) Importancia por permutación de cada variable original (5 repeticiones) en la validación de los 5 folds de la semilla 0, medida como caída de PR-AUC; punto: media; barra: rango.
# 5. Se muestran las 15 variables con mayor media de |SHAP|.
fig.savefig("fig_xai_importancia_global.png")
check_figure(fig, "fig_xai_importancia_global.png", final_width_in=6.3, min_pt=7)
plt.close(fig)

apply_figure_style(sizes=(9, 8, 7))
fig, ax = plt.subplots(figsize=(2.75, 2.4))
ax.plot(curvas.k, curvas.cambio_abs_shap, "-o", color="#C0392B", ms=3.5, lw=1.4)
ax.plot(curvas.k, curvas.cambio_abs_aleatorio, "--s", color="#7A7A7A", ms=3, lw=1.2)
ax.text(10.3, curvas.cambio_abs_shap.iloc[-1], "SHAP", color="#A93226", va="center", fontsize=8)
ax.text(10.3, curvas.cambio_abs_aleatorio.iloc[-1], "azar", color="#5A5A5A", va="center", fontsize=8)
ax.set_xlabel("Variables borradas (k)"); ax.set_ylabel("|Δ log-odds| medio")
ax.set_xticks(range(0, 11, 2)); ax.set_xlim(-0.3, 10.3); ax.margins(y=0.05)
ax.grid(color="#E3E3E3", lw=0.6); ax.set_axisbelow(True)
# Shows: fig_xai_fidelidad_borrado.png: Curva de borrado: líneas, k variables borradas en el eje horizontal, cambio de la predicción en el vertical, orden SHAP frente a aleatorio. Con k=1 cambia 0,246 frente a 0,038; AOPC 0,433 frente a 0,154.
# Changed: ancho reducido a una columna y etiquetas más cortas.
# Methods: fig_xai_fidelidad_borrado.png
# 1. HGB compacto entrenado en el fold 0 de la semilla 0; 3.000 encuentros de su validación.
# 2. Para cada encuentro se ordenan sus variables por |SHAP| local (o al azar, 5 órdenes).
# 3. Las k primeras se sustituyen por un valor de referencia del train del fold (mediana o moda).
# 4. Se mide la media del cambio absoluto de la salida del modelo (log-odds) frente a la original.
fig.savefig("fig_xai_fidelidad_borrado.png")
check_figure(fig, "fig_xai_fidelidad_borrado.png", final_width_in=3.5, min_pt=7)
plt.close(fig)


