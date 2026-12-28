"""REGISTRO HISTÓRICO de celdas de Claude Science — 4_ebm_catboost

Comparación EBM / CatBoost (27-dic-2026), pipeline actual. Las celdas 38-43
llaman a experimento.py de esta carpeta (38-40 fallaron por problemas técnicos
de CatBoost, corregidos antes de la ejecución válida en 41-43).

Qué es este fichero
-------------------
Copia LITERAL (sin modificar la lógica) de las celdas 36–45 del registro de
Claude Science (notebook.ipynb de la sesión de cómputo), en el orden en que se
ejecutaron. Las rutas absolutas (/home/claude/..., /mnt/user-data/...,
$CS_WORKDIR/.cache) son las de aquella máquina, y las celdas dependen de
variables creadas por celdas anteriores del mismo kernel, así que este fichero
NO se puede ejecutar de principio a fin tal cual: es un registro para leer,
auditar y, si hace falta, adaptar.

ESTADO DE REPRODUCIBILIDAD: código RECUPERADO. Ver docs/REGISTRO_EXPERIMENTOS.md.
"""

# ============================================================================
# Celda 36 · 14:36 · 1.1 s
# Ver parámetros de EBM en interpret 0.7.8
# ============================================================================
import inspect, interpret, catboost
from interpret.glassbox import ExplainableBoostingClassifier as EBC
print(interpret.__version__, catboost.__version__)
sig = inspect.signature(EBC.__init__)
print({k: v.default for k, v in sig.parameters.items() if k != "self"})
doc = EBC.__doc__
i = doc.find("early_stopping_rounds"); print(doc[i:i+400])
i = doc.find("validation_size"); print(doc[i:i+500])

# ============================================================================
# Celda 37 · 14:37 · 1 min 39 s
# Medir tiempos de EBM y CatBoost en un fold
# ============================================================================
import sys, os, time, pickle, numpy as np, pandas as pd
REPO="/home/claude/proyecto_ml_diabetes_readmision"
for p in (f"{REPO}/src", f"{REPO}/experiments"): sys.path.insert(0, p)
import diabetes_readmision.variables as V, diabetes_readmision.modeling as M
import mc_modelos as MM
from sklearn.metrics import average_precision_score
UP="/mnt/user-data/uploads/diabetes-readmision/data/raw"
CACHE=os.path.join(os.environ["CS_WORKDIR"],".cache")
limpio=M.cargar_dataset_modelado(f"{UP}/diabetic_data.csv", f"{UP}/IDS_mapping.csv")
train,_=M.dividir(limpio, M.separar_test(limpio))
folds=list(M.folds_cv(train)); y=train[V.TARGET].to_numpy()
cols=V.COMPACTO; s,k,itr,iva=folds[0]
Xtr,Xva=train.iloc[itr][cols],train.iloc[iva][cols]
for nombre,pipe in [("EBM i=0 lr=.02 r=1000",MM.ebm(cols,interactions=0,learning_rate=0.02,max_rounds=1000)),
                    ("EBM i=10 lr=.02 r=1000",MM.ebm(cols,interactions=10,learning_rate=0.02,max_rounds=1000)),
                    ("CB d6 lr.05 it800",MM.catboost(cols,depth=6,learning_rate=0.05,iterations=800))]:
    t=time.time(); pipe.fit(Xtr,y[itr]); tf=time.time()-t
    print(f"{nombre}: {tf:.0f}s  AP={average_precision_score(y[iva],pipe.predict_proba(Xva)[:,1]):.4f}", flush=True)

# ============================================================================
# Celda 38 · 14:40 · failed after 38 min
# Búsqueda de hiperparámetros EBM (3 niveles) y CatBoost
# ============================================================================
import runpy, sys, os, time
out = os.path.abspath("mc")
t0 = time.time()
sys.argv = ["mc_experimento.py", "buscar", "/mnt/user-data/uploads/diabetes-readmision/data/raw", out]
runpy.run_path("/home/claude/proyecto_ml_diabetes_readmision/experiments/mc_experimento.py", run_name="__main__")
print("minutos:", round((time.time() - t0) / 60, 1))

# ============================================================================
# Celda 39 · 15:27 · failed after 10 s
# Reanudar búsqueda: CatBoost
# ============================================================================
import runpy, sys, os, time
out = os.path.abspath("mc")
t0 = time.time()
sys.argv = ["mc_experimento.py", "buscar", "/mnt/user-data/uploads/diabetes-readmision/data/raw", out]
runpy.run_path("/home/claude/proyecto_ml_diabetes_readmision/experiments/mc_experimento.py", run_name="__main__")
print("minutos:", round((time.time() - t0) / 60, 1))

# ============================================================================
# Celda 40 · 15:27 · failed after 42 s
# Reanudar búsqueda: CatBoost
# ============================================================================
import runpy, sys, os, time
out = os.path.abspath("mc")
t0 = time.time()
sys.argv = ["mc_experimento.py", "buscar", "/mnt/user-data/uploads/diabetes-readmision/data/raw", out]
runpy.run_path("/home/claude/proyecto_ml_diabetes_readmision/experiments/mc_experimento.py", run_name="__main__")
print("minutos:", round((time.time() - t0) / 60, 1))

# ============================================================================
# Celda 41 · 15:28 · 33 min
# Reanudar búsqueda: CatBoost
# ============================================================================
import runpy, sys, os, time
out = os.path.abspath("mc")
t0 = time.time()
sys.argv = ["mc_experimento.py", "buscar", "/mnt/user-data/uploads/diabetes-readmision/data/raw", out]
runpy.run_path("/home/claude/proyecto_ml_diabetes_readmision/experiments/mc_experimento.py", run_name="__main__")
print("minutos:", round((time.time() - t0) / 60, 1))

# ============================================================================
# Celda 42 · 16:03 · 1 h 28 min
# Evaluar CatBoost y las 3 EBM en los 25 folds
# ============================================================================
import runpy, sys, os, time, json
out = os.path.abspath("mc")
# orden: CatBoost primero, después las EBM de menos a más interacciones
import importlib
sys.path.insert(0, "/home/claude/proyecto_ml_diabetes_readmision/experiments")
sys.path.insert(0, "/home/claude/proyecto_ml_diabetes_readmision/src")
import mc_experimento as MC
t0 = time.time()
train = MC.cargar_train("/mnt/user-data/uploads/diabetes-readmision/data/raw")
json.dump(MC.entorno(), open(os.path.join(out, "mc_entorno.json"), "w"), indent=2)
MC.evaluar(train, out, nombres=["CatBoost", "EBM_i0", "EBM_i3", "EBM_i10"])
print("minutos:", round((time.time() - t0) / 60, 1))

# ============================================================================
# Celda 43 · 17:33 · 7 min 49 s
# Resumen, reglas de decisión y comprobación de reproducibilidad
# ============================================================================
import sys, os, json, numpy as np, pandas as pd
sys.path.insert(0, "/home/claude/proyecto_ml_diabetes_readmision/experiments"); sys.path.insert(0, "/home/claude/proyecto_ml_diabetes_readmision/src")
import mc_experimento as MC, diabetes_readmision.modeling as M, diabetes_readmision.variables as V
out = os.path.abspath("mc")
res, de = MC.resumir(out)
pd.set_option("display.width", 250)
print(de.round(4).to_string())
t = res.xs("mean", axis=1, level=1)[["pr_auc","roc_auc","recall_cap","precision_cap","brier","pendiente_cal","ece","brecha_train_val","t_fit_s"]]
t["pr_auc_sd"] = res[("pr_auc","std")]
print(t.round(4).to_string())
# Reproducibilidad: 2 folds por modelo reentrenados desde cero en este proceso
train = MC.cargar_train("/mnt/user-data/uploads/diabetes-readmision/data/raw")
folds = list(M.folds_cv(train)); y = train[V.TARGET].to_numpy()
el = json.load(open(f"{out}/mc_elegidas.json")); cv = pd.read_csv(f"{out}/mc_cv_25folds.csv")
filas = []
for nombre in ["CatBoost", "EBM_i0", "EBM_i3", "EBM_i10"]:
    for idx in (0, 17):
        s, k, itr, iva = folds[idx]
        p = MC.fabricar(nombre, el[nombre]["params"], s).fit(train.iloc[itr][MC.COLS], y[itr]).predict_proba(train.iloc[iva][MC.COLS])[:, 1]
        ap = M.metricas_ranking(y[iva], p)["pr_auc"]
        orig = cv[(cv.modelo == nombre) & (cv.semilla == s) & (cv.fold == k)].pr_auc.item()
        filas.append({"modelo": nombre, "semilla": s, "fold": k, "ap_guardada": orig, "ap_repetida": ap, "dif_abs": abs(ap - orig)})
rep = pd.DataFrame(filas); print(rep.to_string()); rep.to_csv(f"{out}/mc_reproducibilidad.csv", index=False)

# ============================================================================
# Celda 44 · 17:42 · 0.8 s
# Figura de la comparación de modelos
# ============================================================================
import os, numpy as np, pandas as pd
try:
    exec(open(os.environ["CS_PLUGINS"] + "/claude-science/skills/sci-core-figure-style/kernel.py", "rb").read())
except (KeyError, OSError):
    print("figure helpers not loaded")
import matplotlib.pyplot as plt
cb = pd.read_csv("mc/mc_busqueda_CatBoost.csv").mean_test_score
print("CatBoost búsqueda: min %.4f mediana %.4f max %.4f; configs > 0.2301 (HGB):" % (cb.min(), cb.median(), cb.max()), (cb > 0.2301).sum(), "de", len(cb))
fe = pd.read_csv("/home/claude/proyecto_ml_diabetes_readmision/results/fe_cv_25folds.csv")
mc = pd.read_csv("mc/mc_cv_25folds.csv")
ref = fe[(fe.conjunto == "compacto") & fe.modelo.isin(["HGB", "LR"])]
lre = fe[(fe.conjunto == "enriquecido") & (fe.modelo == "LR")].assign(modelo="LR_enr")
todo = pd.concat([ref, lre, mc])
orden = ["LR", "LR_enr", "EBM_i0", "EBM_i3", "EBM_i10", "HGB", "CatBoost"]
etiq = ["Logística\n(24)", "Logística\nenriquecida", "EBM sin\ninteracc.", "EBM\n3 interacc.", "EBM\n10 interacc.", "HGB\n(referencia)", "CatBoost"]
base = todo[todo.modelo == "HGB"].set_index(["semilla", "fold"]).pr_auc
ap = {m: todo[todo.modelo == m].set_index(["semilla", "fold"]).pr_auc.loc[base.index].values for m in orden}
for m in orden: print(m, f"media {ap[m].mean():.4f}  ΔHGB {np.mean(ap[m]-base.values):+.4f}  mejora {(ap[m]>base.values).sum()}/25")
apply_figure_style(sizes=(9, 8, 7))
# Shows: Comparación de modelos: AP por fold (25) y diferencia pareada con el HGB para 7 modelos. CatBoost +0,0087 (24/25 folds); EBM entre −0,0195 y −0,0160; logística −0,0234 y −0,0193.
# Methods:
# 1. Train sin test, conjunto compacto de 24 variables (logística enriquecida: 35), mismos 25 folds agrupados por paciente.
# 2. Cada modelo con la configuración elegida en una búsqueda con 3 folds agrupados; sin early stopping por filas.
# 3. Panel a: AP (PR-AUC) de validación de cada fold; trazo negro = media.
# 4. Panel b: AP del modelo menos AP del HGB en el mismo fold (diferencia pareada); trazo negro = media.
# 5. Líneas discontinuas: +0,002 (regla para sustituir al HGB) y −0,005 (margen pre-registrado para la EBM).
fig, axes = plt.subplots(1, 2, figsize=(7.1, 3.0), layout="constrained")
col = {"CatBoost": "#C44E52", "HGB": "#4C72B0"}
for i, m in enumerate(orden):
    c = col.get(m, "#7F7F7F")
    for ax, vals in ((axes[0], ap[m]), (axes[1], ap[m] - base.values if m != "HGB" else None)):
        if vals is None:
            continue
        x = i + np.linspace(-0.2, 0.2, 25)[np.argsort(np.argsort(vals))]
        ax.scatter(x, vals, s=8, color=c, alpha=0.7, linewidths=0, zorder=2)
        ax.plot([i - 0.3, i + 0.3], [vals.mean()] * 2, color="black", lw=1.6, zorder=3)
axes[0].set_ylabel("AP (PR-AUC) por fold")
axes[1].set_ylabel("Δ AP frente al HGB (mismo fold)")
axes[1].axhline(0, color="#999999", lw=0.8, zorder=1)
for v in (0.002, -0.005):
    axes[1].axhline(v, color="#555555", lw=0.8, ls="--", zorder=1)
for ax, l in zip(axes, "ab"):
    ax.set_xticks(range(len(orden)), etiq, fontsize=7)
    ax.tick_params(axis="x", rotation=0)
    panel_letter(ax, l)
fig.savefig("fig_mc_comparacion_modelos.png")
check_figure(fig, "fig_mc_comparacion_modelos.png", final_width_in=7.2, min_pt=7)
plt.close(fig)

# ============================================================================
# Celda 45 · 17:42 · 0.6 s
# Redibujar la figura con etiquetas legibles
# ============================================================================
import os, numpy as np, pandas as pd
try:
    exec(open(os.environ["CS_PLUGINS"] + "/claude-science/skills/sci-core-figure-style/kernel.py", "rb").read())
except (KeyError, OSError):
    print("figure helpers not loaded")
import matplotlib.pyplot as plt
fe = pd.read_csv("/home/claude/proyecto_ml_diabetes_readmision/results/fe_cv_25folds.csv")
mc = pd.read_csv("mc/mc_cv_25folds.csv")
ref = fe[(fe.conjunto == "compacto") & fe.modelo.isin(["HGB", "LR"])]
lre = fe[(fe.conjunto == "enriquecido") & (fe.modelo == "LR")].assign(modelo="LR_enr")
todo = pd.concat([ref, lre, mc])
orden = ["LR", "LR_enr", "EBM_i0", "EBM_i3", "EBM_i10", "HGB", "CatBoost"]
etiq = {"LR": "Logística (24)", "LR_enr": "Logística enriq. (35)", "EBM_i0": "EBM sin interacc.", "EBM_i3": "EBM 3 interacc.",
        "EBM_i10": "EBM 10 interacc.", "HGB": "HGB (referencia)", "CatBoost": "CatBoost"}
base = todo[todo.modelo == "HGB"].set_index(["semilla", "fold"]).pr_auc
ap = {m: todo[todo.modelo == m].set_index(["semilla", "fold"]).pr_auc.loc[base.index].values for m in orden}
apply_figure_style(sizes=(9, 8, 7))
# Shows: Comparación de modelos: AP por fold (25) y diferencia pareada con el HGB, 7 modelos. CatBoost +0,0087 (24/25 folds); EBM entre −0,0195 y −0,0160; logística −0,0234 y −0,0193.
# Changed: etiquetas del eje más cortas e inclinadas; el panel b ya no tiene columna vacía para el HGB.
# Methods:
# 1. Train sin test, conjunto compacto de 24 variables (logística enriquecida: 35), mismos 25 folds agrupados por paciente.
# 2. Cada modelo con la configuración elegida en una búsqueda con 3 folds agrupados; sin early stopping por filas.
# 3. Panel a: AP (PR-AUC) de validación de cada fold; trazo negro = media.
# 4. Panel b: AP del modelo menos AP del HGB en el mismo fold (diferencia pareada); trazo negro = media.
# 5. Líneas discontinuas: +0,002 (regla para sustituir al HGB) y −0,005 (margen pre-registrado para la EBM).
fig, axes = plt.subplots(1, 2, figsize=(7.1, 3.2), layout="constrained")
col = {"CatBoost": "#C44E52", "HGB": "#4C72B0"}
for ax, mods, resta in ((axes[0], orden, False), (axes[1], [m for m in orden if m != "HGB"], True)):
    for i, m in enumerate(mods):
        vals = ap[m] - base.values if resta else ap[m]
        x = i + np.linspace(-0.2, 0.2, 25)[np.argsort(np.argsort(vals))]
        ax.scatter(x, vals, s=8, color=col.get(m, "#7F7F7F"), alpha=0.7, linewidths=0, zorder=2)
        ax.plot([i - 0.3, i + 0.3], [vals.mean()] * 2, color="black", lw=1.6, zorder=3)
    ax.set_xticks(range(len(mods)), [etiq[m] for m in mods], rotation=35, ha="right")
axes[0].set_ylabel("AP (PR-AUC) por fold")
axes[1].set_ylabel("Δ AP frente al HGB (mismo fold)")
axes[1].axhline(0, color="#999999", lw=0.8, zorder=1)
for v in (0.002, -0.005):
    axes[1].axhline(v, color="#555555", lw=0.8, ls="--", zorder=1)
for ax, l in zip(axes, "ab"):
    panel_letter(ax, l)
fig.savefig("fig_mc_comparacion_modelos.png")
check_figure(fig, "fig_mc_comparacion_modelos.png", final_width_in=7.2, min_pt=7)
plt.close(fig)

