"""REGISTRO HISTÓRICO de celdas de Claude Science — 3_caracteristicas

Fase de ingeniería de características (26-27-dic-2026), pipeline actual.
Las celdas 27 y 34 llaman al script experimento.py de esta carpeta; el resto
son comprobaciones que no estaban en ningún script: orden cronológico de
encounter_id, descriptiva, replicación del EDA en solo train, figura,
conciliación de pares y comparación de la reejecución desde cero.
La celda 32 falló (fallo del generador de folds, corregido en el script).

Qué es este fichero
-------------------
Copia LITERAL (sin modificar la lógica) de las celdas 24–35 del registro de
Claude Science (notebook.ipynb de la sesión de cómputo), en el orden en que se
ejecutaron. Las rutas absolutas (/home/claude/..., /mnt/user-data/...,
$CS_WORKDIR/.cache) son las de aquella máquina, y las celdas dependen de
variables creadas por celdas anteriores del mismo kernel, así que este fichero
NO se puede ejecutar de principio a fin tal cual: es un registro para leer,
auditar y, si hace falta, adaptar.

ESTADO DE REPRODUCIBILIDAD: código RECUPERADO. Ver docs/REGISTRO_EXPERIMENTOS.md.
"""

# ============================================================================
# Celda 24 · 09:27 · 0.0 s
# Ver estado del kernel y caché
# ============================================================================
import os, glob
w=os.environ["CS_WORKDIR"]; print(w, os.getcwd())
print(sorted(glob.glob(w+"/.cache/*"))[:40])
print([p for p in glob.glob(w+"/**/*.csv",recursive=True) if "diabetic" in p or "IDS" in p][:10])
print('X' in globals())

# ============================================================================
# Celda 25 · 09:29 · 8.0 s
# Verificar encounter_id como orden cronológico (solo train)
# ============================================================================
import sys, os, pickle, numpy as np, pandas as pd
REPO="/home/claude/proyecto_ml_diabetes_readmision"; sys.path.insert(0,f"{REPO}/src")
import diabetes_readmision.variables as V, diabetes_readmision.modeling as M
UP="/mnt/user-data/uploads/diabetes-readmision/data/raw"
CACHE=os.path.join(os.environ["CS_WORKDIR"],".cache")
raw=pd.read_csv(f"{UP}/diabetic_data.csv", na_values=None, keep_default_na=False)
limpio=M.cargar_dataset_modelado(f"{UP}/diabetic_data.csv", f"{UP}/IDS_mapping.csv")
pac_test=M.separar_test(limpio)
assert np.array_equal(pac_test, np.sort(pd.read_csv(f"{REPO}/splits/test_patient_nbr.csv").patient_nbr.to_numpy()))
train,_=M.dividir(limpio,pac_test)
folds=pickle.load(open(f"{CACHE}/folds_5x5.pkl","rb"))
print(limpio.shape, train.shape, len(folds))
# --- Chronology checks on TRAIN patients only (raw, before exclusions)
r=raw[~raw.patient_nbr.isin(pac_test)].copy()
edad_ord={f"[{10*i}-{10*(i+1)})":i for i in range(10)}
r["edad_n"]=r.age.map(edad_ord)
def chequeos(df, orden):
    d=df.assign(_o=orden).sort_values(["patient_nbr","_o"])
    g=d.groupby("patient_nbr")
    prev_age=g.edad_n.shift(); prev_lab=g.readmitted.shift(); es_ult=g._o.transform("max")==d._o
    m=prev_age.notna()
    out={"pares":int(m.sum()),
         "edad_decrece_%":100*(d.edad_n[m]<prev_age[m]).mean(),
         "no_ultimos_con_NO_%":100*(d.readmitted[~es_ult]=="NO").mean(),
         "ultimos_con_NO_%":100*(d.readmitted[es_ult & (g._o.transform("size")>1)]=="NO").mean(),
         "inpatient>=1_si_prev<30_%":100*(d.number_inpatient[prev_lab=="<30"]>=1).mean(),
         "inpatient>=1_si_prev>30_%":100*(d.number_inpatient[prev_lab==">30"]>=1).mean(),
         "inpatient>=1_sin_previo_%":100*(d.number_inpatient[prev_lab.isna()]>=1).mean()}
    return out
rng=np.random.default_rng(0)
res=pd.DataFrame({"encounter_id":chequeos(r, r.encounter_id.to_numpy()),
                  "orden_aleatorio":chequeos(r, rng.permutation(len(r)))})
print(res.round(2))
res.to_csv("fe_verificacion_orden_encounter_id.csv")

# ============================================================================
# Celda 26 · 09:30 · 0.9 s
# Construir dataset enriquecido y descriptiva en train
# ============================================================================
import importlib, diabetes_readmision.variables as V, diabetes_readmision.features as F
importlib.reload(V); importlib.reload(F)
mh=pickle.load(open(f"{CACHE}/mejores_hiperparametros.pkl","rb")); print(mh)
raw_full=pd.read_csv(f"{UP}/diabetic_data.csv")
enr=F.anadir_caracteristicas(limpio, raw_full)
assert (enr.encounter_id.values==limpio.encounter_id.values).all()
trE,_=M.dividir(enr,pac_test)
assert (trE.encounter_id.values==train.encounter_id.values).all()
desc=pd.DataFrame({"media_o_%>0":[(trE[c]>0).mean()*100 for c in F.NUEVAS],
                   "tasa_reingreso_si>0":[trE.loc[trE[c]>0,V.TARGET].mean()*100 for c in F.NUEVAS],
                   "tasa_reingreso_si=0":[trE.loc[trE[c]==0,V.TARGET].mean()*100 for c in F.NUEVAS]},index=F.NUEVAS)
print(desc.round(2)); print("corr reingreso_precoz_previo vs number_inpatient>0:",
  pd.crosstab(trE.reingreso_precoz_previo, trE.number_inpatient>0, normalize="index").round(3))
desc.to_csv("fe_descriptiva_train.csv")

# ============================================================================
# Celda 27 · 09:31 · 31 min
# Experimento FE: 15 combinaciones x 25 folds
# ============================================================================
import sys, importlib
sys.path.insert(0, f"{REPO}/experiments")
import fe_config, fe_experimento as FE
importlib.reload(fe_config); importlib.reload(FE)
trainE = FE.cargar_train(UP)
assert (trainE.encounter_id.values == train.encounter_id.values).all()
f0 = next(iter(M.folds_cv(trainE)))
assert np.array_equal(f0[3], folds[0][3])
print("plan:", len(FE.plan()), "combinaciones x 25 folds")
cv = FE.evaluar(trainE, folds, f"{CACHE}/fe_cv_25folds.csv")
res, de = FE.resumir(cv)
cv.to_csv("fe_cv_25folds.csv", index=False); res.to_csv("fe_resumen.csv"); de.to_csv("fe_deltas.csv", index=False)
print(de.round(4).to_string())

# ============================================================================
# Celda 28 · 09:31 · 1.8 s
# Replicar en solo-train las decisiones del EDA que miraban el target
# ============================================================================
import sys, numpy as np, pandas as pd
from scipy.stats import chi2_contingency, mannwhitneyu
REPO="/home/claude/proyecto_ml_diabetes_readmision"; sys.path.insert(0,f"{REPO}/src")
UP="/mnt/user-data/uploads/diabetes-readmision/data/raw"
raw=pd.read_csv(f"{UP}/diabetic_data.csv")
pac_test=pd.read_csv(f"{REPO}/splits/test_patient_nbr.csv").patient_nbr
r=raw[~raw.patient_nbr.isin(pac_test)].copy()   # SOLO pacientes de train
r["y"]=(r.readmitted=="<30").astype(int)
from diabetes_readmision.eda_utils import agrupar_icd9
def cramer(a,b):
    t=pd.crosstab(a,b); c=chi2_contingency(t)[0]; n=t.values.sum()
    return np.sqrt(c/(n*(min(t.shape)-1)))
out=[]
w=r.weight=="?"
out.append(("Tasa <30 con weight presente / ausente (%)", f"{100*r.y[~w].mean():.2f} / {100*r.y[w].mean():.2f}", "11,17 / 11,16"))
for col,txt in [("A1Cresult","A1Cresult"),("max_glu_serum","max_glu_serum")]:
    m=r[col].notna()&(r[col]!="None")
    out.append((f"Tasa <30 con {txt} medido / no medido (%)", f"{100*r.y[m].mean():.2f} / {100*r.y[~m].mean():.2f}", "ver notebook"))
rk=r.groupby("patient_nbr").encounter_id.rank(method="first")-1
cat=pd.cut(rk,[-1,0,1,2,1e9],labels=["0","1","2","3+"])
out.append(("Tasa <30 por nº encuentros previos 0/1/2/3+ (%)", " / ".join(f"{100*v:.1f}" for v in r.y.groupby(cat,observed=True).mean()), "ver notebook"))
out.append(("V de Cramér medical_specialty", f"{cramer(r.medical_specialty,r.y):.3f}", "0,058"))
out.append(("V de Cramér insulin", f"{cramer(r.insulin,r.y):.3f}", "0,043"))
u=mannwhitneyu(r.number_inpatient[r.y==1], r.number_inpatient[r.y==0])
n1,n0=(r.y==1).sum(),(r.y==0).sum(); rrb=2*u.statistic/(n1*n0)-1
out.append(("r rango-biserial number_inpatient", f"{rrb:.3f}", "0,21"))
for d in ["diag_1","diag_2","diag_3"]:
    g=r[d].apply(agrupar_icd9); t=pd.crosstab(g,r.y)
    out.append((f"{d}_grupo: p chi² / V de Cramér", f"{chi2_contingency(t)[1]:.1e} / {cramer(g,r.y):.3f}", "p≈0 / ver notebook"))
tab=pd.DataFrame(out,columns=["Estadístico del EDA que miraba el target","Solo train (ahora)","Dataset completo (notebook 01)"])
print(tab.to_string(index=False)); print("filas train raw:",len(r))
tab.to_csv("eda_replicacion_solo_train.csv",index=False)

# ============================================================================
# Celda 29 · 09:32 · 1.0 s
# p-valor de la ausencia de weight en train
# ============================================================================
import numpy as np, pandas as pd
from scipy.stats import chi2_contingency
raw=pd.read_csv("/mnt/user-data/uploads/diabetes-readmision/data/raw/diabetic_data.csv")
pac_test=pd.read_csv("/home/claude/proyecto_ml_diabetes_readmision/splits/test_patient_nbr.csv").patient_nbr
r=raw[~raw.patient_nbr.isin(pac_test)]; y=(r.readmitted=="<30"); w=r.weight!="?"
t=pd.crosstab(w,y); print("n con weight:",w.sum(),"p chi2:",chi2_contingency(t)[1])

# ============================================================================
# Celda 30 · 10:03 · 0.3 s
# Figura de ganancias pareadas de AP por conjunto
# ============================================================================
import os
try:
    exec(open(os.environ["CS_PLUGINS"] + "/claude-science/skills/sci-core-figure-style/kernel.py", "rb").read())
except (KeyError, OSError):
    print("figure helpers not loaded")
import matplotlib.pyplot as plt
apply_figure_style(sizes=(9, 8, 7))
cv = pd.read_csv("fe_cv_25folds.csv")
orden = ["compacto+trayectoria", "compacto+complicaciones_dm", "compacto+comorbilidades", "enriquecido", "completo"]
etiq = ["+ trayectoria", "+ complicaciones DM", "+ comorbilidades", "enriquecido (35)", "completo (49)"]
deltas = {}
for mod in ["HGB", "LR"]:
    b = cv[(cv.modelo == mod) & (cv.conjunto == "compacto")].set_index(["semilla", "fold"]).pr_auc
    deltas[mod] = [cv[(cv.modelo == mod) & (cv.conjunto == c)].set_index(["semilla", "fold"]).pr_auc.loc[b.index].values - b.values for c in orden]
    print(mod, [f"{np.median(d):+.4f} ({(d>0).sum()}/25)" for d in deltas[mod]])
# Shows: Ganancia de AP frente al compacto: puntos por fold (25) para 5 conjuntos, paneles HGB y regresión logística. HGB: mediana entre −0,0002 y +0,0014; LR: el enriquecido mejora en 24/25 folds.
# Methods:
# 1. Train sin test, 25 folds (5 semillas x 5 folds agrupados por paciente), mismo pipeline sin fuga.
# 2. Cada conjunto se entrena con la configuración fijada (HGB optimizado; regresión logística L2, C=1).
# 3. Para cada fold se resta la AP (PR-AUC) del conjunto compacto de 24 variables: diferencia pareada.
# 4. Puntos: los 25 folds; trazo negro: mediana; línea discontinua: umbral pre-registrado de +0,002.
fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.9), sharey=True, layout="constrained")
for ax, mod, nombre, letra in zip(axes, ["HGB", "LR"], ["HistGradientBoosting (principal)", "Regresión logística"], "ab"):
    for i, d in enumerate(deltas[mod]):
        x = i + np.linspace(-0.18, 0.18, len(d))[np.argsort(np.argsort(d))]
        ax.scatter(x, d, s=10, color="#4C72B0", alpha=0.7, linewidths=0, zorder=2)
        ax.plot([i - 0.28, i + 0.28], [np.median(d)] * 2, color="black", lw=1.8, zorder=3)
        ax.text(i, 0.0082, f"{(d > 0).sum()}/25", ha="center", fontsize=7, color="#444444")
    ax.axhline(0, color="#999999", lw=0.8, zorder=1)
    ax.axhline(0.002, color="#C44E52", lw=0.9, ls="--", zorder=1)
    ax.set_xticks(range(len(orden)), etiq, rotation=30, ha="right")
    ax.set_title(nombre)
    ax.set_ylim(-0.0055, 0.0092)
    panel_letter(ax, letra)
axes[0].set_ylabel("Δ AP frente al compacto (24)")
axes[1].text(4.45, 0.0021, "umbral +0,002", color="#C44E52", fontsize=7, ha="right", va="bottom")
fig.savefig("fig_fe_delta_ap.png")
check_figure(fig, "fig_fe_delta_ap.png", final_width_in=7.2, min_pt=7)
plt.close(fig)

# ============================================================================
# Celda 31 · 10:03 · 0.2 s
# Redibujar la figura sin texto sobre datos
# ============================================================================
# Shows: Ganancia de AP frente al compacto: puntos por fold (25) para 5 conjuntos, paneles HGB y regresión logística. Medianas HGB entre −0,0006 y +0,0013; LR: el enriquecido mejora en 24/25 folds.
# Changed: sin texto sobre la línea del umbral (va en el pie); figura algo más estrecha.
# Methods:
# 1. Train sin test, 25 folds (5 semillas x 5 folds agrupados por paciente), mismo pipeline sin fuga.
# 2. Cada conjunto se entrena con la configuración fijada (HGB optimizado; regresión logística L2, C=1).
# 3. Para cada fold se resta la AP (PR-AUC) del conjunto compacto de 24 variables: diferencia pareada.
# 4. Puntos: los 25 folds; trazo negro: mediana; línea discontinua roja: umbral pre-registrado de +0,002.
apply_figure_style(sizes=(9, 8, 7))
fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.9), sharey=True, layout="constrained")
for ax, mod, nombre, letra in zip(axes, ["HGB", "LR"], ["HistGradientBoosting (principal)", "Regresión logística"], "ab"):
    for i, d in enumerate(deltas[mod]):
        x = i + np.linspace(-0.18, 0.18, len(d))[np.argsort(np.argsort(d))]
        ax.scatter(x, d, s=10, color="#4C72B0", alpha=0.7, linewidths=0, zorder=2)
        ax.plot([i - 0.28, i + 0.28], [np.median(d)] * 2, color="black", lw=1.8, zorder=3)
        ax.text(i, 0.0082, f"{(d > 0).sum()}/25", ha="center", fontsize=7, color="#444444")
    ax.axhline(0, color="#999999", lw=0.8, zorder=1)
    ax.axhline(0.002, color="#C44E52", lw=0.9, ls="--", zorder=1)
    ax.set_xticks(range(len(orden)), etiq, rotation=30, ha="right")
    ax.set_title(nombre)
    ax.set_ylim(-0.0055, 0.0092)
    panel_letter(ax, letra)
axes[0].set_ylabel("Δ AP frente al compacto (24)")
fig.savefig("fig_fe_delta_ap.png")
check_figure(fig, "fig_fe_delta_ap.png", final_width_in=7.2, min_pt=7)
plt.close(fig)

# ============================================================================
# Celda 32 · 09:16 · failed after 1 min 5 s
# Reejecución desde cero del experimento FE (sin caché)
# ============================================================================
import runpy, sys, os, time, shutil
out = os.path.abspath("repro_fe_20261227")
if os.path.exists(out): shutil.rmtree(out)
os.makedirs(out)
t0 = time.time()
sys.argv = ["fe_experimento.py", "/mnt/user-data/uploads/diabetes-readmision/data/raw", out]
runpy.run_path("/home/claude/proyecto_ml_diabetes_readmision/experiments/fe_experimento.py", run_name="__main__")
print("minutos:", round((time.time() - t0) / 60, 1))

# ============================================================================
# Celda 33 · 09:16 · 2.8 s
# Conciliar nº de pares y comprobar cobertura de folds
# ============================================================================
import sys, numpy as np, pandas as pd
REPO="/home/claude/proyecto_ml_diabetes_readmision"; sys.path.insert(0,f"{REPO}/src")
import diabetes_readmision.modeling as M
UP="/mnt/user-data/uploads/diabetes-readmision/data/raw"
raw=pd.read_csv(f"{UP}/diabetic_data.csv")
pac_test=set(pd.read_csv(f"{REPO}/splits/test_patient_nbr.csv").patient_nbr)
r=raw[~raw.patient_nbr.isin(pac_test)]
limpio=M.cargar_dataset_modelado(f"{UP}/diabetic_data.csv", f"{UP}/IDS_mapping.csv")
tr=limpio[~limpio.patient_nbr.isin(pac_test)]
a=(len(r), r.patient_nbr.nunique()); b=(len(tr), tr.patient_nbr.nunique())
print("crudo train: encuentros, pacientes, pares =", a, a[0]-a[1])
print("limpio train: encuentros, pacientes, pares =", b, b[0]-b[1])
quitadas=r[~r.encounter_id.isin(tr.encounter_id)]
pac_desap=set(r.patient_nbr)-set(tr.patient_nbr)
print("filas excluidas en limpieza:", len(quitadas), "| pacientes que desaparecen enteros:", len(pac_desap))
print("excluidas por discharge (muerte/hospicio):", quitadas.discharge_disposition_id.isin([11,13,14,19,20,21]).sum(),
      "| por gender inválido:", (quitadas.gender=="Unknown/Invalid").sum())
# cobertura de folds en los resultados guardados
cv=pd.read_csv(f"{REPO}/results/fe_cv_25folds.csv")
cob=cv.groupby(["modelo","conjunto"]).apply(lambda d: d[["semilla","fold"]].drop_duplicates().shape[0]).rename("folds")
print(cob.to_string())
pd.DataFrame({"conjunto":["crudo (antes de exclusiones)","limpio (dataset de modelado)"],
              "encuentros":[a[0],b[0]],"pacientes":[a[1],b[1]],"pares_consecutivos":[a[0]-a[1],b[0]-b[1]]}).to_csv("fe_conciliacion_pares.csv",index=False)
for m in ["interpret","catboost","xgboost","lightgbm"]:
    try: __import__(m); print(m,"disponible")
    except ImportError: print(m,"NO instalado")
import os; print("núcleos:", os.cpu_count())

# ============================================================================
# Celda 34 · 09:18 · 31 min
# Reejecución desde cero del experimento FE (script corregido)
# ============================================================================
import runpy, sys, os, time, shutil
out = os.path.abspath("repro_fe_20261227")
if os.path.exists(out): shutil.rmtree(out)
os.makedirs(out)
t0 = time.time()
sys.argv = ["fe_experimento.py", "/mnt/user-data/uploads/diabetes-readmision/data/raw", out]
runpy.run_path("/home/claude/proyecto_ml_diabetes_readmision/experiments/fe_experimento.py", run_name="__main__")
print("minutos:", round((time.time() - t0) / 60, 1))

# ============================================================================
# Celda 35 · 09:50 · 0.2 s
# Comparar reejecución con resultados guardados
# ============================================================================
import pandas as pd, numpy as np
a=pd.read_csv("/home/claude/proyecto_ml_diabetes_readmision/results/fe_cv_25folds.csv")
b=pd.read_csv("repro_fe_20261227/fe_cv_25folds.csv")
k=["modelo","conjunto","semilla","fold"]
m=a.merge(b,on=k,suffixes=("_orig","_repro"),how="outer",indicator=True)
print("filas:",len(a),len(b),"| emparejadas:",(m._merge=="both").sum())
met=["pr_auc","roc_auc","pr_auc_train","recall_cap","precision_cap","brier","pendiente_cal","ece"]
dif=pd.DataFrame({c:[np.abs(m[c+"_orig"]-m[c+"_repro"]).max()] for c in met},index=["max |orig − repro|"]).T
print(dif.to_string())
dif.to_csv("fe_reproducibilidad.csv")

