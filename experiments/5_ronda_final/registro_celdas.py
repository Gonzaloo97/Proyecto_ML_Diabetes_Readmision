"""REGISTRO HISTÓRICO de celdas de Claude Science — 5_ronda_final

Última ronda (27-dic-2026), pipeline actual: piloto, diagnóstico y revisión
de SMOTENC, ejecución de experimento.py y figura global. La celda 46 (piloto)
falló al final por una llamada de diagnóstico, después de imprimir los tiempos.

Qué es este fichero
-------------------
Copia LITERAL (sin modificar la lógica) de las celdas 46–51 del registro de
Claude Science (notebook.ipynb de la sesión de cómputo), en el orden en que se
ejecutaron. Las rutas absolutas (/home/claude/..., /mnt/user-data/...,
$CS_WORKDIR/.cache) son las de aquella máquina, y las celdas dependen de
variables creadas por celdas anteriores del mismo kernel, así que este fichero
NO se puede ejecutar de principio a fin tal cual: es un registro para leer,
auditar y, si hace falta, adaptar.

ESTADO DE REPRODUCIBILIDAD: código RECUPERADO. Ver docs/REGISTRO_EXPERIMENTOS.md.
"""

# ============================================================================
# Celda 46 · 18:42 · failed after 2 min 29 s
# Piloto de tiempos en un fold para estimar el coste
# ============================================================================
import sys, os, time, numpy as np, pandas as pd
REPO="/home/claude/proyecto_ml_diabetes_readmision"
for p in (f"{REPO}/src", f"{REPO}/experiments"): sys.path.insert(0, p)
import diabetes_readmision.variables as V, diabetes_readmision.modeling as M
import ur_modelos as U
from sklearn.metrics import average_precision_score
UP="/mnt/user-data/uploads/diabetes-readmision/data/raw"
limpio=M.cargar_dataset_modelado(f"{UP}/diabetic_data.csv", f"{UP}/IDS_mapping.csv")
train,_=M.dividir(limpio, M.separar_test(limpio))
folds=list(M.folds_cv(train)); y=train[V.TARGET].to_numpy()
s,k,itr,iva=folds[0]; Xtr,Xva=train.iloc[itr][U.COLS],train.iloc[iva][U.COLS]
cand=[("CB one-hot interno",U.catboost_onehot_interno(s)),("CB one-hot externo",U.catboost_onehot_externo(s)),
      ("XGB Afridi ninguna",U.xgboost(s,"ninguna")),("XGB Afridi peso",U.xgboost(s,"peso")),
      ("XGB Afridi SMOTENC",U.xgboost(s,"smotenc")),("CB nativo + SMOTENC",U.catboost_nativo(s,smote=True))]
for n,pipe in cand:
    t=time.time(); pipe.fit(Xtr,y[itr]); tf=time.time()-t
    p=pipe.predict_proba(Xva)[:,1]
    print(f"{n:22s} fit {tf:5.0f}s  AP={average_precision_score(y[iva],p):.4f}  media p={p.mean():.3f}", flush=True)
# filas tras SMOTENC y comprobación de tipos
from imblearn.pipeline import Pipeline
pre=U.xgboost(s,"smotenc")[:4]; Xr,yr=pre.fit_resample(Xtr,y[itr])
print("tras SMOTENC:", Xr.shape, "tasa positivos", yr.mean().round(3), "| edad enteros:", np.allclose(Xr.age, Xr.age.round()),
      "| categorías nuevas en race:", set(Xr.race)-set(Xtr.race.fillna("Desconocida")))

# ============================================================================
# Celda 47 · 18:45 · 33 s
# Diagnóstico de los artefactos de SMOTENC
# ============================================================================
import sys, numpy as np, pandas as pd
REPO="/home/claude/proyecto_ml_diabetes_readmision"
for p in (f"{REPO}/src", f"{REPO}/experiments"): sys.path.insert(0, p)
import diabetes_readmision.variables as V, diabetes_readmision.modeling as M
import ur_modelos as U
from sklearn.metrics import roc_auc_score, average_precision_score
from xgboost import XGBClassifier
UP="/mnt/user-data/uploads/diabetes-readmision/data/raw"
limpio=M.cargar_dataset_modelado(f"{UP}/diabetic_data.csv", f"{UP}/IDS_mapping.csv")
train,_=M.dividir(limpio, M.separar_test(limpio))
folds=list(M.folds_cv(train)); y=train[V.TARGET].to_numpy()
s,k,itr,iva=folds[0]; Xtr=train.iloc[itr][U.COLS]
pre=U.xgboost(s,"smotenc")
Xn=pre.named_steps["nativo"].fit_transform(pre.named_steps["raras"].fit_transform(Xtr))
Xr,yr=pre.named_steps["smotenc"].fit_resample(Xn,y[itr])
Xr=pre.named_steps["redondeo"].fit_transform(Xr)
n0=len(Xn); sint=np.r_[np.zeros(n0,bool),np.ones(len(Xr)-n0,bool)]
print("filas reales",n0,"sintéticas",sint.sum(),"tasa positivos tras SMOTENC",yr.mean().round(3))
print("orden de columnas intacto:", list(Xr.columns)==list(Xn.columns))
# ¿se distinguen las positivas sintéticas de las reales?
pos=np.asarray(yr)==1
Xp=U.onehot_nativo().fit_transform(Xr[pos]); lab=sint[pos].astype(int)
idx=np.random.default_rng(0).permutation(len(lab)); half=len(idx)//2
clf=XGBClassifier(n_estimators=200,max_depth=5,learning_rate=0.1,n_jobs=2).fit(Xp[idx[:half]],lab[idx[:half]])
print("AUC real vs sintética (positivas):", round(roc_auc_score(lab[idx[half:]],clf.predict_proba(Xp[idx[half:]])[:,1]),3))
# comparar distribuciones
for c in ["number_inpatient","n_encuentros_previos","time_in_hospital","num_medications"]:
    print(c,"real+ media",round(Xn.loc[y[itr]==1,c].mean(),2),"| sintética media",round(Xr.loc[sint,c].mean(),2))
for c in ["discharge_disposition_id","medical_specialty"]:
    r=Xn.loc[y[itr]==1,c].value_counts(normalize=True).head(3).round(3).to_dict(); t=Xr.loc[sint,c].value_counts(normalize=True).head(3).round(3).to_dict()
    print(c,"real+",r,"| sint",t)

# ============================================================================
# Celda 48 · 18:56 · 1.1 s
# Leer cómo SMOTENC calcula las distancias
# ============================================================================
import sys, inspect, numpy as np, pandas as pd
REPO="/home/claude/proyecto_ml_diabetes_readmision"
for p in (f"{REPO}/src", f"{REPO}/experiments"): sys.path.insert(0, p)
import imblearn
from imblearn.over_sampling import SMOTENC
src = inspect.getsource(SMOTENC._fit_resample)
print(imblearn.__version__)
i = src.find("median"); print(src[max(0,i-900):i+600])

# ============================================================================
# Celda 49 · 18:57 · 56 s
# Diagnóstico SMOTENC ingenuo frente a cuidado
# ============================================================================
import sys, time, numpy as np, pandas as pd
REPO="/home/claude/proyecto_ml_diabetes_readmision"
for p in (f"{REPO}/src", f"{REPO}/experiments"): sys.path.insert(0, p)
import diabetes_readmision.variables as V, diabetes_readmision.modeling as M
import ur_modelos as U
from sklearn.metrics import roc_auc_score, average_precision_score
from xgboost import XGBClassifier
UP="/mnt/user-data/uploads/diabetes-readmision/data/raw"
limpio=M.cargar_dataset_modelado(f"{UP}/diabetic_data.csv", f"{UP}/IDS_mapping.csv")
train,_=M.dividir(limpio, M.separar_test(limpio))
folds=list(M.folds_cv(train)); y=train[V.TARGET].to_numpy()
s,k,itr,iva=folds[0]; Xtr,Xva=train.iloc[itr][U.COLS],train.iloc[iva][U.COLS]
prep=lambda X: U.FormatoNativo(U.COLS).fit_transform(U.M.AgrupadorRaras().fit(Xtr).transform(X))
Xn=prep(Xtr); yt=y[itr]
def sintetizar(modo):
    if modo=="ingenuo":
        Xr,yr=U.smotenc(s).fit_resample(Xn,yt); Xr=U.Redondeo().fit(Xn).transform(Xr)
    else:
        Xr,yr=U.SMOTENCCuidado(random_state=s).fit_resample(Xn,yt)
    return Xr.iloc[len(Xn):], Xr, np.asarray(yr)
real_pos=Xn[yt==1]; filas=[]
for modo in ["ingenuo","cuidado"]:
    S,Xr,yr=sintetizar(modo)
    r={"implementacion":modo}
    for c in ["number_inpatient","n_encuentros_previos","number_emergency","time_in_hospital","num_lab_procedures","age"]:
        r[f"media {c} (real+ {real_pos[c].mean():.2f})"]=round(S[c].mean(),2)
    for c in ["discharge_disposition_id","medical_specialty","payer_code","diag_1_grupo"]:
        a=real_pos[c].value_counts(normalize=True); b=S[c].value_counts(normalize=True)
        r[f"VT {c}"]=round(0.5*a.subtract(b,fill_value=0).abs().sum(),3)
    r["incoherentes A1C %"]=round(100*((S.A1Cresult!="No medido").astype(int)!=S.a1cresult_medido).mean(),2)
    r["incoherentes glucosa %"]=round(100*((S.max_glu_serum!="No medido").astype(int)!=S.max_glu_serum_medido).mean(),2)
    # discriminabilidad real vs sintética entre positivas
    Xp=pd.concat([real_pos,S]); lab=np.r_[np.zeros(len(real_pos)),np.ones(len(S))]
    Z=U.onehot_nativo().fit_transform(Xp); idx=np.random.default_rng(0).permutation(len(lab)); h=len(idx)//2
    clf=XGBClassifier(n_estimators=200,max_depth=5,learning_rate=0.1,n_jobs=2).fit(Z[idx[:h]],lab[idx[:h]])
    r["AUC real vs sintética"]=round(roc_auc_score(lab[idx[h:]],clf.predict_proba(Z[idx[h:]])[:,1]),3)
    filas.append(r)
diag=pd.DataFrame(filas).set_index("implementacion").T
print(diag.to_string()); diag.to_csv("ur_diagnostico_smotenc.csv")
# AP en el fold piloto con XGBoost Afridi
for est in ["ninguna","smotenc_ingenuo","smotenc","smotenc30"]:
    t=time.time(); p=U.xgboost(s,est).fit(Xtr,yt).predict_proba(Xva)[:,1]
    print(f"XGB {est:16s} AP={average_precision_score(y[iva],p):.4f} media p={p.mean():.3f} ({time.time()-t:.0f}s)", flush=True)

# ============================================================================
# Celda 50 · 18:59 · 59 min
# Última ronda: ablación CatBoost, XGBoost y SMOTENC en 25 folds
# ============================================================================
import runpy, sys, os, time
t0 = time.time()
sys.argv = ["ur_experimento.py", "/mnt/user-data/uploads/diabetes-readmision/data/raw", os.path.abspath("ur")]
runpy.run_path("/home/claude/proyecto_ml_diabetes_readmision/experiments/ur_experimento.py", run_name="__main__")
print("minutos:", round((time.time() - t0) / 60, 1))

# ============================================================================
# Celda 51 · 20:00 · 0.7 s
# Tabla y figura de la comparación global de modelos
# ============================================================================
import os, numpy as np, pandas as pd
try:
    exec(open(os.environ["CS_PLUGINS"] + "/claude-science/skills/sci-core-figure-style/kernel.py", "rb").read())
except (KeyError, OSError):
    print("figure helpers not loaded")
import matplotlib.pyplot as plt
R="/home/claude/proyecto_ml_diabetes_readmision/results"
ur=pd.read_csv("ur/ur_cv_25folds.csv"); mc=pd.read_csv(f"{R}/mc/mc_cv_25folds.csv"); fe=pd.read_csv(f"{R}/fe_cv_25folds.csv")
ref=fe[((fe.modelo.isin(["HGB","LR"]))&(fe.conjunto=="compacto"))|((fe.modelo=="LR")&(fe.conjunto=="enriquecido"))].copy()
ref["modelo"]=ref.modelo.where(ref.conjunto=="compacto","LR_enriquecida")
mc["modelo"]=mc.modelo.replace({"CatBoost":"CB_nativo"})
todo=pd.concat([ref,mc,ur],ignore_index=True)
t=todo.groupby("modelo").agg(AP=("pr_auc","mean"),AP_sd=("pr_auc","std"),ROC=("roc_auc","mean"),recall20=("recall_cap","mean"),
    prec20=("precision_cap","mean"),pendiente=("pendiente_cal","mean"),ECE=("ece","mean"),brier=("brier","mean"),
    brecha=("brecha_train_val","mean"),t_fit=("t_fit_s","mean")).sort_values("AP",ascending=False)
pd.set_option("display.width",250); print(t.round(4).to_string()); t.round(4).to_csv("ur/comparacion_global.csv")
base=todo[todo.modelo=="CB_nativo"].set_index(["semilla","fold"]).pr_auc
nombres={"CB_nativo":"CatBoost nativo (ref.)","CB_onehot_interno":"CatBoost one-hot interno","CB_onehot_externo":"CatBoost one-hot externo",
 "HGB":"HGB optimizado","XGB_afridi_ninguna":"XGBoost Afridi","XGB_afridi_peso":"XGBoost Afridi + pesos","EBM_i3":"EBM 3 interacc.",
 "EBM_i10":"EBM 10 interacc.","EBM_i0":"EBM sin interacc.","LR_enriquecida":"Logística enriq.","LR":"Logística",
 "XGB_afridi_smotenc30":"XGBoost + SMOTENC 0,3","CB_nativo_smotenc":"CatBoost + SMOTENC 1:1","XGB_afridi_smotenc":"XGBoost + SMOTENC 1:1",
 "XGB_afridi_smotenc_ingenuo":"XGBoost + SMOTENC ingenuo"}
orden=[m for m in t.index if m!="CB_nativo"]
apply_figure_style(sizes=(9,8,7))
# Shows: Comparación global: diferencia de AP con CatBoost nativo por fold (25) para 14 modelos. Ninguno mejora a CatBoost; one-hot −0,004/−0,005, HGB −0,009, SMOTENC entre −0,05 y −0,10.
# Methods:
# 1. Train sin test, conjunto compacto de 24 variables (logística enriquecida: 35), mismos 25 folds agrupados por paciente.
# 2. Cada modelo con su configuración fijada; preprocesado y SMOTENC solo dentro del train de cada fold; sin recalibrar.
# 3. Para cada fold, AP (PR-AUC) del modelo menos AP de CatBoost nativo en ese mismo fold.
# 4. Puntos: los 25 folds; trazo negro: media; línea discontinua: +0,002 (umbral para sustituir a CatBoost).
fig,ax=plt.subplots(figsize=(7.0,4.6),layout="constrained")
for i,m in enumerate(orden[::-1]):
    d=todo[todo.modelo==m].set_index(["semilla","fold"]).pr_auc.loc[base.index].values-base.values
    yy=i+np.linspace(-0.22,0.22,25)[np.argsort(np.argsort(d))]
    c="#C44E52" if "smotenc" in m else ("#4C72B0" if m.startswith("CB") else "#7F7F7F")
    ax.scatter(d,yy,s=8,color=c,alpha=0.7,linewidths=0,zorder=2)
    ax.plot([d.mean()]*2,[i-0.32,i+0.32],color="black",lw=1.6,zorder=3)
ax.set_yticks(range(len(orden)),[nombres[m] for m in orden[::-1]])
ax.axvline(0,color="#999999",lw=0.8,zorder=1); ax.axvline(0.002,color="#555555",lw=0.8,ls="--",zorder=1)
ax.set_xlabel("Δ AP frente a CatBoost nativo (mismo fold)")
ax.grid(axis="x",color="#E5E5E5",lw=0.5,zorder=0)
fig.savefig("fig_ur_comparacion_global.png")
check_figure(fig,"fig_ur_comparacion_global.png",final_width_in=7.2,min_pt=7)
plt.close(fig)

