"""Última comparación de modelos: EBM y CatBoost frente a HGB y LR.

Uso:
  python experiments/mc_experimento.py buscar  RUTA_RAW SALIDA
  python experiments/mc_experimento.py evaluar RUTA_RAW SALIDA
  python experiments/mc_experimento.py resumir RUTA_RAW SALIDA

RUTA_RAW contiene diabetic_data.csv e IDS_mapping.csv. Escribe en SALIDA:
  mc_busqueda_<modelo>.csv   todas las configuraciones probadas (cv_results_)
  mc_elegidas.json           configuración elegida por modelo
  mc_cv_25folds.csv          métricas por fold de las configuraciones elegidas
  mc_resumen.csv, mc_deltas.csv, mc_entorno.json
"""
import json, os, sys, time, platform
import numpy as np, pandas as pd
from sklearn.model_selection import RandomizedSearchCV, StratifiedGroupKFold

RAIZ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(RAIZ, "src")); sys.path.insert(0, os.path.join(RAIZ, "experiments"))
import diabetes_readmision.variables as V, diabetes_readmision.modeling as M
import mc_config as C, mc_modelos as MM
from fe_experimento import pendiente_calibracion, ece

COLS = list(V.COMPACTO)


def cargar_train(ruta_raw):
    limpio = M.cargar_dataset_modelado(f"{ruta_raw}/diabetic_data.csv", f"{ruta_raw}/IDS_mapping.csv")
    train, _ = M.dividir(limpio, M.separar_test(limpio))  # el test no se vuelve a tocar
    return train


def entorno():
    import sklearn, interpret, catboost
    return {"python": platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__,
            "scikit-learn": sklearn.__version__, "interpret": interpret.__version__,
            "catboost": catboost.__version__, "nucleos": os.cpu_count()}


def busquedas():
    out = {f"EBM_i{i}": (lambda i=i: MM.ebm(COLS, semilla=0, interactions=i), C.ESPACIO_EBM, C.N_ITER_EBM)
           for i in C.INTERACCIONES_EBM}
    out["CatBoost"] = (lambda: MM.catboost(COLS, semilla=0), C.ESPACIO_CATBOOST, C.N_ITER_CATBOOST)
    return out


def buscar(train, salida):
    y = train[V.TARGET].to_numpy(); g = train[V.GRUPO].to_numpy()
    cv = StratifiedGroupKFold(C.N_SPLITS_BUSQUEDA, shuffle=True, random_state=C.SEMILLA_CV_BUSQUEDA)
    elegidas = {}
    ruta_el = os.path.join(salida, "mc_elegidas.json")
    if os.path.exists(ruta_el):
        elegidas = json.load(open(ruta_el))
    for nombre, (fabrica, espacio, n_iter) in busquedas().items():
        if nombre in elegidas:
            continue
        t0 = time.time()
        rs = RandomizedSearchCV(fabrica(), espacio, n_iter=n_iter, scoring="average_precision", cv=cv,
                                random_state=C.SEMILLA_MUESTREO, n_jobs=1, refit=False, error_score="raise")
        rs.fit(train[COLS], y, groups=g)
        res = pd.DataFrame(rs.cv_results_).sort_values("rank_test_score")
        res.to_csv(os.path.join(salida, f"mc_busqueda_{nombre}.csv"), index=False)
        mejor = {k.replace("m__", ""): (v.item() if hasattr(v, "item") else v) for k, v in rs.best_params_.items()}
        elegidas[nombre] = {"params": mejor, "ap_busqueda": float(rs.best_score_), "minutos": (time.time() - t0) / 60}
        json.dump(elegidas, open(ruta_el, "w"), indent=2)
        print(f"{nombre}: AP búsqueda {rs.best_score_:.4f}  {mejor}  ({(time.time()-t0)/60:.1f} min)", flush=True)
    return elegidas


def fabricar(nombre, params, semilla):
    if nombre.startswith("EBM"):
        return MM.ebm(COLS, semilla=semilla, interactions=int(nombre.split("_i")[1]), **params)
    return MM.catboost(COLS, semilla=semilla, **params)


def evaluar(train, salida, nombres=None, folds=None):
    elegidas = json.load(open(os.path.join(salida, "mc_elegidas.json")))
    y = train[V.TARGET].to_numpy()
    folds = list(folds if folds is not None else M.folds_cv(train))
    ruta = os.path.join(salida, "mc_cv_25folds.csv")
    filas = pd.read_csv(ruta).to_dict("records") if os.path.exists(ruta) else []
    ya = {(r["modelo"], r["semilla"], r["fold"]) for r in filas}
    for nombre in (nombres or elegidas):
        params = elegidas[nombre]["params"]
        for semilla, fold, itr, iva in folds:
            if (nombre, semilla, fold) in ya:
                continue
            t0 = time.time()
            pipe = fabricar(nombre, params, semilla).fit(train.iloc[itr][COLS], y[itr])
            t_fit = time.time() - t0
            t1 = time.time(); p = pipe.predict_proba(train.iloc[iva][COLS])[:, 1]; t_pred = time.time() - t1
            p_tr = pipe.predict_proba(train.iloc[itr][COLS])[:, 1]
            r = {"modelo": nombre, "conjunto": "compacto", "semilla": semilla, "fold": fold,
                 **M.metricas_ranking(y[iva], p), "pr_auc_train": M.metricas_ranking(y[itr], p_tr)["pr_auc"],
                 **M.recall_a_capacidad(y[iva], p, 0.20), "brier": M.brier(y[iva], p),
                 "pendiente_cal": pendiente_calibracion(y[iva], p), "ece": ece(y[iva], p),
                 "t_fit_s": t_fit, "t_pred_s": t_pred}
            r["brecha_train_val"] = r["pr_auc_train"] - r["pr_auc"]
            filas.append(r)
            pd.DataFrame(filas).to_csv(ruta, index=False)
        n = sum(1 for r in filas if r["modelo"] == nombre)
        assert n == len(folds), f"{nombre}: {n} de {len(folds)} folds"
        d = pd.DataFrame(filas); print(f"{nombre}: AP={d[d.modelo == nombre].pr_auc.mean():.4f}", flush=True)
    return pd.DataFrame(filas)


def resumir(salida):
    mc = pd.read_csv(os.path.join(salida, "mc_cv_25folds.csv"))
    fe = pd.read_csv(os.path.join(RAIZ, "results", "fe_cv_25folds.csv"))
    ref = fe[((fe.modelo == "HGB") | (fe.modelo == "LR")) & (fe.conjunto == "compacto")
             | ((fe.modelo == "LR") & (fe.conjunto == "enriquecido"))].copy()
    ref["modelo"] = ref.modelo.where(ref.conjunto == "compacto", "LR_enriquecida")
    todo = pd.concat([ref, mc], ignore_index=True)
    met = ["pr_auc", "roc_auc", "recall_cap", "precision_cap", "brier", "pendiente_cal", "ece",
           "pr_auc_train", "brecha_train_val", "t_fit_s"]
    res = todo.groupby("modelo")[met].agg(["mean", "std"]).round(4)
    base = todo[todo.modelo == "HGB"].set_index(["semilla", "fold"])
    filas = []
    for nombre in todo.modelo.unique():
        if nombre == "HGB":
            continue
        o = todo[todo.modelo == nombre].set_index(["semilla", "fold"]).loc[base.index]
        d = o.pr_auc - base.pr_auc
        r = {"modelo": nombre, "ap": o.pr_auc.mean(), "delta_ap": d.mean(), "delta_ap_sd": d.std(),
             "folds_mejora": int((d > 0).sum()), "delta_roc": (o.roc_auc - base.roc_auc).mean(),
             "delta_recall_cap": (o.recall_cap - base.recall_cap).mean(),
             "delta_abs_pend_menos_1": (abs(o.pendiente_cal - 1) - abs(base.pendiente_cal - 1)).mean(),
             "delta_ece": (o.ece - base.ece).mean(), "delta_brecha": (o.brecha_train_val - base.brecha_train_val).mean(),
             "peor_fold_ap": o.pr_auc.min()}
        cal = r["delta_abs_pend_menos_1"] <= C.MAX_DELTA_PENDIENTE and r["delta_ece"] <= C.MAX_DELTA_ECE
        r["calibracion_comparable"] = cal
        r["regla_A_sustituye_HGB"] = bool(r["delta_ap"] >= C.UMBRAL_SUSTITUCION and r["folds_mejora"] >= C.MIN_FOLDS_SUSTITUCION and cal)
        r["regla_B_EBM_alternativa"] = (bool(r["delta_ap"] >= C.MARGEN_AP_EBM and r["delta_recall_cap"] >= C.MARGEN_RECALL_EBM and cal)
                                        if nombre.startswith("EBM") else None)
        filas.append(r)
    de = pd.DataFrame(filas)
    ebms = de[de.modelo.str.startswith("EBM")].copy()
    if len(ebms):
        ebms["n_int"] = ebms.modelo.str.split("_i").str[1].astype(int)
        mejor = ebms.ap.max()
        cand = ebms[ebms.ap >= mejor - C.TOLERANCIA_ENTRE_EBMS].sort_values("n_int").iloc[0].modelo
        de["regla_C_EBM_elegida"] = de.modelo == cand
    res.to_csv(os.path.join(salida, "mc_resumen.csv")); de.to_csv(os.path.join(salida, "mc_deltas.csv"), index=False)
    return res, de


if __name__ == "__main__":
    fase, ruta_raw, salida = sys.argv[1:4]
    os.makedirs(salida, exist_ok=True)
    json.dump(entorno(), open(os.path.join(salida, "mc_entorno.json"), "w"), indent=2)
    if fase == "resumir":
        print(resumir(salida)[1].round(4).to_string())
    else:
        train = cargar_train(ruta_raw)
        (buscar if fase == "buscar" else evaluar)(train, salida)
