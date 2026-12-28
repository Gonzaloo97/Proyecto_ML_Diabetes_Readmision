"""Última ronda: ablación de CatBoost, XGBoost (Afridi et al.) y SMOTENC.

Uso: python experiments/5_ronda_final/experimento.py RUTA_RAW SALIDA
Evalúa config_ronda_final.EVALUAR en los 25 folds; lanza la búsqueda acotada de XGBoost
si se cumple el umbral pre-registrado; resume frente a CatBoost nativo
(results/4_ebm_catboost/mc_cv_25folds.csv) y comprueba la reproducibilidad en 2 folds.
"""
import json, os, sys, time
import numpy as np, pandas as pd
from sklearn.model_selection import RandomizedSearchCV, StratifiedGroupKFold

CARPETA = os.path.dirname(os.path.abspath(__file__))
RAIZ = os.path.dirname(os.path.dirname(CARPETA))
sys.path.insert(0, os.path.join(RAIZ, "src")); sys.path.insert(0, CARPETA)
import diabetes_readmision.variables as V, diabetes_readmision.modeling as M
import diabetes_readmision.modelos as U   # aquí se definen CatBoost, XGBoost y SMOTENC
from diabetes_readmision.modeling import pendiente_calibracion, ece, cargar_train
import config_ronda_final as C   # pre-registro de esta fase (misma carpeta)


def fila(nombre, pipe_fabrica, train, y, s, k, itr, iva):
    t0 = time.time(); pipe = pipe_fabrica().fit(train.iloc[itr][U.COLS], y[itr]); t_fit = time.time() - t0
    t1 = time.time(); p = pipe.predict_proba(train.iloc[iva][U.COLS])[:, 1]; t_pred = time.time() - t1
    p_tr = pipe.predict_proba(train.iloc[itr][U.COLS])[:, 1]
    r = {"modelo": nombre, "conjunto": "compacto", "semilla": s, "fold": k, **M.metricas_ranking(y[iva], p),
         "pr_auc_train": M.metricas_ranking(y[itr], p_tr)["pr_auc"], **M.recall_a_capacidad(y[iva], p, 0.20),
         "brier": M.brier(y[iva], p), "pendiente_cal": pendiente_calibracion(y[iva], p), "ece": ece(y[iva], p),
         "media_p_menos_tasa": p.mean() - y[iva].mean(), "t_fit_s": t_fit, "t_pred_s": t_pred}
    r["brecha_train_val"] = r["pr_auc_train"] - r["pr_auc"]
    return r


def evaluar(train, folds, salida, configs):
    y = train[V.TARGET].to_numpy()
    ruta = os.path.join(salida, "ur_cv_25folds.csv")
    filas = pd.read_csv(ruta).to_dict("records") if os.path.exists(ruta) else []
    ya = {(r["modelo"], r["semilla"], r["fold"]) for r in filas}
    for nombre, fab, kw in configs:
        f = getattr(U, fab) if isinstance(fab, str) else fab
        for s, k, itr, iva in folds:
            if (nombre, s, k) in ya:
                continue
            filas.append(fila(nombre, lambda: f(s, **kw), train, y, s, k, itr, iva))
            pd.DataFrame(filas).to_csv(ruta, index=False)
        d = pd.DataFrame(filas); n = (d.modelo == nombre).sum()
        assert n == len(folds), f"{nombre}: {n} folds"
        print(f"{nombre:28s} AP={d[d.modelo == nombre].pr_auc.mean():.4f}", flush=True)
    return pd.DataFrame(filas)


def buscar_xgb(train, salida, estrategia):
    y = train[V.TARGET].to_numpy(); g = train[V.GRUPO].to_numpy()
    cv = StratifiedGroupKFold(3, shuffle=True, random_state=C.SEMILLA_CV_BUSQUEDA)
    rs = RandomizedSearchCV(U.xgboost(0, estrategia), C.ESPACIO_XGB, n_iter=C.N_ITER_XGB,
                            scoring="average_precision", cv=cv, random_state=C.SEMILLA_MUESTREO,
                            n_jobs=1, refit=False, error_score="raise")
    rs.fit(train[U.COLS], y, groups=g)
    pd.DataFrame(rs.cv_results_).sort_values("rank_test_score").to_csv(os.path.join(salida, "ur_busqueda_XGB.csv"), index=False)
    mejor = {k.replace("m__", ""): (v.item() if hasattr(v, "item") else v) for k, v in rs.best_params_.items()}
    json.dump({"estrategia": estrategia, "params": mejor, "ap_busqueda": rs.best_score_},
              open(os.path.join(salida, "ur_xgb_elegida.json"), "w"), indent=2)
    return estrategia, mejor


def resumir(salida):
    ur = pd.read_csv(os.path.join(salida, "ur_cv_25folds.csv"))
    mc = pd.read_csv(os.path.join(RAIZ, "results", "4_ebm_catboost", "mc_cv_25folds.csv"))
    fe = pd.read_csv(os.path.join(RAIZ, "results", "3_caracteristicas", "fe_cv_25folds.csv"))
    ref = fe[((fe.modelo == "HGB") | (fe.modelo == "LR")) & (fe.conjunto == "compacto")
             | ((fe.modelo == "LR") & (fe.conjunto == "enriquecido"))].copy()
    ref["modelo"] = ref.modelo.where(ref.conjunto == "compacto", "LR_enriquecida")
    mc["modelo"] = mc.modelo.replace({"CatBoost": "CB_nativo"})
    todo = pd.concat([ref, mc, ur], ignore_index=True)
    met = ["pr_auc", "roc_auc", "recall_cap", "precision_cap", "brier", "pendiente_cal", "ece",
           "pr_auc_train", "brecha_train_val", "t_fit_s"]
    res = todo.groupby("modelo")[met].agg(["mean", "std"]).round(4)
    base = todo[todo.modelo == "CB_nativo"].set_index(["semilla", "fold"])
    hgb = todo[todo.modelo == "HGB"].set_index(["semilla", "fold"]).pr_auc
    filas = []
    for nombre in todo.modelo.unique():
        if nombre == "CB_nativo":
            continue
        o = todo[todo.modelo == nombre].set_index(["semilla", "fold"]).loc[base.index]
        d = o.pr_auc - base.pr_auc
        r = {"modelo": nombre, "ap": o.pr_auc.mean(), "delta_ap_vs_CB": d.mean(), "sd": d.std(),
             "folds_mejora": int((d > 0).sum()), "delta_roc": (o.roc_auc - base.roc_auc).mean(),
             "delta_recall_cap": (o.recall_cap - base.recall_cap).mean(),
             "delta_precision_cap": (o.precision_cap - base.precision_cap).mean(),
             "delta_abs_pend_menos_1": (abs(o.pendiente_cal - 1) - abs(base.pendiente_cal - 1)).mean(),
             "delta_ece": (o.ece - base.ece).mean(), "delta_brecha": (o.brecha_train_val - base.brecha_train_val).mean(),
             "ratio_t_fit": o.t_fit_s.mean() / base.t_fit_s.mean()}
        cal = r["delta_abs_pend_menos_1"] <= C.MAX_DELTA_PENDIENTE and r["delta_ece"] <= C.MAX_DELTA_ECE
        r["calibracion_comparable"] = cal
        r["sustituye_CB"] = bool(r["delta_ap_vs_CB"] >= C.UMBRAL_SUSTITUCION and r["folds_mejora"] >= C.MIN_FOLDS_SUSTITUCION and cal)
        if nombre.startswith("CB_onehot"):
            r["fraccion_ventaja_explicada"] = -r["delta_ap_vs_CB"] / C.VENTAJA_CB_SOBRE_HGB
            r["delta_ap_vs_HGB"] = (o.pr_auc - hgb.loc[base.index]).mean()
            r["folds_mejora_vs_HGB"] = int((o.pr_auc - hgb.loc[base.index] > 0).sum())
            r["alternativa_simple"] = bool(r["delta_ap_vs_CB"] >= C.TOLERANCIA_SIMPLICIDAD and cal)
        filas.append(r)
    de = pd.DataFrame(filas).sort_values("ap", ascending=False)
    res.to_csv(os.path.join(salida, "ur_resumen.csv")); de.to_csv(os.path.join(salida, "ur_deltas.csv"), index=False)
    return res, de


def reproducibilidad(train, folds, salida, configs):
    y = train[V.TARGET].to_numpy(); cv = pd.read_csv(os.path.join(salida, "ur_cv_25folds.csv")); out = []
    for nombre, fab, kw in configs:
        f = getattr(U, fab) if isinstance(fab, str) else fab
        for idx in (0, 17):
            s, k, itr, iva = folds[idx]
            r = fila(nombre, lambda: f(s, **kw), train, y, s, k, itr, iva)
            orig = cv[(cv.modelo == nombre) & (cv.semilla == s) & (cv.fold == k)].pr_auc.item()
            out.append({"modelo": nombre, "semilla": s, "fold": k, "ap_guardada": orig, "ap_repetida": r["pr_auc"],
                        "dif_abs": abs(orig - r["pr_auc"])})
    pd.DataFrame(out).to_csv(os.path.join(salida, "ur_reproducibilidad.csv"), index=False)
    return pd.DataFrame(out)


def entorno():
    import platform, sklearn, catboost, xgboost, imblearn
    return {"python": platform.python_version(), "scikit-learn": sklearn.__version__, "catboost": catboost.__version__,
            "xgboost": xgboost.__version__, "imbalanced-learn": imblearn.__version__, "pandas": pd.__version__,
            "numpy": np.__version__}


def main(ruta_raw, salida):
    os.makedirs(salida, exist_ok=True)
    json.dump(entorno(), open(os.path.join(salida, "ur_entorno.json"), "w"), indent=2)
    train = cargar_train(ruta_raw); folds = list(M.folds_cv(train))
    configs = list(C.EVALUAR)
    cv = evaluar(train, folds, salida, configs)
    xgb = cv[cv.modelo.str.startswith("XGB_afridi")].groupby("modelo").pr_auc.mean()
    print("Mejor XGBoost Afridi:", xgb.idxmax(), round(xgb.max(), 4), "| umbral búsqueda", C.UMBRAL_BUSQUEDA_XGB, flush=True)
    if xgb.max() >= C.UMBRAL_BUSQUEDA_XGB:
        estrategia = {"XGB_afridi_" + e: e for e in ["ninguna", "peso", "smotenc", "smotenc30", "smotenc_ingenuo"]}[xgb.idxmax()]
        est, params = buscar_xgb(train, salida, estrategia)
        extra = [("XGB_optimizado", "xgboost", {"estrategia": est, **params})]
        evaluar(train, folds, salida, extra); configs += extra
    else:
        print("Búsqueda de XGBoost NO activada (umbral no alcanzado).", flush=True)
    res, de = resumir(salida)
    print(de.round(4).to_string())
    print(reproducibilidad(train, folds, salida, configs).to_string())


if __name__ == "__main__":
    main(*sys.argv[1:3])
