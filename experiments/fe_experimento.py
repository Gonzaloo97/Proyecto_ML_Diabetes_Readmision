"""Fase de ingeniería de características: compacto vs completo vs enriquecido.

Uso:  python experiments/fe_experimento.py RUTA_DATOS_RAW CARPETA_SALIDA
(RUTA_DATOS_RAW contiene diabetic_data.csv e IDS_mapping.csv)

Escribe en CARPETA_SALIDA:
  fe_cv_25folds.csv   métricas por fold, modelo y conjunto
  fe_resumen.csv      media y desviación
  fe_deltas.csv       diferencias pareadas frente a compacto y aplicación de la regla
"""
import os, sys, time
import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.pipeline import Pipeline

RAIZ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(RAIZ, "src")); sys.path.insert(0, os.path.join(RAIZ, "experiments"))
import diabetes_readmision.variables as V, diabetes_readmision.modeling as M, diabetes_readmision.features as F
import fe_config as C


def pendiente_calibracion(y, p):
    z = np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6)))
    return LogisticRegression(C=1e6, max_iter=1000).fit(z.reshape(-1, 1), y).coef_[0, 0]


def ece(y, p, n=10):
    """ECE con 10 intervalos de igual frecuencia."""
    bins = np.array_split(np.argsort(p), n)
    return sum(len(b) / len(p) * abs(p[b].mean() - y[b].mean()) for b in bins)


def pipeline(modelo, cols, semilla):
    if modelo == "LR":
        return Pipeline([("pre", M.preprocesador(cols, lineal=True)), ("m", LogisticRegression(**C.LR))])
    params = C.HGB_OPTIMIZADA if modelo == "HGB" else C.HGB_ORIGINAL
    return Pipeline([("pre", M.preprocesador(cols, lineal=False)),
                     ("m", HistGradientBoostingClassifier(**params, random_state=semilla))])


def conjuntos():
    comp = list(V.COMPACTO)
    s = {"compacto": comp, "completo": list(V.TODAS), "enriquecido": comp + F.NUEVAS}
    for g, cols in F.GRUPOS.items():
        s[f"compacto+{g}"] = comp + cols
    return s


def plan():
    principales = ["compacto", "completo", "enriquecido"]
    out = []
    for nombre in conjuntos():
        out += [("LR", nombre), ("HGB", nombre)]
        if nombre in principales:
            out.append(("HGB_orig", nombre))
    return out


def evaluar(train, folds, cache_csv=None):
    # list(): un generador se agotaría tras la primera configuración
    folds = list(folds)
    assert len(folds) == len(C.SEMILLAS) * M.N_FOLDS, f"se esperaban 25 folds, hay {len(folds)}"
    y = train[V.TARGET].to_numpy()
    sets = conjuntos()
    hechos = pd.read_csv(cache_csv) if cache_csv and os.path.exists(cache_csv) else pd.DataFrame()
    filas = hechos.to_dict("records")
    ya = {(r["modelo"], r["conjunto"], r["semilla"], r["fold"]) for r in filas}
    for modelo, nombre in plan():
        cols = sets[nombre]
        for k, (semilla, fold, itr, iva) in enumerate(folds):
            if (modelo, nombre, semilla, fold) in ya:
                continue
            t0 = time.time()
            pipe = pipeline(modelo, cols, semilla).fit(train.iloc[itr][cols], y[itr])
            t_fit = time.time() - t0
            p = pipe.predict_proba(train.iloc[iva][cols])[:, 1]
            p_tr = pipe.predict_proba(train.iloc[itr][cols])[:, 1]
            r = {"modelo": modelo, "conjunto": nombre, "n_vars": len(cols), "semilla": semilla, "fold": fold,
                 **M.metricas_ranking(y[iva], p),
                 "pr_auc_train": M.metricas_ranking(y[itr], p_tr)["pr_auc"],
                 **M.recall_a_capacidad(y[iva], p, 0.20),
                 "brier": M.brier(y[iva], p), "pendiente_cal": pendiente_calibracion(y[iva], p),
                 "ece": ece(y[iva], p), "t_fit_s": t_fit}
            r["brecha_train_val"] = r["pr_auc_train"] - r["pr_auc"]
            filas.append(r)
            if cache_csv:
                pd.DataFrame(filas).to_csv(cache_csv, index=False)
        n_ok = sum(1 for r in filas if r["modelo"] == modelo and r["conjunto"] == nombre)
        assert n_ok == len(folds), f"{modelo}/{nombre}: {n_ok} folds evaluados de {len(folds)}"
        print(f"{modelo:8s} {nombre:28s} AP={pd.DataFrame(filas).query('modelo==@modelo and conjunto==@nombre').pr_auc.mean():.4f}", flush=True)
    return pd.DataFrame(filas)


def resumir(cv):
    met = ["pr_auc", "roc_auc", "recall_cap", "precision_cap", "brier", "pendiente_cal", "ece",
           "pr_auc_train", "brecha_train_val", "t_fit_s"]
    res = cv.groupby(["modelo", "conjunto"])[met].agg(["mean", "std"]).round(4)
    filas = []
    for modelo in cv.modelo.unique():
        base = cv[(cv.modelo == modelo) & (cv.conjunto == "compacto")].set_index(["semilla", "fold"])
        for nombre in cv[cv.modelo == modelo].conjunto.unique():
            if nombre == "compacto":
                continue
            o = cv[(cv.modelo == modelo) & (cv.conjunto == nombre)].set_index(["semilla", "fold"]).loc[base.index]
            d = o.pr_auc - base.pr_auc
            filas.append({"modelo": modelo, "conjunto": nombre, "delta_ap_media": d.mean(), "delta_ap_sd": d.std(),
                          "folds_mejora": int((d > 0).sum()), "delta_ap_min": d.min(), "delta_ap_max": d.max(),
                          "delta_roc": (o.roc_auc - base.roc_auc).mean(),
                          "delta_recall_cap": (o.recall_cap - base.recall_cap).mean(),
                          "delta_abs_pend_menos_1": (abs(o.pendiente_cal - 1) - abs(base.pendiente_cal - 1)).mean(),
                          "delta_ece": (o.ece - base.ece).mean(),
                          "delta_brecha": (o.brecha_train_val - base.brecha_train_val).mean()})
    de = pd.DataFrame(filas)
    lr = de[de.modelo == "LR"].set_index("conjunto").delta_ap_media
    def regla(r):
        if r.modelo != "HGB":
            return ""
        ok = (r.delta_ap_media >= C.UMBRAL_DELTA_AP and r.folds_mejora >= C.MIN_FOLDS_MEJORA
              and lr.get(r.conjunto, 0) >= 0 and r.delta_abs_pend_menos_1 <= C.MAX_DELTA_PENDIENTE
              and r.delta_ece <= C.MAX_DELTA_ECE)
        return "ÚTIL" if ok else "no cumple"
    de["regla_preregistrada"] = de.apply(regla, axis=1)
    return res, de


def cargar_train(ruta_raw):
    limpio = M.cargar_dataset_modelado(f"{ruta_raw}/diabetic_data.csv", f"{ruta_raw}/IDS_mapping.csv")
    enr = F.anadir_caracteristicas(limpio, pd.read_csv(f"{ruta_raw}/diabetic_data.csv"))
    pac_test = M.separar_test(enr)
    train, _ = M.dividir(enr, pac_test)  # el test se separa y no se vuelve a tocar
    return train


if __name__ == "__main__":
    ruta_raw, salida = sys.argv[1], sys.argv[2]
    train = cargar_train(ruta_raw)
    folds = list(M.folds_cv(train, semillas=C.SEMILLAS))
    cv = evaluar(train, folds, os.path.join(salida, "fe_cv_25folds.csv"))
    res, de = resumir(cv)
    res.to_csv(os.path.join(salida, "fe_resumen.csv")); de.to_csv(os.path.join(salida, "fe_deltas.csv"), index=False)
    print(de.round(4).to_string())
