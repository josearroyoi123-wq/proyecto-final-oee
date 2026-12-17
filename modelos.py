"""Genera el año histórico, entrena los tres módulos predictivos y los modelos de series temporales."""
import json
import logging

import joblib
import lightgbm as lgb
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
import torch
from prophet import Prophet
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, f1_score, mean_absolute_error,
                             precision_recall_curve, precision_score, recall_score, roc_auc_score)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

import config as C
from gemelo import VARIABLES, oee, simular

OBJETIVOS = {"fallo": "Avería en las próximas 24 h",
             "vel": "Rendimiento medio de las próximas 8 h inferior al 82 %",
             "cal": "Rechazo medio de las próximas 4 h superior al 9 %"}


def historico():
    """Un año de la línea con la práctica actual, en formato tabla."""
    _, log = simular(1, 365, C.SEMILLA_HISTORICO, registrar=True)
    a = {k: np.stack([p[k][0] for p in log]) for k in log[0] if k != "x"}
    x = np.stack([p["x"] for p in log])
    T, M = a["marcha"].shape
    tablas = []
    for m in range(M):
        d = pd.DataFrame(x[:, m], columns=VARIABLES)
        for k in a:
            d[k] = a[k][:, m]
        d["paso"] = np.arange(T)
        averia = d["averia"].astype(float)
        # Ventanas estrictamente futuras: se desplaza antes de acumular.
        d["y_fallo"] = averia[::-1].shift(1).rolling(96, min_periods=1).max()[::-1]
        fut = lambda c, n: d[c][::-1].shift(1).rolling(n, min_periods=n // 4).mean()[::-1]
        d["y_vel"] = np.where(fut("rend", 32).isna(), np.nan, fut("rend", 32) < 0.82)
        d["y_cal"] = np.where(fut("defectos", 16).isna(), np.nan, fut("defectos", 16) > 0.09)
        tablas.append(d)
    return pd.concat(tablas, ignore_index=True)


def bloques(d):
    dia = d["paso"] // C.PASOS_DIA
    util = d["activo"].astype(bool) & (d["paso"] > C.PASOS_DIA) & (dia < 364)
    return util & (dia < 240), util & (dia >= 241) & (dia < 300), util & (dia >= 301)


def umbral_f1(y, p):
    pr, rc, u = precision_recall_curve(y, p)
    return float(u[np.argmax((2 * pr * rc / np.maximum(pr + rc, 1e-12))[:-1])])


def evaluar(y, p, u):
    a = p >= u
    return {"PR-AUC": average_precision_score(y, p), "ROC-AUC": roc_auc_score(y, p), "F1": f1_score(y, a),
            "Precision": precision_score(y, a, zero_division=0), "Recall": recall_score(y, a),
            "Prevalencia": float(np.mean(y))}


def lgbm(xtr, ytr, xva, yva):
    m = lgb.LGBMClassifier(n_estimators=1000, learning_rate=0.02, num_leaves=23, min_child_samples=200,
                           colsample_bytree=0.8, reg_lambda=2.0, random_state=C.SEMILLA_HISTORICO, verbose=-1)
    m.fit(xtr, ytr, eval_set=[(xva, yva)], eval_metric="average_precision",
          callbacks=[lgb.early_stopping(60, first_metric_only=True, verbose=False)])
    return m


class Red(torch.nn.Module):
    def __init__(self, n):
        super().__init__()
        self.lstm = torch.nn.LSTM(n, 32, batch_first=True)
        self.salida = torch.nn.Linear(32, 1)

    def forward(self, s):
        return self.salida(self.lstm(s)[1][0][-1]).squeeze(1)


def lstm_fallo(d, tr, va, te):
    """LSTM sobre las últimas 12 h (una lectura por hora)."""
    torch.manual_seed(C.SEMILLA_HISTORICO)
    cols = [c for c in VARIABLES if c != "maquina"]
    s = d[cols].to_numpy("float32")
    s = (s - s[tr].mean(0)) / (s[tr].std(0) + 1e-6)
    s = torch.from_numpy(s)
    y = torch.from_numpy(d["y_fallo"].fillna(0).to_numpy("float32"))
    inicio = d.groupby("maquina")["paso"].transform(lambda c: c.index[0]).to_numpy()
    retro = np.arange(11, -1, -1) * 4

    def lote(i):
        return s[np.maximum(i[:, None] - retro[None, :], inicio[i][:, None])]

    red = Red(len(cols))
    opt = torch.optim.Adam(red.parameters(), lr=2e-3, weight_decay=1e-4)
    itr, iva, ite = (np.flatnonzero(m) for m in (tr, va, te))

    def predecir(i):
        red.eval()
        with torch.no_grad():
            return np.concatenate([torch.sigmoid(red(lote(b))).numpy() for b in np.array_split(i, 20)])

    mejor, estado, rng = -1, None, np.random.default_rng(1)
    for _ in range(12):
        red.train()
        for b in np.array_split(rng.choice(itr, 30000, replace=False), 120):
            opt.zero_grad()
            torch.nn.functional.binary_cross_entropy_with_logits(red(lote(b)), y[b]).backward()
            opt.step()
        v = average_precision_score(y[iva], predecir(iva))
        if v > mejor:
            mejor, estado = v, {k: t.clone() for k, t in red.state_dict().items()}
    red.load_state_dict(estado)
    return predecir(iva), predecir(ite)


def series_temporales(d):
    """Pronóstico del OEE diario de la línea: persistencia, media, LightGBM con retardos y Prophet."""
    g = d.assign(dia=d["paso"] // C.PASOS_DIA).groupby("dia")[["programado", "marcha", "ideal", "piezas", "buenas"]].sum()
    s = (g["marcha"] / g["programado"]) * (g["piezas"] / g["ideal"]) * (g["buenas"] / g["piezas"])
    f = pd.DataFrame({"y": s})
    for k in (1, 2, 3, 7):
        f[f"r{k}"] = s.shift(k)
    f["m7"] = s.shift(1).rolling(7).mean()
    f = f.dropna()
    tr, te = f.index < 300, f.index >= 301
    cols = [c for c in f if c != "y"]
    arbol = lgb.LGBMRegressor(n_estimators=150, learning_rate=0.02, num_leaves=7, min_child_samples=20, verbose=-1)
    arbol.fit(f.loc[tr, cols], f.loc[tr, "y"])
    logging.getLogger("cmdstanpy").setLevel(logging.ERROR)
    fechas = pd.Timestamp("2026-01-01") + pd.to_timedelta(f.index, unit="D")
    pr = Prophet(yearly_seasonality=False, daily_seasonality=False)
    pr.fit(pd.DataFrame({"ds": fechas[tr], "y": f.loc[tr, "y"]}))
    pred = {"Persistencia": f.loc[te, "r1"], "Media de entrenamiento": np.full(te.sum(), f.loc[tr, "y"].mean()),
            "Media de 7 días": f.loc[te, "m7"], "LightGBM con retardos": arbol.predict(f.loc[te, cols]),
            "Prophet": pr.predict(pd.DataFrame({"ds": fechas[te]}))["yhat"]}
    res = {k: mean_absolute_error(f.loc[te, "y"], v) for k, v in pred.items()}
    pd.Series(res, name="MAE").to_csv(C.SALIDA / "series.csv")


def main():
    d = historico()
    d.to_parquet(C.DATOS / "historico.parquet")
    tot = {k: np.array([[d.loc[d["maquina"] == m, k].sum() for m in range(6)]])
           for k in ("programado", "marcha", "ideal", "piezas", "buenas")}
    resumen = {"registros": len(d), "averias": int(d["averia"].sum()),
               **{k: float(v[0]) for k, v in oee(tot).items()}}
    tr0, va0, te0 = bloques(d)
    filas, finales = [], {}
    for obj, desc in OBJETIVOS.items():
        ok = d[f"y_{obj}"].notna()
        tr, va, te = ((m & ok).to_numpy() for m in (tr0, va0, te0))
        X, y = d[VARIABLES], d[f"y_{obj}"].fillna(0).astype(int).to_numpy()
        modelos = {
            "Regresión logística": make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)).fit(X[tr], y[tr]),
            "Random Forest": RandomForestClassifier(n_estimators=150, min_samples_leaf=100, n_jobs=-1,
                                                    random_state=1).fit(X[tr], y[tr]),
            "XGBoost": XGBClassifier(n_estimators=1000, learning_rate=0.02, max_depth=4, min_child_weight=50,
                                     eval_metric="aucpr", early_stopping_rounds=60, random_state=1)
            .fit(X[tr], y[tr], eval_set=[(X[va], y[va])], verbose=False),
            "LightGBM": lgbm(X[tr], y[tr], X[va], y[va]),
        }
        for nombre, m in modelos.items():
            pv, pt = m.predict_proba(X[va])[:, 1], m.predict_proba(X[te])[:, 1]
            filas.append({"objetivo": obj, "modelo": nombre, "PR-AUC validacion": average_precision_score(y[va], pv),
                          **evaluar(y[te], pt, umbral_f1(y[va], pv))})
        if obj == "fallo":
            pv, pt = lstm_fallo(d, tr, va, te)
            filas.append({"objetivo": obj, "modelo": "LSTM (12 h)", "PR-AUC validacion": average_precision_score(y[va], pv),
                          **evaluar(y[te], pt, umbral_f1(y[va], pv))})
        finales[obj] = modelos["LightGBM"].booster_
        v = shap.TreeExplainer(modelos["LightGBM"]).shap_values(X[te].sample(2000, random_state=1))
        v = v[1] if isinstance(v, list) else v
        pd.Series(np.abs(v).mean(0), index=VARIABLES).sort_values(ascending=False).to_csv(
            C.SALIDA / f"shap_{obj}.csv", header=["shap"])
        resumen[f"filas_{obj}"] = {"entrenamiento": int(tr.sum()), "validacion": int(va.sum()), "prueba": int(te.sum())}
    tabla = pd.DataFrame(filas)
    tabla.to_csv(C.SALIDA / "modelos.csv", index=False)
    joblib.dump(finales, C.SALIDA / "modelos.joblib")
    series_temporales(d)
    (C.SALIDA / "historico.json").write_text(json.dumps(resumen, indent=2), encoding="utf-8")
    fig, ax = plt.subplots(1, 3, figsize=(7.4, 3.4))
    for a, obj in zip(ax, OBJETIVOS):
        pd.read_csv(C.SALIDA / f"shap_{obj}.csv", index_col=0)["shap"].head(7)[::-1].plot.barh(ax=a, color="#0098cd")
        a.set_title({"fallo": "Avería", "vel": "Rendimiento", "cal": "Calidad"}[obj], fontsize=9)
        a.tick_params(labelsize=6)
    plt.tight_layout(); plt.savefig(C.FIGURAS / "shap.png", dpi=180); plt.close()
    ej = d[(d["maquina"] == 4)].reset_index(drop=True)
    i = ej.index[(ej["averia"] == 1) & (ej.index > 3000)]
    i = next((k for k in i if ej["vibracion_1h"][k - 8] > 1.0), i[0])
    z = ej.loc[i - 288:i + 40]
    fig, ax = plt.subplots(3, 1, figsize=(7, 4), sharex=True)
    h = (z.index - i) * C.PASO_H
    ax[0].plot(h, z["vibracion_1h"]); ax[0].set_ylabel("Vibración", fontsize=7)
    ax[1].plot(h, z["velocidad_1h"]); ax[1].set_ylabel("Velocidad", fontsize=7)
    ax[2].plot(h, finales["fallo"].predict(z[VARIABLES])); ax[2].set_ylabel("P(avería)", fontsize=7)
    for a in ax:
        a.axvline(0, c="black", ls="--"); a.tick_params(labelsize=7)
    ax[2].set_xlabel("Horas respecto a la avería")
    plt.tight_layout(); plt.savefig(C.FIGURAS / "evento.png", dpi=180); plt.close()
    print(json.dumps(resumen, indent=2)); print(tabla.round(3).to_string(index=False))
    print(pd.read_csv(C.SALIDA / "series.csv").round(4).to_string(index=False))


if __name__ == "__main__":
    try:
        main()
    except (ValueError, KeyError, RuntimeError) as error:
        raise SystemExit(f"Error al entrenar: {error}")
