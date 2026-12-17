"""Ablación y sensibilidad de la política propuesta en la segunda iteración (exploratorio)."""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import comparar
import config as C
from iteracion2 import SEMILLA_PRUEBA_2, hibrida

NOMBRES = {"mant": "solo mantenimiento", "vel": "solo velocidad", "cal": "solo calidad"}


def main():
    info = json.loads((C.SALIDA / "iteracion2.json").read_text(encoding="utf-8"))
    diseno = {m: tuple(v) for m, v in info["disenos"][info["propuesta"]].items()}
    base = comparar.medir(None, SEMILLA_PRUEBA_2)
    filas = {}
    for m, n in NOMBRES.items():
        r = comparar.medir(hibrida({m: diseno[m]}), SEMILLA_PRUEBA_2)
        filas[n] = {"oee": r["oee"].mean(), "mejora_rel": r["oee"].mean() / base["oee"].mean() - 1}
    pd.DataFrame(filas).T.to_csv(C.SALIDA / "propuesta_modulos.csv")
    # La sensibilidad reutiliza exactamente los mismos 400 escenarios que se usaron con la IA.
    previa = pd.read_csv(C.SALIDA / "sensibilidad.csv")
    previa.to_csv(C.SALIDA / "sensibilidad_ia.csv", index=False)
    comparar.ia = lambda _: hibrida(diseno)
    s, nombres = comparar.sensibilidad(None)
    s.to_csv(C.SALIDA / "sensibilidad_propuesta.csv", index=False)
    previa.to_csv(C.SALIDA / "sensibilidad.csv", index=False)
    corr = s[nombres].corrwith(s["mejora_rel"], method="spearman").sort_values()
    res = {"cuantiles": [float(v) for v in s["mejora_rel"].quantile([0.05, 0.5, 0.95])],
           "sobre_meta": float((s["mejora_rel"] >= C.META_RELATIVA).mean()),
           "negativa": float((s["mejora_rel"] < 0).mean()),
           "gana_a_ia": float((s["mejora_rel"] > previa["mejora_rel"]).mean()),
           "correlaciones": corr.to_dict()}
    (C.SALIDA / "propuesta.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    fig, ax = plt.subplots(1, 2, figsize=(7.4, 3.1))
    bins = np.linspace(-5, 16, 36)
    ax[0].hist(100 * previa["mejora_rel"], bins=bins, alpha=0.6, label="IA (registrada)")
    ax[0].hist(100 * s["mejora_rel"], bins=bins, alpha=0.6, label="Propuesta (2.ª iteración)")
    ax[0].axvline(100 * C.META_RELATIVA, c="black", ls="--"); ax[0].legend(fontsize=6)
    ax[0].set_xlabel("Mejora relativa del OEE (%)"); ax[0].set_ylabel("Escenarios")
    corr.plot.barh(ax=ax[1], color="#0098cd"); ax[1].tick_params(labelsize=7)
    ax[1].set_xlabel("Correlación con la mejora (propuesta)", fontsize=8)
    plt.tight_layout(); plt.savefig(C.FIGURAS / "sensibilidad.png", dpi=180); plt.close()
    t = pd.read_csv(C.SALIDA / "politicas.csv", index_col=0)
    u = pd.read_csv(C.SALIDA / "iteracion2.csv", index_col=0)
    series = [("Práctica actual", u.loc["Práctica actual"]), ("IA (registrada)", t.loc["IA"]),
              ("Propuesta (2.ª iteración)", u.loc[info["propuesta"]])]
    comp = ["disponibilidad", "rendimiento", "calidad", "oee"]
    plt.figure(figsize=(7, 3.2))
    for i, (n, f) in enumerate(series):
        b = plt.bar(np.arange(4) + 0.27 * (i - 1), [100 * float(f[c]) for c in comp], 0.27, label=n,
                    color=["#9a9a9a", "#f2a23a", "#0098cd"][i])
        plt.bar_label(b, fmt="%.1f", fontsize=6)
    plt.xticks(range(4), ["Disponibilidad", "Rendimiento", "Calidad", "OEE"]); plt.ylim(50, 105)
    plt.ylabel("%"); plt.legend(fontsize=7, ncol=3); plt.tight_layout()
    plt.savefig(C.FIGURAS / "politicas.png", dpi=180); plt.close()
    print(json.dumps(res, indent=2)); print(pd.DataFrame(filas).T.round(4))


if __name__ == "__main__":
    try:
        main()
    except (FileNotFoundError, ValueError, KeyError) as error:
        raise SystemExit(f"Error al analizar la propuesta: {error}")
