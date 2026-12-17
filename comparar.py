"""Ajusta umbrales en validación, ejecuta la prueba registrada, la ablación y la sensibilidad."""
import hashlib
import json
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import config as C
from gemelo import oee, simular
from politicas import REJILLA_IA, REJILLA_REGLAS, ia, reglas

REPLICAS_VAL, REPLICAS_PRUEBA, REPLICAS_SENS, DIAS = 30, 200, 400, 90


def ajustar(fabrica, rejilla):
    """Búsqueda por coordenadas: dos vueltas, módulo a módulo, maximizando el OEE de validación."""
    umbrales, traza = {}, []
    for vuelta in range(2):
        for modulo, valores in rejilla.items():
            candidatos = [None] + (valores if vuelta == 0 else
                                   [v for v in valores if abs(valores.index(v) - valores.index(umbrales.get(modulo, valores[0]))) <= 1])
            puntos = []
            for v in candidatos:
                u = {k: w for k, w in umbrales.items() if k != modulo}
                if v is not None:
                    u[modulo] = v
                tot = simular(REPLICAS_VAL, DIAS, C.SEMILLA_VALIDACION, fabrica(u) if u else None)
                valor = float(oee(tot)["oee"].mean())
                puntos.append((valor, v))
                traza.append({"vuelta": vuelta + 1, "modulo": modulo, "umbral": v, "oee": valor})
            mejor = max(puntos, key=lambda t: t[0])[1]
            if mejor is None:
                umbrales.pop(modulo, None)
            else:
                umbrales[modulo] = mejor
            print(f"  vuelta {vuelta + 1} {modulo}: {mejor} -> {max(p[0] for p in puntos):.4f}", flush=True)
    return umbrales, pd.DataFrame(traza)


def medir(politica, semilla=C.SEMILLA_PRUEBA, replicas=REPLICAS_PRUEBA, **kw):
    tot = simular(replicas, DIAS, semilla, politica, **kw)
    res = oee(tot)
    for k in ("averias", "mant", "vel", "cal"):
        res[k] = tot[k]
    return pd.DataFrame(res)


def intervalo(v, n=4000):
    rng = np.random.default_rng(0)
    medias = v[rng.integers(0, len(v), (n, len(v)))].mean(1)
    return [float(np.percentile(medias, q)) for q in (2.5, 97.5)]


def sensibilidad(umbrales):
    rng = np.random.default_rng(C.SEMILLA_SENSIBILIDAD)
    u = lambda a, b: rng.uniform(a, b, REPLICAS_SENS)
    factores = {k: u(*r) for k, r in {
        "eficacia": (0.5, 0.95), "duracion_acciones": (0.7, 2.0), "ruido_sensor": (0.7, 2.0),
        "antelacion": (0.4, 1.6), "frecuencia_subitas": (0.5, 4.0), "frecuencia_deterioro": (0.6, 1.5),
        "reparacion": (0.6, 1.5), "desgaste": (0.6, 1.4), "defectos_deriva": (0.5, 1.5)}.items()}
    factores["cuadrillas"] = rng.integers(1, 4, REPLICAS_SENS).astype(float)
    P, A, f = C.PLANTA, C.ACCIONES, factores
    planta = {"ruido_sensor": f["ruido_sensor"], "antelacion_h": P["antelacion_h"] * f["antelacion"],
              "fallo_subito_h": P["fallo_subito_h"] / f["frecuencia_subitas"],
              "fallo_incipiente_h": P["fallo_incipiente_h"] / f["frecuencia_deterioro"],
              "reparacion_h": P["reparacion_h"] * f["reparacion"],
              "desgaste_vel_h": P["desgaste_vel_h"] * f["desgaste"],
              "defecto_deriva": P["defecto_deriva"] * f["defectos_deriva"]}
    acciones = {"eficacia": f["eficacia"], "cuadrillas": f["cuadrillas"],
                **{k: A[k] * f["duracion_acciones"] for k in ("mantenimiento_h", "ajuste_velocidad_h", "ajuste_calidad_h")}}
    base = medir(None, C.SEMILLA_SENSIBILIDAD, REPLICAS_SENS, planta=planta, acciones=acciones)
    con = medir(ia(umbrales), C.SEMILLA_SENSIBILIDAD, REPLICAS_SENS, planta=planta, acciones=acciones)
    s = pd.DataFrame(factores)
    s["oee_actual"], s["oee_ia"] = base["oee"], con["oee"]
    s["mejora_rel"] = con["oee"] / base["oee"] - 1
    s.to_csv(C.SALIDA / "sensibilidad.csv", index=False)
    return s, list(factores)


def main():
    t0 = time.time()
    huella = hashlib.sha256((C.RAIZ / "config.py").read_bytes() + (C.RAIZ / "gemelo.py").read_bytes()).hexdigest()
    if huella not in (C.RAIZ / "PREREGISTRO.md").read_text(encoding="utf-8"):
        raise ValueError("config.py o gemelo.py cambiaron después del preregistro")
    print("Ajuste IA"); u_ia, t_ia = ajustar(ia, REJILLA_IA)
    print("Ajuste reglas"); u_re, t_re = ajustar(reglas, REJILLA_REGLAS)
    pd.concat([t_ia.assign(politica="IA"), t_re.assign(politica="Reglas")]).to_csv(C.SALIDA / "ajuste.csv", index=False)
    print("Prueba")
    corridas = {"Práctica actual": medir(None), "Reglas sobre sensores": medir(reglas(u_re)), "IA": medir(ia(u_ia))}
    for modulo, nombre in (("mant", "IA solo averías"), ("vel", "IA solo rendimiento"), ("cal", "IA solo calidad")):
        if modulo in u_ia:
            corridas[nombre] = medir(ia({modulo: u_ia[modulo]}))
    base = corridas["Práctica actual"]
    filas = {}
    for n, r in corridas.items():
        rel = (r["oee"] / base["oee"] - 1).to_numpy()
        filas[n] = {**r.mean().to_dict(), "mejora_rel": float(r["oee"].mean() / base["oee"].mean() - 1),
                    "mejora_pp": float(100 * (r["oee"] - base["oee"]).mean()),
                    "ic_rel_inf": intervalo(rel)[0], "ic_rel_sup": intervalo(rel)[1],
                    "replicas_sobre_meta": float((rel >= C.META_RELATIVA).mean())}
    tabla = pd.DataFrame(filas).T
    tabla.to_csv(C.SALIDA / "politicas.csv")
    pd.concat([r.assign(politica=n) for n, r in corridas.items()]).to_csv(C.SALIDA / "replicas.csv", index=False)
    print(tabla.round(4).T.to_string())
    print("Sensibilidad")
    s, nombres = sensibilidad(u_ia)
    corr = s[nombres].corrwith(s["mejora_rel"], method="spearman").sort_values()
    resumen = {"umbrales_ia": u_ia, "umbrales_reglas": u_re,
               "meta_cumplida": bool(tabla.loc["IA", "mejora_rel"] >= C.META_RELATIVA),
               "sens_cuantiles": [float(v) for v in s["mejora_rel"].quantile([0.05, 0.5, 0.95])],
               "sens_sobre_meta": float((s["mejora_rel"] >= C.META_RELATIVA).mean()),
               "sens_negativa": float((s["mejora_rel"] < 0).mean()),
               "correlaciones": corr.to_dict(),
               "por_cuadrillas": s.groupby("cuadrillas")["mejora_rel"].median().to_dict(),
               "minutos": (time.time() - t0) / 60}
    (C.SALIDA / "comparacion.json").write_text(json.dumps(resumen, indent=2, ensure_ascii=False), encoding="utf-8")

    principales = ["Práctica actual", "Reglas sobre sensores", "IA"]
    fig, ax = plt.subplots(figsize=(7, 3.2))
    comp = ["disponibilidad", "rendimiento", "calidad", "oee"]
    for i, n in enumerate(principales):
        v = [100 * tabla.loc[n, c] for c in comp]
        b = ax.bar(np.arange(4) + 0.27 * (i - 1), v, 0.27, label=n, color=["#9a9a9a", "#f2a23a", "#0098cd"][i])
        ax.bar_label(b, fmt="%.1f", fontsize=6)
    ax.set_xticks(range(4), ["Disponibilidad", "Rendimiento", "Calidad", "OEE"]); ax.set_ylim(50, 105)
    ax.set_ylabel("%"); ax.legend(fontsize=7, ncol=3)
    plt.tight_layout(); plt.savefig(C.FIGURAS / "politicas.png", dpi=180); plt.close()
    fig, ax = plt.subplots(1, 2, figsize=(7.4, 3.1))
    ax[0].hist(100 * s["mejora_rel"], bins=30, color="#0098cd")
    ax[0].axvline(100 * C.META_RELATIVA, c="black", ls="--")
    ax[0].set_xlabel("Mejora relativa del OEE (%)"); ax[0].set_ylabel("Escenarios")
    corr.plot.barh(ax=ax[1], color="#0098cd"); ax[1].tick_params(labelsize=7)
    ax[1].set_xlabel("Correlación de Spearman")
    plt.tight_layout(); plt.savefig(C.FIGURAS / "sensibilidad.png", dpi=180); plt.close()
    print(json.dumps(resumen, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    try:
        main()
    except (FileNotFoundError, ValueError, KeyError) as error:
        raise SystemExit(f"Error en la comparación: {error}")
