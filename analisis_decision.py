"""Análisis para la decisión: carga de mantenimiento y zona de viabilidad.

Este script NO vuelve a simular nada. Solo lee los resultados ya guardados en la carpeta
"resultados" y genera dos tablas y dos figuras nuevas. Por eso no cambia config.py ni
gemelo.py y la huella del PREREGISTRO.md sigue siendo válida.

Uso (desde esta carpeta):
    python analisis_decision.py

Salidas:
    resultados/decision_recursos.csv     horas de intervención y de correctivo por política
    resultados/decision_viabilidad.csv   mejora del OEE según las condiciones de la planta
    figuras/recursos.png                 mejora del OEE frente a carga de trabajo
    figuras/viabilidad.png               mapa de la zona de viabilidad
"""
import math

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

import config as C

DIAS = 90                      # días evaluados en cada réplica
MAQUINAS = len(C.MAQUINAS)     # seis equipos

# Duración de cada tipo de orden, tomada de config.py (horas).
HORAS_ORDEN = {
    "mant": C.ACCIONES["mantenimiento_h"],
    "vel": C.ACCIONES["ajuste_velocidad_h"],
    "cal": C.ACCIONES["ajuste_calidad_h"],
}

# La reparación sigue una lognormal de mediana 12 h y dispersión 0,5 (gemelo.py, función paso).
# Su media es mediana * exp(0,5^2 / 2), unas 13,6 h.
DISPERSION_REPARACION = 0.5
HORAS_REPARACION = C.PLANTA["reparacion_h"] * math.exp(DISPERSION_REPARACION ** 2 / 2)
# Nota: son horas de parada de máquina, no horas-hombre. No incluye esperas por cuadrilla ni preventivos.

# Políticas que se comparan y fichero donde está cada una.
POLITICAS = [
    ("Prueba registrada", "politicas.csv", "IA solo averías", "IA solo averías"),
    ("Prueba registrada", "politicas.csv", "IA", "IA (registrada)"),
    ("Prueba registrada", "politicas.csv", "Reglas sobre sensores", "Reglas (registrada)"),
    # Las reglas reajustadas se toman de la tercera iteración (semilla 8888) para compararlas en la
    # misma prueba que la IA rediseñada.
    ("Iteración 3", "iteracion3/politicas.csv", "Reglas reajustadas (iteración 2)", "Reglas reajustadas"),
    ("Iteración 3", "iteracion3/politicas.csv", "Pérdida prevista 1 año", "IA rediseñada"),
]

# Análisis de sensibilidad de cada política (400 escenarios).
SENSIBILIDAD = [
    ("IA (registrada)", "sensibilidad.csv"),
    ("Reglas reajustadas", "sensibilidad_propuesta.csv"),
    ("IA rediseñada", "iteracion3/sensibilidad.csv"),
]


def tabla_recursos():
    """Horas de intervención proactiva frente a horas de correctivo evitadas, por réplica de 90 días."""
    filas = []
    for prueba, fichero, fila, nombre in POLITICAS:
        datos = pd.read_csv(C.SALIDA / fichero, index_col=0)
        base, pol = datos.loc["Práctica actual"], datos.loc[fila]
        horas_proactivas = sum(pol[k] * h for k, h in HORAS_ORDEN.items())
        horas_evitadas = (base["averias"] - pol["averias"]) * HORAS_REPARACION
        filas.append({
            "prueba": prueba,
            "politica": nombre,
            "mejora_oee_pct": round(100 * pol["mejora_rel"], 1),
            "semilla_prueba": {"politicas.csv": 5005, "iteracion2.csv": 7777}.get(fichero, 8888),
            "ordenes_maquina_dia": round((pol["mant"] + pol["vel"] + pol["cal"]) / (MAQUINAS * DIAS), 2),
            "ajustes_velocidad_maquina_dia": round(pol["vel"] / (MAQUINAS * DIAS), 2),
            "horas_proactivas": round(horas_proactivas),
            "horas_correctivo_evitadas": round(horas_evitadas),
            "balance_horas": round(horas_evitadas - horas_proactivas),
        })
    return pd.DataFrame(filas)


def tabla_viabilidad():
    """Mediana de la mejora según duración real de las acciones y ruido de los sensores."""
    tramos = [0.7, 1.0, 1.4, 2.0]
    nombres = ["0,7-1,0", "1,0-1,4", "1,4-2,0"]
    filas = []
    for politica, fichero in SENSIBILIDAD:
        s = pd.read_csv(C.SALIDA / fichero)
        s["mejora"] = 100 * s["mejora_rel"]
        s["duracion"] = pd.cut(s["duracion_acciones"], tramos, labels=nombres, include_lowest=True)
        s["ruido"] = pd.cut(s["ruido_sensor"], tramos, labels=nombres, include_lowest=True)
        for (d, r), grupo in s.groupby(["duracion", "ruido"], observed=False):
            filas.append({"politica": politica, "duracion_acciones": d, "ruido_sensor": r,
                          "escenarios": len(grupo), "mediana_mejora_pct": round(grupo["mejora"].median(), 1)})
        # Zona favorable: acciones que no duran más de lo supuesto, sensores no más ruidosos y eficacia >= 80 %.
        favorable = (s["duracion_acciones"] <= 1.0) & (s["ruido_sensor"] <= 1.0) & (s["eficacia"] >= 0.8)
        filas.append({"politica": politica, "duracion_acciones": "zona favorable", "ruido_sensor": "",
                      "escenarios": int(favorable.sum()),
                      "mediana_mejora_pct": round(s.loc[favorable, "mejora"].median(), 1),
                      "escenarios_meta_pct": round(100 * (s.loc[favorable, "mejora"] >= 10).mean(), 1)})
        filas.append({"politica": politica, "duracion_acciones": "todos", "ruido_sensor": "",
                      "escenarios": len(s), "mediana_mejora_pct": round(s["mejora"].median(), 1),
                      "escenarios_meta_pct": round(100 * (s["mejora"] >= 10).mean(), 1)})
    return pd.DataFrame(filas)


def figura_recursos(rec):
    fig, ax = plt.subplots(figsize=(6.5, 3.4))
    for _, f in rec.iterrows():
        color = "#0098cd" if "IA" in f["politica"] else "#f2a23a"
        ax.scatter(f["ordenes_maquina_dia"], f["mejora_oee_pct"], s=60, color=color, zorder=3)
        ax.annotate(f["politica"], (f["ordenes_maquina_dia"], f["mejora_oee_pct"]),
                    textcoords="offset points", xytext=(6, -3), fontsize=7)
    ax.axhline(10, color="#555555", ls="--", lw=0.8)
    ax.text(0.1, 10.15, "meta registrada (10 %)", fontsize=7, color="#555555")
    ax.set_xlabel("Órdenes por máquina y día")
    ax.set_ylabel("Mejora relativa del OEE (%)")
    ax.set_xlim(0, 1.6)
    ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(C.FIGURAS / "recursos.png", dpi=180)
    plt.close()


def figura_viabilidad(via):
    politicas = [p for p, _ in SENSIBILIDAD]
    fig, ejes = plt.subplots(1, len(politicas), figsize=(7.6, 2.9), sharey=True)
    for ax, politica in zip(ejes, politicas):
        datos = via[(via["politica"] == politica) & (via["ruido_sensor"] != "")]
        mapa = datos.pivot(index="duracion_acciones", columns="ruido_sensor", values="mediana_mejora_pct")
        imagen = ax.imshow(mapa.values, cmap="Blues", vmin=0, vmax=12)
        for i in range(mapa.shape[0]):
            for j in range(mapa.shape[1]):
                v = mapa.values[i, j]
                ax.text(j, i, f"{v:.1f}".replace(".", ","), ha="center", va="center", fontsize=8,
                        color="white" if v > 7 else "black")
        ax.set_xticks(range(mapa.shape[1]), mapa.columns, fontsize=7)
        ax.set_yticks(range(mapa.shape[0]), mapa.index, fontsize=7)
        ax.set_title(politica, fontsize=8)
        ax.set_xlabel("Ruido de sensores (×)", fontsize=7)
    ejes[0].set_ylabel("Duración de acciones (×)", fontsize=7)
    fig.colorbar(imagen, ax=ejes, shrink=0.8, label="Mediana de mejora (%)")
    plt.savefig(C.FIGURAS / "viabilidad.png", dpi=180, bbox_inches="tight")
    plt.close()


def main():
    rec = tabla_recursos()
    via = tabla_viabilidad()
    rec.to_csv(C.SALIDA / "decision_recursos.csv", index=False)
    via.to_csv(C.SALIDA / "decision_viabilidad.csv", index=False)
    figura_recursos(rec)
    figura_viabilidad(via)
    print("Carga de mantenimiento (por réplica de 90 días):")
    print(rec.to_string(index=False))
    print("\nZona de viabilidad:")
    print(via[via["ruido_sensor"] == ""].to_string(index=False))


if __name__ == "__main__":
    main()
