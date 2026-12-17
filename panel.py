"""Panel del gemelo digital. Ejecutar con: python -m streamlit run panel.py"""
import json

import joblib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import config as C
import vista_resultados
from gemelo import Gemelo
from graficos import COLOR
from iteracion2 import hibrida
from politicas import ia, por_modelos

DIAS, CALENTAMIENTO = 30, 30
NOMBRES = {"mant": "Avería 24 h", "vel": "Pérdida de rendimiento", "cal": "Riesgo de calidad"}
ICONOS = ["🟢", "🔴", "🔧", "⏸️", "🛠️"]
ESTADOS = ["En marcha", "Avería", "Preventivo", "Cambio o material", "Intervención propuesta"]
ORDENES = {"mant": "Planificar mantenimiento mecánico ya (revisar rodamientos y vibración).",
           "vel": "Ajustar y lubricar para recuperar velocidad.",
           "cal": "Corregir temperatura y presión de proceso."}


@st.cache_data(show_spinner="Simulando la línea con y sin el sistema...")
def reproducir(semilla, politica):
    """Dos plantas idénticas en paralelo: práctica actual y la política elegida."""
    resumen = json.loads((C.SALIDA / "comparacion.json").read_text(encoding="utf-8"))
    segunda = json.loads((C.SALIDA / "iteracion2.json").read_text(encoding="utf-8"))
    modelos = ia(resumen["umbrales_ia"])
    if politica == "Propuesta (reglas)":
        diseno = {m: tuple(v) for m, v in segunda["disenos"][segunda["propuesta"]].items()}
        umbrales = {m: v[1] for m, v in diseno.items()}
        decidir = hibrida(diseno)
    elif politica == "IA rediseñada":
        tercera = json.loads((C.SALIDA / "iteracion3" / "disenos.json").read_text(encoding="utf-8"))
        variantes = joblib.load(C.SALIDA / "iteracion3" / "modelos.joblib")
        umbrales = tercera["disenos"][tercera["propuesta"]]["umbrales"]
        decidir = por_modelos(variantes[tercera["propuesta"]], umbrales)
        # Sus salidas (riesgo y pérdidas previstas) son las que se muestran en cada máquina.
        modelos = decidir
    else:
        umbrales, decidir = resumen["umbrales_ia"], modelos
    actual, con = Gemelo(1, semilla), Gemelo(1, semilla)
    horas, acumulado = [], {"actual": np.zeros(5), "ia": np.zeros(5)}
    claves = ("programado", "marcha", "ideal", "piezas", "buenas")
    for paso in range((CALENTAMIENTO + DIAS) * C.PASOS_DIA):
        medir = paso >= CALENTAMIENTO * C.PASOS_DIA
        salidas = {"actual": actual.paso(), "ia": con.paso()}
        if medir:
            for k, s in salidas.items():
                acumulado[k] += [s[c].sum() for c in claves]
        if medir and paso % 4 == 3:
            pide = decidir(con)
            registro = {"hora": (paso - CALENTAMIENTO * C.PASOS_DIA) // 4, "estado": con.tipo[0].copy(),
                        "p": {m: v[1][0].copy() for m, v in modelos(con).items()},
                        "aviso": {m: v[0][0].copy() for m, v in pide.items()}}
            for k, a in acumulado.items():
                prog, marcha, ideal, piezas, buenas = a
                registro[k] = (marcha / prog) * (piezas / ideal) * (buenas / piezas)
            hechas = con.actuar(pide)
            registro["ordenes"] = {m: v[0].copy() for m, v in hechas.items()}
            registro["umbrales"] = umbrales
            horas.append(registro)
    return horas


def simulacion():
    """Pestaña que reproduce hora a hora la línea con y sin el sistema."""
    izq, der = st.columns([1, 2])
    semilla = izq.number_input("Escenario (semilla)", 1, 9999, 123)
    politica = der.radio("Quién da las órdenes", ["Modelos de IA", "Propuesta (reglas)", "IA rediseñada"],
                         horizontal=True)
    horas = reproducir(int(semilla), politica)
    i = st.slider("Hora de la simulación", 0, len(horas) - 1, 240)
    h = horas[i]
    a, b, c = st.columns(3)
    a.metric("OEE acumulado, práctica actual", f"{h['actual']:.1%}", border=True)
    b.metric("OEE acumulado, con el sistema", f"{h['ia']:.1%}", f"{h['ia'] / h['actual'] - 1:+.1%} relativo", border=True)
    c.metric(f"Meta: +{C.META_RELATIVA:.0%} relativo", f"{h['actual'] * (1 + C.META_RELATIVA):.1%}", border=True)
    st.caption("Un solo escenario puede quedar por encima o por debajo del promedio.")

    st.subheader("Estado de las máquinas")
    columnas = st.columns(3)
    for m, nombre in enumerate(C.MAQUINAS):
        with columnas[m % 3].container(border=True):
            activos = [NOMBRES[mod] for mod, v in h["aviso"].items() if v[m]]
            st.markdown(f"**{nombre}**  \n{ICONOS[h['estado'][m]]} {ESTADOS[h['estado'][m]]}")
            for mod, titulo in NOMBRES.items():
                if mod not in h["p"]:
                    continue
                valor = float(h["p"][mod][m])
                if politica == "IA rediseñada" and mod != "mant":
                    # Una pérdida prevista es pequeña: la barra se escala para que el umbral quede a la mitad.
                    limite = h["umbrales"][mod]
                    nombre_perdida = "Pérdida de velocidad prevista" if mod == "vel" else "Rechazo previsto"
                    st.progress(min(max(valor / (2 * limite), 0.0), 1.0),
                                text=f"{nombre_perdida}: {valor:.1%} (actúa desde {limite:.0%})")
                else:
                    st.progress(valor, text=f"{titulo}: {valor:.0%}")
            st.caption("🔔 Aviso: " + ", ".join(activos) if activos else "Sin aviso")
    if politica == "IA rediseñada":
        st.caption("Avería: probabilidad. Velocidad y calidad: pérdida prevista; la mitad de la barra es el umbral.")
    else:
        st.caption("Las barras son probabilidades de los modelos; el aviso depende de la política elegida.")

    st.subheader("Órdenes emitidas en esta hora")
    emitidas = [(C.MAQUINAS[m], ORDENES[mod]) for mod, v in h["ordenes"].items() for m in np.flatnonzero(v)]
    for maquina, texto in emitidas:
        st.warning(f"**{maquina}:** {texto}")
    if not emitidas:
        st.success("Sin órdenes nuevas.")

    st.subheader("OEE acumulado")
    figura = go.Figure()
    for clave, nombre, color in (("actual", "Práctica actual", "Práctica actual"),
                                 ("ia", "Con el sistema", {"Modelos de IA": "IA", "IA rediseñada": "IA rediseñada"}
                                  .get(politica, "Reglas reajustadas"))):
        figura.add_scatter(x=[r["hora"] for r in horas[24:i + 1]], y=[100 * r[clave] for r in horas[24:i + 1]],
                           name=nombre, line=dict(color=COLOR[color], width=2.5))
    figura.update_layout(xaxis_title="Hora", yaxis_title="OEE (%)", height=330, margin=dict(t=10, b=10),
                         hovermode="x unified")
    st.plotly_chart(figura, width="stretch")


st.set_page_config(page_title="OEE simulado", layout="wide")
st.title("OEE predictivo en una línea de seis máquinas")
st.caption("Planta totalmente simulada. Las cifras no describen una fábrica real.")
try:
    resultados, directo = st.tabs(["Resultados", "Simulación hora a hora"])
    with resultados:
        vista_resultados.mostrar()
    with directo:
        simulacion()
except FileNotFoundError as error:
    st.error(f"Faltan resultados: ejecuta modelos.py, comparar.py, iteracion2.py, propuesta.py e iteracion3.py. Detalle: {error}")
