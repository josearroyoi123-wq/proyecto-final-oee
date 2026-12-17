"""Figuras de la vista de resultados. El color identifica la política y no cambia entre gráficos."""
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

import config as C

# Paleta validada para daltonismo; la práctica actual va en gris por ser la referencia.
COLOR = {"Práctica actual": "#8c8c8c", "IA": "#257de0", "Reglas": "#f47230", "Reglas reajustadas": "#00b894",
         "IA rediseñada": "#8a5cd6"}
META = "#8c8c8c"


def _formato(figura, alto, leyenda=False):
    figura.update_layout(height=alto, margin=dict(t=36, b=10, l=10, r=20), showlegend=leyenda,
                         legend=dict(orientation="h", y=1.15, x=0), separators=",.", bargap=0.35)
    return figura


def _metas(figura, escala=100):
    figura.add_vline(x=escala * C.META_RELATIVA, line=dict(color=META, width=2, dash="dash"),
                     annotation_text=f"Meta registrada {C.META_RELATIVA:.0%}", annotation_position="top left")


def mejora(politicas):
    """Mejora relativa por política, con la meta registrada como referencia."""
    nombres = [p["nombre"] for p in politicas]
    valores = [100 * p["mejora"] for p in politicas]
    figura = go.Figure(go.Bar(
        y=nombres, x=valores, orientation="h", width=0.55,
        marker=dict(color=[COLOR[p["color"]] for p in politicas], cornerradius=4),
        error_x=dict(type="data", symmetric=False, thickness=1.5,
                     array=[100 * (p["sup"] - p["mejora"]) for p in politicas],
                     arrayminus=[100 * (p["mejora"] - p["inf"]) for p in politicas]),
        text=[f"{v:+.1f} %".replace(".", ",") for v in valores], textposition="inside", insidetextanchor="middle",
        customdata=[[100 * p["oee"], 100 * p["inf"], 100 * p["sup"]] for p in politicas],
        hovertemplate="%{y}<br>OEE %{customdata[0]:.1f} %<br>Mejora %{x:.2f} % "
                      "(IC 95 %: %{customdata[1]:.2f} a %{customdata[2]:.2f})<extra></extra>"))
    _metas(figura)
    figura.update_xaxes(title="Mejora relativa del OEE (%)", range=[0, max(valores) * 1.15])
    figura.update_yaxes(autorange="reversed")
    return _formato(figura, 300)


def factores(series):
    """Disponibilidad, rendimiento, calidad y OEE en paneles separados."""
    claves = ("disponibilidad", "rendimiento", "calidad", "oee")
    figura = make_subplots(rows=1, cols=4, subplot_titles=("Disponibilidad", "Rendimiento", "Calidad", "OEE"),
                           shared_yaxes=True, horizontal_spacing=0.03)
    for columna, clave in enumerate(claves, 1):
        for nombre, color, fila in series:
            valor = 100 * float(fila[clave])
            figura.add_bar(row=1, col=columna, x=[nombre], y=[valor], name=nombre, legendgroup=nombre,
                           showlegend=columna == 1, marker=dict(color=COLOR[color], cornerradius=4),
                           text=[f"{valor:.1f}".replace(".", ",")], textposition="outside", cliponaxis=False,
                           hovertemplate=f"{nombre}<br>%{{y:.1f}} %<extra></extra>")
    figura.update_xaxes(showticklabels=False)
    figura.update_yaxes(range=[0, 108])
    figura.update_layout(bargap=0.08)
    figura = _formato(figura, 340, leyenda=True)
    figura.update_layout(legend=dict(orientation="h", y=-0.05, x=0), bargap=0.08)
    return figura


def escenarios(series):
    """Curva de cumplimiento: qué parte de los escenarios alcanza al menos cada mejora."""
    eje = np.linspace(-4, 15, 191)
    figura = go.Figure()
    for nombre, color, mejoras in series:
        figura.add_scatter(x=eje, y=[100 * np.mean(100 * mejoras >= v) for v in eje], name=nombre, mode="lines",
                           line=dict(color=COLOR[color], width=2.5),
                           hovertemplate="%{y:.1f} % de escenarios<extra>" + nombre + "</extra>")
    _metas(figura, 100)
    figura.update_layout(hovermode="x unified")
    figura.update_xaxes(title="Mejora relativa mínima del OEE (%)", ticksuffix=" %")
    figura.update_yaxes(title="Escenarios que la alcanzan (%)", range=[0, 102])
    return _formato(figura, 380, leyenda=True)


def sensibilidad(correlaciones):
    """Supuestos que más cambian la mejora: azul la favorece, rojo la reduce."""
    etiquetas = {"eficacia": "Eficacia de las acciones", "duracion_acciones": "Duración de las acciones",
                 "ruido_sensor": "Ruido de los sensores", "antelacion": "Antelación del deterioro",
                 "frecuencia_subitas": "Frecuencia de averías súbitas", "frecuencia_deterioro": "Frecuencia de deterioro",
                 "reparacion": "Duración de las reparaciones", "desgaste": "Desgaste de velocidad",
                 "defectos_deriva": "Defectos por deriva", "cuadrillas": "Número de cuadrillas"}
    orden = sorted(correlaciones.items(), key=lambda par: par[1])
    figura = go.Figure(go.Bar(
        y=[etiquetas[k] for k, _ in orden], x=[v for _, v in orden], orientation="h",
        marker=dict(color=["#ec4647" if v < 0 else "#257de0" for _, v in orden], cornerradius=4),
        hovertemplate="%{y}: %{x:.2f}<extra></extra>"))
    figura.update_xaxes(title="Correlación de Spearman con la mejora (negativa reduce, positiva aumenta)",
                        range=[-0.65, 0.65])
    return _formato(figura, 360)


def ordenes(series):
    """Carga de trabajo que exige cada política, por máquina y día."""
    figura = go.Figure()
    for nombre, color, fila in series:
        valores = [float(fila[k]) / (6 * 90) for k in ("mant", "vel", "cal")]
        figura.add_bar(x=["Mantenimiento", "Ajuste de velocidad", "Ajuste de calidad"], y=valores, name=nombre,
                       marker=dict(color=COLOR[color], cornerradius=4),
                       text=[f"{v:.2f}".replace(".", ",") for v in valores], textposition="outside", cliponaxis=False,
                       hovertemplate=nombre + "<br>%{y:.2f} órdenes por máquina y día<extra></extra>")
    figura.update_layout(barmode="group", bargroupgap=0.06)
    figura.update_yaxes(title="Órdenes por máquina y día", rangemode="tozero")
    return _formato(figura, 340, leyenda=True)


def modelos(tabla):
    """PR-AUC de cada algoritmo; la línea marca lo que daría acertar al azar."""
    objetivos = (("fallo", "Avería 24 h"), ("vel", "Rendimiento 8 h"), ("cal", "Calidad 4 h"))
    figura = make_subplots(rows=1, cols=3, subplot_titles=[t for _, t in objetivos], shared_yaxes=True,
                           horizontal_spacing=0.03)
    for columna, (clave, _) in enumerate(objetivos, 1):
        t = tabla[tabla["objetivo"] == clave]
        figura.add_bar(row=1, col=columna, x=t["modelo"], y=t["PR-AUC"], marker=dict(color="#257de0", cornerradius=4),
                       text=[f"{v:.2f}".replace(".", ",") for v in t["PR-AUC"]], textposition="outside",
                       cliponaxis=False, hovertemplate="%{x}<br>PR-AUC %{y:.3f}<extra></extra>")
        figura.add_hline(row=1, col=columna, y=t["Prevalencia"].iloc[0], line=dict(color=META, width=2, dash="dot"))
    figura.update_yaxes(range=[0, 1.08])
    figura.update_xaxes(tickangle=-35)
    return _formato(figura, 380)
