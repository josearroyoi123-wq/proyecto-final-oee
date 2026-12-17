"""Pestaña de resultados del panel. Solo lee lo que ya está calculado en la carpeta resultados."""
import json

import pandas as pd
import streamlit as st

import config as C
import graficos as g


def _pct(valor, decimales=1):
    return f"{100 * valor:.{decimales}f} %".replace(".", ",")


@st.cache_data
def cargar():
    def tabla(nombre, indice=0):
        return pd.read_csv(C.SALIDA / nombre, index_col=indice)

    def objeto(nombre):
        return json.loads((C.SALIDA / nombre).read_text(encoding="utf-8"))

    return {"pol": tabla("politicas.csv"), "it2": tabla("iteracion2.csv"), "mod": tabla("modelos.csv", None),
            "s_ia": tabla("sensibilidad_ia.csv", None), "s_pr": tabla("sensibilidad_propuesta.csv", None),
            "comp": objeto("comparacion.json"), "prop": objeto("propuesta.json"),
            "it3": tabla("iteracion3/politicas.csv"), "s_n": tabla("iteracion3/sensibilidad.csv", None),
            "dis3": objeto("iteracion3/disenos.json"), "res3": objeto("iteracion3/resumen.json")}


def _tarjeta(columna, titulo, fila, nota):
    with columna.container(border=True):
        mejora = float(fila["mejora_rel"])
        st.metric(titulo, _pct(fila["oee"]), None if mejora == 0 else f"+{_pct(mejora)} relativo")
        st.caption(nota)


def _estado(mejora):
    return f"{'✅ supera' if mejora >= C.META_RELATIVA else '❌ no llega a'} la meta del {C.META_RELATIVA:.0%}"


def mostrar():
    d = cargar()
    pol, it2 = d["pol"], d["it2"]
    base, ia, reglas, nueva = (pol.loc["Práctica actual"], pol.loc["IA"], pol.loc["Reglas sobre sensores"],
                               it2.loc["Reglas reajustadas"])
    nueva_ia = d["it3"].loc[d["dis3"]["propuesta"]]
    reglas_3 = d["it3"].loc["Reglas reajustadas (iteración 2)"]
    # Correlaciones de la tercera iteración: no se guardan en su resumen, se calculan al vuelo.
    factores = d["s_n"].drop(columns=["oee_actual", "oee_ia", "mejora_rel"])
    corr_3 = factores.corrwith(d["s_n"]["mejora_rel"], method="spearman").to_dict()

    st.info(f"**La IA mejora el OEE un {_pct(ia['mejora_rel'])}** y no alcanza la meta registrada del "
            f"{C.META_RELATIVA:.0%}. En análisis posteriores y exploratorios la superan las reglas reajustadas y la "
            f"IA rediseñada ({_pct(nueva_ia['mejora_rel'])}).")

    columnas = st.columns(5)
    _tarjeta(columnas[0], "Práctica actual", base, "Punto de partida")
    _tarjeta(columnas[1], "Modelos de IA", ia, _estado(ia["mejora_rel"]))
    _tarjeta(columnas[2], "Reglas sobre sensores", reglas, _estado(reglas["mejora_rel"]))
    _tarjeta(columnas[3], "Reglas reajustadas", nueva, "Exploratorio · " + _estado(nueva["mejora_rel"]))
    _tarjeta(columnas[4], "IA rediseñada", nueva_ia, "Exploratorio · " + _estado(nueva_ia["mejora_rel"]))

    st.subheader("Mejora frente a la meta")
    politicas = [{"nombre": n, "color": c, "mejora": f["mejora_rel"], "inf": f["ic_rel_inf"], "sup": f["ic_rel_sup"],
                  "oee": f["oee"]} for n, c, f in (("IA", "IA", ia), ("Reglas sobre sensores", "Reglas", reglas),
                                                  ("Reglas reajustadas (exploratorio)", "Reglas reajustadas", nueva),
                                                  ("IA rediseñada (exploratorio)", "IA rediseñada", nueva_ia))]
    st.plotly_chart(g.mejora(politicas), width="stretch")
    st.caption("200 réplicas de 90 días. Cada ronda usó una semilla distinta; en la misma prueba que la IA "
               f"rediseñada, las reglas reajustadas lograron un {_pct(reglas_3['mejora_rel'])}.")

    series = [("Práctica actual", "Práctica actual", base), ("IA", "IA", ia), ("Reglas", "Reglas", reglas),
              ("Reglas reajustadas", "Reglas reajustadas", nueva), ("IA rediseñada", "IA rediseñada", nueva_ia)]
    st.subheader("De dónde sale la mejora (%)")
    st.plotly_chart(g.factores(series), width="stretch")

    st.subheader("¿Se mantiene si cambian los supuestos?")
    a, b, c = st.columns(3)
    a.metric(f"IA: escenarios que llegan al {C.META_RELATIVA:.0%}", _pct(d["comp"]["sens_sobre_meta"]), border=True)
    b.metric(f"IA rediseñada: escenarios que llegan al {C.META_RELATIVA:.0%}", _pct(d["res3"]["sobre_meta"]), border=True)
    c.metric("IA rediseñada: escenarios en que empeora", _pct(d["res3"]["negativa"]), border=True)
    st.plotly_chart(g.escenarios([("IA", "IA", d["s_ia"]["mejora_rel"].to_numpy()),
                                  ("Reglas reajustadas", "Reglas reajustadas", d["s_pr"]["mejora_rel"].to_numpy()),
                                  ("IA rediseñada", "IA rediseñada", d["s_n"]["mejora_rel"].to_numpy())]),
                    width="stretch")
    st.caption("400 escenarios simulados, sin reajustar modelos ni umbrales.")
    correlaciones = {"IA": d["comp"]["correlaciones"], "Reglas reajustadas": d["prop"]["correlaciones"],
                     "IA rediseñada": corr_3}
    quien = st.radio("Supuestos que más pesan en", list(correlaciones), horizontal=True)
    st.plotly_chart(g.sensibilidad(correlaciones[quien]), width="stretch")

    st.subheader("Qué exige a la planta")
    st.plotly_chart(g.ordenes([("IA", "IA", ia), ("Reglas", "Reglas", reglas),
                               ("Reglas reajustadas", "Reglas reajustadas", nueva),
                               ("IA rediseñada", "IA rediseñada", nueva_ia)]), width="stretch")
    averias = [f"{f['averias']:.1f}".replace(".", ",") for f in (base, ia, reglas, nueva, nueva_ia)]
    st.caption("Averías por réplica: {} con la práctica actual, {} con IA, {} con reglas, {} con reglas "
               "reajustadas y {} con IA rediseñada.".format(*averias))

    st.subheader("Calidad de los modelos (PR-AUC en el periodo de prueba)")
    st.plotly_chart(g.modelos(d["mod"]), width="stretch")
    st.caption("La línea punteada es la prevalencia, es decir, lo que se obtendría al azar.")

    with st.expander("Ver las cifras en tabla"):
        filas = pd.DataFrame({"Práctica actual": base, "IA": ia, "Reglas": reglas,
                              "Reglas reajustadas (exploratorio)": nueva,
                              "IA rediseñada (exploratorio)": nueva_ia}).T
        columnas_pct = {"disponibilidad": "Disponibilidad", "rendimiento": "Rendimiento", "calidad": "Calidad",
                        "oee": "OEE", "mejora_rel": "Mejora relativa"}
        vista = pd.DataFrame({titulo: filas[k].astype(float).map(_pct) for k, titulo in columnas_pct.items()})
        st.dataframe(vista, width="stretch")
        st.dataframe(d["mod"].round(3), hide_index=True, width="stretch")
