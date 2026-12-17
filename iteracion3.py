"""Tercera iteración, EXPLORATORIA y posterior a los resultados de las dos anteriores.

La planta, las acciones y los supuestos no cambian. Se prueban dos mejoras de la IA:
  1. Más historial: cinco años de datos en lugar de uno.
  2. Decidir según la magnitud de la pérdida prevista (regresión) en rendimiento y calidad, en vez
     de la probabilidad de cruzar un límite fijo. El umbral de actuación es el punto en que compensa
     parar, y se localiza en las réplicas de validación.
El módulo de averías sigue siendo un clasificador en todas las variantes.
"""
import datetime
import json

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, mean_absolute_error

import comparar
import config as C
from comparar import DIAS, REPLICAS_PRUEBA, REPLICAS_VAL, intervalo, medir
from gemelo import VARIABLES, oee, simular
from iteracion2 import hibrida
from modelos import bloques, lgbm
from politicas import ia

SEMILLA_HISTORICO_EXTRA = 107
ANIOS_EXTRA = 4
SEMILLA_PRUEBA_3 = 8888
SALIDA_3 = C.SALIDA / "iteracion3"

REJILLA_PROB = {"mant": [0.15, 0.2, 0.3, 0.4, 0.55, 0.7, 0.85],
                "vel": [0.05, 0.1, 0.2, 0.35, 0.5, 0.65, 0.8, 0.9],
                "cal": [0.03, 0.06, 0.1, 0.18, 0.26, 0.34, 0.45]}
REJILLA_MAGNITUD = {"mant": REJILLA_PROB["mant"],
                    "vel": [0.07, 0.08, 0.09, 0.10, 0.11, 0.12, 0.14, 0.17, 0.20],
                    "cal": [0.040, 0.045, 0.050, 0.055, 0.060, 0.070, 0.080, 0.090, 0.110]}

PROTOCOLO = f"""
## Tercera iteración (añadida {{fecha}}, después de ver los resultados anteriores)
- No cambian config.py, gemelo.py, la planta ni las acciones.
- Variantes de IA: (a) clasificadores con 5 años de historial; (b) regresión de la pérdida prevista en
  rendimiento y calidad con 1 año; (c) la misma regresión con 5 años. Averías: siempre clasificador.
- Los 4 años adicionales usan la semilla {SEMILLA_HISTORICO_EXTRA}. Hiperparámetros de LightGBM sin cambios.
- Rejillas de umbrales fijadas en iteracion3.py antes de ejecutar. Ajuste por coordenadas (dos vueltas)
  en las réplicas de validación (semilla {C.SEMILLA_VALIDACION}).
- La propuesta es la variante con mayor OEE en validación. Evaluación única con la semilla
  {SEMILLA_PRUEBA_3} ({REPLICAS_PRUEBA} réplicas) y sensibilidad de 400 escenarios.
- Meta de referencia: la registrada (+10 %). No se repite si no se alcanza.
- Es exploratoria: el resultado registrado sigue siendo el de la IA original.
"""


def objetivos(d):
    """Mismas ventanas futuras que en modelos.historico(), más las magnitudes continuas."""
    tablas = []
    for _, g in d.groupby("maquina", sort=False):
        g = g.copy()
        averia = g["averia"].astype(float)
        g["y_fallo"] = averia[::-1].shift(1).rolling(96, min_periods=1).max()[::-1]
        fut = lambda c, n: g[c][::-1].shift(1).rolling(n, min_periods=n // 4).mean()[::-1]
        rend, defectos = fut("rend", 32), fut("defectos", 16)
        g["y_vel"] = np.where(rend.isna(), np.nan, rend < 0.82)
        g["y_cal"] = np.where(defectos.isna(), np.nan, defectos > 0.09)
        g["m_vel"] = 1 - rend
        g["m_cal"] = defectos
        tablas.append(g)
    return pd.concat(tablas, ignore_index=True)


def anios_extra():
    """Cuatro años independientes de la línea con la práctica actual."""
    _, log = simular(ANIOS_EXTRA, 365, SEMILLA_HISTORICO_EXTRA, registrar=True)
    claves = [k for k in log[0] if k != "x"]
    x = np.stack([p["x"] for p in log]).reshape(len(log), ANIOS_EXTRA, len(C.MAQUINAS), -1)
    a = {k: np.stack([p[k] for p in log]) for k in claves}
    anios = []
    for r in range(ANIOS_EXTRA):
        tablas = []
        for m in range(len(C.MAQUINAS)):
            d = pd.DataFrame(x[:, r, m], columns=VARIABLES)
            for k in claves:
                d[k] = a[k][:, r, m]
            d["paso"] = np.arange(len(log))
            tablas.append(d)
        anios.append(objetivos(pd.concat(tablas, ignore_index=True)))
    return anios


def regresor(xtr, ytr, xva, yva):
    m = lgb.LGBMRegressor(n_estimators=1000, learning_rate=0.02, num_leaves=23, min_child_samples=200,
                          colsample_bytree=0.8, reg_lambda=2.0, random_state=C.SEMILLA_HISTORICO, verbose=-1)
    m.fit(xtr, ytr, eval_set=[(xva, yva)], callbacks=[lgb.early_stopping(60, verbose=False)])
    return m


def entrenar(anios, columnas):
    """columnas = {modulo: columna objetivo}. Cada año aporta sus bloques de entrenamiento y validación."""
    modelos = {}
    for modulo, col in columnas.items():
        partes = {"tr": [], "va": []}
        for d in anios:
            tr, va, _ = bloques(d)
            ok = d[col].notna()
            partes["tr"].append(d.loc[tr & ok, VARIABLES + [col]])
            partes["va"].append(d.loc[va & ok, VARIABLES + [col]])
        tr, va = (pd.concat(partes[k]) for k in ("tr", "va"))
        if col.startswith("m_"):
            m = regresor(tr[VARIABLES], tr[col], va[VARIABLES], va[col])
        else:
            m = lgbm(tr[VARIABLES], tr[col].astype(int), va[VARIABLES], va[col].astype(int))
        modelos[modulo] = m.booster_
        print(f"  {col}: {len(tr)} filas de entrenamiento", flush=True)
    return modelos


def calidad_modelos(variantes, original):
    """Todos se miden en el mismo bloque de prueba del año original, nunca usado para entrenar."""
    _, _, te = bloques(original)
    filas = []
    for nombre, modelos in variantes.items():
        for modulo, m in modelos.items():
            magnitud = nombre.startswith("Pérdida") and modulo != "mant"
            col = ("m_" if magnitud else "y_") + {"mant": "fallo", "vel": "vel", "cal": "cal"}[modulo]
            z = original[te & original[col].notna()]
            p = m.predict(z[VARIABLES])
            if magnitud:
                filas.append({"variante": nombre, "modulo": modulo, "metrica": "MAE", "valor": mean_absolute_error(z[col], p)})
            else:
                filas.append({"variante": nombre, "modulo": modulo, "metrica": "PR-AUC",
                              "valor": average_precision_score(z[col].astype(int), p)})
    return pd.DataFrame(filas)


def politica(modelos, umbrales):
    def decidir(g):
        x = g.variables()
        pide = {}
        for modulo, umbral in umbrales.items():
            p = modelos[modulo].predict(x).reshape(g.R, g.M)
            pide[modulo] = (p >= umbral, p)
        return pide
    return decidir


def main():
    registro = C.RAIZ / "PREREGISTRO.md"
    texto = registro.read_text(encoding="utf-8")
    if "Tercera iteración" in texto:
        raise ValueError("la tercera iteración ya está registrada; no se repite sobre resultados vistos")
    SALIDA_3.mkdir(exist_ok=True)
    registro.write_text(texto + PROTOCOLO.replace("{fecha}", f"{datetime.datetime.now():%Y-%m-%d %H:%M}"),
                        encoding="utf-8")

    print("Datos", flush=True)
    original = objetivos(pd.read_parquet(C.DATOS / "historico.parquet"))
    cinco = [original] + anios_extra()
    clases = {"mant": "y_fallo", "vel": "y_vel", "cal": "y_cal"}
    magnitudes = {"mant": "y_fallo", "vel": "m_vel", "cal": "m_cal"}
    print("Entrenamiento", flush=True)
    base_1 = joblib.load(C.SALIDA / "modelos.joblib")
    variantes = {"Clasificadores 5 años": entrenar(cinco, clases),
                 "Pérdida prevista 1 año": entrenar([original], magnitudes),
                 "Pérdida prevista 5 años": entrenar(cinco, magnitudes)}
    joblib.dump(variantes, SALIDA_3 / "modelos.joblib")
    referencia = {"Clasificadores 1 año": {"mant": base_1["fallo"], "vel": base_1["vel"], "cal": base_1["cal"]}}
    calidad = calidad_modelos({**referencia, **variantes}, original)
    calidad.to_csv(SALIDA_3 / "modelos.csv", index=False)
    print(calidad.round(4).to_string(index=False), flush=True)

    disenos = {}
    for nombre, modelos in variantes.items():
        print("Ajuste", nombre, flush=True)
        rejilla = REJILLA_MAGNITUD if nombre.startswith("Pérdida") else REJILLA_PROB
        u, _ = comparar.ajustar(lambda u, m=modelos: politica(m, u), rejilla)
        val = float(oee(simular(REPLICAS_VAL, DIAS, C.SEMILLA_VALIDACION, politica(modelos, u)))["oee"].mean())
        disenos[nombre] = {"umbrales": u, "validacion": val}
    propuesta = max(disenos, key=lambda n: disenos[n]["validacion"])
    (SALIDA_3 / "disenos.json").write_text(json.dumps({"propuesta": propuesta, "disenos": disenos}, indent=2,
                                                      ensure_ascii=False), encoding="utf-8")

    print("Prueba única", flush=True)
    previos = json.loads((C.SALIDA / "iteracion2.json").read_text(encoding="utf-8"))["disenos"]
    politicas = {"IA reajustada (iteración 2)": ia({m: u for m, (_, u) in previos["IA reajustada"].items()}),
                 "Reglas reajustadas (iteración 2)": hibrida(previos["Reglas reajustadas"])}
    politicas.update({n: politica(variantes[n], d["umbrales"]) for n, d in disenos.items()})
    base = medir(None, SEMILLA_PRUEBA_3, REPLICAS_PRUEBA)
    corridas = {"Práctica actual": base}
    corridas.update({n: medir(p, SEMILLA_PRUEBA_3, REPLICAS_PRUEBA) for n, p in politicas.items()})
    filas = {}
    for n, r in corridas.items():
        rel = (r["oee"] / base["oee"] - 1).to_numpy()
        filas[n] = {**r.mean().to_dict(), "validacion": disenos.get(n, {}).get("validacion"),
                    "mejora_rel": float(r["oee"].mean() / base["oee"].mean() - 1),
                    "mejora_pp": float(100 * (r["oee"] - base["oee"]).mean()),
                    "ic_rel_inf": intervalo(rel)[0], "ic_rel_sup": intervalo(rel)[1],
                    "replicas_sobre_meta": float((rel >= C.META_RELATIVA).mean())}
    tabla = pd.DataFrame(filas).T.astype(float)
    tabla.to_csv(SALIDA_3 / "politicas.csv")
    print(tabla.round(4).T.to_string(), flush=True)

    print("Sensibilidad de la propuesta:", propuesta, flush=True)
    # comparar.sensibilidad escribe en C.SALIDA y construye la política con comparar.ia:
    # se redirigen ambos en memoria para no pisar los resultados anteriores.
    C.SALIDA = SALIDA_3
    comparar.ia = lambda u: politica(variantes[propuesta], u)
    s, _ = comparar.sensibilidad(disenos[propuesta]["umbrales"])
    resumen = {"propuesta": propuesta, "cuantiles": [float(v) for v in s["mejora_rel"].quantile([0.05, 0.5, 0.95])],
               "sobre_meta": float((s["mejora_rel"] >= C.META_RELATIVA).mean()),
               "negativa": float((s["mejora_rel"] < 0).mean())}
    (SALIDA_3 / "resumen.json").write_text(json.dumps(resumen, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(resumen, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    try:
        main()
    except (FileNotFoundError, ValueError, KeyError) as error:
        raise SystemExit(f"Error en la tercera iteración: {error}")
