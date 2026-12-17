"""Políticas de decisión: reglas sobre sensores y modelos de aprendizaje automático."""
import joblib
import numpy as np

import config as C
from gemelo import VARIABLES

COL = {n: i for i, n in enumerate(VARIABLES)}
MODULOS = {"mant": "fallo", "vel": "vel", "cal": "cal"}
REJILLA_IA = {"mant": [0.2, 0.3, 0.4, 0.55, 0.7, 0.85], "vel": [0.5, 0.65, 0.8, 0.9, 0.95, 0.98],
              "cal": [0.1, 0.18, 0.26, 0.34, 0.45, 0.6]}
REJILLA_REGLAS = {"mant": [0.45, 0.65, 0.85, 1.1, 1.4, 1.8], "vel": [0.08, 0.10, 0.12, 0.14, 0.17, 0.20],
                  "cal": [0.45, 0.6, 0.75, 0.9, 1.1, 1.4]}


def ia(umbrales):
    modelos = joblib.load(C.SALIDA / "modelos.joblib")

    def decidir(g):
        x = g.variables()
        pide = {}
        for modulo, umbral in umbrales.items():
            p = modelos[MODULOS[modulo]].predict(x).reshape(g.R, g.M)
            pide[modulo] = (p >= umbral, p)
        return pide
    return decidir


def reglas(umbrales):
    def decidir(g):
        x = g.variables().reshape(g.R, g.M, -1)
        valor = {"mant": x[..., COL["vibracion_1h"]], "vel": -x[..., COL["velocidad_1h"]],
                 "cal": np.abs(x[..., COL["temp_proceso_1h"]])}
        return {m: (valor[m] >= u, valor[m]) for m, u in umbrales.items()}
    return decidir


def por_modelos(modelos, umbrales):
    """Política con modelos ya cargados; la salida puede ser una probabilidad o una pérdida prevista."""
    def decidir(g):
        x = g.variables()
        pide = {}
        for modulo, umbral in umbrales.items():
            p = modelos[modulo].predict(x).reshape(g.R, g.M)
            pide[modulo] = (p >= umbral, p)
        return pide
    return decidir
