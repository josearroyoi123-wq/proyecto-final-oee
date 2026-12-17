"""Mide cuánto tarda una decisión para las seis máquinas: variables más los tres modelos."""
import json
import time

import numpy as np

import config as C
from gemelo import Gemelo
from politicas import ia

REPETICIONES = 500


def main():
    umbrales = json.loads((C.SALIDA / "comparacion.json").read_text(encoding="utf-8"))["umbrales_ia"]
    decidir, planta = ia(umbrales), Gemelo(1, 123)
    for _ in range(C.PASOS_DIA):
        planta.paso()
    tiempos = []
    for _ in range(REPETICIONES):
        t0 = time.perf_counter()
        decidir(planta)
        tiempos.append(1000 * (time.perf_counter() - t0))
    res = {"mediana_ms": float(np.median(tiempos)), "p95_ms": float(np.percentile(tiempos, 95)),
           "repeticiones": REPETICIONES}
    (C.SALIDA / "latencia.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(res)


if __name__ == "__main__":
    try:
        main()
    except (FileNotFoundError, KeyError, ValueError) as error:
        raise SystemExit(f"No se pudo medir la latencia: {error}")
