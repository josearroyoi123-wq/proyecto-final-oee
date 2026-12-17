"""Segunda iteración, declarada como POSTERIOR al resultado registrado.

La planta y los supuestos no cambian. Cambia el diseño de la política: cada módulo puede decidir
con el modelo o con la regla, y las rejillas de umbrales se amplían porque varios óptimos de la
primera ronda quedaron en el borde. La evaluación usa una semilla no vista (7777).
"""
import datetime
import json

import pandas as pd

import config as C
from comparar import DIAS, REPLICAS_PRUEBA, REPLICAS_SENS, REPLICAS_VAL, intervalo, medir
from gemelo import oee, simular
from politicas import REJILLA_IA, REJILLA_REGLAS, ia, reglas

SEMILLA_PRUEBA_2 = 7777
EXTRA_IA = {"mant": [], "vel": [0.2, 0.35], "cal": [0.03, 0.06]}
EXTRA_REGLAS = {"mant": [0.55], "vel": [0.04, 0.06], "cal": [0.25, 0.35]}


def hibrida(diseno):
    """diseno = {modulo: (fuente, umbral)} con fuente 'ia' o 'regla'."""
    u_ia = {m: u for m, (f, u) in diseno.items() if f == "ia"}
    u_re = {m: u for m, (f, u) in diseno.items() if f == "regla"}
    a, b = (ia(u_ia) if u_ia else None), (reglas(u_re) if u_re else None)

    def decidir(g):
        pide = {}
        for politica in (a, b):
            if politica:
                pide.update(politica(g))
        return pide
    return decidir


def buscar(fuentes):
    """Búsqueda por coordenadas sobre las mismas réplicas de validación."""
    opciones = {m: [(f, u) for f in fuentes
                    for u in sorted((REJILLA_IA if f == "ia" else REJILLA_REGLAS)[m]
                                    + (EXTRA_IA if f == "ia" else EXTRA_REGLAS)[m])]
                for m in ("mant", "vel", "cal")}
    diseno, cache = {}, {}

    def valor(d):
        clave = tuple(sorted(d.items()))
        if clave not in cache:
            cache[clave] = float(oee(simular(REPLICAS_VAL, DIAS, C.SEMILLA_VALIDACION, hibrida(d) if d else None))["oee"].mean())
        return cache[clave]

    for vuelta in range(2):
        for m, ops in opciones.items():
            resto = {k: v for k, v in diseno.items() if k != m}
            actual = diseno.get(m)
            if vuelta and actual:
                i = ops.index(actual)
                ops = [o for o in ops[max(0, i - 1):i + 2] if o[0] == actual[0]]
                ops += [actual] if actual not in ops else []
            candidatos = [resto] + [{**resto, m: o} for o in ops]
            diseno = max(candidatos, key=valor)
            print(f"  {fuentes} vuelta {vuelta + 1} {m}: {diseno.get(m)} -> {valor(diseno):.4f}", flush=True)
    return diseno, valor(diseno)


def main():
    registro = C.RAIZ / "PREREGISTRO.md"
    texto = registro.read_text(encoding="utf-8")
    if "Segunda iteración" not in texto:
        resultado = pd.read_csv(C.SALIDA / "politicas.csv", index_col=0).loc["IA", "mejora_rel"]
        registro.write_text(texto + f"""
## Resultado de la prueba registrada
La política de IA mejoró el OEE un {100 * resultado:.2f} % relativo: **la meta del 10 % no se cumplió**.

## Segunda iteración (añadida {datetime.datetime.now():%Y-%m-%d %H:%M}, después de ver ese resultado)
- No cambian la planta, las acciones ni los modelos.
- Se amplían las rejillas de umbrales y se admite una política híbrida (modelo o regla por módulo).
- IA, reglas e híbrida se reajustan en validación (semilla {C.SEMILLA_VALIDACION}) con el mismo procedimiento.
- Evaluación única con una semilla no vista ({SEMILLA_PRUEBA_2}). La mejor en validación es la propuesta.
- Es un análisis exploratorio: no sustituye al resultado registrado.
""", encoding="utf-8")
    disenos = {"IA reajustada": buscar(("ia",)), "Reglas reajustadas": buscar(("regla",)),
               "Híbrida": buscar(("ia", "regla"))}
    base = medir(None, SEMILLA_PRUEBA_2, REPLICAS_PRUEBA)
    corridas = {"Práctica actual": base}
    corridas.update({n: medir(hibrida(d), SEMILLA_PRUEBA_2, REPLICAS_PRUEBA) for n, (d, _) in disenos.items()})
    filas = {}
    for n, r in corridas.items():
        rel = (r["oee"] / base["oee"] - 1).to_numpy()
        filas[n] = {**r.mean().to_dict(), "validacion": disenos[n][1] if n in disenos else None,
                    "mejora_rel": float(r["oee"].mean() / base["oee"].mean() - 1),
                    "mejora_pp": float(100 * (r["oee"] - base["oee"]).mean()),
                    "ic_rel_inf": intervalo(rel)[0], "ic_rel_sup": intervalo(rel)[1],
                    "replicas_sobre_meta": float((rel >= C.META_RELATIVA).mean())}
    tabla = pd.DataFrame(filas).T
    tabla.to_csv(C.SALIDA / "iteracion2.csv")
    propuesta = max(disenos, key=lambda n: disenos[n][1])
    (C.SALIDA / "iteracion2.json").write_text(json.dumps(
        {"propuesta": propuesta, "disenos": {n: d for n, (d, _) in disenos.items()}}, indent=2, ensure_ascii=False),
        encoding="utf-8")
    print(tabla.astype(float).round(4).T.to_string()); print("Propuesta:", propuesta, disenos[propuesta][0])


if __name__ == "__main__":
    try:
        main()
    except (FileNotFoundError, ValueError, KeyError) as error:
        raise SystemExit(f"Error en la segunda iteración: {error}")
