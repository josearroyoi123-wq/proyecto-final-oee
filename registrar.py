"""Fija por escrito la meta, el protocolo y la huella de los supuestos ANTES de comparar políticas."""
import datetime
import hashlib
import json

import config as C
from gemelo import oee, simular

if __name__ == "__main__":
    destino = C.RAIZ / "PREREGISTRO.md"
    if destino.exists():
        raise SystemExit("El preregistro ya existe; no se sobrescribe.")
    base = {k: float(v.mean()) for k, v in oee(simular(40, 150, 3)).items()}
    huella = hashlib.sha256((C.RAIZ / "config.py").read_bytes() + (C.RAIZ / "gemelo.py").read_bytes()).hexdigest()
    (C.SALIDA / "calibracion.json").write_text(json.dumps(base, indent=2), encoding="utf-8")
    destino.write_text(f"""# Registro previo a la comparación

Fecha y hora: {datetime.datetime.now():%Y-%m-%d %H:%M}
Huella SHA-256 de config.py + gemelo.py: `{huella}`

## Línea base (política actual, calibración)
OEE {base['oee']:.4f} | disponibilidad {base['disponibilidad']:.4f} | rendimiento {base['rendimiento']:.4f} | calidad {base['calidad']:.4f}

## Criterio de éxito
El OEE medio con la política de IA supera en al menos un {100 * C.META_RELATIVA:.0f} % relativo al de la política
actual, en 200 réplicas emparejadas de 90 días (semilla {C.SEMILLA_PRUEBA}), tras 30 días de calentamiento.

## Protocolo
- Modelos entrenados con un único año histórico (semilla {C.SEMILLA_HISTORICO}) bajo la política actual.
- Umbrales de la IA y de las reglas ajustados en las mismas réplicas de validación (semilla {C.SEMILLA_VALIDACION})
  con el mismo procedimiento, maximizando el OEE.
- La prueba se ejecuta una vez. Los supuestos no se modifican después de ver su resultado.
- Sensibilidad: 400 réplicas con supuestos aleatorios (semilla {C.SEMILLA_SENSIBILIDAD}), sin reajustar nada.
- Si no se alcanza la meta, se informa tal cual.

La línea base se calibró observando solo la política actual.
""", encoding="utf-8")
    print(destino.read_text(encoding="utf-8"))
