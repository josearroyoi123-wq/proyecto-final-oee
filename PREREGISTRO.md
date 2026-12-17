# Registro previo a la comparación

Fecha y hora: 2026-12-03 20:12
Huella SHA-256 de config.py + gemelo.py: `a15f5bba43214793df6fb7789c82ec9efb19e419822cfa5af73b9bdc5471b068`

## Línea base (política actual, calibración)
OEE 0.6557 | disponibilidad 0.8142 | rendimiento 0.8532 | calidad 0.9438

## Criterio de éxito
El OEE medio con la política de IA supera en al menos un 10 % relativo al de la política
actual, en 200 réplicas emparejadas de 90 días (semilla 5005), tras 30 días de calentamiento.

## Protocolo
- Modelos entrenados con un único año histórico (semilla 7) bajo la política actual.
- Umbrales de la IA y de las reglas ajustados en las mismas réplicas de validación (semilla 1001)
  con el mismo procedimiento, maximizando el OEE.
- La prueba se ejecuta una vez. Los supuestos no se modifican después de ver su resultado.
- Sensibilidad: 400 réplicas con supuestos aleatorios (semilla 9009), sin reajustar nada.
- Si no se alcanza la meta, se informa tal cual.

La línea base se calibró observando solo la política actual.

## Resultado de la prueba registrada
La política de IA mejoró el OEE un 8.13 % relativo: **la meta del 10 % no se cumplió**.

## Segunda iteración (añadida 2026-12-03 20:24, después de ver ese resultado)
- No cambian la planta, las acciones ni los modelos.
- Se amplían las rejillas de umbrales y se admite una política híbrida (modelo o regla por módulo).
- IA, reglas e híbrida se reajustan en validación (semilla 1001) con el mismo procedimiento.
- Evaluación única con una semilla no vista (7777). La mejor en validación es la propuesta.
- Es un análisis exploratorio: no sustituye al resultado registrado.

## Tercera iteración (añadida 2026-12-04 16:08, después de ver los resultados anteriores)
- No cambian config.py, gemelo.py, la planta ni las acciones.
- Variantes de IA: (a) clasificadores con 5 años de historial; (b) regresión de la pérdida prevista en
  rendimiento y calidad con 1 año; (c) la misma regresión con 5 años. Averías: siempre clasificador.
- Los 4 años adicionales usan la semilla 107. Hiperparámetros de LightGBM sin cambios.
- Rejillas de umbrales fijadas en iteracion3.py antes de ejecutar. Ajuste por coordenadas (dos vueltas)
  en las réplicas de validación (semilla 1001).
- La propuesta es la variante con mayor OEE en validación. Evaluación única con la semilla
  8888 (200 réplicas) y sensibilidad de 400 escenarios.
- Meta de referencia: la registrada (+10 %). No se repite si no se alcanza.
- Es exploratoria: el resultado registrado sigue siendo el de la IA original.

## Resultado de la tercera iteración (exploratoria)
- Propuesta elegida en validación: pérdida prevista con 1 año de historial (umbrales: avería 0.2, rendimiento 0.07, calidad 0.08).
- Prueba única (semilla 8888): mejora relativa 11.38 % (IC 95 % 11.27 a 11.50); 94.5 % de las réplicas llegan al 10 %.
- En la misma prueba: IA reajustada 9.01 %, reglas reajustadas 10.89 %, clasificadores 5 años 9.12 %, pérdida prevista 5 años 10.84 %.
- Sensibilidad (400 escenarios): mediana 6.57 %, 17.75 % llegan al 10 %, 4.0 % empeoran.
- El umbral de rendimiento quedó en el borde inferior de la rejilla; no se amplió.
- No sustituye al resultado registrado (8.13 %).
