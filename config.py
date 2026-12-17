"""Parámetros del gemelo digital. Todos son supuestos propios: no proceden de una planta real."""
from pathlib import Path

RAIZ = Path(__file__).resolve().parent
DATOS = RAIZ / "datos"
SALIDA = RAIZ / "resultados"
FIGURAS = RAIZ / "figuras"
for carpeta in (DATOS, SALIDA, FIGURAS):
    carpeta.mkdir(exist_ok=True)

PASO_H = 0.25                      # 15 minutos
PASOS_DIA = 96
MAQUINAS = ["M1 Fresadora CNC", "M2 Torno CNC", "M3 Prensa", "M4 Soldadura", "M5 Inyectora", "M6 Empacadora"]
SEMILLA_HISTORICO = 7              # año de datos para entrenar
SEMILLA_VALIDACION = 1001          # ajuste de umbrales en bucle cerrado
SEMILLA_PRUEBA = 5005              # comparación final
SEMILLA_SENSIBILIDAD = 9009

# Planta (calibrada SOLO con la política actual para situar el OEE cerca de 0,65)
PLANTA = {
    "fallo_incipiente_h": 135.0,   # horas de marcha entre inicios de deterioro
    "fallo_subito_h": 900.0,
    "antelacion_h": 36.0,          # duración mediana del deterioro hasta la avería
    "reparacion_h": 12.0,
    "cambio_cada_h": 46.0, "cambio_h": 3.8,
    "material_cada_h": 42.0, "material_h": 1.9,
    "preventivo_cada_h": 504.0, "preventivo_h": 4.0,
    "desgaste_vel_h": 0.00031,     # pérdida de velocidad acumulada por hora
    "perdida_irreducible": 0.025,
    "deriva_ruido": 0.11, "deriva_salto_h": 110.0, "deriva_salto": 1.8,
    "defecto_base": 0.035, "defecto_deriva": 0.028,
    "ruido_sensor": 1.0,
    "piezas_paso": 25.0,
}

# Acciones que desencadena un aviso
ACCIONES = {
    "eficacia": 0.80,              # probabilidad de corregir la causa
    "mantenimiento_h": 2.5,        # intervención planificada
    "ajuste_velocidad_h": 0.5,
    "ajuste_calidad_h": 0.25,
    "cuadrillas": 2,               # intervenciones de mantenimiento simultáneas
}

META_RELATIVA = 0.10               # el OEE con IA debe superar en un 10 % al de la política actual
