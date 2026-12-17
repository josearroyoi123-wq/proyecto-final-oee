"""Gemelo digital vectorizado: R réplicas de una línea de M máquinas avanzan a la vez.

Los estados de deterioro son ocultos; los modelos solo ven los sensores ruidosos. Todas las
políticas consumen los mismos números aleatorios en el mismo orden, de modo que la comparación
es emparejada: misma planta y mismo azar, distinta decisión.
"""
import numpy as np

import config as C

SENALES = ["vibracion", "temperatura", "potencia", "velocidad", "temp_proceso", "presion"]
VARIABLES = ([f"{s}_{k}" for s in SENALES for k in ("1h", "24h", "cambio")]
             + ["vibracion_max", "microparadas_1h", "microparadas_24h", "defectos_4h",
                "h_desde_preventivo", "h_desde_accion", "maquina"])
MARCHA, CORRECTIVA, PREVENTIVA, EXTERNA, PROACTIVA = 0, 1, 2, 3, 4


class Gemelo:
    def __init__(self, replicas, semilla, planta=None, acciones=None):
        """planta y acciones admiten escalares o vectores de longitud `replicas` (sensibilidad)."""
        self.R, self.M = replicas, len(C.MAQUINAS)
        forma = (self.R, self.M)
        self.rng = np.random.default_rng(semilla)
        # Generador aparte para las acciones: no altera el azar de la planta.
        self.rng_accion = np.random.default_rng(semilla + 1)

        def ampliar(d):
            return {k: np.broadcast_to(np.asarray(v, float).reshape(-1, 1), forma) for k, v in d.items()}

        self.p = ampliar({**C.PLANTA, **(planta or {})})
        self.a = ampliar({**C.ACCIONES, **(acciones or {})})
        # Cada máquina tiene su propio perfil.
        self.propension = np.array([1.00, 1.10, 0.90, 0.80, 1.30, 0.90])
        self.ganancia = np.array([1.00, 0.85, 1.15, 0.90, 1.10, 0.95])
        self.vib0 = np.array([2.0, 2.4, 3.0, 1.8, 2.6, 1.5])
        self.temp0 = np.array([62.0, 68.0, 55.0, 75.0, 80.0, 45.0])
        self.pot0 = np.array([30.0, 28.0, 45.0, 22.0, 38.0, 15.0])
        self.fallo = np.zeros(forma)               # severidad oculta 0..1
        self.duracion = np.ones(forma)
        self.fuerza = np.ones(forma)               # intensidad de la firma en los sensores
        self.desgaste = self.rng.uniform(0, 0.08, forma)
        self.deriva = self.rng.normal(0, 0.5, forma)
        self.resta = np.zeros(forma)               # horas de parada pendientes
        self.tipo = np.zeros(forma, int)
        self.desde_prev = self.rng.uniform(0, 1, forma) * self.p["preventivo_cada_h"]
        self.desde_accion = np.full(forma, 200.0)
        self.espera = {k: np.zeros(forma) for k in ("mant", "vel", "cal")}
        self.rapida = np.zeros(forma + (len(SENALES),))
        self.lenta = np.zeros_like(self.rapida)
        self.vib_max, self.micro1, self.micro24, self.def4 = (np.zeros(forma) for _ in range(4))
        self.def4 += 0.03
        self.def_turno = np.zeros((2,) + forma)    # defectos y piezas desde la última inspección
        self.t = 0
        self.activo = np.zeros(forma, bool)

    # ------------------------------------------------------------------ azar
    def _sorteos(self):
        forma = (self.R, self.M)
        u = self.rng.random((8,) + forma)
        z = self.rng.standard_normal((13,) + forma)
        return u, z

    def paso(self):
        """Avanza 15 minutos y devuelve las magnitudes necesarias para el OEE."""
        p, h = self.p, C.PASO_H
        u, z = self._sorteos()
        # Preventivo por calendario (planificado)
        toca = (self.desde_prev >= p["preventivo_cada_h"]) & (self.tipo == MARCHA)
        self.resta = np.where(toca, p["preventivo_h"], self.resta)
        self.tipo = np.where(toca, PREVENTIVA, self.tipo)
        marcha = self.tipo == MARCHA

        # Paradas ajenas al estado de la máquina
        cambio = marcha & (u[0] < h / p["cambio_cada_h"])
        material = marcha & ~cambio & (u[1] < h / p["material_cada_h"])
        self.resta = np.where(cambio, p["cambio_h"] * np.exp(0.35 * z[0]), self.resta)
        self.resta = np.where(material, p["material_h"] * np.exp(0.5 * z[0]), self.resta)
        self.tipo = np.where(cambio | material, EXTERNA, self.tipo)
        marcha = self.tipo == MARCHA

        # Deterioro mecánico
        riesgo = self.propension * (0.6 + 0.8 * self.desde_prev / p["preventivo_cada_h"])
        inicia = marcha & (self.fallo == 0) & (u[2] < h * riesgo / p["fallo_incipiente_h"])
        self.duracion = np.where(inicia, p["antelacion_h"] * np.exp(0.6 * z[1]), self.duracion)
        self.fuerza = np.where(inicia, 0.35 + 1.15 * u[3], self.fuerza)
        self.fallo = np.where(inicia, 1e-3, self.fallo)
        self.fallo = np.where(marcha & (self.fallo > 0), self.fallo + h / self.duracion, self.fallo)
        subito = marcha & (u[4] < h * self.propension / p["fallo_subito_h"])
        averia = (marcha & (self.fallo >= 1)) | subito
        self.resta = np.where(averia, p["reparacion_h"] * np.exp(0.5 * z[2]), self.resta)
        self.tipo = np.where(averia, CORRECTIVA, self.tipo)
        marcha = self.tipo == MARCHA

        # Pérdida de velocidad y deriva de proceso
        self.desgaste = np.where(marcha, np.minimum(0.30, self.desgaste + h * p["desgaste_vel_h"] * np.exp(0.8 * z[3])),
                                 self.desgaste)
        salto = marcha & (u[5] < h / p["deriva_salto_h"])
        self.deriva = np.where(marcha, self.deriva * (1 - 0.004 * h) + p["deriva_ruido"] * np.sqrt(h) * z[4]
                               + salto * p["deriva_salto"] * z[5], self.deriva)
        self.deriva = np.clip(self.deriva, -6, 6)

        sev = np.where(self.fallo > 0, self.fallo, 0.0)
        micro = marcha & (u[6] < np.clip(0.07 + 0.9 * self.desgaste + 0.25 * sev, 0, 0.9))
        perdida_micro = micro * 0.30
        rend = ((1 - p["perdida_irreducible"] - self.desgaste - 0.08 * sev) * (1 - perdida_micro)
                + 0.015 * z[6])
        rend = np.clip(rend, 0.3, 1.0)
        tiempo = np.where(marcha, h, 0.0)
        piezas = marcha * p["piezas_paso"] * rend
        p_def = np.clip(p["defecto_base"] + p["defecto_deriva"] * self.deriva ** 2 + 0.03 * sev, 0, 0.5)
        ruido_def = np.sqrt(p_def * (1 - p_def) / np.maximum(piezas, 1))
        tasa_def = np.clip(p_def + ruido_def * z[12], 0, 1) * marcha
        defectos = piezas * tasa_def
        programado = np.where(self.tipo == PREVENTIVA, 0.0, h)

        self._sensores(marcha, sev, micro, tasa_def, u[7], z[6:12])
        salida = {"programado": programado, "marcha": tiempo, "ideal": marcha * p["piezas_paso"] * 1.0,
                  "piezas": piezas, "buenas": piezas - defectos, "averia": averia.copy(),
                  "activo": marcha.copy(), "rend": np.where(marcha, rend, np.nan),
                  "defectos": np.where(marcha, tasa_def, np.nan), "tipo": self.tipo.copy()}
        self._avanzar_paradas(h)
        self._inspeccion(marcha, defectos, piezas)
        self.activo = marcha
        self.t += 1
        return salida

    def _sensores(self, marcha, sev, micro, tasa_def, u_pico, z):
        r = self.p["ruido_sensor"]
        g = self.ganancia * self.fuerza
        dia = 2 * np.pi * (self.t % C.PASOS_DIA) / C.PASOS_DIA
        estacion = 3.0 * np.sin(2 * np.pi * self.t / (365 * C.PASOS_DIA))
        # Cada señal se expresa como desvío respecto al valor nominal de la máquina.
        vib = (1.8 * g * sev ** 1.4 + 1.2 * self.desgaste + r * 0.30 * z[0]
               + (u_pico < 0.003) * 2.0) / self.vib0 * 2.0
        temp = (7.0 * g * sev ** 1.2 + estacion + 1.5 * np.sin(dia) + r * 1.6 * z[1]) / 10
        pot = 0.7 * self.desgaste + 0.07 * g * sev + r * 0.022 * z[2]
        vel = -(self.desgaste + 0.08 * sev) + r * 0.028 * z[3]
        proc = (self.deriva + r * 0.65 * z[4]) / 3
        pres = (0.7 * self.deriva + r * 0.8 * z[5]) / 3
        s = np.stack([vib, temp, pot, vel, proc, pres], axis=-1)
        m = marcha[..., None]
        if self.t == 0:
            self.rapida, self.lenta = s.copy(), s.copy()
        self.rapida = np.where(m, self.rapida + 0.30 * (s - self.rapida), self.rapida)
        self.lenta = np.where(m, self.lenta + 0.012 * (s - self.lenta), self.lenta)
        self.vib_max = np.where(marcha, np.maximum(0.9 * self.vib_max, vib), self.vib_max)
        self.micro1 = np.where(marcha, self.micro1 + 0.25 * (micro - self.micro1), self.micro1)
        self.micro24 = np.where(marcha, self.micro24 + 0.012 * (micro - self.micro24), self.micro24)
        self.def4 = np.where(marcha, self.def4 + 0.08 * (tasa_def - self.def4), self.def4)

    def _avanzar_paradas(self, h):
        parada = self.tipo != MARCHA
        self.resta = np.where(parada, self.resta - h, 0.0)
        termina = parada & (self.resta <= 0)
        rep = termina & (self.tipo == CORRECTIVA)
        self.fallo = np.where(rep, 0.0, self.fallo)
        self.desgaste = np.where(rep, self.desgaste * 0.6, self.desgaste)
        prev = termina & (self.tipo == PREVENTIVA)
        self.fallo = np.where(prev & (self.rng_accion.random(self.fallo.shape) < 0.8), 0.0, self.fallo)
        self.desgaste = np.where(prev, 0.01, self.desgaste)
        self.desde_prev = np.where(prev, 0.0, self.desde_prev + h)
        self.desde_accion = np.where(rep | prev, 0.0, self.desde_accion + h)
        self.tipo = np.where(termina, MARCHA, self.tipo)
        for k in self.espera:
            self.espera[k] = np.maximum(0, self.espera[k] - h)

    def _inspeccion(self, marcha, defectos, piezas):
        """Práctica actual: cada 8 h el operario ajusta el proceso si el rechazo del turno supera el 8 %."""
        self.def_turno[0] += defectos
        self.def_turno[1] += piezas
        if (self.t + 1) % 32 == 0:
            tasa = self.def_turno[0] / np.maximum(self.def_turno[1], 1)
            ajusta = (tasa > 0.08) & (self.rng_accion.random(tasa.shape) < 0.85)
            self.deriva = np.where(ajusta, self.deriva * 0.3, self.deriva)
            self.def_turno[:] = 0

    # ------------------------------------------------------------------ interfaz de decisión
    def variables(self):
        """Matriz (R*M, nº variables) con lo que el sistema puede observar en este instante."""
        cambio = self.rapida - self.lenta
        senales = np.stack([self.rapida, self.lenta, cambio], axis=-1).reshape(self.R, self.M, -1)
        otras = np.stack([self.vib_max, self.micro1, self.micro24, self.def4, self.desde_prev,
                          np.minimum(self.desde_accion, 500),
                          np.broadcast_to(np.arange(self.M), (self.R, self.M))], axis=-1)
        return np.concatenate([senales, otras], axis=-1).reshape(self.R * self.M, -1)

    def actuar(self, pide):
        """Aplica las órdenes. `pide` = {'mant'|'vel'|'cal': (booleano, prioridad)} de forma (R, M)."""
        if not pide:
            return {}
        a, hechas = self.a, {}
        sorteo = self.rng_accion.random((6, self.R, self.M))
        if "mant" in pide:
            quiere, prioridad = pide["mant"]
            quiere = quiere & (self.tipo == MARCHA) & (self.espera["mant"] == 0)
            ocupadas = ((self.tipo == PROACTIVA) | (self.tipo == CORRECTIVA)).sum(1, keepdims=True)
            orden = np.argsort(np.argsort(-np.where(quiere, prioridad, -np.inf), axis=1), axis=1)
            sirve = quiere & (orden < np.maximum(0, a["cuadrillas"] - ocupadas))
            self.resta = np.where(sirve, a["mantenimiento_h"] * np.exp(0.3 * (sorteo[0] - 0.5)), self.resta)
            self.tipo = np.where(sirve, PROACTIVA, self.tipo)
            corrige = sirve & (sorteo[1] < a["eficacia"])
            self.fallo = np.where(corrige, 0.0, self.fallo)
            self.desgaste = np.where(corrige, self.desgaste * 0.6, self.desgaste)
            self.espera["mant"] = np.where(sirve, 24.0, self.espera["mant"])
            self.desde_accion = np.where(sirve, 0.0, self.desde_accion)
            hechas["mant"] = sirve
        for clave, duracion, pausa, i in (("vel", "ajuste_velocidad_h", 24.0, 2), ("cal", "ajuste_calidad_h", 8.0, 4)):
            if clave not in pide:
                continue
            sirve = pide[clave][0] & (self.tipo == MARCHA) & (self.espera[clave] == 0)
            self.resta = np.where(sirve, a[duracion], self.resta)
            self.tipo = np.where(sirve, PROACTIVA, self.tipo)
            corrige = sirve & (sorteo[i] < a["eficacia"])
            if clave == "vel":
                self.desgaste = np.where(corrige, self.desgaste * 0.3, self.desgaste)
            else:
                self.deriva = np.where(corrige, self.deriva * 0.2, self.deriva)
            self.espera[clave] = np.where(sirve, pausa, self.espera[clave])
            self.desde_accion = np.where(sirve, 0.0, self.desde_accion)
            hechas[clave] = sirve
        return hechas


def simular(replicas, dias, semilla, politica=None, calentamiento=30, planta=None, acciones=None, registrar=False):
    """Ejecuta el gemelo. La política decide cada hora y solo actúa pasado el calentamiento."""
    g = Gemelo(replicas, semilla, planta, acciones)
    claves = ("programado", "marcha", "ideal", "piezas", "buenas")
    total = {k: np.zeros((replicas, g.M)) for k in claves}
    total.update({k: np.zeros(replicas) for k in ("averias", "mant", "vel", "cal")})
    log = []
    for paso in range((calentamiento + dias) * C.PASOS_DIA):
        s = g.paso()
        medir = paso >= calentamiento * C.PASOS_DIA
        if medir:
            for k in claves:
                total[k] += s[k]
            total["averias"] += s["averia"].sum(1)
        if registrar and medir:
            log.append({**{k: s[k] for k in ("programado", "marcha", "ideal", "piezas", "buenas", "averia",
                                            "activo", "rend", "defectos", "tipo")},
                        "x": g.variables().astype("float32")})
        if politica is not None and medir and paso % 4 == 3:
            hechas = g.actuar(politica(g))
            for k, v in hechas.items():
                total[k] += v.sum(1)
    return (total, log) if registrar else total


def oee(total):
    """OEE por réplica, ponderando horas y piezas de las seis máquinas."""
    s = {k: total[k].sum(1) for k in ("programado", "marcha", "ideal", "piezas", "buenas")}
    a = s["marcha"] / s["programado"]
    r = s["piezas"] / s["ideal"]
    q = s["buenas"] / s["piezas"]
    return {"disponibilidad": a, "rendimiento": r, "calidad": q, "oee": a * r * q}
