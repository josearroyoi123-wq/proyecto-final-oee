# OEE predictivo: línea simulada y decisiones

## Abrir el panel

En Windows, doble clic en `ABRIR_PANEL.bat` (necesita Python 3.13; la primera vez instala librerías con
conexión a internet). En otros sistemas: `pip install -r requirements_panel.txt` y
`python -m streamlit run panel.py`.

## Ejecución (desde esta carpeta)

Para rehacer todo: `pip install -r requirements.txt`.

```
python modelos.py          # año histórico, modelos y series temporales
python comparar.py         # prueba registrada (unos 9 min)
python iteracion2.py       # segunda iteración, exploratoria
python propuesta.py        # ablación y sensibilidad de la propuesta
python iteracion3.py       # tercera iteración, exploratoria (ver nota)
python analisis_decision.py  # carga de mantenimiento y zona de viabilidad (solo lee resultados)
python -m streamlit run panel.py
```

`registrar.py` solo se ejecutó una vez y no sobrescribe `PREREGISTRO.md`.
`comparar.py` se detiene si cambian `config.py` o `gemelo.py` respecto al preregistro.
`iteracion3.py` se ejecutó una vez y se detiene si `PREREGISTRO.md` ya la registra. Para reproducirla,
hacedlo sobre una copia de la carpeta sin las dos secciones de la tercera iteración.

El panel tiene dos pestañas: resultados (`vista_resultados.py`, `graficos.py`) y simulación hora a hora.
`python medir_latencia.py` mide el tiempo de decisión que figura en los requisitos.

`python analisis_decision.py` no vuelve a simular: lee `resultados/` y genera `decision_recursos.csv`,
`decision_viabilidad.csv`, `figuras/recursos.png` y `figuras/viabilidad.png`. No modifica `config.py` ni `gemelo.py`.

## Configuración de los modelos

Fijada a mano, sin búsqueda de hiperparámetros (el resto de parámetros, por defecto).

| Modelo | Parámetros | Semilla |
|---|---|---|
| Regresión logística | Variables estandarizadas; máximo 2.000 iteraciones | - |
| Random Forest | 150 árboles; mínimo 100 muestras por hoja | 1 |
| XGBoost | Hasta 1.000 rondas; tasa 0,02; profundidad 4; peso mínimo por hijo 50; parada tras 60 rondas (PR-AUC) | 1 |
| LightGBM | Hasta 1.000 rondas; tasa 0,02; 23 hojas; 200 muestras por hoja; 0,8 de columnas; regularización L2 2; parada tras 60 rondas | 7 |
| LSTM | Una capa de 32 unidades; 12 lecturas horarias; Adam 0,002; decaimiento 0,0001; 12 épocas; mejor época en validación | 7 |
| LightGBM (serie diaria) | 150 rondas; tasa 0,02; 7 hojas; retardos 1, 2, 3 y 7 y media de 7 días | - |
| Prophet | Sin estacionalidad anual ni diaria; entrenado con los días anteriores al 300 | - |

Las métricas de todos los modelos (la memoria muestra solo LightGBM y el mejor de cada módulo) están en `resultados/modelos.csv`.
