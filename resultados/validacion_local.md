# Validación Local con `models/best.pt` (`IA-09`)

- **Fecha:** 2026-12-09
- **Modelo evaluado:** `models/best.pt` (`corrida_regularizada`, `imgsz=640`, `conf=0.5`, precisión estándar FP32)
- **Hardware local:** Laptop Windows con GPU **NVIDIA GeForce GTX 1660 Ti** (`torch 2.5.1+cu121`, `CUDA disponible: True`) y cámara web integrada (`640×480`, backend `CAP_MSMF`, `CAP_PROP_FPS = 30`).

---

## 1. Medición de rendimiento (`--medir 300`)

Comando ejecutado:

```powershell
.\.venv\Scripts\python.exe vision\inferencia_ws.py --weights models/best.pt --medir 300
```

Resultados registrados en [`resultados/rendimiento_local.csv`](./rendimiento_local.csv):

| Métrica | Promedio (300 frames) | Estado estable (frames 16–300) | Percentil 95 |
| :--- | :--- | :--- | :--- |
| **Inferencia GPU (`ms_inferencia`)** | `16.90 ms` (~59.2 FPS teóricos) | — | `24.91 ms` |
| **Ciclo completo (`ms_ciclo`)** | — | `33.33 ms` | — |
| **Tasa efectiva (`fps`)** | `29.7 FPS` (`29.73`) | `30.12 FPS` (mediana `30.1 FPS`) | `32.5 FPS` |

**Análisis del cuello de botella y ajuste aplicado:**
- En la medición inicial con `CAP_DSHOW` y `half=True`, la cámara web entregaba `16.3 FPS` (`61.3 ms/frame`) y `half=True` tomaba `20.74 ms` (con advertencias de deprecación en Ultralytics 8.4), reduciendo el ciclo completo a `10.4 FPS`.
- Al cambiar en Windows a `CAP_MSMF` (`30.2 FPS` nativos de cámara) con calentamiento de 3 frames y usar precisión estándar FP32 (`16.54 ms` en prueba pura), la inferencia en GPU bajó a `16.90 ms` promedio y el sistema alcanzó el límite físico de la cámara web (**~30.1 FPS estables**, `32.5 FPS` en percentil 95).

---

## 2. Validación cualitativa en vivo (`--ventana`)

Evidencia visual en [`resultados/captura_tiempo_real.png`](./captura_tiempo_real.png):

| Clase | Confianza observada en captura | FPS mostrados en ventana | Estabilidad en los 3 carriles (2.5–3.5 m) |
| :--- | :--- | :--- | :--- |
| `neutral` | `0.94` | `27.4 FPS` | Estable, sin parpadeos ni confusión con `escudo` |
| `salto` | `0.91` | `31.3 FPS` | Estable en los 3 carriles |
| `agachado` | `0.95` | `29.7 FPS` | Estable en los 3 carriles |
| `escudo` | `0.93` | `29.7 FPS` | Estable en los 3 carriles |

**Observaciones:**
- Ninguna pose resultó problemática durante la prueba en vivo; las cuatro clases superaron ampliamente el umbral `conf >= 0.5` (`0.91` a `0.95`) y mantuvieron seguimiento correcto en los carriles izquierdo, centro y derecho.
