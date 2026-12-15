# Proyecto Final IA — Detector de Poses YOLOv8n + Endless Runner 3D

Detector de objetos multiclase en tiempo real (`YOLOv8n`) entrenado con un dataset propio de 4 poses corporales simétricas (`neutral`, `salto`, `agachado`, `escudo`), conectado mediante **WebSocket** (`ws://localhost:8765`) a un videojuego 3D tipo *Endless Runner* en Three.js ambientado en un templo antiguo.

- La **posición horizontal (`x`)** del cuadro delimitador controla el carril (izquierdo, centro o derecho).
- La **clase detectada** activa la acción del personaje (correr, saltar, deslizarse o escudo).

## Estructura del repositorio

```text
ProyectoFinalIA/
├── AGENTS.md                           # Guía operativa SDD para agentes y equipo
├── 26b_IASC_PF.pdf                     # Enunciado oficial del proyecto (solo lectura)
├── OBJETIVO_PROYECTO.md                # Visión y decisiones generales del proyecto
├── specs/                              # Especificaciones técnicas SDD (ia, juego, contrato WS)
├── referencias_clase/                  # Material de apoyo y convenciones del profesor
├── notebooks/
│   └── entrenamiento_yolov8_poses.ipynb
├── vision/
│   ├── captura_dataset.py              # Captura webcam espejeada y extracción de video
│   ├── simulador_ws.py                 # Servidor WebSocket simulado (sin cámara ni modelo)
│   └── inferencia_ws.py                # Cámara + YOLOv8n + servidor WebSocket en tiempo real
├── juego/                              # Cliente web 3D 100 % offline (HTML/CSS/JS + Three.js)
├── models/
│   ├── best.pt                         # Modelo final (corrida_regularizada)
│   ├── last.pt
│   └── base/
│       ├── best.pt                     # Modelo de corrida_base para comparación
│       └── last.pt
├── resultados/                         # CSVs, gráficas PNG y YAMLs de Colab y pruebas locales
├── reporte/
│   └── reporte_borrador.md
├── dataset_crudo/                      # Imágenes originales por clase (ignorado en Git)
├── requirements.txt
├── .gitignore
└── 26b_IASC_PF_JosueZarateMijares.py   # Script entregable oficial autocontenido
```

## Instalación local

Se recomienda Python `3.10`–`3.12` dentro de un entorno virtual `.venv`.

### Windows (PowerShell)

1. Crear y activar el entorno virtual:

   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```

2. **(Solo si cuentas con GPU NVIDIA)** Instalar primero `torch` y `torchvision` con soporte CUDA antes de `requirements.txt` (en Windows, `pip` instala por defecto la versión solo CPU):

   ```powershell
   pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
   ```

3. Instalar las dependencias del proyecto:

   ```powershell
   pip install -r requirements.txt
   ```

4. Verificar que PyTorch, CUDA (si aplica) y las librerías principales funcionan:

   ```powershell
   python -c "import torch; print('CUDA disponible:', torch.cuda.is_available(), '| Dispositivo:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')"
   python -c "import ultralytics, cv2, websockets, seaborn, sklearn; print('Imports OK')"
   ```

### macOS / Linux

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -c "import ultralytics, cv2, websockets, seaborn, sklearn; print('Imports OK')"
```

## Uso rápido (Inferencia + Juego 3D)

### 1. Entregable oficial autocontenido (`IA-10`)

```powershell
# Ejecutar detección en tiempo real con ventana OpenCV y servidor WebSocket
python 26b_IASC_PF_JosueZarateMijares.py --ventana

# Medir rendimiento local en 300 frames -> resultados/rendimiento_local.csv
python 26b_IASC_PF_JosueZarateMijares.py --weights models/best.pt --medir 300
```

### 2. Ejecutar inferencia modular + juego 3D en paralelo

- **Terminal 1 (Servidor de visión):**

  ```powershell
  python vision/inferencia_ws.py --weights models/best.pt --ventana
  ```

  *(También cuenta con modo prueba usando `--weights yolov8n.pt` COCO o el simulador sin cámara `python vision/simulador_ws.py`).*

- **Terminal 2 (Cliente web 3D — requiere servidor HTTP por usar ES Modules):**

  ```powershell
  python -m http.server 8000 --directory juego
  ```

  Abrir en Chrome o Edge: `http://localhost:8000` (100 % *offline*, con respaldo completo de teclado).

### 3. Captura de dataset y entrenamiento

```powershell
# Captura desde cámara web espejeada o extracción de frames desde video
python vision/captura_dataset.py --clase salto --cantidad 40 --intervalo 0.5
python vision/captura_dataset.py --clase salto --video ruta_video.mp4 --cada 10
```

El entrenamiento comparativo (`corrida_base` vs. `corrida_regularizada`) se ejecuta en Google Colab mediante `notebooks/entrenamiento_yolov8_poses.ipynb`.

## Resultados principales

### 1. Comparativa `corrida_base` vs. `corrida_regularizada` en `test` ([`resultados/tabla_comparativa.csv`](resultados/tabla_comparativa.csv))

Dataset propio etiquetado en Roboflow (`70/20/10`, sin aumento *offline*): **573 instancias** (`neutral`: 150, `salto`: 151, `agachado`: 122, `escudo`: 150; 405 en `train`, 111 en `val`, 57 en `test`).

| Corrida | Épocas (Mejor) | Precision | Recall | F1 | mAP@0.5 | mAP@0.5:0.95 | `train_box_loss` | `val_box_loss` | `brecha_box_loss` | Tiempo (min) | Inferencia T4 (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `corrida_base` | 100 (80) | 0.9913 | 0.9981 | 0.9947 | 1.0000 | 0.9555 | 0.0147 | 0.2428 | 0.2282 | 5.77 | 4.13 |
| `corrida_regularizada` | 100 (98) | 0.9962 | 0.9858 | 0.9910 | 1.0000 | 0.9734 | 0.3068 | 0.3228 | 0.0160 | 5.61 | 4.73 |

- La regularización (*Data Augmentation* en línea y `weight_decay = 0.0005`) redujo `brecha_box_loss` de **`0.2282` a `0.0160`** (~93 % de reducción) y elevó `mAP@0.5:0.95` de **`0.9555` a `0.9734`**.
- En la submatriz $4 \times 4$ de `test` ([`resultados/metricas_matriz_confusion.csv`](resultados/metricas_matriz_confusion.csv)), `corrida_regularizada` logró **57/57 aciertos (`Precision = 1.0`, `Recall = 1.0`, `Specificity = 1.0`, `F1 = 1.0` en las 4 clases)**.

### 2. Rendimiento local en GPU (`NVIDIA GeForce GTX 1660 Ti`)

Medición sobre 300 frames ([`resultados/rendimiento_local.csv`](resultados/rendimiento_local.csv)):
- **Inferencia GPU promedio:** `16.90 ms` (`p95: 24.91 ms`, ~59.2 FPS teóricos).
- **Tasa efectiva de captura + inferencia:** `29.7 FPS` promedio global (`30.12 FPS` en estado estable, `p95: 32.5 FPS`), acoplada al límite nativo de 30 Hz de la webcam.

### 3. Evidencia visual (`resultados/`)

![Comparativa entre corridas](resultados/comparativa_corridas.png)
![Matriz de confusión corrida regularizada](resultados/matriz_confusion_regularizada.png)
![Detección en tiempo real de las 4 poses](resultados/captura_tiempo_real.png)
![Juego 3D funcionando con overlay PiP](resultados/captura_juego_pip.png)

## Enlaces del proyecto

- **Repositorio GitHub:** https://github.com/Kaput550/ProyectoFinalIA
- **Notebook de entrenamiento:** `notebooks/entrenamiento_yolov8_poses.ipynb`
- **Modelo entrenado final:** `models/best.pt`
- **Dataset en MendeleyData:** https://data.mendeley.com/datasets/mhynpk2n83/1
