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

## Uso rápido

> Nota: varios módulos se implementan progresivamente siguiendo los specs en `specs/`.

1. **Capturar imágenes para el dataset (`IA-02`):**

   ```bash
   python vision/captura_dataset.py --clase salto --cantidad 40 --intervalo 0.5
   python vision/captura_dataset.py --clase salto --video ruta_video.mp4 --cada 10
   ```

2. **Entrenar y evaluar en Google Colab (`IA-05` / `IA-06`):**
   - Abrir `notebooks/entrenamiento_yolov8_poses.ipynb` en Colab con acelerador GPU.
   - Configurar el *Secret* `ROBOFLOW_API_KEY` (o usar `FUENTE_DATASET = "drive_zip"`).
   - Ejecutar todas las celdas y descomprimir `entrega_colab.zip` en la raíz del repositorio.

3. **Probar el WebSocket con el simulador (`IA-07`, sin cámara ni `best.pt`):**

   ```bash
   python vision/simulador_ws.py
   python vision/simulador_ws.py --interactivo
   ```

   Verificar recepción en otra terminal:

   ```bash
   python -m websockets ws://localhost:8765
   ```

4. **Ejecutar inferencia en tiempo real (`IA-08` / `IA-09`):**

   ```bash
   # Modo prueba con modelo COCO preentrenado (detecta 'person' como 'neutral')
   python vision/inferencia_ws.py --weights yolov8n.pt --ventana

   # Modo final con el modelo entrenado del equipo
   python vision/inferencia_ws.py --weights models/best.pt --ventana

   # Medición de rendimiento local (300 frames -> resultados/rendimiento_local.csv)
   python vision/inferencia_ws.py --weights models/best.pt --medir 300
   ```

5. **Ejecutar el juego 3D en local (`JUEGO-01`..`JUEGO-07`):**
   Los ES Modules requieren servidor HTTP (no abrir `index.html` con doble clic):

   ```bash
   python -m http.server 8000 --directory juego
   ```

   Abrir en el navegador: `http://localhost:8000`

## Enlaces del proyecto

- **Repositorio GitHub:** `[PENDIENTE]`
- **Notebook en Google Colab:** `[PENDIENTE]`
- **Dataset y modelo en Mendeley Data:** `[PENDIENTE]`
