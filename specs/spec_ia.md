# Spec: Detector de Poses YOLOv8n con Dataset Personalizado (Módulo de IA)

Documento para agentes de código y para el equipo. Cada tarea (`IA-01` … `IA-12`) indica quién la hace, qué la bloquea, qué recibe, qué entrega y cómo se acepta. Los agentes escriben scripts, el notebook y borradores de documentos. Un humano graba el dataset, etiqueta en Roboflow, ejecuta el notebook en Google Colab con GPU, prueba frente a la cámara y publica.

Fuentes de verdad: [`OBJETIVO_PROYECTO.md`](../OBJETIVO_PROYECTO.md), el enunciado [`26b_IASC_PF.pdf`](../26b_IASC_PF.pdf), [`referencias_clase/INDICE_REFERENCIAS.md`](../referencias_clase/INDICE_REFERENCIAS.md) y [`contrato_websocket.md`](./contrato_websocket.md). El juego tiene su propio spec: [`spec_juego.md`](./spec_juego.md).

## 1. Objetivo

Entrenar y evaluar un **detector de objetos multiclase** (4 poses de cuerpo completo) con un **dataset propio**, comparando una corrida sin regularización contra una corrida regularizada para analizar el sobreentrenamiento. Después, ejecutar el modelo **en local y en tiempo real** para controlar el juego.

Entregables que salen de este trabajo (según el enunciado):

1. Reporte `26b_IASC_PF_JosueZarateMijares.pdf` con los 7 apartados del enunciado (sección 10).
2. Código fuente `26b_IASC_PF_JosueZarateMijares.py` y el repositorio completo en GitHub.
3. Modelo entrenado `best.pt`.
4. Dataset y/o modelo publicado en Mendeley Data, con su enlace dentro del reporte.
5. Enlace al notebook de Google Colab, con permiso de lectura, dentro del reporte.

## 2. Reglas de implementación (guardrails)

Estas reglas son obligatorias para cualquier agente que escriba código de este spec. [`spec_juego.md`](./spec_juego.md) las referencia para todo lo que sea Python.

1. **Leer las referencias de clase antes de escribir.** Antes de escribir cualquier script o celda de IA, evaluación o visualización, el agente **debe** leer [`referencias_clase/INDICE_REFERENCIAS.md`](../referencias_clase/INDICE_REFERENCIAS.md) y los archivos que le apliquen:
   - [`02_metricas_aprendizaje_supervisado.md`](../referencias_clase/02_metricas_aprendizaje_supervisado.md): nombres y fórmulas de las métricas.
   - [`03_perceptron_and_pytorch.md`](../referencias_clase/03_perceptron_and_pytorch.md): bloque de semilla, `device`, bitácora y checkpoints.
   - [`05_red_neuronal_tabular_churn_pytorch.md`](../referencias_clase/05_red_neuronal_tabular_churn_pytorch.md): curvas Train vs. Val y matriz de confusión con `sns.heatmap(..., annot=True, fmt='d', cmap='Blues')`.
2. **Mismo estilo que el profesor, sin sobre-ingeniería.** Scripts directos y funciones sueltas, con la configuración en constantes al inicio del archivo. Nada de jerarquías de clases, fábricas, archivos de configuración externos ni frameworks extra. Si algo se resuelve con un argumento de `ultralytics`, no se reimplementa.
3. **Solo librerías estándar de IA:** `ultralytics`, `torch`, `opencv-python`, `numpy`, `pandas`, `matplotlib`, `seaborn`, `scikit-learn` y `websockets`. `roboflow` se usa únicamente dentro de Colab para descargar el dataset. Cualquier otra librería requiere justificarla en este spec.
4. **Semilla fija.** `SEED = 42` en `random`, `numpy`, `torch` y `torch.cuda`, con `cudnn.deterministic = True` y `cudnn.benchmark = False`. En Ultralytics, además, `seed=SEED` y `deterministic=True`.
5. **Dispositivo automático.** `device = torch.device("cuda" if torch.cuda.is_available() else "cpu")` y se imprime el dispositivo en uso. Para Ultralytics: `0` si hay CUDA, `"cpu"` si no.
6. **Checkpoints estándar.** Pesos con los nombres `best.pt` y `last.pt`, en carpetas creadas con `os.makedirs(..., exist_ok=True)` (sección 4).
7. **Todo en español:** comentarios, mensajes de consola (`f-strings` con `:.4f` para métricas), títulos, ejes y leyendas. Las gráficas usan `figsize`, `title`, `xlabel`, `ylabel`, `legend()` y `tight_layout()`.
8. **Métricas con nombre y fórmula oficial.** Precision, Recall, F1-Score, Specificity y Matriz de Confusión (TP, FP, FN, TN) exactamente como en la referencia 02. Las métricas propias de detección (`mAP@0.5`, `mAP@0.5:0.95`, `box_loss`, `cls_loss`, `dfl_loss`) se nombran así.
9. **Nada de secretos en el repositorio.** La API key de Roboflow se lee de los *Secrets* de Colab (`userdata.get("ROBOFLOW_API_KEY")`) y nunca se escribe en el notebook.
10. **Cada número del reporte debe salir de un archivo.** Todo dato del reporte tiene que poder rastrearse a un archivo de `resultados/` o a una salida guardada del notebook. Si falta, se marca `[PENDIENTE]`; nunca se inventa.
11. **Prioridad.** Lo que se califica es el detector y el reporte; el juego es una demostración. Si falta tiempo, se recorta el juego, no la evaluación.

## 3. Decisiones ya tomadas

| Tema | Decisión |
|---|---|
| Tipo de tarea | **Detección de objetos** (no clasificación), como pide el enunciado: *"detector de objetos multiclase (mínimo 3, máximo 8)"*. La caja aporta la posición (carril) y la clase aporta la acción. |
| Modelo | `yolov8n.pt` (Ultralytics, detección) con aprendizaje transferido, como recomienda el enunciado. No se usa `yolov8n-cls.pt`. |
| Clases | 4 poses simétricas de cuerpo completo: `neutral`, `salto`, `agachado`, `escudo` (sección 6). |
| Etiquetado | Roboflow, exportación en formato **YOLOv8**, partición 70/20/10 (train/val/test). |
| Aumento de datos | **No** se usa en Roboflow (sin aumento offline). Todo el aumento lo hace Ultralytics en línea y solo en la corrida regularizada, para que la comparación sea limpia. |
| Entrenamiento | Notebook `.ipynb` **generado en local** y **ejecutado en Google Colab** con GPU (Google AI Pro). |
| Carga del dataset en Colab | Principal: API de Roboflow. Alternativa: `.zip` en Google Drive. Se elige con una variable. |
| Experimentos | 2 corridas que solo difieren en el bloque de regularización (sección 7.3). |
| Persistencia en Colab | Se entrena escribiendo directo a Google Drive y al final se arma `entrega_colab.zip` con la estructura del repositorio. |
| Inferencia | 100 % local y offline en la laptop (GPU dedicada, con respaldo en CPU), cámara 640×480 espejeada, servidor WebSocket según el contrato. |
| Entregable `.py` | Script autocontenido de **inferencia en tiempo real** con el nombre oficial (tarea IA-10). |
| Versionado | Git en local y repositorio público en GitHub. El dataset crudo no se sube a GitHub; va a Roboflow y a Mendeley. |

## 4. Estructura del repositorio

```text
ProyectoFinalIA/
├── specs/                         # Este spec, spec_juego.md y contrato_websocket.md
├── referencias_clase/             # Material del profesor (solo lectura)
├── notebooks/
│   └── entrenamiento_yolov8_poses.ipynb   # Se genera en local y se ejecuta en Colab
├── vision/
│   ├── captura_dataset.py         # Captura desde cámara y extracción de frames de video
│   ├── simulador_ws.py            # Emisor WebSocket falso (sin cámara ni modelo)
│   └── inferencia_ws.py           # Cámara + YOLOv8n + servidor WebSocket
├── juego/                         # Ver spec_juego.md
├── models/
│   ├── best.pt                    # Corrida regularizada: modelo final
│   ├── last.pt
│   └── base/
│       ├── best.pt                # Corrida base, solo para comparar
│       └── last.pt
├── resultados/                    # Artefactos del notebook y de la prueba local (sección 9)
├── reporte/
│   └── reporte_borrador.md        # Borrador del reporte (IA-11)
├── dataset_crudo/                 # Capturas originales por clase (en .gitignore)
├── requirements.txt
├── README.md
├── .gitignore
└── 26b_IASC_PF_JosueZarateMijares.py  # Entregable oficial (IA-10)
```

## 5. Convenciones

**`requirements.txt`** (el mismo archivo sirve en Colab y en Windows; solo versiones mínimas, nada fijado a una plataforma):

```text
ultralytics>=8.3
opencv-python
numpy
pandas
matplotlib
seaborn
scikit-learn
websockets>=12
```

- `torch` lo instala `ultralytics`. En Windows, `pip` instala por defecto la versión **solo CPU**. Para usar la GPU local, primero se instala la versión con CUDA con el comando oficial de pytorch.org (por ejemplo, `pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121`) y después `pip install -r requirements.txt`. Esto va documentado en el README y como comentario dentro de `requirements.txt`.
- Python local: 3.10–3.12. En Colab se usa el que traiga el entorno; ahí ya vienen `torch` con CUDA y casi todo lo demás.

**Variables de configuración del notebook** (primera celda de código, lo único que el humano edita):

```python
SEED = 42
FUENTE_DATASET = "roboflow"          # "roboflow" | "drive_zip"
ROBOFLOW_WORKSPACE = "<definir>"
ROBOFLOW_PROYECTO = "<definir>"
ROBOFLOW_VERSION = 1
RUTA_ZIP_DRIVE = "/content/drive/MyDrive/ProyectoFinalIA/dataset_yolov8.zip"
GUARDAR_EN_DRIVE = True
RUTA_SALIDA = "/content/drive/MyDrive/ProyectoFinalIA"   # o "/content/salida" si GUARDAR_EN_DRIVE = False
CLASES = ["neutral", "salto", "agachado", "escudo"]
EPOCAS = 100
IMGSZ = 640
BATCH = 16
```

**Nombres:** las corridas se llaman `corrida_base` y `corrida_regularizada`, y las clases siempre se escriben en minúsculas y sin acentos, igual que en `data.yaml` y en el contrato.

## 6. Dataset

### 6.1 Clases

| ID | Clase | Pose (cuerpo completo) | Acción en el juego |
|---|---|---|---|
| 0 | `neutral` | De pie, brazos relajados a los costados | Correr |
| 1 | `salto` | Brazos arriba (en "Y" o manos arriba) | Saltar |
| 2 | `agachado` | En cuclillas, rodillas flexionadas y torso bajo | Deslizarse |
| 3 | `escudo` | Brazos cruzados en "X" frente al pecho | Escudo |

Las cuatro poses son simétricas respecto al eje vertical. Por eso el volteo horizontal (`fliplr`) no corrompe etiquetas y el espejo que se aplica en la inferencia no afecta al modelo.

### 6.2 Protocolo de captura (cubre el apartado 1.1 del enunciado)

- **Encuadre:** cuerpo completo, de la cabeza (o las manos levantadas) a los pies, con margen arriba y a los lados.
- **Cámara principal:** webcam de la laptop a 640×480, a 2.5–3.5 m del jugador y a 0.9–1.1 m de altura.
- **Posición en el cuadro:** cada clase se captura con el jugador a la izquierda, al centro y a la derecha, para que el modelo vea las cuatro poses en los tres carriles.
- **Diversidad:** el enunciado exige distintas resoluciones, perspectivas, iluminaciones y condiciones de captura. Por eso:
  - al menos **20 %** de las imágenes se toma con celular (otra resolución y otro ángulo);
  - al menos 2 lugares o fondos y 2 condiciones de luz (natural y artificial);
  - todos los integrantes disponibles, con ropa distinta.
- **Volumen:** mínimo 30 imágenes originales por clase; meta de **60–80 por clase** (240–320 en total). Opcional: 20–30 imágenes de fondo sin personas y sin etiqueta, para reducir falsos positivos.
- **Método rápido:** videos de 20–30 s por clase y por persona, de los que se extrae 1 frame cada 10–15 con `vision/captura_dataset.py`.

### 6.3 Guía de etiquetado

- Una caja por persona, ajustada a la silueta completa. En `salto` incluye las manos levantadas; en `agachado`, la silueta comprimida.
- Las personas cortadas o tapadas en más de 30 % no se etiquetan; si la imagen no sirve, se descarta.
- El nombre de la clase debe ser exactamente uno de los 4 de la sección 6.1.

## 7. Flujo de trabajo híbrido (local → Colab → local)

### 7.1 Secuencia

1. **Local:** el agente genera el notebook, los scripts y `requirements.txt`. El humano captura las imágenes con `captura_dataset.py`.
2. **Roboflow:** el humano etiqueta, genera una versión (70/20/10, solo *Auto-Orient*, sin aumento) y exporta en formato YOLOv8. Opcionalmente sube el `.zip` exportado a Google Drive.
3. **Colab:** el humano sube o abre el notebook desde GitHub, define el *Secret* `ROBOFLOW_API_KEY`, selecciona GPU y ejecuta todas las celdas.
4. **Colab → Drive:** el entrenamiento escribe directamente en `RUTA_SALIDA`. Al final se genera `entrega_colab.zip` y se descarga.
5. **Local:** se descomprime `entrega_colab.zip` **en la raíz del repositorio** (ya trae `models/` y `resultados/`). Después se ejecuta `vision/inferencia_ws.py`.
6. **GitHub:** se guarda el notebook **con sus salidas** en `notebooks/` (desde Colab: *Archivo → Guardar una copia en GitHub*, o descargando el `.ipynb`) y se comparte el enlace de Colab con "Cualquier persona con el enlace: Lector".

### 7.2 Persistencia ante desconexiones de Colab

- Las dos corridas usan `project=f"{RUTA_SALIDA}/runs"`, así que `best.pt`, `last.pt`, `results.csv` y `args.yaml` quedan en Drive época por época.
- Si la sesión se cae, se retoma con `YOLO(f"{RUTA_SALIDA}/runs/<corrida>/weights/last.pt").train(resume=True)`. Esta instrucción va en una celda de markdown del notebook.
- La celda final copia y empaqueta todo con esta estructura:

```text
entrega_colab.zip
├── models/best.pt, models/last.pt               # corrida_regularizada
├── models/base/best.pt, models/base/last.pt     # corrida_base
└── resultados/*.csv, resultados/*.png, resultados/*.yaml
```

### 7.3 Diseño de los experimentos

Las dos corridas son idénticas **excepto** en el bloque de regularización. Así, la diferencia en las curvas se puede atribuir a la regularización.

| Parámetro | `corrida_base` | `corrida_regularizada` | Técnica |
|---|---|---|---|
| `model` | `yolov8n.pt` | `yolov8n.pt` | Aprendizaje transferido (en las dos) |
| `epochs` | 100 | 100 | — |
| `patience` | 100 (paro anticipado desactivado en la práctica) | **20** | *Early Stopping* |
| `optimizer`, `lr0` | `AdamW`, 0.001 | `AdamW`, 0.001 | Se fija para que `auto` no cambie entre corridas |
| `weight_decay` | 0.0 | **0.0005** | Regularización L2 |
| `hsv_h`, `hsv_s`, `hsv_v` | 0, 0, 0 | **0.015, 0.7, 0.4** | Aumento: color y brillo |
| `degrees`, `translate`, `scale` | 0, 0, 0 | **5, 0.1, 0.5** | Aumento: geometría |
| `fliplr` | 0.0 | **0.5** | Aumento: espejo |
| `mosaic`, `close_mosaic` | 0.0, 0 | **1.0, 10** | Aumento: mosaico |
| `mixup` | 0.0 | 0.0 | — |
| `imgsz`, `batch`, `seed`, `deterministic` | 640, 16, 42, True | 640, 16, 42, True | — |
| Batch Normalization | Nativa de YOLOv8n | Nativa de YOLOv8n | Presente en las dos; se explica en el marco teórico, no es variable del experimento |

- El paro anticipado de Ultralytics monitorea el *fitness* (`0.1·mAP@0.5 + 0.9·mAP@0.5:0.95`) de validación, no la `val_loss` como en la referencia 05. El notebook lo dice en markdown y el reporte lo explica.
- **Corrida opcional `corrida_desde_cero`** (`yolov8n.yaml`, con la configuración regularizada): solo si sobra tiempo de GPU, para mostrar el efecto del aprendizaje transferido. No bloquea nada.

## 8. Tareas

### IA-01 – Estructura del repositorio y dependencias

| Responsable | Bloqueada por | Desbloquea |
|---|---|---|
| Agente | Nada | Todas las demás |

**Entrega:** carpetas de la sección 4, con un `.gitkeep` donde haga falta; `requirements.txt` de la sección 5; `.gitignore` (`dataset_crudo/`, `runs/`, `__pycache__/`, `.venv/`, `*.zip`); un `README.md` inicial con la instalación en Windows (pasos de CUDA incluidos) y cómo correr cada script; y `git init` local. Subir a GitHub lo hace el humano.

**Aceptación:** existe la estructura; `pip install -r requirements.txt` termina sin errores en un entorno virtual limpio de Windows; `python -c "import ultralytics, cv2, websockets, seaborn, sklearn"` no falla.

### IA-02 – Script de captura del dataset

| Responsable | Bloqueada por | Desbloquea |
|---|---|---|
| Agente | IA-01 | IA-03 |

**Entrega:** `vision/captura_dataset.py`.

**Requisitos:**

- Modo cámara: `--clase salto --cantidad 40 --intervalo 0.5`. Cuenta regresiva de 3 s, vista previa espejeada con las guías de carril en 1/3 y 2/3, y guardado automático cada `intervalo` segundos hasta llegar a `cantidad`. `Q` cancela.
- Modo video: `--clase salto --video ruta.mp4 --cada 10`. Extrae 1 frame cada N.
- Guarda en `dataset_crudo/<clase>/<clase>_<AAAAMMDD_HHMMSS>_<n>.jpg`. Los frames de cámara se guardan **ya espejeados**, igual que los ve el modelo en la inferencia.
- Abre la cámara con `cv2.VideoCapture(idx, cv2.CAP_DSHOW)` en Windows, a 640×480.
- Al terminar imprime cuántas imágenes hay por clase.

**Aceptación:** capturar 10 imágenes de prueba en modo cámara y extraer frames de un video de prueba deja los archivos con el nombre y la carpeta correctos, y el conteo final coincide.

### IA-03 – Captura de imágenes originales

| Responsable | Bloqueada por | Desbloquea |
|---|---|---|
| Humano | IA-02 (opcional: también se puede capturar a mano) | IA-04 |

**Entrada:** protocolo de la sección 6.2.

**Entrega:** `dataset_crudo/` con 60–80 imágenes por clase (mínimo 30), de las cuales al menos 20 % son de celular, de ≥ 2 lugares y ≥ 2 condiciones de luz, con el jugador en los tres carriles. Hay que anotar cuántas personas, lugares y dispositivos se usaron, porque lo pide el reporte.

**Aceptación:** el conteo por clase cumple el mínimo y ninguna clase tiene menos del 70 % de imágenes que la clase más grande. Revisar 10 imágenes al azar: el cuerpo completo se ve en todas.

### IA-04 – Etiquetado y versión del dataset en Roboflow

| Responsable | Bloqueada por | Desbloquea |
|---|---|---|
| Humano | IA-03 | IA-06, IA-12 |

**Entrega:** una cuenta gratuita de Roboflow (todavía no existe, ver P3); proyecto de tipo **Object Detection** (no *Classification*) en Roboflow con las 4 clases, etiquetado según la guía 6.3; versión generada con partición 70/20/10, preprocesamiento **solo Auto-Orient** y **sin aumento**; exportación en formato YOLOv8 (para Roboflow, y además como `.zip` en Drive si se usa la alternativa). Se anotan `workspace`, `proyecto` y `versión` para la celda de configuración.

**Aceptación:** el *Health Check* de Roboflow muestra exactamente 4 clases; cada clase aparece en train, val y test; ninguna imagen con persona quedó sin caja; y el `data.yaml` exportado lista `names` en el orden de la sección 6.1.

### IA-05 – Notebook de entrenamiento y evaluación

| Responsable | Bloqueada por | Desbloquea |
|---|---|---|
| Agente | IA-01 y leer las referencias (regla 1) | IA-06 |

**Sin bloqueo:** se escribe completo sin tener el dataset, porque todo depende de las variables de configuración.

**Entrega:** `notebooks/entrenamiento_yolov8_poses.ipynb` (nbformat 4 válido, que abra en Colab) con celdas de markdown en español que explican cada paso y sirven de base para la metodología del reporte, más una insignia "Abrir en Colab" con la URL de GitHub como `[PENDIENTE]`.

**Secciones del notebook, en este orden:**

1. **Configuración:** instalar `ultralytics` (y `roboflow` si `FUENTE_DATASET == "roboflow"`); variables de la sección 5; bloque de semilla y `device`; imprimir el nombre de la GPU. Si no hay GPU, se muestra una advertencia clara.
2. **Drive:** se monta si `GUARDAR_EN_DRIVE` o si `FUENTE_DATASET == "drive_zip"`, y se crean `RUTA_SALIDA/models`, `RUTA_SALIDA/models/base` y `RUTA_SALIDA/resultados`.
3. **Carga del dataset:** con Roboflow, `Roboflow(api_key=userdata.get("ROBOFLOW_API_KEY")).workspace(...).project(...).version(...).download("yolov8")`; con `drive_zip`, se descomprime en `/content/dataset`. En los dos casos se **reescribe `data.yaml` con rutas absolutas** (clave `path`) y se verifica que `names == CLASES`.
4. **Descripción del dataset:** conteo de imágenes e instancias por clase y por partición leyendo los `.txt` de etiquetas → `resumen_dataset.csv`; gráfica de barras → `distribucion_clases.png`; una imagen por clase con su caja dibujada desde la etiqueta → `ejemplos_etiquetado.png`.
5. **Corrida base:** `YOLO("yolov8n.pt").train(...)` con la columna `corrida_base` de la tabla 7.3, `name="corrida_base"`, `project=f"{RUTA_SALIDA}/runs"`. Se mide el tiempo con `time.time()`.
6. **Corrida regularizada:** lo mismo con la columna `corrida_regularizada`.
7. **Curvas Train vs. Val** desde el `results.csv` de cada corrida con `pandas` (los nombres de columna se limpian con `.str.strip()`), en el estilo de la referencia 05 (`figsize=(12, 5)`, dos subgráficas, leyendas "Entrenamiento" y "Validación"):
   - `curvas_base.png` y `curvas_regularizada.png`: subgráfica 1 `train/box_loss` vs `val/box_loss`; subgráfica 2 `train/cls_loss` vs `val/cls_loss`.
   - `comparativa_corridas.png`: subgráfica 1 `val/box_loss` base vs regularizada; subgráfica 2 `metrics/mAP50(B)` base vs regularizada.
8. **Evaluación en test** del `best.pt` de cada corrida con `model.val(data=..., split="test")`:
   - `tabla_comparativa.csv` con las columnas `corrida, epocas_ejecutadas, mejor_epoca, precision, recall, f1, map50, map50_95, train_box_loss_final, val_box_loss_final, brecha_box_loss, tiempo_entrenamiento_min, ms_inferencia`, donde `f1 = 2·P·R/(P+R)` y `brecha_box_loss = val_box_loss_final − train_box_loss_final`. Se muestra con `display()` y se imprime con `:.4f`.
   - `metricas_por_clase.csv` (corrida regularizada): Precision, Recall, F1, AP@0.5 y AP@0.5:0.95 por clase, desde `metrics.box`.
   - Matriz de confusión desde `metrics.confusion_matrix.matrix`. Ultralytics la entrega con filas = predicción; se **transpone** para que filas = Real y columnas = Predicción, como en la referencia 05, y se convierte a `int`. Se grafica con `sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', cbar=False)` con las 4 clases más `fondo` → `matriz_confusion_base.png` y `matriz_confusion_regularizada.png`.
   - TP, FP, FN y TN por clase (uno contra el resto, sobre las 4 clases sin `fondo`), calculados desde esa matriz, y con ellos Precision, Recall, Specificity y F1 según la referencia 02 → `metricas_matriz_confusion.csv`. Una celda de markdown explica por qué no se reporta Accuracy en detección y por qué estos valores pueden diferir de los de Ultralytics (que calcula P y R en el umbral de F1 máximo).
9. **Ejemplos de detección:** 8 imágenes de test con `predict(conf=0.5)` del modelo final, dibujadas con `results[i].plot()` en una cuadrícula de 2×4 con títulos en español → `ejemplos_deteccion.png`.
10. **Análisis guiado:** una celda de markdown con preguntas que el humano responde con los números de la tabla (¿se separan las curvas en la base?, ¿en qué época se detuvo la regularizada?, ¿cambió la brecha?).
11. **Exportación:** copiar los pesos a `RUTA_SALIDA/models/...` según la sección 7.2; copiar el `args.yaml` de cada corrida como `resultados/hiperparametros_base.yaml` y `resultados/hiperparametros_regularizada.yaml`; armar `entrega_colab.zip` y llamar a `files.download(...)`.

Todas las gráficas se guardan con `dpi=150` en `RUTA_SALIDA/resultados/` y además se muestran con `plt.show()`.

**Aceptación:** el notebook abre en Colab sin errores de formato. Para probarlo, el agente lo ejecuta en local en CPU con `EPOCAS = 1` sobre un dataset diminuto de prueba en formato YOLO (puede ser `coco8` de Ultralytics con `CLASES` ajustado, sin subir esa prueba) y llega hasta el `.zip` sin excepciones. Revisar el código contra las reglas 1–9.

### IA-06 – Ejecución del notebook en Colab

| Responsable | Bloqueada por | Desbloquea |
|---|---|---|
| Humano | IA-04, IA-05 | IA-09, IA-11, IA-12, JUEGO-07 |

**Entrega:** las dos corridas completas; `entrega_colab.zip` descomprimido en la raíz del repositorio (`models/` y `resultados/` llenos); el notebook con salidas guardado en `notebooks/` y en GitHub; y el enlace de Colab compartido como lector.

**Aceptación:** existen `models/best.pt`, `models/last.pt`, `models/base/best.pt` y `models/base/last.pt`, además de todos los archivos de la sección 9 marcados "Notebook". En `tabla_comparativa.csv` hay 2 filas sin valores vacíos, y el `mAP@0.5` de la regularizada en test es ≥ 0.80. Si queda por debajo, se vuelve a IA-03/IA-04 para agregar datos de la clase con peor AP.

### IA-07 – Simulador WebSocket

| Responsable | Bloqueada por | Desbloquea |
|---|---|---|
| Agente | IA-01, [`contrato_websocket.md`](./contrato_websocket.md) | JUEGO-04, JUEGO-06 (sin cámara ni modelo) |

**Entrega:** `vision/simulador_ws.py`.

**Requisitos:**

- Servidor en `ws://localhost:8765` (`--port`), que manda mensajes de detección a 30 Hz con el esquema exacto del contrato, `fps: 30.0`.
- **Modo automático** (por defecto): recorre carril × pose cada 2 s (`x` ∈ {0.17, 0.50, 0.83}) e intercala 1 s de `detected: false` en cada ciclo.
- **Modo interactivo** (`--interactivo`): un hilo lee comandos de una línea desde la terminal: `i`/`c`/`d` = carril; `n`/`s`/`a`/`e` = pose; `x` = sin detección; `q` = salir.
- Frame binario sintético cada 3 mensajes: imagen negra de 320×240 hecha con `numpy`, con un rectángulo en la posición `x` y el texto de la clase, codificada en JPEG con `cv2.imencode`. `--sin-video` lo desactiva.
- Imprime en consola cada cambio de estado.

**Aceptación:** pasa los puntos 1, 2 y 4 de la sección 9 del contrato.

### IA-08 – Servidor de inferencia en tiempo real

| Responsable | Bloqueada por | Desbloquea |
|---|---|---|
| Agente | IA-01, [`contrato_websocket.md`](./contrato_websocket.md) | IA-09, IA-10 |

**Sin bloqueo:** se desarrolla y se prueba con `--weights yolov8n.pt` (modo prueba del contrato) antes de tener `best.pt`.

**Entrega:** `vision/inferencia_ws.py`.

**Requisitos:**

- Argumentos: `--weights` (`models/best.pt`), `--camara` (0), `--host`, `--port`, `--conf` (0.5), `--imgsz` (640), `--video-cada` (3), `--sin-video`, `--ventana` (abre una ventana de OpenCV con las cajas y los FPS), y `--medir N` (mide N frames y escribe `resultados/rendimiento_local.csv`).
- Semilla y `device` según las reglas 4–5 (precisión estándar FP32, sin `half=True`). Se hace una inferencia de calentamiento antes del bucle.
- Cámara en Windows con `CAP_MSMF` (respaldo a `CAP_DSHOW`), 640×480, `CAP_PROP_FPS = 30` y `CAP_PROP_BUFFERSIZE = 1`; `cv2.flip(frame, 1)` antes de inferir.
- `model.predict(frame, imgsz, conf, agnostic_nms=True, verbose=False)` y selección de la detección según el contrato.
- **Modo prueba automático:** si `model.names` no contiene las 4 clases y sí contiene `person`, se filtra `person`, se manda `neutral` y se imprime una advertencia.
- Bucle `asyncio`: lectura de cámara e inferencia con `asyncio.to_thread`; envío con `websockets.broadcast`. `cv2.imshow` y `waitKey` se quedan en el hilo principal.
- Anotación del frame de video con `cv2.rectangle` y `cv2.putText`, después reducción a 320×240 y JPEG (contrato, sección 5).
- `rendimiento_local.csv` tiene las columnas `frame, ms_inferencia, ms_ciclo, fps`. Al terminar imprime el promedio y el percentil 95.
- Cierre limpio con `Ctrl+C` o con `Q` en la ventana.

**Aceptación:** con `--weights yolov8n.pt --ventana` se ven las cajas sobre la persona y se pasan los puntos 1–4 de la sección 9 del contrato. Con GPU, el `fps` promedio de `--medir 300` es ≥ 30. Con `CUDA_VISIBLE_DEVICES=""` corre en CPU sin fallar e imprime "Dispositivo en uso: cpu".

### IA-09 – Validación local con `best.pt`

| Responsable | Bloqueada por | Desbloquea |
|---|---|---|
| Humano (con apoyo del agente para diagnosticar) | IA-06, IA-08 | IA-10, IA-11, JUEGO-07 |

**Entrega:** `resultados/rendimiento_local.csv` (`--medir 300` con `models/best.pt`); `resultados/captura_tiempo_real.png`, una captura de la ventana con cada una de las 4 poses (se puede armar como mosaico); y una nota en `resultados/validacion_local.md` que indique GPU, FPS promedio y si hubo poses problemáticas.

**Aceptación:** FPS promedio ≥ 30 con GPU. A 2.5–3.5 m, cada pose se detecta con la clase correcta y `conf ≥ 0.5` en los tres carriles durante ≥ 2 s sin parpadeos visibles. Si una pose falla de forma sistemática, se agregan datos (IA-03) y se reentrena (IA-06).

### IA-10 – Entregable `.py` y repositorio en GitHub

| Responsable | Bloqueada por | Desbloquea |
|---|---|---|
| Agente (archivo) + Humano (push) | IA-09 | IA-12 |

**Entrega:**

- `26b_IASC_PF_JosueZarateMijares.py`: copia **autocontenida** de `vision/inferencia_ws.py` (sin imports de otros archivos del repositorio). Lleva un encabezado en comentario con nombre, materia, descripción del proyecto, cómo instalar y ejecutar, y los enlaces de GitHub, Colab y Mendeley (`[PENDIENTE]` hasta tenerlos).
- `README.md` final: descripción, estructura, instalación, cómo correr inferencia + juego, enlaces y resultados principales (tabla comparativa e imágenes de `resultados/`).
- Push a un repositorio público de GitHub (humano).

**Aceptación:** en una copia limpia del repositorio, después de `pip install -r requirements.txt`, `python 26b_IASC_PF_JosueZarateMijares.py --ventana` abre la cámara y detecta. El nombre del archivo coincide exactamente con el formato del enunciado. Buscar `api_key` en el repositorio no devuelve ningún valor real.

### IA-11 – Borrador del reporte

| Responsable | Bloqueada por | Desbloquea |
|---|---|---|
| Agente | IA-06 (resultados) e IA-09 (FPS) | IA-12 |

**Sin bloqueo:** introducción, marco teórico y metodología se pueden redactar desde que existe IA-05.

**Entrega:** `reporte/reporte_borrador.md` con los 7 apartados del enunciado, en el orden de la sección 10. Incluye las figuras de `resultados/` con rutas relativas, las tablas generadas a partir de los `.csv` y referencias bibliográficas en formato APA (Ultralytics YOLOv8, Redmon et al. 2016, Ioffe y Szegedy 2015, Srivastava et al. 2014, entre otras).

**Reglas:** se aplica la regla 10 (todo número rastreable o `[PENDIENTE]`) y se usa la terminología de la referencia 02. El análisis compara de forma explícita la brecha Train/Val de las dos corridas y explica, según la decisión R2, por qué no se usó *Dropout*.

**Aceptación:** los 7 apartados y todos sus subpuntos del enunciado están presentes; cada figura y cada número tienen su archivo de origen; no queda ningún `[PENDIENTE]` que dependa del agente.

### IA-12 – Publicación y entrega final

| Responsable | Bloqueada por | Desbloquea |
|---|---|---|
| Humano | IA-04, IA-10, IA-11 | — (entrega) |

**Entrega:**

- Mendeley Data: dataset exportado en formato YOLOv8 + `models/best.pt` + un README breve (clases, protocolo, licencia). Se anota el DOI o enlace.
- Enlaces de Colab y Mendeley insertados en el reporte, en el `.py` y en el README.
- `26b_IASC_PF_JosueZarateMijares.pdf` exportado desde el borrador, ya revisado.

**Aceptación:** los tres enlaces (GitHub, Colab, Mendeley) abren en una ventana de incógnito sin pedir permisos; los nombres de `.pdf` y `.py` coinciden exactamente con el formato del enunciado; y la entrega se hace antes de la fecha límite.

## 9. Artefactos y métricas

| Archivo en `resultados/` | Origen | Contenido | Apartado del reporte |
|---|---|---|---|
| `resumen_dataset.csv` | Notebook §4 | Imágenes e instancias por clase y partición | 3. Dataset |
| `distribucion_clases.png` | Notebook §4 | Barras por clase y partición | 3. Dataset |
| `ejemplos_etiquetado.png` | Notebook §4 | Una imagen etiquetada por clase | 3. Dataset |
| `hiperparametros_base.yaml`, `hiperparametros_regularizada.yaml` | Notebook §11 | Argumentos exactos de cada corrida | 4. Metodología |
| `curvas_base.png`, `curvas_regularizada.png` | Notebook §7 | `box_loss` y `cls_loss` Train vs. Val | 5. Resultados |
| `comparativa_corridas.png` | Notebook §7 | `val/box_loss` y `mAP@0.5` base vs. regularizada | 5. Resultados |
| `tabla_comparativa.csv` | Notebook §8 | P, R, F1, mAP, pérdidas, brecha, tiempos | 5. Resultados |
| `metricas_por_clase.csv` | Notebook §8 | P, R, F1, AP por clase | 5. Resultados |
| `matriz_confusion_base.png`, `matriz_confusion_regularizada.png` | Notebook §8 | Matriz de confusión en test | 5. Resultados |
| `metricas_matriz_confusion.csv` | Notebook §8 | TP/FP/FN/TN, Precision, Recall, Specificity, F1 por clase | 5. Resultados |
| `ejemplos_deteccion.png` | Notebook §9 | Cuadrícula de 2×4 con predicciones | 5. Resultados |
| `rendimiento_local.csv`, `captura_tiempo_real.png`, `validacion_local.md` | IA-08 / IA-09 | FPS y latencia en la laptop, capturas en vivo | 5. Resultados |

**Indicador de sobreentrenamiento usado en el análisis:** `brecha_box_loss` (Val − Train al final) y la diferencia entre la época de `val/box_loss` mínima y la última época. Si la base sigue entrenando cuando su `val/box_loss` ya sube, hay *overfitting*.

## 10. Reporte: apartado del enunciado → fuente

| Apartado | Subpuntos del enunciado | Fuente |
|---|---|---|
| 1. Introducción y planteamiento | Problema y motivación del juego | `OBJETIVO_PROYECTO.md` §1–2 |
| 2. Marco teórico | CNN, detectores de objetos, regularización, aumento de datos, aprendizaje transferido, entrenamiento de detectores | Bibliografía; tabla 7.3 |
| 3. Dataset | Clases, número de imágenes, ejemplos de etiquetado | §6, `resumen_dataset.csv`, `distribucion_clases.png`, `ejemplos_etiquetado.png` |
| 4. Metodología | Arquitectura, parámetros de entrenamiento, estrategias de regularización | Tabla 7.3, `hiperparametros_*.yaml`, arquitectura conceptual del contrato |
| 5. Resultados | Métricas, curvas, ejemplos, análisis | Artefactos de la sección 9 |
| 6. Conclusiones | — | Análisis de la sección 5 |
| 7. Referencias | — | Lista APA del borrador |

## 11. Mapa de dependencias

```mermaid
flowchart LR
    IA01[IA-01 Estructura] --> IA02[IA-02 Script captura]
    IA01 --> IA05[IA-05 Notebook]
    IA01 --> IA07[IA-07 Simulador WS]
    IA01 --> IA08[IA-08 Inferencia WS]
    IA02 --> IA03["IA-03 Captura (Humano)"]
    IA03 --> IA04["IA-04 Roboflow (Humano)"]
    IA04 --> IA06["IA-06 Colab GPU (Humano)"]
    IA05 --> IA06
    IA06 --> IA09["IA-09 Validación local (Humano)"]
    IA08 --> IA09
    IA09 --> IA10[IA-10 Entregable .py]
    IA06 --> IA11[IA-11 Borrador reporte]
    IA09 --> IA11
    IA10 --> IA12["IA-12 Publicación (Humano)"]
    IA11 --> IA12
    IA07 --> J06[JUEGO-06 Integración simulador]
    IA09 --> J07["JUEGO-07 Prueba real (Humano)"]
```

## 12. Orden de ejecución y tiempos estimados

| Paso | Tareas | Quién | Tiempo aprox. |
|---|---|---|---|
| 1 | IA-01 | Agente | 15 min |
| 2 | IA-02, IA-05, IA-07, IA-08 (en paralelo con el juego) | Agente | 2 h |
| 3 | IA-03 Captura | Humano | 45–60 min |
| 4 | IA-04 Etiquetado (300 imágenes; *Label Assist* de Roboflow ayuda) | Humano | 60–90 min |
| 5 | IA-06 Colab (2 corridas de YOLOv8n con unas 300 imágenes) | Humano | 30–45 min |
| 6 | IA-09 Validación local | Humano | 20 min |
| 7 | IA-10, IA-11 | Agente | 1 h |
| 8 | IA-12 Publicación y PDF | Humano | 45–60 min |

## 13. Riesgos conocidos

- **R1 – Fecha límite.** El enunciado marca como fecha límite el miércoles 09 de diciembre, que según el reloj de esta sesión es hoy. El camino crítico es IA-03 → IA-04 → IA-06. Si no alcanza el tiempo, se entrega con el mínimo de 30 imágenes por clase y se recorta el juego (regla 11).
- **R2 – *Dropout* fuera del proyecto (decisión cerrada).** La arquitectura de detección `yolov8n` no tiene capas *Dropout*. En Ultralytics, el argumento `dropout` solo se aplica a modelos de clasificación (`yolov8n-cls`) y en detección se ignora sin avisar. Por eso **no se pasa `dropout` en ninguna corrida** (se deja el valor por defecto) y no se presenta como técnica aplicada. En el reporte, el marco teórico explica qué es *Dropout* y la metodología dice por qué no se usó; la regularización se apoya en aumento de datos, `weight_decay`, *Batch Normalization* (nativa), aprendizaje transferido y *Early Stopping*. El enunciado dice "técnicas *tales como*", así que no exige las cuatro. Agregar capas *Dropout* a mano en un `.yaml` propio queda descartado por sobre-ingeniería (regla 2) y por el riesgo de romper el aprendizaje transferido.
- **R3 – Puede que la base no se sobreentrene.** Con aprendizaje transferido y clases muy separables, la base puede converger bien. Si es así, se reporta tal cual con la brecha medida; no se fuerza el resultado.
- **R4 – Rutas del `data.yaml` de Roboflow.** Suelen venir relativas (`../train/images`) y fallan en Colab. Se mitiga reescribiendo con rutas absolutas (IA-05 §3).
- **R5 – Desconexión de Colab.** Se mitiga entrenando directo a Drive y con `resume=True` (sección 7.2).
- **R6 – `torch` solo CPU en Windows.** Se mitiga instalando primero la versión CUDA (sección 5). Hay que verificar `torch.cuda.is_available()` antes de medir FPS.
- **R7 – Confusión entre `neutral` y `escudo` a 3 m** (los brazos cruzados ocupan pocos píxeles). Se mitiga con más ejemplos de esas dos clases, ropa que contraste y revisando su celda en la matriz de confusión.
- **R8 – Diversidad de resolución.** Con solo la webcam (640×480) no se cumple el apartado 1.1 del enunciado. Por eso el 20 % de celular es obligatorio.
- **R9 – API de `websockets`.** Desde la versión 12, el handler recibe un solo argumento (`async def handler(ws)`). El código debe usar esa firma, por eso se pide `websockets>=12`.

## 14. Pendientes por confirmar con el equipo

1. ~~**P1** – Nombre completo para los archivos~~ → **Resuelto:** `JosueZarateMijares`.
2. ~~**P2** – Postura sobre *Dropout*~~ → **Resuelto:** se deja fuera; ver R2.
3. **P3** – **Pendiente:** todavía no hay cuenta de Roboflow. Hay que crearla en IA-04 y después llenar `ROBOFLOW_WORKSPACE`, `ROBOFLOW_PROYECTO` y `ROBOFLOW_VERSION`. Mientras tanto, el notebook queda con `"<definir>"`; la alternativa `drive_zip` no depende de esto.
4. **P4** – **Pendiente:** modelo de la GPU de la laptop y versión del driver, para elegir el *wheel* CUDA de `torch`. Mientras tanto, el README documenta el procedimiento general y la verificación con `torch.cuda.is_available()`.
5. **P5** – ¿Se hace la corrida opcional `corrida_desde_cero`?
6. **P6** – ¿El profesor espera que el `.py` sea de inferencia (lo que asume este spec) o de entrenamiento? El entrenamiento queda cubierto por el notebook enlazado y el repositorio.
