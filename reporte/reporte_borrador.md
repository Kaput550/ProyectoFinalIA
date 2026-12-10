# Detector de Poses Corporales en Tiempo Real mediante YOLOv8n para el Control de un Videojuego 3D (*Endless Runner*)

**Proyecto Final — Inteligencia Artificial (`26b_IASC_PF`)**  
**Entregable oficial:** `26b_IASC_PF_JosueZarateMijares.pdf` / `26b_IASC_PF_JosueZarateMijares.py`  
**Autor / Equipo:** Josué Zárate Mijares (y equipo de desarrollo)  
**Repositorio en GitHub:** https://github.com/Kaput550/ProyectoFinalIA  
**Notebook y modelo en repositorio:** `notebooks/entrenamiento_yolov8_poses.ipynb` · `models/best.pt`  

---

## 1. Introducción y planteamiento del problema

### 1.1 Contexto y motivación

Las interfaces naturales de usuario (*Natural User Interfaces*, NUI) permiten interactuar con aplicaciones digitales mediante movimientos corporales sin depender exclusivamente de periféricos tradicionales como teclado, ratón o controladores dedicados. En el ámbito de los videojuegos, el control mediante visión por computadora con una cámara web estándar ofrece una alternativa accesible para transformar la actividad física del usuario en comandos en tiempo real.

En este proyecto se desarrolla un **detector de objetos multiclase en tiempo real basado en `YOLOv8n`**, entrenado con un *dataset* propio de cuatro poses corporales de cuerpo completo (`neutral`, `salto`, `agachado` y `escudo`), acoplado mediante un servidor WebSocket local (`ws://localhost:8765`) a un **videojuego 3D tipo *Endless Runner* ambientado en un Templo Antiguo** (inspirado en *Temple Run*) ejecutado en el navegador con Three.js.

### 1.2 Justificación técnica de la detección de objetos frente a la clasificación pura

Para controlar un juego de tres carriles con acciones corporales simultáneas, un modelo de **clasificación de imágenes pura** (como `yolov8n-cls.pt`) resulta insuficiente por sí solo, ya que asigna una única etiqueta global a toda la escena y descarta la ubicación espacial del jugador. En contraste, un **detector de objetos** aprovecha de manera nativa sus dos salidas fundamentales en una sola pasada de inferencia:

1. **Localización espacial (*bounding box*):** la coordenada horizontal normalizada del centro de la caja delimitadora (`x`) determina en cuál de los tres carriles del corredor 3D (izquierdo, centro o derecho) se encuentra el personaje, además de permitir seleccionar al jugador más cercano (mayor área `w · h`) en caso de existir otras personas en el fondo.
2. **Clasificación multiclase:** la clase predicha para esa caja delimitadora activa la acción correspondiente del corredor (correr en estado normal, saltar, deslizarse o activar el escudo protector).

Adicionalmente, el uso de un detector de objetos mejora la robustez ante cambios de distancia, escala y fondo respecto a un clasificador global, al concentrar la predicción semántica sobre la región ocupada por el cuerpo del jugador.

### 1.3 Objetivos del proyecto

#### Objetivo general
Desarrollar, entrenar, regularizar, evaluar e implementar en tiempo real un modelo detector de objetos multiclase (`YOLOv8n`) sobre un *dataset* personalizado de cuatro poses corporales, integrándolo de forma local y *offline* como controlador de un videojuego 3D en el navegador.

#### Objetivos específicos
1. Diseñar e integrar un *dataset* propio con diversidad de resoluciones, perspectivas, iluminaciones, vestimentas y fondos, conformado por cuatro clases simétricas de cuerpo completo (`neutral`, `salto`, `agachado`, `escudo`) etiquetadas en formato YOLOv8.
2. Evaluar experimentalmente el efecto del sobreentrenamiento (*overfitting*) comparando una corrida base sin regularización adicional (`corrida_base`) frente a una corrida regularizada (`corrida_regularizada`) bajo condiciones controladas y reproducibles (`SEED = 42`).
3. Cuantificar el desempeño de ambos modelos sobre el conjunto de prueba (`test`) mediante métricas oficiales de clasificación derivadas de la matriz de confusión y métricas estándar de detección (`mAP@0.5` y `mAP@0.5:0.95`).
4. Desplegar el modelo final (`models/best.pt`) en un servidor local en Python con OpenCV y WebSocket que cumpla con un rendimiento $\ge 30\text{ FPS}$ en GPU y una latencia total gesto $\rightarrow$ acción $< 150\text{ ms}$ en el cliente 3D a $60\text{ FPS}$.

---

## 2. Marco teórico

### 2.1 Redes Neuronales Convolucionales (CNN)

Las Redes Neuronales Convolucionales (*Convolutional Neural Networks*, CNN) son arquitecturas de aprendizaje profundo diseñadas para procesar datos con estructura espacial en rejilla, como las imágenes digitales. A diferencia de las redes multicapa densas, las CNN aplican filtros locales con pesos compartidos mediante la operación de convolución, lo que reduce drásticamente el número de parámetros e introduce invarianza parcial ante traslaciones.

Una CNN típica organiza sus capas de forma jerárquica: las primeras capas extraen patrones locales simples (bordes, gradientes y texturas), las capas intermedias combinan estos elementos en partes estructurales (extremidades, torso, contornos) y las capas profundas capturan representaciones semánticas de alto nivel (pose global del cuerpo humano). Entre bloque y bloque se emplean funciones de activación no lineales (como SiLU o ReLU), operaciones de reducción espacial (*pooling* o convoluciones con *stride* $> 1$) y capas de normalización que estabilizan la propagación de gradientes.

### 2.2 Detectores de objetos de una etapa y arquitectura YOLOv8n

Los detectores de objetos modernos se dividen principalmente en detectores de **dos etapas** (como Faster R-CNN, que primero generan propuestas de región y luego las clasifican) y detectores de **una etapa** (*single-stage*), que predicen directamente en una sola evaluación de la red las coordenadas de las cajas delimitadoras y las probabilidades de clase sobre toda la imagen.

El enfoque **YOLO** (*You Only Look Once*), introducido originalmente por Redmon et al. (2016), reformuló la detección de objetos como un único problema de regresión espacial y clasificación simultánea, logrando velocidades compatibles con aplicaciones en tiempo real. En este proyecto se utiliza **`YOLOv8n`** (variante *nano* de Ultralytics), la cual adopta una arquitectura moderna compuesta por:

- **Backbone (CSPDarknet modificado con bloques C2f):** extrae mapas de características multiescala optimizando el flujo de gradiente y manteniendo un conteo compacto de parámetros (~3.2 millones en la versión *nano*).
- **Neck (PAN-FPN):** fusiona características de alta resolución espacial (útiles para detalles finos) con características de alto nivel semántico mediante conexiones ascendentes y descendentes.
- **Cabeza de detección desacoplada y *anchor-free*:** separa las ramas de clasificación y regresión de caja sin depender de cajas ancla predefinidas (*anchor boxes*), prediciendo directamente las distancias desde cada punto de la grilla hacia los cuatro lados de la caja delimitadora.

Durante el entrenamiento de `YOLOv8n`, la función de pérdida total combina tres términos principales:

1. **`box_loss` (pérdida de localización basada en CIoU):** penaliza la discrepancia geométrica entre la caja predicha y la caja real considerando el solapamiento (*Intersection over Union*), la distancia entre centros y la relación de aspecto.
2. **`cls_loss` (pérdida de clasificación basada en entropía cruzada binaria, BCE):** mide el error en la asignación de probabilidad para cada clase presente en la celda correspondiente.
3. **`dfl_loss` (*Distribution Focal Loss*):** modela las coordenadas de los bordes de la caja como distribuciones discretas de probabilidad, refinando la precisión de localización cuando los límites de la silueta presentan ligera incertidumbre.

En etapa de inferencia, las predicciones redundantes sobre un mismo objeto se filtran mediante **Supresión de No-Máximos (NMS)**; en particular, el modo agnóstico de clase (`agnostic_nms=True`) evita que una misma persona genere múltiples cajas solapadas con distintas etiquetas de pose.

### 2.3 Sobreentrenamiento (*overfitting*) y brecha Train–Val

El **sobreentrenamiento** (*overfitting*) ocurre cuando un modelo posee suficiente capacidad para memorizar particularidades o ruido del conjunto de entrenamiento (por ejemplo, el fondo específico de una habitación, la iluminación exacta o la ropa de un único participante) en lugar de aprender los rasgos invariantes de las poses corporales. Como consecuencia, el error en entrenamiento continúa descendiendo mientras que el desempeño sobre datos no vistos (validación y prueba) se estanca o empeora.

En este trabajo, el análisis comparativo del sobreentrenamiento se observa mediante dos indicadores complementarios:

- **Separación de curvas Train vs. Val:** divergencia progresiva entre `train/box_loss` (o `train/cls_loss`) y `val/box_loss` (o `val/cls_loss`) a lo largo de las épocas.
- **Brecha de pérdida de caja (`brecha_box_loss`):** diferencia entre la pérdida de validación final y la de entrenamiento final:

$$\text{brecha\_box\_loss} = \text{val\_box\_loss}_{\text{final}} - \text{train\_box\_loss}_{\text{final}}$$

Un valor elevado o creciente en `brecha_box_loss`, acompañado de un incremento en `val/box_loss` después de haber alcanzado su mínimo, evidencia pérdida de capacidad de generalización.

### 2.4 Técnicas de regularización aplicadas y nota sobre *Dropout*

Para mitigar el sobreentrenamiento sobre un *dataset* personalizado de tamaño acotado, el diseño experimental contempla las siguientes técnicas:

1. **Aumento de datos (*Data Augmentation*) en línea:** genera variaciones sintéticas de las imágenes de entrenamiento en cada época sin alterar el conjunto de validación ni el de prueba. En la corrida regularizada se aplican perturbaciones de color y brillo en espacio HSV (`hsv_h`, `hsv_s`, `hsv_v`), transformaciones geométricas (`degrees`, `translate`, `scale`), volteo horizontal (`fliplr`) —válido gracias a la simetría vertical de las cuatro poses— y composición `mosaic` (que combina cuatro imágenes para forzar al detector a reconocer poses a distintas escalas y contextos, desactivándose en las últimas épocas mediante `close_mosaic`).
2. **Penalización $L_2$ (*Weight Decay*):** agrega un término de penalización proporcional a la norma euclidiana al cuadrado de los pesos ($\frac{\lambda}{2}\lVert w \rVert_2^2$) en la actualización del optimizador (`weight_decay = 0.0005`), restringiendo magnitudes extremas en los parámetros y suavizando la función aprendida.
3. **Normalización por lotes (*Batch Normalization*):** propuesta por Ioffe y Szegedy (2015), normaliza las activaciones intermedias dentro de cada *mini-batch* durante el entrenamiento. En `YOLOv8n`, la *Batch Normalization* forma parte nativa de cada bloque convolucional (`Conv2d + BatchNorm2d + SiLU`), estabilizando la distribución interna de activaciones, permitiendo tasas de aprendizaje más estables y aportando un efecto regularizador ligero en ambas corridas.
4. **Aprendizaje transferido (*Transfer Learning*):** inicializa la red con los pesos preentrenados `yolov8n.pt` (entrenados previamente sobre COCO), reutilizando extractores visuales genéricos de bordes, formas y siluetas humanas en lugar de aprender desde pesos aleatorios, lo cual reduce drásticamente el riesgo de *overfitting* en *datasets* propios.
5. **Paro anticipado (*Early Stopping*):** detiene el entrenamiento cuando la métrica de validación deja de mejorar tras un número fijo de épocas (`patience = 20`), conservando el mejor estado en `best.pt`. A diferencia de arquitecturas tabulares como las de `referencias_clase/05` —donde se monitorea directamente la pérdida de validación (`val_loss`)—, **Ultralytics monitorea el índice compuesto *fitness* de validación**:

$$\text{fitness} = 0.1 \cdot \text{mAP@0.5} + 0.9 \cdot \text{mAP@0.5:0.95}$$

#### Nota técnica sobre *Dropout* (decisión cerrada `R2`)

El método ***Dropout*** (Srivastava et al., 2014) consiste en desactivar aleatoriamente un porcentaje de neuronas durante el entrenamiento para impedir la co-adaptación excesiva de características, principalmente en capas densas (*fully connected*). Sin embargo, en este proyecto se decidió **no utilizar *Dropout*** por una razón arquitectónica y metodológica documentada (`R2` en `specs/spec_ia.md`):

- La arquitectura de detección `YOLOv8n` es completamente convolucional y **no incluye capas de *Dropout*** en su definición estándar.
- En la API de Ultralytics, el hiperparámetro `dropout` únicamente tiene efecto en modelos de **clasificación** (`yolov8n-cls`) y **se ignora silenciosamente** en tareas de detección de objetos.
- Modificar manualmente un archivo `.yaml` arquitectónico para insertar capas de *Dropout* rompería la compatibilidad directa con los pesos preentrenados de `yolov8n.pt` (*Transfer Learning*) e introduciría complejidad innecesaria.

Por lo tanto, el control del sobreentrenamiento se sustenta formalmente en *Data Augmentation* en línea, regularización $L_2$ (`weight_decay`), *Batch Normalization* nativa, *Transfer Learning* y *Early Stopping* por *fitness*.

### 2.5 Formulario oficial de métricas de evaluación

Siguiendo la notación oficial del curso (`referencias_clase/02_metricas_aprendizaje_supervisado.md`), el desempeño de un clasificador se analiza a partir de la **Matriz de Confusión**, comparando las clases reales frente a las predicciones del modelo:

| | **Predicción: Positivo (1)** | **Predicción: Negativo (0)** |
| :--- | :---: | :---: |
| **Real: Positivo (1)** | Verdadero Positivo (**TP**) | Falso Negativo (**FN**, *Error Tipo II*) |
| **Real: Negativo (0)** | Falso Positivo (**FP**, *Error Tipo I*) | Verdadero Negativo (**TN**) |

A partir de estos cuatro conteos, para cada clase evaluada en esquema **uno contra el resto** (*one-vs-rest*) sobre la submatriz $4 \times 4$ de poses, se definen las métricas oficiales:

- **Precisión (*Precision*):** proporción de predicciones positivas que son realmente positivas.

$$\text{Precision} = \frac{\text{TP}}{\text{TP} + \text{FP}}$$

- **Sensibilidad / Exhaustividad (*Recall* / *True Positive Rate*):** proporción de casos positivos reales que el modelo logra detectar.

$$\text{Recall} = \frac{\text{TP}}{\text{TP} + \text{FN}}$$

- **Especificidad (*Specificity* / *True Negative Rate*):** proporción de casos negativos reales correctamente identificados como negativos.

$$\text{Specificity} = \frac{\text{TN}}{\text{TN} + \text{FP}}$$

- **Puntaje F1 (*F1-Score*):** media armónica entre Precisión y Recall.

$$F_1 = 2 \times \frac{\text{Precision} \times \text{Recall}}{\text{Precision} + \text{Recall}} = \frac{2\text{TP}}{2\text{TP} + \text{FP} + \text{FN}}$$

#### Métricas específicas de detección de objetos y ausencia de *Accuracy*

En detección de objetos no basta con acertar la clase: también debe evaluarse la precisión espacial mediante la **Intersección sobre Unión (IoU)** entre la caja predicha $B_p$ y la caja real $B_g$:

$$\text{IoU} = \frac{\text{Área}(B_p \cap B_g)}{\text{Área}(B_p \cup B_g)}$$

Con base en la curva Precisión–Recall obtenida al variar el umbral de confianza se calcula la **Precisión Promedio (AP)** por clase y la **Precisión Promedio Media (`mAP`)** sobre todas las clases:

- **`mAP@0.5`:** promedio de AP entre las 4 clases considerando una detección como válida cuando $\text{IoU} \ge 0.50$.
- **`mAP@0.5:0.95`:** promedio de `mAP` evaluado en 10 umbrales de IoU desde $0.50$ hasta $0.95$ con incrementos de $0.05$ (`0.50, 0.55, ..., 0.95`), métrica mucho más exigente respecto al ajuste fino de la caja.

**¿Por qué no se reporta *Accuracy* ($\frac{\text{TP}+\text{TN}}{\text{TP}+\text{TN}+\text{FP}+\text{FN}}$) en detección de objetos?**  
En una imagen existen infinitas regiones posibles de fondo que no contienen objetos; por ello, el número de **Verdaderos Negativos (`TN`)** de fondo no está acotado de forma natural. Asimismo, calcular *Accuracy* únicamente sobre la submatriz $4 \times 4$ entre clases detectadas ignoraría tanto las omisiones (`FN` hacia `fondo`) como las falsas alarmas (`FP` desde `fondo`). De igual forma, los valores de `Precision` y `Recall` calculados desde la matriz de confusión (generada por Ultralytics a un umbral de confianza fijo por defecto, `conf=0.25`, sin fila/columna de `fondo`) pueden diferir ligeramente de los reportados en `tabla_comparativa.csv` y `metricas_por_clase.csv`, ya que Ultralytics calcula estas últimas en el punto de confianza que maximiza el puntaje $F_1$ global incorporando los errores contra el `fondo`.

---

## 3. Descripción del dataset

### 3.1 Definición de las 4 clases simétricas

El conjunto de datos está compuesto por **4 clases** (dentro del rango oficial de 3 a 8 clases) diseñadas para ser visualmente distintas y **simétricas respecto al eje vertical**, lo que permite aplicar volteo horizontal (*Horizontal Flip* / `fliplr`) durante el entrenamiento y espejeado de cámara en tiempo real (`cv2.flip(frame, 1)`) sin corromper las etiquetas ni invertir la semántica de la pose:

| ID | Clase | Descripción de la pose (cuerpo completo) | Acción en el videojuego |
| :-: | :--- | :--- | :--- |
| `0` | `neutral` | De pie en postura normal, brazos relajados a los costados | Correr normalmente (estado base) |
| `1` | `salto` | De pie con ambos brazos elevados hacia arriba (en "Y" o manos arriba) | Saltar obstáculos bajos (troncos) |
| `2` | `agachado` | En cuclillas, con flexión clara de rodillas y descenso del torso | Deslizarse bajo arcos bajos |
| `3` | `escudo` | De pie con los brazos cruzados en "X" frente al pecho | Activar escudo y romper muros agrietados |

El diseño sustituye el salto físico en el aire por la pose `salto` con brazos arriba para evitar desenfoque por movimiento (*motion blur*) y ambigüedad visual con `neutral`, produciendo siluetas separables para `YOLOv8n`.

### 3.2 Protocolo de captura y diversidad

Para cumplir los requisitos académicos de diversidad de resoluciones, perspectivas, iluminaciones y condiciones de captura, las imágenes originales en `dataset_crudo/` siguen un protocolo estricto:

- **Encuadre:** cuerpo completo visible (desde los pies hasta la cabeza o las manos levantadas en `salto`), con margen superior y lateral suficiente.
- **Cámara principal:** cámara web de laptop a resolución `640×480`, ubicada a una distancia de **2.5 a 3.5 metros** del jugador y a una altura aproximada de **0.9 a 1.1 metros**. Se utiliza el script `vision/captura_dataset.py` (modo cámara con guías de carriles y modo extracción de *frames* de video), guardando las capturas de cámara ya espejeadas para coincidir con la inferencia en vivo.
- **Cobertura espacial:** cada pose se captura en los tres carriles horizontales (izquierda, centro y derecha del cuadro) para evitar sesgos posicionales.
- **Diversidad de fuentes y condiciones:**
  - Al menos **20 %** de las imágenes capturadas con teléfono celular (distinta resolución, lente y perspectiva).
  - Al menos **2 ubicaciones / fondos** diferentes y **2 condiciones de iluminación** (luz natural y luz artificial).
  - Participación de distintos integrantes del equipo con vestimenta variada.
- **Volumen objetivo:** mínimo 30 imágenes originales por clase (120 en total) y meta recomendada de **60–80 imágenes originales por clase** (240–320 en total), más opcionalmente 20–30 imágenes de fondo sin personas para reducir falsos positivos.

**Registro real de la captura (`IA-03`):**
- **Número de participantes:** `3` participantes (integrantes del equipo).
- **Lugares / fondos utilizados:** domicilios de los 3 participantes en distintos cuartos/habitaciones, con múltiples fondos y condiciones de iluminación variadas (iluminación interior estándar, focos apagados, luz tenue y luz baja).
- **Dispositivos empleados:** cámaras web integradas de distintas laptops (`640×480`).
- **Porcentaje real de imágenes capturadas con celular:** `0 %` (todas las capturas se realizaron mediante webcams de laptop). Se documenta de forma transparente esta desviación respecto a la meta inicial de $\ge 20\%$ con celular; la falta de cámara móvil se compensó con la participación de 3 usuarios en 3 domicilios distintos, iluminación variada (incluyendo luz baja/tenue) y *Data Augmentation* de escala, color y geometría durante el entrenamiento regularizado.
- **Composición final del exportado en Roboflow:** `577` imágenes totales distribuidas en `573` instancias etiquetadas y `4` imágenes sin etiqueta (fondo/sin anotación).

### 3.3 Guía de etiquetado y partición en Roboflow

El etiquetado se realiza en **Roboflow** como proyecto de tipo **Object Detection** (formato de exportación **YOLOv8**) siguiendo tres reglas operativas:

1. Una caja delimitadora por persona, ajustada estrechamente a toda la silueta visible (incluyendo brazos elevados en `salto` y silueta comprimida en `agachado`).
2. Descarte de imágenes donde la persona aparezca cortada o tapada en más de un 30 %.
3. Etiquetas escritas exactamente en minúsculas y sin acentos según la tabla de clases (`neutral`, `salto`, `agachado`, `escudo`).

La versión del *dataset* se genera con **partición 70 % entrenamiento (`train`), 20 % validación (`val`) y 10 % prueba (`test`)**, aplicando únicamente el preprocesamiento **Auto-Orient** y **cero aumento de datos *offline* en Roboflow**. De este modo, el conjunto de imágenes originales permanece intacto y todo el aumento de datos ocurre exclusivamente en línea dentro de Ultralytics solo durante la `corrida_regularizada`, garantizando una comparación experimental limpia.

### 3.4 Resumen cuantitativo del dataset

Los conteos exactos extraídos automáticamente de las etiquetas `.txt` en Google Colab mediante `../resultados/resumen_dataset.csv` se resumen a continuación:

| Partición | Clase | Imágenes | Instancias |
| :--- | :--- | :---: | :---: |
| `train` | `neutral` | `106` | `106` |
| `train` | `salto` | `105` | `105` |
| `train` | `agachado` | `90` | `90` |
| `train` | `escudo` | `104` | `104` |
| `val` | `neutral` | `29` | `29` |
| `val` | `salto` | `30` | `30` |
| `val` | `agachado` | `22` | `22` |
| `val` | `escudo` | `30` | `30` |
| `test` | `neutral` | `15` | `15` |
| `test` | `salto` | `16` | `16` |
| `test` | `agachado` | `10` | `10` |
| `test` | `escudo` | `16` | `16` |
| **Total** | `neutral` | `150` | `150` |
| **Total** | `salto` | `151` | `151` |
| **Total** | `agachado` | `122` | `122` |
| **Total** | `escudo` | `150` | `150` |

*Total global del dataset:* `577` imágenes totales (`573` instancias anotadas: `405` en `train`, `111` en `val`, `57` en `test`, más `4` imágenes sin etiqueta). La clase minoritaria (`agachado`, `122` instancias) representa el `80.8 %` de la clase mayoritaria (`salto`, `151`), cumpliendo holgadamente la regla de balanceo ($\ge 70\%$).

![Distribución de instancias por clase y partición](../resultados/distribucion_clases.png)
*Figura 1. Distribución de instancias por clase y partición (`train`, `val`, `test`) generada en `../resultados/distribucion_clases.png`.*

![Ejemplos de etiquetado por clase](../resultados/ejemplos_etiquetado.png)
*Figura 2. Ejemplos representativos de las cuatro clases con sus cajas delimitadoras etiquetadas (`../resultados/ejemplos_etiquetado.png`).*

---

## 4. Metodología

### 4.1 Flujo de trabajo híbrido (Local → Google Colab GPU → Local)

El desarrollo sigue un flujo reproducible dividido en tres etapas:

1. **Preparación local:** captura y curación del *dataset* con `vision/captura_dataset.py`, construcción del *notebook* `notebooks/entrenamiento_yolov8_poses.ipynb` con semilla fija (`SEED = 42`) y desarrollo del servidor de inferencia y del cliente 3D en paralelo.
2. **Entrenamiento y evaluación en Google Colab (GPU):** descarga del *dataset* exportado desde Roboflow (mediante el *Secret* `ROBOFLOW_API_KEY`) o desde respaldo `.zip` en Google Drive, reescritura de `data.yaml` con rutas absolutas y ejecución de las dos corridas experimentales sobre **GPU NVIDIA Tesla T4 (14,913 MiB)** con `Ultralytics 8.4.231` y `PyTorch 2.14.1+cu130` (`YOLOv8n` fusionado: `73` capas, `3,133,436` parámetros, `8.6 GFLOPs`), escribiendo resultados época por época en Google Drive para tolerancia ante desconexiones. Al finalizar, el *notebook* empaqueta los pesos (`models/best.pt`, `models/last.pt`, `models/base/best.pt`, `models/base/last.pt`), los CSV, las gráficas (`dpi=150`) y los archivos YAML en `entrega_colab.zip`.
3. **Despliegue 100 % local y *offline*:** extracción de `entrega_colab.zip` en la raíz del repositorio y ejecución del detector en tiempo real sobre cámara web con GPU local (y respaldo automático en CPU) conectado al juego 3D.

### 4.2 Diseño experimental y parámetros de entrenamiento

Para aislar con rigor el efecto de la regularización frente al sobreentrenamiento, ambas corridas comparten exactamente el mismo modelo preentrenado (`yolov8n.pt`), tamaño de imagen (`imgsz = 640`), tamaño de lote (`batch = 16`), optimizador (`AdamW`, `lr0 = 0.001`), semilla (`seed = 42`, `deterministic = True`) y número máximo de épocas (`epochs = 100`). La única diferencia radica en el bloque de regularización:

| Parámetro | `corrida_base` | `corrida_regularizada` | Técnica asociada |
| :--- | :--- | :--- | :--- |
| `model` | `yolov8n.pt` | `yolov8n.pt` | Aprendizaje transferido (*Transfer Learning*) |
| `epochs` | `100` | `100` | Límite máximo de épocas |
| `patience` | `100` *(paro anticipado desactivado en la práctica)* | **`20`** | *Early Stopping* por *fitness* en validación |
| `optimizer`, `lr0` | `AdamW`, `0.001` | `AdamW`, `0.001` | Optimizador fijo para evitar variación automática |
| `weight_decay` | `0.0` | **`0.0005`** | Regularización $L_2$ |
| `hsv_h`, `hsv_s`, `hsv_v` | `0, 0, 0` | **`0.015, 0.7, 0.4`** | Aumento de datos: matiz, saturación y brillo |
| `degrees`, `translate`, `scale` | `0, 0, 0` | **`5, 0.1, 0.5`** | Aumento de datos: rotación, traslación y escala |
| `fliplr` | `0.0` | **`0.5`** | Aumento de datos: espejo horizontal |
| `mosaic`, `close_mosaic` | `0.0, 0` | **`1.0, 10`** | Aumento de datos: mosaico (desactivado últimas 10 épocas) |
| `mixup` | `0.0` | `0.0` | Desactivado en ambas corridas |
| `imgsz`, `batch`, `seed`, `deterministic` | `640, 16, 42, True` | `640, 16, 42, True` | Reproducibilidad y resolución de entrada |
| *Batch Normalization* | Nativa de `YOLOv8n` | Nativa de `YOLOv8n` | Presente de fábrica en toda la arquitectura |

Los hiperparámetros completos registrados automáticamente por Ultralytics para cada experimento se conservan en [hiperparametros_base.yaml](../resultados/hiperparametros_base.yaml) y [hiperparametros_regularizada.yaml](../resultados/hiperparametros_regularizada.yaml).

**Justificación metodológica de la exclusión de *Dropout* (`R2`):** tal como se detalló en el apartado 2.4, no se incluye el parámetro `dropout` en la tabla anterior ni en las llamadas a `.train()` porque la red de detección `YOLOv8n` carece de capas *Dropout* y Ultralytics descarta dicho argumento fuera de modelos de clasificación (`yolov8n-cls`). Insertar capas manuales modificaría la arquitectura base e invalidaría los pesos preentrenados de `yolov8n.pt`.

### 4.3 Arquitectura de inferencia en tiempo real e integración WebSocket

El sistema en vivo opera mediante dos procesos desacoplados ejecutados en la misma máquina, comunicados por un contrato único (`specs/contrato_websocket.md`):

```text
Webcam (640×480, espejeada)
  └──► Python (vision/inferencia_ws.py): OpenCV + YOLOv8n (models/best.pt)
          ├── Frame texto (JSON, 9 campos) ──► ws://localhost:8765 ──► Cliente 3D (Three.js, 60 FPS)
          └── Frame binario (JPEG 320×240 cada 3 frames) ───────────► Overlay PiP + Calibración
```

#### Módulo de visión (`vision/inferencia_ws.py` / `26b_IASC_PF_JosueZarateMijares.py`)
- Captura a `640×480` (`CAP_MSMF` en Windows a `30 FPS` con respaldo a `CAP_DSHOW`, `CAP_PROP_BUFFERSIZE = 1` y descarte de 3 frames iniciales de arranque del driver) y espejeado horizontal (`cv2.flip(frame, 1)`), de modo que moverse hacia la derecha frente a la cámara incremente `x`.
- Ejecuta inferencia en GPU CUDA (o respaldo automático en CPU) con `imgsz = 640`, `conf = 0.5`, `agnostic_nms = True` y precisión estándar FP32 (en pruebas locales con Ultralytics 8.4 sobre GTX 1660 Ti, FP32 resultó más rápido que `half=True`: `16.54 ms` vs `20.74 ms`, además de evitar advertencias de deprecación), realizando un calentamiento inicial previo al bucle.
- Si existen múltiples detecciones en cuadro, selecciona únicamente la caja delimitadora de **mayor área (`w · h`)** (correspondiente al jugador principal frente a la cámara).
- Emite un mensaje JSON de **9 campos** por cada frame procesado (`clase`, `x`, `y`, `w`, `h`, `conf`, `fps`, `detected`, `timestamp`) mediante `websockets.broadcast`, además de un frame binario JPEG (`320×240`, calidad `70`, aprox. 10–20 KB) cada `3` frames procesados para el overlay *Picture-in-Picture* sin penalizar el hilo principal del navegador con codificación Base64.

#### Cliente 3D (`juego/`) y estabilización del control
El juego se sirve localmente en `http://localhost:8000` mediante HTML, CSS y JavaScript con Three.js 100 % *offline*. El módulo `juego/js/entrada.js` aplica dos filtros temporales y espaciales para traducir los datos crudos de detección en acciones fluidas sin parpadeos:

1. **Histéresis de carriles (`x`):** los límites nominales entre los tres carriles están en `L1 = 1/3` y `L2 = 2/3`, con un margen de histéresis `H = 0.05`. Un cambio hacia el carril izquierdo requiere `x < 0.283`, hacia el derecho `x > 0.717`, y para volver al centro desde un extremo se exige superar `0.383` (desde la izquierda) o bajar de `0.617` (desde la derecha), eliminando oscilaciones en los bordes.
2. **Suavizado temporal (*debouncing*):** una nueva pose solo se confirma tras recibir `CONFIG.framesDebounce` (`3` por defecto, reducible a `2` si es necesario) frames consecutivos con la misma `clase` y `detected: true`.
3. **Resiliencia y respaldo:** reconexión automática progresiva (`1 s → 2 s → 4 s → 5 s`), invalidación de datos antiguos a los `500 ms` (`SIN_DATOS`), pausa automática si el jugador sale de cuadro por más de `2000 ms`, y control completo por teclado siempre activo como respaldo.

#### Presupuesto teórico de latencia (objetivo `< 150 ms`)

| Etapa del flujo en tiempo real | Tiempo estimado / medido |
| :--- | :---: |
| Captura de cámara (`CAP_MSMF`, `30 FPS`, espera entre cuadros) | `≈ 16 ms` *(ciclo total cámara: `33.3 ms`)* |
| Inferencia `YOLOv8n` en GPU local (`GTX 1660 Ti`, `imgsz = 640`, FP32) | `16.90 ms` *(promedio medido)* |
| Transmisión por WebSocket en `localhost` | `< 1 ms` |
| *Debouncing* de 3 frames a 30 FPS en el juego *(≈ 67 ms con 2 frames)* | `≈ 100 ms` |
| Espera al siguiente frame de renderizado a 60 FPS | `≤ 17 ms` |
| **Latencia total estimada (gesto → acción en pantalla)** | **`≈ 135–150 ms`** |

---

## 5. Resultados y análisis comparativo

> **Nota de trazabilidad:** Todos los valores numéricos de las tablas de este apartado provienen de los artefactos exportados en `../resultados/` tras ejecutar el entrenamiento en Colab (`IA-06`) y las pruebas locales (`IA-09` / `JUEGO-07`).

### 5.1 Comparativa global en entrenamiento, validación y prueba (`test`)

La siguiente tabla concentra las métricas registradas en `../resultados/tabla_comparativa.csv` evaluando el mejor *checkpoint* (`best.pt`) de cada corrida sobre el conjunto `test`:

| `corrida` | `epocas_ejecutadas` | `mejor_epoca` | `precision` | `recall` | `f1` | `map50` | `map50_95` | `train_box_loss_final` | `val_box_loss_final` | `brecha_box_loss` | `tiempo_entrenamiento_min` | `ms_inferencia` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `corrida_base` | `100` | `80` | `0.9913` | `0.9981` | `0.9947` | `1.0000` | `0.9555` | `0.0147` | `0.2428` | `0.2282` | `5.77` | `4.13` |
| `corrida_regularizada` | `100` | `98` | `0.9962` | `0.9858` | `0.9910` | `1.0000` | `0.9734` | `0.3068` | `0.3228` | `0.0160` | `5.61` | `4.73` |

### 5.2 Curvas de entrenamiento vs. validación

Las curvas de pérdida de caja (`box_loss`), pérdida de clasificación (`cls_loss`) y progresión de `mAP@0.5` obtenidas de los archivos `results.csv` se muestran en las figuras 3, 4 y 5:

![Curvas Train vs. Val - Corrida base](../resultados/curvas_base.png)
*Figura 3. Evolución de `box_loss` y `cls_loss` en entrenamiento y validación para `corrida_base` (`../resultados/curvas_base.png`).*

![Curvas Train vs. Val - Corrida regularizada](../resultados/curvas_regularizada.png)
*Figura 4. Evolución de `box_loss` y `cls_loss` en entrenamiento y validación para `corrida_regularizada` (`../resultados/curvas_regularizada.png`).*

![Comparativa directa entre corridas](../resultados/comparativa_corridas.png)
*Figura 5. Comparativa directa de `val/box_loss` y `mAP@0.5` en validación entre `corrida_base` y `corrida_regularizada` (`../resultados/comparativa_corridas.png`).*

### 5.3 Desempeño por clase y matrices de confusión en `test`

#### Métricas por clase de Ultralytics (`corrida_regularizada`)
Valores registrados en `../resultados/metricas_por_clase.csv`:

| `clase` | `precision` | `recall` | `f1` | `ap50` | `ap50_95` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `neutral` | `1.0000` | `0.9431` | `0.9707` | `1.0000` | `1.0000` |
| `salto` | `0.9952` | `1.0000` | `0.9976` | `1.0000` | `0.9838` |
| `agachado` | `0.9930` | `1.0000` | `0.9965` | `1.0000` | `0.9744` |
| `escudo` | `0.9966` | `1.0000` | `0.9983` | `1.0000` | `0.9354` |

#### Matrices de confusión en `test`
Las matrices están orientadas con **filas = clase real** y **columnas = predicción**, incluyendo la fila/columna de `fondo`:

![Matriz de confusión en test - Corrida base](../resultados/matriz_confusion_base.png)
*Figura 6. Matriz de confusión en el conjunto `test` para `corrida_base` (`../resultados/matriz_confusion_base.png`).*

![Matriz de confusión en test - Corrida regularizada](../resultados/matriz_confusion_regularizada.png)
*Figura 7. Matriz de confusión en el conjunto `test` para `corrida_regularizada` (`../resultados/matriz_confusion_regularizada.png`).*

#### Métricas uno-contra-el-resto desde la submatriz $4 \times 4$ (`corrida_regularizada`)
Valores calculados a partir de la submatriz sin `fondo` siguiendo las fórmulas de `referencias_clase/02_metricas_aprendizaje_supervisado.md` (`../resultados/metricas_matriz_confusion.csv`):

| `clase` | `tp` | `fp` | `fn` | `tn` | `precision` | `recall` | `specificity` | `f1` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `neutral` | `15` | `0` | `0` | `42` | `1.0000` | `1.0000` | `1.0000` | `1.0000` |
| `salto` | `16` | `0` | `0` | `41` | `1.0000` | `1.0000` | `1.0000` | `1.0000` |
| `agachado` | `10` | `0` | `0` | `47` | `1.0000` | `1.0000` | `1.0000` | `1.0000` |
| `escudo` | `16` | `0` | `0` | `41` | `1.0000` | `1.0000` | `1.0000` | `1.0000` |

### 5.4 Ejemplos visuales de detección en `test` y operación en tiempo real

![Ejemplos de detección en el conjunto de prueba](../resultados/ejemplos_deteccion.png)
*Figura 8. Cuadrícula de predicciones del modelo final (`corrida_regularizada/weights/best.pt`, `conf >= 0.5`) sobre imágenes del conjunto `test` (`../resultados/ejemplos_deteccion.png`).*

![Capturas de detección en tiempo real](../resultados/captura_tiempo_real.png)
*Figura 9. Evidencia de detección local en tiempo real frente a cámara web mostrando las cuatro poses corporales (`../resultados/captura_tiempo_real.png`).*

![Juego 3D funcionando con overlay PiP](../resultados/captura_juego_pip.png)
*Figura 10. Partida real en el cliente 3D (`http://localhost:8000`) controlado mediante `models/best.pt`, mostrando el HUD conectado y el overlay Picture-in-Picture (`../resultados/captura_juego_pip.png`).*

### 5.5 Análisis comparativo guiado (sobreentrenamiento y brecha Train–Val)

Con base en los resultados obtenidos en las secciones 5.1 a 5.3, se responde al protocolo de análisis del experimento:

1. **Comportamiento de las curvas en `corrida_base` (`curvas_base.png`):**  
   Desde las primeras ~15 épocas se observa una separación marcada entre entrenamiento y validación: `train/box_loss` desciende de manera continua hasta alcanzar `0.0147` en la época 100 (memorización progresiva del conjunto de entrenamiento), mientras que `val/box_loss` se estanca alrededor de `0.24` (`0.2428` al final, alcanzando su mejor *fitness* en la época `80`). Un patrón análogo ocurre en `cls_loss`, donde entrenamiento cae prácticamente a cero mientras validación permanece en torno a `~0.20`.
2. **Actuación del *Early Stopping* en `corrida_regularizada` (`curvas_regularizada.png`):**  
   Según `../resultados/tabla_comparativa.csv`, se ejecutaron las `100` épocas (`epocas_ejecutadas = 100`) y la mejor época por *fitness* fue `mejor_epoca = 98`. Como `patience = 20` solo detiene el entrenamiento si transcurren 20 épocas sin mejora en validación, el paro anticipado no se disparó porque la corrida regularizada siguió mejorando hasta la época 98 (aprovechando también la desactivación del mosaico en la época 90 mediante `close_mosaic = 10`, punto donde ambas curvas convergen con claridad).
3. **Cambio en la brecha de generalización (`brecha_box_loss`):**  
   La regularización redujo drásticamente la brecha `val_box_loss_final − train_box_loss_final` de **`0.2282`** en `corrida_base` (`0.2428 − 0.0147`) a **`0.0160`** en `corrida_regularizada` (`0.3228 − 0.3068`), lo que representa una **reducción del 93.0 % en la brecha Train–Val**. Asimismo, en `cls_loss` de la corrida regularizada la pérdida de validación se mantiene ligeramente por debajo de la de entrenamiento debido al aumento de datos en línea aplicado únicamente sobre `train`.
4. **Análisis de errores por clase (`metricas_por_clase.csv` y `matriz_confusion_regularizada.png`):**  
   En la submatriz $4 \times 4$ sobre `test`, ambas corridas lograron **57/57 clasificaciones correctas** entre poses (`0` confusiones entre `neutral`, `salto`, `agachado` y `escudo`; `Precision = 1.0`, `Recall = 1.0`, `Specificity = 1.0`, `F1 = 1.0` por clase). En las métricas continuas de Ultralytics (`metricas_por_clase.csv`), todas las clases alcanzaron `AP@0.5 = 1.0000`, siendo `escudo` la de menor `AP@0.5:0.95` (`0.9354`) y `neutral` la de menor `Recall` en el umbral global (`0.9431`). Donde sí se observa una diferencia sustancial entre corridas es en los **falsos positivos sobre el `fondo`** (fila `fondo` en las matrices de confusión con umbral por defecto `conf=0.25`): `corrida_base` generó **31 falsos positivos desde `fondo`** (`neutral=14`, `salto=12`, `agachado=2`, `escudo=3`), mientras que `corrida_regularizada` los redujo a **10** (`neutral=1`, `salto=3`, `agachado=2`, `escudo=4`), una **reducción del 67.7 %** en falsas alarmas de fondo.
5. **Cumplimiento del umbral objetivo en `test` (`mAP@0.5 >= 0.80`):**  
   La `corrida_regularizada` superó ampliamente el criterio (`mAP@0.5 = 1.0000 >= 0.80`) y elevó `mAP@0.5:0.95` de **`0.9555`** (base) a **`0.9734`** (+`0.0179`), mejorando además la precisión global (`0.9962` vs `0.9913`) con tiempo de entrenamiento equivalente (`5.61 min` vs `5.77 min` en Tesla T4).

### 5.6 Rendimiento en tiempo real en máquina local (`IA-09`)

Las mediciones de latencia y tasa de cuadros por segundo ejecutadas en local mediante `vision/inferencia_ws.py --weights models/best.pt --medir 300` (`../resultados/rendimiento_local.csv`, `../resultados/validacion_local.md` y `../juego/NOTAS_CALIBRACION.md`) son las siguientes:

- **Hardware de prueba (GPU / cámara):** Laptop Windows con GPU **NVIDIA GeForce GTX 1660 Ti** (`torch 2.5.1+cu121`, `CUDA disponible: True`) y cámara web integrada (`640×480`, `CAP_MSMF`, `30 FPS`).
- **Promedio de tiempo de inferencia (`ms_inferencia`):** `16.90` ms *(percentil 95: `24.91` ms; capacidad teórica de inferencia pura ≈ `59.2 FPS`)*.
- **Promedio de tiempo de ciclo completo (`ms_ciclo`):** `33.33` ms en estado estable (frames 16–300, acoplado a la entrega nativa de `30 Hz` de la webcam).
- **FPS promedio medidos (`fps`):** `29.7` FPS globales sobre los 300 frames y **`30.12` FPS** en estado estable *(mediana `30.1` FPS, percentil 95: `32.5` FPS; criterio de aceptación en GPU: $\ge 30\text{ FPS}$)*.
- **Comportamiento del juego 3D en Three.js (`JUEGO-07`):** En la prueba en vivo con `models/best.pt` (`../resultados/captura_juego_pip.png`), el cliente web funcionó con fluidez usando los parámetros por defecto de `juego/js/config.js` (`limitesCarril = [1/3, 2/3]`, `margenHisteresis = 0.05`, `framesDebounce = 3`), mostrando el indicador `"Cámara conectada"` en verde y el overlay PiP activo (`24.8 FPS` en el instante capturado). *(Nota: durante esa partida no se activó la tecla `F` de depuración en el navegador, por lo que no se registró la lectura numérica de FPS internos del renderizador WebGL).*
- **Estabilidad de poses a 2.5–3.5 m y observaciones:** En `../resultados/captura_tiempo_real.png`, las cuatro poses superaron el umbral `conf >= 0.5` (`neutral = 0.94`, `salto = 0.91`, `agachado = 0.95`, `escudo = 0.93`) manteniéndose estables sin parpadeos en los tres carriles.

### 5.7 Enlaces y artefactos del repositorio

- **Código fuente en GitHub:** https://github.com/Kaput550/ProyectoFinalIA
- **Notebook de entrenamiento (con salidas):** `notebooks/entrenamiento_yolov8_poses.ipynb`
- **Modelo final entrenado:** `models/best.pt` (`26b_IASC_PF_JosueZarateMijares.py` para inferencia)

---

## 6. Conclusiones

### 6.1 Conclusiones técnicas de diseño e integración

1. **Idoneidad de la detección de objetos para interfaces corporales:** la formulación del problema como detección multiclase con `YOLOv8n` en lugar de clasificación global permitió aprovechar simultáneamente la coordenada horizontal `x` de la caja delimitadora y la etiqueta de clase para gobernar dos dimensiones independientes de juego (carril y acción) en una única inferencia por cuadro.
2. **Simetría de clases y coherencia entre captura, entrenamiento e inferencia:** definir cuatro poses simétricas (`neutral`, `salto`, `agachado`, `escudo`) permitió habilitar `fliplr = 0.5` en entrenamiento y espejeado horizontal en tiempo real (`cv2.flip(frame, 1)`) sin introducir inconsistencias geométricas, evitando además el desenfoque de saltos físicos reales.
3. **Desacoplamiento y control de latencia:** la separación entre el servidor de visión en Python y el cliente 3D en Three.js a través de WebSocket (`ws://localhost:8765`), usando JSON ligero para telemetría, JPEG binario `320×240` para el overlay *Picture-in-Picture*, histéresis de carriles (`H = 0.05`) y *debouncing* temporal (`3` frames), establece una arquitectura limpia, 100 % *offline* y compatible con un presupuesto teórico de latencia inferior a `150 ms`.

### 6.2 Conclusiones cuantitativas sobre el entrenamiento y desempeño en vivo

- **Efecto de la regularización y control del *overfitting* (`IA-06`):** La introducción de aumento de datos en línea y `weight_decay = 0.0005` redujo la brecha Train–Val (`brecha_box_loss`) en un **93.0 %** (de `0.2282` a `0.0160`), elevó `mAP@0.5:0.95` en `test` de `0.9555` a **`0.9734`** y disminuyó en un **67.7 %** los falsos positivos provenientes del fondo (de `31` a `10` detecciones espurias en `conf = 0.25`).
- **Desempeño por clase y robustez ante el fondo:** En el conjunto `test` (`57` instancias), el modelo regularizado alcanzó **`1.0000` de Precision, Recall, Specificity y F1** en las cuatro clases sobre la submatriz $4 \times 4$ (sin confusión entre poses) y `AP@0.5 = 1.0000` en todas las clases. Asimismo, se documentó con transparencia la ausencia de capturas con celular (`0 %`, usando únicamente webcams de laptop en 3 domicilios e iluminaciones variadas), punto a reforzar en futuras iteraciones junto con imágenes negativas adicionales de fondo.
- **Validación en tiempo real (`IA-09` / `JUEGO-07`):** En la GPU local (`NVIDIA GeForce GTX 1660 Ti`) bajo `CAP_MSMF` y precisión estándar FP32, `YOLOv8n` alcanzó **`16.90 ms`** promedio de inferencia (~59.2 FPS teóricos) y **`30.12 FPS`** estables (`29.7 FPS` promedio global en 300 frames, `p95: 32.5 FPS`), permitiendo controlar el juego 3D de forma fluida en los tres carriles a 2.5–3.5 m con confianzas de `0.91` a `0.95` y sin ajustes sobre los valores por defecto de `CONFIG`.

---

## 7. Referencias

Cabello, R., & colaboradores de Three.js. (2024). *Three.js — JavaScript 3D Library* [Documentación de software]. https://threejs.org/docs/

Goodfellow, I., Bengio, Y., & Courville, A. (2016). *Deep Learning*. MIT Press. https://www.deeplearningbook.org/

Ioffe, S., & Szegedy, C. (2015). Batch Normalization: Accelerating deep network training by reducing internal covariate shift. En *Proceedings of the 32nd International Conference on Machine Learning (ICML)* (Vol. 37, pp. 448–456). PMLR. https://proceedings.mlr.press/v37/ioffe15.html

Jocher, G., Chaurasia, A., & Qiu, J. (2023). *Ultralytics YOLOv8* [Software y documentación técnica]. GitHub / Ultralytics. https://github.com/ultralytics/ultralytics

Material de Apoyo del Curso IASC. (2026). *Métricas de Aprendizaje Supervisado (`Supervised_Learning_metrics.pdf` / `02_metricas_aprendizaje_supervisado.md`)*. Documento de referencia de clase.

Redmon, J., Divvala, S., Girshick, R., & Farhadi, A. (2016). You Only Look Once: Unified, real-time object detection. En *Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition (CVPR)* (pp. 779–788). IEEE. https://doi.org/10.1109/CVPR.2016.91

Roboflow. (2024). *Roboflow Documentation: Object Detection, Dataset Management & YOLOv8 Export* [Documentación de plataforma]. https://docs.roboflow.com/

Srivastava, N., Hinton, G., Krizhevsky, A., Sutskever, I., & Salakhutdinov, R. (2014). Dropout: A simple way to prevent neural networks from overfitting. *Journal of Machine Learning Research*, 15(56), 1929–1958. https://jmlr.org/papers/v15/srivastava14a.html
