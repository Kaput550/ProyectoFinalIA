# Objetivo del Proyecto: Runner 3D Controlado por Visión por Computadora (YOLOv8)

> **Propósito de este documento:** Definir la visión, el alcance y las decisiones confirmadas del proyecto final de Inteligencia Artificial (basado en [26b_IASC_PF.pdf](./26b_IASC_PF.pdf)). Este documento funciona como fuente de verdad (*source of truth*) para generar la especificación técnica formal bajo un enfoque de **Spec-Driven Development** junto con los documentos de contexto adicionales.

---

## 1. Visión General

Desarrollar un **videojuego 3D tipo *Endless Runner* ambientado en un Templo Antiguo** (inspirado en *Temple Run*) controlado **en tiempo real mediante visión por computadora**, utilizando un **detector de objetos multiclase entrenado con un dataset personalizado** (`YOLOv8n`).

El diseño del juego integra de forma nativa **las dos salidas fundamentales de un detector de objetos**:
1. **Localización espacial (*bounding box*):** la posición horizontal (`x`) del cuerpo del jugador en cámara controla el carril en el que corre el personaje.
2. **Clasificación multiclase:** la pose corporal detectada activa las acciones del personaje.

Esto justifica técnica y lúdicamente el uso de **detección de objetos** frente a un clasificador de imágenes simple, brindando una experiencia interactiva física, responsiva y divertida.

---

## 2. Concepto y Alcance del Videojuego (*Endless Runner 3D — Templo Antiguo*)

### 2.1. Género, Perspectiva y Estética
* **Género:** *Endless Runner* arcade de 3 carriles con velocidad y dificultad progresivas.
* **Perspectiva:** Tercera persona (cámara detrás del corredor), alineada con los movimientos físicos del jugador frente a la cámara.
* **Ambientación:** Templo antiguo / ruinas en la selva (corredores de piedra, antorchas, vegetación, iluminación cálida, reliquias/monedas y obstáculos temáticos).

### 2.2. Mecánicas de Control
* **Movimiento lateral (Carriles Izquierdo / Centro / Derecho):**
  * Controlado por la coordenada horizontal normalizada (`x`) del centro del *bounding box* detectado.
  * Incluirá zonas de **histéresis / margen muerto** entre carriles para evitar cambios erráticos cuando el jugador esté cerca del borde entre dos zonas.
* **Acciones por clase (Poses):**
  * Cada clase del modelo `YOLOv8n` corresponde a una acción/estado dentro del juego.
  * Incluirá **suavizado temporal (*debouncing*)** (requerir detección consistente durante 2–3 *frames* consecutivos) para evitar falsos disparos por parpadeos momentáneos.

### 2.3. Alcance Funcional y Experiencia de Usuario
* **Pantallas del juego:**
  1. **Inicio:** Título, selección de modo (Cámara / Teclado) y acceso a calibración.
  2. **Calibración rápida:** Vista de cámara con guías de los 3 carriles para verificar encuadre de cuerpo completo y que el modelo detecte correctamente antes de iniciar.
  3. **Juego activo:** Escenario 3D procedural, HUD de puntuación/distancia/reliquias/estado del escudo y overlay de cámara.
  4. **Game Over:** Puntaje final, mejor marca local y reinicio rápido.
* **Sistemas de juego:**
  * Generación procedural de obstáculos diseñados específicamente para las 4 clases.
  * Sistema de puntuación por distancia recorrida y recolección de reliquias/monedas.
  * Mecánica de escudo activo para atravesar/romper muros agrietados.
  * Efectos de sonido (sintetizados o locales) para salto, deslizamiento, escudo, recolección y colisión.
* **Soporte para desarrollo y demostración:**
  * **Overlay de visión en tiempo real (*Picture-in-Picture*):** Recuadro en una esquina del juego mostrando la cámara en vivo con *bounding boxes*, clase detectada, confianza y FPS.
  * **Modo de respaldo con teclado:** Control total del juego mediante teclado para pruebas rápidas sin cámara durante el desarrollo.

---

## 3. Definición de Clases (4 Clases Simétricas)

Se implementarán **4 clases** (dentro del rango obligatorio de 3 a 8 clases indicado en las instrucciones). Todas las poses son **visualmente simétricas** y generan siluetas claramente diferenciables:

| # | Clase | Pose del Jugador (Cuerpo Completo) | Acción en el Juego | Obstáculo / Uso Asociado |
| :-: | :--- | :--- | :--- | :--- |
| 1 | `neutral` | De pie en posición normal, brazos relajados | Correr normalmente | Estado base (reduce falsos positivos en reposo) |
| 2 | `salto` | Brazos elevados hacia arriba (en "Y" o manos arriba) | Saltar | Troncos, fosos, bloques o trampas bajas |
| 3 | `agachado` | Agachado / en cuclillas (flexión clara de rodillas y descenso de torso) | Deslizarse por el suelo | Arcos bajos de piedra, ramas, vigas altas |
| 4 | `escudo` | Brazos cruzados en "X" frente al pecho | Activar escudo / embestir | Muros agrietados rompibles o trampas que solo se atraviesan con escudo |

### Justificación Técnica del Diseño de Clases
* **Compatibilidad con *Data Augmentation*:** Al ser poses simétricas respecto al eje vertical, se puede aplicar *Horizontal Flip* (espejo) durante el entrenamiento sin corromper las etiquetas.
* **Sin *motion blur* ni ambigüedad:** Sustituir el salto físico en el aire por `brazos_arriba` evita imágenes borrosas y confusiones con `neutral`.
* **Alta separabilidad visual para `YOLOv8n`:** Cada clase modifica claramente la silueta y la relación de aspecto (`ancho / alto`) del *bounding box*, favoreciendo un `mAP` alto y una convergencia rápida.

---

## 4. Protocolo del Dataset, Entrenamiento y Evaluación de IA

### 4.1. Protocolo de Captura y Dataset Personalizado
* **Encuadre:** **Cuerpo completo** (cabeza a pies), dejando margen superior para los brazos elevados (`salto`) y margen lateral para desplazarse entre los 3 carriles.
* **Distancia y colocación de cámara:** Entre **2.5 y 3.5 metros** frente a la webcam de la laptop, colocada sobre una superficie a una altura aproximada de **0.9–1.1 metros** (altura de cintura/pecho).
* **Volumen de imágenes:**
  * **Mínimo base:** 30 imágenes originales por clase (120 originales $\rightarrow$ ~480 con *Data Augmentation* $\times 4$).
  * **Objetivo recomendado:** **60–80 imágenes originales por clase** (240–320 originales $\rightarrow$ ~1,000+ tras *Data Augmentation*), capturadas rápidamente extrayendo *frames* de videos cortos entre los integrantes del equipo para mejorar la generalización en el salón de clases.
* **Diversidad:** Variación en resoluciones, perspectivas, iluminación, fondos, vestimenta y personas.
* **Etiquetado:** Cajas delimitadoras (*bounding boxes*) en formato YOLO mediante **Roboflow** o herramienta local equivalente, con partición balanceada (*train / val / test*).

### 4.2. Modelo, Entrenamiento en la Nube y Despliegue Local
* **Modelo base:** `YOLOv8n.pt` mediante **Aprendizaje Transferido (*Transfer Learning*)**.
* **Flujo de entrenamiento y portabilidad:**
  * El entrenamiento se realizará en **Google Colab** aprovechando aceleración por **GPU en la nube**.
  * El modelo entrenado se exportará/descargará como archivo portátil de pesos (`best.pt`, ~6 MB) para ejecutarse de forma **100% local** en la laptop con GPU dedicada durante las pruebas y la presentación.

### 4.3. Experimentos de Regularización y Análisis de *Overfitting*
Para cumplir con el requisito de *aplicar y analizar* técnicas contra el sobreentrenamiento, se ejecutarán y compararán **2 corridas de entrenamiento**:
1. **Corrida Base (Referencia):** `YOLOv8n.pt` con *Data Augmentation* desactivado/mínimo y sin *weight decay*.
2. **Corrida Regularizada (Modelo Final):** `YOLOv8n.pt` con *Data Augmentation* completo (*horizontal flip*, brillo/contraste, escala, traslación, mosaico), *weight decay*, *Batch Normalization* (nativo de la arquitectura) y *Early Stopping*.

> *Dropout* queda fuera: la arquitectura de detección `YOLOv8n` no tiene capas *Dropout* y Ultralytics solo aplica ese parámetro a modelos de clasificación. El reporte lo explica (ver `specs/spec_ia.md`, riesgo R2).

* **Evaluación del desempeño:** Comparación de curvas de entrenamiento y validación (*box loss*, *cls loss*, *dfl loss*), `Precision`, `Recall`, `mAP@0.5`, `mAP@0.5:0.95`, matriz de confusión, ejemplos visuales de detección y rendimiento en tiempo real (FPS).

---

## 5. Arquitectura Conceptual y Requisitos No Funcionales

### 5.1. Arquitectura Desacoplada
```mermaid
flowchart LR
    CAM["Webcam (640x480)"] --> PY["Módulo de Visión (Python)<br/>OpenCV + YOLOv8n (best.pt)"]
    PY -->|"WebSocket local (JSON: clase, x, y, w, h, conf, fps)"| WEB["Módulo de Juego 3D (Navegador)<br/>HTML + JS + Three.js"]
    WEB --> UI["Render 3D (60 FPS) + HUD + Overlay de Cámara"]
```

1. **Módulo de Visión / Inferencia (Python):** Captura video con OpenCV, ejecuta inferencia local con `best.pt` y expone un servidor **WebSocket local (`localhost`)** que transmite detecciones (y el stream anotado para el overlay) con baja latencia.
2. **Módulo de Juego 3D (Web — HTML/JS + Three.js):** Consume el WebSocket, aplica *debouncing* e histéresis de carriles, y renderiza el *Endless Runner* 3D del Templo Antiguo con respaldo por teclado.

### 5.2. Requisitos No Funcionales
* **Hardware objetivo de ejecución:** Laptop con buena CPU y GPU dedicada (con soporte de respaldo en CPU).
* **Rendimiento de inferencia (YOLO):** $\ge 30\text{ FPS}$ en tiempo real.
* **Rendimiento del juego 3D:** $60\text{ FPS}$ constantes en el navegador.
* **Latencia gesto $\rightarrow$ acción en pantalla:** $< 150\text{ ms}$ (incluyendo suavizado temporal de 2–3 *frames*).
* **Resolución de captura de cámara:** `640x480` (óptima para inferencia rápida en `YOLOv8n`).
* **Autonomía:** Operación **100% local y offline** durante la demostración en clase.

---

## 6. Entregables Académicos Requeridos

De acuerdo con [26b_IASC_PF.pdf](./26b_IASC_PF.pdf) (fecha límite indicada: **miércoles 09 de diciembre**, previo al examen):

* **Reporte en PDF** (`26b_IASC_PF_NombreCompleto.pdf`) con todos los apartados solicitados: introducción, marco teórico, descripción del dataset, metodología, resultados y análisis comparativo, conclusiones y referencias.
* **Código fuente completo** (`26b_IASC_PF_NombreCompleto.py` y repositorio completo en **GitHub**).
* **Modelo entrenado** (`best.pt`).
* **Dataset y/o modelo publicado en Mendeley Data** (con enlace en el reporte).
* **Enlace a Google Colab** de entrenamiento con permisos de visualización habilitados.

---

## 7. Siguientes Pasos (Transición a Spec-Driven Development)

Con todas las decisiones clave cerradas en este documento, los siguientes artefactos a construir en la fase de **Spec** serán:
1. **Especificación del Protocolo de Comunicación (WebSocket):** Esquema JSON exacto de mensajes entre el módulo de visión en Python y el cliente 3D en Three.js.
2. **Especificación del Módulo de Visión y Dataset:** Scripts de captura/extracción de frames, configuración de entrenamiento en Colab (Corrida Base vs. Corrida Regularizada) y pipeline de inferencia local.
3. **Especificación del Juego 3D:** Diseño detallado de entidades, física de carriles/salto/deslizamiento/escudo, generador procedural de obstáculos, calibración y UI.
