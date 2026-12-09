# AGENTS.md — Guía Maestra para Agentes de IA y Equipo de Desarrollo

> **INSTRUCCIÓN OBLIGATORIA PARA AGENTES DE IA:**
> Antes de proponer código, crear archivos, ejecutar comandos o responder cómo avanzar, **lee este archivo `AGENTS.md` completo**. Este proyecto se desarrolla estrictamente bajo **Spec-Driven Development (SDD)** y varios compañeros del equipo **no conocen SDD**, por lo que tu rol no es solo programar, sino **orientar y guiar activamente al usuario a través de las especificaciones (`specs/`) y sus dependencias**.

> **¿Eres compañero del equipo y es tu primera vez aquí?**
> Si tu herramienta de IA no carga `AGENTS.md` de forma automática, inicia tu chat copiando y pegando esto:
> *"Lee completo el archivo `AGENTS.md` de este repositorio, explícame brevemente en qué estado está el proyecto y guíame paso a paso para trabajar en una tarea."*

---

## 1. Resumen del Proyecto y Qué es Spec-Driven Development (SDD)

### 1.1 ¿Qué estamos construyendo?
El proyecto final de la materia de **Inteligencia Artificial** consiste en un **detector de objetos multiclase en tiempo real (`YOLOv8n`) entrenado con un dataset propio de 4 poses corporales** (`neutral`, `salto`, `agachado`, `escudo`), conectado por **WebSocket local** a un **videojuego 3D tipo *Endless Runner* ambientado en un Templo Antiguo** (HTML + JS + Three.js en el navegador):
1. **La posición horizontal (`x`) de la caja detectada (*bounding box*)** controla en qué carril corre el personaje (izquierdo, centro o derecho).
2. **La clase detectada (pose de cuerpo completo)** activa la acción del personaje (correr, saltar, deslizarse o activar escudo).

### 1.2 Regla de Oro de Prioridad
* **Prioridad #1 (Lo que se evalúa académicamente):** El detector de IA (`YOLOv8n`), el protocolo de dataset, el experimento comparativo contra *overfitting* (`corrida_base` vs. `corrida_regularizada`), las métricas, el entregable `26b_IASC_PF_JosueZarateMijares.py` y el reporte `26b_IASC_PF_JosueZarateMijares.pdf` ([`specs/spec_ia.md`](./specs/spec_ia.md)).
* **Prioridad #2 (Demostración visual):** El juego 3D ([`specs/spec_juego.md`](./specs/spec_juego.md)) es un *plus* interactivo para demostrar el detector en vivo. Debe ser fluido (60 FPS), limpio y 100 % offline, sin sobre-ingeniería. Si falta tiempo, se recorta el juego, jamás la evaluación de IA ni el reporte.

### 1.3 ¿Cómo funciona Spec-Driven Development (SDD) en este repositorio?
En lugar de pedirle a la IA que improvise código desde cero en cada sesión, **todo el diseño técnico, las reglas y la lista exacta de tareas ya están escritos y acordados dentro de la carpeta [`specs/`](./specs/)**:
* Un **Spec (Especificación)** es el plano maestro del módulo: define decisiones cerradas, estructura de archivos, formato de datos y una lista numerada de tareas (`IA-01` a `IA-12` y `JUEGO-01` a `JUEGO-07`).
* Cada tarea del spec define explícitamente: **quién la hace** (`Agente` vs. `Humano`), **qué la bloquea** (`Bloqueada por`), **qué desbloquea**, **qué archivos entrega** y su **criterio de aceptación** verificable.
* **Ningún agente inventa arquitecturas, librerías, rutas ni campos JSON fuera del spec.** Si algún detalle debe cambiar, primero se acuerda con el usuario y se actualiza el documento en `specs/`, y solo después se modifica el código.

---

## 2. Protocolo Obligatorio de Guía para Compañeros (Modo Mentor SDD)

Muchos integrantes del equipo llegan al repositorio para colaborar sin haber usado antes *Spec-Driven Development*. **Todo agente de IA debe seguir estas 4 reglas de interacción en cada sesión:**

### 2.1 Al iniciar sesión o cuando un compañero pregunte "¿qué hago?" / "¿cómo ayudo?"
1. **Da una explicación inicial corta y amigable (máximo 5–6 líneas)** explicando:
   * Qué es el proyecto (Detector de poses `YOLOv8n` en Python + Juego 3D *Endless Runner* en Three.js unidos por WebSocket).
   * Qué son los **specs** en [`specs/`](./specs/): los documentos donde ya están diseñadas y listadas todas las tareas del proyecto (`spec_ia.md` para IA/reporte, `spec_juego.md` para el juego 3D y `contrato_websocket.md` para la conexión entre ambos), además de [`referencias_clase/`](./referencias_clase/) con el estilo de código del profesor.
2. **Inspecciona el estado real del repositorio** (revisa qué carpetas y archivos existen actualmente y `git status` / `git log`) antes de sugerir tareas. **No asumas** que algo está hecho o pendiente sin mirar el disco.
3. **Muestra qué tareas están desbloqueadas ahora mismo** para que el compañero elija (distinguiendo tareas que programa el `Agente` con su supervisión vs. tareas prácticas de `Humano` como grabar fotos o correr Colab).

### 2.2 Cuando el compañero pida implementar o avanzar en una tarea específica
Antes de escribir código o ejecutar pasos:
1. **Lee la sección completa de esa tarea en su spec correspondiente** (y las lecturas obligatorias asociadas, como `referencias_clase/INDICE_REFERENCIAS.md` o `specs/contrato_websocket.md`).
2. **Contextualiza al compañero en lenguaje claro:**
   * Indica el ID exacto de la tarea (ej. `IA-07` o `JUEGO-02`) y en qué archivo de `specs/` está definida.
   * Explica en 3–4 líneas **qué hace esa tarea, por qué está diseñada así en el spec y qué archivos va a crear o modificar**.
3. **Verifica dependencias y bloqueos (`Bloqueada por`) de forma estricta:**
   * Comprueba en el repositorio si los entregables de las tareas previas existen y cumplen sus criterios.
   * **SI LA TAREA ESTÁ BLOQUEADA:** **Detente antes de generar código incompleto o roto.** Explícale claramente al compañero:
     1. *Que la tarea está bloqueada* y que **así está diseñado intencionalmente en el spec**.
     2. *Por qué está bloqueada* (qué tarea previa o insumo falta, por ejemplo: *"La tarea `IA-09` está bloqueada en `specs/spec_ia.md` porque requiere `models/best.pt`, el cual se obtiene al completar `IA-06` entrenando el notebook en Google Colab, además del servidor `IA-08`"*).
     3. *Cómo avanzar sin quedarse trabado:* ofrece ejecutar primero la tarea prerrequisito (si es de `Agente`, como `IA-01`) **o** usar los mecanismos de **desbloqueo en paralelo** diseñados en el spec (ver sección 4.3, como `simulador_ws.py` o `--weights yolov8n.pt`).
   * **SI ES UNA TAREA DE `Humano`** (`IA-03`, `IA-04`, `IA-06`, `IA-09`, `IA-12`, `JUEGO-07`): actúa como **guía interactivo paso a paso**, explicándole exactamente qué hacer, qué parámetros cuidar (ej. 20 % fotos con celular en `IA-03`, **cero aumento de datos en Roboflow** en `IA-04`, montar Drive en `IA-06`) y cómo validar que quedó bien.

### 2.3 Durante la implementación
* Trabaja **una tarea del spec a la vez**; no mezcles 4 tareas en un solo cambio masivo sin validar.
* Menciona brevemente de dónde salen las decisiones clave para educar al compañero sobre el proyecto (ej. *"Según `specs/contrato_websocket.md` §5, mandamos los frames de cámara en binario JPEG 320×240 cada 3 frames en vez de Base64 para no bajar los 60 FPS del juego"*).

### 2.4 Al terminar una tarea
1. **Ejecuta (o guía al compañero para ejecutar) el Criterio de Aceptación** exacto listado en el spec para esa tarea. Ninguna tarea se da por terminada si no pasa su criterio de aceptación.
2. **Informa qué sigue:** dile qué tarea quedó lista y **qué nuevas tareas se acaban de desbloquear** según la columna `Desbloquea` del spec.

---

## 3. Mapa de Recursos y Jerarquía de Fuentes de Verdad

### 3.1 Documentos del repositorio (qué es cada uno y cuándo leerlo)

| Ruta | Rol y Contenido | Estado | Cuándo DEBE leerlo el agente |
| :--- | :--- | :--- | :--- |
| [`AGENTS.md`](./AGENTS.md) | Este documento: guía operativa, reglas SDD y protocolo de acompañamiento al equipo. | Fuente operativa | **Siempre al inicio de cada sesión.** |
| [`26b_IASC_PF.pdf`](./26b_IASC_PF.pdf) | Enunciado oficial del profesor: requisitos del dataset (3–8 clases, diversidad), modelo base (`YOLOv8n.pt`), análisis contra *overfitting*, 7 apartados del reporte, formato de nombres y entregables. | **Solo lectura** (Fuente de verdad académica) | Al redactar el reporte (`IA-11`) o validar requisitos de entrega (`IA-10`, `IA-12`). |
| [`OBJETIVO_PROYECTO.md`](./OBJETIVO_PROYECTO.md) | Visión general acordada por el equipo: concepto del *Endless Runner* de Templo Antiguo, justificación de detección vs. clasificación, las 4 poses simétricas y metas de rendimiento. | Fuente de verdad conceptual | Para entender el contexto general y redactar la introducción/planteamiento (`IA-11`). |
| [`specs/spec_ia.md`](./specs/spec_ia.md) | **Spec Principal (Prioridad Alta):** guardrails de Python/IA, dataset, flujo híbrido Local → Colab → Local, diseño experimental (`corrida_base` vs. `corrida_regularizada`), tareas `IA-01`..`IA-12`, artefactos de `resultados/`, riesgos (`R1`..`R9`) y pendientes (`P1`..`P6`). | **Fuente de verdad técnica (IA y Reporte)** | **Obligatorio** antes de tocar cualquier tarea `IA-*`, script Python, notebook o reporte. |
| [`specs/contrato_websocket.md`](./specs/contrato_websocket.md) | **Contrato de Interfaz único** entre Python (servidor `ws://localhost:8765`) y Navegador (cliente `http://localhost:8000`): JSON de 9 campos, JPEG binario `320x240`, espejeado horizontal, presupuesto de latencia (< 150 ms), reconexión y fuentes intercambiables. | **Fuente de verdad de integración** | **Obligatorio** antes de trabajar en `IA-07`, `IA-08`, `IA-10`, `JUEGO-04`, `JUEGO-05` o `JUEGO-06`. |
| [`specs/spec_juego.md`](./specs/spec_juego.md) | **Spec Secundario (Demo 3D):** reglas de simplicidad 100 % offline, estructura de `juego/`, histéresis de carriles, *debouncing* de poses, teclado de respaldo, obstáculos, pantallas, objeto `CONFIG` y tareas `JUEGO-01`..`JUEGO-07`. | **Fuente de verdad técnica (Juego 3D)** | **Obligatorio** antes de tocar cualquier archivo dentro de `juego/` o tarea `JUEGO-*`. |
| [`referencias_clase/INDICE_REFERENCIAS.md`](./referencias_clase/INDICE_REFERENCIAS.md) | Índice y reglas de estilo extraídas de los ejemplos oficiales del profesor (`SEED = 42`, `device`, cero sobre-ingeniería, gráficas y métricas de clase). | **Solo lectura (Consulta obligatoria)** | **Obligatorio antes de escribir cualquier script Python, celda de notebook, métrica o gráfica.** |
| [`referencias_clase/01_regresion_lineal_ols.md`](./referencias_clase/01_regresion_lineal_ols.md) .. [`05_red_neuronal_tabular_churn_pytorch.md`](./referencias_clase/05_red_neuronal_tabular_churn_pytorch.md) | Ejemplos del profesor en Markdown: `02` (fórmulas oficiales de métricas), `03` (semilla, `device`, logs, checkpoints), `05` (curvas Train vs. Val, *Early Stopping* y matriz de confusión con `sns.heatmap`). | **Solo lectura** | Según indique `INDICE_REFERENCIAS.md` (especialmente `02`, `03` y `05` para `IA-05`, `IA-08` e `IA-11`). |

> **Regla sobre archivos de solo lectura:** Nunca modifiques ni borres archivos dentro de `referencias_clase/` ni `26b_IASC_PF.pdf`.

### 3.2 Estructura completa del repositorio (actual + objetivo de los specs)

Todos los archivos que se vayan creando en las tareas deben respetar **exactamente** estas rutas y nombres (definidos en [`specs/spec_ia.md`](./specs/spec_ia.md) §4 y [`specs/spec_juego.md`](./specs/spec_juego.md) §4):

```text
ProyectoFinalIA/
├── AGENTS.md                                  # Guía maestra para agentes y compañeros (este archivo)
├── 26b_IASC_PF.pdf                            # Enunciado oficial del proyecto final (solo lectura)
├── OBJETIVO_PROYECTO.md                       # Visión y decisiones generales confirmadas
├── specs/                                     # Especificaciones SDD (fuentes de verdad técnicas)
│   ├── contrato_websocket.md                  # Interfaz única Python (Visión) <-> JS (Juego)
│   ├── spec_ia.md                             # Spec principal: tareas IA-01 a IA-12
│   └── spec_juego.md                          # Spec secundario: tareas JUEGO-01 a JUEGO-07
├── referencias_clase/                         # Ejemplos y fórmulas del profesor (solo lectura)
│   ├── INDICE_REFERENCIAS.md                  # Lectura obligatoria antes de programar Python/IA
│   ├── 01_regresion_lineal_ols.md
│   ├── 02_metricas_aprendizaje_supervisado.md # Fórmulas oficiales de métricas
│   ├── 03_perceptron_and_pytorch.md           # Plantilla de semilla, device y checkpoints
│   ├── 04_mlp_regresion_senoidal_pytorch.md
│   └── 05_red_neuronal_tabular_churn_pytorch.md # Plantilla Train/Val y sns.heatmap
│
│   # --- Carpetas y archivos que se crean a partir de IA-01 y JUEGO-01 ---
├── notebooks/
│   └── entrenamiento_yolov8_poses.ipynb       # Generado en local (IA-05), ejecutado en Colab GPU (IA-06)
├── vision/
│   ├── captura_dataset.py                     # Captura webcam / extracción de frames de video (IA-02)
│   ├── simulador_ws.py                        # Servidor WS simulado sin cámara ni modelo (IA-07)
│   └── inferencia_ws.py                       # Cámara + YOLOv8n + servidor WS en tiempo real (IA-08)
├── juego/                                     # Cliente web 3D 100 % offline (JUEGO-01..06)
│   ├── index.html
│   ├── styles.css
│   ├── libs/
│   │   └── three.module.js                    # (+ three.core.js si Three.js >= r171)
│   └── js/
│       ├── config.js                          # Único objeto CONFIG con todos los parámetros ajustables
│       ├── main.js                            # Bucle 60 FPS, estados de pantalla y puntaje
│       ├── entrada.js                         # Teclado + cliente WS, histéresis, debouncing, reconexión
│       ├── escena.js                          # Corredor infinito del templo, luces y personaje (4 estados)
│       ├── obstaculos.js                      # Obstáculos (4 tipos), reliquias y colisiones AABB
│       ├── ui.js                              # 5 pantallas, HUD, overlay PiP e indicador WS
│       └── audio.js                           # Sonidos sintetizados con Web Audio API
├── models/
│   ├── best.pt                                # Modelo final entrenado (corrida_regularizada, IA-06)
│   ├── last.pt
│   └── base/
│       ├── best.pt                            # Modelo de corrida_base para comparación (IA-06)
│       └── last.pt
├── resultados/                                # CSVs, gráficas PNG (dpi=150) y YAMLs de Colab y pruebas locales
├── reporte/
│   └── reporte_borrador.md                    # Borrador completo de los 7 apartados (IA-11)
├── dataset_crudo/                             # Fotos originales por clase (IGNORADO EN GIT)
├── requirements.txt                           # Dependencias Python multiplataforma (IA-01)
├── README.md                                  # Documentación de instalación, uso y resultados (IA-01 / IA-10)
├── .gitignore                                 # Ignora dataset_crudo/, runs/, .venv/, __pycache__/, *.zip (IA-01)
└── 26b_IASC_PF_JosueZarateMijares.py          # Script entregable oficial autocontenido (IA-10)
```

---

## 4. Tablero Maestro de Tareas, Bloqueos y Desbloqueo en Paralelo

> **Nota para el agente:** Esta tabla es un mapa de orientación rápida. Antes de ejecutar cualquier tarea, **abre siempre el spec correspondiente** para leer todos sus requisitos y su criterio de aceptación completo.

### 4.1 Tareas del Módulo de IA (`specs/spec_ia.md`)

| ID | Tarea | Quién | Bloqueada por (y por qué) | Desbloqueo / Notas clave |
| :--- | :--- | :--- | :--- | :--- |
| **`IA-01`** | Estructura de carpetas, `requirements.txt`, `.gitignore`, `README.md` inicial | `Agente` | **Nada** *(punto de arranque)* | Desbloquea **todas** las demás tareas del repositorio. |
| **`IA-02`** | Script `vision/captura_dataset.py` (modo webcam espejeada + modo video) | `Agente` | `IA-01` (requiere carpeta `vision/` y dependencias) | Acelera la captura del equipo para `IA-03`. |
| **`IA-03`** | Capturar 60–80 fotos/clase (mín. 30) en `dataset_crudo/` (≥ 20 % celular) | `Humano` | `IA-02` *(opcional: también se puede capturar a mano)* | **Camino crítico humano #1.** Cuidar cuerpo completo, ≥ 2 fondos/luces y 3 carriles. |
| **`IA-04`** | Crear cuenta y etiquetar en **Roboflow** (*Object Detection*, 70/20/10, **sin aumento**) | `Humano` | `IA-03` (requiere imágenes capturadas) | **Camino crítico humano #2.** Solo *Auto-Orient*, formato YOLOv8. |
| **`IA-05`** | Notebook `notebooks/entrenamiento_yolov8_poses.ipynb` completo | `Agente` | `IA-01` + lectura de `referencias_clase/` | **No requiere esperar el dataset:** se valida en local con 1 época en CPU (`coco8`). |
| **`IA-06`** | Ejecutar notebook en **Google Colab con GPU** y traer `entrega_colab.zip` | `Humano` | `IA-04` (dataset etiquetado) e `IA-05` (notebook listo) | **Camino crítico humano #3.** Produce `models/best.pt` y artefactos en `resultados/`. |
| **`IA-07`** | Simulador `vision/simulador_ws.py` (automático e `--interactivo`) | `Agente` | `IA-01` y `contrato_websocket.md` | **Desbloqueador clave:** permite probar todo el juego sin cámara ni `best.pt`. |
| **`IA-08`** | Servidor real `vision/inferencia_ws.py` (webcam + YOLO + WebSocket) | `Agente` | `IA-01` y `contrato_websocket.md` | **No requiere esperar `best.pt`:** tiene modo prueba automático con `--weights yolov8n.pt`. |
| **`IA-09`** | Validación local con `models/best.pt` (`--medir 300` + capturas en vivo) | `Humano` *(+ Agente)* | `IA-06` (requiere `models/best.pt`) e `IA-08` (servidor) | Verifica ≥ 30 FPS en GPU y detección estable de las 4 poses a 2.5–3.5 m. |
| **`IA-10`** | Generar `26b_IASC_PF_JosueZarateMijares.py` autocontenido, `README.md` final y push | `Agente` + `Humano` | `IA-09` (requiere `inferencia_ws.py` validado con `best.pt`) | El `.py` no debe importar módulos locales del repo; debe correr por sí solo. |
| **`IA-11`** | Borrador del reporte `reporte/reporte_borrador.md` (7 apartados) | `Agente` | `IA-06` (resultados Colab) e `IA-09` (FPS locales) | **Adelanto parcial:** apartados 1, 2 y 4 pueden redactarse desde que termina `IA-05`. |
| **`IA-12`** | Publicar en **Mendeley Data**, insertar enlaces finales y exportar PDF oficial | `Humano` | `IA-04`, `IA-10`, `IA-11` | Verificar enlaces (GitHub, Colab, Mendeley) en ventana de incógnito. |

### 4.2 Tareas del Módulo de Juego 3D (`specs/spec_juego.md`)

| ID | Tarea | Quién | Bloqueada por (y por qué) | Desbloqueo / Notas clave |
| :--- | :--- | :--- | :--- | :--- |
| **`JUEGO-01`** | Base web offline (`index.html`, `styles.css`, `config.js`, `main.js`, `libs/three.*`) | `Agente` | `IA-01` (carpeta `juego/`) | Si el agente no tiene internet para bajar Three.js, guiar al humano para copiarlo a `juego/libs/`. |
| **`JUEGO-02`** | Escena 3D del templo, corredor infinito, personaje (4 estados) y 3 carriles (`escena.js`) | `Agente` | `JUEGO-01` | Se prueba de inmediato con teclado a ~60 FPS. |
| **`JUEGO-03`** | 4 tipos de obstáculos, reliquias, colisiones AABB y puntuación (`obstaculos.js`) | `Agente` | `JUEGO-02` | Garantizar que nunca se genere una fila imposible de esquivar. |
| **`JUEGO-04`** | Entrada unificada teclado + WebSocket, histéresis, *debouncing* y reconexión (`entrada.js`) | `Agente` | `JUEGO-01` y `contrato_websocket.md` | Puede desarrollarse en paralelo a `JUEGO-02`/`03` y probarse con `IA-07` (`simulador_ws.py`). |
| **`JUEGO-05`** | 5 pantallas (incl. Calibración), HUD, overlay PiP, pausa automática y `audio.js` | `Agente` | `JUEGO-03` y `JUEGO-04` | Sin archivos `.mp3` externos (todo sintetizado con Web Audio API). |
| **`JUEGO-06`** | Integración completa sin `best.pt` (`simulador_ws.py` + `yolov8n.pt` con cámara real) | `Agente` + `Humano` | `IA-07`, `JUEGO-05` (e `IA-08` para la prueba con cámara) | Registra ajustes de carriles/histéresis en `juego/NOTAS_CALIBRACION.md`. |
| **`JUEGO-07`** | Prueba real final jugando con el cuerpo y `models/best.pt` (100 % offline) | `Humano` | `IA-09` (`best.pt` validado) y `JUEGO-06` | Genera 2–3 capturas del juego con overlay PiP en `resultados/` para el reporte. |

### 4.3 Cómo funciona el Desbloqueo en Paralelo (Fuentes WebSocket Intercambiables)
El proyecto está diseñado en [`specs/contrato_websocket.md`](./specs/contrato_websocket.md) §8 para que **nadie del equipo quede bloqueado** esperando a que terminen de tomarse las fotos o de entrenarse `best.pt` en Colab. El juego consume siempre `ws://localhost:8765` sin importar cuál de estas 3 fuentes esté corriendo detrás:
1. **Sin cámara y sin modelo (`python vision/simulador_ws.py`):** Emite las 4 poses, los 3 carriles y frames JPEG sintéticos (en automático o controlados por teclado con `--interactivo`). Permite construir y probar **todo el juego hasta `JUEGO-06`**.
2. **Con cámara real y sin modelo propio (`python vision/inferencia_ws.py --weights yolov8n.pt`):** Usa el modelo preentrenado COCO, detecta la clase `person` y la envía como `clase: "neutral"` con su coordenada `x` real. Permite probar FPS reales, espejo, iluminación y cambio físico de carriles antes de entrenar en Colab.
3. **Sistema final (`python vision/inferencia_ws.py --weights models/best.pt`):** Usa el detector entrenado con las 4 poses del equipo (`IA-09` y `JUEGO-07`).

---

## 5. Guardrails Técnicos y Estándares de Código (No Negociables)

### 5.1 Reglas para Python, Visión, Notebook y Reporte (`specs/spec_ia.md` §2)
1. **Lectura previa obligatoria de `referencias_clase/`:** Antes de escribir cualquier script Python o celda de notebook, lee [`referencias_clase/INDICE_REFERENCIAS.md`](./referencias_clase/INDICE_REFERENCIAS.md) y aplica los patrones de:
   * [`02_metricas_aprendizaje_supervisado.md`](./referencias_clase/02_metricas_aprendizaje_supervisado.md): nombres y fórmulas exactas de Precision, Recall, Specificity, F1-Score y Matriz de Confusión (TP, FP, FN, TN).
   * [`03_perceptron_and_pytorch.md`](./referencias_clase/03_perceptron_and_pytorch.md): bloque de semilla, detección de dispositivo y guardado de pesos.
   * [`05_red_neuronal_tabular_churn_pytorch.md`](./referencias_clase/05_red_neuronal_tabular_churn_pytorch.md): gráficas de 2 paneles (`figsize=(12, 5)`) comparando Entrenamiento vs. Validación y matriz de confusión con `sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', cbar=False)`.
2. **Cero sobre-ingeniería (estilo del profesor):** Escribir scripts directos y funciones claras con constantes de configuración al inicio del archivo. Prohibido crear jerarquías complejas de clases, *factories*, inyección de dependencias o frameworks innecesarios.
3. **Librerías permitidas:** Únicamente `ultralytics>=8.3`, `torch`, `opencv-python`, `numpy`, `pandas`, `matplotlib`, `seaborn`, `scikit-learn` y `websockets>=12` (más `roboflow` exclusivamente dentro de Colab para descargar el dataset). No agregues paquetes extra sin justificarlo primero en `specs/spec_ia.md`.
4. **Reproducibilidad y dispositivo en todo script/notebook de IA:**
   * Fijar siempre `SEED = 42` en `random`, `numpy`, `torch` y `torch.cuda` (`cudnn.deterministic = True`, `cudnn.benchmark = False`), y pasar `seed=42, deterministic=True` en Ultralytics.
   * Detectar dispositivo automáticamente: `device = torch.device("cuda" if torch.cuda.is_available() else "cpu")` e imprimirlo en consola en español.
5. **Clases e IDs inmutables:** Siempre en minúsculas, sin acentos y en este orden exacto (`0..3`):
   `CLASES = ["neutral", "salto", "agachado", "escudo"]`.
6. **Transposición de la matriz de confusión de Ultralytics:** `metrics.confusion_matrix.matrix` en Ultralytics tiene filas = Predicción y columnas = Real. **Siempre transpón la matriz** y conviértela a `int` antes de graficarla y calcular métricas para que **filas = Real y columnas = Predicción**, respetando la convención vista en clase (referencias `02` y `05`).
7. **Decisiones técnicas cerradas (NO revertir ni contradecir):**
   * **Es Detección de Objetos, NO Clasificación:** Siempre usar `yolov8n.pt` (detección), nunca `yolov8n-cls.pt`. En Roboflow el proyecto debe ser de tipo *Object Detection*.
   * ***Dropout* queda fuera de las corridas (Decisión `R2` cerrada en `spec_ia.md`):** En Ultralytics, el parámetro `dropout` solo funciona en modelos de clasificación y se ignora silenciosamente en detección (`yolov8n` no tiene capas `Dropout`). **No pases `dropout=...` en el código ni afirmes en el reporte que se aplicó Dropout**; el reporte explica este hecho técnico con honestidad y apoya el análisis de regularización en *Data Augmentation*, `weight_decay`, *Batch Normalization* (nativa), *Transfer Learning* y *Early Stopping*.
   * **Prohibido inventar datos en el reporte:** Todo número escrito en `reporte/reporte_borrador.md` o `README.md` debe salir de un archivo real en `resultados/`. Si un experimento aún no se corre, escribe `[PENDIENTE]`.
8. **Idioma:** Todo comentario, log en consola (`f-strings` con `:.4f` en métricas), título, eje y leyenda de gráfica debe estar en **español**.

### 5.2 Reglas del Contrato WebSocket (`specs/contrato_websocket.md`)
* **Endpoint único:** `ws://localhost:8765` (unidireccional: servidor Python → cliente navegador; usar `websockets.broadcast` y firma moderna de `websockets>=12`: `async def handler(ws):` con un solo argumento).
* **Espejeado obligatorio antes de inferir:** Aplicar `cv2.flip(frame, 1)` sobre el frame `640x480` **antes** de pasarlo a `YOLOv8n` (y también al guardar fotos desde webcam en `captura_dataset.py`), de modo que moverse físicamente a la derecha aumente `x` hacia `1.0`.
* **Dos tipos de frame WebSocket separados (sin campo `type`):**
  1. **Frame de texto (JSON a ≥ 30 Hz):** Siempre incluye los **9 campos exactos**: `clase`, `x`, `y`, `w`, `h`, `conf`, `fps`, `detected`, `timestamp` (cuando `detected` es `false`, `clase` es `null` y las coordenadas/confianza son `0.0`).
  2. **Frame binario (JPEG crudo a ~10–15 Hz, 1 de cada 3 frames):** Bytes JPEG `320x240` (`JPEG_QUALITY = 70`), **jamás Base64 dentro del JSON** (evita bloquear el hilo principal del navegador y protege los 60 FPS).
* **Separación de responsabilidades:** Python envía detecciones crudas (eligiendo la caja de mayor área `w * h` con `agnostic_nms=True`); **toda** la histéresis de carriles y el *debouncing* de poses viven en el navegador (`juego/js/entrada.js`).

### 5.3 Reglas del Juego 3D (`specs/spec_juego.md`)
* **100 % offline y sin herramientas de compilación:** HTML + CSS + JavaScript nativo (ES Modules) + copia local de Three.js en `juego/libs/` (atención: en Three.js `r171+`, `three.module.js` importa `./three.core.js`, por lo que ambos archivos deben estar en `juego/libs/`). Nada de `npm`, Vite, Webpack, CDNs, modelos `.glb` externos ni archivos `.mp3`.
* **Configuración centralizada:** Todo umbral o parámetro ajustable (`urlWs`, `limitesCarril`, `margenHisteresis`, `framesDebounce`, velocidades, tiempos) vive exclusivamente en `CONFIG` dentro de `juego/js/config.js`.
* **Teclado siempre activo:** Las teclas (`←/→` o `A/D`, `↑/W/Espacio`, `↓/S`, `E`, `P`, `Enter`, `F`) funcionan en todo momento como respaldo sin *debouncing*, incluso en modo cámara.

---

## 6. Entorno de Desarrollo y Comandos Frecuentes

### 6.1 Configuración local en Windows (PowerShell)
* **Python recomendado:** `3.10` a `3.12` dentro de un entorno virtual (`.venv`).
* **Atención con GPU / CUDA en Windows (`R6` y `P4` de `spec_ia.md`):** En Windows, `pip install ultralytics` instala por defecto `torch` **solo para CPU**. Si la laptop cuenta con GPU NVIDIA dedicada:
  1. Instalar **primero** `torch` y `torchvision` con el índice CUDA oficial de PyTorch (ej. `pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121` acorde al driver instalado).
  2. Instalar después el resto de dependencias: `pip install -r requirements.txt`.
  3. Verificar siempre con:
     ```powershell
     python -c "import torch; print('CUDA disponible:', torch.cuda.is_available(), '| Dispositivo:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')"
     ```

### 6.2 Comandos de operación y prueba rápida

```powershell
# 1. Capturar imágenes para el dataset desde webcam (espejeada con guías de carril) o desde video
python vision/captura_dataset.py --clase salto --cantidad 40 --intervalo 0.5
python vision/captura_dataset.py --clase salto --video ruta_video.mp4 --cada 10

# 2. Correr el simulador WebSocket (sin cámara ni modelo best.pt)
python vision/simulador_ws.py
python vision/simulador_ws.py --interactivo

# 3. Verificar en consola que el servidor WebSocket cumple el contrato (Ctrl+C para salir)
python -m websockets ws://localhost:8765

# 4. Correr servidor de inferencia real en modo prueba (con yolov8n.pt COCO) o modo final (con best.pt)
python vision/inferencia_ws.py --weights yolov8n.pt --ventana
python vision/inferencia_ws.py --weights models/best.pt --ventana

# 5. Medir rendimiento local durante 300 frames (genera resultados/rendimiento_local.csv para IA-09)
python vision/inferencia_ws.py --weights models/best.pt --medir 300

# 6. Levantar el juego 3D en local (los ES Modules requieren servidor HTTP, no abrir con doble clic file://)
python -m http.server 8000 --directory juego
# Luego abrir en Chrome o Edge: http://localhost:8000
```

---

## 7. Colaboración en Equipo, Git, Secretos y Pendientes Abiertos

### 7.1 Higiene de Git y Seguridad
* **Jamás subir secretos ni API Keys:** `ROBOFLOW_API_KEY` nunca se escribe en código, notebooks ni Markdown; en Google Colab se lee exclusivamente desde *Secrets* con `userdata.get("ROBOFLOW_API_KEY")`.
* **Archivos que NO van a Git (`.gitignore`):** `dataset_crudo/` (las imágenes crudas van a Roboflow y Mendeley Data, no a GitHub), `runs/`, `.venv/`, `__pycache__/` y archivos `.zip` pesados (`entrega_colab.zip` se descomprime en la raíz para poblar `models/` y `resultados/`, pero el `.zip` no se versiona).
* **Trabajo entre varios compañeros/agentes:** Antes de modificar un archivo existente, léelo completo y verifica si otro compañero ya avanzó esa tarea. Respeta `specs/contrato_websocket.md` como frontera estricta para que quienes trabajen en `vision/` y quienes trabajen en `juego/` nunca se rompan mutuamente el código.

### 7.2 Pendientes conocidos del proyecto (`specs/spec_ia.md` §14)
Si encuentras estos valores pendientes en los specs o en el código, **no son errores**; guíalos así con el equipo:
* **`P1` (Nombre oficial en entregables) — RESUELTO:** `26b_IASC_PF_JosueZarateMijares.pdf` y `26b_IASC_PF_JosueZarateMijares.py`.
* **`P2` (Uso de *Dropout*) — RESUELTO:** Se deja fuera del código por arquitectura de `yolov8n` detección y se explica en el reporte (`R2`).
* **`P3` (Cuenta y proyecto de Roboflow) — PENDIENTE HASTA `IA-04`:** Mientras no se cree el proyecto en Roboflow, el notebook mantiene `ROBOFLOW_WORKSPACE = "<definir>"` y `ROBOFLOW_PROYECTO = "<definir>"` (y soporta `FUENTE_DATASET = "drive_zip"` como respaldo).
* **`P4` (Modelo exacto de GPU local) — PENDIENTE HASTA `IA-09`:** Todo el código Python debe funcionar tanto en GPU (`cuda`) como en `cpu` automáticamente.
* **`P5` (`corrida_desde_cero` sin Transfer Learning):** Opcional, solo si sobra tiempo de GPU en Colab; no bloquea ninguna tarea.

### 7.3 Definición de Terminado (*Definition of Done*) para cualquier Agente
Una tarea **solo** está terminada cuando:
1. Cumple al 100 % su sección en `specs/spec_ia.md` o `specs/spec_juego.md` (y `specs/contrato_websocket.md` si aplica).
2. Respeta las convenciones de `referencias_clase/INDICE_REFERENCIAS.md` (si incluye Python, métricas o gráficas).
3. Se ejecutó y aprobó su **Criterio de Aceptación** concreto.
4. El agente le explicó claramente al compañero qué se hizo, cómo se verificó y qué tareas quedaron desbloqueadas para el siguiente paso.
