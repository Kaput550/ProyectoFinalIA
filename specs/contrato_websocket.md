# Contrato: Comunicación WebSocket Visión ↔ Juego

Documento compartido entre [`spec_ia.md`](./spec_ia.md) (servidor, Python) y [`spec_juego.md`](./spec_juego.md) (cliente, navegador). Es la única interfaz entre ambos módulos: si algo no está aquí, ninguno de los dos lados puede depender de ello. **Cualquier cambio se hace primero en este documento** y después en ambos lados.

## 1. Objetivo

Que el módulo de visión le diga al juego, en cada frame procesado, **dónde está el jugador** (bounding box) y **qué pose tiene** (clase), y que le mande una vista de la cámara para el overlay *Picture-in-Picture*, sin que eso baje la inferencia de 30 FPS ni el juego de 60 FPS.

## 2. Decisiones ya tomadas

| Tema | Decisión |
|---|---|
| Transporte | WebSocket local sin TLS (`ws://`), solo `localhost`. Sin autenticación. |
| Puerto | **8765** (el juego se sirve aparte por HTTP en el puerto 8000). |
| Dirección | Unidireccional: servidor → cliente. El servidor ignora cualquier mensaje que reciba. |
| Tipos de mensaje | **Texto** = detección en JSON. **Binario** = frame JPEG para el overlay. No hace falta un campo `type`: el tipo de frame WebSocket los distingue. |
| Espejo | El servidor aplica `cv2.flip(frame, 1)` antes de inferir. Moverse a la derecha frente a la cámara hace que `x` aumente. |
| Coordenadas | Normalizadas a `[0, 1]` respecto al frame espejeado de 640×480. |
| Detecciones por mensaje | Exactamente una (la del jugador) o ninguna. |
| Lógica de juego | El servidor **no** aplica histéresis, *debouncing* ni mapeo a carriles. Manda datos crudos; el juego decide. |
| Librerías | Servidor: `websockets` (≥ 12, `asyncio`). Cliente: API nativa `WebSocket` del navegador. |

## 3. Conexión

| Elemento | Valor |
|---|---|
| URL | `ws://localhost:8765` |
| Host de escucha | `127.0.0.1` (argumento `--host`) |
| Puerto | `8765` (argumento `--port`) |
| Clientes simultáneos | Varios (juego + herramienta de prueba). Se envía lo mismo a todos con `websockets.broadcast`. |
| Origen del juego | `http://localhost:8000` (`python -m http.server 8000` dentro de `juego/`) |

## 4. Mensaje de detección (frame de texto, JSON)

Se manda uno **por cada frame procesado**, así que su frecuencia es la del bucle de inferencia (≥ 30 por segundo con GPU).

Con jugador detectado:

```json
{"clase": "salto", "x": 0.482, "y": 0.515, "w": 0.240, "h": 0.680, "conf": 0.914, "fps": 38.4, "detected": true, "timestamp": 1765264800123}
```

Sin jugador detectado:

```json
{"clase": null, "x": 0.0, "y": 0.0, "w": 0.0, "h": 0.0, "conf": 0.0, "fps": 39.1, "detected": false, "timestamp": 1765264800156}
```

| Campo | Tipo | Valores | Significado |
|---|---|---|---|
| `clase` | string \| null | `"neutral"`, `"salto"`, `"agachado"`, `"escudo"` o `null` | Clase de la detección elegida. Minúsculas, sin acentos, idéntica a los nombres de `data.yaml`. `null` si `detected` es `false`. |
| `x` | number | `[0, 1]` | Centro horizontal de la caja: `((x1 + x2) / 2) / 640`. |
| `y` | number | `[0, 1]` | Centro vertical de la caja: `((y1 + y2) / 2) / 480`. |
| `w` | number | `[0, 1]` | Ancho de la caja: `(x2 - x1) / 640`. |
| `h` | number | `[0, 1]` | Alto de la caja: `(y2 - y1) / 480`. |
| `conf` | number | `[0, 1]` | Confianza de la detección elegida. |
| `fps` | number | ≥ 0 | FPS del bucle completo (captura + inferencia + envío), promedio móvil de los últimos 15 frames. |
| `detected` | boolean | `true` / `false` | `true` si hay al menos una caja con `conf ≥ CONF_MIN` (0.50 por defecto, argumento `--conf`). |
| `timestamp` | integer | ms desde epoch | Momento de **captura** del frame: `int(time.time() * 1000)`. Como cliente y servidor están en la misma máquina, el juego puede calcular la latencia como `Date.now() - timestamp`. |

**Reglas:**

- **Los 9 campos van siempre**, también cuando `detected` es `false`. Los números se redondean a 3 decimales (`fps` a 1).
- **Cómo se elige la detección:** la inferencia corre con `agnostic_nms=True`, para que una persona no produzca dos cajas de clases distintas, y con `conf=CONF_MIN`. Si quedan varias cajas (por ejemplo, alguien pasando atrás), se queda la de **mayor área** (`w * h`), que es la del jugador porque está más cerca. Si hay empate, gana la de mayor `conf`.
- **Modo prueba** (pesos COCO `yolov8n.pt`, antes de tener `best.pt`): solo se toman cajas de la clase COCO `person` y se mandan con `clase: "neutral"`. Así se prueba el control de carriles con cámara real usando el mismo esquema.
- El cliente ignora los campos que no conozca, para poder agregar campos después sin romper nada.

## 5. Mensaje de video para el overlay (frame binario, JPEG)

| Aspecto | Regla |
|---|---|
| Contenido | Bytes JPEG crudos (sin Base64 ni JSON) del frame espejeado y anotado: caja, texto `clase conf` y FPS. |
| Resolución | 320×240 (se reduce **después** de inferir sobre 640×480). |
| Calidad | `cv2.IMWRITE_JPEG_QUALITY = 70`, aprox. 10–20 KB por frame. |
| Frecuencia | Un frame de video cada **3** frames procesados (≈ 10–15 FPS). Configurable con `--video-cada N`. |
| Desactivación | `--sin-video` no manda frames binarios (útil en CPU). |
| Ahorro | Si no hay clientes conectados, no se codifica JPEG. |

**Por qué binario y no Base64 dentro del JSON:** Base64 pesa 33 % más y obliga al navegador a parsear un JSON grande en el hilo principal en cada frame, que es justo lo que compite con el render a 60 FPS.

**Qué hace el cliente con el frame:** usa `binaryType = "blob"`. Por cada frame recibido crea un `URL.createObjectURL(blob)`, lo asigna al `<img>` del overlay y libera la URL anterior con `URL.revokeObjectURL`. Esto pasa en el callback `onmessage`, **nunca** dentro del bucle de render.

## 6. Rendimiento y presupuesto de latencia

Meta del proyecto: **< 150 ms** desde que el jugador hace el gesto hasta que la acción se ve en pantalla.

| Etapa | Tiempo estimado |
|---|---|
| Captura de cámara (`CAP_PROP_BUFFERSIZE = 1`) | 5–10 ms |
| Inferencia YOLOv8n en GPU, 640 px | 8–15 ms |
| Envío por WebSocket en `localhost` | < 1 ms |
| *Debouncing* de 3 frames a 30 FPS (en el juego) | ≈ 100 ms (≈ 67 ms con 2 frames) |
| Siguiente frame de render a 60 FPS | ≤ 17 ms |
| **Total** | **≈ 130–145 ms** |

**Reglas que protegen los FPS:**

- **Servidor:** usa `websockets.broadcast(...)`, que no espera a clientes lentos. La codificación JPEG solo ocurre en uno de cada N frames.
- **Cliente:** `onmessage` solo actualiza variables de estado (última detección, última imagen). El bucle `requestAnimationFrame` lee ese estado; nunca espera mensajes ni hace trabajo de red.

## 7. Conexión, reconexión y fallback a teclado

**Servidor:**

- El bucle de captura e inferencia corre aunque no haya clientes, para poder usar `--ventana` sin el juego.
- Si un cliente se desconecta o recarga la página, se saca de la lista y el bucle sigue.
- Si la cámara no abre, termina con un mensaje claro en español y código de salida distinto de 0.
- `Ctrl+C` libera la cámara (`cap.release()`), cierra ventanas (`cv2.destroyAllWindows()`) y cierra el servidor.

**Cliente — estados de conexión:**

| Estado | Condición | Indicador en el HUD |
|---|---|---|
| `CONECTANDO` | Primer intento o reintento en curso | "Conectando…" (amarillo) |
| `CONECTADO` | Socket abierto y llegó una detección hace ≤ 500 ms | "Cámara conectada" (verde) |
| `SIN_DATOS` | Socket abierto pero sin detecciones desde hace > 500 ms | "Sin datos de cámara" (amarillo) |
| `DESCONECTADO` | Socket cerrado; esperando para reintentar | "Reintentando en N s" (rojo) |

- **Reconexión:** espera de 1 s, 2 s, 4 s y después cada 5 s, para siempre. Nunca se recarga la página ni se bloquea el juego.
- **Datos viejos:** en `SIN_DATOS` o `DESCONECTADO`, el cliente trata la entrada como `detected: false`. Así el personaje no se queda pegado en `salto`, `agachado` o `escudo`.
- **Teclado siempre activo:** funciona en cualquier estado de conexión y en ambos modos. Con eso, el fallback no requiere ninguna lógica extra. La pausa automática cuando no se detecta al jugador la define [`spec_juego.md`](./spec_juego.md).

## 8. Fuentes intercambiables (para desarrollar en paralelo)

Las tres fuentes usan el mismo puerto y el mismo esquema, así que el juego no sabe cuál está conectada:

| Fuente | Necesita cámara | Necesita modelo | Qué permite probar |
|---|---|---|---|
| `python vision/simulador_ws.py` | No | No | Todo el juego: carriles, 4 poses, overlay sintético, reconexión. |
| `python vision/inferencia_ws.py --weights yolov8n.pt` | Sí | No (COCO) | Carriles con cámara real, overlay real, FPS reales. Clase fija `neutral`. |
| `python vision/inferencia_ws.py --weights models/best.pt` | Sí | Sí | Sistema final. |

## 9. Verificación del contrato

Se considera cumplido cuando, con cualquiera de las fuentes de la sección 8:

1. Un cliente conectado a `ws://localhost:8765` recibe frames de texto con los 9 campos y los tipos de la sección 4. Para verificarlo sirve el cliente interactivo de la librería: `python -m websockets ws://localhost:8765`.
2. En 10 s de conteo llegan ≥ 300 mensajes de detección (≥ 30/s) con el video activo, y entre 100 y 150 frames binarios, cada uno < 25 KB.
3. Moverse a la derecha frente a la cámara hace que `x` crezca hacia 1. Salir de cuadro produce `detected: false` con `clase: null` y ceros.
4. Si se detiene el servidor y se vuelve a levantar, el juego se reconecta solo en ≤ 5 s, sin errores no manejados en la consola del navegador.
