# Spec: Endless Runner 3D controlado por el detector (Módulo de Juego)

Documento para agentes de código. El juego es una **demostración** del detector, no el entregable que se califica: tiene que funcionar, verse correcto, correr a 60 FPS y conectarse sin problemas con el módulo de IA. Nada más. Cada tarea (`JUEGO-01` … `JUEGO-07`) indica quién la hace, qué la bloquea, qué entrega y cómo se acepta.

Fuentes de verdad: [`OBJETIVO_PROYECTO.md`](../OBJETIVO_PROYECTO.md) §2 y §5, y [`contrato_websocket.md`](./contrato_websocket.md). Para el código Python que se use aquí (simulador, servidor) aplican las reglas de la sección 2 de [`spec_ia.md`](./spec_ia.md).

## 1. Objetivo

Un *Endless Runner* de 3 carriles ambientado en un templo antiguo. La **posición `x`** del jugador frente a la cámara elige el carril y la **pose detectada** dispara la acción. Así el juego usa las dos salidas del detector: localización y clasificación. Tiene que poder jugarse con teclado si no hay cámara.

## 2. Reglas

- **Si no se ve en la demo, no se hace.** Nada de modelos 3D externos, música, menús de opciones, móvil, multijugador ni ranking en línea (ver sección 11).
- **Sin bundler ni frameworks.** HTML + CSS + JavaScript con ES Modules y Three.js. Se sirve con `python -m http.server 8000` desde `juego/` (los ES Modules no funcionan con `file://`).
- **100 % offline.** Three.js se copia a `juego/libs/`; no se usan CDN.
- **Todos los parámetros ajustables viven en un solo objeto `CONFIG`** (`js/config.js`, sección 8). Calibrar en vivo no debe obligar a buscar números sueltos en el código.
- **El bucle de render nunca espera a la red.** El WebSocket solo actualiza estado; `requestAnimationFrame` lo lee (contrato, sección 6).
- Textos de la interfaz y comentarios en español.

## 3. Decisiones ya tomadas

| Tema | Decisión |
|---|---|
| Motor | Three.js con una versión fija. Si es r171 o posterior, además de `three.module.js` hay que copiar `three.core.js`. |
| Gráficos | Solo primitivas (`BoxGeometry`, `CylinderGeometry`, etc.) con materiales de colores cálidos, luz direccional y `Fog`. |
| Cámara del juego | Tercera persona, detrás y arriba del corredor. |
| Entrada | Teclado y WebSocket producen el mismo estado `{carril, pose}`. La lógica del juego no sabe de dónde viene. |
| Teclado | Siempre activo, también en modo cámara. Es el fallback. |
| Vidas | Una. Un choque termina la partida. |
| Sonido | Web Audio API con osciladores sintetizados. Sin archivos de audio. |
| Persistencia | Solo la mejor marca, en `localStorage`. |

## 4. Estructura de archivos

```text
juego/
├── index.html        # Canvas + capas HTML de pantallas, HUD y overlay
├── styles.css
├── libs/
│   └── three.module.js   (+ three.core.js si aplica)
└── js/
    ├── config.js     # Objeto CONFIG (sección 8)
    ├── main.js       # Bucle principal, máquina de estados de pantallas, puntuación
    ├── entrada.js    # Teclado + cliente WebSocket → {carril, pose}; histéresis, debouncing, reconexión
    ├── escena.js     # Corredor infinito, luces, personaje y sus animaciones
    ├── obstaculos.js # Generación, movimiento, colisiones AABB y reliquias
    ├── ui.js         # Pantallas, HUD, overlay PiP e indicador de conexión
    └── audio.js      # Efectos sintetizados
```

## 5. Controles

### 5.1 Carriles por `x` con histéresis

Los límites entre carriles son `L1 = 1/3` y `L2 = 2/3`, con margen `H = 0.05`. Para cambiar de carril, `x` tiene que pasar el límite **por más del margen**, así que quedarse cerca de un borde no hace parpadear al personaje.

| Carril actual | Pasa a izquierdo si | Pasa a centro si | Pasa a derecho si |
|---|---|---|---|
| Izquierdo | — | `x > L1 + H` (0.383) y `x ≤ L2 + H` | `x > L2 + H` (0.717) |
| Centro | `x < L1 − H` (0.283) | — | `x > L2 + H` (0.717) |
| Derecho | `x < L1 − H` (0.283) | `x < L2 − H` (0.617) y `x ≥ L1 − H` | — |

- El carril solo se actualiza con mensajes `detected: true`. Si no hay detección, se conserva el carril.
- En el mundo 3D, los carriles están en `X = −2.5, 0, +2.5`. El personaje se mueve hacia el carril destino con interpolación (`lerp`), en unos 150 ms.

### 5.2 Poses con debouncing

- **Pose confirmada:** cambia solo cuando llegan `CONFIG.framesDebounce` (3 por defecto; 2 si la latencia se siente alta) mensajes **consecutivos** con la misma `clase` y `detected: true`. Si la entrada pasa a `detected: false` (incluidos los datos viejos del contrato, sección 7), la pose confirmada vuelve a `neutral` con la misma regla.
- **Acciones:**

| Pose confirmada | Acción | Regla |
|---|---|---|
| `neutral` | Correr | Estado base. |
| `salto` | Saltar | Se dispara **al confirmar** la pose y solo si el personaje está en el suelo. Arco de `CONFIG.duracionSalto` (0.7 s). Para volver a saltar hay que confirmar otra pose primero (bajar los brazos). |
| `agachado` | Deslizarse | Dura **mientras** la pose siga confirmada. El *hitbox* baja al 45 % de altura. |
| `escudo` | Escudo | Dura **mientras** la pose siga confirmada. Se muestra un aura translúcida y rompe muros agrietados. |

- Las poses son excluyentes: mientras se mantiene una, no se puede hacer otra. Eso equilibra el escudo, porque con él activo no se puede saltar ni deslizarse.

### 5.3 Teclado

| Tecla | Efecto |
|---|---|
| `←` / `A`, `→` / `D` | Un carril a la izquierda o a la derecha (con cada pulsación) |
| `↑` / `W` / `Espacio` | `salto` mientras se mantiene (aplica la regla de disparo único) |
| `↓` / `S` | `agachado` mientras se mantiene |
| `E` | `escudo` mientras se mantiene |
| `P` / `Esc` | Pausa |
| `Enter` | Iniciar / reintentar |
| `F` | Mostrar u ocultar la línea de depuración (FPS del juego, FPS de YOLO, latencia, `x` cruda) |

El teclado entra al mismo flujo que la cámara pero **sin debouncing**, porque no tiene ruido.

### 5.4 Pausa automática en modo cámara

Si durante la partida el jugador no se detecta (o no llegan datos) por más de `CONFIG.msPausaSinJugador` (2000 ms), el juego se pausa con el aviso "Vuelve al cuadro". Cuando se vuelve a detectar al jugador durante 1 s seguido, se reanuda con una cuenta regresiva de 3 s. En modo teclado no hay pausa automática.

## 6. Obstáculos y puntuación

| Entidad | Aspecto (primitivas) | Cómo se supera | Ejercita |
|---|---|---|---|
| Tronco bajo | Cilindro horizontal a ras de suelo, en 1 carril | `salto` o cambiar de carril | Clase `salto` |
| Arco bajo | Dintel suspendido sobre 1 carril | `agachado` o cambiar de carril | Clase `agachado` |
| Muro agrietado | Bloque alto con líneas claras, en 1 carril | `escudo` (se rompe) o cambiar de carril | Clase `escudo` |
| Columna caída | Bloque alto e infranqueable, en 1 carril | Solo cambiando de carril | Caja `x` |
| Reliquia | Octaedro dorado girando | Pasar por encima | — |

**Reglas de generación:**

- Los obstáculos aparecen en filas a una distancia `CONFIG.distanciaAparicion` y avanzan hacia el jugador.
- Cada fila ocupa 1 o 2 carriles, y **al menos un carril queda libre** o superable con una pose. Nunca hay 2 columnas caídas en la misma fila.
- La separación entre filas equivale a ≥ `CONFIG.segundosEntreFilas` (1.2 s) a la velocidad actual. Con eso hay tiempo para reaccionar con el cuerpo, contando unos 145 ms de latencia del sistema.
- El tipo de obstáculo se elige al azar con pesos iguales. Las reliquias aparecen en los carriles libres.
- Las colisiones son AABB con `THREE.Box3`. El *hitbox* del personaje cambia con la pose (altura reducida al deslizarse, elevada al saltar).

**Puntuación:** `distancia (m) + 10 × reliquias + 50 × muros rotos`. La velocidad sube de `CONFIG.velocidadInicial` a `CONFIG.velocidadMaxima` de forma lineal con la distancia.

## 7. Pantallas

1. **Inicio:** título, selector de modo **Cámara / Teclado**, indicador de conexión (contrato, sección 7) y botones **Calibrar** y **Jugar**.
2. **Calibración:**
   - el video de la cámara en grande (los frames binarios del contrato);
   - 2 líneas verticales en `x = 1/3` y `x = 2/3`, con el carril actual resaltado;
   - clase, confianza (%) y FPS de YOLO;
   - 4 indicadores, uno por pose, que se encienden al confirmar cada una, para que el jugador pruebe las cuatro antes de jugar;
   - un aviso "Cuerpo completo en cuadro" en verde cuando `detected` y la caja no toca los bordes (`y − h/2 > 0.02` y `y + h/2 < 0.98`).

   El botón **¡Listo!** pasa a jugar.
3. **Juego:**
   - HUD con puntos, distancia, reliquias, pose actual (texto), estado del escudo e indicador de conexión;
   - overlay PiP de 240×180 px en la esquina inferior derecha con el video anotado. Se oculta en modo teclado o si no llegan frames por más de 1 s;
   - línea de depuración opcional (`F`).
4. **Pausa:** aviso y forma de continuar (tecla `P`, o la reanudación automática de la sección 5.4).
5. **Game Over:** puntaje, distancia, reliquias, mejor marca (`localStorage`); `Enter` reintenta; un botón vuelve a Inicio.

## 8. Parámetros (`js/config.js`)

| Parámetro | Valor inicial | Uso |
|---|---|---|
| `urlWs` | `"ws://localhost:8765"` | Contrato |
| `limitesCarril` | `[1/3, 2/3]` | Histéresis |
| `margenHisteresis` | `0.05` | Histéresis |
| `framesDebounce` | `3` | Debouncing |
| `msDatosViejos` | `500` | Contrato, sección 7 |
| `msPausaSinJugador` | `2000` | Pausa automática |
| `reintentosMs` | `[1000, 2000, 4000, 5000]` | Reconexión (el último se repite) |
| `posicionesCarril` | `[-2.5, 0, 2.5]` | Mundo 3D |
| `velocidadInicial`, `velocidadMaxima` | `10`, `24` (unidades/s) | Dificultad |
| `distanciaAparicion` | `80` | Generación |
| `segundosEntreFilas` | `1.2` | Generación |
| `duracionSalto`, `alturaSalto` | `0.7` s, `1.8` | Salto |

## 9. Tareas

### JUEGO-01 – Base del proyecto web

| Responsable | Bloqueada por | Desbloquea |
|---|---|---|
| Agente | IA-01 (carpeta `juego/`) | JUEGO-02, JUEGO-04 |

**Entrega:** `index.html`, `styles.css`, `js/config.js`, un `js/main.js` mínimo (escena vacía, cámara, bucle con contador de FPS) y Three.js copiado en `libs/`. Descargar Three.js requiere red una sola vez; si el agente no la tiene, la descarga la hace el humano.

**Aceptación:** con la red desconectada, `python -m http.server 8000` en `juego/` y abrir `http://localhost:8000` muestran el canvas a ~60 FPS, sin errores en la consola.

### JUEGO-02 – Escena, personaje y carriles

| Responsable | Bloqueada por | Desbloquea |
|---|---|---|
| Agente | JUEGO-01 | JUEGO-03 |

**Entrega:** `escena.js` con el corredor infinito (segmentos de suelo de piedra que se reciclan, pilares y antorchas con luz cálida, `Fog`) y el personaje con primitivas, con sus 4 estados visuales (correr, saltar, deslizarse, escudo con aura). Movimiento entre carriles con `lerp`, controlado por ahora con teclado directo.

**Aceptación:** con el teclado se ven claramente los 3 carriles y los 4 estados; el corredor no muestra cortes ni huecos al reciclarse; ≥ 58 FPS sostenidos durante 60 s.

### JUEGO-03 – Obstáculos, colisiones y puntuación

| Responsable | Bloqueada por | Desbloquea |
|---|---|---|
| Agente | JUEGO-02 | JUEGO-05 |

**Entrega:** `obstaculos.js` con los 4 obstáculos y las reliquias de la sección 6, generación con las reglas de esa sección, colisiones AABB según la pose, muros que se rompen con escudo, puntuación, aumento de velocidad y Game Over básico.

**Aceptación:** en 5 partidas de 2 minutos con teclado no aparece ninguna fila imposible. Cada obstáculo se supera solo con su acción (o cambiando de carril) y causa Game Over si no; el muro con escudo se rompe y suma 50; los objetos que ya pasaron se eliminan (el conteo de objetos en escena se mantiene estable).

### JUEGO-04 – Entrada unificada y cliente WebSocket

| Responsable | Bloqueada por | Desbloquea |
|---|---|---|
| Agente | JUEGO-01, [`contrato_websocket.md`](./contrato_websocket.md) | JUEGO-05, JUEGO-06 |

**Sin bloqueo:** se prueba con IA-07 (`vision/simulador_ws.py`), sin cámara ni `best.pt`.

**Entrega:** `entrada.js`, que expone el estado `{carril, pose, conexion, ultimaDeteccion, ultimoFrameUrl}`, con:

- teclado (sección 5.3);
- cliente WebSocket con los estados, la reconexión y los datos viejos de la sección 7 del contrato;
- histéresis (sección 5.1) y debouncing (sección 5.2);
- manejo de frames binarios con `objectURL` y su liberación.

**Aceptación:** con el simulador en modo automático, el estado sigue la secuencia carril × pose; con el modo interactivo, cada comando se refleja en ≤ 150 ms (medido con la línea de depuración). Con valores de `x` alternando entre 0.32 y 0.35 no hay cambio de carril. Una pose de un solo frame no cambia la pose confirmada. Detener y reiniciar el simulador reconecta solo, y el teclado funciona mientras tanto.

### JUEGO-05 – Pantallas, HUD, overlay y sonido

| Responsable | Bloqueada por | Desbloquea |
|---|---|---|
| Agente | JUEGO-03, JUEGO-04 | JUEGO-06 |

**Entrega:** `ui.js` y `audio.js` con las 5 pantallas de la sección 7, el HUD, el overlay PiP, la pausa automática (5.4), la mejor marca en `localStorage` y 5 efectos (salto, deslizar, escudo, reliquia, choque).

**Aceptación:**

- el flujo Inicio → Calibración → Juego → Game Over → Juego funciona con teclado y con el simulador;
- con el overlay recibiendo 10–15 frames por segundo, el juego se mantiene ≥ 58 FPS;
- la mejor marca persiste al recargar la página;
- en calibración se encienden los 4 indicadores de pose usando el simulador.

### JUEGO-06 – Integración sin modelo entrenado

| Responsable | Bloqueada por | Desbloquea |
|---|---|---|
| Agente + Humano | IA-07, JUEGO-05 (IA-08 para la segunda parte) | JUEGO-07 |

**Entrega:** una partida completa controlada por `simulador_ws.py`. Después, con `vision/inferencia_ws.py --weights yolov8n.pt` (modo prueba del contrato) y la cámara real, el humano verifica el control de carriles con el cuerpo y ajusta `limitesCarril` y `margenHisteresis` si hace falta. El resultado se anota en `juego/NOTAS_CALIBRACION.md`.

**Aceptación:** los 4 puntos de la sección 9 del contrato pasan con el juego como cliente. Con la cámara, moverse físicamente entre las 3 zonas cambia de carril sin parpadeos, y el overlay muestra la caja sobre el jugador.

### JUEGO-07 – Prueba real con `best.pt`

| Responsable | Bloqueada por | Desbloquea |
|---|---|---|
| Humano | IA-09, JUEGO-06 | — (demo) |

**Entrega:** al menos una partida jugada solo con el cuerpo a 2.5–3.5 m, con los ajustes finales de `CONFIG` (sobre todo `framesDebounce`) y 2–3 capturas de pantalla del juego con el overlay en `resultados/` para el reporte. Opcional: un video corto para la presentación.

**Aceptación:**

- se superan los 4 tipos de obstáculo con su acción corporal;
- YOLO ≥ 30 FPS (en el overlay) y juego ≥ 58 FPS (línea de depuración) al mismo tiempo;
- latencia mostrada < 150 ms;
- todo con la red desconectada.

## 10. Orden de ejecución y tiempos estimados

| Paso | Tareas | Quién | Tiempo aprox. |
|---|---|---|---|
| 1 | JUEGO-01 | Agente | 15 min |
| 2 | JUEGO-02 y JUEGO-04 (en paralelo) | Agente | 1 h |
| 3 | JUEGO-03 | Agente | 45 min |
| 4 | JUEGO-05 | Agente | 45 min |
| 5 | JUEGO-06 | Agente + Humano | 20 min |
| 6 | JUEGO-07 (cuando exista `best.pt`) | Humano | 20 min |

Todo hasta JUEGO-06 avanza mientras el humano captura, etiqueta y entrena (IA-03 → IA-06).

## 11. Fuera de alcance

Modelos `.glb`/`.gltf`, texturas descargadas, música, vidas múltiples, *power-ups* distintos del escudo, tienda o personajes, ajustes de opciones en la interfaz, soporte móvil o táctil, ranking en línea, despliegue en un servidor externo.

## 12. Riesgos conocidos

- **Archivos de Three.js:** desde r171, `three.module.js` importa `three.core.js`. Si falta, la página queda en blanco con un error 404 en la consola.
- **Cansancio físico:** cambiar de pose cada 1.2 s cansa. Si en JUEGO-07 resulta demasiado, se sube `segundosEntreFilas` o se baja `velocidadMaxima`.
- **Latencia en CPU:** sin GPU, YOLO puede bajar de 30 FPS y el debouncing de 3 frames pasaría de 150 ms. En ese caso, `framesDebounce = 2` y `--sin-video` en el servidor.
- **Navegador:** se prueba en Chrome o Edge actuales. Firefox no es objetivo.
