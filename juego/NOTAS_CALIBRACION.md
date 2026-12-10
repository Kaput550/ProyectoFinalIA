# Notas de Calibración e Integración — `JUEGO-06`

## 1. Integración end-to-end contra `simulador_ws.py` (Parte Agente)

- **Fecha de ejecución:** 2026-12-09
- **Módulos verificados en conjunto:** `vision/simulador_ws.py` (servidor WebSocket real en puerto libre `8795`, por estar `8765` ocupado en el entorno de prueba) ↔ `juego/js/entrada.js`, `juego/js/escena.js`, `juego/js/obstaculos.js` y `juego/js/config.js` en bucle de render simulado a ~60 FPS (`628` frames en `10.514 s`).

### Métricas medidas en la prueba real

| Métrica / Verificación (`contrato_websocket.md` §9) | Resultado medido | Criterio | Estado |
| :--- | :--- | :--- | :--- |
| Mensajes JSON válidos (9 campos) en ~10 s | `301` en `10.065 s` (`315` en `10.514 s`, `0` inválidos) | `>= 300` en 10 s | Cumplido |
| Frames binarios JPEG en ~10 s | `100` en `10.065 s` (`105` en `10.514 s`, cabecera `0xFF 0xD8` válida) | `100..150` en 10 s | Cumplido |
| Tamaño de frames JPEG (320×240, calidad 70) | Mín: `3880 B` (`3.79 KB`) · Prom: `4628 B` (`4.52 KB`) · Máx: `4965 B` (`4.85 KB`) | `< 25 KB` (`25600 B`) | Cumplido |
| Transiciones reales en `escena.js` | Carril `1 -> 0` y 4 poses (`neutral`, `salto`, `agachado`, `escudo`) con `6` estados en escena | `>= 2` cambios reales | Cumplido |
| Gestión de `ObjectURL` (sin fugas) | `106` creadas, `105` revocadas durante el flujo (última liberada en `destruir()`) | Liberación continua | Cumplido |
| Caída del servidor y reconexión automática | Transición a `DESCONECTADO` sin excepciones; reconexión a `CONECTADO` en `883 ms` | Reconectar en `<= 5 s` (`5000 ms`) | Cumplido |

### Estado inicial de `CONFIG` (`juego/js/config.js`) verificado

- `urlWs`: `"ws://localhost:8765"`
- `limitesCarril`: `[1/3, 2/3]` (`[0.3333, 0.6667]`)
- `margenHisteresis`: `0.05`
- `framesDebounce`: `3`
- `msDatosViejos`: `500`
- `msPausaSinJugador`: `2000`
- `reintentosMs`: `[1000, 2000, 4000, 5000]`

---

## 2. Checklist de verificación con cámara real (`JUEGO-06` — Parte Humana)

Objetivo: validar el control físico de carriles usando el detector COCO preentrenado (`yolov8n.pt`, clase `person` enviada como `neutral`) antes de integrar `models/best.pt`, y calibrar `juego/js/config.js` si es necesario.

### Pasos de ejecución (100 % local / offline tras tener `yolov8n.pt`)

1. [ ] **Terminal 1 — Iniciar servidor de visión en modo prueba:**
   ```bash
   python vision/inferencia_ws.py --weights yolov8n.pt --ventana
   ```
   *(Verificar que abre la cámara a 640×480 y escucha en `ws://127.0.0.1:8765`).*
2. [ ] **Terminal 2 — Servir el cliente web 3D:**
   ```bash
   python -m http.server 8000 --directory juego
   ```
3. [ ] **Navegador (Chrome o Edge):** abrir `http://localhost:8000`, verificar indicador **"Cámara conectada"** en verde y entrar a **Calibración**.
4. [ ] **Verificar espejo horizontal y coordenadas (`contrato_websocket.md` §9.3):**
   - [ ] Al moverte a tu derecha frente a la cámara, la silueta en el overlay se mueve hacia la derecha y `x` crece hacia `1.0`.
   - [ ] Al salir del cuadro, el estado pasa a `detected: false` y el juego activa la pausa automática tras `2000 ms` ("Vuelve al cuadro").
5. [ ] **Verificar cambio de carriles y ausencia de parpadeo:**
   - [ ] Caminar entre zona izquierda (`x < 0.283`), centro (`0.383..0.617`) y derecha (`x > 0.717`) a la distancia real de juego (`2.5–3.5 m`).
   - [ ] Quedarse unos segundos cerca de las líneas divisorias (`1/3` y `2/3`) y confirmar que el personaje no parpadea entre carriles gracias a `margenHisteresis`.
6. [ ] **Jugar una partida de prueba en modo Cámara:**
   - [ ] Confirmar fluidez (`>= 58 FPS` en la línea de depuración con tecla `F`) y overlay PiP mostrando la caja sobre el jugador.
   - [ ] Confirmar que el teclado sigue funcionando como respaldo (`←`/`→`, `↑`, `↓`, `E`).

### Registro de calibración en vivo (completar tras la prueba humana)

- **Fecha de prueba con cámara (`models/best.pt`):** `2026-12-09`
- **Distancia jugador–cámara:** `2.5–3.5 m` (cuerpo completo en cuadro)
- **FPS observados:** En la captura del juego ([`resultados/captura_juego_pip.png`](../resultados/captura_juego_pip.png)) el overlay PiP mostró la detección en vivo (`24.8 FPS` en ese instante) con indicador `"Cámara conectada"` en verde; la medición de ciclo completo en [`resultados/rendimiento_local.csv`](../resultados/rendimiento_local.csv) (`IA-09`) promedió `29.7 FPS` (`30.12 FPS` en estado estable). *(Nota: no se activó la línea de depuración `F` del navegador durante la partida).*
- **¿Fue necesario ajustar `limitesCarril`?** `[x] No  [ ] Sí` (se mantuvo `[1/3, 2/3]`)
- **¿Fue necesario ajustar `margenHisteresis`?** `[x] No  [ ] Sí` (se mantuvo `0.05`)
- **¿Fue necesario ajustar `framesDebounce`?** `[x] No  [ ] Sí` (se mantuvo `3`)
- **Observaciones de iluminación / encuadre / comodidad:**
  - El juego funcionó correctamente con los valores por defecto de `juego/js/config.js` y la respuesta corporal con `models/best.pt` (`JUEGO-07` validado con evidencia en `resultados/captura_juego_pip.png`).
