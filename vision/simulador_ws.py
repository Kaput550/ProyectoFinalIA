"""Simulador WebSocket para probar el juego 3D sin cámara ni modelo entrenado.

Emite mensajes de detección JSON a 30 Hz (9 campos según specs/contrato_websocket.md)
y frames JPEG sintéticos de 320x240 cada 3 mensajes en modo binario.

Modos de uso:
    python vision/simulador_ws.py
    python vision/simulador_ws.py --interactivo
    python vision/simulador_ws.py --port 8765 --sin-video
"""

import argparse
import asyncio
import json
import signal
import sys
import threading
import time

import cv2
import numpy as np
import websockets

# --- Configuración general (según specs/contrato_websocket.md y specs/spec_ia.md) ---
HOST_DEFECTO = "127.0.0.1"
PUERTO_DEFECTO = 8765
FPS_OBJETIVO = 30.0
INTERVALO_FRAME = 1.0 / FPS_OBJETIVO

ANCHO_VIDEO = 320
ALTO_VIDEO = 240
CALIDAD_JPEG = 70
VIDEO_CADA = 3

CLASES = ["neutral", "salto", "agachado", "escudo"]
CARRILES = [
    ("izquierdo", 0.17),
    ("centro", 0.50),
    ("derecho", 0.83),
]

# Dimensiones normalizadas (y, w, h) representativas de cada pose
CAJAS_POR_CLASE = {
    "neutral": (0.52, 0.22, 0.65),
    "salto": (0.48, 0.26, 0.72),
    "agachado": (0.68, 0.24, 0.40),
    "escudo": (0.52, 0.23, 0.64),
}

# Colores BGR para el rectángulo sintético
COLORES_POR_CLASE = {
    "neutral": (80, 220, 120),
    "salto": (60, 210, 255),
    "agachado": (255, 180, 60),
    "escudo": (240, 110, 220),
}

CONFIANZA_SIMULADA = 0.950
DURACION_POSE_S = 2.0
DURACION_SIN_DETECCION_S = 1.0


def parsear_argumentos():
    """Lee los argumentos de línea de comandos."""
    parser = argparse.ArgumentParser(
        description="Simulador WebSocket de detecciones YOLOv8n para el juego 3D."
    )
    parser.add_argument(
        "--host",
        default=HOST_DEFECTO,
        help=f"Dirección de escucha del servidor (por defecto: {HOST_DEFECTO})",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=PUERTO_DEFECTO,
        help=f"Puerto WebSocket del servidor (por defecto: {PUERTO_DEFECTO})",
    )
    parser.add_argument(
        "--interactivo",
        action="store_true",
        help="Permite controlar carril y pose desde la terminal.",
    )
    parser.add_argument(
        "--sin-video",
        action="store_true",
        help="Desactiva el envío de frames JPEG binarios sintéticos.",
    )
    return parser.parse_args()


def construir_secuencia_automatica():
    """Genera las 12 combinaciones de carril x pose en orden determinista."""
    secuencia = []
    for nombre_carril, x_carril in CARRILES:
        for clase in CLASES:
            secuencia.append((nombre_carril, x_carril, clase))
    return secuencia


def construir_mensaje_deteccion(detected, clase, x):
    """Construye el diccionario JSON exacto con los 9 campos del contrato."""
    timestamp_ms = int(time.time() * 1000)
    fps_redondeado = round(FPS_OBJETIVO, 1)

    if not detected or clase is None:
        return {
            "clase": None,
            "x": 0.0,
            "y": 0.0,
            "w": 0.0,
            "h": 0.0,
            "conf": 0.0,
            "fps": fps_redondeado,
            "detected": False,
            "timestamp": timestamp_ms,
        }

    y, w, h = CAJAS_POR_CLASE[clase]
    return {
        "clase": clase,
        "x": round(x, 3),
        "y": round(y, 3),
        "w": round(w, 3),
        "h": round(h, 3),
        "conf": round(CONFIANZA_SIMULADA, 3),
        "fps": fps_redondeado,
        "detected": True,
        "timestamp": timestamp_ms,
    }


def generar_frame_jpeg(detected, clase, x, conf):
    """Genera un frame sintético 320x240 codificado en JPEG binario."""
    img = np.full((ALTO_VIDEO, ANCHO_VIDEO, 3), (24, 24, 30), dtype=np.uint8)

    # Guías verticales de carriles en 1/3 y 2/3
    x_guia_1 = ANCHO_VIDEO // 3
    x_guia_2 = (2 * ANCHO_VIDEO) // 3
    cv2.line(img, (x_guia_1, 0), (x_guia_1, ALTO_VIDEO), (75, 75, 90), 1)
    cv2.line(img, (x_guia_2, 0), (x_guia_2, ALTO_VIDEO), (75, 75, 90), 1)

    # Indicador de FPS en esquina superior izquierda
    cv2.putText(
        img,
        f"SIM {FPS_OBJETIVO:.0f} FPS",
        (8, 20),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5,
        (200, 200, 210),
        1,
        cv2.LINE_AA,
    )

    if detected and clase is not None:
        y, w, h = CAJAS_POR_CLASE[clase]
        cx = int(x * ANCHO_VIDEO)
        cy = int(y * ALTO_VIDEO)
        bw = int(w * ANCHO_VIDEO)
        bh = int(h * ALTO_VIDEO)

        x1 = max(0, cx - bw // 2)
        y1 = max(0, cy - bh // 2)
        x2 = min(ANCHO_VIDEO - 1, cx + bw // 2)
        y2 = min(ALTO_VIDEO - 1, cy + bh // 2)

        color = COLORES_POR_CLASE.get(clase, (80, 220, 120))
        cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)

        etiqueta = f"{clase} {conf:.2f}"
        y_texto = y1 - 8 if y1 > 24 else y1 + 18
        cv2.putText(
            img,
            etiqueta,
            (max(4, x1), y_texto),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            color,
            2,
            cv2.LINE_AA,
        )
    else:
        cv2.putText(
            img,
            "SIN DETECCION",
            (85, ALTO_VIDEO // 2),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (110, 110, 220),
            2,
            cv2.LINE_AA,
        )

    ok, buffer = cv2.imencode(
        ".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), CALIDAD_JPEG]
    )
    if not ok:
        return None
    return buffer.tobytes()


def hilo_entrada_interactiva(estado, lock, loop, evento_salir):
    """Lee comandos por línea desde stdin en un hilo secundario."""
    print("\n--- Modo interactivo activo ---")
    print("Comandos (escribe la letra y presiona Enter):")
    print("  Carriles : [i] izquierdo (0.17) | [c] centro (0.50) | [d] derecho (0.83)")
    print("  Poses    : [n] neutral | [s] salto | [a] agachado | [e] escudo")
    print("  Control  : [x] sin deteccion | [q] salir")
    print("--------------------------------\n", flush=True)

    mapa_carriles = {"i": ("izquierdo", 0.17), "c": ("centro", 0.50), "d": ("derecho", 0.83)}
    mapa_poses = {"n": "neutral", "s": "salto", "a": "agachado", "e": "escudo"}

    while not evento_salir.is_set():
        linea = sys.stdin.readline()
        if linea == "":
            # Fin de flujo (EOF)
            break

        cmd = linea.strip().lower()
        if not cmd:
            continue

        if cmd == "q":
            print("[INTERACTIVO] Saliendo del simulador...", flush=True)
            loop.call_soon_threadsafe(evento_salir.set)
            break
        elif cmd in mapa_carriles:
            nombre_carril, x_nuevo = mapa_carriles[cmd]
            with lock:
                estado["x"] = x_nuevo
                estado["carril"] = nombre_carril
                estado["detected"] = True
                clase_actual = estado["clase"]
            print(
                f"[INTERACTIVO] Estado -> carril={nombre_carril} (x={x_nuevo:.2f}) | clase={clase_actual}",
                flush=True,
            )
        elif cmd in mapa_poses:
            clase_nueva = mapa_poses[cmd]
            with lock:
                estado["clase"] = clase_nueva
                estado["detected"] = True
                nombre_carril = estado["carril"]
                x_actual = estado["x"]
            print(
                f"[INTERACTIVO] Estado -> clase={clase_nueva} | carril={nombre_carril} (x={x_actual:.2f})",
                flush=True,
            )
        elif cmd == "x":
            with lock:
                estado["detected"] = False
            print("[INTERACTIVO] Estado -> sin deteccion (detected=false)", flush=True)
        else:
            print(
                f"[INTERACTIVO] Comando no reconocido: '{cmd}'. Usa i/c/d, n/s/a/e, x o q.",
                flush=True,
            )


async def bucle_simulacion(args, clientes, estado, lock, evento_salir):
    """Bucle principal a 30 Hz exactos que difunde detecciones y frames JPEG."""
    secuencia = construir_secuencia_automatica()
    duracion_ciclo = DURACION_POSE_S + DURACION_SIN_DETECCION_S
    indice_ciclo = 0
    inicio_ciclo = time.monotonic()
    estado_anterior = None
    contador_frames = 0
    proximo_tick = time.monotonic()

    while not evento_salir.is_set():
        ahora = time.monotonic()

        if args.interactivo:
            with lock:
                detected = estado["detected"]
                clase = estado["clase"] if detected else None
                x = estado["x"] if detected else 0.0
        else:
            transcurrido = ahora - inicio_ciclo
            while transcurrido >= duracion_ciclo:
                inicio_ciclo += duracion_ciclo
                indice_ciclo = (indice_ciclo + 1) % len(secuencia)
                transcurrido = ahora - inicio_ciclo

            nombre_carril, x_carril, pose_ciclo = secuencia[indice_ciclo]
            if transcurrido < DURACION_POSE_S:
                detected = True
                clase = pose_ciclo
                x = x_carril
            else:
                detected = False
                clase = None
                x = 0.0

            estado_actual = (detected, clase, x)
            if estado_actual != estado_anterior:
                estado_anterior = estado_actual
                if detected:
                    print(
                        f"[AUTO] Estado -> clase={clase} | carril={nombre_carril} (x={x:.2f})",
                        flush=True,
                    )
                else:
                    print(
                        "[AUTO] Estado -> sin deteccion (detected=false)",
                        flush=True,
                    )

        payload = construir_mensaje_deteccion(detected, clase, x)
        mensaje_json = json.dumps(payload)

        if clientes:
            frame_bytes = None
            if not args.sin_video and (contador_frames % VIDEO_CADA == 0):
                frame_bytes = generar_frame_jpeg(
                    detected, clase, x, payload["conf"]
                )
            websockets.broadcast(clientes, mensaje_json)
            if frame_bytes is not None:
                websockets.broadcast(clientes, frame_bytes)

        contador_frames += 1
        proximo_tick += INTERVALO_FRAME
        espera = max(0.0, proximo_tick - time.monotonic())
        await asyncio.sleep(espera)


async def ejecutar_servidor(args):
    """Inicializa el servidor WebSocket, señales y el bucle de simulación."""
    clientes = set()
    evento_salir = asyncio.Event()
    lock = threading.Lock()
    estado = {
        "detected": True,
        "clase": "neutral",
        "carril": "centro",
        "x": 0.50,
    }

    loop = asyncio.get_running_loop()

    # Manejo limpio de señales en Unix/macOS (en Windows se captura KeyboardInterrupt)
    for senal in (signal.SIGINT, signal.SIGTERM):
        try:
            loop.add_signal_handler(senal, evento_salir.set)
        except NotImplementedError:
            pass

    async def handler(ws):
        clientes.add(ws)
        try:
            # El servidor es unidireccional: drena e ignora mensajes entrantes
            async for _ in ws:
                pass
        except websockets.exceptions.ConnectionClosed:
            pass
        finally:
            clientes.discard(ws)

    if args.interactivo:
        hilo = threading.Thread(
            target=hilo_entrada_interactiva,
            args=(estado, lock, loop, evento_salir),
            daemon=True,
        )
        hilo.start()

    modo_txt = "interactivo" if args.interactivo else "automatico"
    video_txt = "desactivado (--sin-video)" if args.sin_video else "JPEG 320x240 cada 3 frames"

    async with websockets.serve(handler, args.host, args.port):
        print(f"Simulador WebSocket escuchando en ws://{args.host}:{args.port}", flush=True)
        print(f"Modo: {modo_txt} | Frecuencia: {FPS_OBJETIVO:.0f} Hz | Video: {video_txt}", flush=True)

        tarea_sim = asyncio.create_task(
            bucle_simulacion(args, clientes, estado, lock, evento_salir)
        )
        tarea_salir = asyncio.create_task(evento_salir.wait())

        done, pending = await asyncio.wait(
            {tarea_sim, tarea_salir},
            return_when=asyncio.FIRST_COMPLETED,
        )

        for tarea in pending:
            tarea.cancel()
            try:
                await tarea
            except asyncio.CancelledError:
                pass

        for tarea in done:
            if not tarea.cancelled() and tarea.exception() is not None:
                raise tarea.exception()


def main():
    args = parsear_argumentos()
    try:
        asyncio.run(ejecutar_servidor(args))
    except KeyboardInterrupt:
        pass
    print("Simulador WebSocket detenido correctamente.", flush=True)


if __name__ == "__main__":
    main()
