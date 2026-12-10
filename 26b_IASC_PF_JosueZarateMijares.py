# ============================================================================
# Entregable Oficial: 26b_IASC_PF_JosueZarateMijares.py
# Autor: Josué Zárate Mijares (y equipo de desarrollo)
# Materia: Inteligencia Artificial (26b_IASC_PF)
# Descripción:
#   Detector de objetos multiclase en tiempo real basado en YOLOv8n entrenado
#   con un dataset propio de 4 poses corporales simétricas ("neutral", "salto",
#   "agachado", "escudo"). Expone un servidor WebSocket local (ws://127.0.0.1:8765)
#   que transmite la clase detectada, posición normalizada (x, y, w, h), confianza,
#   FPS y frames JPEG binarios (320x240) para controlar el videojuego 3D Endless
#   Runner ubicado en juego/.
#
# Instalación rápida (Windows PowerShell):
#   1) python -m venv .venv
#   2) .\.venv\Scripts\Activate.ps1
#   3) (Opcional GPU NVIDIA) pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
#   4) pip install -r requirements.txt
#
# Ejecución:
#   python 26b_IASC_PF_JosueZarateMijares.py --ventana
#   python 26b_IASC_PF_JosueZarateMijares.py --weights models/best.pt --medir 300
#   (Para abrir el juego 3D en otra terminal: python -m http.server 8000 --directory juego)
#
# Enlaces y artefactos del proyecto:
#   - Repositorio GitHub: https://github.com/Kaput550/ProyectoFinalIA
#   - Notebook de entrenamiento: notebooks/entrenamiento_yolov8_poses.ipynb
#   - Modelo final entrenado: models/best.pt
# ============================================================================

"""Script entregable autocontenido de inferencia en tiempo real con YOLOv8n y WebSocket."""

import argparse
import asyncio
from collections import deque
import csv
import json
from pathlib import Path
import random
import sys
import time

import cv2
import numpy as np
import torch
from ultralytics import YOLO
import websockets

SEED = 42
CLASES = ["neutral", "salto", "agachado", "escudo"]
ANCHO_CAMARA = 640
ALTO_CAMARA = 480
FPS_CAMARA = 30
ANCHO_OVERLAY = 320
ALTO_OVERLAY = 240
CALIDAD_JPEG = 70
VENTANA_FPS = 15

RAIZ_REPO = Path(__file__).resolve().parent
RUTA_CSV_RENDIMIENTO = RAIZ_REPO / "resultados" / "rendimiento_local.csv"


def fijar_semilla_y_dispositivo():
    """Fija la semilla de reproducibilidad y detecta el dispositivo de cómputo."""
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(SEED)
        torch.cuda.manual_seed_all(SEED)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Dispositivo en uso: {device}")
    dispositivo_yolo = 0 if device.type == "cuda" else "cpu"
    return device, dispositivo_yolo


def parsear_argumentos():
    """Lee los argumentos de línea de comandos."""
    parser = argparse.ArgumentParser(
        description="Servidor WebSocket de inferencia de poses con YOLOv8n."
    )
    parser.add_argument(
        "--weights",
        default="models/best.pt",
        help="Ruta a los pesos del modelo YOLOv8 (por defecto: models/best.pt).",
    )
    parser.add_argument(
        "--camara",
        default="0",
        help="Índice entero de cámara web o ruta de video para pruebas (por defecto: 0).",
    )
    parser.add_argument(
        "--host",
        default="127.0.0.1",
        help="Dirección de escucha del servidor WebSocket (por defecto: 127.0.0.1).",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=8765,
        help="Puerto del servidor WebSocket (por defecto: 8765).",
    )
    parser.add_argument(
        "--conf",
        type=float,
        default=0.5,
        help="Confianza mínima para aceptar una detección (por defecto: 0.5).",
    )
    parser.add_argument(
        "--imgsz",
        type=int,
        default=640,
        help="Tamaño de entrada para YOLOv8n (por defecto: 640).",
    )
    parser.add_argument(
        "--video-cada",
        type=int,
        default=3,
        help="Enviar un frame JPEG binario cada N frames procesados (por defecto: 3).",
    )
    parser.add_argument(
        "--sin-video",
        action="store_true",
        help="Desactiva el envío de frames binarios JPEG por WebSocket.",
    )
    parser.add_argument(
        "--ventana",
        action="store_true",
        help="Muestra una ventana local de OpenCV con cajas, etiqueta y FPS.",
    )
    parser.add_argument(
        "--medir",
        type=int,
        default=0,
        help="Si es mayor a 0, mide N frames y guarda resultados/rendimiento_local.csv.",
    )
    return parser.parse_args()


def abrir_fuente_video(origen):
    """Abre la cámara web o un archivo de video configurado a 640x480."""
    try:
        idx = int(origen)
        es_archivo = False
    except ValueError:
        idx = None
        es_archivo = True

    if not es_archivo:
        if sys.platform == "win32":
            cap = cv2.VideoCapture(idx, cv2.CAP_MSMF)
            if not cap.isOpened():
                cap.release()
                cap = cv2.VideoCapture(idx, cv2.CAP_DSHOW)
        else:
            cap = cv2.VideoCapture(idx)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, ANCHO_CAMARA)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, ALTO_CAMARA)
        cap.set(cv2.CAP_PROP_FPS, FPS_CAMARA)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    else:
        cap = cv2.VideoCapture(origen)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

    if not cap.isOpened():
        print(f"Error: no se pudo abrir la fuente de video '{origen}'.")
        sys.exit(1)

    # Descartar los primeros frames de arranque del driver de cámara antes del bucle
    if not es_archivo:
        for _ in range(3):
            cap.read()

    return cap, es_archivo


def cargar_modelo(ruta_weights, imgsz, conf, dispositivo_yolo):
    """Carga el modelo YOLOv8, verifica modo prueba COCO y ejecuta calentamiento."""
    try:
        model = YOLO(ruta_weights)
    except Exception as exc:
        print(f"Error: no se pudo cargar el modelo '{ruta_weights}': {exc}")
        sys.exit(1)

    nombres_raw = model.names
    if isinstance(nombres_raw, dict):
        nombres_modelo = set(nombres_raw.values())
    else:
        nombres_modelo = set(nombres_raw)

    tiene_cuatro_clases = all(clase in nombres_modelo for clase in CLASES)
    modo_prueba_coco = False

    if not tiene_cuatro_clases and "person" in nombres_modelo:
        modo_prueba_coco = True
        print(
            "ADVERTENCIA: El modelo no contiene las 4 clases de poses "
            f"{CLASES}, pero sí contiene 'person'. "
            "Se activa modo prueba COCO: solo se detectará 'person' y se emitirá 'neutral'."
        )
    elif not tiene_cuatro_clases:
        print(
            "ADVERTENCIA: El modelo no contiene todas las clases esperadas "
            f"{CLASES}. Clases encontradas: {sorted(nombres_modelo)}."
        )

    frame_calentamiento = np.zeros((ALTO_CAMARA, ANCHO_CAMARA, 3), dtype=np.uint8)
    kwargs_warmup = {
        "imgsz": imgsz,
        "conf": conf,
        "agnostic_nms": True,
        "device": dispositivo_yolo,
        "verbose": False,
    }
    model.predict(frame_calentamiento, **kwargs_warmup)
    return model, modo_prueba_coco


def seleccionar_deteccion(resultado, nombres_modelo, conf_min, modo_prueba_coco):
    """Selecciona la detección de mayor área (desempate por confianza)."""
    boxes = resultado.boxes
    if boxes is None or len(boxes) == 0:
        return None

    xyxy_list = boxes.xyxy.cpu().numpy()
    conf_list = boxes.conf.cpu().numpy()
    cls_list = boxes.cls.cpu().numpy()

    mejor = None
    mejor_clave = (-1.0, -1.0)

    for coords, conf_val, cls_val in zip(xyxy_list, conf_list, cls_list):
        conf_f = float(conf_val)
        if conf_f < conf_min:
            continue

        cls_id = int(cls_val)
        nombre_clase = (
            nombres_modelo[cls_id]
            if isinstance(nombres_modelo, dict)
            else nombres_modelo[cls_id]
        )

        if modo_prueba_coco:
            if nombre_clase != "person":
                continue
            clase_emitir = "neutral"
        else:
            if nombre_clase not in CLASES:
                continue
            clase_emitir = nombre_clase

        x1, y1, x2, y2 = [float(v) for v in coords]
        cx = max(0.0, min(1.0, ((x1 + x2) / 2.0) / ANCHO_CAMARA))
        cy = max(0.0, min(1.0, ((y1 + y2) / 2.0) / ALTO_CAMARA))
        w = max(0.0, min(1.0, (x2 - x1) / ANCHO_CAMARA))
        h = max(0.0, min(1.0, (y2 - y1) / ALTO_CAMARA))
        area = w * h

        clave_actual = (area, conf_f)
        if clave_actual > mejor_clave:
            mejor_clave = clave_actual
            mejor = {
                "clase": clase_emitir,
                "x": cx,
                "y": cy,
                "w": w,
                "h": h,
                "conf": conf_f,
                "bbox_px": (int(x1), int(y1), int(x2), int(y2)),
            }

    return mejor


def leer_e_inferir(
    cap,
    es_archivo,
    rebobinar,
    model,
    imgsz,
    conf_min,
    dispositivo_yolo,
    modo_prueba_coco,
):
    """Captura un frame, aplica espejo/redimensionado e infiere con YOLOv8n."""
    ret, frame = cap.read()
    if not ret:
        if es_archivo and rebobinar:
            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            ret, frame = cap.read()
        if not ret:
            return None

    timestamp = int(time.time() * 1000)

    if frame.shape[1] != ANCHO_CAMARA or frame.shape[0] != ALTO_CAMARA:
        frame = cv2.resize(frame, (ANCHO_CAMARA, ALTO_CAMARA))

    frame = cv2.flip(frame, 1)

    t_inf_inicio = time.perf_counter()
    kwargs_pred = {
        "imgsz": imgsz,
        "conf": conf_min,
        "agnostic_nms": True,
        "device": dispositivo_yolo,
        "verbose": False,
    }
    resultados = model.predict(frame, **kwargs_pred)
    ms_inferencia = (time.perf_counter() - t_inf_inicio) * 1000.0

    deteccion = seleccionar_deteccion(
        resultados[0], model.names, conf_min, modo_prueba_coco
    )
    return frame, timestamp, ms_inferencia, deteccion


def anotar_frame(frame, deteccion, fps_mostrar):
    """Dibuja la caja, etiqueta y FPS sobre una copia del frame."""
    frame_anotado = frame.copy()
    if deteccion is not None:
        x1, y1, x2, y2 = deteccion["bbox_px"]
        x1 = max(0, min(ANCHO_CAMARA - 1, x1))
        y1 = max(0, min(ALTO_CAMARA - 1, y1))
        x2 = max(0, min(ANCHO_CAMARA - 1, x2))
        y2 = max(0, min(ALTO_CAMARA - 1, y2))

        cv2.rectangle(frame_anotado, (x1, y1), (x2, y2), (0, 255, 0), 2)
        etiqueta = f"{deteccion['clase']} {deteccion['conf']:.2f}"
        y_texto = max(22, y1 - 8)
        cv2.putText(
            frame_anotado,
            etiqueta,
            (x1, y_texto),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 0),
            2,
        )

    cv2.putText(
        frame_anotado,
        f"FPS: {fps_mostrar:.1f}",
        (10, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (0, 255, 255),
        2,
    )
    return frame_anotado


def construir_mensaje_json(deteccion, fps_mostrar, timestamp):
    """Construye el mensaje JSON de 9 campos según el contrato WebSocket."""
    if deteccion is not None:
        payload = {
            "clase": deteccion["clase"],
            "x": round(deteccion["x"], 3),
            "y": round(deteccion["y"], 3),
            "w": round(deteccion["w"], 3),
            "h": round(deteccion["h"], 3),
            "conf": round(deteccion["conf"], 3),
            "fps": round(fps_mostrar, 1),
            "detected": True,
            "timestamp": timestamp,
        }
    else:
        payload = {
            "clase": None,
            "x": 0.0,
            "y": 0.0,
            "w": 0.0,
            "h": 0.0,
            "conf": 0.0,
            "fps": round(fps_mostrar, 1),
            "detected": False,
            "timestamp": timestamp,
        }
    return json.dumps(payload)


def guardar_metricas_rendimiento(registros):
    """Guarda las mediciones en resultados/rendimiento_local.csv e imprime resumen."""
    RUTA_CSV_RENDIMIENTO.parent.mkdir(parents=True, exist_ok=True)
    with open(RUTA_CSV_RENDIMIENTO, "w", newline="", encoding="utf-8") as archivo:
        escritor = csv.writer(archivo)
        escritor.writerow(["frame", "ms_inferencia", "ms_ciclo", "fps"])
        for fila in registros:
            escritor.writerow(
                [
                    fila["frame"],
                    f"{fila['ms_inferencia']:.2f}",
                    f"{fila['ms_ciclo']:.2f}",
                    f"{fila['fps']:.1f}",
                ]
            )

    fps_arr = np.array([fila["fps"] for fila in registros], dtype=float)
    inf_arr = np.array([fila["ms_inferencia"] for fila in registros], dtype=float)

    print(f"Medición guardada en: {RUTA_CSV_RENDIMIENTO}")
    print(
        f"FPS -> promedio: {np.mean(fps_arr):.1f}, "
        f"percentil 95: {np.percentile(fps_arr, 95):.1f}"
    )
    print(
        f"Inferencia (ms) -> promedio: {np.mean(inf_arr):.2f}, "
        f"percentil 95: {np.percentile(inf_arr, 95):.2f}"
    )


async def ejecutar_servidor(args):
    """Ejecuta el servidor WebSocket y el bucle principal de inferencia."""
    _, dispositivo_yolo = fijar_semilla_y_dispositivo()
    model, modo_prueba_coco = cargar_modelo(
        args.weights, args.imgsz, args.conf, dispositivo_yolo
    )
    cap, es_archivo = abrir_fuente_video(args.camara)

    clientes = set()
    video_cada = max(1, args.video_cada)
    tiempos_ciclo = deque(maxlen=VENTANA_FPS)
    registros_medicion = []
    num_frame = 0

    async def manejar_cliente(ws):
        clientes.add(ws)
        try:
            async for _ in ws:
                pass
        except websockets.exceptions.ConnectionClosed:
            pass
        finally:
            clientes.discard(ws)

    try:
        async with websockets.serve(manejar_cliente, args.host, args.port):
            print(f"Servidor WebSocket escuchando en ws://{args.host}:{args.port}")

            while True:
                t_ciclo_inicio = time.perf_counter()

                resultado_frame = await asyncio.to_thread(
                    leer_e_inferir,
                    cap,
                    es_archivo,
                    args.medir > 0,
                    model,
                    args.imgsz,
                    args.conf,
                    dispositivo_yolo,
                    modo_prueba_coco,
                )

                if resultado_frame is None:
                    print("Fin de la fuente de video.")
                    break

                frame, timestamp, ms_inferencia, deteccion = resultado_frame
                num_frame += 1

                if tiempos_ciclo:
                    fps_mostrar = 1000.0 / (sum(tiempos_ciclo) / len(tiempos_ciclo))
                else:
                    ms_parcial = max((time.perf_counter() - t_ciclo_inicio) * 1000.0, 1e-3)
                    fps_mostrar = 1000.0 / ms_parcial

                mensaje_json = construir_mensaje_json(deteccion, fps_mostrar, timestamp)
                if clientes:
                    websockets.broadcast(clientes, mensaje_json)

                enviar_video = (
                    bool(clientes)
                    and (not args.sin_video)
                    and (num_frame % video_cada == 0)
                )

                if args.ventana or enviar_video:
                    frame_anotado = anotar_frame(frame, deteccion, fps_mostrar)

                    if enviar_video:
                        frame_pequeno = cv2.resize(
                            frame_anotado, (ANCHO_OVERLAY, ALTO_OVERLAY)
                        )
                        ok, buffer = cv2.imencode(
                            ".jpg",
                            frame_pequeno,
                            [cv2.IMWRITE_JPEG_QUALITY, CALIDAD_JPEG],
                        )
                        if ok:
                            websockets.broadcast(clientes, buffer.tobytes())

                    if args.ventana:
                        cv2.imshow("Inferencia YOLOv8n - Poses", frame_anotado)
                        tecla = cv2.waitKey(1) & 0xFF
                        if tecla in (ord("q"), ord("Q")):
                            print("Cierre solicitado desde la ventana ('Q').")
                            break

                ms_ciclo = (time.perf_counter() - t_ciclo_inicio) * 1000.0
                tiempos_ciclo.append(ms_ciclo)
                fps_promedio = 1000.0 / (sum(tiempos_ciclo) / len(tiempos_ciclo))

                if args.medir > 0:
                    registros_medicion.append(
                        {
                            "frame": num_frame,
                            "ms_inferencia": ms_inferencia,
                            "ms_ciclo": ms_ciclo,
                            "fps": fps_promedio,
                        }
                    )
                    if num_frame >= args.medir:
                        break

                await asyncio.sleep(0)
    finally:
        cap.release()
        cv2.destroyAllWindows()
        if args.medir > 0 and registros_medicion:
            guardar_metricas_rendimiento(registros_medicion)


def main():
    """Punto de entrada principal del servidor de inferencia."""
    args = parsear_argumentos()
    try:
        asyncio.run(ejecutar_servidor(args))
    except KeyboardInterrupt:
        print("\nServidor detenido por el usuario (Ctrl+C).")


if __name__ == "__main__":
    main()
