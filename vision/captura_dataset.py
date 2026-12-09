"""Script de captura del dataset de poses corporales (camara web y video).

Genera imagenes en dataset_crudo/<clase>/ listas para etiquetar en Roboflow.
En modo camara aplica espejeado horizontal (cv2.flip(frame, 1)) antes de
guardar, igual que la inferencia en tiempo real, y muestra guias de carril
unicamente sobre la vista previa.
"""

import argparse
from datetime import datetime
import os
import sys
import time

import cv2

CLASES = ["neutral", "salto", "agachado", "escudo"]
ANCHO_CAM = 640
ALTO_CAM = 480
DIR_DATASET = "dataset_crudo"
CUENTA_REGRESIVA_SEG = 3
EXTENSIONES_IMAGEN = (".jpg", ".jpeg", ".png")


def crear_ruta_salida(clase, indice):
    """Construye la ruta de salida y asegura que exista la carpeta de la clase."""
    carpeta_clase = os.path.join(DIR_DATASET, clase)
    os.makedirs(carpeta_clase, exist_ok=True)
    marca_tiempo = datetime.now().strftime("%Y%m%d_%H%M%S")
    nombre_archivo = f"{clase}_{marca_tiempo}_{indice:04d}.jpg"
    return os.path.join(carpeta_clase, nombre_archivo)


def abrir_camara(indice_camara):
    """Abre la camara segun el sistema operativo y la configura a 640x480."""
    if sys.platform == "win32":
        cap = cv2.VideoCapture(indice_camara, cv2.CAP_DSHOW)
    else:
        cap = cv2.VideoCapture(indice_camara)

    if not cap.isOpened():
        raise RuntimeError(f"No se pudo abrir la camara con indice {indice_camara}.")

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, ANCHO_CAM)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, ALTO_CAM)
    return cap


def dibujar_guias_vista(frame, clase, texto_estado):
    """Dibuja guias de carril (1/3 y 2/3) y estado sobre una copia del frame."""
    vista = frame.copy()
    alto, ancho = vista.shape[:2]
    x_izq = ancho // 3
    x_der = (2 * ancho) // 3

    # Lineas divisorias de los 3 carriles (x = 213 y x = 426 en 640x480)
    cv2.line(vista, (x_izq, 0), (x_izq, alto), (0, 255, 255), 1)
    cv2.line(vista, (x_der, 0), (x_der, alto), (0, 255, 255), 1)

    cv2.putText(
        vista,
        f"Clase: {clase} | {texto_estado}",
        (12, 28),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (0, 255, 0),
        2,
    )
    cv2.putText(
        vista,
        "Presiona Q para cancelar",
        (12, alto - 15),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (255, 255, 255),
        1,
    )
    return vista


def capturar_desde_camara(clase, cantidad, intervalo, indice_camara):
    """Ejecuta la captura guiada con cuenta regresiva desde la camara web."""
    cap = abrir_camara(indice_camara)
    guardadas = 0
    nombre_ventana = "Captura de Dataset - Vista Previa"

    print(
        f"Iniciando captura desde camara {indice_camara} para clase '{clase}' "
        f"({cantidad} fotos cada {intervalo:.2f} s)."
    )

    try:
        # Cuenta regresiva inicial de 3 segundos sobre vista previa espejeada
        inicio_cuenta = time.monotonic()
        while True:
            ok, frame = cap.read()
            if not ok:
                raise RuntimeError("No se pudo leer un frame de la camara.")

            frame = cv2.flip(frame, 1)
            transcurrido = time.monotonic() - inicio_cuenta
            restante = CUENTA_REGRESIVA_SEG - int(transcurrido)
            if transcurrido >= CUENTA_REGRESIVA_SEG:
                break

            vista = dibujar_guias_vista(
                frame, clase, f"Iniciando en {max(1, restante)} s..."
            )
            cv2.imshow(nombre_ventana, vista)
            tecla = cv2.waitKey(1) & 0xFF
            if tecla in (ord("q"), ord("Q")):
                print("Captura cancelada por el usuario durante la cuenta regresiva.")
                return 0

        # Bucle de captura periodica guardando el frame limpio y espejeado
        ultimo_guardado = time.monotonic() - intervalo
        while guardadas < cantidad:
            ok, frame = cap.read()
            if not ok:
                raise RuntimeError("Se perdio la lectura de la camara durante la captura.")

            frame = cv2.flip(frame, 1)
            ahora = time.monotonic()
            if ahora - ultimo_guardado >= intervalo:
                guardadas += 1
                ruta = crear_ruta_salida(clase, guardadas)
                cv2.imwrite(ruta, frame)
                ultimo_guardado = ahora
                print(f"[{guardadas}/{cantidad}] Guardada: {ruta}")

            vista = dibujar_guias_vista(frame, clase, f"Progreso: {guardadas}/{cantidad}")
            cv2.imshow(nombre_ventana, vista)

            tecla = cv2.waitKey(1) & 0xFF
            if tecla in (ord("q"), ord("Q")):
                print("Captura detenida por el usuario.")
                break

        return guardadas
    finally:
        cap.release()
        cv2.destroyAllWindows()


def extraer_desde_video(clase, ruta_video, cada):
    """Extrae 1 frame cada N frames desde un archivo de video sin espejear."""
    if not os.path.isfile(ruta_video):
        raise FileNotFoundError(f"No existe el archivo de video: {ruta_video}")

    cap = cv2.VideoCapture(ruta_video)
    if not cap.isOpened():
        raise RuntimeError(f"No se pudo abrir el video: {ruta_video}")

    print(
        f"Extrayendo frames de '{ruta_video}' para clase '{clase}' "
        f"(1 frame cada {cada} frames)."
    )

    indice_frame = 0
    guardadas = 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break

            if indice_frame % cada == 0:
                guardadas += 1
                ruta = crear_ruta_salida(clase, guardadas)
                cv2.imwrite(ruta, frame)

            indice_frame += 1

        print(
            f"Extraccion finalizada: {guardadas} imagenes guardadas "
            f"de {indice_frame} frames leidos."
        )
        return guardadas
    finally:
        cap.release()


def imprimir_conteo_clases():
    """Imprime el total de imagenes almacenadas por cada clase en dataset_crudo/."""
    print(f"\nConteo total de imagenes en {DIR_DATASET}/:")
    total = 0
    for clase in CLASES:
        carpeta = os.path.join(DIR_DATASET, clase)
        if os.path.isdir(carpeta):
            conteo = sum(
                1
                for archivo in os.listdir(carpeta)
                if archivo.lower().endswith(EXTENSIONES_IMAGEN)
            )
        else:
            conteo = 0
        total += conteo
        print(f"  {clase}: {conteo}")
    print(f"  Total: {total}")


def analizar_argumentos():
    """Define y valida los argumentos de linea de comandos."""
    parser = argparse.ArgumentParser(
        description="Captura imagenes para el dataset de poses desde camara o video."
    )
    parser.add_argument(
        "--clase",
        required=True,
        choices=CLASES,
        help="Nombre de la clase de pose a capturar.",
    )
    parser.add_argument(
        "--cantidad",
        type=int,
        default=40,
        help="Numero de fotos a capturar en modo camara (por defecto: 40).",
    )
    parser.add_argument(
        "--intervalo",
        type=float,
        default=0.5,
        help="Segundos entre capturas en modo camara (por defecto: 0.5).",
    )
    parser.add_argument(
        "--camara",
        type=int,
        default=0,
        help="Indice de la camara web (por defecto: 0).",
    )
    parser.add_argument(
        "--video",
        type=str,
        default=None,
        help="Ruta a un archivo de video para extraer frames (activa modo video).",
    )
    parser.add_argument(
        "--cada",
        type=int,
        default=10,
        help="Extraer 1 frame cada N frames en modo video (por defecto: 10).",
    )
    args = parser.parse_args()

    if args.cantidad <= 0:
        parser.error("--cantidad debe ser un entero mayor que 0.")
    if args.intervalo <= 0:
        parser.error("--intervalo debe ser un numero mayor que 0.")
    if args.cada <= 0:
        parser.error("--cada debe ser un entero mayor que 0.")

    return args


def main():
    """Punto de entrada del script de captura."""
    args = analizar_argumentos()
    os.makedirs(DIR_DATASET, exist_ok=True)

    if args.video is not None:
        extraer_desde_video(args.clase, args.video, args.cada)
    else:
        capturar_desde_camara(args.clase, args.cantidad, args.intervalo, args.camara)

    imprimir_conteo_clases()


if __name__ == "__main__":
    main()
