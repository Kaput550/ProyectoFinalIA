import { CONFIG } from "./config.js";

// Estados posibles de la conexión WebSocket según specs/contrato_websocket.md §7.
export const ESTADOS_CONEXION = {
  CONECTANDO: "CONECTANDO",
  CONECTADO: "CONECTADO",
  SIN_DATOS: "SIN_DATOS",
  DESCONECTADO: "DESCONECTADO",
};

const POSES_VALIDAS = new Set(["neutral", "salto", "agachado", "escudo"]);

const TECLAS_POSE = {
  ArrowUp: "salto",
  KeyW: "salto",
  Space: "salto",
  ArrowDown: "agachado",
  KeyS: "agachado",
  KeyE: "escudo",
};

const TECLAS_ACCION = {
  KeyP: "pausa",
  Escape: "pausa",
  Enter: "confirmar",
  KeyF: "depuracion",
};

const TECLAS_BLOQUEAR_SCROLL = new Set([
  "ArrowLeft",
  "ArrowRight",
  "ArrowUp",
  "ArrowDown",
  "Space",
]);

// Calcula el carril con histéresis según specs/spec_juego.md §5.1.
function calcularCarrilHisteresis(carrilActual, x) {
  const [l1, l2] = CONFIG.limitesCarril;
  const h = CONFIG.margenHisteresis;

  if (carrilActual === 0) {
    if (x > l2 + h) return 2;
    if (x > l1 + h && x <= l2 + h) return 1;
    return 0;
  }

  if (carrilActual === 2) {
    if (x < l1 - h) return 0;
    if (x < l2 - h && x >= l1 - h) return 1;
    return 2;
  }

  // Carril actual === 1 (centro)
  if (x < l1 - h) return 0;
  if (x > l2 + h) return 2;
  return 1;
}

// Valida la estructura del JSON recibido conforme a specs/contrato_websocket.md §4.
function validarDeteccion(datos) {
  if (!datos || typeof datos !== "object" || Array.isArray(datos)) {
    return false;
  }
  if (typeof datos.detected !== "boolean") return false;
  if (datos.clase !== null && typeof datos.clase !== "string") return false;
  if (typeof datos.x !== "number" || !Number.isFinite(datos.x)) return false;
  if (typeof datos.y !== "number" || !Number.isFinite(datos.y)) return false;
  if (typeof datos.w !== "number" || !Number.isFinite(datos.w)) return false;
  if (typeof datos.h !== "number" || !Number.isFinite(datos.h)) return false;
  if (typeof datos.conf !== "number" || !Number.isFinite(datos.conf)) return false;
  if (typeof datos.fps !== "number" || !Number.isFinite(datos.fps)) return false;
  if (typeof datos.timestamp !== "number" || !Number.isFinite(datos.timestamp)) {
    return false;
  }
  return true;
}

export function crearControlEntrada(opciones = {}) {
  const {
    urlWs = CONFIG.urlWs,
    modoInicial = "camara",
    onAccionTecla = null,
    WebSocketImpl = globalThis.WebSocket,
    targetEventos = globalThis.window,
    urlApi = globalThis.URL,
    ahoraFn = () => Date.now(),
  } = opciones;

  let modo = modoInicial === "teclado" ? "teclado" : "camara";
  let destruido = false;

  // Estado del teclado (siempre activo, sin debouncing)
  let carrilTeclado = 1;
  let carrilOverrideTeclado = false;
  const pilaPosesTeclado = [];

  // Estado de la cámara (con histéresis y debouncing)
  let carrilCamara = 1;
  let poseCamaraConfirmada = "neutral";
  let poseCandidata = "neutral";
  let contadorDebounce = 0;

  // Estado de red y datos recibidos
  let ws = null;
  let socketAbierto = false;
  let conexion = ESTADOS_CONEXION.DESCONECTADO;
  let deteccionVigente = false;
  let ultimaDeteccion = null;
  let ultimoMensajeJsonMs = null;
  let latenciaMs = 0;
  let ultimoFrameUrl = null;
  let ultimoFrameMs = null;

  // Reconexión automática
  let indiceReintento = 0;
  let proximoReintentoMs = null;
  let segundosReintento = 0;
  let temporizadorReconexion = null;
  let temporizadorCuenta = null;

  function limpiarTemporizadoresReconexion() {
    if (temporizadorReconexion !== null) {
      clearTimeout(temporizadorReconexion);
      temporizadorReconexion = null;
    }
    if (temporizadorCuenta !== null) {
      clearInterval(temporizadorCuenta);
      temporizadorCuenta = null;
    }
  }

  function liberarFrameUrl() {
    if (
      ultimoFrameUrl !== null &&
      urlApi &&
      typeof urlApi.revokeObjectURL === "function"
    ) {
      urlApi.revokeObjectURL(ultimoFrameUrl);
    }
    ultimoFrameUrl = null;
  }

  function reiniciarDebouncePose() {
    poseCamaraConfirmada = "neutral";
    poseCandidata = "neutral";
    contadorDebounce = 0;
  }

  function actualizarDebouncePose(poseObjetivo) {
    if (poseObjetivo === poseCandidata) {
      contadorDebounce += 1;
    } else {
      poseCandidata = poseObjetivo;
      contadorDebounce = 1;
    }

    if (contadorDebounce >= CONFIG.framesDebounce) {
      poseCamaraConfirmada = poseCandidata;
    }
  }

  function procesarMensajeJson(texto) {
    let datos;
    try {
      datos = JSON.parse(texto);
    } catch {
      return;
    }

    if (!validarDeteccion(datos)) {
      return;
    }

    const ahora = ahoraFn();
    const deteccionNormalizada = {
      clase: datos.clase,
      x: datos.x,
      y: datos.y,
      w: datos.w,
      h: datos.h,
      conf: datos.conf,
      fps: datos.fps,
      detected: datos.detected,
      timestamp: datos.timestamp,
    };

    ultimaDeteccion = deteccionNormalizada;
    ultimoMensajeJsonMs = ahora;
    latenciaMs = Math.max(0, ahora - datos.timestamp);
    deteccionVigente = true;
    if (socketAbierto) {
      conexion = ESTADOS_CONEXION.CONECTADO;
    }

    if (datos.detected) {
      const nuevoCarril = calcularCarrilHisteresis(carrilCamara, datos.x);
      if (nuevoCarril !== carrilCamara) {
        carrilCamara = nuevoCarril;
        carrilOverrideTeclado = false;
      }
      const poseObjetivo = POSES_VALIDAS.has(datos.clase)
        ? datos.clase
        : "neutral";
      actualizarDebouncePose(poseObjetivo);
    } else {
      actualizarDebouncePose("neutral");
    }
  }

  function procesarFrameBinario(data) {
    let blob = null;
    if (data instanceof ArrayBuffer || ArrayBuffer.isView(data)) {
      blob = new Blob([data], { type: "image/jpeg" });
    } else if (data) {
      blob = data;
    }

    liberarFrameUrl();

    if (blob && urlApi && typeof urlApi.createObjectURL === "function") {
      ultimoFrameUrl = urlApi.createObjectURL(blob);
      ultimoFrameMs = ahoraFn();
    }
  }

  function programarReconexion() {
    if (destruido) return;
    limpiarTemporizadoresReconexion();

    const listaReintentos = CONFIG.reintentosMs;
    const indice = Math.min(indiceReintento, listaReintentos.length - 1);
    const esperaMs = listaReintentos[indice];
    indiceReintento += 1;

    const ahora = ahoraFn();
    proximoReintentoMs = ahora + esperaMs;
    segundosReintento = Math.max(0, Math.ceil(esperaMs / 1000));
    conexion = ESTADOS_CONEXION.DESCONECTADO;

    temporizadorCuenta = setInterval(() => {
      if (destruido || proximoReintentoMs === null) return;
      segundosReintento = Math.max(
        0,
        Math.ceil((proximoReintentoMs - ahoraFn()) / 1000)
      );
    }, 250);

    temporizadorReconexion = setTimeout(() => {
      temporizadorReconexion = null;
      if (temporizadorCuenta !== null) {
        clearInterval(temporizadorCuenta);
        temporizadorCuenta = null;
      }
      conectar();
    }, esperaMs);
  }

  function cerrarSocketActual() {
    if (!ws) return;
    const socketPrevio = ws;
    ws = null;
    socketPrevio.onopen = null;
    socketPrevio.onmessage = null;
    socketPrevio.onclose = null;
    socketPrevio.onerror = null;
    try {
      socketPrevio.close();
    } catch {
      // Ignorar errores al cerrar un socket ya cerrado
    }
  }

  function conectar() {
    if (destruido) return;

    limpiarTemporizadoresReconexion();
    cerrarSocketActual();

    socketAbierto = false;
    proximoReintentoMs = null;
    segundosReintento = 0;
    conexion = ESTADOS_CONEXION.CONECTANDO;

    if (typeof WebSocketImpl !== "function") {
      programarReconexion();
      return;
    }

    let nuevoWs;
    try {
      nuevoWs = new WebSocketImpl(urlWs);
    } catch {
      programarReconexion();
      return;
    }

    ws = nuevoWs;
    ws.binaryType = "blob";

    ws.onopen = () => {
      if (destruido || ws !== nuevoWs) return;
      socketAbierto = true;
      indiceReintento = 0;
      proximoReintentoMs = null;
      segundosReintento = 0;

      const ahora = ahoraFn();
      const tieneDatosFrescos =
        ultimoMensajeJsonMs !== null &&
        ahora - ultimoMensajeJsonMs <= CONFIG.msDatosViejos;

      if (tieneDatosFrescos) {
        conexion = ESTADOS_CONEXION.CONECTADO;
        deteccionVigente = true;
      } else {
        conexion = ESTADOS_CONEXION.SIN_DATOS;
        deteccionVigente = false;
      }
    };

    ws.onmessage = (evento) => {
      if (destruido || ws !== nuevoWs || !evento) return;
      if (typeof evento.data === "string") {
        procesarMensajeJson(evento.data);
      } else {
        procesarFrameBinario(evento.data);
      }
    };

    ws.onerror = () => {
      // El evento close posterior gestionará la reconexión sin errores en consola
    };

    ws.onclose = () => {
      if (destruido || ws !== nuevoWs) return;
      ws = null;
      socketAbierto = false;
      deteccionVigente = false;
      reiniciarDebouncePose();
      programarReconexion();
    };
  }

  function alPresionarTecla(evento) {
    if (!evento || !evento.code) return;
    const codigo = evento.code;

    if (TECLAS_BLOQUEAR_SCROLL.has(codigo) && typeof evento.preventDefault === "function") {
      evento.preventDefault();
    }

    const accion = TECLAS_ACCION[codigo];
    if (accion) {
      if (!evento.repeat && typeof onAccionTecla === "function") {
        onAccionTecla(accion);
      }
      return;
    }

    if ((codigo === "ArrowLeft" || codigo === "KeyA") && !evento.repeat) {
      const carrilBase =
        modo === "camara" && !carrilOverrideTeclado
          ? carrilCamara
          : carrilTeclado;
      carrilTeclado = Math.max(0, carrilBase - 1);
      if (modo === "camara") {
        carrilOverrideTeclado = true;
      }
      return;
    }

    if ((codigo === "ArrowRight" || codigo === "KeyD") && !evento.repeat) {
      const carrilBase =
        modo === "camara" && !carrilOverrideTeclado
          ? carrilCamara
          : carrilTeclado;
      carrilTeclado = Math.min(2, carrilBase + 1);
      if (modo === "camara") {
        carrilOverrideTeclado = true;
      }
      return;
    }

    const pose = TECLAS_POSE[codigo];
    if (pose) {
      const yaRegistrada = pilaPosesTeclado.some((item) => item.code === codigo);
      if (!yaRegistrada) {
        pilaPosesTeclado.push({ code: codigo, pose });
      }
    }
  }

  function alSoltarTecla(evento) {
    if (!evento || !evento.code) return;
    const codigo = evento.code;
    for (let i = pilaPosesTeclado.length - 1; i >= 0; i -= 1) {
      if (pilaPosesTeclado[i].code === codigo) {
        pilaPosesTeclado.splice(i, 1);
      }
    }
  }

  function alPerderFoco() {
    pilaPosesTeclado.length = 0;
  }

  if (targetEventos && typeof targetEventos.addEventListener === "function") {
    targetEventos.addEventListener("keydown", alPresionarTecla);
    targetEventos.addEventListener("keyup", alSoltarTecla);
    targetEventos.addEventListener("blur", alPerderFoco);
  }

  function actualizar(ahoraMs = ahoraFn()) {
    if (socketAbierto) {
      const expirado =
        ultimoMensajeJsonMs === null ||
        ahoraMs - ultimoMensajeJsonMs > CONFIG.msDatosViejos;

      if (expirado) {
        conexion = ESTADOS_CONEXION.SIN_DATOS;
        deteccionVigente = false;
        reiniciarDebouncePose();
      } else {
        conexion = ESTADOS_CONEXION.CONECTADO;
        deteccionVigente = true;
      }
    } else if (
      conexion === ESTADOS_CONEXION.DESCONECTADO &&
      proximoReintentoMs !== null
    ) {
      segundosReintento = Math.max(
        0,
        Math.ceil((proximoReintentoMs - ahoraMs) / 1000)
      );
    }
  }

  function establecerModo(nuevoModo) {
    if (nuevoModo !== "camara" && nuevoModo !== "teclado") return;
    modo = nuevoModo;
    carrilOverrideTeclado = false;
  }

  function reiniciarPartida() {
    carrilTeclado = 1;
    carrilCamara = 1;
    carrilOverrideTeclado = false;
    pilaPosesTeclado.length = 0;
    reiniciarDebouncePose();
  }

  function obtenerEstado() {
    const poseTeclado =
      pilaPosesTeclado.length > 0
        ? pilaPosesTeclado[pilaPosesTeclado.length - 1].pose
        : "neutral";

    let carrilActivo;
    let poseActiva;

    if (modo === "teclado") {
      carrilActivo = carrilTeclado;
      poseActiva = poseTeclado;
    } else {
      carrilActivo = carrilOverrideTeclado ? carrilTeclado : carrilCamara;
      poseActiva = pilaPosesTeclado.length > 0 ? poseTeclado : poseCamaraConfirmada;
    }

    return {
      carril: carrilActivo,
      pose: poseActiva,
      modo,
      conexion,
      segundosReintento,
      deteccionVigente,
      ultimaDeteccion,
      latenciaMs,
      ultimoMensajeJsonMs,
      ultimoFrameUrl,
      ultimoFrameMs,
    };
  }

  function destruir() {
    destruido = true;
    limpiarTemporizadoresReconexion();
    cerrarSocketActual();
    socketAbierto = false;
    deteccionVigente = false;
    conexion = ESTADOS_CONEXION.DESCONECTADO;
    pilaPosesTeclado.length = 0;
    liberarFrameUrl();

    if (targetEventos && typeof targetEventos.removeEventListener === "function") {
      targetEventos.removeEventListener("keydown", alPresionarTecla);
      targetEventos.removeEventListener("keyup", alSoltarTecla);
      targetEventos.removeEventListener("blur", alPerderFoco);
    }
  }

  return {
    obtenerEstado,
    actualizar,
    establecerModo,
    reiniciarPartida,
    conectar,
    destruir,
  };
}
