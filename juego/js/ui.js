import { ESTADOS_CONEXION } from "./entrada.js";

// Interfaz de usuario (5 pantallas, HUD, overlay PiP, depuración y mejor marca en localStorage).

export const CLAVE_MEJOR_MARCA = "templo_antiguo_mejor_marca";

const NOMBRE_CARRIL = ["Izquierdo", "Centro", "Derecho"];
const POSES = ["neutral", "salto", "agachado", "escudo"];

/**
 * Traduce el estado de conexión WebSocket al texto y color exactos del contrato (§7).
 */
export function formatearEstadoConexion(conexion, segundosReintento = 0) {
  if (conexion === ESTADOS_CONEXION.CONECTADO) {
    return { texto: "Cámara conectada", nivel: "verde" };
  }
  if (conexion === ESTADOS_CONEXION.SIN_DATOS) {
    return { texto: "Sin datos de cámara", nivel: "amarillo" };
  }
  if (conexion === ESTADOS_CONEXION.CONECTANDO) {
    return { texto: "Conectando…", nivel: "amarillo" };
  }
  const seg = Math.max(0, Math.round(Number(segundosReintento) || 0));
  return { texto: `Reintentando en ${seg} s`, nivel: "rojo" };
}

/**
 * Evalúa si el cuerpo completo está dentro del cuadro según spec_juego.md §7.
 */
export function evaluarEncuadreCuerpo(deteccionVigente, ultimaDeteccion) {
  if (!deteccionVigente || !ultimaDeteccion || !ultimaDeteccion.detected) {
    return {
      enCuadro: false,
      tipo: "naranja",
      mensaje: "Colócate frente a la cámara para detectar tu cuerpo",
    };
  }

  const { y, h } = ultimaDeteccion;
  const bordeSuperior = y - h / 2;
  const bordeInferior = y + h / 2;

  if (bordeSuperior > 0.02 && bordeInferior < 0.98) {
    return {
      enCuadro: true,
      tipo: "verde",
      mensaje: "Cuerpo completo en cuadro",
    };
  }

  return {
    enCuadro: false,
    tipo: "naranja",
    mensaje: "Aléjate o ajusta la cámara para encuadrar cuerpo completo",
  };
}

export function leerMejorMarca(storage = obtenerStorageSeguro()) {
  if (!storage || typeof storage.getItem !== "function") {
    return 0;
  }
  try {
    const crudo = storage.getItem(CLAVE_MEJOR_MARCA);
    const valor = Number.parseInt(crudo || "0", 10);
    return Number.isFinite(valor) && valor > 0 ? valor : 0;
  } catch {
    return 0;
  }
}

export function guardarMejorMarca(puntaje, storage = obtenerStorageSeguro()) {
  const puntajeEntero = Math.max(0, Math.floor(Number(puntaje) || 0));
  const marcaAnterior = leerMejorMarca(storage);
  const esNuevoRecord = puntajeEntero > marcaAnterior;
  const mejorMarca = esNuevoRecord ? puntajeEntero : marcaAnterior;

  if (esNuevoRecord && storage && typeof storage.setItem === "function") {
    try {
      storage.setItem(CLAVE_MEJOR_MARCA, String(mejorMarca));
    } catch {
      // Ignorar si localStorage está restringido
    }
  }

  return { mejorMarca, esNuevoRecord };
}

function obtenerStorageSeguro() {
  try {
    return typeof globalThis !== "undefined" && "localStorage" in globalThis
      ? globalThis.localStorage
      : null;
  } catch {
    return null;
  }
}

/**
 * Gestiona las 5 pantallas, el HUD en partida, el overlay PiP y la línea de depuración.
 */
export function crearInterfazJuego(opciones = {}) {
  const {
    doc = typeof document !== "undefined" ? document : null,
    onCambiarModo = null,
    onIrACalibracion = null,
    onIniciarJuego = null,
    onVolverInicio = null,
    onContinuar = null,
    onCambiarATecladoEnPausa = null,
    onPausarManual = null,
    onReintentar = null,
  } = opciones;

  if (!doc) {
    throw new Error("crearInterfazJuego requiere un documento DOM válido.");
  }

  const porId = (id) => doc.getElementById(id);

  // Secciones principales (5 pantallas)
  const pantallas = {
    inicio: porId("pantalla-inicio"),
    calibracion: porId("pantalla-calibracion"),
    juego: porId("hud-juego"),
    pausa: porId("pantalla-pausa"),
    gameover: porId("pantalla-gameover"),
  };

  // Pantalla 1: Inicio
  const btnModoCamara = porId("btn-modo-camara");
  const btnModoTeclado = porId("btn-modo-teclado");
  const wsEstadoInicio = porId("ws-estado-inicio");
  const inicioMejorMarca = porId("inicio-mejor-marca");
  const btnCalibrar = porId("btn-calibrar");
  const btnJugar = porId("btn-jugar");

  // Pantalla 2: Calibración
  const calVideoImg = porId("cal-video-img");
  const calVideoVacio = porId("cal-video-vacio");
  const calCarriles = [
    porId("cal-carril-0"),
    porId("cal-carril-1"),
    porId("cal-carril-2"),
  ];
  const calAvisoEncuadre = porId("cal-aviso-encuadre");
  const calClase = porId("cal-clase");
  const calConfianza = porId("cal-confianza");
  const calFpsYolo = porId("cal-fps-yolo");
  const calCarrilTexto = porId("cal-carril-texto");
  const calPosesConteo = porId("cal-poses-conteo");
  const calIndicadoresPose = {
    neutral: porId("cal-pose-neutral"),
    salto: porId("cal-pose-salto"),
    agachado: porId("cal-pose-agachado"),
    escudo: porId("cal-pose-escudo"),
  };
  const btnCalVolver = porId("btn-cal-volver");
  const btnCalListo = porId("btn-cal-listo");

  // Pantalla 3: HUD, Depuración y PiP
  const hudPuntos = porId("hud-puntos");
  const hudDistancia = porId("hud-distancia");
  const hudReliquias = porId("hud-reliquias");
  const hudPose = porId("hud-pose");
  const hudEscudo = porId("hud-escudo");
  const hudWsEstado = porId("hud-ws-estado");
  const btnHudPausa = porId("btn-hud-pausa");

  const lineaDepuracion = porId("linea-depuracion");
  const debugFpsJuego = porId("debug-fps-juego");
  const debugFpsYolo = porId("debug-fps-yolo");
  const debugLatencia = porId("debug-latencia");
  const debugXCruda = porId("debug-x-cruda");

  const pipCamara = porId("pip-camara");
  const pipImg = porId("pip-img");

  // Pantalla 4: Pausa
  const pausaTitulo = porId("pausa-titulo");
  const pausaMensaje = porId("pausa-mensaje");
  const pausaCuenta = porId("pausa-cuenta");
  const btnPausaContinuar = porId("btn-pausa-continuar");
  const btnPausaTeclado = porId("btn-pausa-teclado");
  const btnPausaInicio = porId("btn-pausa-inicio");

  // Pantalla 5: Game Over
  const goNuevoRecord = porId("go-nuevo-record");
  const goMotivo = porId("go-motivo");
  const goPuntaje = porId("go-puntaje");
  const goDistancia = porId("go-distancia");
  const goReliquias = porId("go-reliquias");
  const goMuros = porId("go-muros");
  const goMejorMarca = porId("go-mejor-marca");
  const btnGoInicio = porId("btn-go-inicio");
  const btnGoReintentar = porId("btn-go-reintentar");

  // Caché de UI para evitar manipulaciones redundantes a 60 FPS
  let depuracionVisible = false;
  let urlCalibracionActual = null;
  let urlPipActual = null;
  let ultimoTextoWsInicio = "";
  let ultimoTextoWsHud = "";
  let ultimoCarrilCal = -1;

  const posesConfirmadas = {
    neutral: false,
    salto: false,
    agachado: false,
    escudo: false,
  };

  function asignarTextoSiCambio(el, valor) {
    if (!el) return;
    const texto = String(valor);
    if (el.textContent !== texto) {
      el.textContent = texto;
    }
  }

  function aplicarInsigniaWs(el, estadoWs, cacheAnterior) {
    if (!el) return cacheAnterior;
    const { texto, nivel } = formatearEstadoConexion(
      estadoWs.conexion,
      estadoWs.segundosReintento
    );
    const clave = `${nivel}:${texto}`;
    if (clave === cacheAnterior) return cacheAnterior;

    el.textContent = texto;
    el.className = `insignia-ws estado-${nivel}`;
    return clave;
  }

  function refrescarIndicadoresCalibracion() {
    let total = 0;
    for (let i = 0; i < POSES.length; i += 1) {
      const pose = POSES[i];
      const confirmada = Boolean(posesConfirmadas[pose]);
      if (confirmada) total += 1;

      const el = calIndicadoresPose[pose];
      if (!el) continue;
      el.classList.toggle("confirmada", confirmada);
      const icono = el.querySelector(".pose-estado");
      if (icono) {
        asignarTextoSiCambio(icono, confirmada ? "✓" : "○");
      }
    }
    asignarTextoSiCambio(calPosesConteo, `${total} / 4`);
  }

  function mostrarPantalla(nombrePantalla) {
    if (pantallas.inicio) {
      pantallas.inicio.hidden = nombrePantalla !== "inicio";
    }
    if (pantallas.calibracion) {
      pantallas.calibracion.hidden = nombrePantalla !== "calibracion";
    }
    if (pantallas.juego) {
      // El HUD permanece visible debajo del modal de pausa
      pantallas.juego.hidden =
        nombrePantalla !== "juego" && nombrePantalla !== "pausa";
    }
    if (pantallas.pausa) {
      pantallas.pausa.hidden = nombrePantalla !== "pausa";
    }
    if (pantallas.gameover) {
      pantallas.gameover.hidden = nombrePantalla !== "gameover";
    }
  }

  function reiniciarCalibracion() {
    for (let i = 0; i < POSES.length; i += 1) {
      posesConfirmadas[POSES[i]] = false;
    }
    refrescarIndicadoresCalibracion();
  }

  function actualizarInicio(estadoEntrada, mejorMarca) {
    const esCamara = estadoEntrada.modo === "camara";
    if (btnModoCamara) {
      btnModoCamara.classList.toggle("activo", esCamara);
      btnModoCamara.setAttribute("aria-pressed", String(esCamara));
    }
    if (btnModoTeclado) {
      btnModoTeclado.classList.toggle("activo", !esCamara);
      btnModoTeclado.setAttribute("aria-pressed", String(!esCamara));
    }
    ultimoTextoWsInicio = aplicarInsigniaWs(
      wsEstadoInicio,
      estadoEntrada,
      ultimoTextoWsInicio
    );
    asignarTextoSiCambio(inicioMejorMarca, mejorMarca);
  }

  function actualizarCalibracion(estadoEntrada, ahoraEpochMs = Date.now()) {
    const tieneFrameReciente = Boolean(
      estadoEntrada.ultimoFrameUrl &&
        estadoEntrada.ultimoFrameMs !== null &&
        ahoraEpochMs - estadoEntrada.ultimoFrameMs <= 1000
    );

    if (calVideoImg && calVideoVacio) {
      if (tieneFrameReciente) {
        if (urlCalibracionActual !== estadoEntrada.ultimoFrameUrl) {
          calVideoImg.src = estadoEntrada.ultimoFrameUrl;
          urlCalibracionActual = estadoEntrada.ultimoFrameUrl;
        }
        calVideoImg.hidden = false;
        calVideoVacio.hidden = true;
      } else {
        calVideoImg.hidden = true;
        calVideoVacio.hidden = false;
      }
    }

    if (estadoEntrada.carril !== ultimoCarrilCal) {
      for (let i = 0; i < calCarriles.length; i += 1) {
        if (calCarriles[i]) {
          calCarriles[i].classList.toggle("carril-activo", i === estadoEntrada.carril);
        }
      }
      ultimoCarrilCal = estadoEntrada.carril;
    }
    asignarTextoSiCambio(
      calCarrilTexto,
      NOMBRE_CARRIL[estadoEntrada.carril] || "Centro"
    );

    const det = estadoEntrada.ultimaDeteccion;
    const hayDeteccion = Boolean(
      estadoEntrada.deteccionVigente && det && det.detected
    );

    asignarTextoSiCambio(
      calClase,
      hayDeteccion && det.clase ? det.clase : estadoEntrada.modo === "teclado" ? estadoEntrada.pose : "—"
    );
    asignarTextoSiCambio(
      calConfianza,
      hayDeteccion ? `${Math.round(det.conf * 100)} %` : "0 %"
    );
    asignarTextoSiCambio(
      calFpsYolo,
      det && Number.isFinite(det.fps) ? det.fps.toFixed(1) : "0.0"
    );

    const encuadre = evaluarEncuadreCuerpo(estadoEntrada.deteccionVigente, det);
    if (calAvisoEncuadre) {
      asignarTextoSiCambio(calAvisoEncuadre, encuadre.mensaje);
      calAvisoEncuadre.className = `insignia-encuadre encuadre-${encuadre.tipo}`;
    }

    // Enciende y mantiene marcadas las 4 poses conforme se confirman
    const puedeConfirmar = hayDeteccion || estadoEntrada.modo === "teclado";
    if (puedeConfirmar && POSES.includes(estadoEntrada.pose)) {
      if (!posesConfirmadas[estadoEntrada.pose]) {
        posesConfirmadas[estadoEntrada.pose] = true;
        refrescarIndicadoresCalibracion();
      }
    }
  }

  function actualizarJuego({
    estadoEntrada,
    estadoJugador,
    estadoPartida,
    fpsJuego,
    ahoraEpochMs = Date.now(),
  }) {
    asignarTextoSiCambio(hudPuntos, estadoPartida.puntaje);
    asignarTextoSiCambio(hudDistancia, `${Math.floor(estadoPartida.distancia)} m`);
    asignarTextoSiCambio(hudReliquias, estadoPartida.reliquias);
    asignarTextoSiCambio(hudPose, estadoJugador.poseActiva);

    if (hudEscudo) {
      const activo = Boolean(estadoJugador.escudoActivo);
      hudEscudo.classList.toggle("escudo-activo", activo);
      asignarTextoSiCambio(
        hudEscudo,
        activo ? "Escudo: ACTIVO" : "Escudo: Inactivo"
      );
    }

    ultimoTextoWsHud = aplicarInsigniaWs(
      hudWsEstado,
      estadoEntrada,
      ultimoTextoWsHud
    );

    // Overlay PiP 240×180 (oculto en teclado o sin frames por > 1000 ms)
    if (pipCamara && pipImg) {
      const mostrarPip = Boolean(
        estadoEntrada.modo === "camara" &&
          estadoEntrada.ultimoFrameUrl &&
          estadoEntrada.ultimoFrameMs !== null &&
          ahoraEpochMs - estadoEntrada.ultimoFrameMs <= 1000
      );

      pipCamara.hidden = !mostrarPip;
      if (mostrarPip && urlPipActual !== estadoEntrada.ultimoFrameUrl) {
        pipImg.src = estadoEntrada.ultimoFrameUrl;
        urlPipActual = estadoEntrada.ultimoFrameUrl;
      }
    }

    // Línea de depuración opcional (tecla F)
    if (lineaDepuracion) {
      lineaDepuracion.hidden = !depuracionVisible;
      if (depuracionVisible) {
        const det = estadoEntrada.ultimaDeteccion;
        const fpsYolo = det && Number.isFinite(det.fps) ? det.fps.toFixed(1) : "0.0";
        const xCruda =
          estadoEntrada.deteccionVigente && det && det.detected
            ? det.x.toFixed(3)
            : "—";

        asignarTextoSiCambio(debugFpsJuego, `${Math.round(fpsJuego || 0)} FPS`);
        asignarTextoSiCambio(debugFpsYolo, `${fpsYolo} FPS`);
        asignarTextoSiCambio(debugLatencia, `${Math.round(estadoEntrada.latenciaMs || 0)} ms`);
        asignarTextoSiCambio(debugXCruda, xCruda);
      }
    }
  }

  function actualizarPausa({
    pausaAutomatica,
    faseAutoPausa,
    cuentaRegresivaMs,
    modo,
  }) {
    if (pausaAutomatica) {
      if (faseAutoPausa === "cuenta_regresiva") {
        const seg = Math.max(1, Math.ceil((cuentaRegresivaMs || 0) / 1000));
        asignarTextoSiCambio(pausaTitulo, "¡Jugador detectado!");
        asignarTextoSiCambio(
          pausaMensaje,
          "Mantente en cuadro. Reanudando la partida…"
        );
        if (pausaCuenta) {
          pausaCuenta.hidden = false;
          asignarTextoSiCambio(pausaCuenta, `${seg}…`);
        }
      } else {
        asignarTextoSiCambio(pausaTitulo, "Vuelve al cuadro");
        asignarTextoSiCambio(
          pausaMensaje,
          "No se detecta jugador frente a la cámara. Regresa al cuadro para reanudar."
        );
        if (pausaCuenta) {
          pausaCuenta.hidden = true;
        }
      }
    } else {
      asignarTextoSiCambio(pausaTitulo, "Partida en pausa");
      asignarTextoSiCambio(
        pausaMensaje,
        "Presiona P, Esc o Continuar para reanudar la carrera."
      );
      if (pausaCuenta) {
        pausaCuenta.hidden = true;
      }
    }

    if (btnPausaTeclado) {
      btnPausaTeclado.hidden = modo !== "camara";
    }
  }

  function mostrarGameOver({ estadoPartida, mejorMarca, esNuevoRecord }) {
    if (goNuevoRecord) {
      goNuevoRecord.hidden = !esNuevoRecord;
    }
    const motivo = estadoPartida.motivoFin
      ? `Choque con ${estadoPartida.motivoFin}.`
      : "Has chocado con un obstáculo.";
    asignarTextoSiCambio(goMotivo, motivo);
    asignarTextoSiCambio(goPuntaje, estadoPartida.puntaje);
    asignarTextoSiCambio(goDistancia, `${Math.floor(estadoPartida.distancia)} m`);
    asignarTextoSiCambio(goReliquias, estadoPartida.reliquias);
    asignarTextoSiCambio(goMuros, estadoPartida.murosRotos);
    asignarTextoSiCambio(goMejorMarca, mejorMarca);
  }

  function establecerDepuracionVisible(visible) {
    depuracionVisible = Boolean(visible);
    if (lineaDepuracion) {
      lineaDepuracion.hidden = !depuracionVisible;
    }
  }

  function alternarDepuracion() {
    establecerDepuracionVisible(!depuracionVisible);
    return depuracionVisible;
  }

  // Registro de eventos de botones
  if (btnModoCamara) {
    btnModoCamara.addEventListener("click", () => {
      if (typeof onCambiarModo === "function") onCambiarModo("camara");
    });
  }
  if (btnModoTeclado) {
    btnModoTeclado.addEventListener("click", () => {
      if (typeof onCambiarModo === "function") onCambiarModo("teclado");
    });
  }
  if (btnCalibrar) {
    btnCalibrar.addEventListener("click", () => {
      if (typeof onIrACalibracion === "function") onIrACalibracion();
    });
  }
  if (btnJugar) {
    btnJugar.addEventListener("click", () => {
      if (typeof onIniciarJuego === "function") onIniciarJuego();
    });
  }
  if (btnCalVolver) {
    btnCalVolver.addEventListener("click", () => {
      if (typeof onVolverInicio === "function") onVolverInicio();
    });
  }
  if (btnCalListo) {
    btnCalListo.addEventListener("click", () => {
      if (typeof onIniciarJuego === "function") onIniciarJuego();
    });
  }
  if (btnHudPausa) {
    btnHudPausa.addEventListener("click", () => {
      if (typeof onPausarManual === "function") onPausarManual();
    });
  }
  if (btnPausaContinuar) {
    btnPausaContinuar.addEventListener("click", () => {
      if (typeof onContinuar === "function") onContinuar();
    });
  }
  if (btnPausaTeclado) {
    btnPausaTeclado.addEventListener("click", () => {
      if (typeof onCambiarATecladoEnPausa === "function") {
        onCambiarATecladoEnPausa();
      }
    });
  }
  if (btnPausaInicio) {
    btnPausaInicio.addEventListener("click", () => {
      if (typeof onVolverInicio === "function") onVolverInicio();
    });
  }
  if (btnGoInicio) {
    btnGoInicio.addEventListener("click", () => {
      if (typeof onVolverInicio === "function") onVolverInicio();
    });
  }
  if (btnGoReintentar) {
    btnGoReintentar.addEventListener("click", () => {
      if (typeof onReintentar === "function") onReintentar();
    });
  }

  return {
    mostrarPantalla,
    reiniciarCalibracion,
    actualizarInicio,
    actualizarCalibracion,
    actualizarJuego,
    actualizarPausa,
    mostrarGameOver,
    alternarDepuracion,
    establecerDepuracionVisible,
  };
}
