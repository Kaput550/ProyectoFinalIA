import * as THREE from "../libs/three.module.js";
import { CONFIG } from "./config.js";
import { crearMundoTemplo } from "./escena.js";
import { crearGestorObstaculos } from "./obstaculos.js";
import { crearControlEntrada } from "./entrada.js";
import { crearAudioTemplo } from "./audio.js";
import {
  crearInterfazJuego,
  leerMejorMarca,
  guardarMejorMarca,
} from "./ui.js";

// Bucle principal y máquina de estados de pantallas (JUEGO-05).

export const PANTALLAS = {
  INICIO: "inicio",
  CALIBRACION: "calibracion",
  JUEGO: "juego",
  PAUSA: "pausa",
  GAMEOVER: "gameover",
};

const MS_CONFIRMACION_REGRESO = 1000;
const MS_CUENTA_REGRESIVA = 3000;

/**
 * Máquina de estados pura para transiciones de pantalla y pausa automática (§5.4).
 */
export function crearMaquinaEstadosJuego() {
  let pantalla = PANTALLAS.INICIO;
  let pausaAutomatica = false;
  let faseAutoPausa = "inactiva"; // "inactiva" | "esperando" | "cuenta_regresiva"
  let msSinJugador = 0;
  let msConJugadorContinuo = 0;
  let cuentaRegresivaMs = 0;

  function reiniciarTemporizadoresPausa() {
    pausaAutomatica = false;
    faseAutoPausa = "inactiva";
    msSinJugador = 0;
    msConJugadorContinuo = 0;
    cuentaRegresivaMs = 0;
  }

  function irAInicio() {
    reiniciarTemporizadoresPausa();
    pantalla = PANTALLAS.INICIO;
    return pantalla;
  }

  function irACalibracion() {
    reiniciarTemporizadoresPausa();
    pantalla = PANTALLAS.CALIBRACION;
    return pantalla;
  }

  function iniciarJuego() {
    reiniciarTemporizadoresPausa();
    pantalla = PANTALLAS.JUEGO;
    return pantalla;
  }

  function pausarManual() {
    if (pantalla !== PANTALLAS.JUEGO) return pantalla;
    reiniciarTemporizadoresPausa();
    pantalla = PANTALLAS.PAUSA;
    return pantalla;
  }

  function reanudar() {
    if (pantalla !== PANTALLAS.PAUSA) return pantalla;
    reiniciarTemporizadoresPausa();
    pantalla = PANTALLAS.JUEGO;
    return pantalla;
  }

  function cancelarPausaAutomaticaPorTeclado() {
    if (pantalla === PANTALLAS.PAUSA) {
      pausaAutomatica = false;
      faseAutoPausa = "inactiva";
      msConJugadorContinuo = 0;
      cuentaRegresivaMs = 0;
    }
  }

  function finalizarPartida() {
    reiniciarTemporizadoresPausa();
    pantalla = PANTALLAS.GAMEOVER;
    return pantalla;
  }

  /**
   * Evalúa pausa automática y reanudación por cámara en cada paso de tiempo (ms).
   */
  function actualizarTemporizadoresCamara(dtMs, estadoEntrada) {
    const modo = estadoEntrada && estadoEntrada.modo;
    if (modo !== "camara") {
      msSinJugador = 0;
      if (pausaAutomatica) {
        cancelarPausaAutomaticaPorTeclado();
      }
      return { cambioPantalla: false, pantalla };
    }

    const hayJugador = Boolean(
      estadoEntrada.deteccionVigente &&
        estadoEntrada.ultimaDeteccion &&
        estadoEntrada.ultimaDeteccion.detected
    );

    if (pantalla === PANTALLAS.JUEGO) {
      if (hayJugador) {
        msSinJugador = 0;
      } else {
        msSinJugador += dtMs;
        if (msSinJugador > CONFIG.msPausaSinJugador) {
          pantalla = PANTALLAS.PAUSA;
          pausaAutomatica = true;
          faseAutoPausa = "esperando";
          msConJugadorContinuo = 0;
          cuentaRegresivaMs = 0;
          return { cambioPantalla: true, pantalla };
        }
      }
      return { cambioPantalla: false, pantalla };
    }

    if (pantalla === PANTALLAS.PAUSA && pausaAutomatica) {
      if (faseAutoPausa === "esperando") {
        if (hayJugador) {
          msConJugadorContinuo += dtMs;
          if (msConJugadorContinuo >= MS_CONFIRMACION_REGRESO) {
            faseAutoPausa = "cuenta_regresiva";
            cuentaRegresivaMs = MS_CUENTA_REGRESIVA;
          }
        } else {
          msConJugadorContinuo = 0;
        }
      } else if (faseAutoPausa === "cuenta_regresiva") {
        if (!hayJugador) {
          faseAutoPausa = "esperando";
          msConJugadorContinuo = 0;
          cuentaRegresivaMs = 0;
        } else {
          cuentaRegresivaMs -= dtMs;
          if (cuentaRegresivaMs <= 0) {
            reiniciarTemporizadoresPausa();
            pantalla = PANTALLAS.JUEGO;
            return { cambioPantalla: true, pantalla };
          }
        }
      }
    }

    return { cambioPantalla: false, pantalla };
  }

  function obtenerEstado() {
    return {
      pantalla,
      pausaAutomatica,
      faseAutoPausa,
      msSinJugador,
      msConJugadorContinuo,
      cuentaRegresivaMs,
    };
  }

  return {
    irAInicio,
    irACalibracion,
    iniciarJuego,
    pausarManual,
    reanudar,
    cancelarPausaAutomaticaPorTeclado,
    finalizarPartida,
    actualizarTemporizadoresCamara,
    obtenerEstado,
  };
}

function iniciarAplicacion() {
  const canvas = document.getElementById("canvas-juego");
  const mundo = crearMundoTemplo(window.innerWidth / window.innerHeight);
  const obstaculos = crearGestorObstaculos(mundo.escena);
  const audio = crearAudioTemplo();
  const hitboxJugador = new THREE.Box3();
  const maquina = crearMaquinaEstadosJuego();

  const renderizador = new THREE.WebGLRenderer({ canvas, antialias: true });
  renderizador.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
  renderizador.setSize(window.innerWidth, window.innerHeight);

  let mejorMarca = leerMejorMarca();
  let poseAnteriorJugador = "neutral";
  let ui = null;
  let entrada = null;

  function ajustarTamano() {
    mundo.camara.aspect = window.innerWidth / window.innerHeight;
    mundo.camara.updateProjectionMatrix();
    renderizador.setSize(window.innerWidth, window.innerHeight);
  }

  window.addEventListener("resize", ajustarTamano);

  function prepararNuevaPartida() {
    audio.desbloquear();
    entrada.reiniciarPartida();
    mundo.reiniciarJugador();
    obstaculos.reiniciar();
    obstaculos.grupoContenedor.visible = true;
    poseAnteriorJugador = "neutral";
    maquina.iniciarJuego();
    ui.mostrarPantalla(PANTALLAS.JUEGO);
  }

  function volverAInicio() {
    audio.desbloquear();
    entrada.reiniciarPartida();
    mundo.reiniciarJugador();
    obstaculos.grupoContenedor.visible = false;
    poseAnteriorJugador = "neutral";
    maquina.irAInicio();
    ui.mostrarPantalla(PANTALLAS.INICIO);
  }

  function irACalibracion() {
    audio.desbloquear();
    mundo.reiniciarJugador();
    obstaculos.grupoContenedor.visible = false;
    maquina.irACalibracion();
    ui.reiniciarCalibracion();
    ui.mostrarPantalla(PANTALLAS.CALIBRACION);
  }

  function pausarManualmente() {
    audio.desbloquear();
    if (maquina.obtenerEstado().pantalla !== PANTALLAS.JUEGO) return;
    maquina.pausarManual();
    ui.mostrarPantalla(PANTALLAS.PAUSA);
    ui.actualizarPausa({
      ...maquina.obtenerEstado(),
      modo: entrada.obtenerEstado().modo,
    });
  }

  function reanudarPartida() {
    audio.desbloquear();
    if (maquina.obtenerEstado().pantalla !== PANTALLAS.PAUSA) return;
    maquina.reanudar();
    ui.mostrarPantalla(PANTALLAS.JUEGO);
  }

  function cambiarATecladoDesdePausa() {
    audio.desbloquear();
    entrada.establecerModo("teclado");
    maquina.cancelarPausaAutomaticaPorTeclado();
    ui.actualizarPausa({
      ...maquina.obtenerEstado(),
      modo: entrada.obtenerEstado().modo,
    });
  }

  entrada = crearControlEntrada({
    modoInicial: "camara",
    onAccionTecla: (accion) => {
      audio.desbloquear();
      const estadoActual = maquina.obtenerEstado().pantalla;

      if (accion === "depuracion") {
        ui.alternarDepuracion();
        return;
      }

      if (accion === "pausa") {
        if (estadoActual === PANTALLAS.JUEGO) {
          pausarManualmente();
        } else if (estadoActual === PANTALLAS.PAUSA) {
          reanudarPartida();
        }
        return;
      }

      if (accion === "confirmar") {
        if (
          estadoActual === PANTALLAS.INICIO ||
          estadoActual === PANTALLAS.CALIBRACION ||
          estadoActual === PANTALLAS.GAMEOVER
        ) {
          prepararNuevaPartida();
        }
      }
    },
  });

  ui = crearInterfazJuego({
    onCambiarModo: (nuevoModo) => {
      audio.desbloquear();
      entrada.establecerModo(nuevoModo);
    },
    onIrACalibracion: irACalibracion,
    onIniciarJuego: prepararNuevaPartida,
    onVolverInicio: volverAInicio,
    onContinuar: reanudarPartida,
    onCambiarATecladoEnPausa: cambiarATecladoDesdePausa,
    onPausarManual: pausarManualmente,
    onReintentar: prepararNuevaPartida,
  });

  // Estado inicial en pantalla de Inicio
  obstaculos.grupoContenedor.visible = false;
  ui.mostrarPantalla(PANTALLAS.INICIO);
  entrada.conectar();

  // Métricas de rendimiento del bucle a 60 FPS
  let anteriorMs = performance.now();
  let framesAcumulados = 0;
  let inicioVentanaMs = anteriorMs;
  let fpsJuego = 60;
  window.__fpsJuego = fpsJuego;

  function bucleRender(ahoraMs) {
    requestAnimationFrame(bucleRender);

    const dt = Math.min(Math.max((ahoraMs - anteriorMs) / 1000, 0), 0.05);
    anteriorMs = ahoraMs;
    const ahoraEpochMs = Date.now();

    entrada.actualizar(ahoraEpochMs);
    const estadoEntrada = entrada.obtenerEstado();
    const transicion = maquina.actualizarTemporizadoresCamara(
      dt * 1000,
      estadoEntrada
    );

    if (transicion.cambioPantalla) {
      ui.mostrarPantalla(transicion.pantalla);
    }

    const estadoMaquina = maquina.obtenerEstado();
    const pantallaActual = estadoMaquina.pantalla;

    if (pantallaActual === PANTALLAS.INICIO) {
      mundo.actualizarEscena(dt, CONFIG.velocidadInicial * 0.65, {
        carril: 1,
        pose: "neutral",
      });
      ui.actualizarInicio(estadoEntrada, mejorMarca);
    } else if (pantallaActual === PANTALLAS.CALIBRACION) {
      mundo.actualizarEscena(dt, CONFIG.velocidadInicial * 0.65, {
        carril: 1,
        pose: "neutral",
      });
      ui.actualizarCalibracion(estadoEntrada, ahoraEpochMs);
    } else if (pantallaActual === PANTALLAS.JUEGO) {
      let estadoPartida = obstaculos.obtenerEstado();

      mundo.actualizarEscena(dt, estadoPartida.velocidad, {
        carril: estadoEntrada.carril,
        pose: estadoEntrada.pose,
      });

      const estadoJugador = mundo.obtenerEstadoJugador();
      if (estadoJugador.poseActiva !== poseAnteriorJugador) {
        if (estadoJugador.poseActiva === "salto") {
          audio.reproducirSalto();
        } else if (estadoJugador.poseActiva === "agachado") {
          audio.reproducirDeslizar();
        } else if (estadoJugador.poseActiva === "escudo") {
          audio.reproducirEscudo();
        }
        poseAnteriorJugador = estadoJugador.poseActiva;
      }

      mundo.obtenerHitboxJugador(hitboxJugador);
      estadoPartida = obstaculos.actualizar(dt, hitboxJugador, estadoJugador);

      if (estadoPartida.eventos.reliquiaRecogida) {
        audio.reproducirReliquia();
      }
      if (estadoPartida.eventos.muroRoto) {
        audio.reproducirMuroRoto();
      }
      if (estadoPartida.eventos.choque) {
        audio.reproducirChoque();
      }

      ui.actualizarJuego({
        estadoEntrada,
        estadoJugador,
        estadoPartida,
        fpsJuego,
        ahoraEpochMs,
      });

      if (estadoPartida.terminado) {
        const resultadoMarca = guardarMejorMarca(estadoPartida.puntaje);
        mejorMarca = resultadoMarca.mejorMarca;
        maquina.finalizarPartida();
        ui.mostrarGameOver({
          estadoPartida,
          mejorMarca,
          esNuevoRecord: resultadoMarca.esNuevoRecord,
        });
        ui.mostrarPantalla(PANTALLAS.GAMEOVER);
      }
    } else if (pantallaActual === PANTALLAS.PAUSA) {
      // Escena congelada en Pausa; solo se actualiza el estado del modal
      ui.actualizarPausa({
        ...estadoMaquina,
        modo: estadoEntrada.modo,
      });
    }
    // En Game Over la escena también permanece congelada

    framesAcumulados += 1;
    const transcurridoMs = ahoraMs - inicioVentanaMs;
    if (transcurridoMs >= 500) {
      fpsJuego = Math.round((framesAcumulados * 1000) / transcurridoMs);
      window.__fpsJuego = fpsJuego;
      framesAcumulados = 0;
      inicioVentanaMs = ahoraMs;
    }

    renderizador.render(mundo.escena, mundo.camara);
  }

  requestAnimationFrame(bucleRender);
}

if (typeof document !== "undefined" && typeof window !== "undefined") {
  iniciarAplicacion();
}
