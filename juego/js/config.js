// Parámetros centralizados del juego 3D (specs/spec_juego.md §8)
// Cualquier ajuste de calibración, física o red debe hacerse aquí.

export const CONFIG = {
  // Comunicación WebSocket con el módulo de visión
  urlWs: "ws://localhost:8765",

  // Límites horizontales normalizados [0, 1] entre carriles y margen de histéresis
  limitesCarril: [1 / 3, 2 / 3],
  margenHisteresis: 0.05,

  // Confirmación de poses (frames consecutivos) y tiempos de seguridad
  framesDebounce: 3,
  msDatosViejos: 500,
  msPausaSinJugador: 2000,
  reintentosMs: [1000, 2000, 4000, 5000],

  // Posiciones de los 3 carriles en el mundo 3D
  posicionesCarril: [-2.5, 0, 2.5],

  // Velocidad y generación de obstáculos
  velocidadInicial: 10,
  velocidadMaxima: 24,
  distanciaVelocidadMaxima: 500,
  distanciaAparicion: 80,
  segundosEntreFilas: 1.2,

  // Parámetros del salto
  duracionSalto: 0.7,
  alturaSalto: 1.8,
};
