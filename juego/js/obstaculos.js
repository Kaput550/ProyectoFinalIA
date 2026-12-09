import * as THREE from "../libs/three.module.js";
import { CONFIG } from "./config.js";

// Generación de obstáculos, reliquias, colisiones AABB y puntuación (JUEGO-03).

export const TIPOS_OBSTACULO = [
  "tronco_bajo",
  "arco_bajo",
  "muro_agrietado",
  "columna_caida",
];

const TIPOS_SIN_COLUMNA = ["tronco_bajo", "arco_bajo", "muro_agrietado"];

const NOMBRE_OBSTACULO = {
  tronco_bajo: "tronco bajo",
  arco_bajo: "arco bajo",
  muro_agrietado: "muro agrietado",
  columna_caida: "columna caída",
};

const LIMITE_ELIMINACION_Z = 10;
const PROBABILIDAD_RELIQUIA = 0.65;
const DURACION_FRAGMENTOS = 0.35;

/**
 * Gestiona la generación de filas, movimiento, colisiones AABB, reliquias y puntuación.
 * No accede al DOM ni a `window` para mantener la lógica verificable.
 */
export function crearGestorObstaculos(
  escena,
  rng = Math.random,
  onFilaGenerada = null
) {
  const grupoContenedor = new THREE.Group();
  escena.add(grupoContenedor);

  // --- Geometrías y materiales compartidos (cero fugas de GPU) ---
  const matTronco = new THREE.MeshLambertMaterial({ color: 0x6b4423 });
  const matTroncoCorte = new THREE.MeshLambertMaterial({ color: 0xa67c52 });
  const matPiedraArco = new THREE.MeshLambertMaterial({ color: 0x725941 });
  const matMuroBase = new THREE.MeshLambertMaterial({ color: 0x5f4e3d });
  const matGrietaClara = new THREE.MeshBasicMaterial({ color: 0xf6d58e });
  const matColumnaOscura = new THREE.MeshLambertMaterial({ color: 0x2f251d });
  const matColumnaBanda = new THREE.MeshLambertMaterial({ color: 0x453527 });
  const matReliquia = new THREE.MeshLambertMaterial({
    color: 0xf4c95d,
    emissive: 0x6b4b09,
  });
  const matAroReliquia = new THREE.MeshBasicMaterial({ color: 0xffe8a3 });
  const matFragmento = new THREE.MeshLambertMaterial({ color: 0x8b7355 });

  // Tronco bajo
  const geoTroncoCuerpo = new THREE.CylinderGeometry(0.36, 0.36, 1.9, 10);
  const geoTroncoTapa = new THREE.CylinderGeometry(0.3, 0.3, 1.94, 10);

  // Arco bajo
  const geoPosteArco = new THREE.BoxGeometry(0.24, 2.55, 0.48);
  const geoDintelArco = new THREE.BoxGeometry(2.28, 1.5, 0.84);
  const geoMolduraArco = new THREE.BoxGeometry(2.36, 0.18, 0.92);

  // Muro agrietado
  const geoMuro = new THREE.BoxGeometry(1.8, 2.5, 0.65);
  const geoGrieta = new THREE.BoxGeometry(0.12, 1.1, 0.04);
  const geoGrietaCorta = new THREE.BoxGeometry(0.55, 0.1, 0.04);

  // Columna caída
  const geoColumnaBase = new THREE.BoxGeometry(1.9, 0.45, 1.05);
  const geoColumnaFuste = new THREE.BoxGeometry(1.56, 2.15, 0.88);
  const geoColumnaRemate = new THREE.BoxGeometry(1.86, 0.25, 1.0);

  // Reliquia y fragmentos
  const geoReliquia = new THREE.OctahedronGeometry(0.36, 0);
  const geoAroReliquia = new THREE.TorusGeometry(0.46, 0.035, 6, 18);
  const geoFragmento = new THREE.BoxGeometry(0.34, 0.34, 0.34);

  function crearMallaObstaculo(tipo) {
    const grupo = new THREE.Group();

    if (tipo === "tronco_bajo") {
      const cuerpo = new THREE.Mesh(geoTroncoCuerpo, matTronco);
      cuerpo.rotation.z = Math.PI / 2;
      cuerpo.position.y = 0.38;
      const corte = new THREE.Mesh(geoTroncoTapa, matTroncoCorte);
      corte.rotation.z = Math.PI / 2;
      corte.position.y = 0.38;
      grupo.add(cuerpo, corte);
      return grupo;
    }

    if (tipo === "arco_bajo") {
      const posteIzq = new THREE.Mesh(geoPosteArco, matPiedraArco);
      posteIzq.position.set(-1.02, 1.275, 0);
      const posteDer = new THREE.Mesh(geoPosteArco, matPiedraArco);
      posteDer.position.set(1.02, 1.275, 0);
      const dintel = new THREE.Mesh(geoDintelArco, matPiedraArco);
      dintel.position.y = 1.8;
      const moldura = new THREE.Mesh(geoMolduraArco, matColumnaBanda);
      moldura.position.y = 1.14;
      grupo.add(posteIzq, posteDer, dintel, moldura);
      return grupo;
    }

    if (tipo === "muro_agrietado") {
      const bloque = new THREE.Mesh(geoMuro, matMuroBase);
      bloque.position.y = 1.25;
      const grieta1 = new THREE.Mesh(geoGrieta, matGrietaClara);
      grieta1.position.set(-0.26, 1.45, 0.33);
      grieta1.rotation.z = 0.32;
      const grieta2 = new THREE.Mesh(geoGrieta, matGrietaClara);
      grieta2.position.set(0.24, 1.05, 0.33);
      grieta2.rotation.z = -0.28;
      const grieta3 = new THREE.Mesh(geoGrietaCorta, matGrietaClara);
      grieta3.position.set(0.0, 1.25, 0.33);
      grieta3.rotation.z = 0.15;
      grupo.add(bloque, grieta1, grieta2, grieta3);
      return grupo;
    }

    // columna_caida
    const base = new THREE.Mesh(geoColumnaBase, matColumnaOscura);
    base.position.y = 0.225;
    const fuste = new THREE.Mesh(geoColumnaFuste, matColumnaOscura);
    fuste.position.y = 1.525;
    const banda = new THREE.Mesh(geoColumnaRemate, matColumnaBanda);
    banda.position.y = 2.725;
    grupo.add(base, fuste, banda);
    return grupo;
  }

  function crearMallaReliquia() {
    const grupo = new THREE.Group();
    const gema = new THREE.Mesh(geoReliquia, matReliquia);
    gema.position.y = 1.05;
    const aro = new THREE.Mesh(geoAroReliquia, matAroReliquia);
    aro.position.y = 1.05;
    grupo.add(gema, aro);
    return grupo;
  }

  function actualizarHitboxEntidad(entidad) {
    const { x, z } = entidad.malla.position;
    if (entidad.esReliquia) {
      entidad.hitbox.min.set(x - 0.55, 0.4, z - 0.55);
      entidad.hitbox.max.set(x + 0.55, 1.7, z + 0.55);
      return;
    }

    if (entidad.tipo === "tronco_bajo") {
      entidad.hitbox.min.set(x - 0.75, 0.0, z - 0.38);
      entidad.hitbox.max.set(x + 0.75, 0.75, z + 0.38);
    } else if (entidad.tipo === "arco_bajo") {
      entidad.hitbox.min.set(x - 0.78, 1.05, z - 0.42);
      entidad.hitbox.max.set(x + 0.78, 2.55, z + 0.42);
    } else if (entidad.tipo === "muro_agrietado") {
      entidad.hitbox.min.set(x - 0.78, 0.0, z - 0.35);
      entidad.hitbox.max.set(x + 0.78, 2.5, z + 0.35);
    } else {
      // columna_caida
      entidad.hitbox.min.set(x - 0.8, 0.0, z - 0.45);
      entidad.hitbox.max.set(x + 0.8, 2.85, z + 0.45);
    }
  }

  // --- Estado de la partida ---
  const entidades = [];
  const efectosFragmentos = [];

  let distancia = 0;
  let reliquias = 0;
  let murosRotos = 0;
  let velocidadActual = CONFIG.velocidadInicial;
  let distanciaDesdeUltimaFila = 0;
  let terminado = false;
  let motivoFin = "";
  let tiempoTotal = 0;

  function insertarObstaculo(tipo, carril, z) {
    const malla = crearMallaObstaculo(tipo);
    malla.position.set(CONFIG.posicionesCarril[carril], 0, z);
    grupoContenedor.add(malla);

    const entidad = {
      esReliquia: false,
      tipo,
      carril,
      activa: true,
      malla,
      hitbox: new THREE.Box3(),
    };
    actualizarHitboxEntidad(entidad);
    entidades.push(entidad);
    return entidad;
  }

  function insertarReliquia(carril, z) {
    const malla = crearMallaReliquia();
    malla.position.set(CONFIG.posicionesCarril[carril], 0, z);
    grupoContenedor.add(malla);

    const entidad = {
      esReliquia: true,
      tipo: "reliquia",
      carril,
      activa: true,
      malla,
      hitbox: new THREE.Box3(),
    };
    actualizarHitboxEntidad(entidad);
    entidades.push(entidad);
    return entidad;
  }

  function lanzarEfectoRuptura(x, z) {
    const grupo = new THREE.Group();
    grupo.position.set(x, 1.1, z);
    const piezas = [];
    for (let i = 0; i < 6; i += 1) {
      const pieza = new THREE.Mesh(geoFragmento, matFragmento);
      const angulo = (i / 6) * Math.PI * 2;
      pieza.userData.vx = Math.cos(angulo) * 4.5;
      pieza.userData.vy = 2.0 + (i % 2) * 1.5;
      pieza.userData.vz = Math.sin(angulo) * 3.0;
      grupo.add(pieza);
      piezas.push(pieza);
    }
    grupoContenedor.add(grupo);
    efectosFragmentos.push({ grupo, piezas, restante: DURACION_FRAGMENTOS });
  }

  function generarFila(zAparicion = -CONFIG.distanciaAparicion) {
    const cantidadOcupados = 1 + Math.floor(rng() * 2); // 1 o 2 carriles
    const carrilesBarajados = [0, 1, 2];
    for (let i = carrilesBarajados.length - 1; i > 0; i -= 1) {
      const j = Math.floor(rng() * (i + 1));
      const tmp = carrilesBarajados[i];
      carrilesBarajados[i] = carrilesBarajados[j];
      carrilesBarajados[j] = tmp;
    }

    const carrilesOcupados = carrilesBarajados.slice(0, cantidadOcupados);
    const carrilesLibres = carrilesBarajados.slice(cantidadOcupados);

    let tieneColumna = false;
    const detalleObstaculos = [];

    for (let i = 0; i < carrilesOcupados.length; i += 1) {
      const carril = carrilesOcupados[i];
      const pool = tieneColumna ? TIPOS_SIN_COLUMNA : TIPOS_OBSTACULO;
      const tipo = pool[Math.floor(rng() * pool.length)];
      if (tipo === "columna_caida") {
        tieneColumna = true;
      }
      insertarObstaculo(tipo, carril, zAparicion);
      detalleObstaculos.push({ carril, tipo });
    }

    let carrilReliquia = null;
    if (carrilesLibres.length > 0 && rng() < PROBABILIDAD_RELIQUIA) {
      carrilReliquia = carrilesLibres[Math.floor(rng() * carrilesLibres.length)];
      insertarReliquia(carrilReliquia, zAparicion);
    }

    if (typeof onFilaGenerada === "function") {
      onFilaGenerada({
        z: zAparicion,
        carrilesOcupados: [...carrilesOcupados],
        carrilesLibres: [...carrilesLibres],
        obstaculos: detalleObstaculos,
        carrilReliquia,
        distanciaAlGenerar: distancia,
        velocidadAlGenerar: velocidadActual,
      });
    }
  }

  function calcularPuntaje() {
    return Math.floor(distancia) + 10 * reliquias + 50 * murosRotos;
  }

  function reiniciar() {
    for (let i = 0; i < entidades.length; i += 1) {
      grupoContenedor.remove(entidades[i].malla);
    }
    entidades.length = 0;

    for (let i = 0; i < efectosFragmentos.length; i += 1) {
      grupoContenedor.remove(efectosFragmentos[i].grupo);
    }
    efectosFragmentos.length = 0;

    distancia = 0;
    reliquias = 0;
    murosRotos = 0;
    velocidadActual = CONFIG.velocidadInicial;
    distanciaDesdeUltimaFila = 0;
    terminado = false;
    motivoFin = "";
    tiempoTotal = 0;

    generarFila(-CONFIG.distanciaAparicion);
  }

  /**
   * Avanza velocidad, generación de filas, colisiones AABB y limpieza de escena.
   */
  function actualizar(dt, hitboxJugador, estadoJugador = {}) {
    const pasoDt = Math.min(Math.max(dt, 0), 0.1);
    tiempoTotal += pasoDt;

    const eventos = {
      reliquiaRecogida: false,
      muroRoto: false,
      choque: false,
      obstaculoChoque: null,
    };

    // Actualizar fragmentos visuales incluso si acaba de ocurrir un evento
    for (let i = efectosFragmentos.length - 1; i >= 0; i -= 1) {
      const fx = efectosFragmentos[i];
      fx.restante -= pasoDt;
      if (fx.restante <= 0) {
        grupoContenedor.remove(fx.grupo);
        efectosFragmentos.splice(i, 1);
      } else {
        for (let k = 0; k < fx.piezas.length; k += 1) {
          const p = fx.piezas[k];
          p.position.x += p.userData.vx * pasoDt;
          p.position.y += p.userData.vy * pasoDt;
          p.position.z += p.userData.vz * pasoDt;
          p.userData.vy -= 14 * pasoDt;
          p.rotation.x += 8 * pasoDt;
          p.rotation.y += 6 * pasoDt;
        }
      }
    }

    if (terminado) {
      return {
        velocidad: velocidadActual,
        distancia,
        reliquias,
        murosRotos,
        puntaje: calcularPuntaje(),
        terminado,
        motivoFin,
        eventos,
      };
    }

    // Progreso lineal de velocidad entre velocidadInicial y velocidadMaxima
    const progresoVel = Math.min(distancia / CONFIG.distanciaVelocidadMaxima, 1);
    velocidadActual =
      CONFIG.velocidadInicial +
      (CONFIG.velocidadMaxima - CONFIG.velocidadInicial) * progresoVel;

    const dz = velocidadActual * pasoDt;
    distancia += dz;
    distanciaDesdeUltimaFila += dz;

    const separacionMinima = velocidadActual * CONFIG.segundosEntreFilas;
    if (distanciaDesdeUltimaFila >= separacionMinima) {
      generarFila(-CONFIG.distanciaAparicion);
      distanciaDesdeUltimaFila = 0;
    }

    // Movimiento, rotación de reliquias, colisiones y reciclaje
    for (let i = entidades.length - 1; i >= 0; i -= 1) {
      const entidad = entidades[i];
      entidad.malla.position.z += dz;

      if (entidad.esReliquia) {
        entidad.malla.rotation.y += pasoDt * 2.8;
      }

      if (entidad.malla.position.z > LIMITE_ELIMINACION_Z) {
        grupoContenedor.remove(entidad.malla);
        entidades.splice(i, 1);
        continue;
      }

      if (!entidad.activa || !hitboxJugador) {
        continue;
      }

      actualizarHitboxEntidad(entidad);

      if (entidad.hitbox.intersectsBox(hitboxJugador)) {
        if (entidad.esReliquia) {
          reliquias += 1;
          eventos.reliquiaRecogida = true;
          grupoContenedor.remove(entidad.malla);
          entidades.splice(i, 1);
        } else if (
          entidad.tipo === "muro_agrietado" &&
          estadoJugador.escudoActivo
        ) {
          murosRotos += 1;
          eventos.muroRoto = true;
          entidad.activa = false;
          lanzarEfectoRuptura(
            entidad.malla.position.x,
            entidad.malla.position.z
          );
          grupoContenedor.remove(entidad.malla);
          entidades.splice(i, 1);
        } else {
          terminado = true;
          motivoFin = NOMBRE_OBSTACULO[entidad.tipo] || entidad.tipo;
          eventos.choque = true;
          eventos.obstaculoChoque = entidad.tipo;
        }
      }
    }

    return {
      velocidad: velocidadActual,
      distancia,
      reliquias,
      murosRotos,
      puntaje: calcularPuntaje(),
      terminado,
      motivoFin,
      eventos,
    };
  }

  function obtenerEstado() {
    return {
      velocidad: velocidadActual,
      distancia,
      reliquias,
      murosRotos,
      puntaje: calcularPuntaje(),
      terminado,
      motivoFin,
      conteoObjetosEscena: grupoContenedor.children.length,
    };
  }

  reiniciar();

  return {
    grupoContenedor,
    actualizar,
    obtenerEstado,
    reiniciar,
    insertarObstaculoPrueba: insertarObstaculo,
    insertarReliquiaPrueba: insertarReliquia,
  };
}
