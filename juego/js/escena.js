import * as THREE from "../libs/three.module.js";
import { CONFIG } from "./config.js";

// Escena 3D del Templo Antiguo: corredor infinito, luces cálidas, personaje articulado y 3 carriles (JUEGO-02).

const NUM_SEGMENTOS = 10;
const LARGO_SEGMENTO = 12;
const LARGO_TOTAL = NUM_SEGMENTOS * LARGO_SEGMENTO;
const Z_INICIAL_PRIMER_SEGMENTO = 12;
const LIMITE_RECICLAJE_Z = 18;

const ALTURA_PIE = 1.8;
const ALTURA_AGACHADO = ALTURA_PIE * 0.45; // 0.81 u (45 % según spec_juego.md §5.2)
const ANCHO_HITBOX = 0.8;
const PROFUNDIDAD_HITBOX = 0.7;

const NOMBRE_CARRIL = ["Izquierdo", "Centro", "Derecho"];

/**
 * Crea el mundo 3D del templo, su corredor reciclable y el personaje controlable.
 * No accede a `window` ni `document` para facilitar pruebas deterministas.
 */
export function crearMundoTemplo(aspectoInicial = 16 / 9) {
  const escena = new THREE.Scene();
  escena.background = new THREE.Color(0x1c140e);
  escena.fog = new THREE.Fog(0x1c140e, 22, CONFIG.distanciaAparicion + 10);

  // Cámara en tercera persona detrás y arriba del corredor
  const camara = new THREE.PerspectiveCamera(60, aspectoInicial, 0.1, 150);
  camara.position.set(0, 4.4, 6.8);
  camara.lookAt(0, 1.3, -12);

  // Iluminación cálida optimizada para mantener 60 FPS
  const luzHemisferica = new THREE.HemisphereLight(0xffe0b2, 0x2b1b10, 0.85);
  escena.add(luzHemisferica);

  const luzDireccional = new THREE.DirectionalLight(0xffbe76, 1.1);
  luzDireccional.position.set(8, 16, 10);
  escena.add(luzDireccional);

  const luzAntorchaIzq = new THREE.PointLight(0xff8c2b, 2.2, 26);
  luzAntorchaIzq.position.set(-4.2, 3.6, -8);
  escena.add(luzAntorchaIzq);

  const luzAntorchaDer = new THREE.PointLight(0xff8c2b, 2.2, 26);
  luzAntorchaDer.position.set(4.2, 3.6, -22);
  escena.add(luzAntorchaDer);

  // --- Materiales y geometrías compartidas del templo ---
  const matPiedra = new THREE.MeshLambertMaterial({ color: 0x5c4632 });
  const matPiedraOscura = new THREE.MeshLambertMaterial({ color: 0x3b2c1e });
  const matFranjaDorada = new THREE.MeshLambertMaterial({ color: 0xb98b44 });
  const matPilar = new THREE.MeshLambertMaterial({ color: 0x6f553c });
  const matMadera = new THREE.MeshLambertMaterial({ color: 0x4b2f1c });
  const matLlama = new THREE.MeshBasicMaterial({ color: 0xffa73b });

  const geoSuelo = new THREE.BoxGeometry(9.0, 0.4, LARGO_SEGMENTO);
  const geoFranjaCarril = new THREE.BoxGeometry(0.14, 0.02, LARGO_SEGMENTO);
  const geoJuntaTransversal = new THREE.BoxGeometry(8.8, 0.015, 0.16);
  const geoBordillo = new THREE.BoxGeometry(0.45, 0.55, LARGO_SEGMENTO);
  const geoBasePilar = new THREE.BoxGeometry(1.15, 0.65, 1.15);
  const geoColumna = new THREE.CylinderGeometry(0.42, 0.46, 4.2, 8);
  const geoCapitel = new THREE.BoxGeometry(1.2, 0.55, 1.2);
  const geoVigaSuperior = new THREE.BoxGeometry(0.85, 0.65, LARGO_SEGMENTO);
  const geoSoporteAntorcha = new THREE.BoxGeometry(0.55, 0.14, 0.14);
  const geoBrasero = new THREE.CylinderGeometry(0.18, 0.1, 0.28, 6);
  const geoLlama = new THREE.ConeGeometry(0.17, 0.42, 6);

  const segmentos = [];
  const llamasAntorchas = [];

  for (let i = 0; i < NUM_SEGMENTOS; i += 1) {
    const segmento = new THREE.Group();
    segmento.position.z = Z_INICIAL_PRIMER_SEGMENTO - i * LARGO_SEGMENTO;

    // Losa principal con superficie superior en y = 0
    const suelo = new THREE.Mesh(geoSuelo, matPiedra);
    suelo.position.y = -0.2;
    segmento.add(suelo);

    // Franjas longitudinales que separan visualmente los 3 carriles (-2.5, 0, +2.5)
    for (const xFranja of [-1.25, 1.25]) {
      const franja = new THREE.Mesh(geoFranjaCarril, matFranjaDorada);
      franja.position.set(xFranja, 0.01, 0);
      segmento.add(franja);
    }

    // Juntas transversales para acentuar la sensación de velocidad
    for (const zJunta of [-4, 0, 4]) {
      const junta = new THREE.Mesh(geoJuntaTransversal, matPiedraOscura);
      junta.position.set(0, 0.008, zJunta);
      segmento.add(junta);
    }

    // Bordillos y vigas continuas a izquierda y derecha (sin cortes entre segmentos)
    for (const lado of [-1, 1]) {
      const bordillo = new THREE.Mesh(geoBordillo, matPiedraOscura);
      bordillo.position.set(lado * 4.55, 0.15, 0);
      segmento.add(bordillo);

      const viga = new THREE.Mesh(geoVigaSuperior, matPiedraOscura);
      viga.position.set(lado * 4.9, 5.1, 0);
      segmento.add(viga);

      // Pilar del templo (uno por lado en cada segmento de 12 u)
      const pilar = new THREE.Group();
      pilar.position.set(lado * 4.9, 0, 0);

      const base = new THREE.Mesh(geoBasePilar, matPiedraOscura);
      base.position.y = 0.325;
      pilar.add(base);

      const columna = new THREE.Mesh(geoColumna, matPilar);
      columna.position.y = 2.75;
      pilar.add(columna);

      const capitel = new THREE.Mesh(geoCapitel, matPiedraOscura);
      capitel.position.y = 4.75;
      pilar.add(capitel);

      // Antorcha mirando hacia el pasillo
      const soporte = new THREE.Mesh(geoSoporteAntorcha, matMadera);
      soporte.position.set(-lado * 0.6, 3.05, 0);
      pilar.add(soporte);

      const brasero = new THREE.Mesh(geoBrasero, matPiedraOscura);
      brasero.position.set(-lado * 0.82, 3.22, 0);
      pilar.add(brasero);

      const llama = new THREE.Mesh(geoLlama, matLlama);
      llama.position.set(-lado * 0.82, 3.55, 0);
      llama.userData.fase = i * 0.9 + (lado > 0 ? 1.4 : 0);
      pilar.add(llama);
      llamasAntorchas.push(llama);

      segmento.add(pilar);
    }

    escena.add(segmento);
    segmentos.push(segmento);
  }

  // --- Personaje articulado con primitivas ---
  const personaje = new THREE.Group();
  const cuerpo = new THREE.Group();
  personaje.add(cuerpo);

  const matTunica = new THREE.MeshLambertMaterial({ color: 0x2a7b88 });
  const matPiel = new THREE.MeshLambertMaterial({ color: 0xe6b89c });
  const matDorado = new THREE.MeshLambertMaterial({ color: 0xd9a441 });
  const matBota = new THREE.MeshLambertMaterial({ color: 0x3e2718 });

  // Torso (altura centro ~1.08)
  const torso = new THREE.Mesh(new THREE.BoxGeometry(0.56, 0.72, 0.32), matTunica);
  torso.position.y = 1.08;
  cuerpo.add(torso);

  // Cinturón dorado
  const cinturon = new THREE.Mesh(new THREE.BoxGeometry(0.6, 0.12, 0.35), matDorado);
  cinturon.position.y = 0.78;
  cuerpo.add(cinturon);

  // Cabeza (parte superior exacta en y = 1.80)
  const cabeza = new THREE.Mesh(new THREE.BoxGeometry(0.38, 0.36, 0.36), matPiel);
  cabeza.position.y = 1.62;
  cuerpo.add(cabeza);

  // Banda/corona de explorador
  const banda = new THREE.Mesh(new THREE.BoxGeometry(0.41, 0.09, 0.39), matDorado);
  banda.position.y = 1.71;
  cuerpo.add(banda);

  // Pivotes de brazos en hombros (y = 1.36)
  const geoBrazo = new THREE.BoxGeometry(0.18, 0.56, 0.18);
  const brazoIzq = new THREE.Group();
  brazoIzq.position.set(-0.38, 1.36, 0);
  const mallaBrazoIzq = new THREE.Mesh(geoBrazo, matPiel);
  mallaBrazoIzq.position.y = -0.24;
  brazoIzq.add(mallaBrazoIzq);
  cuerpo.add(brazoIzq);

  const brazoDer = new THREE.Group();
  brazoDer.position.set(0.38, 1.36, 0);
  const mallaBrazoDer = new THREE.Mesh(geoBrazo, matPiel);
  mallaBrazoDer.position.y = -0.24;
  brazoDer.add(mallaBrazoDer);
  cuerpo.add(brazoDer);

  // Pivotes de piernas en cadera (y = 0.72)
  const geoPierna = new THREE.BoxGeometry(0.22, 0.72, 0.24);
  const piernaIzq = new THREE.Group();
  piernaIzq.position.set(-0.15, 0.72, 0);
  const mallaPiernaIzq = new THREE.Mesh(geoPierna, matBota);
  mallaPiernaIzq.position.y = -0.36;
  piernaIzq.add(mallaPiernaIzq);
  cuerpo.add(piernaIzq);

  const piernaDer = new THREE.Group();
  piernaDer.position.set(0.15, 0.72, 0);
  const mallaPiernaDer = new THREE.Mesh(geoPierna, matBota);
  mallaPiernaDer.position.y = -0.36;
  piernaDer.add(mallaPiernaDer);
  cuerpo.add(piernaDer);

  // Aura translúcida para el estado de escudo
  const auraEscudo = new THREE.Group();
  auraEscudo.position.y = 0.95;
  const esferaEscudo = new THREE.Mesh(
    new THREE.IcosahedronGeometry(1.15, 1),
    new THREE.MeshBasicMaterial({
      color: 0x4deeea,
      transparent: true,
      opacity: 0.34,
      depthWrite: false,
    })
  );
  const anilloEscudo = new THREE.Mesh(
    new THREE.TorusGeometry(1.22, 0.045, 8, 28),
    new THREE.MeshBasicMaterial({
      color: 0xf4c95d,
      transparent: true,
      opacity: 0.75,
      depthWrite: false,
    })
  );
  anilloEscudo.rotation.x = Math.PI / 2;
  auraEscudo.add(esferaEscudo, anilloEscudo);
  auraEscudo.visible = false;
  personaje.add(auraEscudo);

  escena.add(personaje);

  // --- Estado interno del jugador ---
  let carrilIndice = 1;
  let alturaActual = 0;
  let enSalto = false;
  let tiempoSalto = 0;
  let saltoArmado = true;
  let poseActiva = "neutral";
  let faseCarrera = 0;
  let tiempoTotal = 0;

  function reiniciarJugador() {
    carrilIndice = 1;
    personaje.position.set(CONFIG.posicionesCarril[1], 0, 0);
    cuerpo.position.set(0, 0, 0);
    cuerpo.rotation.set(0, 0, 0);
    cuerpo.scale.set(1, 1, 1);
    alturaActual = 0;
    enSalto = false;
    tiempoSalto = 0;
    saltoArmado = true;
    poseActiva = "neutral";
    faseCarrera = 0;
    auraEscudo.visible = false;
  }

  function actualizarAnimacionPersonaje(dt, velocidad, xDestino) {
    // Restaurar transformaciones base del cuerpo antes de aplicar la pose actual
    cuerpo.position.y = 0;
    cuerpo.rotation.x = 0;
    cuerpo.scale.set(1, 1, 1);
    brazoIzq.rotation.set(0, 0, 0);
    brazoDer.rotation.set(0, 0, 0);
    piernaIzq.rotation.set(0, 0, 0);
    piernaDer.rotation.set(0, 0, 0);

    // Inclinación lateral suave al cambiar de carril
    const deltaX = xDestino - personaje.position.x;
    cuerpo.rotation.z = THREE.MathUtils.clamp(-deltaX * 0.14, -0.25, 0.25);

    if (poseActiva === "salto") {
      // Brazos arriba en "Y" y piernas levemente flexionadas
      brazoIzq.rotation.set(-2.65, 0, -0.35);
      brazoDer.rotation.set(-2.65, 0, 0.35);
      piernaIzq.rotation.x = 0.45;
      piernaDer.rotation.x = -0.35;
      auraEscudo.visible = false;
      return;
    }

    if (poseActiva === "agachado") {
      // Silueta comprimida al ~45 % de altura en barrida hacia adelante
      cuerpo.scale.set(1.06, 0.45, 1.06);
      cuerpo.rotation.x = -0.22;
      cuerpo.position.y = 0.04;
      brazoIzq.rotation.x = 0.9;
      brazoDer.rotation.x = 0.9;
      piernaIzq.rotation.x = -0.85;
      piernaDer.rotation.x = -0.65;
      auraEscudo.visible = false;
      return;
    }

    // Ciclo de carrera compartido entre neutral y escudo
    faseCarrera += dt * Math.max(velocidad, CONFIG.velocidadInicial) * 0.85;
    const balanceo = Math.sin(faseCarrera) * 0.65;
    piernaIzq.rotation.x = balanceo;
    piernaDer.rotation.x = -balanceo;
    cuerpo.position.y = Math.abs(Math.sin(faseCarrera)) * 0.06;

    if (poseActiva === "escudo") {
      // Brazos cruzados en "X" frente al pecho + aura visible y animada
      brazoIzq.rotation.set(-1.15, 0.55, 0.65);
      brazoDer.rotation.set(-1.15, -0.55, -0.65);
      auraEscudo.visible = true;
      auraEscudo.rotation.y += dt * 2.8;
      const pulso = 1 + Math.sin(tiempoTotal * 8) * 0.04;
      auraEscudo.scale.setScalar(pulso);
    } else {
      // Pose neutral: braceo opuesto a las piernas
      brazoIzq.rotation.x = -balanceo * 0.8;
      brazoDer.rotation.x = balanceo * 0.8;
      auraEscudo.visible = false;
    }
  }

  /**
   * Avanza el corredor, las luces, el cambio de carril y la máquina de poses.
   */
  function actualizarEscena(dt, velocidad = CONFIG.velocidadInicial, entrada = {}) {
    const pasoDt = Math.min(Math.max(dt, 0), 0.1);
    tiempoTotal += pasoDt;

    // 1. Avance y reciclaje exacto de segmentos del corredor sin huecos
    const dz = velocidad * pasoDt;
    for (let i = 0; i < segmentos.length; i += 1) {
      const seg = segmentos[i];
      seg.position.z += dz;
      while (seg.position.z >= LIMITE_RECICLAJE_Z) {
        seg.position.z -= LARGO_TOTAL;
      }
    }

    // Oscilación sutil del fuego de las antorchas
    for (let i = 0; i < llamasAntorchas.length; i += 1) {
      const llama = llamasAntorchas[i];
      const escala = 1 + 0.14 * Math.sin(tiempoTotal * 11 + llama.userData.fase);
      llama.scale.set(1, escala, 1);
    }
    luzAntorchaIzq.intensity = 2.1 + 0.25 * Math.sin(tiempoTotal * 12);
    luzAntorchaDer.intensity = 2.1 + 0.25 * Math.cos(tiempoTotal * 10);

    // 2. Movimiento lateral hacia el carril destino (~150 ms)
    if (typeof entrada.carril === "number") {
      carrilIndice = THREE.MathUtils.clamp(Math.round(entrada.carril), 0, 2);
    }
    const xDestino = CONFIG.posicionesCarril[carrilIndice];
    const factorLerp = 1 - Math.exp(-pasoDt / 0.045);
    personaje.position.x += (xDestino - personaje.position.x) * factorLerp;
    if (Math.abs(xDestino - personaje.position.x) < 0.001) {
      personaje.position.x = xDestino;
    }

    // 3. Máquina de poses excluyentes y salto de disparo único
    const poseSolicitada = entrada.pose || "neutral";

    if (poseSolicitada !== "salto") {
      saltoArmado = true;
    }

    if (!enSalto && poseSolicitada === "salto" && saltoArmado) {
      enSalto = true;
      tiempoSalto = 0;
      saltoArmado = false;
    }

    if (enSalto) {
      tiempoSalto += pasoDt;
      if (tiempoSalto >= CONFIG.duracionSalto) {
        enSalto = false;
        tiempoSalto = 0;
        alturaActual = 0;
      } else {
        const progreso = tiempoSalto / CONFIG.duracionSalto;
        alturaActual = 4 * CONFIG.alturaSalto * progreso * (1 - progreso);
        poseActiva = "salto";
      }
    }

    if (!enSalto) {
      alturaActual = 0;
      if (poseSolicitada === "agachado") {
        poseActiva = "agachado";
      } else if (poseSolicitada === "escudo") {
        poseActiva = "escudo";
      } else {
        poseActiva = "neutral";
      }
    }

    personaje.position.y = alturaActual;
    actualizarAnimacionPersonaje(pasoDt, velocidad, xDestino);

    // Seguimiento horizontal sutil de la cámara
    camara.position.x += (personaje.position.x * 0.25 - camara.position.x) * factorLerp;
    camara.lookAt(personaje.position.x * 0.15, 1.3, -12);
  }

  function obtenerEstadoJugador() {
    return {
      carril: carrilIndice,
      nombreCarril: NOMBRE_CARRIL[carrilIndice],
      x: personaje.position.x,
      y: alturaActual,
      poseActiva,
      enSalto,
      escudoActivo: poseActiva === "escudo",
    };
  }

  function obtenerHitboxJugador(cajaDestino = new THREE.Box3()) {
    const alturaHitbox = poseActiva === "agachado" ? ALTURA_AGACHADO : ALTURA_PIE;
    cajaDestino.min.set(
      personaje.position.x - ANCHO_HITBOX / 2,
      alturaActual,
      -PROFUNDIDAD_HITBOX / 2
    );
    cajaDestino.max.set(
      personaje.position.x + ANCHO_HITBOX / 2,
      alturaActual + alturaHitbox,
      PROFUNDIDAD_HITBOX / 2
    );
    return cajaDestino;
  }

  reiniciarJugador();

  return {
    escena,
    camara,
    segmentos,
    actualizarEscena,
    obtenerEstadoJugador,
    obtenerHitboxJugador,
    reiniciarJugador,
  };
}
