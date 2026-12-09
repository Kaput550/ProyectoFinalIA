// Efectos de sonido sintetizados con Web Audio API (cero archivos externos).

/**
 * Crea el controlador de audio del Templo Antiguo.
 * Todos los métodos son seguros si AudioContext no existe o está suspendido.
 */
export function crearAudioTemplo() {
  let contexto = null;

  function obtenerContexto() {
    const AudioCtx =
      typeof globalThis !== "undefined"
        ? globalThis.AudioContext || globalThis.webkitAudioContext
        : null;

    if (typeof AudioCtx !== "function") {
      return null;
    }

    if (!contexto) {
      try {
        contexto = new AudioCtx();
      } catch {
        return null;
      }
    }

    if (contexto.state === "suspended" && typeof contexto.resume === "function") {
      try {
        const promesa = contexto.resume();
        if (promesa && typeof promesa.catch === "function") {
          promesa.catch(() => {});
        }
      } catch {
        // Ignorar si el navegador bloquea la reanudación sin gesto previo
      }
    }

    return contexto;
  }

  function ejecutarTono(configurar) {
    try {
      const ctx = obtenerContexto();
      if (!ctx || ctx.state === "closed") return;
      configurar(ctx, ctx.currentTime);
    } catch {
      // Garantiza que el audio nunca interrumpa el bucle a 60 FPS
    }
  }

  function desbloquear() {
    obtenerContexto();
  }

  function reproducirSalto() {
    ejecutarTono((ctx, t) => {
      const osc = ctx.createOscillator();
      const ganancia = ctx.createGain();
      osc.type = "triangle";
      osc.frequency.setValueAtTime(240, t);
      osc.frequency.exponentialRampToValueAtTime(560, t + 0.15);

      ganancia.gain.setValueAtTime(0.001, t);
      ganancia.gain.linearRampToValueAtTime(0.16, t + 0.02);
      ganancia.gain.exponentialRampToValueAtTime(0.001, t + 0.17);

      osc.connect(ganancia);
      ganancia.connect(ctx.destination);
      osc.start(t);
      osc.stop(t + 0.18);
    });
  }

  function reproducirDeslizar() {
    ejecutarTono((ctx, t) => {
      const osc = ctx.createOscillator();
      const ganancia = ctx.createGain();
      osc.type = "sawtooth";
      osc.frequency.setValueAtTime(340, t);
      osc.frequency.exponentialRampToValueAtTime(110, t + 0.14);

      ganancia.gain.setValueAtTime(0.001, t);
      ganancia.gain.linearRampToValueAtTime(0.1, t + 0.02);
      ganancia.gain.exponentialRampToValueAtTime(0.001, t + 0.15);

      osc.connect(ganancia);
      ganancia.connect(ctx.destination);
      osc.start(t);
      osc.stop(t + 0.16);
    });
  }

  function reproducirEscudo() {
    ejecutarTono((ctx, t) => {
      const frecuencias = [420, 630];
      for (let i = 0; i < frecuencias.length; i += 1) {
        const osc = ctx.createOscillator();
        const ganancia = ctx.createGain();
        osc.type = i === 0 ? "sine" : "triangle";
        osc.frequency.setValueAtTime(frecuencias[i], t);
        osc.frequency.exponentialRampToValueAtTime(frecuencias[i] * 1.18, t + 0.22);

        ganancia.gain.setValueAtTime(0.001, t);
        ganancia.gain.linearRampToValueAtTime(0.09, t + 0.03);
        ganancia.gain.exponentialRampToValueAtTime(0.001, t + 0.24);

        osc.connect(ganancia);
        ganancia.connect(ctx.destination);
        osc.start(t);
        osc.stop(t + 0.25);
      }
    });
  }

  function reproducirReliquia() {
    ejecutarTono((ctx, t) => {
      const notas = [880, 1320];
      for (let i = 0; i < notas.length; i += 1) {
        const inicio = t + i * 0.06;
        const osc = ctx.createOscillator();
        const ganancia = ctx.createGain();
        osc.type = "sine";
        osc.frequency.setValueAtTime(notas[i], inicio);

        ganancia.gain.setValueAtTime(0.001, inicio);
        ganancia.gain.linearRampToValueAtTime(0.14, inicio + 0.015);
        ganancia.gain.exponentialRampToValueAtTime(0.001, inicio + 0.16);

        osc.connect(ganancia);
        ganancia.connect(ctx.destination);
        osc.start(inicio);
        osc.stop(inicio + 0.17);
      }
    });
  }

  function reproducirMuroRoto() {
    ejecutarTono((ctx, t) => {
      const osc = ctx.createOscillator();
      const ganancia = ctx.createGain();
      osc.type = "square";
      osc.frequency.setValueAtTime(190, t);
      osc.frequency.exponentialRampToValueAtTime(48, t + 0.22);

      ganancia.gain.setValueAtTime(0.18, t);
      ganancia.gain.exponentialRampToValueAtTime(0.001, t + 0.24);

      osc.connect(ganancia);
      ganancia.connect(ctx.destination);
      osc.start(t);
      osc.stop(t + 0.25);

      const brillo = ctx.createOscillator();
      const gananciaBrillo = ctx.createGain();
      brillo.type = "triangle";
      brillo.frequency.setValueAtTime(520, t);
      brillo.frequency.exponentialRampToValueAtTime(260, t + 0.14);

      gananciaBrillo.gain.setValueAtTime(0.1, t);
      gananciaBrillo.gain.exponentialRampToValueAtTime(0.001, t + 0.15);

      brillo.connect(gananciaBrillo);
      gananciaBrillo.connect(ctx.destination);
      brillo.start(t);
      brillo.stop(t + 0.16);
    });
  }

  function reproducirChoque() {
    ejecutarTono((ctx, t) => {
      const osc = ctx.createOscillator();
      const ganancia = ctx.createGain();
      osc.type = "sawtooth";
      osc.frequency.setValueAtTime(160, t);
      osc.frequency.exponentialRampToValueAtTime(38, t + 0.34);

      ganancia.gain.setValueAtTime(0.22, t);
      ganancia.gain.exponentialRampToValueAtTime(0.001, t + 0.36);

      osc.connect(ganancia);
      ganancia.connect(ctx.destination);
      osc.start(t);
      osc.stop(t + 0.38);
    });
  }

  return {
    desbloquear,
    reproducirSalto,
    reproducirDeslizar,
    reproducirEscudo,
    reproducirReliquia,
    reproducirMuroRoto,
    reproducirChoque,
  };
}
