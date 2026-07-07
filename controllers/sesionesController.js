const pool    = require('../config/db');
const { cognitive, curriculum, analytics } = require('../math_models');

// Guardar resultado de cualquier sesión (tutoría, mecanografía, pronunciación)
const guardarSesion = async (req, res) => {
  const id_alumno = req.alumno.id_alumno;
  const {
    modulo, duracion_seg, puntaje, wpm, precision_pct,
    puntaje_fonetico, num_intercambios
  } = req.body;

  if (!modulo) {
    return res.status(400).json({ error: 'El campo módulo es requerido' });
  }

  try {
    await pool.query(
      `INSERT INTO sesion_modulo
       (id_alumno, modulo, duracion_seg, puntaje, wpm, precision_pct, puntaje_fonetico, num_intercambios)
       VALUES (?, ?, ?, ?, ?, ?, ?, ?)`,
      [id_alumno, modulo, duracion_seg || null, puntaje || null,
       wpm || null, precision_pct || null, puntaje_fonetico || null, num_intercambios || null]
    );

    // ── MOTOR 1: Update cognitive state (HOT PATH) ────────────────
    const studentState = cognitive.updateStudentState(id_alumno, {
      responses: [{
        correct: (puntaje || 0) >= 70,
        difficulty: 0.5,
        item: modulo
      }],
      timestamps: [Date.now()],
      exercise_type: modulo,
      end_of_session: true
    });

    // ── MOTOR 3: Shapley XP calculation (WARM PATH) ────────────────
    const xpResult = curriculum.calculateSessionXP(studentState, {
      modulo,
      difficulty: studentState.theta,
      duracion_seg: duracion_seg || 0,
      puntaje: puntaje || 0
    });

    // Use Shapley-adjusted XP if higher than simple XP, otherwise keep original logic
    const xpGanado = xpResult.shapley_adjusted >= xpResult.base
      ? xpResult.shapley_adjusted
      : (modulo === 'tutoria' ? 30 : modulo === 'mecanografia' ? 20 : 25);

    // Add streak bonus
    const xpConBonus = xpGanado + (xpResult.bonus_streak || 0);

    await pool.query(
      'UPDATE progreso_general SET puntos_xp = puntos_xp + ? WHERE id_alumno = ?',
      [xpConBonus, id_alumno]
    );

    // Actualizar nivel XP
    const [prog] = await pool.query(
      'SELECT puntos_xp FROM progreso_general WHERE id_alumno = ?', [id_alumno]
    );
    const xp = prog[0].puntos_xp;
    const nivel = xp >= 2000 ? 'Avanzado' : xp >= 800 ? 'Intermedio' : 'Principiante';
    await pool.query(
      'UPDATE progreso_general SET nivel_xp = ? WHERE id_alumno = ?',
      [nivel, id_alumno]
    );

    res.status(201).json({
      ok: true,
      xp_ganado: xpConBonus,
      // ── Math model enrichments (new fields) ──────────────────────
      cognitive_state: {
        theta: studentState.theta,
        cefr_level: studentState.cefr_level,
        momentum: studentState.momentum,
        sessions_to_level_up: studentState.sessions_to_level_up
      },
      xp_breakdown: xpResult
    });
  } catch (err) {
    console.error(err);
    res.status(500).json({ error: 'Error al guardar la sesión' });
  }
};

// Obtener actividad reciente (últimas 5 sesiones)
const obtenerRecientes = async (req, res) => {
  try {
    const [rows] = await pool.query(
      `SELECT modulo, duracion_seg, puntaje, wpm, puntaje_fonetico, fecha_sesion
       FROM sesion_modulo
       WHERE id_alumno = ?
       ORDER BY fecha_sesion DESC LIMIT 5`,
      [req.alumno.id_alumno]
    );
    res.json(rows);
  } catch (err) {
    res.status(500).json({ error: 'Error al obtener sesiones recientes' });
  }
};

module.exports = { guardarSesion, obtenerRecientes };
