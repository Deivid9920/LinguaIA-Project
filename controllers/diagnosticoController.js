const pool    = require('../config/db');
const { cognitive, curriculum } = require('../math_models');

// Guardar resultado del test de diagnóstico (CON TRANSACCIÓN)
const guardarDiagnostico = async (req, res) => {
  const { puntaje_obtenido, nivel_asignado } = req.body;
  const id_alumno = req.alumno.id_alumno;

  if (puntaje_obtenido === undefined || !nivel_asignado) {
    return res.status(400).json({ error: 'Puntaje y nivel son requeridos' });
  }

  const connection = await pool.getConnection();
  try {
    await connection.beginTransaction();

    const [result] = await connection.query(
      'INSERT INTO diagnostico (id_alumno, puntaje_obtenido, nivel_asignado) VALUES (?, ?, ?)',
      [id_alumno, puntaje_obtenido, nivel_asignado]
    );

    // Actualizar nivel en progreso_general
    await connection.query(
      'UPDATE progreso_general SET nivel_xp = ? WHERE id_alumno = ?',
      [nivel_asignado, id_alumno]
    );

    // Si no tiene plan, crear uno automático basado en el diagnóstico
    const [planes] = await connection.query(
      'SELECT id_plan FROM plan_aprendizaje WHERE id_alumno = ?', [id_alumno]
    );

    if (planes.length === 0) {
      const nivelObjetivo = nivel_asignado === 'Avanzado' ? 'Fluido / Nativo' : 'Avanzado';
      const [planResult] = await connection.query(
        `INSERT INTO plan_aprendizaje
         (id_alumno, id_diagnostico, nivel_objetivo, dias_practica, estado_plan)
         VALUES (?, ?, ?, 5, 'Activo')`,
        [id_alumno, result.insertId, nivelObjetivo]
      );

      // Áreas por defecto: Conversación (1) y Gramática (2)
      await connection.query(
        'INSERT INTO plan_area_enfoque (id_plan, id_area) VALUES (?, 1), (?, 2)',
        [planResult.insertId, planResult.insertId]
      );
    }

    await connection.commit();

    // ── MOTOR 1: Initialize cognitive state from diagnostic ────────
    // Map diagnostic score to initial theta
    const thetaFromScore = (puntaje_obtenido / 100) * 4 - 2; // map [0,100] → [-2, 2]
    cognitive.updateStudentState(id_alumno, {
      responses: [{ correct: puntaje_obtenido >= 60, difficulty: 0.5 }],
      timestamps: [Date.now()],
      exercise_type: 'diagnostico',
      end_of_session: true
    });

    // Override theta with diagnostic-based estimate
    const state = cognitive.getStudentState(id_alumno);
    state.theta = Math.max(-4, Math.min(4, thetaFromScore));

    // ── MOTOR 3: Get optimal learning path ─────────────────────────
    const cefrFromDiag = _nivelToCEFR(nivel_asignado);
    const learningPath = curriculum.routeNextTask({
      theta: state.theta,
      cefr_level: cefrFromDiag,
      weaknesses: [],
      momentum: 'stable'
    });

    res.status(201).json({
      id_diagnostico: result.insertId,
      nivel_asignado,
      // ── Math model enrichments (new fields) ──────────────────────
      cognitive_state: {
        theta: state.theta,
        cefr_level: cefrFromDiag
      },
      recommended_path: {
        next_module: learningPath.next_task.module,
        next_topic: learningPath.next_task.topic,
        difficulty: learningPath.next_task.difficulty
      }
    });
  } catch (err) {
    await connection.rollback();
    console.error(err);
    res.status(500).json({ error: 'Error al guardar el diagnóstico' });
  } finally {
    connection.release();
  }
};

// Obtener último diagnóstico del alumno
const obtenerUltimo = async (req, res) => {
  try {
    const [rows] = await pool.query(
      'SELECT * FROM diagnostico WHERE id_alumno = ? ORDER BY fecha_aplicacion DESC LIMIT 1',
      [req.alumno.id_alumno]
    );

    const result = rows[0] || null;

    // ── Add cognitive state if we have data ────────────────────────
    if (result) {
      const studentState = cognitive.getStudentState(req.alumno.id_alumno);
      result.cognitive_state = {
        theta: studentState.theta,
        cefr_level: studentState.cefr_level
      };
    }

    res.json(result);
  } catch (err) {
    console.error(err);
    res.status(500).json({ error: 'Error al obtener diagnóstico' });
  }
};

// Helper: Map project level names to CEFR codes
function _nivelToCEFR(nivel) {
  const map = {
    'Principiante': 'A1',
    'Básico': 'A2',
    'Intermedio': 'B1',
    'Intermedio Alto': 'B2',
    'Avanzado': 'C1',
    'Fluido': 'C2'
  };
  return map[nivel] || 'B1';
}

module.exports = { guardarDiagnostico, obtenerUltimo };
