const pool    = require('../config/db');
const { cognitive, analytics, semanticRAG } = require('../math_models');

// KPIs generales del alumno
const obtenerKPIs = async (req, res) => {
  const id_alumno = req.alumno.id_alumno;
  try {
    const [prog] = await pool.query(
      'SELECT puntos_xp, nivel_xp FROM progreso_general WHERE id_alumno = ?',
      [id_alumno]
    );
    const [totales] = await pool.query(
      'SELECT COUNT(*) AS total_sesiones FROM sesion_modulo WHERE id_alumno = ?',
      [id_alumno]
    );
    const [wpmProm] = await pool.query(
      'SELECT ROUND(AVG(wpm), 0) AS wpm_promedio FROM sesion_modulo WHERE id_alumno = ? AND modulo = "mecanografia" AND wpm IS NOT NULL',
      [id_alumno]
    );
    const [pronunProm] = await pool.query(
      'SELECT ROUND(AVG(puntaje_fonetico), 1) AS pronun_promedio FROM sesion_modulo WHERE id_alumno = ? AND modulo = "pronunciacion" AND puntaje_fonetico IS NOT NULL',
      [id_alumno]
    );
    const [tutoriaProm] = await pool.query(
      'SELECT ROUND(AVG(puntaje), 1) AS tutoria_promedio FROM sesion_modulo WHERE id_alumno = ? AND modulo = "tutoria" AND puntaje IS NOT NULL',
      [id_alumno]
    );

    // ── MOTOR 1: Get cognitive state ──────────────────────────────
    const studentState = cognitive.getStudentState(id_alumno);

    // ── MOTOR 5: Generate analytics snapshot ───────────────────────
    // Get session data for analytics
    const [sessionRows] = await pool.query(
      `SELECT modulo, puntaje, duracion_seg, fecha_sesion FROM sesion_modulo WHERE id_alumno = ? ORDER BY fecha_sesion DESC LIMIT 30`,
      [id_alumno]
    );

    const analyticsSnapshot = analytics.generateStudentReport(id_alumno, 'last_30_days', {
      sessions: sessionRows.map(s => ({
        module: s.modulo,
        score: s.puntaje || 0,
        duration: s.duracion_seg || 0,
        date: s.fecha_sesion
      })),
      scores: sessionRows.map(s => s.puntaje || 0),
      errors: [],
      features: {
        study_frequency: Math.min(1, sessionRows.length / 30),
        error_review_rate: 0.5,
        session_duration: sessionRows.length > 0
          ? sessionRows.reduce((s, r) => s + (r.duracion_seg || 0), 0) / sessionRows.length / 3600
          : 0
      }
    });

    res.json({
      puntos_xp:        prog[0]?.puntos_xp || 0,
      nivel_xp:         prog[0]?.nivel_xp  || 'Principiante',
      total_sesiones:   totales[0].total_sesiones,
      wpm_promedio:     wpmProm[0].wpm_promedio     || 0,
      pronun_promedio:  pronunProm[0].pronun_promedio || 0,
      tutoria_promedio: tutoriaProm[0].tutoria_promedio || 0,
      // ── Math model enrichments (new fields) ──────────────────────
      cognitive_state: {
        theta: studentState.theta,
        cefr_level: studentState.cefr_level,
        cefr_confidence: studentState.cefr_confidence,
        momentum: studentState.momentum,
        sessions_to_level_up: studentState.sessions_to_level_up,
        entropy_score: studentState.entropy_score,
        risk_of_churn: studentState.risk_of_churn
      },
      analytics: analyticsSnapshot
    });
  } catch (err) {
    console.error(err);
    res.status(500).json({ error: 'Error al obtener el progreso' });
  }
};

// Historial de sesiones con filtro opcional de período
const obtenerHistorial = async (req, res) => {
  const id_alumno = req.alumno.id_alumno;
  const { periodo } = req.query;

  let filtroFecha = '';
  if (periodo === '7d')  filtroFecha = 'AND fecha_sesion >= DATE_SUB(NOW(), INTERVAL 7 DAY)';
  if (periodo === '30d') filtroFecha = 'AND fecha_sesion >= DATE_SUB(NOW(), INTERVAL 30 DAY)';

  try {
    const [rows] = await pool.query(
      `SELECT id_sesion, modulo, duracion_seg, puntaje, wpm, precision_pct,
              puntaje_fonetico, num_intercambios, fecha_sesion
       FROM sesion_modulo
       WHERE id_alumno = ? ${filtroFecha}
       ORDER BY fecha_sesion DESC LIMIT 50`,
      [id_alumno]
    );
    res.json(rows);
  } catch (err) {
    res.status(500).json({ error: 'Error al obtener historial' });
  }
};

// Datos para gráficas por módulo
const obtenerGraficas = async (req, res) => {
  const id_alumno = req.alumno.id_alumno;
  try {
    const [mecanografia] = await pool.query(
      `SELECT DATE_FORMAT(fecha_sesion, '%d/%m') AS fecha, wpm, precision_pct
       FROM sesion_modulo
       WHERE id_alumno = ? AND modulo = 'mecanografia'
       ORDER BY fecha_sesion DESC LIMIT 10`,
      [id_alumno]
    );
    const [tutoria] = await pool.query(
      `SELECT DATE_FORMAT(fecha_sesion, '%d/%m') AS fecha, puntaje
       FROM sesion_modulo
       WHERE id_alumno = ? AND modulo = 'tutoria'
       ORDER BY fecha_sesion DESC LIMIT 10`,
      [id_alumno]
    );
    const [pronunciacion] = await pool.query(
      `SELECT DATE_FORMAT(fecha_sesion, '%d/%m') AS fecha, puntaje_fonetico
       FROM sesion_modulo
       WHERE id_alumno = ? AND modulo = 'pronunciacion'
       ORDER BY fecha_sesion DESC LIMIT 10`,
      [id_alumno]
    );
    const [distribucion] = await pool.query(
      `SELECT modulo, COUNT(*) AS total
       FROM sesion_modulo
       WHERE id_alumno = ?
       GROUP BY modulo`,
      [id_alumno]
    );

    // ── MOTOR 5: Readability trend (if sessions have text data) ────
    const readabilityTrend = {
      flesch_kincaid_avg: null,
      coleman_liau_avg: null
    };

    res.json({
      mecanografia:  mecanografia.reverse(),
      tutoria:       tutoria.reverse(),
      pronunciacion: pronunciacion.reverse(),
      distribucion,
      // ── Math model enrichments ────────────────────────────────────
      readability_trend: readabilityTrend
    });
  } catch (err) {
    res.status(500).json({ error: 'Error al obtener datos de gráficas' });
  }
};

module.exports = { obtenerKPIs, obtenerHistorial, obtenerGraficas };
