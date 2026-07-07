const express = require('express');
const router = express.Router();
const { cognitive, semanticRAG, curriculum, linguistic, analytics } = require('../math_models');
const verificarToken = require('../middlewares/authMiddleware');

// ── MOTOR 1: Cognitive State ─────────────────────────────────────────

/**
 * GET /api/math/cognitive
 * Get current cognitive state for the authenticated student
 */
router.get('/cognitive', verificarToken, (req, res) => {
  try {
    const id_alumno = req.alumno.id_alumno;
    const state = cognitive.getStudentState(id_alumno);
    res.json(state);
  } catch (err) {
    console.error(err);
    res.status(500).json({ error: 'Error al obtener estado cognitivo' });
  }
});

/**
 * POST /api/math/cognitive/update
 * Update cognitive state with session data
 */
router.post('/cognitive/update', verificarToken, (req, res) => {
  try {
    const id_alumno = req.alumno.id_alumno;
    const state = cognitive.updateStudentState(id_alumno, req.body);
    res.json(state);
  } catch (err) {
    console.error(err);
    res.status(500).json({ error: 'Error al actualizar estado cognitivo' });
  }
});

// ── MOTOR 2: Semantic RAG ────────────────────────────────────────────

/**
 * POST /api/math/rag/retrieve
 * Retrieve and rank documents for a query
 */
router.post('/rag/retrieve', verificarToken, (req, res) => {
  try {
    const { query, student_level, student_weaknesses, top_k } = req.body;
    const id_alumno = req.alumno.id_alumno;

    // Use student's cognitive state for level if not provided
    const state = cognitive.getStudentState(id_alumno);
    const level = student_level || state.cefr_level;

    const result = semanticRAG.retrieveAndRank(
      query || '',
      level,
      student_weaknesses || [],
      top_k || 5
    );
    res.json(result);
  } catch (err) {
    console.error(err);
    res.status(500).json({ error: 'Error en recuperación RAG' });
  }
});

/**
 * GET /api/math/rag/readability
 * Compute readability scores for a text
 */
router.post('/rag/readability', verificarToken, (req, res) => {
  try {
    const { text } = req.body;
    if (!text) return res.status(400).json({ error: 'Texto requerido' });

    res.json({
      flesch_kincaid: semanticRAG.fleschKincaid(text),
      coleman_liau: semanticRAG.colemanLiau(text)
    });
  } catch (err) {
    console.error(err);
    res.status(500).json({ error: 'Error al calcular legibilidad' });
  }
});

// ── MOTOR 3: Curriculum ──────────────────────────────────────────────

/**
 * POST /api/math/curriculum/next
 * Get next recommended task
 */
router.post('/curriculum/next', verificarToken, (req, res) => {
  try {
    const id_alumno = req.alumno.id_alumno;
    const state = cognitive.getStudentState(id_alumno);
    const { time_available_minutes } = req.body;

    const result = curriculum.routeNextTask(state, time_available_minutes || 15);
    res.json(result);
  } catch (err) {
    console.error(err);
    res.status(500).json({ error: 'Error en ruta de currículo' });
  }
});

// ── MOTOR 4: Linguistic ──────────────────────────────────────────────

/**
 * POST /api/math/linguistic/analyze
 * Analyze grammar or pronunciation
 */
router.post('/linguistic/analyze', verificarToken, (req, res) => {
  try {
    const { student_input, reference, analysis_type } = req.body;
    if (!student_input) return res.status(400).json({ error: 'Entrada del estudiante requerida' });

    const result = linguistic.analyze(student_input, reference || '', analysis_type || 'grammar');
    res.json(result);
  } catch (err) {
    console.error(err);
    res.status(500).json({ error: 'Error en análisis lingüístico' });
  }
});

// ── MOTOR 5: Analytics ───────────────────────────────────────────────

/**
 * GET /api/math/analytics/report
 * Generate student analytics report (COLD path - on demand)
 */
router.get('/analytics/report', verificarToken, (req, res) => {
  try {
    const id_alumno = req.alumno.id_alumno;
    const { period } = req.query;

    const report = analytics.generateStudentReport(id_alumno, period || 'last_30_days');
    res.json(report);
  } catch (err) {
    console.error(err);
    res.status(500).json({ error: 'Error al generar reporte analítico' });
  }
});

// ── Combined: Full student dashboard data ─────────────────────────────

/**
 * GET /api/math/dashboard
 * Get all math model data for the student dashboard
 */
router.get('/dashboard', verificarToken, (req, res) => {
  try {
    const id_alumno = req.alumno.id_alumno;
    const state = cognitive.getStudentState(id_alumno);
    const nextTask = curriculum.routeNextTask(state, 15);

    res.json({
      cognitive: state,
      curriculum: nextTask,
      timestamp: Date.now()
    });
  } catch (err) {
    console.error(err);
    res.status(500).json({ error: 'Error al obtener datos del dashboard' });
  }
});

module.exports = router;
