const express = require('express');
const router = express.Router();
const { saludo, tutoria, mecanografia, pronunciacion, analizarPronunciacion, diagnosticPreguntas } = require('../controllers/iaController');
const verificarToken = require('../middlewares/authMiddleware');

router.get('/saludo', verificarToken, saludo);
router.post('/tutoria', verificarToken, tutoria);
router.post('/mecanografia', verificarToken, mecanografia);
router.post('/pronunciacion', verificarToken, pronunciacion);
router.post('/analizar-pronunciacion', verificarToken, analizarPronunciacion);
router.get('/diagnostico-preguntas', diagnosticPreguntas);

module.exports = router;
