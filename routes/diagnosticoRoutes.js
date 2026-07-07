const express = require('express');
const router = express.Router();
const { guardarDiagnostico, obtenerUltimo } = require('../controllers/diagnosticoController');
const verificarToken = require('../middlewares/authMiddleware');

router.post('/', verificarToken, guardarDiagnostico);
router.get('/ultimo', verificarToken, obtenerUltimo);

module.exports = router;
