const express = require('express');
const router = express.Router();
const { obtenerKPIs, obtenerHistorial, obtenerGraficas } = require('../controllers/progresoController');
const verificarToken = require('../middlewares/authMiddleware');

router.get('/', verificarToken, obtenerKPIs);
router.get('/historial', verificarToken, obtenerHistorial);
router.get('/graficas', verificarToken, obtenerGraficas);

module.exports = router;
