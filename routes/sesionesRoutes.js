const express = require('express');
const router = express.Router();
const { guardarSesion, obtenerRecientes } = require('../controllers/sesionesController');
const verificarToken = require('../middlewares/authMiddleware');

router.post('/', verificarToken, guardarSesion);
router.get('/recientes', verificarToken, obtenerRecientes);

module.exports = router;
