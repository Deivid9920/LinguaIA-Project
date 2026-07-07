const express = require('express');
const router = express.Router();
const { obtenerPlan, obtenerAreas, actualizarPlan } = require('../controllers/planController');
const verificarToken = require('../middlewares/authMiddleware');

router.get('/', verificarToken, obtenerPlan);
router.get('/areas', verificarToken, obtenerAreas);
router.put('/', verificarToken, actualizarPlan);

module.exports = router;
