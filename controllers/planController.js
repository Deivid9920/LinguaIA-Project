const pool    = require('../config/db');

// Obtener plan del alumno con sus áreas
const obtenerPlan = async (req, res) => {
  try {
    const [plan] = await pool.query(
      `SELECT p.*, GROUP_CONCAT(a.nombre_area SEPARATOR ', ') AS areas
       FROM plan_aprendizaje p
       LEFT JOIN plan_area_enfoque pa ON p.id_plan = pa.id_plan
       LEFT JOIN area_enfoque a ON pa.id_area = a.id_area
       WHERE p.id_alumno = ?
       GROUP BY p.id_plan
       ORDER BY p.id_plan DESC LIMIT 1`,
      [req.alumno.id_alumno]
    );

    if (plan.length === 0) {
      return res.json(null);
    }

    const [areasIds] = await pool.query(
      'SELECT id_area FROM plan_area_enfoque WHERE id_plan = ?',
      [plan[0].id_plan]
    );

    res.json({ ...plan[0], areas_ids: areasIds.map(a => a.id_area) });
  } catch (err) {
    console.error(err);
    res.status(500).json({ error: 'Error al obtener el plan' });
  }
};

// Obtener catálogo de áreas
const obtenerAreas = async (req, res) => {
  try {
    const [areas] = await pool.query('SELECT * FROM area_enfoque');
    res.json(areas);
  } catch (err) {
    res.status(500).json({ error: 'Error al obtener áreas' });
  }
};

// Actualizar plan (CON TRANSACCIÓN)
const actualizarPlan = async (req, res) => {
  const { nivel_objetivo, dias_practica, estado_plan, areas_ids } = req.body;
  const id_alumno = req.alumno.id_alumno;

  if (!nivel_objetivo || !dias_practica || !areas_ids || areas_ids.length === 0) {
    return res.status(400).json({ error: 'Datos incompletos para actualizar el plan' });
  }

  const connection = await pool.getConnection();
  try {
    await connection.beginTransaction();

    const [plan] = await connection.query(
      'SELECT id_plan FROM plan_aprendizaje WHERE id_alumno = ? ORDER BY id_plan DESC LIMIT 1',
      [id_alumno]
    );

    if (plan.length === 0) {
      await connection.rollback();
      return res.status(404).json({ error: 'No se encontró un plan para este alumno' });
    }

    const id_plan = plan[0].id_plan;

    await connection.query(
      'UPDATE plan_aprendizaje SET nivel_objetivo = ?, dias_practica = ?, estado_plan = ? WHERE id_plan = ?',
      [nivel_objetivo, dias_practica, estado_plan || 'Activo', id_plan]
    );

    await connection.query('DELETE FROM plan_area_enfoque WHERE id_plan = ?', [id_plan]);

    const valores = areas_ids.map(id_area => [id_plan, id_area]);
    await connection.query('INSERT INTO plan_area_enfoque (id_plan, id_area) VALUES ?', [valores]);

    await connection.commit();
    res.json({ ok: true, mensaje: 'Plan actualizado correctamente' });
  } catch (err) {
    await connection.rollback();
    console.error(err);
    res.status(500).json({ error: 'Error al actualizar el plan' });
  } finally {
    connection.release();
  }
};

module.exports = { obtenerPlan, obtenerAreas, actualizarPlan };
