const pool   = require('../config/db');
const bcrypt = require('bcryptjs');
const jwt    = require('jsonwebtoken');

// Registro
const registrar = async (req, res) => {
  const { nombre_completo, correo, contrasena } = req.body;

  if (!nombre_completo || !correo || !contrasena) {
    return res.status(400).json({ error: 'Todos los campos son obligatorios' });
  }

  try {
    const [existe] = await pool.query(
      'SELECT id_alumno FROM alumno WHERE correo = ?', [correo]
    );
    if (existe.length > 0) {
      return res.status(409).json({ error: 'Este correo ya está registrado' });
    }

    const hash = await bcrypt.hash(contrasena, 10);
    const [result] = await pool.query(
      'INSERT INTO alumno (nombre_completo, correo, contrasena) VALUES (?, ?, ?)',
      [nombre_completo, correo, hash]
    );

    const id_alumno = result.insertId;
    const token = jwt.sign({ id_alumno, nombre_completo, correo }, process.env.JWT_SECRET, { expiresIn: '24h' });

    const expiracion = new Date(Date.now() + 24 * 60 * 60 * 1000);
    await pool.query(
      'INSERT INTO sesion_auth (id_alumno, token, fecha_expiracion) VALUES (?, ?, ?)',
      [id_alumno, token, expiracion]
    );

    // Obtener nivel_xp del progreso general (creado por trigger)
    const [prog] = await pool.query(
      'SELECT nivel_xp FROM progreso_general WHERE id_alumno = ?',
      [id_alumno]
    );
    const nivel_xp = prog[0]?.nivel_xp || 'Principiante';

    res.status(201).json({ token, id_alumno, nombre_completo, nivel_xp });
  } catch (err) {
    console.error(err);
    res.status(500).json({ error: 'Error al registrar el usuario' });
  }
};

// Login
const login = async (req, res) => {
  const { correo, contrasena } = req.body;

  if (!correo || !contrasena) {
    return res.status(400).json({ error: 'Correo y contraseña requeridos' });
  }

  try {
    const [rows] = await pool.query(
      'SELECT * FROM alumno WHERE correo = ?', [correo]
    );
    if (rows.length === 0) {
      return res.status(401).json({ error: 'Credenciales incorrectas' });
    }

    const alumno = rows[0];
    const coincide = await bcrypt.compare(contrasena, alumno.contrasena);
    if (!coincide) {
      return res.status(401).json({ error: 'Credenciales incorrectas' });
    }

    const token = jwt.sign(
      { id_alumno: alumno.id_alumno, nombre_completo: alumno.nombre_completo, correo: alumno.correo },
      process.env.JWT_SECRET,
      { expiresIn: '24h' }
    );

    const expiracion = new Date(Date.now() + 24 * 60 * 60 * 1000);
    await pool.query(
      'INSERT INTO sesion_auth (id_alumno, token, fecha_expiracion) VALUES (?, ?, ?)',
      [alumno.id_alumno, token, expiracion]
    );

    // Obtener nivel_xp del progreso general
    const [prog] = await pool.query(
      'SELECT nivel_xp FROM progreso_general WHERE id_alumno = ?',
      [alumno.id_alumno]
    );
    const nivel_xp = prog[0]?.nivel_xp || 'Principiante';

    res.json({ token, id_alumno: alumno.id_alumno, nombre_completo: alumno.nombre_completo, nivel_xp });
  } catch (err) {
    console.error(err);
    res.status(500).json({ error: 'Error al iniciar sesión' });
  }
};

// Logout
const logout = async (req, res) => {
  const authHeader = req.headers['authorization'];
  const token = authHeader && authHeader.split(' ')[1];
  if (token) {
    await pool.query('DELETE FROM sesion_auth WHERE token = ?', [token]);
  }
  res.json({ ok: true });
};

module.exports = { registrar, login, logout };
