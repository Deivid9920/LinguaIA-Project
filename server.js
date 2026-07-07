require('dotenv').config();
const express = require('express');
const cors    = require('cors');
const path    = require('path');
const fs      = require('fs');

const app  = express();
const PORT = process.env.PORT || 3000;

app.use(cors());
app.use(express.json());
app.use(express.static(path.join(__dirname, 'public')));

// API Routes (MVC pattern)
app.use('/api/auth',        require('./routes/authRoutes'));
app.use('/api/diagnostico', require('./routes/diagnosticoRoutes'));
app.use('/api/plan',        require('./routes/planRoutes'));
app.use('/api/sesiones',    require('./routes/sesionesRoutes'));
app.use('/api/progreso',    require('./routes/progresoRoutes'));
app.use('/api/ia',          require('./routes/iaRoutes'));

// Math Models API Routes (new — provides access to cognitive state, analytics, etc.)
app.use('/api/math',        require('./routes/mathRoutes'));

// Download endpoint for the project ZIP
app.get('/api/download/project', (req, res) => {
  const zipPath = path.join(__dirname, '..', 'LinguaAI-FullStack3.zip');
  if (fs.existsSync(zipPath)) {
    res.download(zipPath, 'LinguaAI-FullStack3.zip', (err) => {
      if (err && !res.headersSent) {
        console.error('Error downloading file:', err.message);
        res.status(500).json({ error: 'Error al descargar el archivo' });
      }
    });
  } else {
    res.status(404).json({ error: 'Archivo ZIP no encontrado. Ejecuta el script de empaquetado primero.' });
  }
});

app.get('/', (req, res) => {
  res.sendFile(path.join(__dirname, 'public', '01-login-registro.html'));
});

app.listen(PORT, () => {
  console.log(`LinguaAI Full-Stack corriendo en http://localhost:${PORT}`);
  console.log(`Motores matemáticos: 5 motores + 3 primitivas activos`);
  console.log(`Descarga del proyecto: http://localhost:${PORT}/api/download/project`);
});
