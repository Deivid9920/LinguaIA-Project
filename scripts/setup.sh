#!/bin/bash
echo "=== LinguaAI Full-Stack - Script de Configuración ==="
echo ""

# 1. Copiar .env.example a .env si no existe
if [ ! -f .env ]; then
  cp .env.example .env
  echo "✓ Archivo .env creado desde .env.example"
  echo "  IMPORTANTE: Edita .env y configura tus credenciales de BD y API de Gemini"
else
  echo "✓ Archivo .env ya existe (no se modifica)"
fi

# 2. Instalar dependencias
echo ""
echo "Instalando dependencias..."
npm install
echo "✓ Dependencias instaladas"

# 3. Instrucciones para la base de datos
echo ""
echo "=== Configuración de Base de Datos ==="
echo "1. Importa el esquema de la base de datos:"
echo "   mysql -u root -p < database/schema.sql"
echo ""
echo "2. Opcionalmente, crea un usuario dedicado:"
echo "   mysql -u root -p -e \"CREATE USER 'linguaai'@'localhost' IDENTIFIED BY 'tu_password';\""
echo "   mysql -u root -p -e \"GRANT ALL PRIVILEGES ON linguaai.* TO 'linguaai'@'localhost';\""
echo "   mysql -u root -p -e \"FLUSH PRIVILEGES;\""
echo ""

# 4. Instrucciones finales
echo "=== Para iniciar el servidor ==="
echo "  Modo desarrollo: npm run dev"
echo "  Modo producción: npm start"
echo ""
echo "El servidor estará disponible en: http://localhost:3000"
echo ""
echo "=== IMPORTANTE ==="
echo "Recuerda configurar en .env:"
echo "  - DB_PASSWORD: contraseña de tu base de datos MySQL"
echo "  - GEMINI_API_KEY: tu clave de API de Google Gemini"
echo "  - JWT_SECRET: un secreto fuerte para los tokens JWT"
echo ""
echo "¡Listo!"
