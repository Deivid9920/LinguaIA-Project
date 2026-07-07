CREATE DATABASE IF NOT EXISTS linguaai;
USE linguaai;

-- alumno
CREATE TABLE alumno (
  id_alumno       INT PRIMARY KEY AUTO_INCREMENT,
  nombre_completo VARCHAR(100) NOT NULL,
  correo          VARCHAR(150) NOT NULL UNIQUE,
  contrasena      VARCHAR(255) NOT NULL,
  fecha_registro  DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP
);

-- sesion_auth
CREATE TABLE sesion_auth (
  id_sesion_auth   INT PRIMARY KEY AUTO_INCREMENT,
  id_alumno        INT NOT NULL,
  token            VARCHAR(255) NOT NULL,
  fecha_inicio     DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP,
  fecha_expiracion DATETIME NOT NULL,
  FOREIGN KEY (id_alumno) REFERENCES alumno(id_alumno)
    ON DELETE CASCADE ON UPDATE CASCADE
);

-- diagnostico
CREATE TABLE diagnostico (
  id_diagnostico   INT PRIMARY KEY AUTO_INCREMENT,
  id_alumno        INT NOT NULL,
  puntaje_obtenido DECIMAL(5,2) NOT NULL,
  nivel_asignado   VARCHAR(50) NOT NULL,
  fecha_aplicacion DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP,
  FOREIGN KEY (id_alumno) REFERENCES alumno(id_alumno)
    ON DELETE CASCADE ON UPDATE CASCADE
);

-- area_enfoque
CREATE TABLE area_enfoque (
  id_area     INT PRIMARY KEY AUTO_INCREMENT,
  nombre_area VARCHAR(80) NOT NULL
);

INSERT INTO area_enfoque (nombre_area) VALUES
  ('Conversación'),
  ('Gramática'),
  ('Vocabulario'),
  ('Pronunciación'),
  ('Escritura');

-- plan_aprendizaje
CREATE TABLE plan_aprendizaje (
  id_plan            INT PRIMARY KEY AUTO_INCREMENT,
  id_alumno          INT NOT NULL,
  id_diagnostico     INT NOT NULL,
  nivel_objetivo     VARCHAR(50) NOT NULL,
  dias_practica      INT NOT NULL,
  estado_plan        VARCHAR(20) NOT NULL DEFAULT 'Activo',
  fecha_creacion     DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP,
  fecha_modificacion DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP
                     ON UPDATE CURRENT_TIMESTAMP,
  FOREIGN KEY (id_alumno) REFERENCES alumno(id_alumno)
    ON DELETE CASCADE ON UPDATE CASCADE,
  FOREIGN KEY (id_diagnostico) REFERENCES diagnostico(id_diagnostico)
    ON DELETE RESTRICT ON UPDATE CASCADE
);

-- plan_area_enfoque
CREATE TABLE plan_area_enfoque (
  id_plan_area INT PRIMARY KEY AUTO_INCREMENT,
  id_plan      INT NOT NULL,
  id_area      INT NOT NULL,
  FOREIGN KEY (id_plan) REFERENCES plan_aprendizaje(id_plan)
    ON DELETE CASCADE ON UPDATE CASCADE,
  FOREIGN KEY (id_area) REFERENCES area_enfoque(id_area)
    ON DELETE RESTRICT ON UPDATE CASCADE
);

-- sesion_modulo
CREATE TABLE sesion_modulo (
  id_sesion        INT PRIMARY KEY AUTO_INCREMENT,
  id_alumno        INT NOT NULL,
  modulo           VARCHAR(30) NOT NULL,
  duracion_seg     INT DEFAULT NULL,
  puntaje          DECIMAL(5,2) DEFAULT NULL,
  wpm              INT DEFAULT NULL,
  precision_pct    DECIMAL(5,2) DEFAULT NULL,
  puntaje_fonetico DECIMAL(5,2) DEFAULT NULL,
  num_intercambios INT DEFAULT NULL,
  fecha_sesion     DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP,
  FOREIGN KEY (id_alumno) REFERENCES alumno(id_alumno)
    ON DELETE CASCADE ON UPDATE CASCADE
);

-- progreso_general
CREATE TABLE progreso_general (
  id_progreso          INT PRIMARY KEY AUTO_INCREMENT,
  id_alumno            INT NOT NULL UNIQUE,
  puntos_xp            INT NOT NULL DEFAULT 0,
  nivel_xp             VARCHAR(50) NOT NULL DEFAULT 'Principiante',
  ultima_actualizacion DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP
                       ON UPDATE CURRENT_TIMESTAMP,
  FOREIGN KEY (id_alumno) REFERENCES alumno(id_alumno)
    ON DELETE CASCADE ON UPDATE CASCADE
);

-- trigger: progreso_general
DELIMITER $$
CREATE TRIGGER trg_crear_progreso
AFTER INSERT ON alumno
FOR EACH ROW
BEGIN
  INSERT INTO progreso_general (id_alumno, puntos_xp, nivel_xp)
  VALUES (NEW.id_alumno, 0, 'Principiante');
END$$
DELIMITER ;