const geminiModel = require('../config/gemini');
const { cognitive, semanticRAG, curriculum, linguistic, analytics } = require('../math_models');

// Generar saludo personalizado para la tutoría
const saludo = async (req, res) => {
  try {
    const nombre = req.alumno?.nombre_completo || 'Student';
    const nivel  = req.query?.nivel || 'intermediate';

    const prompt = `You are LinguaAI, an English tutor. Generate a warm, friendly greeting for a student named "${nombre}" who is at ${nivel} level.
The greeting should:
1. Be in English.
2. Be 2-3 sentences.
3. Welcome them and set a positive tone.
4. End with an engaging question to start the conversation.
5. Be natural and conversational.
Do NOT include any [CORRECTION] blocks. Only return the greeting text, nothing else.`;

    const result = await geminiModel.generateContent(prompt);
    const texto  = result.response.text().trim();

    res.json({ saludo: texto });
  } catch (err) {
    console.error(err);
    // Si falla la IA, devolver un saludo genérico
    res.json({ saludo: 'Hello! Welcome to your English practice session. I am here to help you improve your English skills. Let us start — can you tell me about something interesting you did recently?' });
  }
};

// Respuesta del tutor IA en sesión de conversación
const tutoria = async (req, res) => {
  const { mensaje } = req.body;

  if (!mensaje) {
    return res.status(400).json({ error: 'El mensaje es requerido' });
  }

  try {
    // ── MOTOR 1: Cognitive State Update (HOT PATH) ────────────────
    const id_alumno = req.alumno?.id_alumno || 'anonymous';
    const studentState = cognitive.updateStudentState(id_alumno, {
      responses: [{ correct: true, difficulty: 0.5 }],
      timestamps: [Date.now()],
      exercise_type: 'tutoria',
      student_text: mensaje
    });

    // ── MOTOR 4: Linguistic Analysis (HOT PATH) ───────────────────
    // We'll do basic analysis without reference (just student input)
    const linguisticAnalysis = linguistic.analyze(mensaje, '', 'grammar');

    // ── MOTOR 2: Semantic RAG (HOT PATH) ──────────────────────────
    // Retrieve relevant grammar rules for the student's level
    const ragResult = semanticRAG.retrieveAndRank(
      mensaje,
      studentState.cefr_level,
      linguisticAnalysis.grammar_errors.map(e => e.type),
      3
    );

    // ── MOTOR 3: Curriculum Routing (HOT PATH) ────────────────────
    const nextTask = curriculum.routeNextTask(studentState, 15);

    // Build enhanced prompt with math model insights
    const weaknessesStr = linguisticAnalysis.grammar_errors
      .map(e => e.type)
      .filter((v, i, a) => a.indexOf(v) === i)
      .join(', ');

    const ragContext = ragResult.context || '';

    const prompt = `You are an English tutor named LinguaAI. The student is at ${studentState.cefr_level} level (theta: ${studentState.theta}, momentum: ${studentState.momentum}).
${weaknessesStr ? `Student's known weaknesses: ${weaknessesStr}` : ''}
${ragContext ? `Relevant grammar rules:\n${ragContext}` : ''}
${studentState.risk_of_churn === 'high' ? 'WARNING: Student shows signs of frustration. Be extra encouraging and keep the response very positive.' : ''}

Your job is to:
1. Respond naturally to what the student wrote in English.
2. If the student made ANY grammar or vocabulary mistakes, gently correct EACH one. Provide EVERY correction in this exact JSON format at the end of your response (one block per mistake):
[CORRECTION]{"fragmentoOriginal":"the wrong word or phrase","sugerencia":"the corrected word or phrase","tipo":"gramatica or vocabulario or spelling","explicacion":"brief explanation in Spanish"}[/CORRECTION]
You MUST include one [CORRECTION]...[/CORRECTION] block for EACH mistake found. If there are 3 mistakes, include 3 blocks. If there are no mistakes, include zero blocks.
3. Keep your response short and conversational (2-4 sentences). Do NOT mention the corrections in the main response text — the correction blocks handle that.
4. Always ask a follow-up question to keep the conversation going.
5. Do NOT output any text after the last [/CORRECTION] block.

Student message: "${mensaje}"`;

    const result   = await geminiModel.generateContent(prompt);
    const texto    = result.response.text();

    let contenido    = texto;
    let correcciones = [];

    // Capturar TODOS los bloques [CORRECTION]...[/CORRECTION] con regex global
    const corrRegex = /\[CORRECTION\]([\s\S]*?)\[\/CORRECTION\]/g;
    let match;
    while ((match = corrRegex.exec(texto)) !== null) {
      try {
        const parsed = JSON.parse(match[1].trim());
        if (parsed.fragmentoOriginal && parsed.sugerencia) {
          correcciones.push({
            fragmentoOriginal: parsed.fragmentoOriginal,
            sugerencia: parsed.sugerencia,
            tipo: parsed.tipo || 'gramatica',
            explicacion: parsed.explicacion || 'Corrección sugerida.'
          });
        }
      } catch (_) {
        // Si el JSON no se puede parsear, intentar limpiar y reintentar
        try {
          const cleaned = match[1].trim().replace(/[\n\r]/g, ' ').replace(/\s+/g, ' ');
          const parsed = JSON.parse(cleaned);
          if (parsed.fragmentoOriginal && parsed.sugerencia) {
            correcciones.push({
              fragmentoOriginal: parsed.fragmentoOriginal,
              sugerencia: parsed.sugerencia,
              tipo: parsed.tipo || 'gramatica',
              explicacion: parsed.explicacion || 'Corrección sugerida.'
            });
          }
        } catch (__) {}
      }
    }

    // Eliminar TODOS los bloques de corrección del contenido principal
    contenido = texto.replace(/\[CORRECTION\][\s\S]*?\[\/CORRECTION\]/g, '').trim();

    // ── Update cognitive state with corrections (HOT PATH) ──────────
    if (correcciones.length > 0) {
      cognitive.updateStudentState(id_alumno, {
        responses: correcciones.map(c => ({
          correct: false,
          difficulty: 0.5,
          item: c.fragmentoOriginal,
          word: c.sugerencia
        })),
        timestamps: [Date.now()],
        exercise_type: 'tutoria'
      });
    }

    // Return enriched response (keeping all original fields, adding math model data)
    res.json({
      contenido,
      correcciones,
      // ── Math model enrichments (new fields, don't break existing) ──
      cognitive_state: {
        theta: studentState.theta,
        cefr_level: studentState.cefr_level,
        momentum: studentState.momentum,
        entropy_score: studentState.entropy_score,
        risk_of_churn: studentState.risk_of_churn
      },
      linguistic_analysis: {
        edit_distance: linguisticAnalysis.edit_distance,
        edit_similarity: linguisticAnalysis.edit_similarity,
        grammar_errors_detected: linguisticAnalysis.grammar_errors.length
      },
      next_recommendation: {
        module: nextTask.next_task.module,
        topic: nextTask.next_task.topic,
        difficulty: nextTask.next_task.difficulty,
        reason: nextTask.next_task.reason
      }
    });
  } catch (err) {
    console.error(err);
    res.status(500).json({ error: 'Error al conectar con Gemini' });
  }
};

// Generar texto para mecanografía
const mecanografia = async (req, res) => {
  const { nivel, tema } = req.body;

  const palabras = nivel === 'principiante' ? 50 : nivel === 'avanzado' ? 150 : 100;

  const topicMap = {
    'general': 'general knowledge and daily life',
    'ciencia': 'science and nature',
    'tecnologia': 'technology and innovation',
    'viajes': 'travel and exploring the world',
    'cultura': 'culture, art and traditions',
    'negocios': 'business and professional life'
  };

  const topicDescription = topicMap[tema] || tema || 'general knowledge';

  try {
    // ── MOTOR 3: Curriculum — Difficulty calibration ───────────────
    const id_alumno = req.alumno?.id_alumno || 'anonymous';
    const studentState = cognitive.getStudentState(id_alumno);
    const difficulty = curriculum._partitionDifficulty(studentState.theta, studentState.cefr_level);

    const prompt = `Generate a single English paragraph of approximately ${palabras} words about the topic: "${topicDescription}".
The text should be appropriate for a ${nivel || 'intermediate'} English learner level:
- If principiante: use simple vocabulary, short sentences, basic grammar structures (present tense mainly).
- If intermedio: use moderate vocabulary, compound and complex sentences, mix of tenses.
- If avanzado: use advanced vocabulary, complex sentences, varied grammatical structures, idiomatic expressions.

IMPORTANT: Only return the paragraph text, nothing else. No titles, no quotes, no explanations, just the plain English paragraph text. Do NOT wrap the text in any formatting or markdown.`;

    const result = await geminiModel.generateContent(prompt);
    let texto  = result.response.text().trim();
    // Limpiar posibles caracteres de formato que la IA pueda agregar
    texto = texto.replace(/^["']|["']$/g, '').replace(/```[\s\S]*?```/g, (m) => m.replace(/```\w*\n?/g, '').trim()).trim();

    if (!texto || texto.length < 20) {
      return res.status(500).json({ error: 'El texto generado es demasiado corto' });
    }

    // ── MOTOR 2: Readability scoring ───────────────────────────────
    const fkScore = semanticRAG.fleschKincaid(texto);
    const clScore = semanticRAG.colemanLiau(texto);

    res.json({
      texto,
      // ── Math model enrichments ────────────────────────────────────
      readability: {
        flesch_kincaid: fkScore,
        coleman_liau: clScore
      },
      calibrated_difficulty: Math.round(difficulty * 100) / 100
    });
  } catch (err) {
    console.error(err);
    res.status(500).json({ error: 'Error al generar texto' });
  }
};

// Generar texto para pronunciación
const pronunciacion = async (req, res) => {
  try {
    const prompt = `Generate a short English paragraph of 2-3 sentences (about 40-60 words) suitable for pronunciation practice.
Include a variety of vowel and consonant sounds. Identify 3 complex or challenging words from the text.
You MUST respond ONLY with valid JSON in this exact format, no additional text before or after:
{"titulo":"Title of the passage","texto":"The full English text here...","palabrasComplejas":["word1","word2","word3"]}`;

    const result = await geminiModel.generateContent(prompt);
    let raw      = result.response.text().trim();

    // Limpiar markdown y caracteres extraños
    raw = raw.replace(/```json\s*/gi, '').replace(/```\s*/gi, '').trim();

    // Intentar extraer JSON si hay texto antes o después
    const jsonMatch = raw.match(/\{[\s\S]*\}/);
    if (jsonMatch) {
      raw = jsonMatch[0];
    }

    let data;
    try {
      data = JSON.parse(raw);
    } catch (parseErr) {
      console.error('Error parseando respuesta de pronunciación:', raw);
      return res.json({
        titulo: 'Daily Practice',
        texto: 'The best way to improve your pronunciation is to practice every day. Try reading aloud and recording yourself to identify areas for improvement.',
        palabrasComplejas: ['pronunciation', 'improvement', 'identify']
      });
    }

    // Validar campos obligatorios
    if (!data.texto || typeof data.texto !== 'string') {
      data.texto = 'The best way to improve your pronunciation is to practice every day. Try reading aloud and recording yourself to identify areas for improvement.';
    }
    if (!data.titulo || typeof data.titulo !== 'string') {
      data.titulo = 'Daily Practice';
    }
    if (!Array.isArray(data.palabrasComplejas)) {
      data.palabrasComplejas = [];
    }

    res.json(data);
  } catch (err) {
    console.error(err);
    res.json({
      titulo: 'Daily Practice',
      texto: 'The best way to improve your pronunciation is to practice every day. Try reading aloud and recording yourself to identify areas for improvement.',
      palabrasComplejas: ['pronunciation', 'improvement', 'identify']
    });
  }
};

// Analizar pronunciación
const analizarPronunciacion = async (req, res) => {
  const { texto_original, texto_reconocido } = req.body;

  if (!texto_original || !texto_reconocido) {
    return res.status(400).json({ error: 'Se requiere el texto original y el texto reconocido' });
  }

  try {
    // ── MOTOR 4: Linguistic — Pronunciation analysis (DTW + RBF) ───
    const pronAnalysis = linguistic.computePronunciationScore(texto_reconocido, texto_original);

    const prompt = `You are a pronunciation analysis expert. Compare these two English texts:
Original text: "${texto_original}"
Student's spoken text (transcribed): "${texto_reconocido}"

Analyze the pronunciation quality based on word similarity, missing words, and phonetic accuracy.
You MUST respond ONLY with valid JSON in this exact format, no additional text before or after:
{"puntajeFonetico":75,"palabrasMalPronunciadas":["word1","word2"],"retroalimentacion":"Tu pronunciación fue buena pero puedes mejorar en..."}

Rules:
- "puntajeFonetico" MUST be a number between 0 and 100 (integer, no decimals).
- "palabrasMalPronunciadas" MUST be a JSON array of strings. Include words from the original text that were mispronounced, missing, or significantly altered. If all words were pronounced correctly, use an empty array [].
- "retroalimentacion" MUST be a string with 2-3 sentences of constructive feedback in Spanish.
- Do NOT include any text outside the JSON object.`;

    const result = await geminiModel.generateContent(prompt);
    let raw      = result.response.text().trim();

    // Limpiar markdown y caracteres extraños
    raw = raw.replace(/```json\s*/gi, '').replace(/```\s*/gi, '').trim();

    // Intentar extraer JSON si hay texto antes o después
    const jsonMatch = raw.match(/\{[\s\S]*\}/);
    if (jsonMatch) {
      raw = jsonMatch[0];
    }

    let data;
    try {
      data = JSON.parse(raw);
    } catch (parseErr) {
      console.error('Error parseando respuesta de pronunciación:', raw);
      // Devolver un resultado por defecto si el JSON no se puede parsear
      return res.json({
        puntajeFonetico: pronAnalysis.score,
        palabrasMalPronunciadas: pronAnalysis.mispronounced_words,
        retroalimentacion: 'No se pudo analizar completamente tu pronunciación. Intenta de nuevo hablando más claro y cerca del micrófono.',
        // Math model enrichment
        math_score: pronAnalysis.score,
        rbf_tolerance: pronAnalysis.rbf_tolerance
      });
    }

    // Validar y normalizar la respuesta
    if (typeof data.puntajeFonetico !== 'number' || isNaN(data.puntajeFonetico)) {
      data.puntajeFonetico = pronAnalysis.score;
    }
    data.puntajeFonetico = Math.max(0, Math.min(100, Math.round(data.puntajeFonetico)));

    if (!Array.isArray(data.palabrasMalPronunciadas)) {
      data.palabrasMalPronunciadas = pronAnalysis.mispronounced_words;
    }

    if (typeof data.retroalimentacion !== 'string' || data.retroalimentacion.length < 5) {
      data.retroalimentacion = 'Sigue practicando para mejorar tu pronunciación.';
    }

    // Add math model enrichments
    data.math_score = pronAnalysis.score;
    data.rbf_tolerance = pronAnalysis.rbf_tolerance;

    res.json(data);
  } catch (err) {
    console.error(err);
    res.status(500).json({
      puntajeFonetico: 0,
      palabrasMalPronunciadas: [],
      retroalimentacion: 'Hubo un error al analizar tu pronunciación. Por favor intenta de nuevo.'
    });
  }
};

// Generar preguntas para el test de diagnóstico
const diagnosticPreguntas = async (req, res) => {
  try {
    const prompt = `Generate 10 English language proficiency questions ranging from beginner to advanced.
Each question must be multiple choice with 4 options.
Respond ONLY in this JSON format (array of 10 objects):
[
  {
    "id": 1,
    "pregunta": "...",
    "opciones": ["option1","option2","option3","option4"],
    "respuestaCorrecta": "correct option text"
  }
]
Only return the JSON array, nothing else.`;

    const result = await geminiModel.generateContent(prompt);
    let raw      = result.response.text().trim();
    raw          = raw.replace(/```json|```/g, '').trim();
    const data   = JSON.parse(raw);

    res.json(data);
  } catch (err) {
    console.error(err);
    res.status(500).json({ error: 'Error al generar preguntas' });
  }
};

module.exports = { saludo, tutoria, mecanografia, pronunciacion, analizarPronunciacion, diagnosticPreguntas };
