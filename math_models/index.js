/**
 * LinguaAI Mathematical Models — Module Index
 * 5 Engines + 3 Primitives
 *
 * From 85 loose files → 5 Engines + 3 Primitives
 * 48 functions → 5 main methods
 *
 * Usage:
 *   const { CognitiveEngine, SemanticRAGEngine, CurriculumEngine,
 *           LinguisticEngine, AnalyticsEngine } = require('./math_models');
 */

// ── 5 Engines ────────────────────────────────────────────────────────
const CognitiveEngine   = require('./engines/cognitiveEngine');
const SemanticRAGEngine = require('./engines/semanticRagEngine');
const CurriculumEngine  = require('./engines/curriculumEngine');
const LinguisticEngine  = require('./engines/linguisticEngine');
const AnalyticsEngine   = require('./engines/analyticsEngine');

// ── 3 Primitives ─────────────────────────────────────────────────────
const linearAlgebra = require('./primitives/linearAlgebra');
const distances     = require('./primitives/distances');
const stochastic    = require('./primitives/stochastic');

// ── Singleton instances (shared across the app) ──────────────────────
const cognitive   = new CognitiveEngine();
const semanticRAG = new SemanticRAGEngine();
const curriculum  = new CurriculumEngine();
const linguistic  = new LinguisticEngine();
const analytics   = new AnalyticsEngine();

module.exports = {
  // Engines (classes)
  CognitiveEngine,
  SemanticRAGEngine,
  CurriculumEngine,
  LinguisticEngine,
  AnalyticsEngine,

  // Singleton instances (ready to use)
  cognitive,
  semanticRAG,
  curriculum,
  linguistic,
  analytics,

  // Primitives (utility modules)
  linearAlgebra,
  distances,
  stochastic
};
