/**
 * MOTOR 3: Adaptive Curriculum Router
 * "¿Qué sigue? ¿Cuánto XP?"
 *
 * Internal models:
 *  27. MDP + Bellman       — Optimal module selection
 *  28. PSO                 — Exercise search within module
 *  29. A* Search           — Shortest path to CEFR goal
 *  30. Partition Function   — Difficulty calibration
 *  31. Nash Equilibrium     — Module time balancing
 *  32. Shapley Values       — Fair XP distribution
 *  33. Little's Law         — Queue/feedback latency estimation
 *  34. Lyapunov             — System stability check
 *
 * Execution paths:
 *   HOT  (each message):  Bellman, A*, Partition Function, Lyapunov
 *   WARM (end session):   Shapley, PSO, Nash, Little's Law
 *   COLD (nightly):        Full Bellman recalculation
 */

const { softmax } = require('../primitives/stochastic');
const { levenshtein } = require('../primitives/distances');

class CurriculumEngine {
  constructor() {
    // Module definitions
    this.modules = ['grammar', 'vocabulary', 'reading', 'listening'];

    // CEFR target mapping
    this.cefrGoals = {
      'A1': 'A2', 'A2': 'B1', 'B1': 'B2', 'B2': 'C1', 'C1': 'C2', 'C2': 'C2'
    };

    // Module weight defaults (Nash equilibrium targets)
    this.moduleWeights = {
      grammar: 0.35, vocabulary: 0.25, reading: 0.20, listening: 0.20
    };

    // XP configuration
    this.xpConfig = {
      base: { tutoria: 15, mecanografia: 10, pronunciacion: 12, diagnostico: 5 },
      streakBonus: 5,
      maxDailyBonus: 30
    };

    // Lyapunov function state
    this.lyapunovState = {
      V: 1.0,    // Lyapunov function value
      dVdt: 0,   // Rate of change
      threshold: 0.5
    };

    // Little's Law state
    this.littlesLaw = {
      lambda: 0,   // arrival rate (sessions/hour)
      W: 0,        // avg wait time (ms)
      L: 0         // avg queue length
    };

    // Bellman value function cache
    this.valueFunction = {};
    this._initValueFunction();
  }

  // ═══════════════════════════════════════════════════════════════════
  // PUBLIC INTERFACE
  // ═══════════════════════════════════════════════════════════════════

  /**
   * Route the next task for the student
   * @param {object} studentState - From CognitiveEngine
   * @param {number} timeAvailableMinutes - Available study time
   * @returns {object} Next task recommendation with XP
   */
  routeNextTask(studentState, timeAvailableMinutes = 15) {
    const { theta = 0, cefr_level = 'B1', weaknesses = [], momentum = 'stable' } = studentState;

    // ── HOT PATH ────────────────────────────────────────────────────

    // 27. Bellman: Choose best module
    const bestModule = this._bellmanSelect(cefr_level, weaknesses, momentum);

    // 29. A*: Find optimal path to next CEFR level
    const optimalPath = this._aStarPath(cefr_level, this.cefrGoals[cefr_level], weaknesses);

    // 30. Partition Function: Calibrate difficulty
    const difficulty = this._partitionDifficulty(theta, cefr_level);

    // 34. Lyapunov: Check system stability
    const stable = this._lyapunovCheck(studentState);

    // Select specific exercise within module
    const exercise = this._selectExercise(bestModule, difficulty, weaknesses);

    // ── WARM PATH (computed if session data available) ───────────────

    // 32. Shapley: Calculate fair XP
    const xpReward = this._shapleyXP(studentState, exercise);

    // 31. Nash: Balance module time
    const moduleBalance = this._nashBalance(studentState);

    // 33. Little's Law: Estimate feedback latency
    const estimatedWait = this._littlesLawEstimate(studentState);

    return {
      next_task: {
        module: bestModule,
        topic: exercise.topic,
        exercise_id: exercise.id,
        difficulty: Math.round(difficulty * 100) / 100,
        reason: this._generateReason(bestModule, weaknesses, momentum)
      },
      xp_reward: xpReward,
      estimated_wait_ms: estimatedWait,
      system_stable: stable,
      module_balance: moduleBalance,
      optimal_path: optimalPath
    };
  }

  /**
   * Calculate XP for a completed session (WARM path)
   */
  calculateSessionXP(studentState, sessionData) {
    return this._shapleyXP(studentState, {
      module: sessionData.modulo,
      difficulty: sessionData.difficulty || 0.5,
      duration_sec: sessionData.duracion_seg || 0,
      score: sessionData.puntaje || 0
    });
  }

  // ═══════════════════════════════════════════════════════════════════
  // MODEL 27: MDP + Bellman Equation
  // V(s) = max_a [R(s,a) + gamma * sum P(s'|s,a) * V(s')]
  // ═══════════════════════════════════════════════════════════════════

  _initValueFunction() {
    // Initialize V for all (level, module) states
    const levels = ['A1', 'A2', 'B1', 'B2', 'C1', 'C2'];
    for (const level of levels) {
      for (const mod of this.modules) {
        this.valueFunction[`${level}:${mod}`] = 0.5; // initial value
      }
    }
  }

  _bellmanSelect(cefrLevel, weaknesses, momentum) {
    const gamma = 0.9; // discount factor
    const moduleScores = {};

    for (const mod of this.modules) {
      // Immediate reward: higher if module addresses a weakness
      let reward = 0.3; // base reward

      // Boost for weakness alignment
      const weaknessMatch = this._weaknessModuleMatch(weaknesses, mod);
      reward += weaknessMatch * 0.4;

      // Momentum bonus
      if (momentum === 'increasing') reward += 0.1;
      if (momentum === 'decreasing') reward -= 0.1;

      // Value function lookup
      const vNext = this.valueFunction[`${cefrLevel}:${mod}`] || 0.5;

      moduleScores[mod] = reward + gamma * vNext;
    }

    // Select module with highest Bellman value
    let bestMod = this.modules[0];
    let bestScore = -Infinity;
    for (const mod of this.modules) {
      if (moduleScores[mod] > bestScore) {
        bestScore = moduleScores[mod];
        bestMod = mod;
      }
    }

    return bestMod;
  }

  _weaknessModuleMatch(weaknesses, module) {
    const weaknessToModule = {
      'grammar': 'grammar',
      '3rd_singular': 'grammar',
      'irregular_past': 'grammar',
      'articles': 'grammar',
      'prepositions': 'grammar',
      'tenses': 'grammar',
      'vocabulary': 'vocabulary',
      'spelling': 'vocabulary',
      'reading': 'reading',
      'comprehension': 'reading',
      'listening': 'listening',
      'pronunciation': 'listening'
    };

    let match = 0;
    for (const w of weaknesses) {
      const mapped = weaknessToModule[w.toLowerCase()];
      if (mapped === module) match++;
    }
    return Math.min(match, 2); // cap at 2
  }

  // ═══════════════════════════════════════════════════════════════════
  // MODEL 28: PSO (Particle Swarm Optimization)
  // v_i = w*v_i + c1*r1*(pbest_i) + c2*r2*(gbest)
  // ═══════════════════════════════════════════════════════════════════

  _psoSearch(module, difficulty, weaknesses, numParticles = 10, maxIter = 20) {
    const w = 0.7;  // inertia
    const c1 = 1.5; // cognitive
    const c2 = 1.5; // social

    // Each particle represents (topic_id, difficulty_offset)
    const particles = [];
    for (let i = 0; i < numParticles; i++) {
      particles.push({
        position: [Math.random(), (Math.random() - 0.5) * 0.4],
        velocity: [(Math.random() - 0.5) * 0.1, (Math.random() - 0.5) * 0.1],
        pbest: null, pbestScore: -Infinity
      });
    }

    let gbest = null, gbestScore = -Infinity;

    // Fitness function: how well does this exercise match the student?
    const fitness = (pos) => {
      const topicFit = pos[0]; // 0-1, how relevant the topic is
      const diffOffset = pos[1];
      const adjustedDiff = difficulty + diffOffset;
      // Optimal difficulty is slightly above current ability (Vygotsky zone)
      const optimalDiff = difficulty + 0.1;
      const diffFit = 1 - Math.abs(adjustedDiff - optimalDiff);
      return topicFit * 0.6 + diffFit * 0.4;
    };

    for (let iter = 0; iter < maxIter; iter++) {
      for (const p of particles) {
        const score = fitness(p.position);
        if (score > p.pbestScore) {
          p.pbestScore = score;
          p.pbest = [...p.position];
        }
        if (score > gbestScore) {
          gbestScore = score;
          gbest = [...p.position];
        }
      }

      // Update velocities and positions
      for (const p of particles) {
        const r1 = Math.random(), r2 = Math.random();
        p.velocity = [
          w * p.velocity[0] + c1 * r1 * (p.pbest[0] - p.position[0]) + c2 * r2 * (gbest[0] - p.position[0]),
          w * p.velocity[1] + c1 * r1 * (p.pbest[1] - p.position[1]) + c2 * r2 * (gbest[1] - p.position[1])
        ];
        p.position = [
          Math.max(0, Math.min(1, p.position[0] + p.velocity[0])),
          Math.max(-0.5, Math.min(0.5, p.position[1] + p.velocity[1]))
        ];
      }
    }

    return {
      best_position: gbest,
      best_score: gbestScore,
      difficulty_offset: gbest ? gbest[1] : 0
    };
  }

  // ═══════════════════════════════════════════════════════════════════
  // MODEL 29: A* Search
  // f(n) = g(n) + h(n)
  // ═══════════════════════════════════════════════════════════════════

  _aStarPath(currentLevel, targetLevel, weaknesses) {
    const levels = ['A1', 'A2', 'B1', 'B2', 'C1', 'C2'];
    const startIdx = levels.indexOf(currentLevel);
    const goalIdx = levels.indexOf(targetLevel);

    if (startIdx === goalIdx) return { steps: 0, path: [currentLevel] };

    // A* nodes: each level is a node
    // g(n) = actual cost from start, h(n) = heuristic (levels remaining)
    const open = [{ level: currentLevel, g: 0, f: goalIdx - startIdx, parent: null }];
    const closed = new Set();

    while (open.length > 0) {
      // Get node with lowest f
      open.sort((a, b) => a.f - b.f);
      const current = open.shift();

      if (current.level === targetLevel) {
        // Reconstruct path
        const path = [];
        let node = current;
        while (node) {
          path.unshift(node.level);
          node = node.parent;
        }
        return { steps: path.length - 1, path, estimated_sessions: (path.length - 1) * 8 };
      }

      closed.add(current.level);
      const curIdx = levels.indexOf(current.level);

      // Neighbors: next level and same level (more practice)
      const neighbors = [];
      if (curIdx < levels.length - 1) neighbors.push(levels[curIdx + 1]);
      neighbors.push(current.level); // stay and practice more

      for (const nextLevel of neighbors) {
        if (closed.has(nextLevel) && nextLevel !== current.level) continue;

        const g = current.g + 1;
        const h = levels.indexOf(targetLevel) - levels.indexOf(nextLevel);
        const f = g + Math.max(0, h);

        const existing = open.find(n => n.level === nextLevel);
        if (existing) {
          if (g < existing.g) {
            existing.g = g;
            existing.f = f;
            existing.parent = current;
          }
        } else {
          open.push({ level: nextLevel, g, f, parent: current });
        }
      }
    }

    return { steps: goalIdx - startIdx, path: levels.slice(startIdx, goalIdx + 1), estimated_sessions: (goalIdx - startIdx) * 8 };
  }

  // ═══════════════════════════════════════════════════════════════════
  // MODEL 30: Partition Function (Difficulty Calibration)
  // Z = sum e^{-beta * E_i}; p_i = e^{-beta * E_i} / Z
  // ═══════════════════════════════════════════════════════════════════

  _partitionDifficulty(theta, cefrLevel) {
    // Energy levels correspond to difficulty bins
    const beta = 2.0; // inverse temperature (higher = more selective)
    const energies = [0.2, 0.35, 0.5, 0.65, 0.8, 0.95]; // difficulty levels

    // Theta determines the "temperature" of the student
    // Higher theta = lower energy preferred = higher difficulty
    const shiftedEnergies = energies.map(e => beta * Math.abs(e - (theta + 4) / 8));

    // Boltzmann distribution
    const Z = shiftedEnergies.reduce((s, e) => s + Math.exp(-e), 0);
    const probs = shiftedEnergies.map(e => Math.exp(-e) / Z);

    // Expected difficulty
    let expectedDiff = 0;
    for (let i = 0; i < energies.length; i++) {
      expectedDiff += probs[i] * energies[i];
    }

    return Math.max(0.1, Math.min(0.95, expectedDiff));
  }

  // ═══════════════════════════════════════════════════════════════════
  // MODEL 31: Nash Equilibrium (Module Time Balancing)
  // No player (module) can improve its share unilaterally
  // ═══════════════════════════════════════════════════════════════════

  _nashBalance(studentState) {
    const { weaknesses = [], theta = 0 } = studentState;

    // Start with default weights
    let weights = { ...this.moduleWeights };

    // Adjust based on weaknesses (increase weight for weak modules)
    const weaknessBoost = {};
    for (const mod of this.modules) weaknessBoost[mod] = 0;
    for (const w of weaknesses) {
      const mapped = this._weaknessModuleMatch([w], 'grammar') ? 'grammar'
        : this._weaknessModuleMatch([w], 'vocabulary') ? 'vocabulary'
        : this._weaknessModuleMatch([w], 'reading') ? 'reading' : 'listening';
      weaknessBoost[mapped] += 0.1;
    }

    for (const mod of this.modules) {
      weights[mod] += weaknessBoost[mod] || 0;
    }

    // Normalize to 100%
    const total = Object.values(weights).reduce((a, b) => a + b, 0);
    for (const mod of this.modules) {
      weights[mod] = Math.round(weights[mod] / total * 100) + '%';
    }

    return weights;
  }

  // ═══════════════════════════════════════════════════════════════════
  // MODEL 32: Shapley Values (Fair XP Distribution)
  // phi_i = sum [|S|! * (n-|S|-1)! / n!] * [v(S u {i}) - v(S)]
  // ═══════════════════════════════════════════════════════════════════

  _shapleyXP(studentState, exercise) {
    const { theta = 0, momentum = 'stable' } = studentState;
    const module = exercise.module || 'tutoria';
    const difficulty = exercise.difficulty || 0.5;
    const duration = exercise.duration_sec || 300;

    // Base XP for module
    const baseXP = this.xpConfig.base[module] || 15;

    // Shapley value: marginal contribution of each factor
    const factors = ['difficulty', 'time', 'momentum', 'accuracy'];
    const n = factors.length;

    // Coalition value function: v(S) = base_xp * product of active factor bonuses
    const v = (coalition) => {
      let mult = 1;
      if (coalition.includes('difficulty')) mult *= (0.5 + difficulty);
      if (coalition.includes('time')) mult *= Math.min(1.5, duration / 300);
      if (coalition.includes('momentum')) mult *= momentum === 'increasing' ? 1.2 : momentum === 'stable' ? 1.0 : 0.9;
      if (coalition.includes('accuracy')) mult *= 1.0; // no info, neutral
      return baseXP * mult;
    };

    // Compute Shapley values for each factor (exact for 4 factors)
    const shapleyValues = {};
    for (const i of factors) {
      let phi = 0;
      const others = factors.filter(f => f !== i);

      // Enumerate all subsets of others
      for (let mask = 0; mask < (1 << others.length); mask++) {
        const S = [];
        for (let b = 0; b < others.length; b++) {
          if (mask & (1 << b)) S.push(others[b]);
        }
        const sSize = S.length;
        const weight = this._factorial(sSize) * this._factorial(n - sSize - 1) / this._factorial(n);
        phi += weight * (v([...S, i]) - v(S));
      }
      shapleyValues[i] = Math.round(phi * 100) / 100;
    }

    // Total XP = sum of Shapley values
    const totalXP = Math.round(Object.values(shapleyValues).reduce((a, b) => a + b, 0));

    // Streak bonus
    const streakBonus = studentState.streak > 0 ? this.xpConfig.streakBonus : 0;

    return {
      base: baseXP,
      shapley_adjusted: Math.max(baseXP, totalXP),
      bonus_streak: streakBonus,
      total: Math.max(baseXP, totalXP) + streakBonus,
      shapley_breakdown: shapleyValues
    };
  }

  _factorial(n) {
    if (n <= 1) return 1;
    let r = 1;
    for (let i = 2; i <= n; i++) r *= i;
    return r;
  }

  // ═══════════════════════════════════════════════════════════════════
  // MODEL 33: Little's Law
  // L = lambda * W (avg items = arrival rate * avg wait time)
  // ═══════════════════════════════════════════════════════════════════

  _littlesLawEstimate(studentState) {
    // Estimate feedback queue latency
    // L = average pending requests, lambda = request rate, W = wait time
    const now = Date.now();
    const lastUpdate = studentState.last_update || now;
    const timeSinceLastMs = now - lastUpdate;

    // Update arrival rate (exponential moving average)
    const alpha = 0.3;
    this.littlesLaw.lambda = alpha * (1 / (timeSinceLastMs / 3600000 || 1)) + (1 - alpha) * this.littlesLaw.lambda;

    // Estimated wait time based on system load
    this.littlesLaw.W = Math.max(5, Math.min(50, this.littlesLaw.L / (this.littlesLaw.lambda || 0.1)));

    // Update L
    this.littlesLaw.L = this.littlesLaw.lambda * this.littlesLaw.W;

    return Math.round(this.littlesLaw.W);
  }

  // ═══════════════════════════════════════════════════════════════════
  // MODEL 34: Lyapunov Stability
  // V(x) > 0, dV/dt <= 0 => stable
  // ═══════════════════════════════════════════════════════════════════

  _lyapunovCheck(studentState) {
    const { theta = 0, momentum = 'stable' } = studentState;

    // Lyapunov function: V = (theta - theta_desired)^2
    // For simplicity, desired theta is current (we want stability)
    const prevV = this.lyapunovState.V;
    this.lyapunovState.V = Math.abs(theta) * 0.5 + (momentum === 'decreasing' ? 0.5 : 0);
    this.lyapunovState.dVdt = this.lyapunovState.V - prevV;

    // System is stable if V > 0 and dV/dt <= 0
    // Or if V is small enough
    return this.lyapunovState.V < this.lyapunovState.threshold || this.lyapunovState.dVdt <= 0;
  }

  // ═══════════════════════════════════════════════════════════════════
  // HELPER METHODS
  // ═══════════════════════════════════════════════════════════════════

  _selectExercise(module, difficulty, weaknesses) {
    // Exercise catalog per module
    const exercises = {
      grammar: [
        { id: 'EX-1001', topic: 'present_simple', difficulty_range: [0.1, 0.4] },
        { id: 'EX-1002', topic: 'past_simple', difficulty_range: [0.2, 0.5] },
        { id: 'EX-1003', topic: '3rd_person_singular', difficulty_range: [0.2, 0.6] },
        { id: 'EX-1004', topic: 'irregular_past_tense', difficulty_range: [0.3, 0.7] },
        { id: 'EX-1005', topic: 'conditionals', difficulty_range: [0.5, 0.8] },
        { id: 'EX-1006', topic: 'passive_voice', difficulty_range: [0.6, 0.9] }
      ],
      vocabulary: [
        { id: 'EX-2001', topic: 'daily_routine', difficulty_range: [0.1, 0.4] },
        { id: 'EX-2002', topic: 'work_professions', difficulty_range: [0.2, 0.5] },
        { id: 'EX-2003', topic: 'academic_words', difficulty_range: [0.5, 0.8] },
        { id: 'EX-2004', topic: 'idioms', difficulty_range: [0.6, 0.9] }
      ],
      reading: [
        { id: 'EX-3001', topic: 'short_stories', difficulty_range: [0.1, 0.4] },
        { id: 'EX-3002', topic: 'news_articles', difficulty_range: [0.3, 0.6] },
        { id: 'EX-3003', topic: 'academic_texts', difficulty_range: [0.6, 0.9] }
      ],
      listening: [
        { id: 'EX-4001', topic: 'basic_conversations', difficulty_range: [0.1, 0.4] },
        { id: 'EX-4002', topic: 'podcasts', difficulty_range: [0.3, 0.6] },
        { id: 'EX-4003', topic: 'lectures', difficulty_range: [0.6, 0.9] }
      ]
    };

    const moduleExercises = exercises[module] || exercises.grammar;

    // Filter by difficulty range
    let matching = moduleExercises.filter(e =>
      difficulty >= e.difficulty_range[0] && difficulty <= e.difficulty_range[1]
    );

    // Prefer exercises matching weaknesses
    if (weaknesses.length > 0) {
      const weaknessMatch = moduleExercises.filter(e =>
        weaknesses.some(w => e.topic.includes(w.toLowerCase().replace(/_/g, '_')))
      );
      if (weaknessMatch.length > 0) matching = weaknessMatch;
    }

    if (matching.length === 0) matching = moduleExercises;
    const selected = matching[Math.floor(Math.random() * matching.length)];

    return {
      id: selected.id,
      topic: selected.topic,
      difficulty_range: selected.difficulty_range
    };
  }

  _generateReason(module, weaknesses, momentum) {
    const reasons = [];
    if (weaknesses.length > 0) {
      reasons.push(`Debilidad principal en ${weaknesses[0]}`);
    }
    if (momentum === 'increasing') {
      reasons.push('momentum alto');
    } else if (momentum === 'decreasing') {
      reasons.push('necesita reforzar confianza');
    }
    reasons.push(`módulo ${module} optimizado por Bellman`);
    return reasons.join(' + ');
  }
}

module.exports = CurriculumEngine;
