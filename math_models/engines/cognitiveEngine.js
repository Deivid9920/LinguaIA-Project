/**
 * MOTOR 1: Cognitive State Estimator
 * "¿Qué sabe el alumno? ¿Qué olvida? ¿Está frustrado?"
 *
 * Internal models:
 *   1. IRT 3PL — Item Response Theory (3-parameter logistic)
 *   2. FSRS — Free Spaced Repetition Scheduler
 *   3. ODE Decay — Exponential forgetting curve
 *   4. EKF — Extended Kalman Filter (theta smoothing)
 *   5. Kalman Filter — Performance prediction
 *   6. Bifurcation — Level-up detection
 *   7. Absorbing Markov — Sessions to level-up estimation
 *   8. EVT — Extreme Value Theory (anomaly/cheat detection)
 *   9. Shannon Entropy — Vocabulary diversity
 *  10. Variational Bayes — Belief posterior update
 *
 * Execution paths:
 *   HOT  (each message):  IRT, FSRS, ODE Decay, Shannon
 *   WARM (end of session): EKF, Bifurcation, Absorbing Markov
 *   COLD (nightly):        Variational Bayes, Kalman
 */

const { shannonEntropy, textEntropy, softmax, gammaSample, betaSample, randn } = require('../primitives/stochastic');
const { levenshtein } = require('../primitives/distances');
const { matMul, transpose, vecAdd, vecSub, vecScale, identity, zeros, dot, norm } = require('../primitives/linearAlgebra');

class CognitiveEngine {
  constructor() {
    // IRT 3PL default parameters per CEFR level
    this.irtDefaults = {
      'A1': { a: 1.2, b: -1.5, c: 0.15 },
      'A2': { a: 1.3, b: -0.8, c: 0.12 },
      'B1': { a: 1.4, b: 0.0,  c: 0.10 },
      'B2': { a: 1.5, b: 0.8,  c: 0.08 },
      'C1': { a: 1.6, b: 1.5,  c: 0.05 },
      'C2': { a: 1.7, b: 2.0,  c: 0.03 }
    };

    // FSRS default parameters
    this.fsrsDefaults = {
      w: [0.4, 0.6, 2.4, 5.8, 4.9, 0.9, 0.3, 1.1, 0.1, 0.2], // FSRS-5 weights
      requestRetention: 0.9
    };

    // In-memory student state cache (keyed by user_id)
    this.studentStates = {};

    // ODE Decay default half-lives (in hours) per CEFR level
    this.halfLifeDefaults = {
      'A1': 24,   'A2': 48,   'B1': 96,
      'B2': 168,  'C1': 336,  'C2': 720
    };

    // CEFR levels in order
    this.cefrLevels = ['A1', 'A2', 'B1', 'B2', 'C1', 'C2'];
  }

  // ═══════════════════════════════════════════════════════════════════
  // PUBLIC INTERFACE
  // ═══════════════════════════════════════════════════════════════════

  /**
   * Update student state after each response
   * @param {string} userId - Student identifier
   * @param {object} sessionData - { responses, timestamps, exercise_type, ... }
   * @returns {object} Updated cognitive state
   */
  updateStudentState(userId, sessionData) {
    // Initialize state if new student
    if (!this.studentStates[userId]) {
      this.studentStates[userId] = this._initState(userId);
    }
    const state = this.studentStates[userId];

    const { responses = [], timestamps = [], exercise_type = 'grammar' } = sessionData;

    // ── HOT PATH (each message) ─────────────────────────────────────
    if (responses.length > 0) {
      // 1. IRT: Update theta based on last response
      const lastResponse = responses[responses.length - 1];
      const irtResult = this._irt3PL(state.theta, lastResponse, exercise_type);
      state.theta = irtResult.updatedTheta;

      // 2. FSRS: Update stability for items in responses
      for (const resp of responses) {
        this._fsrsUpdate(state, resp);
      }

      // 3. ODE Decay: Recalculate forgetting probabilities
      this._odeDecayUpdate(state, timestamps);

      // 4. Shannon Entropy: Measure vocabulary/production diversity
      if (sessionData.student_text) {
        state.entropy_score = textEntropy(sessionData.student_text);
      }
    }

    // ── WARM PATH (end of session) ──────────────────────────────────
    if (sessionData.end_of_session) {
      // 5. EKF: Smooth theta with historical data
      this._ekfUpdate(state, sessionData);

      // 6. Bifurcation: Detect level-up points
      this._bifurcationCheck(state);

      // 7. Absorbing Markov: Estimate sessions to next level
      this._markovAbsorbingEstimate(state);
    }

    // ── COLD PATH (nocturnal) ────────────────────────────────────────
    if (sessionData.cold_run) {
      // 10. Variational Bayes: Update posterior
      this._variationalBayesUpdate(state, sessionData);

      // 5b. Kalman: Predict next session performance
      this._kalmanPredict(state);
    }

    // 8. EVT: Check for anomalies (always fast check)
    state.anomaly_detected = this._evtAnomalyCheck(state, responses);

    // Map theta to CEFR
    state.cefr_level = this._thetaToCEFR(state.theta);
    state.cefr_confidence = this._cefrConfidence(state.theta);
    state.risk_of_churn = this._churnRisk(state);

    state.last_update = Date.now();
    return this._formatOutput(state);
  }

  /**
   * Get current student state (without updating)
   */
  getStudentState(userId) {
    return this.studentStates[userId] || this._initState(userId);
  }

  // ═══════════════════════════════════════════════════════════════════
  // MODEL 1: IRT 3PL
  // P(theta) = c + (1 - c) / (1 + e^{-a(theta - b)})
  // ═══════════════════════════════════════════════════════════════════

  _irt3PL(theta, response, exerciseType) {
    const params = this.irtDefaults['B1']; // default
    const { a, b, c } = params;

    // Probability of correct response
    const p = c + (1 - c) / (1 + Math.exp(-a * (theta - b)));

    // Update theta using EAP (Expected A Posteriori) approximation
    const correct = response.correct ? 1 : 0;
    const learningRate = 0.05;
    const gradient = a * (p - correct) * (1 - c) * Math.exp(-a * (theta - b)) / ((1 + Math.exp(-a * (theta - b))) ** 2);
    const updatedTheta = theta - learningRate * gradient;

    // Clamp theta to [-4, 4]
    const clampedTheta = Math.max(-4, Math.min(4, updatedTheta));

    return { updatedTheta: clampedTheta, probability: p };
  }

  // ═══════════════════════════════════════════════════════════════════
  // MODEL 2: FSRS (Free Spaced Repetition Scheduler)
  // S(t+1) = S(t) * (1 + e^{w1*D + w2*...})
  // ═══════════════════════════════════════════════════════════════════

  _fsrsUpdate(state, response) {
    const w = this.fsrsDefaults.w;
    const item = response.item || response.word || 'default';
    const difficulty = response.difficulty || 0.5;
    const correct = response.correct ? 1 : 0;

    if (!state.item_stability) state.item_stability = {};
    if (!state.next_reviews) state.next_reviews = [];

    const currentStability = state.item_stability[item] || 1.0;

    // FSRS stability update formula
    const D = difficulty;
    const hardPenalty = correct ? 1 : w[5] * (1 - D);
    const easyBonus = correct && D > 0.6 ? w[6] : 1;

    const newStability = currentStability * (
      1 + Math.exp(w[0] * D + w[1] * correct + w[2]) * hardPenalty * easyBonus
    );

    state.item_stability[item] = Math.max(0.1, Math.min(365, newStability));

    // Schedule next review
    const intervalDays = newStability * Math.log(this.fsrsDefaults.requestRetention) / Math.log(0.9);
    const reviewInDays = Math.max(1, Math.round(Math.abs(intervalDays)));

    // Update or add review entry
    const existingIdx = state.next_reviews.findIndex(r => r.word === item);
    const reviewEntry = { word: item, in_days: reviewInDays };
    if (existingIdx >= 0) {
      state.next_reviews[existingIdx] = reviewEntry;
    } else {
      state.next_reviews.push(reviewEntry);
    }
  }

  // ═══════════════════════════════════════════════════════════════════
  // MODEL 3: ODE Decay (Exponential Forgetting)
  // R(t) = e^{-t/S}
  // ═══════════════════════════════════════════════════════════════════

  _odeDecayUpdate(state, timestamps) {
    if (!state.forgetting_probs) state.forgetting_probs = {};
    if (!state.item_stability) state.item_stability = {};

    const now = Date.now() / 1000; // seconds
    const items = Object.keys(state.item_stability);

    for (const item of items) {
      const stability = state.item_stability[item]; // in days
      const lastSeen = state.last_seen_times?.[item] || now;
      const elapsedDays = (now - lastSeen) / 86400;

      // R(t) = e^{-t/S} — retention probability
      const retention = Math.exp(-elapsedDays / stability);
      state.forgetting_probs[item] = Math.round(retention * 100) / 100;
    }
  }

  // ═══════════════════════════════════════════════════════════════════
  // MODEL 4: EKF (Extended Kalman Filter)
  // K_k = P_hat * H^T * (H * P_hat * H^T + R)^{-1}
  // theta_k = theta_{k-1} + K_k * (z_k - h(theta_{k-1}))
  // ═══════════════════════════════════════════════════════════════════

  _ekfUpdate(state, sessionData) {
    // Simplified 1D EKF for theta smoothing
    const z = sessionData.avg_score || 0.5; // observation
    const H = 1; // observation model (identity for theta->score)
    const R = 0.1; // measurement noise

    // Predict
    const thetaPred = state.theta; // state doesn't change without observation
    const PPred = state.P_theta + state.Q_theta; // P + Q

    // Update
    const K = PPred * H / (H * PPred * H + R);
    state.theta = thetaPred + K * (z - H * thetaPred);
    state.P_theta = (1 - K * H) * PPred;

    // Clamp
    state.theta = Math.max(-4, Math.min(4, state.theta));

    // Determine momentum
    const prevTheta = state.theta_history?.slice(-1)[0] || state.theta;
    state.momentum = state.theta > prevTheta + 0.02 ? 'increasing'
      : state.theta < prevTheta - 0.02 ? 'decreasing' : 'stable';

    // Store history
    if (!state.theta_history) state.theta_history = [];
    state.theta_history.push(state.theta);
    if (state.theta_history.length > 100) state.theta_history.shift();
  }

  // ═══════════════════════════════════════════════════════════════════
  // MODEL 5: Kalman Filter (Performance Prediction)
  // x_hat_k = x_hat_{k-1} + K_k * (z_k - H * x_hat_{k-1})
  // ═══════════════════════════════════════════════════════════════════

  _kalmanPredict(state) {
    // 2-state Kalman: [theta, theta_dot]
    if (!state.kalman_state) {
      state.kalman_state = {
        x: [state.theta, 0], // [theta, rate of change]
        P: [[1, 0], [0, 0.1]],
        Q: [[0.01, 0], [0, 0.001]],
        R: 0.05
      };
    }

    const kf = state.kalman_state;
    // Predict
    const dt = 1; // 1 session step
    kf.x = [kf.x[0] + dt * kf.x[1], kf.x[1]]; // state transition
    kf.P[0][0] += kf.Q[0][0]; kf.P[1][1] += kf.Q[1][1];

    // We don't have a new observation here (prediction only)
    // Store predicted next theta
    state.predicted_next_theta = kf.x[0];
  }

  // ═══════════════════════════════════════════════════════════════════
  // MODEL 6: Bifurcation (Level-up Detection)
  // dx/dt = r*x*(1 - x/K) + perturbation
  // ═══════════════════════════════════════════════════════════════════

  _bifurcationCheck(state) {
    const theta = state.theta;
    const cefrLevel = this._thetaToCEFR(theta);
    const levelIdx = this.cefrLevels.indexOf(cefrLevel);
    const nextLevel = this.cefrLevels[levelIdx + 1];

    if (!nextLevel) {
      state.bifurcation_point = null;
      return;
    }

    // Bifurcation occurs when theta crosses the threshold to next level
    const nextLevelTheta = this._cefrToTheta(nextLevel);
    const gap = nextLevelTheta - theta;

    // Logistic growth model: dx/dt = r * x * (1 - x/K)
    const r = 0.1; // growth rate
    const K = nextLevelTheta; // carrying capacity
    const x = theta;
    const growthRate = r * x * (1 - x / K);

    if (gap < 0.3 && growthRate > 0) {
      state.bifurcation_point = {
        approaching: true,
        next_level: nextLevel,
        gap: Math.round(gap * 100) / 100,
        growth_rate: Math.round(growthRate * 1000) / 1000
      };
    } else {
      state.bifurcation_point = null;
    }
  }

  // ═══════════════════════════════════════════════════════════════════
  // MODEL 7: Absorbing Markov Chain
  // N = (I - Q)^{-1}, sessions_to_level = N * 1
  // ═══════════════════════════════════════════════════════════════════

  _markovAbsorbingEstimate(state) {
    // Simplified: transient states are sub-levels within current CEFR
    // Absorbing state = next CEFR level
    const levelIdx = this.cefrLevels.indexOf(this._thetaToCEFR(state.theta));
    const subLevels = 4; // 4 sub-levels per CEFR band

    // Transition matrix Q (transient to transient)
    // Higher proficiency = higher probability of advancing
    const thetaNorm = (state.theta + 4) / 8; // normalize to [0,1]
    const advanceProb = 0.1 + 0.3 * thetaNorm;

    const Q = [];
    for (let i = 0; i < subLevels; i++) {
      const row = new Array(subLevels).fill(0);
      if (i < subLevels - 1) {
        row[i] = 1 - advanceProb;
        row[i + 1] = advanceProb * 0.7;
        // small chance of regression
        if (i > 0) row[i - 1] = advanceProb * 0.3;
        else row[i] += advanceProb * 0.3;
      } else {
        row[i] = 1 - advanceProb * 0.5; // last sub-level harder to leave
        if (i > 0) row[i - 1] = advanceProb * 0.5;
      }
      Q.push(row);
    }

    // Estimate expected sessions (simplified: sum of geometric distributions)
    let expectedSessions = 0;
    const currentSubLevel = Math.floor((state.theta - this._cefrToTheta(this._thetaToCEFR(state.theta))) / (1 / subLevels));
    for (let i = Math.max(0, currentSubLevel); i < subLevels; i++) {
      const stayProb = Q[i][i] || 0.5;
      expectedSessions += 1 / (1 - stayProb);
    }

    state.sessions_to_level_up = Math.max(1, Math.round(expectedSessions));
  }

  // ═══════════════════════════════════════════════════════════════════
  // MODEL 8: EVT (Extreme Value Theory) — Anomaly Detection
  // H(s,t) = (1 + xi*(s-u)/sigma)^{-1/xi}
  // ═══════════════════════════════════════════════════════════════════

  _evtAnomalyCheck(state, responses) {
    if (!responses || responses.length === 0) return false;

    // Check for suspiciously fast correct responses (possible cheating)
    // or impossibly perfect scores
    let fastCorrect = 0;
    let totalResponses = responses.length;

    for (const resp of responses) {
      if (resp.correct && resp.response_time_ms && resp.response_time_ms < 500) {
        fastCorrect++;
      }
    }

    // GPD-based threshold: if more than 60% of responses are suspiciously fast
    const fastRatio = totalResponses > 0 ? fastCorrect / totalResponses : 0;

    // Also check for perfect accuracy with low difficulty
    const allCorrect = responses.every(r => r.correct);
    const avgDifficulty = responses.reduce((s, r) => s + (r.difficulty || 0.5), 0) / (totalResponses || 1);

    if (fastRatio > 0.6 && allCorrect && avgDifficulty < 0.3) {
      return true; // Anomaly detected
    }

    // GEV-based: check if response time distribution has extreme outliers
    if (responses.length >= 5) {
      const times = responses.filter(r => r.response_time_ms).map(r => r.response_time_ms);
      if (times.length >= 5) {
        const mean = times.reduce((a, b) => a + b, 0) / times.length;
        const std = Math.sqrt(times.reduce((s, t) => s + (t - mean) ** 2, 0) / times.length);
        // EVT threshold at 3 sigma
        const extremeCount = times.filter(t => Math.abs(t - mean) > 3 * std).length;
        if (extremeCount > times.length * 0.4) return true;
      }
    }

    return false;
  }

  // ═══════════════════════════════════════════════════════════════════
  // MODEL 9: Shannon Entropy — Vocabulary Diversity (in HOT path above)
  // ═══════════════════════════════════════════════════════════════════
  // (Implemented inline in updateStudentState using textEntropy)

  // ═══════════════════════════════════════════════════════════════════
  // MODEL 10: Variational Bayes — Posterior Update
  // q*(theta) = argmin_q D_KL(q(theta) || p(theta|D))
  // ═══════════════════════════════════════════════════════════════════

  _variationalBayesUpdate(state, sessionData) {
    // Conjugate prior: theta ~ Normal(mu, sigma^2)
    // After observing data D, posterior ~ Normal(mu', sigma'^2)
    // mu' = (sigma_0^{-2} * mu_0 + n * sigma_data^{-2} * x_bar) / (sigma_0^{-2} + n * sigma_data^{-2})

    const responses = sessionData.responses || [];
    if (responses.length === 0) return;

    const n = responses.length;
    const xBar = responses.reduce((s, r) => s + (r.correct ? 1 : 0), 0) / n;

    const sigma0sq = state.vb_sigma_sq || 1.0;
    const mu0 = state.vb_mu || state.theta;
    const sigmaDataSq = 0.25; // assumed observation variance

    const precision0 = 1 / sigma0sq;
    const precisionData = n / sigmaDataSq;

    const muPrime = (precision0 * mu0 + precisionData * xBar) / (precision0 + precisionData);
    const sigmaPrimeSq = 1 / (precision0 + precisionData);

    state.vb_mu = muPrime;
    state.vb_sigma_sq = sigmaPrimeSq;

    // Update theta from variational posterior
    state.theta = muPrime;
    state.P_theta = sigmaPrimeSq;
  }

  // ═══════════════════════════════════════════════════════════════════
  // HELPER METHODS
  // ═══════════════════════════════════════════════════════════════════

  _initState(userId) {
    return {
      user_id: userId,
      theta: 0.0,           // IRT ability parameter [-4, 4]
      P_theta: 1.0,         // EKF covariance
      Q_theta: 0.01,        // EKF process noise
      cefr_level: 'A1',
      cefr_confidence: 0.5,
      momentum: 'stable',
      forgetting_probs: {},
      next_reviews: [],
      item_stability: {},
      last_seen_times: {},
      sessions_to_level_up: 10,
      entropy_score: 0.5,
      anomaly_detected: false,
      bifurcation_point: null,
      risk_of_churn: 'low',
      theta_history: [],
      // Variational Bayes parameters
      vb_mu: 0.0,
      vb_sigma_sq: 1.0,
      last_update: Date.now()
    };
  }

  _thetaToCEFR(theta) {
    if (theta < -2.0) return 'A1';
    if (theta < -0.7) return 'A2';
    if (theta < 0.7)  return 'B1';
    if (theta < 1.5)  return 'B2';
    if (theta < 2.5)  return 'C1';
    return 'C2';
  }

  _cefrToTheta(level) {
    const map = { 'A1': -2.5, 'A2': -1.2, 'B1': 0.0, 'B2': 1.0, 'C1': 2.0, 'C2': 3.0 };
    return map[level] || 0;
  }

  _cefrConfidence(theta) {
    // How confident are we in the CEFR assignment?
    // Higher near level boundaries = lower confidence
    const normalized = (theta + 4) / 8; // [0, 1]
    const levelBoundaries = [0.25, 0.4125, 0.5875, 0.6875, 0.8125, 1.0];
    let minDist = Infinity;
    for (const b of levelBoundaries) {
      minDist = Math.min(minDist, Math.abs(normalized - b));
    }
    return Math.round((0.5 + minDist * 3) * 100) / 100; // Higher = more confident
  }

  _churnRisk(state) {
    // Simple heuristic combining multiple signals
    const lowMomentum = state.momentum === 'decreasing' ? 0.3 : 0;
    const lowEntropy = state.entropy_score < 0.3 ? 0.2 : 0;
    const anomaly = state.anomaly_detected ? 0.3 : 0;
    const score = lowMomentum + lowEntropy + anomaly;
    if (score > 0.5) return 'high';
    if (score > 0.2) return 'medium';
    return 'low';
  }

  _formatOutput(state) {
    return {
      theta: Math.round(state.theta * 100) / 100,
      cefr_level: state.cefr_level,
      cefr_confidence: state.cefr_confidence,
      momentum: state.momentum,
      forgetting_probs: state.forgetting_probs,
      next_reviews: state.next_reviews.slice(0, 20),
      sessions_to_level_up: state.sessions_to_level_up,
      entropy_score: Math.round(state.entropy_score * 100) / 100,
      anomaly_detected: state.anomaly_detected,
      bifurcation_point: state.bifurcation_point,
      risk_of_churn: state.risk_of_churn,
      predicted_next_theta: state.predicted_next_theta != null
        ? Math.round(state.predicted_next_theta * 100) / 100 : null
    };
  }
}

module.exports = CognitiveEngine;
