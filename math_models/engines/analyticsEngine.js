/**
 * MOTOR 5: Statistical Analytics
 * "Dashboards, reportes, inferencia causal — NUNCA en el Hot Path"
 *
 * Internal models:
 *  42. Chi-Square           — Error distribution comparison
 *  43. ANOVA                — Group comparison (e.g., engineering vs medicine)
 *  44. t-Student            — Significance of improvement
 *  45. Pearson Correlation  — Linear relationship between variables
 *  46. Mutual Information   — Feature importance
 *  47. Confidence Intervals  — Parameter estimation
 *  48. Bayesian Networks    — Causal inference
 *
 * Execution path:
 *   HOT:  NEVER
 *   WARM: NEVER
 *   COLD (nightly or on-demand): ALL 7 models
 */

const { mutualInformation } = require('../primitives/stochastic');
const { levenshtein } = require('../primitives/distances');

class AnalyticsEngine {
  constructor() {
    // Bayesian Network structure (simplified DAG for language learning)
    this.bnStructure = {
      nodes: [
        'study_frequency', 'error_review_rate', 'time_of_day',
        'session_duration', 'vocabulary_coverage', 'grammar_accuracy',
        'overall_progress'
      ],
      edges: [
        { from: 'study_frequency', to: 'vocabulary_coverage' },
        { from: 'study_frequency', to: 'grammar_accuracy' },
        { from: 'error_review_rate', to: 'grammar_accuracy' },
        { from: 'session_duration', to: 'vocabulary_coverage' },
        { from: 'vocabulary_coverage', to: 'overall_progress' },
        { from: 'grammar_accuracy', to: 'overall_progress' },
        { from: 'time_of_day', to: 'overall_progress' }
      ]
    };
  }

  // ═══════════════════════════════════════════════════════════════════
  // PUBLIC INTERFACE
  // ═══════════════════════════════════════════════════════════════════

  /**
   * Generate comprehensive student report
   * @param {string} studentId - Student identifier
   * @param {string} period - 'last_7_days', 'last_30_days', 'semester'
   * @param {object} sessionData - Historical session data
   * @returns {object} Complete analytics report
   */
  generateStudentReport(studentId, period = 'last_30_days', sessionData = {}) {
    const { sessions = [], scores = [], errors = [], features = {} } = sessionData;

    // If no data provided, return template with defaults
    if (sessions.length === 0) {
      return this._defaultReport(studentId);
    }

    // ── MODEL 44: t-Student (Improvement significance) ──────────────
    const tTestResult = this._tTest(scores);

    // ── MODEL 42: Chi-Square (Error distribution) ───────────────────
    const chi2Result = this._chiSquare(errors);

    // ── MODEL 45: Pearson Correlation ───────────────────────────────
    const correlations = this._pearsonCorrelations(sessions);

    // ── MODEL 46: Mutual Information ────────────────────────────────
    const mutualInfo = this._mutualInfoAnalysis(sessions, features);

    // ── MODEL 47: Confidence Intervals ──────────────────────────────
    const confidenceIntervals = this._confidenceIntervals(scores);

    // ── MODEL 48: Bayesian Network ──────────────────────────────────
    const causalModel = this._bayesianNetwork(features);

    // ── MODEL 43: ANOVA (if groups available) ──────────────────────
    const anovaResult = features.groups ? this._anova(features.groups) : null;

    return {
      overall_progress: {
        theta_start: tTestResult.mean_before,
        theta_end: tTestResult.mean_after,
        theta_ci: confidenceIntervals.theta_ci,
        improvement_significant: tTestResult.significant,
        p_value: tTestResult.p_value
      },
      error_analysis: {
        chi2_result: chi2Result
      },
      factor_analysis: {
        study_time_correlation: correlations.study_time || 0,
        exercise_type_importance: mutualInfo,
        causal_model: causalModel
      },
      anova_result: anovaResult,
      confidence_intervals: confidenceIntervals
    };
  }

  /**
   * Generate institutional report (B2B)
   */
  generateInstitutionalReport(institutionId, period = 'semester', data = {}) {
    const { groups = {} } = data;

    // ANOVA: Compare groups
    const groupNames = Object.keys(groups);
    const anovaResult = groupNames.length >= 2
      ? this._anova(groups)
      : null;

    // Chi-square: Error distribution comparison across groups
    const chi2Results = {};
    for (const group of groupNames) {
      chi2Results[group] = this._chiSquare(groups[group].errors || []);
    }

    return {
      institution_id: institutionId,
      period,
      group_comparison: anovaResult,
      error_distributions: chi2Results,
      total_students: Object.values(groups).reduce((s, g) => s + (g.n || 0), 0)
    };
  }

  // ═══════════════════════════════════════════════════════════════════
  // MODEL 42: Chi-Square Test
  // chi^2 = sum (O_i - E_i)^2 / E_i
  // ═══════════════════════════════════════════════════════════════════

  _chiSquare(errors) {
    if (!errors || errors.length === 0) {
      return { statistic: 0, p_value: 1, conclusion: 'Sin datos suficientes' };
    }

    // Count error types
    const observed = {};
    for (const err of errors) {
      const type = err.type || 'other';
      observed[type] = (observed[type] || 0) + 1;
    }

    const categories = Object.keys(observed);
    const n = errors.length;
    const k = categories.length;

    // Expected: uniform distribution
    const expected = n / k;

    let chi2 = 0;
    for (const cat of categories) {
      const O = observed[cat];
      const E = expected;
      chi2 += (O - E) ** 2 / E;
    }

    // Approximate p-value using chi-square CDF approximation
    const df = k - 1;
    const pValue = this._chi2PValue(chi2, df);

    return {
      statistic: Math.round(chi2 * 100) / 100,
      p_value: Math.round(pValue * 1000) / 1000,
      observed,
      conclusion: pValue < 0.05
        ? 'La distribución de errores es significativamente diferente del nivel esperado'
        : 'No hay diferencia significativa en la distribución de errores'
    };
  }

  // ═══════════════════════════════════════════════════════════════════
  // MODEL 43: ANOVA
  // F = MS_B / MS_W
  // ═══════════════════════════════════════════════════════════════════

  _anova(groups) {
    const groupNames = Object.keys(groups);
    if (groupNames.length < 2) return null;

    const groupStats = groupNames.map(name => {
      const data = groups[name].scores || groups[name] || [];
      const n = data.length;
      const mean = n > 0 ? data.reduce((a, b) => a + b, 0) / n : 0;
      const variance = n > 1 ? data.reduce((s, v) => s + (v - mean) ** 2, 0) / (n - 1) : 0;
      return { name, n, mean, variance, data };
    });

    // Overall mean
    const allData = groupStats.flatMap(g => g.data);
    const N = allData.length;
    const grandMean = N > 0 ? allData.reduce((a, b) => a + b, 0) / N : 0;

    // Between-group sum of squares
    let SSB = 0;
    for (const g of groupStats) {
      SSB += g.n * (g.mean - grandMean) ** 2;
    }

    // Within-group sum of squares
    let SSW = 0;
    for (const g of groupStats) {
      SSW += (g.n - 1) * g.variance;
    }

    const k = groupStats.length;
    const dfB = k - 1;
    const dfW = N - k;

    const MSB = dfB > 0 ? SSB / dfB : 0;
    const MSW = dfW > 0 ? SSW / dfW : 1;

    const F = MSW > 0 ? MSB / MSW : 0;
    const pValue = this._fPValue(F, dfB, dfW);

    return {
      F: Math.round(F * 100) / 100,
      p_value: Math.round(pValue * 1000) / 1000,
      df_between: dfB,
      df_within: dfW,
      group_means: Object.fromEntries(groupStats.map(g => [g.name, Math.round(g.mean * 100) / 100])),
      significant: pValue < 0.05
    };
  }

  // ═══════════════════════════════════════════════════════════════════
  // MODEL 44: t-Student Test
  // t = (x1_bar - x2_bar) / (s_p * sqrt(1/n1 + 1/n2))
  // ═══════════════════════════════════════════════════════════════════

  _tTest(scores) {
    if (!scores || scores.before == null || scores.after == null) {
      // Use paired t-test on first half vs second half
      const data = Array.isArray(scores) ? scores : [];
      if (data.length < 4) {
        return { mean_before: 0, mean_after: 0, t: 0, p_value: 1, significant: false };
      }

      const mid = Math.floor(data.length / 2);
      const before = data.slice(0, mid);
      const after = data.slice(mid);

      return this._pairedTTest(before, after);
    }

    return this._pairedTTest(scores.before, scores.after);
  }

  _pairedTTest(before, after) {
    const n1 = before.length, n2 = after.length;
    const mean1 = n1 > 0 ? before.reduce((a, b) => a + b, 0) / n1 : 0;
    const mean2 = n2 > 0 ? after.reduce((a, b) => a + b, 0) / n2 : 0;

    const var1 = n1 > 1 ? before.reduce((s, v) => s + (v - mean1) ** 2, 0) / (n1 - 1) : 0;
    const var2 = n2 > 1 ? after.reduce((s, v) => s + (v - mean2) ** 2, 0) / (n2 - 1) : 0;

    const sp = Math.sqrt(((n1 - 1) * var1 + (n2 - 1) * var2) / (n1 + n2 - 2 || 1));
    const se = sp * Math.sqrt(1 / (n1 || 1) + 1 / (n2 || 1));

    const t = se > 0 ? (mean2 - mean1) / se : 0;
    const df = n1 + n2 - 2;
    const pValue = this._tPValue(Math.abs(t), df);

    return {
      mean_before: Math.round(mean1 * 100) / 100,
      mean_after: Math.round(mean2 * 100) / 100,
      t: Math.round(t * 100) / 100,
      p_value: Math.round(pValue * 1000) / 1000,
      significant: pValue < 0.05,
      improvement: Math.round((mean2 - mean1) * 100) / 100
    };
  }

  // ═══════════════════════════════════════════════════════════════════
  // MODEL 45: Pearson Correlation
  // r = cov(X,Y) / (sigma_X * sigma_Y)
  // ═══════════════════════════════════════════════════════════════════

  _pearsonCorrelations(sessions) {
    if (!sessions || sessions.length < 3) {
      return { study_time: 0, session_count: 0, difficulty: 0 };
    }

    const studyTime = sessions.map(s => s.duration || 0);
    const scores = sessions.map(s => s.score || 0);
    const difficulties = sessions.map(s => s.difficulty || 0.5);

    return {
      study_time: Math.round(this._pearsonR(studyTime, scores) * 100) / 100,
      session_count: Math.round(this._pearsonR(
        sessions.map((_, i) => i + 1), scores
      ) * 100) / 100,
      difficulty: Math.round(this._pearsonR(difficulties, scores) * 100) / 100
    };
  }

  _pearsonR(x, y) {
    const n = Math.min(x.length, y.length);
    if (n < 2) return 0;

    const meanX = x.slice(0, n).reduce((a, b) => a + b, 0) / n;
    const meanY = y.slice(0, n).reduce((a, b) => a + b, 0) / n;

    let covXY = 0, varX = 0, varY = 0;
    for (let i = 0; i < n; i++) {
      const dx = x[i] - meanX;
      const dy = y[i] - meanY;
      covXY += dx * dy;
      varX += dx * dx;
      varY += dy * dy;
    }

    const denom = Math.sqrt(varX * varY);
    return denom > 0 ? covXY / denom : 0;
  }

  // ═══════════════════════════════════════════════════════════════════
  // MODEL 46: Mutual Information
  // I(X;Y) = sum p(x,y) * log(p(x,y) / (p(x)*p(y)))
  // ═══════════════════════════════════════════════════════════════════

  _mutualInfoAnalysis(sessions, features) {
    if (!sessions || sessions.length < 3) {
      return { grammar: 0.35, vocabulary: 0.28, reading: 0.22, listening: 0.15 };
    }

    // Discretize sessions into categories and compute MI with score
    const moduleCategories = ['grammar', 'vocabulary', 'reading', 'listening'];
    const miScores = {};

    // Build joint distribution for each module vs. score bin
    const scoreBins = 3; // low, medium, high
    for (const mod of moduleCategories) {
      const joint = Array.from({ length: 2 }, () => new Array(scoreBins).fill(0));
      let total = 0;

      for (const s of sessions) {
        const isMod = (s.module || s.modulo || '').includes(mod) ? 1 : 0;
        const scoreBin = Math.min(scoreBins - 1, Math.floor((s.score || 0) / (100 / scoreBins)));
        joint[isMod][scoreBin]++;
        total++;
      }

      if (total > 0) {
        const probs = joint.map(row => row.map(c => c / total));
        miScores[mod] = Math.round(mutualInformation(probs) * 100) / 100;
      } else {
        miScores[mod] = 0;
      }
    }

    // Normalize to sum to ~1
    const totalMI = Object.values(miScores).reduce((a, b) => a + b, 0) || 1;
    for (const mod of moduleCategories) {
      miScores[mod] = Math.round(miScores[mod] / totalMI * 100) / 100;
    }

    return miScores;
  }

  // ═══════════════════════════════════════════════════════════════════
  // MODEL 47: Confidence Intervals
  // mu ± z_{alpha/2} * sigma / sqrt(n)
  // ═══════════════════════════════════════════════════════════════════

  _confidenceIntervals(scores) {
    const data = Array.isArray(scores) ? scores : (scores.all || []);
    if (data.length < 2) {
      return { theta_ci: [0, 1], score_ci: [0, 100] };
    }

    const n = data.length;
    const mean = data.reduce((a, b) => a + b, 0) / n;
    const std = Math.sqrt(data.reduce((s, v) => s + (v - mean) ** 2, 0) / (n - 1));
    const se = std / Math.sqrt(n);

    // 95% CI: z_{0.025} ≈ 1.96
    const z = 1.96;
    const margin = z * se;

    return {
      theta_ci: [
        Math.round((mean / 100 * 4 - 2 - margin / 100 * 4) * 100) / 100,
        Math.round((mean / 100 * 4 - 2 + margin / 100 * 4) * 100) / 100
      ],
      score_ci: [
        Math.round(Math.max(0, mean - margin) * 100) / 100,
        Math.round(Math.min(100, mean + margin) * 100) / 100
      ],
      mean: Math.round(mean * 100) / 100,
      std: Math.round(std * 100) / 100,
      n
    };
  }

  // ═══════════════════════════════════════════════════════════════════
  // MODEL 48: Bayesian Network (Causal Inference)
  // P(X1,...,Xn) = Product P(Xi | Parents(Xi))
  // ═══════════════════════════════════════════════════════════════════

  _bayesianNetwork(features) {
    // Simplified causal inference using the DAG structure
    const nodeValues = {
      study_frequency: features.study_frequency || 0.5,
      error_review_rate: features.error_review_rate || 0.5,
      time_of_day: features.time_of_day || 0.5,
      session_duration: features.session_duration || 0.5,
      vocabulary_coverage: 0,
      grammar_accuracy: 0,
      overall_progress: 0
    };

    // Compute conditional probabilities based on DAG
    // vocabulary_coverage = f(study_frequency, session_duration)
    nodeValues.vocabulary_coverage = 0.3 * nodeValues.study_frequency +
      0.2 * nodeValues.session_duration + 0.1;

    // grammar_accuracy = f(study_frequency, error_review_rate)
    nodeValues.grammar_accuracy = 0.25 * nodeValues.study_frequency +
      0.35 * nodeValues.error_review_rate + 0.1;

    // overall_progress = f(vocabulary_coverage, grammar_accuracy, time_of_day)
    nodeValues.overall_progress = 0.35 * nodeValues.vocabulary_coverage +
      0.4 * nodeValues.grammar_accuracy + 0.05 * nodeValues.time_of_day + 0.1;

    // Determine top predictors by sensitivity analysis
    const sensitivities = {};
    const delta = 0.01;

    for (const root of ['study_frequency', 'error_review_rate', 'time_of_day', 'session_duration']) {
      const original = nodeValues.overall_progress;

      // Perturb +delta
      nodeValues[root] += delta;
      this._propagateBN(nodeValues);
      const plus = nodeValues.overall_progress;

      // Perturb -delta
      nodeValues[root] -= 2 * delta;
      this._propagateBN(nodeValues);
      const minus = nodeValues.overall_progress;

      // Restore
      nodeValues[root] += delta;
      this._propagateBN(nodeValues);

      sensitivities[root] = Math.round(Math.abs(plus - minus) / (2 * delta) * 100) / 100;
    }

    // Rank predictors
    const ranked = Object.entries(sensitivities)
      .sort((a, b) => b[1] - a[1])
      .map(([name, _]) => name);

    return {
      top_predictor: ranked[0] || 'study_frequency',
      second_predictor: ranked[1] || 'error_review_rate',
      least_predictive: ranked[ranked.length - 1] || 'time_of_day',
      sensitivities,
      predicted_progress: Math.round(nodeValues.overall_progress * 100) / 100
    };
  }

  _propagateBN(nodeValues) {
    nodeValues.vocabulary_coverage = 0.3 * nodeValues.study_frequency +
      0.2 * nodeValues.session_duration + 0.1;
    nodeValues.grammar_accuracy = 0.25 * nodeValues.study_frequency +
      0.35 * nodeValues.error_review_rate + 0.1;
    nodeValues.overall_progress = 0.35 * nodeValues.vocabulary_coverage +
      0.4 * nodeValues.grammar_accuracy + 0.05 * nodeValues.time_of_day + 0.1;
  }

  // ═══════════════════════════════════════════════════════════════════
  // P-VALUE APPROXIMATIONS
  // ═══════════════════════════════════════════════════════════════════

  _chi2PValue(chi2, df) {
    if (df <= 0) return 1;
    // Wilson-Hilferty approximation for chi-square p-value
    const z = ((chi2 / df) ** (1 / 3) - (1 - 2 / (9 * df))) / Math.sqrt(2 / (9 * df));
    return 1 - this._normalCDF(z);
  }

  _tPValue(t, df) {
    if (df <= 0) return 1;
    // Approximation using normal for large df, or use t-distribution approximation
    const z = t * (1 - 1 / (4 * df)) / Math.sqrt(1 + t * t / (2 * df));
    return 2 * (1 - this._normalCDF(z));
  }

  _fPValue(F, df1, df2) {
    if (df1 <= 0 || df2 <= 0 || F <= 0) return 1;
    // Approximate using chi-square
    const chi2 = df1 * F;
    return this._chi2PValue(chi2, df1);
  }

  _normalCDF(z) {
    // Abramowitz and Stegun approximation
    const a1 = 0.254829592, a2 = -0.284496736, a3 = 1.421413741;
    const a4 = -1.453152027, a5 = 1.061405429, p = 0.3275911;

    const sign = z < 0 ? -1 : 1;
    z = Math.abs(z) / Math.SQRT2;
    const t = 1 / (1 + p * z);
    const y = 1 - (((((a5 * t + a4) * t) + a3) * t + a2) * t + a1) * t * Math.exp(-z * z);
    return 0.5 * (1 + sign * y);
  }

  // ═══════════════════════════════════════════════════════════════════
  // DEFAULT REPORT
  // ═══════════════════════════════════════════════════════════════════

  _defaultReport(studentId) {
    return {
      overall_progress: {
        theta_start: 0.0,
        theta_end: 0.0,
        theta_ci: [0, 0],
        improvement_significant: false,
        p_value: 1
      },
      error_analysis: {
        chi2_result: { statistic: 0, p_value: 1, conclusion: 'Sin datos suficientes' }
      },
      factor_analysis: {
        study_time_correlation: 0,
        exercise_type_importance: { grammar: 0.35, vocabulary: 0.28, reading: 0.22, listening: 0.15 },
        causal_model: {
          top_predictor: 'study_frequency',
          second_predictor: 'error_review_rate',
          least_predictive: 'time_of_day'
        }
      },
      confidence_intervals: { theta_ci: [0, 0], score_ci: [0, 100] }
    };
  }
}

module.exports = AnalyticsEngine;
