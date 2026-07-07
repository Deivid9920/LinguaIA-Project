/**
 * MOTOR 4: Linguistic Processing
 * "¿Está bien escrito? ¿Está bien pronunciado?"
 *
 * Internal models:
 *  35. CFG Parser          — Context-Free Grammar rule definitions
 *  36. CYK Algorithm       — Parsing and error detection
 *  37. FOL Logic           — Semantic coherence validation
 *  38. Unification (FOL)   — Pattern matching for error rules
 *  39. DTW                 — Phonetic alignment for pronunciation
 *  40. Levenshtein         — Orthographic edit distance
 *  41. RBF Function        — Pronunciation acceptance radius
 *
 * Execution paths:
 *   HOT  (each message): Levenshtein, FOL, Unification
 *   WARM (end session):  CFG/CYK (full session corpus), DTW
 *   COLD (nightly):       N/A (always online)
 */

const { levenshtein, levenshteinNormalized, dtw, rbf, euclidean } = require('../primitives/distances');

class LinguisticEngine {
  constructor() {
    // ── MODEL 35: CFG Grammar Rules ────────────────────────────────
    // Simplified English CFG in CNF (Chomsky Normal Form)
    this.cfgRules = {
      // Non-terminal → two non-terminals
      'S':  [['NP', 'VP']],
      'NP': [['DET', 'N'], ['PRP', 'NN'], ['DET', 'ADJ_N'], ['NP', 'PP']],
      'VP': [['VB', 'NP'], ['AUX', 'VP_INF'], ['VB', 'PP'], ['VB', 'ADJ']],
      'PP': [['PREP', 'NP']],
      'ADJ_N': [['ADJ', 'N']],
      'VP_INF': [['VB', 'NP']],

      // Non-terminal → terminal
      'DET':  ['the', 'a', 'an', 'this', 'that', 'these', 'those', 'my', 'your', 'his', 'her', 'its', 'our', 'their'],
      'PRP':  ['i', 'you', 'he', 'she', 'it', 'we', 'they', 'me', 'him', 'us', 'them'],
      'N':    ['cat', 'dog', 'book', 'car', 'house', 'man', 'woman', 'child', 'day', 'water', 'food', 'pizza', 'school', 'work', 'time', 'life', 'world', 'people', 'student', 'teacher', 'city', 'country', 'money', 'problem', 'family', 'friend', 'game', 'music', 'movie', 'job', 'love', 'hand', 'place', 'point', 'fact'],
      'VB':   ['like', 'love', 'hate', 'want', 'need', 'have', 'eat', 'drink', 'go', 'come', 'see', 'know', 'think', 'feel', 'make', 'take', 'give', 'tell', 'say', 'find', 'get', 'put', 'use', 'try', 'ask', 'open', 'play', 'run', 'read', 'write', 'walk', 'talk', 'work', 'study', 'learn', 'buy', 'sell', 'cook', 'drive', 'sing', 'dance', 'help', 'watch', 'listen', 'speak', 'teach', 'show', 'move', 'live', 'stand', 'start', 'stop', 'like', 'enjoy', 'prefer', 'believe', 'remember', 'forget', 'understand', 'rise'],
      'AUX':  ['do', 'does', 'did', 'will', 'would', 'can', 'could', 'should', 'may', 'might', 'must', 'is', 'am', 'are', 'was', 'were', 'has', 'have', 'had'],
      'ADJ':  ['good', 'bad', 'big', 'small', 'old', 'new', 'young', 'long', 'short', 'high', 'low', 'fast', 'slow', 'hard', 'easy', 'happy', 'sad', 'beautiful', 'important', 'different', 'interesting', 'hot', 'cold', 'warm', 'cool', 'nice', 'great', 'little', 'right', 'left', 'own', 'other', 'same', 'sure', 'true', 'full', 'special', 'best', 'better', 'last', 'next', 'first'],
      'PREP': ['in', 'on', 'at', 'to', 'from', 'with', 'by', 'for', 'of', 'about', 'into', 'through', 'during', 'before', 'after', 'above', 'below', 'between', 'under', 'over', 'up', 'down', 'out', 'off'],
      'NN':   ['morning', 'evening', 'night', 'afternoon', 'home', 'school', 'work', 'office', 'garden', 'kitchen', 'room', 'table', 'door', 'window', 'car', 'bus', 'train', 'plane', 'water', 'tea', 'coffee', 'milk', 'bread', 'rice', 'chicken', 'fish', 'fruit', 'cake', 'salad', 'soup']
    };

    // ── FOL Error Rules (MODEL 37) ─────────────────────────────────
    this.folRules = [
      {
        name: 'subject_verb_agreement',
        pattern: { subject_type: '3rd_singular', verb_form: 'base' },
        correction: 'verb_s_es',
        severity: 'medium',
        explanation: '3rd person singular: He/She/It + verb+s/es',
        rule_ref: '3rd person singular: She/He/It + verb+s/es'
      },
      {
        name: 'article_missing',
        pattern: { before: 'noun', has_article: false },
        correction: 'add_article',
        severity: 'low',
        explanation: 'Los sustantivos contables en singular necesitan artículo',
        rule_ref: 'Countable singular nouns need an article'
      },
      {
        name: 'wrong_preposition',
        pattern: { preposition: '*', expected: 'specific' },
        correction: 'replace_preposition',
        severity: 'low',
        explanation: 'Preposición incorrecta en este contexto',
        rule_ref: 'Preposition usage depends on the following noun/phrase'
      }
    ];

    // IPA phoneme mappings for pronunciation analysis
    this.phonemeMap = {
      'she': '/ʃi/', 'he': '/hi/', 'it': '/ɪt/', 'the': '/ðə/',
      'a': '/ə/', 'an': '/æn/', 'is': '/ɪz/', 'am': '/æm/',
      'are': '/ɑr/', 'was': '/wɒz/', 'were': '/wɜr/',
      'has': '/hæz/', 'have': '/hæv/', 'had': '/hæd/',
      'does': '/dʌz/', 'do': '/du/', 'don\'t': '/doʊnt/', 'doesn\'t': '/dʌznt/',
      'like': '/laɪk/', 'love': '/lʌv/', 'want': '/wɒnt/',
      'go': '/ɡoʊ/', 'come': '/kʌm/', 'see': '/si/',
      'know': '/noʊ/', 'think': '/θɪŋk/', 'good': '/ɡʊd/',
      'bad': '/bæd/', 'big': '/bɪɡ/', 'small': '/smɔl/',
      'pizza': '/ˈpiːtsə/', 'school': '/skuːl/', 'house': '/haʊs/'
    };
  }

  // ═══════════════════════════════════════════════════════════════════
  // PUBLIC INTERFACE
  // ═══════════════════════════════════════════════════════════════════

  /**
   * Analyze student input against reference
   * @param {string} studentInput - What the student wrote/said
   * @param {string} reference - Expected correct form
   * @param {string} analysisType - 'grammar' or 'pronunciation'
   * @returns {object} Analysis results with errors, scores, etc.
   */
  analyze(studentInput, reference = '', analysisType = 'grammar') {
    if (analysisType === 'pronunciation') {
      return this._analyzePronunciation(studentInput, reference);
    }
    return this._analyzeGrammar(studentInput, reference);
  }

  // ═══════════════════════════════════════════════════════════════════
  // GRAMMAR ANALYSIS (HOT + WARM paths)
  // ═══════════════════════════════════════════════════════════════════

  _analyzeGrammar(studentInput, reference) {
    const errors = [];

    // ── MODEL 40: Levenshtein (HOT) ────────────────────────────────
    const editDist = levenshtein(studentInput.toLowerCase(), reference.toLowerCase());
    const editSimilarity = 1 - levenshteinNormalized(studentInput, reference);

    // ── MODEL 38: Unification (HOT) ────────────────────────────────
    // Match student input against error patterns
    const unifiedErrors = this._unificationMatch(studentInput, reference);

    // ── MODEL 37: FOL Validation (HOT) ─────────────────────────────
    const folResult = this._folValidate(studentInput);

    // ── MODEL 36: CYK Parse (WARM — simplified for HOT) ────────────
    const parseResult = this._cykParse(studentInput);

    // Combine detected errors
    if (unifiedErrors.length > 0) {
      errors.push(...unifiedErrors);
    } else if (editDist > 0 && reference) {
      // Generic edit-distance based error detection
      const diffs = this._findDifferences(studentInput, reference);
      errors.push(...diffs);
    }

    // Add CYK parse errors if any
    if (parseResult.hasErrors) {
      for (const pe of parseResult.errors) {
        if (!errors.some(e => e.type === pe.type)) {
          errors.push(pe);
        }
      }
    }

    return {
      grammar_errors: errors,
      fol_validation: folResult,
      edit_distance: editDist,
      edit_similarity: Math.round(editSimilarity * 100) / 100,
      pronunciation_score: null,
      parse_tree: parseResult.tree || null
    };
  }

  // ═══════════════════════════════════════════════════════════════════
  // PRONUNCIATION ANALYSIS
  // ═══════════════════════════════════════════════════════════════════

  _analyzePronunciation(studentIPA, referenceIPA) {
    // ── MODEL 39: DTW (Phoneme Alignment) ──────────────────────────
    const studentPhonemes = this._ipaToPhonemeArray(studentIPA);
    const refPhonemes = this._ipaToPhonemeArray(referenceIPA);

    const dtwScore = dtw(studentPhonemes, refPhonemes, (a, b) => a === b ? 0 : 1);
    const maxScore = Math.max(studentPhonemes.length, refPhonemes.length);
    const normalizedDTW = maxScore > 0 ? 1 - dtwScore / maxScore : 0;

    // ── MODEL 41: RBF (Pronunciation Acceptance) ───────────────────
    // φ(r) = e^{-(epsilon * r)^2}
    const epsilon = 1.5; // tolerance for accent variations
    const pronunciationScore = Math.round(rbf(1 - normalizedDTW, epsilon) * 100);

    // Find mispronounced phonemes
    const mispronounced = [];
    const minLen = Math.min(studentPhonemes.length, refPhonemes.length);
    for (let i = 0; i < minLen; i++) {
      if (studentPhonemes[i] !== refPhonemes[i]) {
        mispronounced.push(refPhonemes[i]);
      }
    }

    return {
      grammar_errors: [],
      fol_validation: { is_coherent: true, semantic_errors: [] },
      edit_distance: null,
      pronunciation_score: pronunciationScore,
      dtw_score: Math.round(normalizedDTW * 100),
      mispronounced_phonemes: mispronounced,
      rbf_acceptance: Math.round(rbf(1 - normalizedDTW, epsilon) * 100) / 100
    };
  }

  // ═══════════════════════════════════════════════════════════════════
  // MODEL 35+36: CFG Parser + CYK Algorithm
  // ═══════════════════════════════════════════════════════════════════

  _cykParse(sentence) {
    const words = sentence.toLowerCase().replace(/[.,!?;:]/g, '').split(/\s+/);
    const n = words.length;

    if (n === 0) return { hasErrors: false, errors: [], tree: null };

    // CYK table: T[i][j] = set of non-terminals that can generate words[i..j]
    const T = Array.from({ length: n }, () =>
      Array.from({ length: n }, () => new Set())
    );

    // Fill diagonal (single words)
    for (let i = 0; i < n; i++) {
      for (const [nt, terminals] of Object.entries(this.cfgRules)) {
        if (Array.isArray(terminals) && terminals.every(t => typeof t === 'string')) {
          if (terminals.includes(words[i])) {
            T[i][i].add(nt);
          }
        }
      }
    }

    // Fill table bottom-up
    for (let len = 2; len <= n; len++) {
      for (let i = 0; i <= n - len; i++) {
        const j = i + len - 1;
        for (let k = i; k < j; k++) {
          for (const [nt, productions] of Object.entries(this.cfgRules)) {
            if (!Array.isArray(productions)) continue;
            for (const prod of productions) {
              if (Array.isArray(prod) && prod.length === 2) {
                const [B, C] = prod;
                if (T[i][k].has(B) && T[k + 1][j].has(C)) {
                  T[i][j].add(nt);
                }
              }
            }
          }
        }
      }
    }

    // Check if sentence is grammatically valid
    const isValid = T[0][n - 1].has('S');

    // Detect errors: find words not in any terminal rule
    const errors = [];
    for (let i = 0; i < n; i++) {
      if (T[i][i].size === 0) {
        errors.push({
          type: 'unknown_word',
          position: [i, i],
          student: words[i],
          correction: null,
          severity: 'low',
          explanation: `Palabra "${words[i]}" no reconocida en la gramática`
        });
      }
    }

    // Subject-verb agreement check
    const agreementErrors = this._checkAgreement(words);
    errors.push(...agreementErrors);

    // Build simplified parse tree
    let tree = null;
    if (isValid) {
      tree = '(S ...)'; // Simplified representation
    }

    return { hasErrors: errors.length > 0 || !isValid, errors, tree, isValid };
  }

  _checkAgreement(words) {
    const errors = [];
    const thirdPersonPronouns = ['he', 'she', 'it'];
    const baseFormVerbs = this.cfgRules['VB'] || [];
    const auxDoForms = ['do', 'don\'t'];

    for (let i = 0; i < words.length - 1; i++) {
      // Check: 3rd person pronoun + base form verb (e.g., "she don't")
      if (thirdPersonPronouns.includes(words[i])) {
        if (auxDoForms.includes(words[i + 1])) {
          errors.push({
            type: 'subject_verb_agreement',
            position: [i, i + 1],
            student: `${words[i]} ${words[i + 1]}`,
            correction: `${words[i]} ${words[i + 1] === 'do' ? 'does' : "doesn't"}`,
            severity: 'medium',
            rule_reference: this.folRules[0].rule_ref,
            cyk_tree: `(S (NP (PRP ${words[i]})) (VP (AUX ${words[i + 1]}) ...))`,
            explanation: this.folRules[0].explanation
          });
        }
      }
    }
    return errors;
  }

  // ═══════════════════════════════════════════════════════════════════
  // MODEL 37: FOL (First-Order Logic) Validation
  // forall x exists y P(x,y) -> Q(y)
  // ═══════════════════════════════════════════════════════════════════

  _folValidate(sentence) {
    const words = sentence.toLowerCase().split(/\s+/);

    // Semantic coherence checks
    const semanticErrors = [];

    // Check 1: Double negation
    const negations = words.filter(w => ['not', "n't", 'no', 'never', 'neither', 'nor'].some(n => w.includes(n)));
    if (negations.length >= 2) {
      semanticErrors.push({
        type: 'double_negation',
        description: 'Posible doble negación detectada'
      });
    }

    // Check 2: Subject presence (simplified)
    const hasSubject = words.some(w =>
      this.cfgRules['PRP'].includes(w) ||
      this.cfgRules['DET'].includes(w) ||
      ['i', 'you', 'we', 'they', 'he', 'she', 'it'].includes(w)
    );
    if (!hasSubject && words.length > 3) {
      semanticErrors.push({
        type: 'missing_subject',
        description: 'Oración posiblemente sin sujeto'
      });
    }

    return {
      is_coherent: semanticErrors.length === 0,
      semantic_errors: semanticErrors
    };
  }

  // ═══════════════════════════════════════════════════════════════════
  // MODEL 38: Unification (FOL Pattern Matching)
  // theta = mgu(t1, t2) — Most General Unifier
  // ═══════════════════════════════════════════════════════════════════

  _unificationMatch(studentInput, reference) {
    const errors = [];
    const studentWords = studentInput.toLowerCase().replace(/[.,!?;:]/g, '').split(/\s+/);
    const refWords = reference.toLowerCase().replace(/[.,!?;:]/g, '').split(/\s+/);

    // Try to unify each FOL rule against the student input
    for (const rule of this.folRules) {
      if (rule.name === 'subject_verb_agreement') {
        const match = this._unifySVAAgreement(studentWords, refWords, rule);
        if (match) errors.push(match);
      }
    }

    return errors;
  }

  _unifySVAAgreement(studentWords, refWords, rule) {
    const thirdPersonPronouns = ['he', 'she', 'it'];
    const baseVerbsNeedingS = this.cfgRules['VB'] || [];

    for (let i = 0; i < studentWords.length - 1; i++) {
      if (thirdPersonPronouns.includes(studentWords[i])) {
        const nextWord = studentWords[i + 1];
        // Check if the verb is in base form when it should have -s/-es
        if (baseVerbsNeedingS.includes(nextWord) && !nextWord.endsWith('s')) {
          const correction = nextWord + (nextWord.endsWith('o') || nextWord.endsWith('ch') || nextWord.endsWith('sh') || nextWord.endsWith('x') || nextWord.endsWith('z') ? 'es' : 's');

          // Verify against reference if available
          if (refWords.length > i + 1) {
            const refCorrection = refWords[i + 1];
            if (refCorrection !== correction && refCorrection.endsWith('s')) {
              // Use reference correction instead
            }
          }

          return {
            type: 'subject_verb_agreement',
            position: [i, i + 1],
            student: nextWord,
            correction: refWords[i + 1] || correction,
            rule_reference: rule.rule_ref,
            severity: rule.severity,
            explanation: rule.explanation,
            cyk_tree: `(S (NP (PRP ${studentWords[i]})) (VP (VBP ${nextWord}) ...))`
          };
        }
      }
    }
    return null;
  }

  // ═══════════════════════════════════════════════════════════════════
  // HELPER METHODS
  // ═══════════════════════════════════════════════════════════════════

  _findDifferences(studentInput, reference) {
    const errors = [];
    const sWords = studentInput.split(/\s+/);
    const rWords = reference.split(/\s+/);
    const maxLen = Math.max(sWords.length, rWords.length);

    for (let i = 0; i < maxLen; i++) {
      if (i < sWords.length && i < rWords.length && sWords[i] !== rWords[i]) {
        const dist = levenshtein(sWords[i].toLowerCase(), rWords[i].toLowerCase());
        if (dist <= 2 && dist > 0) {
          errors.push({
            type: 'spelling',
            position: [i, i],
            student: sWords[i],
            correction: rWords[i],
            severity: 'low',
            explanation: `Posible error ortográfico: "${sWords[i]}" → "${rWords[i]}"`
          });
        } else {
          errors.push({
            type: 'grammar',
            position: [i, i],
            student: sWords[i],
            correction: rWords[i],
            severity: 'medium',
            explanation: `Palabra diferente: "${sWords[i]}" → "${rWords[i]}"`
          });
        }
      } else if (i >= sWords.length) {
        errors.push({
          type: 'missing_word',
          position: [i],
          student: '',
          correction: rWords[i],
          severity: 'low',
          explanation: `Palabra faltante: "${rWords[i]}"`
        });
      } else if (i >= rWords.length) {
        errors.push({
          type: 'extra_word',
          position: [i],
          student: sWords[i],
          correction: '',
          severity: 'low',
          explanation: `Palabra extra: "${sWords[i]}"`
        });
      }
    }
    return errors;
  }

  _ipaToPhonemeArray(ipa) {
    // Parse IPA string into phoneme array
    // Remove delimiters and split into individual phonemes
    const cleaned = ipa.replace(/[\[\]\/\s]/g, '');
    const phonemes = [];
    let i = 0;
    while (i < cleaned.length) {
      // Try 2-char phoneme first
      if (i + 1 < cleaned.length) {
        const two = cleaned[i] + cleaned[i + 1];
        if (this._isPhoneme(two)) {
          phonemes.push(two);
          i += 2;
          continue;
        }
      }
      phonemes.push(cleaned[i]);
      i++;
    }
    return phonemes;
  }

  _isPhoneme(s) {
    // Common 2-char English phonemes
    const twoChar = ['tʃ', 'dʒ', 'aɪ', 'aʊ', 'ɔɪ', 'eɪ', 'oʊ', 'ɪə', 'eə', 'ʊə', 'ɜr', 'ɑr', 'ɔr', 'ɪr'];
    return twoChar.includes(s);
  }

  /**
   * Compute pronunciation score from text comparison
   * Used when IPA is not available (Web Speech API output)
   */
  computePronunciationScore(studentText, referenceText) {
    const sWords = studentText.toLowerCase().split(/\s+/);
    const rWords = referenceText.toLowerCase().split(/\s+/);

    let correct = 0;
    const mispronounced = [];
    const maxLen = Math.max(sWords.length, rWords.length);

    for (let i = 0; i < maxLen; i++) {
      if (i < sWords.length && i < rWords.length) {
        if (sWords[i] === rWords[i]) {
          correct++;
        } else if (levenshtein(sWords[i], rWords[i]) <= 2) {
          correct += 0.5;
          mispronounced.push(rWords[i]);
        } else {
          mispronounced.push(rWords[i]);
        }
      } else if (i < rWords.length) {
        mispronounced.push(rWords[i]);
      }
    }

    const score = Math.round((correct / (rWords.length || 1)) * 100);

    // Apply RBF for accent tolerance
    const epsilon = 1.5;
    const tolerance = rbf(score / 100, epsilon);
    const adjustedScore = Math.round(tolerance * 100);

    return {
      score: Math.min(100, Math.max(0, adjustedScore)),
      mispronounced_words: mispronounced,
      rbf_tolerance: Math.round(tolerance * 100) / 100
    };
  }
}

module.exports = LinguisticEngine;
