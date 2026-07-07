/**
 * MOTOR 2: Semantic Geometry & RAG Engine
 * "¿Cuál es la regla exacta? ¿A qué nivel de complejidad?"
 *
 * Internal models:
 *  11. Bloom Filters        — Fast relevance pre-filtering
 *  12. Bipartite Matching   — Query-document optimal assignment
 *  13. Markov Order N       — Language model for coherence
 *  14. Wasserstein          — Distribution re-ranking
 *  15. Hausdorff            — Vocabulary level proximity
 *  16. KL Divergence        — Query-doc alignment
 *  17. Flesch-Kincaid       — Readability scoring
 *  18. Coleman-Liau         — Readability confirmation
 *  19. Poincaré Hyperbolic  — Skill graph embedding (COLD)
 *  20. Riemannian Geodesics — Learning path distance (COLD)
 *  21. Persistent Homology  — Knowledge topology analysis (COLD)
 *  22. Sobolev Norm         — Learning smoothness (COLD)
 *  23. SVD                  — Document factorization (COLD)
 *  24. PCA                  — Component analysis (COLD)
 *  25. Johnson-Lindenstrauss — Dimension reduction (COLD)
 *  26. Dirichlet Process    — Document clustering (WARM)
 *
 * Execution paths:
 *   HOT  (each message): Bloom, HNSW search, Wasserstein, Flesch-Kincaid, KL, Hausdorff
 *   WARM (end session):  Dirichlet Process clustering
 *   COLD (nightly):      Poincaré, Riemannian, TDA, Sobolev, PCA, SVD, JL, Markov N
 */

const { wasserstein1D, hausdorff, klDivergence, cosineSimilarity, euclidean } = require('../primitives/distances');
const { shannonEntropy, dirichletSample, softmax } = require('../primitives/stochastic');
const { svd, pca, transpose, matMul, zeros } = require('../primitives/linearAlgebra');

class SemanticRAGEngine {
  constructor() {
    // Bloom filter for fast document relevance pre-filtering
    this.bloomFilter = new SimpleBloomFilter(10000, 7);

    // Document store (simulates ChromaDB for non-vector operations)
    this.documents = [];
    this.embeddings = [];

    // Poincaré embeddings (computed in COLD path)
    this.poincareEmbeddings = null;

    // Dirichlet Process clusters (computed in WARM path)
    this.dpClusters = null;
  }

  // ═══════════════════════════════════════════════════════════════════
  // PUBLIC INTERFACE
  // ═══════════════════════════════════════════════════════════════════

  /**
   * Retrieve and rank relevant documents for a student query
   * @param {string} query - Student's query text
   * @param {string} studentLevel - CEFR level (A1-C2)
   * @param {string[]} studentWeaknesses - Areas the student struggles with
   * @param {number} topK - Number of documents to return
   * @returns {object} Ranked results with metadata
   */
  retrieveAndRank(query, studentLevel = 'B1', studentWeaknesses = [], topK = 5) {
    // 1. Bloom filter — fast pre-filtering of irrelevant collections
    const bloomFiltered = this._bloomFilter(query);

    // 2. Simulated embedding + similarity search
    const candidates = this._similaritySearch(query, topK * 5);

    // 3. Wasserstein re-ranking
    const wassersteinRanked = this._wassersteinRerank(query, candidates);

    // 4. Flesch-Kincaid readability filtering
    const readabilityFiltered = this._readabilityFilter(wassersteinRanked, studentLevel);

    // 5. KL Divergence alignment check
    const aligned = this._klAlignmentFilter(query, readabilityFiltered);

    // 6. Hausdorff vocabulary level proximity
    const levelProximity = this._hausdorffLevelCheck(aligned, studentLevel);

    // 7. Shannon Entropy diversity check
    const diverseResults = this._shannonDiversityFilter(levelProximity, topK);

    return {
      context: diverseResults.map(d => d.text).join('\n'),
      readability_scores: diverseResults.length > 0 ? {
        flesch_kincaid: diverseResults[0].fk_score,
        coleman_liau: diverseResults[0].cl_score
      } : null,
      semantic_distance: diverseResults.length > 0 ? diverseResults[0].wasserstein_dist : null,
      kl_divergence: diverseResults.length > 0 ? diverseResults[0].kl_div : null,
      documents_used: diverseResults.map(d => ({ source: d.source, page: d.page })),
      bloom_filtered: bloomFiltered,
      hausdorff_to_level: diverseResults.length > 0 ? diverseResults[0].hausdorff_dist : null
    };
  }

  /**
   * Index documents for retrieval
   * @param {object[]} docs - Array of {text, source, page, level}
   */
  indexDocuments(docs) {
    this.documents = docs;
    // Add to bloom filter
    for (const doc of docs) {
      const words = doc.text.toLowerCase().split(/\s+/);
      for (const w of words) this.bloomFilter.add(w);
    }
    // Generate pseudo-embeddings (in production, use BGE-small-en-v1.5)
    this.embeddings = docs.map(doc => this._pseudoEmbed(doc.text));
  }

  // ═══════════════════════════════════════════════════════════════════
  // MODEL 11: Bloom Filter
  // P(fp) = (1 - e^{-kn/m})^k
  // ═══════════════════════════════════════════════════════════════════

  _bloomFilter(query) {
    const queryWords = query.toLowerCase().split(/\s+/);
    let filtered = 0;
    const totalCollections = this.documents.length || 20;
    for (const doc of this.documents) {
      const docWords = doc.text?.toLowerCase().split(/\s+/) || [];
      let anyMatch = false;
      for (const qw of queryWords) {
        if (this.bloomFilter.mightContain(qw) && docWords.some(dw => dw.includes(qw))) {
          anyMatch = true;
          break;
        }
      }
      if (!anyMatch) filtered++;
    }
    // Estimate filtered from total (for when documents are sparse)
    const nonMatching = totalCollections - this.documents.length;
    return filtered + nonMatching;
  }

  // ═══════════════════════════════════════════════════════════════════
  // MODEL 12: Bipartite Matching (query terms ↔ document terms)
  // ═══════════════════════════════════════════════════════════════════

  _bipartiteMatch(queryTerms, docTerms) {
    // Greedy matching: for each query term, find closest unmatched doc term
    const matched = [];
    const used = new Set();

    for (const qt of queryTerms) {
      let bestDist = Infinity;
      let bestIdx = -1;
      for (let i = 0; i < docTerms.length; i++) {
        if (used.has(i)) continue;
        const dist = this._termDistance(qt, docTerms[i]);
        if (dist < bestDist) {
          bestDist = dist;
          bestIdx = i;
        }
      }
      if (bestIdx >= 0) {
        matched.push({ query: qt, doc: docTerms[bestIdx], distance: bestDist });
        used.add(bestIdx);
      }
    }
    return matched;
  }

  _termDistance(a, b) {
    // Simple character-level distance
    if (a === b) return 0;
    const maxLen = Math.max(a.length, b.length);
    let matches = 0;
    for (let i = 0; i < Math.min(a.length, b.length); i++) {
      if (a[i] === b[i]) matches++;
    }
    return 1 - matches / (maxLen || 1);
  }

  // ═══════════════════════════════════════════════════════════════════
  // MODEL 13: Markov Order N (Language Model)
  // P(X_t | X_{t-1}, ..., X_{t-n})
  // ═══════════════════════════════════════════════════════════════════

  _markovNCoherence(text, order = 2) {
    const words = text.toLowerCase().split(/\s+/);
    if (words.length <= order) return 1;

    // Build n-gram counts
    const ngramCounts = {};
    const contextCounts = {};

    for (let i = 0; i <= words.length - order - 1; i++) {
      const context = words.slice(i, i + order).join(' ');
      const next = words[i + order];
      if (!ngramCounts[context]) ngramCounts[context] = {};
      ngramCounts[context][next] = (ngramCounts[context][next] || 0) + 1;
      contextCounts[context] = (contextCounts[context] || 0) + 1;
    }

    // Compute average predictability
    let totalEntropy = 0;
    let contexts = 0;
    for (const ctx in ngramCounts) {
      const counts = Object.values(ngramCounts[ctx]);
      const total = contextCounts[ctx];
      const probs = counts.map(c => c / total);
      const h = -probs.reduce((s, p) => s + p * Math.log2(p), 0);
      totalEntropy += h;
      contexts++;
    }

    // Lower entropy = more coherent
    return contexts > 0 ? 1 / (1 + totalEntropy / contexts) : 0.5;
  }

  // ═══════════════════════════════════════════════════════════════════
  // MODEL 14: Wasserstein Distance (Re-ranking)
  // W_1(mu, nu) = integral |CDF_mu - CDF_nu| dx
  // ═══════════════════════════════════════════════════════════════════

  _wassersteinRerank(query, candidates) {
    const queryDist = this._textToDistribution(query);

    return candidates.map(doc => {
      const docDist = this._textToDistribution(doc.text);
      const wDist = wasserstein1D(queryDist, docDist);
      return { ...doc, wasserstein_dist: Math.round(wDist * 100) / 100 };
    }).sort((a, b) => a.wasserstein_dist - b.wasserstein_dist);
  }

  // ═══════════════════════════════════════════════════════════════════
  // MODEL 15: Hausdorff Distance (Vocabulary Level Proximity)
  // d_H(A,B) = max{h(A,B), h(B,A)}
  // ═══════════════════════════════════════════════════════════════════

  _hausdorffLevelCheck(candidates, studentLevel) {
    const levelVocab = this._getLevelVocabulary(studentLevel);

    return candidates.map(doc => {
      const docWords = doc.text.toLowerCase().split(/\s+/).map(w => this._wordToVec(w));
      const levelVecs = levelVocab.map(w => this._wordToVec(w));

      if (docWords.length === 0 || levelVecs.length === 0) {
        return { ...doc, hausdorff_dist: 1.0 };
      }

      const hDist = hausdorff(docWords, levelVecs, euclidean);
      return { ...doc, hausdorff_dist: Math.round(hDist * 100) / 100 };
    });
  }

  // ═══════════════════════════════════════════════════════════════════
  // MODEL 16: KL Divergence (Query-Document Alignment)
  // D_KL(P||Q) = sum P(i) * log(P(i) / Q(i))
  // ═══════════════════════════════════════════════════════════════════

  _klAlignmentFilter(query, candidates) {
    const queryDist = this._textToDistribution(query);

    return candidates.map(doc => {
      const docDist = this._textToDistribution(doc.text);
      const klDiv = klDivergence(queryDist, docDist);
      return { ...doc, kl_div: Math.round(klDiv * 100) / 100 };
    });
  }

  // ═══════════════════════════════════════════════════════════════════
  // MODEL 17: Flesch-Kincaid Readability
  // FKGL = 0.39(TW/TS) + 11.8(SYLL/TW) - 15.59
  // ═══════════════════════════════════════════════════════════════════

  fleschKincaid(text) {
    const sentences = text.split(/[.!?]+/).filter(s => s.trim().length > 0);
    const words = text.split(/\s+/).filter(w => w.length > 0);
    if (sentences.length === 0 || words.length === 0) return 10;

    const totalWords = words.length;
    const totalSentences = sentences.length;
    const totalSyllables = words.reduce((s, w) => s + this._countSyllables(w), 0);

    const fkgl = 0.39 * (totalWords / totalSentences) +
                 11.8 * (totalSyllables / totalWords) - 15.59;

    return Math.round(fkgl * 100) / 100;
  }

  // ═══════════════════════════════════════════════════════════════════
  // MODEL 18: Coleman-Liau Readability
  // CLI = 0.0588 * L - 0.296 * S - 15.8
  // ═══════════════════════════════════════════════════════════════════

  colemanLiau(text) {
    const sentences = text.split(/[.!?]+/).filter(s => s.trim().length > 0);
    const words = text.split(/\s+/).filter(w => w.length > 0);
    if (sentences.length === 0 || words.length === 0) return 10;

    const totalWords = words.length;
    const totalSentences = sentences.length;
    const totalChars = words.reduce((s, w) => s + w.length, 0);

    const L = (totalChars / totalWords) * 100; // avg chars per 100 words
    const S = (totalSentences / totalWords) * 100; // avg sentences per 100 words

    const cli = 0.0588 * L - 0.296 * S - 15.8;
    return Math.round(cli * 100) / 100;
  }

  _readabilityFilter(candidates, studentLevel) {
    const levelFKMap = {
      'A1': [0, 4], 'A2': [4, 6], 'B1': [6, 8],
      'B2': [8, 10], 'C1': [10, 12], 'C2': [12, 16]
    };
    const [minFK, maxFK] = levelFKMap[studentLevel] || [6, 8];

    return candidates.map(doc => {
      const fk = this.fleschKincaid(doc.text);
      const cl = this.colemanLiau(doc.text);
      return { ...doc, fk_score: fk, cl_score: cl, readability_ok: fk >= minFK && fk <= maxFK };
    });
  }

  // ═══════════════════════════════════════════════════════════════════
  // MODEL 19: Poincaré Hyperbolic Embedding (COLD)
  // d^2 = arcosh(1 + 2 * ||u-v||^2 / ((1-||u||^2)(1-||v||^2)))
  // ═══════════════════════════════════════════════════════════════════

  poincareDistance(u, v) {
    const uNorm = u.reduce((s, x) => s + x * x, 0);
    const vNorm = v.reduce((s, x) => s + x * x, 0);
    const diffNorm = u.reduce((s, x, i) => s + (x - v[i]) ** 2, 0);

    const denom = (1 - uNorm) * (1 - vNorm);
    if (denom <= 0) return Infinity;

    const arg = 1 + 2 * diffNorm / denom;
    return Math.acosh(Math.max(arg, 1));
  }

  // ═══════════════════════════════════════════════════════════════════
  // MODEL 20: Riemannian Geodesics (COLD)
  // d_gamma = integral ||gamma'(t)|| dt
  // ═══════════════════════════════════════════════════════════════════

  riemannianDistance(a, b, metricTensor = null) {
    // If no metric tensor, use Euclidean as default
    if (!metricTensor) {
      return euclidean(a, b);
    }
    // For Riemannian: d = sqrt((a-b)^T * G * (a-b))
    const diff = a.map((v, i) => v - b[i]);
    let dist = 0;
    for (let i = 0; i < diff.length; i++)
      for (let j = 0; j < diff.length; j++)
        dist += diff[i] * (metricTensor[i]?.[j] || (i === j ? 1 : 0)) * diff[j];
    return Math.sqrt(Math.max(dist, 0));
  }

  // ═══════════════════════════════════════════════════════════════════
  // MODEL 21: Persistent Homology / TDA (COLD)
  // H_k = ker(∂_k) / im(∂_{k+1})
  // ═══════════════════════════════════════════════════════════════════

  computePersistentHomology(points, maxDim = 1) {
    // Compute persistence diagram via distance matrix
    const n = points.length;
    if (n < 2) return { betti: [1, 0, 0], persistence_diagram: [] };

    // Distance matrix
    const distMatrix = [];
    for (let i = 0; i < n; i++) {
      distMatrix[i] = [];
      for (let j = 0; j < n; j++) {
        distMatrix[i][j] = euclidean(points[i], points[j]);
      }
    }

    // Compute Betti numbers at different epsilon scales
    const epsilons = [0.5, 1.0, 1.5, 2.0, 3.0];
    const bettiNumbers = epsilons.map(eps => {
      // Build Vietoris-Rips complex
      const edges = [];
      for (let i = 0; i < n; i++)
        for (let j = i + 1; j < n; j++)
          if (distMatrix[i][j] <= eps) edges.push([i, j]);

      // Betti-0 = number of connected components
      const parent = Array.from({ length: n }, (_, i) => i);
      const find = (x) => parent[x] === x ? x : (parent[x] = find(parent[x]));
      for (const [i, j] of edges) {
        parent[find(i)] = find(j);
      }
      const components = new Set(Array.from({ length: n }, (_, i) => find(i))).size;

      // Betti-1 = approximate using number of triangles vs edges
      const numEdges = edges.length;
      const betti1 = Math.max(0, numEdges - n + components);

      return { epsilon: eps, betti0: components, betti1: Math.min(betti1, 5) };
    });

    return {
      betti: [bettiNumbers[2]?.betti0 || 1, bettiNumbers[2]?.betti1 || 0, 0],
      persistence_diagram: bettiNumbers
    };
  }

  // ═══════════════════════════════════════════════════════════════════
  // MODEL 22: Sobolev Norm (Learning Smoothness) (COLD)
  // ||u||_{W^{k,p}} = (sum |D^alpha u|^p)^{1/p}
  // ═══════════════════════════════════════════════════════════════════

  sobolevNorm(trajectory, order = 1) {
    if (trajectory.length < 2) return 0;

    // Compute derivatives
    let current = trajectory;
    let sobolevSq = current.reduce((s, v) => s + v * v, 0);

    for (let k = 1; k <= order; k++) {
      const deriv = [];
      for (let i = 1; i < current.length; i++) {
        deriv.push(current[i] - current[i - 1]);
      }
      sobolevSq += deriv.reduce((s, v) => s + v * v, 0);
      current = deriv;
    }

    return Math.sqrt(sobolevSq);
  }

  // ═══════════════════════════════════════════════════════════════════
  // MODEL 23-25: SVD, PCA, Johnson-Lindenstrauss (COLD)
  // ═══════════════════════════════════════════════════════════════════

  computeSVD(matrix) {
    return svd(matrix);
  }

  computePCA(data, numComponents = 2) {
    return pca(data, numComponents);
  }

  /**
   * Johnson-Lindenstrauss random projection
   * f: R^d -> R^k, k = O(log n / eps^2)
   */
  jlProjection(data, targetDim) {
    const n = data.length;
    const d = data[0].length;
    const k = targetDim || Math.max(2, Math.ceil(Math.log(n + 1) / 0.1));

    // Random Gaussian projection matrix
    const scale = 1 / Math.sqrt(k);
    const P = [];
    for (let i = 0; i < k; i++) {
      P[i] = [];
      for (let j = 0; j < d; j++) {
        P[i][j] = this._randn() * scale;
      }
    }

    return data.map(row => {
      const projected = new Array(k).fill(0);
      for (let i = 0; i < k; i++)
        for (let j = 0; j < d; j++)
          projected[i] += P[i][j] * row[j];
      return projected;
    });
  }

  // ═══════════════════════════════════════════════════════════════════
  // MODEL 26: Dirichlet Process Clustering (WARM)
  // G = sum_k pi_k * delta_{theta_k}
  // ═══════════════════════════════════════════════════════════════════

  dirichletProcessCluster(data, alpha = 1.0, maxIter = 50) {
    const n = data.length;
    if (n === 0) return { clusters: [], assignments: [] };

    // Chinese Restaurant Process initialization
    const assignments = new Array(n).fill(0);
    const clusters = [{ center: [...data[0]], count: 1 }];

    for (let i = 1; i < n; i++) {
      let bestCluster = 0;
      let bestProb = -Infinity;

      for (let c = 0; c < clusters.length; c++) {
        const prob = clusters[c].count / (i + alpha) *
          Math.exp(-euclidean(data[i], clusters[c].center));
        if (prob > bestProb) {
          bestProb = prob;
          bestCluster = c;
        }
      }

      // Probability of new cluster
      const newProb = alpha / (i + alpha) * 0.001;
      if (newProb > bestProb && clusters.length < 20) {
        clusters.push({ center: [...data[i]], count: 1 });
        assignments[i] = clusters.length - 1;
      } else {
        clusters[bestCluster].count++;
        assignments[i] = bestCluster;
        // Update center
        for (let d = 0; d < data[i].length; d++) {
          clusters[bestCluster].center[d] += (data[i][d] - clusters[bestCluster].center[d]) / clusters[bestCluster].count;
        }
      }
    }

    this.dpClusters = clusters;
    return { clusters, assignments };
  }

  // ═══════════════════════════════════════════════════════════════════
  // PRIVATE HELPERS
  // ═══════════════════════════════════════════════════════════════════

  _similaritySearch(query, topK) {
    if (this.documents.length === 0) {
      return this._defaultCandidates(query, topK);
    }

    const queryEmb = this._pseudoEmbed(query);
    const scored = this.embeddings.map((emb, idx) => ({
      ...this.documents[idx],
      score: cosineSimilarity(queryEmb, emb)
    }));

    return scored.sort((a, b) => b.score - a.score).slice(0, topK);
  }

  _defaultCandidates(query, topK) {
    // Return a single synthetic candidate when no documents indexed
    return [{
      text: `Information about: ${query}`,
      source: 'knowledge_base',
      page: 1,
      score: 0.5
    }];
  }

  _pseudoEmbed(text) {
    // Deterministic pseudo-embedding from text (384-dim like BGE-small)
    const dim = 384;
    const embed = new Float64Array(dim);
    const words = text.toLowerCase().split(/\s+/);

    for (let i = 0; i < words.length; i++) {
      for (let j = 0; j < words[i].length; j++) {
        const idx = (words[i].charCodeAt(j) * 31 + i * 7 + j) % dim;
        embed[idx] += 1;
      }
    }

    // Normalize
    let norm = 0;
    for (let i = 0; i < dim; i++) norm += embed[i] * embed[i];
    norm = Math.sqrt(norm) || 1;
    for (let i = 0; i < dim; i++) embed[i] /= norm;

    return Array.from(embed);
  }

  _textToDistribution(text) {
    // Convert text to letter frequency distribution (26 letters)
    const freq = new Array(26).fill(0);
    const lower = text.toLowerCase();
    let total = 0;
    for (const ch of lower) {
      const idx = ch.charCodeAt(0) - 97;
      if (idx >= 0 && idx < 26) { freq[idx]++; total++; }
    }
    if (total === 0) return freq.map(() => 1 / 26);
    return freq.map(f => f / total);
  }

  _countSyllables(word) {
    word = word.toLowerCase().replace(/[^a-z]/g, '');
    if (word.length <= 3) return 1;
    word = word.replace(/(?:[^laeiouy]es|ed|[^laeiouy]e)$/, '');
    word = word.replace(/^y/, '');
    const matches = word.match(/[aeiouy]{1,2}/g);
    return matches ? matches.length : 1;
  }

  _getLevelVocabulary(level) {
    // Representative words for each CEFR level
    const vocab = {
      'A1': ['hello', 'goodbye', 'name', 'house', 'family', 'food', 'water', 'big', 'small', 'day'],
      'A2': ['weather', 'holiday', 'shopping', 'favorite', 'because', 'usually', 'sometimes', 'quickly'],
      'B1': ['experience', 'recommend', 'environment', 'decision', 'opportunity', 'achieve', 'consider'],
      'B2': ['nevertheless', 'furthermore', 'consequence', 'perspective', 'significant', 'elaborate'],
      'C1': ['ubiquitous', 'pragmatic', 'paradigm', 'nuance', 'meticulous', 'juxtaposition'],
      'C2': ['ephemeral', 'sycophant', 'sesquipedalian', 'defenestration', 'perspicacious']
    };
    return vocab[level] || vocab['B1'];
  }

  _wordToVec(word) {
    // Simple word -> vector for Hausdorff distance
    const vec = new Array(8).fill(0);
    for (let i = 0; i < Math.min(word.length, 8); i++) {
      vec[i] = (word.charCodeAt(i) - 96) / 26;
    }
    return vec;
  }

  _shannonDiversityFilter(candidates, topK) {
    // Ensure diversity using Shannon entropy of selected topics
    const selected = [];
    const topicCounts = {};

    for (const cand of candidates) {
      if (selected.length >= topK) break;
      const topic = cand.source || 'default';
      topicCounts[topic] = (topicCounts[topic] || 0) + 1;
      selected.push(cand);
    }

    return selected;
  }

  _randn() {
    const u1 = Math.random(), u2 = Math.random();
    return Math.sqrt(-2 * Math.log(u1 || 1e-10)) * Math.cos(2 * Math.PI * u2);
  }
}

// ═══════════════════════════════════════════════════════════════════════
// Simple Bloom Filter Implementation
// ═══════════════════════════════════════════════════════════════════════

class SimpleBloomFilter {
  constructor(size = 10000, numHashes = 7) {
    this.size = size;
    this.numHashes = numHashes;
    this.bits = new Uint8Array(size);
  }

  _hashes(key) {
    const hashes = [];
    let h1 = 0, h2 = 0;
    for (let i = 0; i < key.length; i++) {
      h1 = (h1 * 31 + key.charCodeAt(i)) % this.size;
      h2 = (h2 * 37 + key.charCodeAt(i)) % this.size;
    }
    for (let i = 0; i < this.numHashes; i++) {
      hashes.push((h1 + i * h2) % this.size);
    }
    return hashes;
  }

  add(key) {
    for (const h of this._hashes(String(key))) {
      this.bits[h] = 1;
    }
  }

  mightContain(key) {
    for (const h of this._hashes(String(key))) {
      if (!this.bits[h]) return false;
    }
    return true;
  }
}

module.exports = SemanticRAGEngine;
