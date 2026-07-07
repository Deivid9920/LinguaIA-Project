/**
 * Primitives: Distance & Similarity Functions
 * Levenshtein, Wasserstein, Hausdorff, Hamming, Cosine, Euclidean, etc.
 * Used by the 5 mathematical engines.
 */

// ── Levenshtein distance ─────────────────────────────────────────────

/**
 * Compute Levenshtein edit distance between two strings
 * d(i,j) = min{d(i-1,j)+1, d(i,j-1)+1, d(i-1,j-1)+cost}
 */
function levenshtein(a, b) {
  const m = a.length, n = b.length;
  if (m === 0) return n;
  if (n === 0) return m;
  const dp = Array.from({ length: m + 1 }, () => new Array(n + 1));
  for (let i = 0; i <= m; i++) dp[i][0] = i;
  for (let j = 0; j <= n; j++) dp[0][j] = j;
  for (let i = 1; i <= m; i++) {
    for (let j = 1; j <= n; j++) {
      const cost = a[i - 1] === b[j - 1] ? 0 : 1;
      dp[i][j] = Math.min(
        dp[i - 1][j] + 1,      // deletion
        dp[i][j - 1] + 1,      // insertion
        dp[i - 1][j - 1] + cost // substitution
      );
    }
  }
  return dp[m][n];
}

/**
 * Normalized Levenshtein similarity (0 = identical, 1 = completely different)
 */
function levenshteinNormalized(a, b) {
  const maxLen = Math.max(a.length, b.length);
  if (maxLen === 0) return 0;
  return levenshtein(a, b) / maxLen;
}

// ── Hamming distance ─────────────────────────────────────────────────

/**
 * Hamming distance between two equal-length strings/arrays
 */
function hamming(a, b) {
  if (a.length !== b.length) return Infinity;
  let d = 0;
  for (let i = 0; i < a.length; i++) {
    if (a[i] !== b[i]) d++;
  }
  return d;
}

// ── Euclidean distance ───────────────────────────────────────────────

function euclidean(a, b) {
  let sum = 0;
  for (let i = 0; i < a.length; i++) sum += (a[i] - b[i]) ** 2;
  return Math.sqrt(sum);
}

// ── Cosine distance / similarity ─────────────────────────────────────

function cosineSimilarity(a, b) {
  let dot = 0, normA = 0, normB = 0;
  for (let i = 0; i < a.length; i++) {
    dot += a[i] * b[i];
    normA += a[i] * a[i];
    normB += b[i] * b[i];
  }
  const denom = Math.sqrt(normA) * Math.sqrt(normB);
  return denom > 0 ? dot / denom : 0;
}

function cosineDistance(a, b) {
  return 1 - cosineSimilarity(a, b);
}

// ── Wasserstein distance (1D Earth Mover's Distance) ─────────────────

/**
 * 1D Wasserstein distance between two discrete distributions
 * W_1(mu, nu) = integral |CDF_mu - CDF_nu| dx
 * For weighted samples: sort and compute area between CDFs
 * @param {number[]} p - First distribution (must sum to ~1)
 * @param {number[]} q - Second distribution (must sum to ~1)
 */
function wasserstein1D(p, q) {
  // CDF approach for discrete distributions
  const n = Math.max(p.length, q.length);
  const pp = new Array(n).fill(0);
  const qq = new Array(n).fill(0);
  for (let i = 0; i < p.length; i++) pp[i] = p[i];
  for (let i = 0; i < q.length; i++) qq[i] = q[i];

  let cdfP = 0, cdfQ = 0, dist = 0;
  for (let i = 0; i < n; i++) {
    cdfP += pp[i];
    cdfQ += qq[i];
    dist += Math.abs(cdfP - cdfQ);
  }
  return dist;
}

// ── Hausdorff distance ───────────────────────────────────────────────

/**
 * Directed Hausdorff distance from set A to set B
 * h(A,B) = max_{a in A} min_{b in B} ||a - b||
 * @param {number[][]} A - Array of points
 * @param {number[][]} B - Array of points
 * @param {Function} metric - Distance function (default: Euclidean)
 */
function directedHausdorff(A, B, metric = euclidean) {
  let maxDist = 0;
  for (const a of A) {
    let minDist = Infinity;
    for (const b of B) {
      const d = metric(a, b);
      if (d < minDist) minDist = d;
    }
    if (minDist > maxDist) maxDist = minDist;
  }
  return maxDist;
}

/**
 * Hausdorff distance (symmetric)
 * d_H(A,B) = max{ h(A,B), h(B,A) }
 */
function hausdorff(A, B, metric = euclidean) {
  return Math.max(
    directedHausdorff(A, B, metric),
    directedHausdorff(B, A, metric)
  );
}

// ── KL Divergence ────────────────────────────────────────────────────

/**
 * Kullback-Leibler divergence D_KL(P || Q)
 * D_KL(P||Q) = sum P(i) * log(P(i) / Q(i))
 * Uses epsilon smoothing to avoid log(0)
 */
function klDivergence(p, q) {
  const eps = 1e-10;
  let kl = 0;
  const pSum = p.reduce((a, b) => a + b, 0);
  const qSum = q.reduce((a, b) => a + b, 0);
  for (let i = 0; i < p.length; i++) {
    const pi = (p[i] + eps) / (pSum + eps * p.length);
    const qi = (q[i] + eps) / (qSum + eps * q.length);
    kl += pi * Math.log(pi / qi);
  }
  return kl;
}

// ── Jensen-Shannon Divergence ────────────────────────────────────────

function jsDivergence(p, q) {
  const m = p.map((v, i) => (v + (q[i] || 0)) / 2);
  return (klDivergence(p, m) + klDivergence(q, m)) / 2;
}

// ── DTW (Dynamic Time Warping) ───────────────────────────────────────

/**
 * DTW distance between two sequences
 * DTW(A,B) = min over warping paths of sum of distances
 * @param {Array} seqA - First sequence (array of numbers or vectors)
 * @param {Array} seqB - Second sequence
 * @param {Function} distFn - Distance between two elements (default: |a-b|)
 */
function dtw(seqA, seqB, distFn = (a, b) => Math.abs(a - b)) {
  const n = seqA.length, m = seqB.length;
  const dp = Array.from({ length: n + 1 }, () => new Float64Array(m + 1).fill(Infinity));
  dp[0][0] = 0;

  for (let i = 1; i <= n; i++) {
    for (let j = 1; j <= m; j++) {
      const cost = distFn(seqA[i - 1], seqB[j - 1]);
      dp[i][j] = cost + Math.min(dp[i - 1][j], dp[i][j - 1], dp[i - 1][j - 1]);
    }
  }
  return dp[n][m];
}

// ── RBF (Radial Basis Function) kernel ───────────────────────────────

/**
 * Gaussian RBF: phi(r) = e^{-(epsilon * r)^2}
 * @param {number} r - Distance
 * @param {number} epsilon - Shape parameter (default 1)
 */
function rbf(r, epsilon = 1) {
  const er = epsilon * r;
  return Math.exp(-(er * er));
}

module.exports = {
  levenshtein, levenshteinNormalized,
  hamming, euclidean,
  cosineSimilarity, cosineDistance,
  wasserstein1D, directedHausdorff, hausdorff,
  klDivergence, jsDivergence,
  dtw, rbf
};
