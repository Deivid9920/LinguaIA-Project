/**
 * Primitives: Stochastic & Information-Theoretic Functions
 * Markov prediction, Shannon entropy, Dirichlet process,
 * random sampling utilities used by the 5 engines.
 */

// ── Shannon Entropy ──────────────────────────────────────────────────

/**
 * Shannon entropy H(X) = -sum p(x) * log2(p(x))
 * @param {number[]} probs - Probability distribution (must sum to ~1)
 * @returns {number} Entropy in bits
 */
function shannonEntropy(probs) {
  let h = 0;
  for (const p of probs) {
    if (p > 0) h -= p * Math.log2(p);
  }
  return h;
}

/**
 * Compute Shannon entropy from frequency counts
 * @param {number[]} counts - Frequency array
 * @returns {number} Entropy in bits
 */
function entropyFromCounts(counts) {
  const total = counts.reduce((a, b) => a + b, 0);
  if (total === 0) return 0;
  const probs = counts.map(c => c / total);
  return shannonEntropy(probs);
}

/**
 * Compute Shannon entropy of a text (character-level)
 * @param {string} text - Input text
 * @returns {number} Entropy in bits
 */
function textEntropy(text) {
  const freq = {};
  for (const ch of text.toLowerCase()) {
    freq[ch] = (freq[ch] || 0) + 1;
  }
  const counts = Object.values(freq);
  return entropyFromCounts(counts);
}

// ── Markov Chain utilities ───────────────────────────────────────────

/**
 * Predict next state given transition matrix and current state
 * @param {number[][]} T - Transition matrix (T[i][j] = P(j|i))
 * @param {number} currentState - Index of current state
 * @param {number} steps - Number of steps to predict ahead (default 1)
 * @returns {number[]} Probability distribution over next states
 */
function markovPredict(T, currentState, steps = 1) {
  const n = T.length;
  let dist = new Float64Array(n);
  dist[currentState] = 1;

  for (let step = 0; step < steps; step++) {
    const newDist = new Float64Array(n);
    for (let j = 0; j < n; j++) {
      for (let i = 0; i < n; i++) {
        newDist[j] += dist[i] * T[i][j];
      }
    }
    dist = newDist;
  }
  return Array.from(dist);
}

/**
 * Compute fundamental matrix N = (I - Q)^{-1} for absorbing Markov chains
 * Q = submatrix of transient states
 * N[i][j] = expected number of visits to state j starting from i before absorption
 * @param {number[][]} Q - Transient-to-transient transition submatrix
 * @returns {number[][]} Fundamental matrix N
 */
function markovFundamentalMatrix(Q) {
  const n = Q.length;
  // Build (I - Q)
  const IminusQ = Q.map((row, i) =>
    row.map((v, j) => (i === j ? 1 - v : -v))
  );
  // Invert via Gauss-Jordan
  return invertMatrix(IminusQ);
}

/**
 * Compute expected steps to absorption for absorbing Markov chain
 * N = (I - Q)^{-1}, t = N * 1 (vector of ones)
 * @param {number[][]} Q - Transient-to-transient submatrix
 * @returns {number[]} Expected steps from each transient state
 */
function markovExpectedStepsToAbsorption(Q) {
  const N = markovFundamentalMatrix(Q);
  return N.map(row => row.reduce((a, b) => a + b, 0));
}

// ── Matrix inversion (Gauss-Jordan) ─────────────────────────────────

function invertMatrix(M) {
  const n = M.length;
  // Augment with identity
  const aug = M.map((row, i) => {
    const r = new Float64Array(2 * n);
    for (let j = 0; j < n; j++) r[j] = row[j];
    r[n + i] = 1;
    return r;
  });

  for (let col = 0; col < n; col++) {
    // Pivot
    let maxRow = col;
    for (let row = col + 1; row < n; row++) {
      if (Math.abs(aug[row][col]) > Math.abs(aug[maxRow][col])) maxRow = row;
    }
    [aug[col], aug[maxRow]] = [aug[maxRow], aug[col]];

    const pivot = aug[col][col];
    if (Math.abs(pivot) < 1e-12) continue; // singular

    for (let j = 0; j < 2 * n; j++) aug[col][j] /= pivot;

    for (let row = 0; row < n; row++) {
      if (row === col) continue;
      const factor = aug[row][col];
      for (let j = 0; j < 2 * n; j++) {
        aug[row][j] -= factor * aug[col][j];
      }
    }
  }

  return aug.map(row => Array.from(row.slice(n)));
}

// ── Dirichlet distribution sampling ──────────────────────────────────

/**
 * Sample from Dirichlet distribution with parameter alpha
 * Uses gamma distribution sampling
 * @param {number[]} alpha - Concentration parameters
 * @returns {number[]} Sample from Dirichlet(alpha)
 */
function dirichletSample(alpha) {
  const gammaSamples = alpha.map(a => gammaSample(a, 1));
  const total = gammaSamples.reduce((a, b) => a + b, 0);
  return total > 0 ? gammaSamples.map(g => g / total) : alpha.map(() => 1 / alpha.length);
}

/**
 * Sample from Gamma(alpha, beta) distribution using Marsaglia-Tsang method
 */
function gammaSample(alpha, beta) {
  if (alpha < 1) {
    return gammaSample(alpha + 1, beta) * Math.pow(Math.random(), 1 / alpha);
  }
  const d = alpha - 1 / 3;
  const c = 1 / Math.sqrt(9 * d);
  while (true) {
    let x, v;
    do {
      x = randn();
      v = 1 + c * x;
    } while (v <= 0);
    v = v * v * v;
    const u = Math.random();
    if (u < 1 - 0.0331 * x * x * x * x) return d * v * beta;
    if (Math.log(u) < 0.5 * x * x + d * (1 - v + Math.log(v))) return d * v * beta;
  }
}

/**
 * Standard normal random variable (Box-Muller)
 */
function randn() {
  const u1 = Math.random(), u2 = Math.random();
  return Math.sqrt(-2 * Math.log(u1 || 1e-10)) * Math.cos(2 * Math.PI * u2);
}

// ── Beta distribution sampling ───────────────────────────────────────

/**
 * Sample from Beta(alpha, beta) distribution
 */
function betaSample(alpha, beta) {
  const x = gammaSample(alpha, 1);
  const y = gammaSample(beta, 1);
  return x / (x + y || 1e-10);
}

// ── Mutual Information ───────────────────────────────────────────────

/**
 * Compute mutual information I(X;Y) from joint probability table
 * I(X;Y) = sum_{x,y} p(x,y) * log(p(x,y) / (p(x)*p(y)))
 * @param {number[][]} joint - Joint probability table
 */
function mutualInformation(joint) {
  const rows = joint.length;
  const cols = joint[0].length;
  const margX = new Float64Array(rows);
  const margY = new Float64Array(cols);
  for (let i = 0; i < rows; i++)
    for (let j = 0; j < cols; j++) {
      margX[i] += joint[i][j];
      margY[j] += joint[i][j];
    }
  let mi = 0;
  for (let i = 0; i < rows; i++)
    for (let j = 0; j < cols; j++) {
      const pxy = joint[i][j];
      if (pxy > 0 && margX[i] > 0 && margY[j] > 0) {
        mi += pxy * Math.log(pxy / (margX[i] * margY[j]));
      }
    }
  return mi / Math.LN2; // in bits
}

// ── Softmax ──────────────────────────────────────────────────────────

function softmax(logits) {
  const maxLogit = Math.max(...logits);
  const exps = logits.map(l => Math.exp(l - maxLogit));
  const sum = exps.reduce((a, b) => a + b, 0);
  return exps.map(e => e / sum);
}

module.exports = {
  shannonEntropy, entropyFromCounts, textEntropy,
  markovPredict, markovFundamentalMatrix, markovExpectedStepsToAbsorption,
  invertMatrix,
  dirichletSample, gammaSample, betaSample, randn,
  mutualInformation,
  softmax
};
