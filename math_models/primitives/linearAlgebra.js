/**
 * Primitives: Linear Algebra
 * Thin wrappers around numeric operations (equivalent to scipy.linalg in Python).
 * Provides SVD, Cholesky, Eigen decomposition, Tikhonov regularization,
 * and basic matrix utilities used by the 5 engines.
 */

// ── Matrix / Vector helpers ──────────────────────────────────────────

/**
 * Create a zero-filled matrix of size rows x cols
 */
function zeros(rows, cols) {
  return Array.from({ length: rows }, () => new Float64Array(cols));
}

/**
 * Create an identity matrix of size n
 */
function identity(n) {
  const M = zeros(n, n);
  for (let i = 0; i < n; i++) M[i][i] = 1;
  return M;
}

/**
 * Transpose a matrix
 */
function transpose(A) {
  const rows = A.length, cols = A[0].length;
  const T = zeros(cols, rows);
  for (let i = 0; i < rows; i++)
    for (let j = 0; j < cols; j++)
      T[j][i] = A[i][j];
  return T;
}

/**
 * Matrix multiply A * B
 */
function matMul(A, B) {
  const m = A.length, n = B[0].length, p = B.length;
  const C = zeros(m, n);
  for (let i = 0; i < m; i++)
    for (let j = 0; j < n; j++) {
      let sum = 0;
      for (let k = 0; k < p; k++) sum += A[i][k] * B[k][j];
      C[i][j] = sum;
    }
  return C;
}

/**
 * Vector dot product
 */
function dot(a, b) {
  let s = 0;
  for (let i = 0; i < a.length; i++) s += a[i] * b[i];
  return s;
}

/**
 * Vector norm (L2)
 */
function norm(v) {
  return Math.sqrt(dot(v, v));
}

/**
 * Vector subtraction
 */
function vecSub(a, b) {
  return a.map((v, i) => v - b[i]);
}

/**
 * Vector addition
 */
function vecAdd(a, b) {
  return a.map((v, i) => v + b[i]);
}

/**
 * Scalar multiply vector
 */
function vecScale(a, s) {
  return a.map(v => v * s);
}

// ── SVD (Singular Value Decomposition) ──────────────────────────────
// Simplified 1-sided Jacobi SVD for small matrices.
// Returns { U, S, Vt } where A ≈ U * diag(S) * Vt

/**
 * SVD via one-sided Jacobi rotation — suitable for small matrices (≤ 50×50)
 */
function svd(A) {
  const m = A.length;
  const n = A[0].length;
  // Work on a copy
  const B = A.map(row => Float64Array.from(row));
  // Initialize V as identity
  const V = zeros(n, n);
  for (let i = 0; i < n; i++) V[i][i] = 1;

  const maxIter = 100;
  const tol = 1e-10;

  for (let iter = 0; iter < maxIter; iter++) {
    let converged = true;
    for (let p = 0; p < n; p++) {
      for (let q = p + 1; q < n; q++) {
        // Compute 2x2 sub-problem
        let alpha = 0, beta = 0, gamma = 0;
        for (let i = 0; i < m; i++) {
          alpha += B[i][p] * B[i][p];
          beta  += B[i][q] * B[i][q];
          gamma += B[i][p] * B[i][q];
        }
        if (Math.abs(gamma) < tol * Math.sqrt(alpha * beta + 1e-30)) continue;
        converged = false;
        const zeta = (beta - alpha) / (2 * gamma);
        const t = Math.sign(zeta) / (Math.abs(zeta) + Math.sqrt(zeta * zeta + 1));
        const c = 1 / Math.sqrt(t * t + 1);
        const s = t * c;
        // Update B columns
        for (let i = 0; i < m; i++) {
          const bk_p = B[i][p], bk_q = B[i][q];
          B[i][p] = c * bk_p - s * bk_q;
          B[i][q] = s * bk_p + c * bk_q;
        }
        // Update V
        for (let i = 0; i < n; i++) {
          const vi_p = V[i][p], vi_q = V[i][q];
          V[i][p] = c * vi_p - s * vi_q;
          V[i][q] = s * vi_p + c * vi_q;
        }
      }
    }
    if (converged) break;
  }

  // Extract singular values and sort descending
  const sigma = [];
  for (let j = 0; j < n; j++) {
    let colNorm = 0;
    for (let i = 0; i < m; i++) colNorm += B[i][j] * B[i][j];
    sigma.push({ idx: j, val: Math.sqrt(Math.max(colNorm, 0)) });
  }
  sigma.sort((a, b) => b.val - a.val);

  const S = sigma.map(s => s.val);
  const order = sigma.map(s => s.idx);

  // Build U from normalized B columns
  const U = zeros(m, n);
  for (let j = 0; j < n; j++) {
    const origIdx = order[j];
    const sv = S[j];
    if (sv > 1e-12) {
      for (let i = 0; i < m; i++) U[i][j] = B[i][origIdx] / sv;
    }
  }

  // Reorder V columns
  const Vt = zeros(n, n);
  for (let j = 0; j < n; j++) {
    const origIdx = order[j];
    for (let i = 0; i < n; i++) Vt[j][i] = V[i][origIdx];
  }

  return { U, S, Vt };
}

// ── Eigen decomposition (Power iteration for dominant eigenpair) ─────

/**
 * Compute dominant eigenvalue and eigenvector via power iteration
 */
function eigenDominant(A, maxIter = 200, tol = 1e-10) {
  const n = A.length;
  let v = new Float64Array(n);
  v[0] = 1;
  let lambda = 0;
  for (let iter = 0; iter < maxIter; iter++) {
    const Av = new Float64Array(n);
    for (let i = 0; i < n; i++)
      for (let j = 0; j < n; j++)
        Av[i] += A[i][j] * v[j];
    const newLambda = norm(Av);
    if (newLambda < 1e-15) break;
    const newV = vecScale(Av, 1 / newLambda);
    const diff = norm(vecSub(Array.from(v), Array.from(newV)));
    v = newV;
    lambda = newLambda;
    if (diff < tol) break;
  }
  return { eigenvalue: lambda, eigenvector: Array.from(v) };
}

// ── Cholesky decomposition ───────────────────────────────────────────

/**
 * Cholesky decomposition: A = L * L^T (A must be symmetric positive definite)
 * Returns lower triangular matrix L
 */
function cholesky(A) {
  const n = A.length;
  const L = zeros(n, n);
  for (let i = 0; i < n; i++) {
    for (let j = 0; j <= i; j++) {
      let sum = 0;
      for (let k = 0; k < j; k++) sum += L[i][k] * L[j][k];
      if (i === j) {
        const val = A[i][i] - sum;
        L[i][j] = Math.sqrt(Math.max(val, 1e-15));
      } else {
        L[i][j] = (A[i][j] - sum) / (L[j][j] || 1e-15);
      }
    }
  }
  return L;
}

// ── Tikhonov regularization ──────────────────────────────────────────

/**
 * Solve Ax = b with Tikhonov regularization: (A^T A + λI)x = A^T b
 * Uses SVD internally for numerical stability
 */
function tikhonov(A, b, lambda = 0.1) {
  const { U, S, Vt } = svd(A);
  const m = A.length, n = A[0].length;
  // A^T b
  const Utb = new Float64Array(n);
  for (let j = 0; j < n; j++)
    for (let i = 0; i < m; i++)
      Utb[j] += U[i][j] * b[i];
  // Damped inverse
  const x = new Float64Array(n);
  for (let j = 0; j < n; j++) {
    const denom = S[j] * S[j] + lambda;
    if (denom > 1e-15) {
      const coeff = S[j] * Utb[j] / denom;
      for (let i = 0; i < n; i++) x[i] += Vt[j][i] * coeff;
    }
  }
  return Array.from(x);
}

// ── Least squares ────────────────────────────────────────────────────

/**
 * Solve Ax = b via normal equations with SVD
 */
function lstsq(A, b) {
  return tikhonov(A, b, 1e-10);
}

// ── PCA (Principal Component Analysis) ───────────────────────────────

/**
 * PCA via SVD on mean-centered data
 * Returns { components (eigenvectors), explainedVariance, mean }
 */
function pca(data, numComponents = 2) {
  const n = data.length;
  const d = data[0].length;
  // Compute mean
  const mean = new Float64Array(d);
  for (let i = 0; i < n; i++)
    for (let j = 0; j < d; j++) mean[j] += data[i][j] / n;
  // Center
  const centered = data.map(row => row.map((v, j) => v - mean[j]));
  // Covariance matrix
  const cov = zeros(d, d);
  for (let i = 0; i < d; i++)
    for (let j = 0; j < d; j++) {
      let s = 0;
      for (let k = 0; k < n; k++) s += centered[k][i] * centered[k][j];
      cov[i][j] = s / (n - 1);
    }
  // Eigendecomposition via SVD
  const { S, Vt } = svd(cov);
  const totalVariance = S.reduce((a, b) => a + b, 0);
  const components = [];
  for (let k = 0; k < Math.min(numComponents, d); k++) {
    components.push(Array.from(Vt[k]));
  }
  const explainedVariance = S.slice(0, numComponents).map(s => s / (totalVariance || 1));
  return { components, explainedVariance, mean: Array.from(mean) };
}

module.exports = {
  zeros, identity, transpose, matMul, dot, norm, vecSub, vecAdd, vecScale,
  svd, eigenDominant, cholesky, tikhonov, lstsq, pca
};
