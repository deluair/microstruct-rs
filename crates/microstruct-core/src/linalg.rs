//! Pure-Rust dense `f64` linear algebra primitives for VECM, Information Shares, and MLE Hessians.
//!
//! Includes Householder QR least squares, LU decomposition with partial pivoting, lower-triangular
//! Cholesky factorization, cyclic Jacobi symmetric eigendecomposition, and unconstrained BFGS
//! optimization with Armijo backtracking line search and curvature-safeguarded updates.

use crate::error::{MicrostructError, Result};

/// Dense row-major `f64` matrix.
#[derive(Debug, Clone, PartialEq)]
pub struct Matrix {
    rows: usize,
    cols: usize,
    data: Vec<f64>,
}

/// Result of LU factorization with partial pivoting: `P * A = L * U`.
#[derive(Debug, Clone)]
pub struct LuDecomposition {
    /// Combined `L` (unit lower-triangular) and `U` (upper-triangular) storage.
    pub lu: Matrix,
    /// Row permutation vector of length `n`.
    pub pivot: Vec<usize>,
    /// Sign of the row permutation (`+1.0` or `-1.0`).
    pub pivot_sign: f64,
}

impl LuDecomposition {
    /// Solves `A * x = b` using the precomputed LU factorization.
    pub fn solve(&self, b: &[f64]) -> Result<Vec<f64>> {
        let n = self.lu.rows;
        if b.len() != n {
            return Err(MicrostructError::DimensionMismatch {
                expected: format!("length {n}"),
                actual: format!("length {}", b.len()),
                context: "LuDecomposition::solve",
            });
        }
        for (idx, &v) in b.iter().enumerate() {
            if !v.is_finite() {
                return Err(MicrostructError::NonFiniteValue {
                    context: "LuDecomposition::solve",
                    index: Some(idx),
                });
            }
        }
        let mut y = vec![0.0; n];
        for i in 0..n {
            let mut sum = b[self.pivot[i]];
            let mut comp = 0.0;
            for (j, &yj) in y.iter().enumerate().take(i) {
                let term = -self.lu.data[i * n + j] * yj;
                let t = sum + term;
                if sum.abs() >= term.abs() {
                    comp += (sum - t) + term;
                } else {
                    comp += (term - t) + sum;
                }
                sum = t;
            }
            y[i] = sum + comp;
        }

        let mut x = vec![0.0; n];
        for i in (0..n).rev() {
            let mut sum = y[i];
            let mut comp = 0.0;
            for (j, &xj) in x.iter().enumerate().take(n).skip(i + 1) {
                let term = -self.lu.data[i * n + j] * xj;
                let t = sum + term;
                if sum.abs() >= term.abs() {
                    comp += (sum - t) + term;
                } else {
                    comp += (term - t) + sum;
                }
                sum = t;
            }
            let diag = self.lu.data[i * n + i];
            if diag == 0.0 || !diag.is_finite() {
                return Err(MicrostructError::SingularMatrix {
                    context: "LuDecomposition::solve",
                });
            }
            x[i] = (sum + comp) / diag;
        }
        Ok(x)
    }
}

/// Result of thin Householder QR factorization `A = Q * R` (`m >= n`).
#[derive(Debug, Clone)]
pub struct QrDecomposition {
    /// Orthonormal matrix `Q` of shape `m x n`.
    pub q: Matrix,
    /// Upper-triangular matrix `R` of shape `n x n`.
    pub r: Matrix,
}

/// Result of symmetric eigendecomposition `A = V * diag(eigenvalues) * V^T`.
#[derive(Debug, Clone)]
pub struct SymmetricEigen {
    /// Eigenvalues sorted in descending order.
    pub eigenvalues: Vec<f64>,
    /// Matrix whose columns are unit-norm eigenvectors corresponding to `eigenvalues`.
    pub eigenvectors: Matrix,
}

/// Configuration for unconstrained BFGS minimization with Armijo backtracking line search.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BfgsConfig {
    /// Maximum number of BFGS iterations.
    pub max_iter: usize,
    /// Stopping tolerance on the infinity norm of the gradient.
    pub grad_tol: f64,
    /// Relative function improvement tolerance.
    pub rel_tol: f64,
    /// Armijo sufficient decrease constant (`c1`, default `1e-4`).
    pub c1: f64,
    /// Reserved curvature parameter (`c2`, default `0.9`; updates enforce `s^T y > 1e-14 ||s|| ||y||`).
    pub c2: f64,
    /// Maximum line-search step reductions per iteration.
    pub max_line_search: usize,
}

impl Default for BfgsConfig {
    fn default() -> Self {
        Self {
            max_iter: 500,
            grad_tol: 1e-10,
            rel_tol: 1e-13,
            c1: 1e-4,
            c2: 0.9,
            max_line_search: 40,
        }
    }
}

/// Result of unconstrained BFGS minimization.
#[derive(Debug, Clone)]
pub struct BfgsResult {
    /// Optimal point found.
    pub x: Vec<f64>,
    /// Objective function value at `x`.
    pub f_val: f64,
    /// Gradient vector at `x`.
    pub grad: Vec<f64>,
    /// Infinity norm of `grad`.
    pub grad_inf_norm: f64,
    /// Number of BFGS iterations executed.
    pub iterations: usize,
    /// Whether convergence tolerances were satisfied.
    pub converged: bool,
}

impl Matrix {
    /// Creates an `rows x cols` matrix filled with zeros.
    pub fn zeros(rows: usize, cols: usize) -> Self {
        Self {
            rows,
            cols,
            data: vec![0.0; rows.saturating_mul(cols)],
        }
    }

    /// Creates an `n x n` identity matrix.
    pub fn identity(n: usize) -> Self {
        let mut m = Self::zeros(n, n);
        for i in 0..n {
            m.data[i * n + i] = 1.0;
        }
        m
    }

    /// Constructs a matrix from a flat row-major buffer, validating exact length `rows * cols`.
    pub fn from_row_major(rows: usize, cols: usize, data: Vec<f64>) -> Result<Self> {
        let expected = rows
            .checked_mul(cols)
            .ok_or_else(|| MicrostructError::InvalidInput {
                context: "Matrix::from_row_major",
                detail: format!("matrix dimensions overflow usize: {rows} x {cols}"),
            })?;
        if data.len() != expected {
            return Err(MicrostructError::DimensionMismatch {
                expected: format!("{rows} x {cols} ({expected} elements)"),
                actual: format!("{} elements", data.len()),
                context: "Matrix::from_row_major",
            });
        }
        Ok(Self { rows, cols, data })
    }

    /// Returns the number of rows.
    pub fn rows(&self) -> usize {
        self.rows
    }

    /// Returns the number of columns.
    pub fn cols(&self) -> usize {
        self.cols
    }

    /// Returns the underlying row-major slice.
    pub fn as_slice(&self) -> &[f64] {
        &self.data
    }

    /// Returns the element at `(row, col)` with bounds validation.
    pub fn get(&self, row: usize, col: usize) -> Result<f64> {
        if row >= self.rows || col >= self.cols {
            return Err(MicrostructError::DimensionMismatch {
                expected: format!("row < {}, col < {}", self.rows, self.cols),
                actual: format!("({row}, {col})"),
                context: "Matrix::get",
            });
        }
        Ok(self.data[row * self.cols + col])
    }

    /// Sets the element at `(row, col)` with bounds validation.
    pub fn set(&mut self, row: usize, col: usize, value: f64) -> Result<()> {
        if row >= self.rows || col >= self.cols {
            return Err(MicrostructError::DimensionMismatch {
                expected: format!("row < {}, col < {}", self.rows, self.cols),
                actual: format!("({row}, {col})"),
                context: "Matrix::set",
            });
        }
        self.data[row * self.cols + col] = value;
        Ok(())
    }

    /// Returns the transpose `A^T`.
    pub fn transpose(&self) -> Self {
        let mut out = Self::zeros(self.cols, self.rows);
        for i in 0..self.rows {
            for j in 0..self.cols {
                out.data[j * self.rows + i] = self.data[i * self.cols + j];
            }
        }
        out
    }

    /// Computes the symmetric Gram matrix `self^T * self` (`cols x cols`) directly without
    /// transposing `self`, using a single reusable triangular workspace buffer and 4-row
    /// cache-blocked outer-product accumulation folded into Neumaier compensation.
    pub fn gram_ata(&self) -> Self {
        const BLOCK: usize = 256;
        let m = self.rows;
        let n = self.cols;
        let mut out = Self::zeros(n, n);
        if m == 0 || n == 0 {
            return out;
        }
        let tri_len = n * (n + 1) / 2;
        // Single contiguous allocation for (sum, comp, blk) instead of 6 separate Vecs.
        let mut scratch = vec![0.0; tri_len * 3];
        let (sum, rest) = scratch.split_at_mut(tri_len);
        let (comp, blk) = rest.split_at_mut(tri_len);

        let mut row = 0usize;
        while row < m {
            let block_end = (row + BLOCK).min(m);
            blk.fill(0.0);

            let mut r = row;
            while r + 4 <= block_end {
                let r0 = &self.data[r * n..(r + 1) * n];
                let r1 = &self.data[(r + 1) * n..(r + 2) * n];
                let r2 = &self.data[(r + 2) * n..(r + 3) * n];
                let r3 = &self.data[(r + 3) * n..(r + 4) * n];
                let mut idx = 0usize;
                for i in 0..n {
                    let a0 = r0[i];
                    let a1 = r1[i];
                    let a2 = r2[i];
                    let a3 = r3[i];
                    let mut j = i;
                    while j + 4 <= n {
                        blk[idx] += a0 * r0[j] + a1 * r1[j] + a2 * r2[j] + a3 * r3[j];
                        blk[idx + 1] +=
                            a0 * r0[j + 1] + a1 * r1[j + 1] + a2 * r2[j + 1] + a3 * r3[j + 1];
                        blk[idx + 2] +=
                            a0 * r0[j + 2] + a1 * r1[j + 2] + a2 * r2[j + 2] + a3 * r3[j + 2];
                        blk[idx + 3] +=
                            a0 * r0[j + 3] + a1 * r1[j + 3] + a2 * r2[j + 3] + a3 * r3[j + 3];
                        idx += 4;
                        j += 4;
                    }
                    while j < n {
                        blk[idx] += a0 * r0[j] + a1 * r1[j] + a2 * r2[j] + a3 * r3[j];
                        idx += 1;
                        j += 1;
                    }
                }
                r += 4;
            }
            while r < block_end {
                let rr = &self.data[r * n..(r + 1) * n];
                let mut idx = 0usize;
                for i in 0..n {
                    let ai = rr[i];
                    for &rj in &rr[i..n] {
                        blk[idx] += ai * rj;
                        idx += 1;
                    }
                }
                r += 1;
            }

            for idx in 0..tri_len {
                let bsum = blk[idx];
                let s = sum[idx];
                let t = s + bsum;
                if s.abs() >= bsum.abs() {
                    comp[idx] += (s - t) + bsum;
                } else {
                    comp[idx] += (bsum - t) + s;
                }
                sum[idx] = t;
            }
            row = block_end;
        }

        let mut idx = 0usize;
        for i in 0..n {
            for j in i..n {
                let val = sum[idx] + comp[idx];
                out.data[i * n + j] = val;
                out.data[j * n + i] = val;
                idx += 1;
            }
        }
        out
    }

    /// Matrix multiplication `self * rhs` using cache-blocked `i-k-j` tiles (`BM=64, BK=64, BN=64`)
    /// with 4x-unrolled FMA-friendly inner loops and block-level Neumaier compensation.
    pub fn matmul(&self, rhs: &Self) -> Result<Self> {
        if self.cols != rhs.rows {
            return Err(MicrostructError::DimensionMismatch {
                expected: format!("rhs rows == {}", self.cols),
                actual: format!("rhs rows == {}", rhs.rows),
                context: "Matrix::matmul",
            });
        }
        let m = self.rows;
        let k = self.cols;
        let n = rhs.cols;
        let mut out = Self::zeros(m, n);
        if m == 0 || k == 0 || n == 0 {
            return Ok(out);
        }

        // Fast direct i-k-j path for small matrices (avoids block buffer overhead).
        if m.saturating_mul(k).saturating_mul(n) <= 4_096 {
            for i in 0..m {
                let a_row = &self.data[i * k..(i + 1) * k];
                let c_row = &mut out.data[i * n..(i + 1) * n];
                for (kk, &aik) in a_row.iter().enumerate() {
                    if aik == 0.0 {
                        continue;
                    }
                    let b_row = &rhs.data[kk * n..(kk + 1) * n];
                    let mut j = 0usize;
                    while j + 4 <= n {
                        c_row[j] += aik * b_row[j];
                        c_row[j + 1] += aik * b_row[j + 1];
                        c_row[j + 2] += aik * b_row[j + 2];
                        c_row[j + 3] += aik * b_row[j + 3];
                        j += 4;
                    }
                    while j < n {
                        c_row[j] += aik * b_row[j];
                        j += 1;
                    }
                }
            }
            return Ok(out);
        }

        const BM: usize = 64;
        const BK: usize = 64;
        const BN: usize = 64;
        let mut comp = vec![0.0; m * n];
        let mut tile = vec![0.0; BM * BN];

        let mut i0 = 0usize;
        while i0 < m {
            let i_end = (i0 + BM).min(m);
            let bm_eff = i_end - i0;
            let mut j0 = 0usize;
            while j0 < n {
                let j_end = (j0 + BN).min(n);
                let bn_eff = j_end - j0;
                let mut k0 = 0usize;
                while k0 < k {
                    let k_end = (k0 + BK).min(k);
                    tile[..bm_eff * bn_eff].fill(0.0);
                    for ii in 0..bm_eff {
                        let a_row = &self.data[(i0 + ii) * k..];
                        let t_row = &mut tile[ii * bn_eff..(ii + 1) * bn_eff];
                        for (kk, &aik) in a_row.iter().enumerate().take(k_end).skip(k0) {
                            if aik == 0.0 {
                                continue;
                            }
                            let b_slice = &rhs.data[kk * n + j0..kk * n + j_end];
                            let mut jj = 0usize;
                            while jj + 4 <= bn_eff {
                                t_row[jj] += aik * b_slice[jj];
                                t_row[jj + 1] += aik * b_slice[jj + 1];
                                t_row[jj + 2] += aik * b_slice[jj + 2];
                                t_row[jj + 3] += aik * b_slice[jj + 3];
                                jj += 4;
                            }
                            while jj < bn_eff {
                                t_row[jj] += aik * b_slice[jj];
                                jj += 1;
                            }
                        }
                    }
                    // Fold L1-resident tile into Neumaier compensated output matrix.
                    for ii in 0..bm_eff {
                        let base = (i0 + ii) * n + j0;
                        let t_row = &tile[ii * bn_eff..(ii + 1) * bn_eff];
                        for jj in 0..bn_eff {
                            let bsum = t_row[jj];
                            let s = out.data[base + jj];
                            let t = s + bsum;
                            if s.abs() >= bsum.abs() {
                                comp[base + jj] += (s - t) + bsum;
                            } else {
                                comp[base + jj] += (bsum - t) + s;
                            }
                            out.data[base + jj] = t;
                        }
                    }
                    k0 = k_end;
                }
                j0 = j_end;
            }
            i0 = i_end;
        }
        for (o, c) in out.data.iter_mut().zip(comp.iter()) {
            *o += *c;
        }
        Ok(out)
    }

    /// Matrix-vector multiplication `self * x`.
    pub fn matvec(&self, x: &[f64]) -> Result<Vec<f64>> {
        if self.cols != x.len() {
            return Err(MicrostructError::DimensionMismatch {
                expected: format!("length {}", self.cols),
                actual: format!("length {}", x.len()),
                context: "Matrix::matvec",
            });
        }
        let mut out = Vec::with_capacity(self.rows);
        for i in 0..self.rows {
            let row = &self.data[i * self.cols..(i + 1) * self.cols];
            out.push(dot_unrolled4_compensated(row, x));
        }
        Ok(out)
    }

    /// Computes lower-triangular Cholesky factor `L` such that `self = L * L^T`.
    pub fn cholesky_lower(&self) -> Result<Self> {
        if self.rows != self.cols || self.rows == 0 {
            return Err(MicrostructError::DimensionMismatch {
                expected: "non-empty square matrix".to_string(),
                actual: format!("{} x {}", self.rows, self.cols),
                context: "Matrix::cholesky_lower",
            });
        }
        let n = self.rows;
        for (idx, &v) in self.data.iter().enumerate() {
            if !v.is_finite() {
                return Err(MicrostructError::NonFiniteValue {
                    context: "Matrix::cholesky_lower",
                    index: Some(idx),
                });
            }
        }
        // Check scale-invariant relative symmetry.
        let mut scale = 0.0_f64;
        for &v in &self.data {
            scale = scale.max(v.abs());
        }
        if scale == 0.0 {
            return Err(MicrostructError::NotPositiveDefinite {
                context: "Matrix::cholesky_lower",
            });
        }
        let sym_tol = 1e-8 * scale;
        for i in 0..n {
            for j in (i + 1)..n {
                if (self.data[i * n + j] - self.data[j * n + i]).abs() > sym_tol {
                    return Err(MicrostructError::NotPositiveDefinite {
                        context: "Matrix::cholesky_lower",
                    });
                }
            }
        }

        let mut l = Self::zeros(n, n);
        for i in 0..n {
            for j in 0..=i {
                let mut sum = 0.0;
                let mut comp = 0.0;
                for k in 0..j {
                    let prod = l.data[i * n + k] * l.data[j * n + k];
                    let t = sum + prod;
                    if sum.abs() >= prod.abs() {
                        comp += (sum - t) + prod;
                    } else {
                        comp += (prod - t) + sum;
                    }
                    sum = t;
                }
                let s = sum + comp;
                if i == j {
                    let diag = self.data[i * n + i] - s;
                    if !diag.is_finite() || diag <= 0.0 {
                        return Err(MicrostructError::NotPositiveDefinite {
                            context: "Matrix::cholesky_lower",
                        });
                    }
                    l.data[i * n + i] = diag.sqrt();
                } else {
                    let a_ij = 0.5 * (self.data[i * n + j] + self.data[j * n + i]);
                    l.data[i * n + j] = (a_ij - s) / l.data[j * n + j];
                }
            }
        }
        Ok(l)
    }

    /// Computes LU decomposition with partial pivoting.
    pub fn lu_decompose(&self) -> Result<LuDecomposition> {
        if self.rows != self.cols || self.rows == 0 {
            return Err(MicrostructError::DimensionMismatch {
                expected: "non-empty square matrix".to_string(),
                actual: format!("{} x {}", self.rows, self.cols),
                context: "Matrix::lu_decompose",
            });
        }
        let n = self.rows;
        let mut norm_inf = 0.0_f64;
        for (idx, &v) in self.data.iter().enumerate() {
            if !v.is_finite() {
                return Err(MicrostructError::NonFiniteValue {
                    context: "Matrix::lu_decompose",
                    index: Some(idx),
                });
            }
            norm_inf = norm_inf.max(v.abs());
        }
        if norm_inf == 0.0 {
            return Err(MicrostructError::SingularMatrix {
                context: "Matrix::lu_decompose",
            });
        }
        let pivot_tol = 1e-15 * norm_inf;

        let mut lu = self.clone();
        let mut pivot: Vec<usize> = (0..n).collect();
        let mut pivot_sign = 1.0;

        for k in 0..n {
            let mut max_row = k;
            let mut max_val = lu.data[k * n + k].abs();
            for r in (k + 1)..n {
                let v = lu.data[r * n + k].abs();
                if v > max_val {
                    max_val = v;
                    max_row = r;
                }
            }
            if max_val <= pivot_tol {
                return Err(MicrostructError::SingularMatrix {
                    context: "Matrix::lu_decompose",
                });
            }
            if max_row != k {
                for c in 0..n {
                    lu.data.swap(k * n + c, max_row * n + c);
                }
                pivot.swap(k, max_row);
                pivot_sign = -pivot_sign;
            }
            let piv = lu.data[k * n + k];
            for i in (k + 1)..n {
                let mult = lu.data[i * n + k] / piv;
                lu.data[i * n + k] = mult;
                for j in (k + 1)..n {
                    lu.data[i * n + j] -= mult * lu.data[k * n + j];
                }
            }
        }

        Ok(LuDecomposition {
            lu,
            pivot,
            pivot_sign,
        })
    }

    /// Solves the square linear system `self * x = b` via LU decomposition with partial pivoting.
    pub fn solve_vec(&self, b: &[f64]) -> Result<Vec<f64>> {
        let lu = self.lu_decompose()?;
        lu.solve(b)
    }

    /// Computes the matrix inverse `self^{-1}` via LU decomposition with partial pivoting.
    pub fn invert(&self) -> Result<Self> {
        let lu = self.lu_decompose()?;
        let n = self.rows;
        let mut inv = Self::zeros(n, n);
        let mut rhs = vec![0.0; n];
        for j in 0..n {
            rhs[j] = 1.0;
            let col = lu.solve(&rhs)?;
            rhs[j] = 0.0;
            for (i, &val) in col.iter().enumerate().take(n) {
                inv.data[i * n + j] = val;
            }
        }
        Ok(inv)
    }

    /// Computes the matrix inverse `self^{-1}` for a symmetric positive-definite matrix via
    /// Cholesky factorization (`self = L * L^T`, `self^{-1} = (L^{-1})^T * L^{-1}`).
    ///
    /// Guarantees exact symmetry and avoids scale-dependent global LU pivot rejection on
    /// multi-scale Fisher information and covariance matrices.
    pub fn invert_spd(&self) -> Result<Self> {
        let l = self.cholesky_lower()?;
        let n = l.rows;
        let mut l_inv = Self::zeros(n, n);
        for j in 0..n {
            let l_jj = l.data[j * n + j];
            l_inv.data[j * n + j] = 1.0 / l_jj;
            for i in (j + 1)..n {
                let mut sum = 0.0;
                let mut comp = 0.0;
                for k in j..i {
                    let term = -l.data[i * n + k] * l_inv.data[k * n + j];
                    let t = sum + term;
                    if sum.abs() >= term.abs() {
                        comp += (sum - t) + term;
                    } else {
                        comp += (term - t) + sum;
                    }
                    sum = t;
                }
                l_inv.data[i * n + j] = (sum + comp) / l.data[i * n + i];
            }
        }
        // inv = L_inv^T * L_inv (lower-triangular L_inv means row i starts at k = max(i, j)).
        let mut inv = Self::zeros(n, n);
        for i in 0..n {
            for j in i..n {
                let mut sum = 0.0;
                let mut comp = 0.0;
                for k in j..n {
                    let term = l_inv.data[k * n + i] * l_inv.data[k * n + j];
                    let t = sum + term;
                    if sum.abs() >= term.abs() {
                        comp += (sum - t) + term;
                    } else {
                        comp += (term - t) + sum;
                    }
                    sum = t;
                }
                let val = sum + comp;
                if !val.is_finite() {
                    return Err(MicrostructError::NumericalInstability {
                        context: "Matrix::invert_spd",
                        detail: "non-finite entry in Cholesky inverse".to_string(),
                    });
                }
                inv.data[i * n + j] = val;
                inv.data[j * n + i] = val;
            }
        }
        Ok(inv)
    }

    /// Computes `ln det(self)` for a symmetric positive-definite matrix via Cholesky factorization.
    pub fn log_det_spd(&self) -> Result<f64> {
        let l = self.cholesky_lower()?;
        let n = l.rows;
        let mut sum = 0.0;
        for i in 0..n {
            sum += l.data[i * n + i].ln();
        }
        Ok(2.0 * sum)
    }

    /// Solves the multi-response OLS problem `min_B ||self * B - rhs||_F` via Householder QR
    /// using contiguous column-major flat buffers and 4x-unrolled SIMD dot/AXPY kernels.
    pub fn qr_ols(&self, rhs: &Self) -> Result<Self> {
        let m = self.rows;
        let p = self.cols;
        if m < p || p == 0 {
            return Err(MicrostructError::DimensionMismatch {
                expected: "rows >= cols > 0".to_string(),
                actual: format!("{m} x {p}"),
                context: "Matrix::qr_ols",
            });
        }
        if rhs.rows != m {
            return Err(MicrostructError::DimensionMismatch {
                expected: format!("rhs rows == {m}"),
                actual: format!("rhs rows == {}", rhs.rows),
                context: "Matrix::qr_ols",
            });
        }
        for (idx, &v) in self.data.iter().enumerate() {
            if !v.is_finite() {
                return Err(MicrostructError::NonFiniteValue {
                    context: "Matrix::qr_ols",
                    index: Some(idx),
                });
            }
        }
        for (idx, &v) in rhs.data.iter().enumerate() {
            if !v.is_finite() {
                return Err(MicrostructError::NonFiniteValue {
                    context: "Matrix::qr_ols",
                    index: Some(idx),
                });
            }
        }

        let k_rhs = rhs.cols;
        // Transpose once to contiguous column-major flat buffers so Householder operations
        // stream unit-stride slices with 4-column cache-blocked reflector application.
        let mut r_cols = vec![0.0; p * m];
        for i in 0..m {
            let row = &self.data[i * p..(i + 1) * p];
            for j in 0..p {
                r_cols[j * m + i] = row[j];
            }
        }
        let mut qty_cols = vec![0.0; k_rhs * m];
        for i in 0..m {
            let row = &rhs.data[i * k_rhs..(i + 1) * k_rhs];
            for j in 0..k_rhs {
                qty_cols[j * m + i] = row[j];
            }
        }
        let mut r_diag = vec![0.0; p];

        for k in 0..p {
            let (left, right) = r_cols.split_at_mut((k + 1) * m);
            let col_k = &mut left[k * m + k..(k + 1) * m];

            let mut max_abs = 0.0_f64;
            for &val in col_k.iter() {
                max_abs = max_abs.max(val.abs());
            }
            if max_abs == 0.0 {
                return Err(MicrostructError::SingularMatrix {
                    context: "Matrix::qr_ols",
                });
            }
            let inv_max = 1.0 / max_abs;
            for val in col_k.iter_mut() {
                *val *= inv_max;
            }
            let ss = dot_unrolled4_compensated(col_k, col_k);
            let norm_scaled = ss.sqrt();
            let x0_scaled = col_k[0];
            let alpha_scaled = if x0_scaled >= 0.0 {
                -norm_scaled
            } else {
                norm_scaled
            };
            let v0_scaled = x0_scaled - alpha_scaled;
            r_diag[k] = alpha_scaled * max_abs;

            let tail_sq = dot_unrolled4_compensated(&col_k[1..], &col_k[1..]);
            let v_norm_sq = v0_scaled * v0_scaled + tail_sq;
            col_k[0] = v0_scaled;
            if v_norm_sq == 0.0 {
                continue;
            }
            let beta = 2.0 / v_norm_sq;
            let v_slice: &[f64] = &*col_k;

            // Apply reflector to remaining columns j = (k + 1)..p in 4-column cache-blocked tiles.
            apply_householder_to_cols_tiled(m, k, p - k - 1, beta, v_slice, right);
            // Apply reflector to RHS columns in 4-column cache-blocked tiles.
            apply_householder_to_cols_tiled(m, k, k_rhs, beta, v_slice, &mut qty_cols);
        }

        // Scale-invariant rank check via diagonal of R.
        let mut r_diag_max = 0.0_f64;
        for &d in &r_diag {
            r_diag_max = r_diag_max.max(d.abs());
        }
        let rank_tol = 1e-12 * r_diag_max;
        for &d in &r_diag {
            if !d.is_finite() || d.abs() <= rank_tol {
                return Err(MicrostructError::SingularMatrix {
                    context: "Matrix::qr_ols",
                });
            }
        }

        // Back-substitution R * B = (Q^T Y)[0..p, :].
        let mut b = Self::zeros(p, k_rhs);
        for col in 0..k_rhs {
            let qty_col = &qty_cols[col * m..col * m + p];
            for i in (0..p).rev() {
                let mut sum = qty_col[i];
                let mut comp = 0.0;
                for j in (i + 1)..p {
                    let r_ij = r_cols[j * m + i];
                    let term = -r_ij * b.data[j * k_rhs + col];
                    let t = sum + term;
                    if sum.abs() >= term.abs() {
                        comp += (sum - t) + term;
                    } else {
                        comp += (term - t) + sum;
                    }
                    sum = t;
                }
                b.data[i * k_rhs + col] = (sum + comp) / r_diag[i];
            }
        }
        Ok(b)
    }

    /// Computes thin Householder QR factorization `self = Q * R` using flat contiguous buffers.
    pub fn qr_decompose(&self) -> Result<QrDecomposition> {
        let m = self.rows;
        let n = self.cols;
        if m < n || n == 0 {
            return Err(MicrostructError::DimensionMismatch {
                expected: "rows >= cols > 0".to_string(),
                actual: format!("{m} x {n}"),
                context: "Matrix::qr_decompose",
            });
        }
        for (idx, &v) in self.data.iter().enumerate() {
            if !v.is_finite() {
                return Err(MicrostructError::NonFiniteValue {
                    context: "Matrix::qr_decompose",
                    index: Some(idx),
                });
            }
        }

        // Flat column-major buffer: strict upper triangle holds R, lower triangle holds Householder v_k.
        let mut work_cols = vec![0.0; n * m];
        for i in 0..m {
            let row = &self.data[i * n..(i + 1) * n];
            for j in 0..n {
                work_cols[j * m + i] = row[j];
            }
        }
        let mut r_diag = vec![0.0; n];
        let mut betas = vec![0.0; n];

        for k in 0..n {
            let (left, right) = work_cols.split_at_mut((k + 1) * m);
            let col_k = &mut left[k * m + k..(k + 1) * m];

            let mut max_abs = 0.0_f64;
            for &val in col_k.iter() {
                max_abs = max_abs.max(val.abs());
            }
            if max_abs == 0.0 {
                r_diag[k] = 0.0;
                betas[k] = 0.0;
                continue;
            }
            let inv_max = 1.0 / max_abs;
            for val in col_k.iter_mut() {
                *val *= inv_max;
            }
            let ss = dot_unrolled4_compensated(col_k, col_k);
            let norm_scaled = ss.sqrt();
            let x0_scaled = col_k[0];
            let alpha_scaled = if x0_scaled >= 0.0 {
                -norm_scaled
            } else {
                norm_scaled
            };
            let v0_scaled = x0_scaled - alpha_scaled;
            r_diag[k] = alpha_scaled * max_abs;

            let tail_sq = dot_unrolled4_compensated(&col_k[1..], &col_k[1..]);
            let v_norm_sq = v0_scaled * v0_scaled + tail_sq;
            col_k[0] = v0_scaled;
            let beta = if v_norm_sq > 0.0 {
                2.0 / v_norm_sq
            } else {
                0.0
            };
            betas[k] = beta;

            if beta > 0.0 {
                let v_slice: &[f64] = &*col_k;
                apply_householder_to_cols_tiled(m, k, n - k - 1, beta, v_slice, right);
            }
        }

        // Extract upper triangular R (n x n).
        let mut r = Self::zeros(n, n);
        for j in 0..n {
            for i in 0..j {
                r.data[i * n + j] = work_cols[j * m + i];
            }
            r.data[j * n + j] = r_diag[j];
        }

        // Accumulate thin Q (m x n) in column-major order, then transpose once to row-major.
        let mut q_cols = vec![0.0; n * m];
        for j in 0..n {
            q_cols[j * m + j] = 1.0;
        }
        for k in (0..n).rev() {
            let beta = betas[k];
            if beta == 0.0 {
                continue;
            }
            let v_slice = &work_cols[k * m + k..(k + 1) * m];
            apply_householder_to_cols_tiled(m, k, n - k, beta, v_slice, &mut q_cols[k * m..]);
        }
        let mut q_data = vec![0.0; m * n];
        for j in 0..n {
            let col = &q_cols[j * m..(j + 1) * m];
            for i in 0..m {
                q_data[i * n + j] = col[i];
            }
        }
        let q = Self {
            rows: m,
            cols: n,
            data: q_data,
        };

        Ok(QrDecomposition { q, r })
    }

    /// Computes eigenvalues and eigenvectors of a real symmetric matrix via cyclic Jacobi rotations.
    pub fn jacobi_symmetric_eigen(&self, max_sweeps: usize, tol: f64) -> Result<SymmetricEigen> {
        if self.rows != self.cols || self.rows == 0 {
            return Err(MicrostructError::DimensionMismatch {
                expected: "non-empty square matrix".to_string(),
                actual: format!("{} x {}", self.rows, self.cols),
                context: "Matrix::jacobi_symmetric_eigen",
            });
        }
        let n = self.rows;
        for (idx, &v) in self.data.iter().enumerate() {
            if !v.is_finite() {
                return Err(MicrostructError::NonFiniteValue {
                    context: "Matrix::jacobi_symmetric_eigen",
                    index: Some(idx),
                });
            }
        }

        // Validate scale-invariant symmetry on the raw matrix before symmetrizing.
        let mut raw_max = 0.0_f64;
        for &v in &self.data {
            raw_max = raw_max.max(v.abs());
        }
        if raw_max > 0.0 {
            let sym_tol = 1e-8 * raw_max;
            for i in 0..n {
                for j in (i + 1)..n {
                    if (self.data[i * n + j] - self.data[j * n + i]).abs() > sym_tol {
                        return Err(MicrostructError::InvalidInput {
                            context: "Matrix::jacobi_symmetric_eigen",
                            detail: format!(
                                "matrix is not symmetric at ({i}, {j}): {} vs {}",
                                self.data[i * n + j],
                                self.data[j * n + i]
                            ),
                        });
                    }
                }
            }
        }

        // Symmetrize after checking near-symmetry, scaling by raw_max to prevent frob_sq
        // overflow (>1e154) or underflow (<1e-154).
        let mut a = Self::zeros(n, n);
        let inv_raw = if raw_max > 0.0 { 1.0 / raw_max } else { 0.0 };
        let mut frob_sq_scaled = 0.0;
        for i in 0..n {
            let d_ii = self.data[i * n + i];
            a.data[i * n + i] = d_ii;
            let ds = d_ii * inv_raw;
            frob_sq_scaled += ds * ds;
            for j in (i + 1)..n {
                let avg = 0.5 * (self.data[i * n + j] + self.data[j * n + i]);
                a.data[i * n + j] = avg;
                a.data[j * n + i] = avg;
                let as_ = avg * inv_raw;
                frob_sq_scaled += 2.0 * as_ * as_;
            }
        }
        let scale = raw_max * frob_sq_scaled.sqrt();

        let mut v = Self::identity(n);
        if n == 1 || scale == 0.0 {
            let eigenvalues = (0..n).map(|i| a.data[i * n + i]).collect();
            return Ok(SymmetricEigen {
                eigenvalues,
                eigenvectors: v,
            });
        }

        let inv_scale = 1.0 / scale;
        let threshold_scaled = tol.max(1e-15);
        let mut converged = false;

        for _sweep in 0..max_sweeps {
            let mut off_sq_scaled = 0.0;
            for i in 0..n {
                for j in (i + 1)..n {
                    let x = a.data[i * n + j] * inv_scale;
                    off_sq_scaled += 2.0 * x * x;
                }
            }
            if off_sq_scaled.sqrt() <= threshold_scaled {
                converged = true;
                break;
            }

            for p in 0..n {
                for q in (p + 1)..n {
                    let apq = a.data[p * n + q];
                    if apq.abs() <= 1e-16 * scale {
                        continue;
                    }
                    let app = a.data[p * n + p];
                    let aqq = a.data[q * n + q];
                    let tau = (aqq - app) / (2.0 * apq);
                    let t = if tau >= 0.0 {
                        1.0 / (tau + tau.hypot(1.0))
                    } else {
                        -1.0 / (-tau + tau.hypot(1.0))
                    };
                    let c = 1.0 / t.hypot(1.0);
                    let s = t * c;

                    a.data[p * n + p] = app - t * apq;
                    a.data[q * n + q] = aqq + t * apq;
                    a.data[p * n + q] = 0.0;
                    a.data[q * n + p] = 0.0;

                    for r in 0..n {
                        if r != p && r != q {
                            let arp = a.data[r * n + p];
                            let arq = a.data[r * n + q];
                            let new_rp = c * arp - s * arq;
                            let new_rq = s * arp + c * arq;
                            a.data[r * n + p] = new_rp;
                            a.data[p * n + r] = new_rp;
                            a.data[r * n + q] = new_rq;
                            a.data[q * n + r] = new_rq;
                        }
                    }

                    for r in 0..n {
                        let vrp = v.data[r * n + p];
                        let vrq = v.data[r * n + q];
                        v.data[r * n + p] = c * vrp - s * vrq;
                        v.data[r * n + q] = s * vrp + c * vrq;
                    }
                }
            }
        }

        if !converged {
            let mut off_sq_scaled = 0.0;
            for i in 0..n {
                for j in (i + 1)..n {
                    let x = a.data[i * n + j] * inv_scale;
                    off_sq_scaled += 2.0 * x * x;
                }
            }
            if off_sq_scaled.sqrt() > threshold_scaled {
                return Err(MicrostructError::ConvergenceFailure {
                    context: "Matrix::jacobi_symmetric_eigen",
                    iterations: max_sweeps,
                    detail: format!(
                        "off-diagonal Frobenius norm {:.3e} exceeded {:.3e}",
                        off_sq_scaled.sqrt() * scale,
                        threshold_scaled * scale
                    ),
                });
            }
        }

        // Sort eigenvalues descending and permute eigenvector columns.
        let mut order: Vec<usize> = (0..n).collect();
        order.sort_by(|&i, &j| {
            a.data[j * n + j]
                .partial_cmp(&a.data[i * n + i])
                .unwrap_or(std::cmp::Ordering::Equal)
        });

        let mut eigenvalues = Vec::with_capacity(n);
        let mut sorted_v = Self::zeros(n, n);
        for (new_col, &old_col) in order.iter().enumerate() {
            eigenvalues.push(a.data[old_col * n + old_col]);
            // Canonicalize sign: make entry of largest magnitude positive.
            let mut max_abs = -1.0_f64;
            let mut sign = 1.0_f64;
            for r in 0..n {
                let val = v.data[r * n + old_col];
                if val.abs() > max_abs {
                    max_abs = val.abs();
                    sign = if val < 0.0 { -1.0 } else { 1.0 };
                }
            }
            for r in 0..n {
                sorted_v.data[r * n + new_col] = sign * v.data[r * n + old_col];
            }
        }

        Ok(SymmetricEigen {
            eigenvalues,
            eigenvectors: sorted_v,
        })
    }

    /// Extracts a unit-norm left null-space vector `v` minimizing `||v^T * self||_2`.
    ///
    /// For `N x (N - 1)` matrices (the standard multi-venue VECM error-correction matrix `alpha`),
    /// uses exact analytical cofactors (`N = 2`) or scaled Householder QR (`N >= 3`) to avoid
    /// squaring the condition number via `A * A^T` and to verify rank `N - 1`.
    pub fn left_null_vector(&self) -> Result<Vec<f64>> {
        if self.rows < 2 || self.cols == 0 {
            return Err(MicrostructError::DimensionMismatch {
                expected: "rows >= 2 and cols >= 1".to_string(),
                actual: format!("{} x {}", self.rows, self.cols),
                context: "Matrix::left_null_vector",
            });
        }
        for (idx, &v) in self.data.iter().enumerate() {
            if !v.is_finite() {
                return Err(MicrostructError::NonFiniteValue {
                    context: "Matrix::left_null_vector",
                    index: Some(idx),
                });
            }
        }
        // Exact analytical solution for 2 x 1 matrix (standard 2-market VECM).
        if self.rows == 2 && self.cols == 1 {
            let a0 = self.data[0];
            let a1 = self.data[1];
            let norm = a0.hypot(a1);
            if norm == 0.0 {
                return Err(MicrostructError::DegenerateData {
                    context: "Matrix::left_null_vector",
                    detail: "matrix is identically zero; left null-space is not 1-dimensional"
                        .to_string(),
                });
            }
            return Ok(vec![a1 / norm, -a0 / norm]);
        }

        // Householder QR orthogonal complement for full-column-rank m x (m - 1) matrices:
        // avoids forming A * A^T (preserving kappa(A) instead of kappa(A)^2).
        if self.cols == self.rows - 1 {
            let m = self.rows;
            let n = self.cols;
            let mut work_cols = vec![0.0; n * m];
            for i in 0..m {
                let row = &self.data[i * n..(i + 1) * n];
                for j in 0..n {
                    work_cols[j * m + i] = row[j];
                }
            }
            let mut r_diag = vec![0.0; n];
            let mut betas = vec![0.0; n];

            for k in 0..n {
                let (left, right) = work_cols.split_at_mut((k + 1) * m);
                let col_k = &mut left[k * m + k..(k + 1) * m];
                let mut max_abs = 0.0_f64;
                for &val in col_k.iter() {
                    max_abs = max_abs.max(val.abs());
                }
                if max_abs == 0.0 {
                    return Err(MicrostructError::DegenerateData {
                        context: "Matrix::left_null_vector",
                        detail:
                            "matrix is zero or rank-deficient; left null-space is not 1-dimensional"
                                .to_string(),
                    });
                }
                let inv_max = 1.0 / max_abs;
                for val in col_k.iter_mut() {
                    *val *= inv_max;
                }
                let ss = dot_unrolled4_compensated(col_k, col_k);
                let norm_scaled = ss.sqrt();
                let x0_scaled = col_k[0];
                let alpha_scaled = if x0_scaled >= 0.0 {
                    -norm_scaled
                } else {
                    norm_scaled
                };
                let v0_scaled = x0_scaled - alpha_scaled;
                r_diag[k] = alpha_scaled * max_abs;

                let tail_sq = dot_unrolled4_compensated(&col_k[1..], &col_k[1..]);
                let v_norm_sq = v0_scaled * v0_scaled + tail_sq;
                col_k[0] = v0_scaled;
                let beta = if v_norm_sq > 0.0 {
                    2.0 / v_norm_sq
                } else {
                    0.0
                };
                betas[k] = beta;

                if beta > 0.0 {
                    let v_slice: &[f64] = &*col_k;
                    for j_off in 0..(n - k - 1) {
                        let target = &mut right[j_off * m + k..(j_off + 1) * m];
                        let tau = beta * dot_unrolled4_compensated(v_slice, target);
                        axpy_neg_unrolled4(tau, v_slice, target);
                    }
                }
            }

            let r_diag_max = r_diag.iter().fold(0.0_f64, |acc, &d| acc.max(d.abs()));
            if r_diag_max == 0.0 || r_diag.iter().any(|&d| d.abs() <= 1e-12 * r_diag_max) {
                return Err(MicrostructError::DegenerateData {
                    context: "Matrix::left_null_vector",
                    detail: "matrix is rank-deficient; left null-space is not 1-dimensional"
                        .to_string(),
                });
            }

            // Apply Householder reflectors in reverse to e_{m-1} to obtain the m-th column of Q.
            let mut v = vec![0.0; m];
            v[m - 1] = 1.0;
            for k in (0..n).rev() {
                let beta = betas[k];
                if beta == 0.0 {
                    continue;
                }
                let v_slice = &work_cols[k * m + k..(k + 1) * m];
                let tau = beta * dot_unrolled4_compensated(v_slice, &v[k..m]);
                axpy_neg_unrolled4(tau, v_slice, &mut v[k..m]);
            }

            let norm = dot_unrolled4_compensated(&v, &v).sqrt();
            if !norm.is_finite() || norm == 0.0 {
                return Err(MicrostructError::NumericalInstability {
                    context: "Matrix::left_null_vector",
                    detail: "extracted null vector has zero norm".to_string(),
                });
            }
            let mut max_abs = -1.0_f64;
            let mut sign = 1.0_f64;
            for &val in &v {
                if val.abs() > max_abs {
                    max_abs = val.abs();
                    sign = if val < 0.0 { -1.0 } else { 1.0 };
                }
            }
            for val in &mut v {
                *val = (sign * *val) / norm;
            }
            return Ok(v);
        }

        let at = self.transpose();
        let aat = self.matmul(&at)?;
        let eig = aat.jacobi_symmetric_eigen(250, 1e-14)?;
        if eig.eigenvalues[0] <= 0.0 {
            return Err(MicrostructError::DegenerateData {
                context: "Matrix::left_null_vector",
                detail: "matrix is identically zero; left null-space is not 1-dimensional"
                    .to_string(),
            });
        }
        let m = self.rows;
        let last_col = m - 1;
        let mut v = Vec::with_capacity(m);
        let mut norm_sq = 0.0;
        for r in 0..m {
            let val = eig.eigenvectors.data[r * m + last_col];
            v.push(val);
            norm_sq += val * val;
        }
        let norm = norm_sq.sqrt();
        if norm == 0.0 {
            return Err(MicrostructError::NumericalInstability {
                context: "Matrix::left_null_vector",
                detail: "extracted null vector has zero norm".to_string(),
            });
        }
        for val in &mut v {
            *val /= norm;
        }
        Ok(v)
    }
}

/// Applies a Householder reflector `(beta, v)` to `n_cols` contiguous column-major columns
/// (stride `m`, starting at row `k`) using 4-column cache-blocked tiles so `v` is loaded once
/// per 4 columns rather than once per column.
#[inline]
pub(crate) fn apply_householder_to_cols_tiled(
    m: usize,
    k: usize,
    n_cols: usize,
    beta: f64,
    v: &[f64],
    cols: &mut [f64],
) {
    const BLOCK: usize = 256;
    let len = v.len();
    let mut j = 0usize;
    let mut rem_slice = &mut cols[..n_cols * m];

    while j + 4 <= n_cols {
        let (c0_full, rest1) = rem_slice.split_at_mut(m);
        let (c1_full, rest2) = rest1.split_at_mut(m);
        let (c2_full, rest3) = rest2.split_at_mut(m);
        let (c3_full, rest4) = rest3.split_at_mut(m);
        let c0 = &mut c0_full[k..k + len];
        let c1 = &mut c1_full[k..k + len];
        let c2 = &mut c2_full[k..k + len];
        let c3 = &mut c3_full[k..k + len];

        let mut sum = [0.0_f64; 4];
        let mut comp = [0.0_f64; 4];
        let mut off = 0usize;
        while off < len {
            let end = (off + BLOCK).min(len);
            let mut s0 = 0.0;
            let mut s1 = 0.0;
            let mut s2 = 0.0;
            let mut s3 = 0.0;
            let mut i = off;
            while i + 2 <= end {
                let vi0 = v[i];
                let vi1 = v[i + 1];
                s0 += vi0 * c0[i] + vi1 * c0[i + 1];
                s1 += vi0 * c1[i] + vi1 * c1[i + 1];
                s2 += vi0 * c2[i] + vi1 * c2[i + 1];
                s3 += vi0 * c3[i] + vi1 * c3[i + 1];
                i += 2;
            }
            if i < end {
                let vi = v[i];
                s0 += vi * c0[i];
                s1 += vi * c1[i];
                s2 += vi * c2[i];
                s3 += vi * c3[i];
            }
            let bs = [s0, s1, s2, s3];
            for lane in 0..4 {
                let s = sum[lane];
                let b = bs[lane];
                let t = s + b;
                if s.abs() >= b.abs() {
                    comp[lane] += (s - t) + b;
                } else {
                    comp[lane] += (b - t) + s;
                }
                sum[lane] = t;
            }
            off = end;
        }
        let tau0 = beta * (sum[0] + comp[0]);
        let tau1 = beta * (sum[1] + comp[1]);
        let tau2 = beta * (sum[2] + comp[2]);
        let tau3 = beta * (sum[3] + comp[3]);

        let mut i = 0usize;
        while i + 2 <= len {
            let vi0 = v[i];
            let vi1 = v[i + 1];
            c0[i] -= tau0 * vi0;
            c0[i + 1] -= tau0 * vi1;
            c1[i] -= tau1 * vi0;
            c1[i + 1] -= tau1 * vi1;
            c2[i] -= tau2 * vi0;
            c2[i + 1] -= tau2 * vi1;
            c3[i] -= tau3 * vi0;
            c3[i + 1] -= tau3 * vi1;
            i += 2;
        }
        if i < len {
            let vi = v[i];
            c0[i] -= tau0 * vi;
            c1[i] -= tau1 * vi;
            c2[i] -= tau2 * vi;
            c3[i] -= tau3 * vi;
        }

        rem_slice = rest4;
        j += 4;
    }

    if j + 2 <= n_cols {
        let (c0_full, rest1) = rem_slice.split_at_mut(m);
        let (c1_full, rest2) = rest1.split_at_mut(m);
        let c0 = &mut c0_full[k..k + len];
        let c1 = &mut c1_full[k..k + len];
        let mut sum0 = 0.0;
        let mut comp0 = 0.0;
        let mut sum1 = 0.0;
        let mut comp1 = 0.0;
        let mut off = 0usize;
        while off < len {
            let end = (off + BLOCK).min(len);
            let mut s0a = 0.0;
            let mut s0b = 0.0;
            let mut s1a = 0.0;
            let mut s1b = 0.0;
            let mut i = off;
            while i + 2 <= end {
                let vi0 = v[i];
                let vi1 = v[i + 1];
                s0a += vi0 * c0[i];
                s0b += vi1 * c0[i + 1];
                s1a += vi0 * c1[i];
                s1b += vi1 * c1[i + 1];
                i += 2;
            }
            let mut b0 = s0a + s0b;
            let mut b1 = s1a + s1b;
            if i < end {
                let vi = v[i];
                b0 += vi * c0[i];
                b1 += vi * c1[i];
            }
            let t0 = sum0 + b0;
            if sum0.abs() >= b0.abs() {
                comp0 += (sum0 - t0) + b0;
            } else {
                comp0 += (b0 - t0) + sum0;
            }
            sum0 = t0;
            let t1 = sum1 + b1;
            if sum1.abs() >= b1.abs() {
                comp1 += (sum1 - t1) + b1;
            } else {
                comp1 += (b1 - t1) + sum1;
            }
            sum1 = t1;
            off = end;
        }
        let tau0 = beta * (sum0 + comp0);
        let tau1 = beta * (sum1 + comp1);
        let mut i = 0usize;
        while i + 2 <= len {
            let vi0 = v[i];
            let vi1 = v[i + 1];
            c0[i] -= tau0 * vi0;
            c0[i + 1] -= tau0 * vi1;
            c1[i] -= tau1 * vi0;
            c1[i + 1] -= tau1 * vi1;
            i += 2;
        }
        if i < len {
            let vi = v[i];
            c0[i] -= tau0 * vi;
            c1[i] -= tau1 * vi;
        }
        rem_slice = rest2;
        j += 2;
    }

    while j < n_cols {
        let (c0_full, rest) = rem_slice.split_at_mut(m);
        let target = &mut c0_full[k..k + len];
        let tau = beta * dot_unrolled4_compensated(v, target);
        axpy_neg_unrolled4(tau, v, target);
        rem_slice = rest;
        j += 1;
    }
}

/// Factors an in-place column-major `m x width` (`m >= width`) buffer into a `width x width`
/// row-major upper-triangular matrix `R` using 4-column cache-blocked Householder reflectors.
pub(crate) fn householder_upper_r_in_place(
    m: usize,
    width: usize,
    work_cols: &mut [f64],
    r_out: &mut [f64],
) {
    r_out[..width * width].fill(0.0);
    for k in 0..width {
        let (left, right) = work_cols.split_at_mut((k + 1) * m);
        // Write upper entries already computed for column k (rows 0..k).
        let col_k_full = &left[k * m..(k + 1) * m];
        for (i, &val) in col_k_full.iter().enumerate().take(k) {
            r_out[i * width + k] = val;
        }
        let col_k = &mut left[k * m + k..(k + 1) * m];
        let mut max_abs = 0.0_f64;
        for &val in col_k.iter() {
            max_abs = max_abs.max(val.abs());
        }
        if max_abs == 0.0 {
            r_out[k * width + k] = 0.0;
            continue;
        }
        let inv_max = 1.0 / max_abs;
        for val in col_k.iter_mut() {
            *val *= inv_max;
        }
        let ss = dot_unrolled4_compensated(col_k, col_k);
        let norm_scaled = ss.sqrt();
        let x0_scaled = col_k[0];
        let alpha_scaled = if x0_scaled >= 0.0 {
            -norm_scaled
        } else {
            norm_scaled
        };
        let v0_scaled = x0_scaled - alpha_scaled;
        r_out[k * width + k] = alpha_scaled * max_abs;

        let tail_sq = dot_unrolled4_compensated(&col_k[1..], &col_k[1..]);
        let v_norm_sq = v0_scaled * v0_scaled + tail_sq;
        col_k[0] = v0_scaled;
        if v_norm_sq == 0.0 {
            continue;
        }
        let beta = 2.0 / v_norm_sq;
        let v_slice: &[f64] = &*col_k;
        apply_householder_to_cols_tiled(m, k, width - k - 1, beta, v_slice, right);
    }
}

/// Parallel Tall-Skinny QR (TSQR) via `std::thread::scope` over virtual column-major chunks
/// generated by `fill_chunk(row_start, row_end, col_major_buf)`. Returns the global `width x width`
/// row-major upper-triangular matrix `R` without ever materializing the full `m x width` matrix.
pub(crate) fn tsqr_upper_with_threads<F>(
    m: usize,
    width: usize,
    num_threads: usize,
    fill_chunk: F,
) -> Result<Vec<f64>>
where
    F: Fn(usize, usize, &mut [f64]) + Sync,
{
    if m < width || width == 0 {
        return Err(MicrostructError::DimensionMismatch {
            expected: "rows >= width > 0".to_string(),
            actual: format!("{m} x {width}"),
            context: "linalg::tsqr_upper_with_threads",
        });
    }

    let resolved = num_threads.max(1);
    let max_chunks = (m / width).max(1);
    let n_chunks = if resolved == 1 || m < 2_048.max(width * 4) {
        1
    } else {
        // Target L2-resident chunks (~1024-2048 rows) balanced across workers.
        let target = resolved.saturating_mul(2).max(2);
        target.min(max_chunks)
    };

    if n_chunks == 1 {
        let mut work = vec![0.0; m * width];
        fill_chunk(0, m, &mut work);
        let mut r_out = vec![0.0; width * width];
        householder_upper_r_in_place(m, width, &mut work, &mut r_out);
        return Ok(r_out);
    }

    let base_rows = m / n_chunks;
    let rem_rows = m % n_chunks;
    let mut chunk_bounds = Vec::with_capacity(n_chunks);
    let mut cursor = 0usize;
    for c in 0..n_chunks {
        let rows_c = base_rows + usize::from(c < rem_rows);
        chunk_bounds.push((cursor, cursor + rows_c));
        cursor += rows_c;
    }

    let n_workers = resolved.min(n_chunks);
    let next_chunk = std::sync::atomic::AtomicUsize::new(0);
    let next_ref = &next_chunk;
    let bounds_ref = &chunk_bounds;
    let fill_ref = &fill_chunk;
    let mut r_blocks = vec![0.0; n_chunks * width * width];

    type TsqrChunkOut = Vec<(usize, Vec<f64>)>;
    let parts: Vec<Result<TsqrChunkOut>> = std::thread::scope(|scope| {
        let mut handles = Vec::with_capacity(n_workers);
        for _ in 0..n_workers {
            handles.push(scope.spawn(move || -> Result<TsqrChunkOut> {
                let mut local_work = vec![0.0; (base_rows + 1) * width];
                let mut local_out = Vec::new();
                loop {
                    let c = next_ref.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    if c >= n_chunks {
                        break;
                    }
                    let (r0, r1) = bounds_ref[c];
                    let mc = r1 - r0;
                    let work_slice = &mut local_work[..mc * width];
                    fill_ref(r0, r1, work_slice);
                    let mut rc = vec![0.0; width * width];
                    householder_upper_r_in_place(mc, width, work_slice, &mut rc);
                    local_out.push((c, rc));
                }
                Ok(local_out)
            }));
        }
        handles
            .into_iter()
            .map(|h| match h.join() {
                Ok(res) => res,
                Err(_) => Err(MicrostructError::NumericalInstability {
                    context: "linalg::tsqr_upper_with_threads",
                    detail: "worker thread terminated unexpectedly".to_string(),
                }),
            })
            .collect()
    });

    for part in parts {
        for (c, rc) in part? {
            let dst = c * width * width;
            r_blocks[dst..dst + width * width].copy_from_slice(&rc);
        }
    }

    // Reduce stacked upper-triangular R blocks into one global upper-triangular R (width x width).
    let red_m = n_chunks * width;
    let mut red_cols = vec![0.0; red_m * width];
    for c in 0..n_chunks {
        let src = &r_blocks[c * width * width..(c + 1) * width * width];
        let row_base = c * width;
        for i in 0..width {
            for j in i..width {
                red_cols[j * red_m + row_base + i] = src[i * width + j];
            }
        }
    }
    let mut r_global = vec![0.0; width * width];
    householder_upper_r_in_place(red_m, width, &mut red_cols, &mut r_global);
    Ok(r_global)
}

/// Computes `y[i] -= alpha * x[i]` in place using 4x-unrolled chunks for AVX2/NEON auto-vectorization.
#[inline]
pub(crate) fn axpy_neg_unrolled4(alpha: f64, x: &[f64], y: &mut [f64]) {
    let n = x.len().min(y.len());
    let x_chunks = x[..n].chunks_exact(4);
    let x_rem = x_chunks.remainder();
    let y_chunks = y[..n].chunks_exact_mut(4);
    for (xc, yc) in x_chunks.zip(y_chunks) {
        yc[0] -= alpha * xc[0];
        yc[1] -= alpha * xc[1];
        yc[2] -= alpha * xc[2];
        yc[3] -= alpha * xc[3];
    }
    let rem_start = n - x_rem.len();
    for (xv, yv) in x_rem.iter().zip(y[rem_start..n].iter_mut()) {
        *yv -= alpha * *xv;
    }
}

/// Computes `a . b` using 4x-unrolled SIMD accumulators over 256-element blocks folded into an
/// outer Neumaier compensated accumulator (`< 1e-14` relative error without $O(n\epsilon)$ drift).
#[inline]
pub(crate) fn dot_unrolled4_compensated(a: &[f64], b: &[f64]) -> f64 {
    let n = a.len().min(b.len());
    if n <= 8 {
        let mut s = 0.0;
        let mut c = 0.0;
        for i in 0..n {
            let p = a[i] * b[i];
            let t = s + p;
            if s.abs() >= p.abs() {
                c += (s - t) + p;
            } else {
                c += (p - t) + s;
            }
            s = t;
        }
        return s + c;
    }
    const BLOCK: usize = 256;
    let mut sum = 0.0;
    let mut comp = 0.0;

    for (ab, bb) in a[..n].chunks(BLOCK).zip(b[..n].chunks(BLOCK)) {
        let mut s0 = 0.0;
        let mut s1 = 0.0;
        let mut s2 = 0.0;
        let mut s3 = 0.0;
        let ac = ab.chunks_exact(4);
        let ar = ac.remainder();
        let bc = bb.chunks_exact(4);
        let br = bc.remainder();
        for (x, y) in ac.zip(bc) {
            s0 += x[0] * y[0];
            s1 += x[1] * y[1];
            s2 += x[2] * y[2];
            s3 += x[3] * y[3];
        }
        let mut bsum = (s0 + s1) + (s2 + s3);
        for (&xv, &yv) in ar.iter().zip(br.iter()) {
            bsum += xv * yv;
        }
        let t = sum + bsum;
        if sum.abs() >= bsum.abs() {
            comp += (sum - t) + bsum;
        } else {
            comp += (bsum - t) + sum;
        }
        sum = t;
    }
    sum + comp
}

/// Computes `sum_i (a[i] - mean_a) * (b[i] - mean_b)` with 4x-unrolled 256-element blocks
/// folded into an outer Neumaier compensated accumulator (zero heap allocation).
#[inline]
pub(crate) fn dot_shifted_unrolled4_compensated(
    a: &[f64],
    mean_a: f64,
    b: &[f64],
    mean_b: f64,
) -> f64 {
    const BLOCK: usize = 256;
    let n = a.len().min(b.len());
    let mut sum = 0.0;
    let mut comp = 0.0;

    for (ab, bb) in a[..n].chunks(BLOCK).zip(b[..n].chunks(BLOCK)) {
        let mut s0 = 0.0;
        let mut s1 = 0.0;
        let mut s2 = 0.0;
        let mut s3 = 0.0;
        let ac = ab.chunks_exact(4);
        let ar = ac.remainder();
        let bc = bb.chunks_exact(4);
        let br = bc.remainder();
        for (x, y) in ac.zip(bc) {
            s0 += (x[0] - mean_a) * (y[0] - mean_b);
            s1 += (x[1] - mean_a) * (y[1] - mean_b);
            s2 += (x[2] - mean_a) * (y[2] - mean_b);
            s3 += (x[3] - mean_a) * (y[3] - mean_b);
        }
        let mut bsum = (s0 + s1) + (s2 + s3);
        for (&xv, &yv) in ar.iter().zip(br.iter()) {
            bsum += (xv - mean_a) * (yv - mean_b);
        }
        let t = sum + bsum;
        if sum.abs() >= bsum.abs() {
            comp += (sum - t) + bsum;
        } else {
            comp += (bsum - t) + sum;
        }
        sum = t;
    }
    sum + comp
}

/// In-place lower-triangular Cholesky factorization `A = L * L^T` on flat `n x n` row-major slices
/// without heap allocation (assumes `a` is already finite and symmetric).
#[inline]
pub(crate) fn cholesky_lower_in_place_unchecked(
    n: usize,
    a: &[f64],
    l_out: &mut [f64],
) -> Result<()> {
    l_out[..n * n].fill(0.0);
    for i in 0..n {
        let row_i = i * n;
        for j in 0..=i {
            let row_j = j * n;
            let s = dot_unrolled4_compensated(&l_out[row_i..row_i + j], &l_out[row_j..row_j + j]);
            if i == j {
                let diag = a[row_i + i] - s;
                if !diag.is_finite() || diag <= 0.0 {
                    return Err(MicrostructError::NotPositiveDefinite {
                        context: "linalg::cholesky_lower_in_place_unchecked",
                    });
                }
                l_out[row_i + i] = diag.sqrt();
            } else {
                l_out[row_i + j] = (a[row_i + j] - s) / l_out[row_j + j];
            }
        }
    }
    Ok(())
}

/// Compensated Euclidean dot product of two equal-length vectors.
pub fn dot(a: &[f64], b: &[f64]) -> Result<f64> {
    if a.len() != b.len() {
        return Err(MicrostructError::DimensionMismatch {
            expected: format!("length {}", a.len()),
            actual: format!("length {}", b.len()),
            context: "linalg::dot",
        });
    }
    Ok(dot_unrolled4_compensated(a, b))
}

/// Reusable workspace for zero-allocation unconstrained BFGS optimization across multi-start grids.
#[derive(Debug, Clone)]
pub struct BfgsWorkspace {
    x: Vec<f64>,
    x_next: Vec<f64>,
    grad: Vec<f64>,
    g_next: Vec<f64>,
    p: Vec<f64>,
    s: Vec<f64>,
    y: Vec<f64>,
    hy: Vec<f64>,
    h_inv: Vec<f64>,
}

impl BfgsWorkspace {
    /// Allocates a BFGS workspace sized for `dim` parameters.
    pub fn new(dim: usize) -> Self {
        Self {
            x: vec![0.0; dim],
            x_next: vec![0.0; dim],
            grad: vec![0.0; dim],
            g_next: vec![0.0; dim],
            p: vec![0.0; dim],
            s: vec![0.0; dim],
            y: vec![0.0; dim],
            hy: vec![0.0; dim],
            h_inv: vec![0.0; dim * dim],
        }
    }

    fn ensure_dim(&mut self, n: usize) {
        if self.x.len() < n {
            self.x.resize(n, 0.0);
            self.x_next.resize(n, 0.0);
            self.grad.resize(n, 0.0);
            self.g_next.resize(n, 0.0);
            self.p.resize(n, 0.0);
            self.s.resize(n, 0.0);
            self.y.resize(n, 0.0);
            self.hy.resize(n, 0.0);
            self.h_inv.resize(n * n, 0.0);
        }
    }

    /// Returns the optimal parameter slice `[..dim]` from the most recent minimization call.
    #[inline]
    pub fn x_slice(&self, dim: usize) -> &[f64] {
        &self.x[..dim]
    }

    /// Returns the gradient slice `[..dim]` from the most recent minimization call.
    #[inline]
    pub fn grad_slice(&self, dim: usize) -> &[f64] {
        &self.grad[..dim]
    }
}

#[inline]
fn reset_identity_flat(h_inv: &mut [f64], n: usize) {
    h_inv[..n * n].fill(0.0);
    for i in 0..n {
        h_inv[i * n + i] = 1.0;
    }
}

#[inline]
fn matvec_flat_into(a: &[f64], n: usize, x: &[f64], out: &mut [f64]) {
    for (i, slot) in out[..n].iter_mut().enumerate() {
        *slot = dot_unrolled4_compensated(&a[i * n..(i + 1) * n], &x[..n]);
    }
}

/// Zero-allocation in-place BFGS minimizer storing the solution inside `ws.x_slice(x0.len())`
/// and returning `(f_val, grad_inf_norm, iterations, converged)`.
pub fn bfgs_minimize_in_place<F>(
    x0: &[f64],
    config: &BfgsConfig,
    ws: &mut BfgsWorkspace,
    mut eval_in_place: F,
) -> Result<(f64, f64, usize, bool)>
where
    F: FnMut(&[f64], &mut [f64]) -> Result<f64>,
{
    let n = x0.len();
    if n == 0 {
        return Err(MicrostructError::InvalidInput {
            context: "linalg::bfgs_minimize_in_place",
            detail: "initial parameter vector must be non-empty".to_string(),
        });
    }
    for (idx, &v) in x0.iter().enumerate() {
        if !v.is_finite() {
            return Err(MicrostructError::NonFiniteValue {
                context: "linalg::bfgs_minimize_in_place",
                index: Some(idx),
            });
        }
    }

    ws.ensure_dim(n);
    ws.x[..n].copy_from_slice(x0);
    let mut f_val = eval_in_place(&ws.x[..n], &mut ws.grad[..n])?;
    if !f_val.is_finite() || ws.grad[..n].iter().any(|g| !g.is_finite()) {
        return Err(MicrostructError::NumericalInstability {
            context: "linalg::bfgs_minimize_in_place",
            detail: "non-finite objective or gradient at initial point".to_string(),
        });
    }

    reset_identity_flat(&mut ws.h_inv, n);
    let mut grad_inf = ws.grad[..n]
        .iter()
        .fold(0.0_f64, |acc, &g| acc.max(g.abs()));
    if grad_inf <= config.grad_tol {
        return Ok((f_val, grad_inf, 0, true));
    }

    let mut converged = false;
    let mut iterations = 0usize;
    let mut stagnant_iters = 0usize;

    for iter in 1..=config.max_iter {
        iterations = iter;
        // Search direction p = -H_inv * g (using ws.hy temporarily).
        matvec_flat_into(&ws.h_inv, n, &ws.grad, &mut ws.hy);
        for i in 0..n {
            ws.p[i] = -ws.hy[i];
        }
        let mut slope = dot_unrolled4_compensated(&ws.grad[..n], &ws.p[..n]);

        if !slope.is_finite() || slope >= 0.0 {
            reset_identity_flat(&mut ws.h_inv, n);
            for i in 0..n {
                ws.p[i] = -ws.grad[i];
            }
            slope = dot_unrolled4_compensated(&ws.grad[..n], &ws.p[..n]);
            if slope >= 0.0 {
                break;
            }
        }

        let x_norm = dot_unrolled4_compensated(&ws.x[..n], &ws.x[..n]).sqrt();
        let p_norm = dot_unrolled4_compensated(&ws.p[..n], &ws.p[..n]).sqrt();
        let mut alpha = if p_norm > 20.0 { 20.0 / p_norm } else { 1.0 };
        let min_step = 1e-14 * (1.0 + x_norm);

        let mut accepted = false;
        let mut f_next = f_val;

        for _ls in 0..config.max_line_search {
            if alpha * p_norm < min_step {
                break;
            }
            for i in 0..n {
                ws.x_next[i] = ws.x[i] + alpha * ws.p[i];
            }
            if let Ok(fn_val) = eval_in_place(&ws.x_next[..n], &mut ws.g_next[..n]) {
                if fn_val.is_finite()
                    && ws.g_next[..n].iter().all(|g| g.is_finite())
                    && fn_val <= f_val + config.c1 * alpha * slope
                {
                    f_next = fn_val;
                    accepted = true;
                    break;
                }
            }
            alpha *= 0.5;
            if alpha < 1e-16 {
                break;
            }
        }

        if !accepted {
            let mut sd_accepted = false;
            let g_norm = dot_unrolled4_compensated(&ws.grad[..n], &ws.grad[..n]).sqrt();
            if g_norm > 0.0 {
                let sd_slope = -g_norm * g_norm;
                let mut sd_alpha = (1.0 / g_norm).min(1.0);
                for _ls in 0..config.max_line_search {
                    if sd_alpha * g_norm < min_step {
                        break;
                    }
                    for i in 0..n {
                        ws.x_next[i] = ws.x[i] - sd_alpha * ws.grad[i];
                    }
                    if let Ok(fn_val) = eval_in_place(&ws.x_next[..n], &mut ws.g_next[..n]) {
                        if fn_val.is_finite()
                            && ws.g_next[..n].iter().all(|g| g.is_finite())
                            && fn_val <= f_val + config.c1 * sd_alpha * sd_slope
                        {
                            f_next = fn_val;
                            sd_accepted = true;
                            break;
                        }
                    }
                    sd_alpha *= 0.5;
                    if sd_alpha < 1e-16 {
                        break;
                    }
                }
            }
            if !sd_accepted {
                if grad_inf <= config.grad_tol * 100.0 {
                    converged = true;
                }
                break;
            }
            reset_identity_flat(&mut ws.h_inv, n);
        }

        for i in 0..n {
            ws.s[i] = ws.x_next[i] - ws.x[i];
            ws.y[i] = ws.g_next[i] - ws.grad[i];
            ws.x[i] = ws.x_next[i];
            ws.grad[i] = ws.g_next[i];
        }
        let f_diff = (f_val - f_next).abs();
        let f_scale = f_val.abs().max(f_next.abs()).max(1.0);
        f_val = f_next;
        grad_inf = ws.grad[..n]
            .iter()
            .fold(0.0_f64, |acc, &g| acc.max(g.abs()));

        if grad_inf <= config.grad_tol {
            converged = true;
            break;
        }
        if f_diff <= config.rel_tol * f_scale && grad_inf <= config.grad_tol.sqrt() {
            converged = true;
            break;
        }

        let s_norm = dot_unrolled4_compensated(&ws.s[..n], &ws.s[..n]).sqrt();
        let new_x_norm = dot_unrolled4_compensated(&ws.x[..n], &ws.x[..n]).sqrt();
        if f_diff <= 1e-14 * f_scale {
            stagnant_iters += 1;
        } else {
            stagnant_iters = 0;
        }
        if (s_norm <= 1e-12 * (1.0 + new_x_norm) && f_diff <= 1e-12 * f_scale)
            || stagnant_iters >= 4
        {
            if grad_inf <= config.grad_tol.sqrt() * f_scale.powf(0.25) {
                converged = true;
            }
            break;
        }

        let sy = dot_unrolled4_compensated(&ws.s[..n], &ws.y[..n]);
        let y_norm = dot_unrolled4_compensated(&ws.y[..n], &ws.y[..n]).sqrt();
        if sy > 1e-14 * s_norm * y_norm {
            let rho = 1.0 / sy;
            matvec_flat_into(&ws.h_inv, n, &ws.y, &mut ws.hy);
            let yhy = dot_unrolled4_compensated(&ws.y[..n], &ws.hy[..n]);
            let coeff = rho * (1.0 + rho * yhy);
            for i in 0..n {
                let si = ws.s[i];
                let hyi = ws.hy[i];
                let row = &mut ws.h_inv[i * n..(i + 1) * n];
                for (j, slot) in row.iter_mut().enumerate() {
                    *slot += coeff * si * ws.s[j] - rho * (hyi * ws.s[j] + si * ws.hy[j]);
                }
            }
            for i in 0..n {
                for j in (i + 1)..n {
                    let avg = 0.5 * (ws.h_inv[i * n + j] + ws.h_inv[j * n + i]);
                    ws.h_inv[i * n + j] = avg;
                    ws.h_inv[j * n + i] = avg;
                }
            }
        }
    }

    Ok((f_val, grad_inf, iterations, converged))
}

/// Minimizes a smooth unconstrained objective `f(x)` returning `(f_val, grad)` via BFGS
/// with backtracking Armijo / curvature line search.
pub fn bfgs_minimize<F>(x0: &[f64], config: &BfgsConfig, mut eval: F) -> Result<BfgsResult>
where
    F: FnMut(&[f64]) -> Result<(f64, Vec<f64>)>,
{
    let n = x0.len();
    let mut ws = BfgsWorkspace::new(n);
    let (f_val, grad_inf_norm, iterations, converged) =
        bfgs_minimize_in_place(x0, config, &mut ws, |x, g_out| {
            let (fv, gv) = eval(x)?;
            if gv.len() != n {
                return Err(MicrostructError::DimensionMismatch {
                    expected: format!("gradient length {n}"),
                    actual: format!("gradient length {}", gv.len()),
                    context: "linalg::bfgs_minimize",
                });
            }
            g_out.copy_from_slice(&gv);
            Ok(fv)
        })?;

    Ok(BfgsResult {
        x: ws.x_slice(n).to_vec(),
        f_val,
        grad: ws.grad_slice(n).to_vec(),
        grad_inf_norm,
        iterations,
        converged,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_lu_invert_and_cholesky() -> Result<()> {
        let a = Matrix::from_row_major(3, 3, vec![4.0, 1.0, 2.0, 1.0, 5.0, 1.0, 2.0, 1.0, 6.0])?;
        let l = a.cholesky_lower()?;
        let recon = l.matmul(&l.transpose())?;
        for (x, y) in a.as_slice().iter().zip(recon.as_slice().iter()) {
            assert!((x - y).abs() < 1e-14);
        }

        let inv = a.invert()?;
        let prod = a.matmul(&inv)?;
        let eye = Matrix::identity(3);
        for (x, y) in prod.as_slice().iter().zip(eye.as_slice().iter()) {
            assert!((x - y).abs() < 1e-13);
        }

        let log_det = a.log_det_spd()?;
        // det = 4*(30-1) - 1*(6-2) + 2*(1-10) = 116 - 4 - 18 = 94
        assert!((log_det - 94.0_f64.ln()).abs() < 1e-14);
        Ok(())
    }

    #[test]
    fn test_qr_decompose_and_ols() -> Result<()> {
        let x =
            Matrix::from_row_major(5, 2, vec![1.0, 1.0, 1.0, 2.0, 1.0, 3.0, 1.0, 4.0, 1.0, 5.0])?;
        let qr = x.qr_decompose()?;
        let recon = qr.q.matmul(&qr.r)?;
        for (a, b) in x.as_slice().iter().zip(recon.as_slice().iter()) {
            assert!((a - b).abs() < 1e-13);
        }
        let qtq = qr.q.transpose().matmul(&qr.q)?;
        let eye = Matrix::identity(2);
        for (a, b) in qtq.as_slice().iter().zip(eye.as_slice().iter()) {
            assert!((a - b).abs() < 1e-13);
        }

        // y = 2 + 3*t
        let y = Matrix::from_row_major(5, 1, vec![5.0, 8.0, 11.0, 14.0, 17.0])?;
        let beta = x.qr_ols(&y)?;
        assert!((beta.get(0, 0)? - 2.0).abs() < 1e-13);
        assert!((beta.get(1, 0)? - 3.0).abs() < 1e-13);
        Ok(())
    }

    #[test]
    fn test_jacobi_eigen_and_left_null() -> Result<()> {
        let a =
            Matrix::from_row_major(3, 3, vec![2.0, -1.0, 0.0, -1.0, 2.0, -1.0, 0.0, -1.0, 2.0])?;
        let eig = a.jacobi_symmetric_eigen(100, 1e-14)?;
        let expected = [2.0 + 2.0_f64.sqrt(), 2.0, 2.0 - 2.0_f64.sqrt()];
        for (got, exp) in eig.eigenvalues.iter().zip(expected.iter()) {
            assert!((got - exp).abs() < 1e-13);
        }

        // Left null vector of 3 x 2 matrix
        let m = Matrix::from_row_major(3, 2, vec![1.0, 2.0, -1.0, 1.0, 0.0, -3.0])?;
        let v = m.left_null_vector()?;
        let vt_m = m.transpose().matvec(&v)?;
        assert!(vt_m[0].abs() < 1e-13 && vt_m[1].abs() < 1e-13);
        assert!((dot(&v, &v)? - 1.0).abs() < 1e-14);
        Ok(())
    }

    #[test]
    fn test_bfgs_rosenbrock() -> Result<()> {
        let res = bfgs_minimize(&[-1.2, 1.0], &BfgsConfig::default(), |x| {
            let a = 1.0 - x[0];
            let b = x[1] - x[0] * x[0];
            let f = a * a + 100.0 * b * b;
            let g0 = -2.0 * a - 400.0 * x[0] * b;
            let g1 = 200.0 * b;
            Ok((f, vec![g0, g1]))
        })?;
        assert!(res.converged);
        assert!((res.x[0] - 1.0).abs() < 1e-8);
        assert!((res.x[1] - 1.0).abs() < 1e-8);
        Ok(())
    }
}
