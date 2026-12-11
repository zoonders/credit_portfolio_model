//! Minimal pure-Rust linear algebra helpers.
//!
//! Replaces the `ndarray-linalg` dependency, which needs an external LAPACK/BLAS
//! backend at link time. The model only needs a Cholesky decomposition of the
//! (small) risk factor covariance matrix, computed once per portfolio.

use ndarray::{Array2, ArrayBase, Data, Ix2};
use std::fmt;

/// Which triangular factor to return.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum UPLO {
    /// `A = L * L^T`, return `L`
    Lower,
    /// `A = U^T * U`, return `U`
    Upper,
}

/// Errors of the Cholesky decomposition.
#[derive(Clone, Debug, PartialEq)]
pub enum CholeskyError {
    /// The input matrix is not square.
    NotSquare { rows: usize, cols: usize },
    /// The matrix is not positive definite (pivot at `index` is not > 0).
    NotPositiveDefinite { index: usize },
}

impl fmt::Display for CholeskyError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            CholeskyError::NotSquare { rows, cols } => write!(f, "matrix is not square ({rows}x{cols})"),
            CholeskyError::NotPositiveDefinite { index } => write!(f, "matrix is not positive definite (pivot {index})"),
        }
    }
}

impl std::error::Error for CholeskyError {}

/// Cholesky decomposition of a symmetric positive definite matrix.
pub trait Cholesky {
    fn cholesky(&self, uplo: UPLO) -> Result<Array2<f64>, CholeskyError>;
}

impl<S: Data<Elem = f64>> Cholesky for ArrayBase<S, Ix2> {
    fn cholesky(&self, uplo: UPLO) -> Result<Array2<f64>, CholeskyError> {
        let (rows, cols) = self.dim();
        if rows != cols {
            return Err(CholeskyError::NotSquare { rows, cols });
        }
        let n = rows;
        // Only the lower triangle of the input is read (Cholesky–Banachiewicz).
        let mut l = Array2::<f64>::zeros((n, n));
        for i in 0..n {
            for j in 0..=i {
                let mut sum = self[[i, j]];
                for k in 0..j {
                    sum -= l[[i, k]] * l[[j, k]];
                }
                if i == j {
                    if !(sum > 0.0) {
                        return Err(CholeskyError::NotPositiveDefinite { index: i });
                    }
                    l[[i, i]] = sum.sqrt();
                } else {
                    l[[i, j]] = sum / l[[j, j]];
                }
            }
        }
        Ok(match uplo {
            UPLO::Lower => l,
            UPLO::Upper => l.reversed_axes(),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::array;

    fn max_abs_diff(a: &Array2<f64>, b: &Array2<f64>) -> f64 {
        (a - b).iter().fold(0.0, |m, x| m.max(x.abs()))
    }

    #[test]
    fn reconstructs_matrix() {
        let a = array![[4.0, 12.0, -16.0], [12.0, 37.0, -43.0], [-16.0, -43.0, 98.0]];
        let l = a.cholesky(UPLO::Lower).unwrap();
        assert!(max_abs_diff(&l, &array![[2.0, 0.0, 0.0], [6.0, 1.0, 0.0], [-8.0, 5.0, 3.0]]) < 1e-12);
        assert!(max_abs_diff(&l.dot(&l.t()), &a) < 1e-12);
        let u = a.cholesky(UPLO::Upper).unwrap();
        assert!(max_abs_diff(&u.t().dot(&u), &a) < 1e-12);
    }

    #[test]
    fn rejects_non_positive_definite() {
        let a = array![[1.0, 2.0], [2.0, 1.0]];
        assert_eq!(a.cholesky(UPLO::Lower), Err(CholeskyError::NotPositiveDefinite { index: 1 }));
    }

    #[test]
    fn rejects_non_square() {
        let a = Array2::<f64>::zeros((2, 3));
        assert!(matches!(a.cholesky(UPLO::Lower), Err(CholeskyError::NotSquare { .. })));
    }
}
