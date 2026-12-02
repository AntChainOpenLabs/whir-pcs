use crate::utils::math::compute_dotproduct;
use itertools::Itertools;

use crate::utils::eqpoly::EqPolynomial;
use p3_field::{ExtensionField, Field};
use serde::{Deserialize, Serialize};
use std::ops::Index;

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct MultilinearPolynomial<F> {
    pub evals: Vec<F>,
    num_vars: usize,
}

impl<F: Field> MultilinearPolynomial<F> {
    pub fn new(evals: Vec<F>) -> Self {
        let num_vars = if evals.is_empty() {
            0
        } else {
            let num_vars = evals.len().ilog2() as usize;
            assert!(
                evals.len().is_power_of_two(),
                "Dense multi-linear polynomials must be made from a power of 2 (not {})",
                evals.len()
            );
            num_vars
        };

        MultilinearPolynomial { num_vars, evals }
    }

    pub fn num_vars(&self) -> usize {
        self.num_vars
    }

    #[allow(clippy::len_without_is_empty)]
    pub fn len(&self) -> usize {
        self.evals.len()
    }

    /// Bind the last variable (LSB of the index) to `r`, halving the polynomial size.
    ///
    /// Folds even-indexed and odd-indexed evaluations:
    /// `result[i] = evals[2i] + r · (evals[2i+1] - evals[2i])`.
    /// After this call, `num_vars` decreases by 1.
    ///
    /// This is "little-endian" folding: it interleaves even/odd positions
    /// (even = xₙ₋₁=0, odd = xₙ₋₁=1) and interpolates.
    pub fn bound_poly_var_bottom(&mut self, r: &F) {
        let n = self.len() / 2;

        for i in 0..n {
            let even = self.evals[2 * i];
            let odd = self.evals[2 * i + 1];
            self.evals[i] = even + *r * (odd - even);
        }

        self.num_vars -= 1;
        self.evals.truncate(n);
    }

    /// Evaluate this base-field multilinear polynomial at an extension-field point `r`.
    ///
    /// Uses the EQ polynomial identity: `f(r) = Σ_x f(x) · eq(r, x)` where the sum
    /// ranges over all Boolean hypercube points `x ∈ {0,1}^n`.
    pub fn evaluate_mix<EF: ExtensionField<F>>(&self, r: &[EF]) -> EF {
        assert_eq!(r.len(), self.num_vars());
        let chis = EqPolynomial::new(r.to_vec()).evals();
        assert_eq!(chis.len(), self.evals.len());
        let z: Vec<EF> = self.evals.iter().cloned().map(Into::into).collect_vec();
        compute_dotproduct(&z, &chis)
    }
}

impl<F: Field> Index<usize> for MultilinearPolynomial<F> {
    type Output = F;

    fn index(&self, index: usize) -> &F {
        &self.evals[index]
    }
}
