use p3_field::{ExtensionField, Field};
use p3_maybe_rayon::prelude::*;
use rayon::current_num_threads;

/// Extension trait that adds common math helpers to `usize`.
pub trait Math {
    /// Returns `2^self`.
    fn pow2(self) -> usize;

    /// Returns the base-2 logarithm.
    /// For powers of two this is exact; for other values it returns the ceiling.
    #[cfg(test)]
    fn log_2(self) -> usize;
}

impl Math for usize {
    #[inline]
    fn pow2(self) -> usize {
        2usize.pow(self as u32)
    }

    #[cfg(test)]
    #[inline]
    fn log_2(self) -> usize {
        assert_ne!(self, 0);
        if self.is_power_of_two() {
            (1usize.leading_zeros() - self.leading_zeros()) as usize
        } else {
            (0usize.leading_zeros() - self.leading_zeros()) as usize
        }
    }
}

/// Solves a system of linear equations via Gaussian elimination.
#[cfg(test)]
pub fn gaussian_elimination<F: Field>(matrix: &mut [Vec<F>]) -> Vec<F> {
    let size = matrix.len();
    assert_eq!(size, matrix[0].len() - 1);

    // Forward elimination: reduce to row-echelon form.
    for i in 0..size - 1 {
        for j in i..size - 1 {
            echelon(matrix, i, j);
        }
    }

    // Back substitution: reduce to diagonal form.
    for i in (1..size).rev() {
        eliminate(matrix, i);
    }

    // Read off the solution x_i = matrix[i][n] / matrix[i][i].
    let mut result: Vec<F> = vec![F::zero(); size];
    for i in 0..size {
        result[i] = matrix[i][size] / matrix[i][i];
    }
    result
}

#[cfg(test)]
fn echelon<F: Field>(matrix: &mut [Vec<F>], i: usize, j: usize) {
    let size = matrix.len();
    if matrix[i][i] != F::zero() {
        let factor = matrix[j + 1][i] / matrix[i][i];
        (i..size + 1).for_each(|k| {
            let tmp = matrix[i][k];
            matrix[j + 1][k] -= factor * tmp;
        });
    }
}

#[cfg(test)]
fn eliminate<F: Field>(matrix: &mut [Vec<F>], i: usize) {
    let size = matrix.len();
    if matrix[i][i] != F::zero() {
        for j in (1..=i).rev() {
            let factor = matrix[j - 1][i] / matrix[i][i];
            for k in (0..size + 1).rev() {
                let tmp = matrix[i][k];
                matrix[j - 1][k] -= factor * tmp;
            }
        }
    }
}

/// Computes the dot product of two slices in parallel.
pub fn compute_dotproduct<F: Field>(a: &[F], b: &[F]) -> F {
    a.par_iter().zip_eq(b.par_iter()).map(|(a_i, b_i)| *a_i * *b_i).sum()
}

/// Computes the dot product of an extension-field slice with a base-field slice.
/// Supports both same-length and packed (base-field width = EF::D × extension-field width) layouts.
pub fn compute_dotproduct_mix<F: Field, EF: ExtensionField<F>>(a: &[EF], b: &[F]) -> EF {
    let num_cpus = current_num_threads();
    let total_len = a.len();

    let chunk_size = std::cmp::max(1024, total_len / (num_cpus * 4));
    if total_len == b.len() {
        a.par_chunks(chunk_size)
            .zip_eq(b.par_chunks(chunk_size))
            .map(|(a_chunk, b_chunk)| {
                a_chunk.iter().zip(b_chunk.iter()).map(|(a_i, b_i)| *a_i * *b_i).sum::<EF>()
            })
            .sum::<EF>()
    } else {
        a.par_chunks(chunk_size)
            .zip_eq(b.par_chunks(chunk_size * EF::D))
            .map(|(a_chunk, b_chunk)| {
                b_chunk
                    .chunks(EF::D)
                    .zip(a_chunk.iter())
                    .map(|(a_i, b_i)| *b_i * EF::from_base_slice(a_i))
                    .sum::<EF>()
            })
            .sum::<EF>()
    }
}

#[cfg(test)]
mod tests {
    use crate::koalabear::KoalaBear;
    use p3_field::AbstractField;

    use super::*;

    type F = KoalaBear;

    #[test]
    fn test_pow2() {
        assert_eq!(0usize.pow2(), 1);
        assert_eq!(1usize.pow2(), 2);
        assert_eq!(10usize.pow2(), 1024);
    }

    #[test]
    fn test_log_2() {
        assert_eq!(1usize.log_2(), 0);
        assert_eq!(2usize.log_2(), 1);
        assert_eq!(1024usize.log_2(), 10);
    }

    #[test]
    fn test_gaussian_elimination_2x2() {
        // System: 2x + y = 5, x + 3y = 10
        // Solution: x = 1, y = 3
        let two = F::from_canonical_u64(2);
        let three = F::from_canonical_u64(3);
        let five = F::from_canonical_u64(5);
        let ten = F::from_canonical_u64(10);

        let mut matrix = vec![vec![two, F::one(), five], vec![F::one(), three, ten]];

        let result = gaussian_elimination(&mut matrix);
        assert_eq!(result[0], F::one());
        assert_eq!(result[1], three);
    }

    #[test]
    fn test_gaussian_elimination_3x3() {
        // System: x + 2y + 3z = 14, 2x + 5y + 3z = 21, 3x + y + 2z = 11
        // Solution: x = 1, y = 2, z = 3
        let one = F::one();
        let two = F::from_canonical_u64(2);
        let three = F::from_canonical_u64(3);
        let five = F::from_canonical_u64(5);

        let mut matrix = vec![
            vec![one, two, three, F::from_canonical_u64(14)],
            vec![two, five, three, F::from_canonical_u64(21)],
            vec![three, one, two, F::from_canonical_u64(11)],
        ];

        let result = gaussian_elimination(&mut matrix);
        assert_eq!(result[0], one);
        assert_eq!(result[1], two);
        assert_eq!(result[2], three);
    }
}
