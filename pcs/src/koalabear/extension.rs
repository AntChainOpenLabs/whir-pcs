use p3_field::extension::{HasTwoAdicQuinticExtension, QuinticTrinomialExtendable};
use p3_field::{field_to_array, AbstractField, TwoAdicField};

use super::KoalaBear;

// Degree-5 extension via the irreducible trinomial f(X) = X^5 + X^2 - 1.
//
// Verifiable in Sage with
// `R.<x> = GF(2^31 - 2^24 + 1)[]; assert (x^5 + x^2 - 1).is_irreducible()`.
//
// The FROBENIUS_COEFFS table is taken verbatim from the upstream Plonky3 repo
// (koala-bear/src/koala_bear.rs `TrinomialQuinticData`). KoalaBear stores
// values in Montgomery form, so `KoalaBear::new(n)` (which calls `to_monty`)
// produces the same internal representation as upstream and lets us reuse the
// constants directly.

/// `FROBENIUS_COEFFS[k] = X^{(k+1)*p} mod (X^5 + X^2 - 1)`, as basis coefficients.
static FROBENIUS_COEFFS: [[KoalaBear; 5]; 4] = [
    [
        KoalaBear::new(1576402667),
        KoalaBear::new(1173144480),
        KoalaBear::new(1567662457),
        KoalaBear::new(1206866823),
        KoalaBear::new(2428146),
    ],
    [
        KoalaBear::new(1680345488),
        KoalaBear::new(1381986),
        KoalaBear::new(615237464),
        KoalaBear::new(1380104858),
        KoalaBear::new(295431824),
    ],
    [
        KoalaBear::new(441230756),
        KoalaBear::new(323126830),
        KoalaBear::new(704986542),
        KoalaBear::new(1445620072),
        KoalaBear::new(503505220),
    ],
    [
        KoalaBear::new(1364444097),
        KoalaBear::new(1144738982),
        KoalaBear::new(2008416047),
        KoalaBear::new(143367062),
        KoalaBear::new(1027410849),
    ],
];

impl QuinticTrinomialExtendable for KoalaBear {
    fn frobenius_coeffs() -> &'static [[Self; 5]; 4] {
        &FROBENIUS_COEFFS
    }

    fn ext_generator() -> [Self; 5] {
        [Self::new(2), Self::one(), Self::zero(), Self::zero(), Self::zero()]
    }
}

impl HasTwoAdicQuinticExtension for KoalaBear {
    // Two-adicity of p^5 - 1.
    //
    // p = 2^31 - 2^24 + 1, so 2^24 | (p - 1) and therefore 2^24 | (p^5 - 1).
    // Furthermore (p^5 - 1)/(p - 1) is odd, so 2^24 is the exact two-adic part of p^5 - 1
    // and EXT_TWO_ADICITY equals the base field's TWO_ADICITY (= 24).
    const EXT_TWO_ADICITY: usize = 24;

    fn ext_two_adic_generator(bits: usize) -> [Self; 5] {
        assert!(bits <= <Self as HasTwoAdicQuinticExtension>::EXT_TWO_ADICITY);
        field_to_array::<Self, 5>(<Self as TwoAdicField>::two_adic_generator(bits))
    }
}

#[cfg(test)]
mod test_quintic_extension {
    use alloc::format;

    use num_bigint::BigUint;
    use p3_field::extension::{HasFrobenius, QuinticTrinomialExtensionField};
    use p3_field::{AbstractExtensionField, AbstractField, ExtensionField, Field, TwoAdicField};
    use rand::{Rng, SeedableRng};
    use rand_xoshiro::Xoshiro256PlusPlus;

    use super::KoalaBear;

    type F = KoalaBear;
    type EF = QuinticTrinomialExtensionField<F>;

    #[test]
    fn display() {
        assert_eq!(format!("{}", EF::zero()), "0");
        assert_eq!(format!("{}", EF::one()), "1");
        assert_eq!(format!("{}", EF::two()), "2");

        assert_eq!(
            format!(
                "{}",
                EF::from_base_slice(&[F::two(), F::one(), F::zero(), F::two(), F::zero()])
            ),
            "2 + X + 2 X^3"
        );
    }

    #[test]
    fn frobenius_fixes_base() {
        let mut rng = Xoshiro256PlusPlus::seed_from_u64(1);
        for _ in 0..256 {
            let a: F = rng.gen();
            let a_in_ext: EF = EF::from_base(a);
            assert_eq!(a_in_ext.frobenius(), a_in_ext);
        }
        for special in [EF::zero(), EF::one(), EF::two(), -EF::one()] {
            assert_eq!(special.frobenius(), special);
        }
    }

    #[test]
    fn frobenius_homomorphism() {
        let mut rng = Xoshiro256PlusPlus::seed_from_u64(2);
        for _ in 0..256 {
            let a: EF = rng.gen();
            let b: EF = rng.gen();
            assert_eq!((a + b).frobenius(), a.frobenius() + b.frobenius());
            assert_eq!((a * b).frobenius(), a.frobenius() * b.frobenius());
        }
    }

    #[test]
    fn frobenius_period_5() {
        let mut rng = Xoshiro256PlusPlus::seed_from_u64(3);
        for _ in 0..128 {
            let a: EF = rng.gen();
            assert_eq!(a.repeated_frobenius(5), a);
            if <EF as ExtensionField<F>>::as_base(&a).is_none() {
                assert_ne!(a.frobenius(), a);
            }
        }
        let a: EF = rng.gen();
        assert_eq!(a.repeated_frobenius(0), a);
        assert_eq!(a.repeated_frobenius(10), a);
        assert_eq!(a.repeated_frobenius(13), a.repeated_frobenius(3));
    }

    #[test]
    fn inverse_stress() {
        let mut rng = Xoshiro256PlusPlus::seed_from_u64(4);
        for _ in 0..1000 {
            let a: EF = rng.gen();
            if !a.is_zero() {
                let inv = a.inverse();
                assert_eq!(a * inv, EF::one(), "failed for {a}");
                assert_eq!(inv * a, EF::one(), "failed for {a}");
            }
        }
        assert_eq!(EF::zero().try_inverse(), None);
        assert_eq!(EF::one().inverse(), EF::one());
    }

    #[test]
    fn norm_in_base_field() {
        let mut rng = Xoshiro256PlusPlus::seed_from_u64(5);
        for _ in 0..256 {
            let a: EF = rng.gen();
            let mut norm = a;
            let mut x = a;
            for _ in 0..4 {
                x = x.frobenius();
                norm *= x;
            }
            let slice: &[F] = norm.as_base_slice();
            for (i, c) in slice.iter().enumerate().skip(1) {
                assert!(c.is_zero(), "Norm has non-zero X^{i} coefficient: {c}");
            }
        }
    }

    #[test]
    fn mul_vs_naive_schoolbook() {
        fn naive_quintic_mul(a: [F; 5], b: [F; 5]) -> [F; 5] {
            let mut c = [F::zero(); 9];
            for i in 0..5 {
                for j in 0..5 {
                    c[i + j] += a[i] * b[j];
                }
            }
            for k in (5..=8).rev() {
                let ck = c[k];
                c[k] = F::zero();
                c[k - 5] += ck;
                c[k - 3] -= ck;
            }
            [c[0], c[1], c[2], c[3], c[4]]
        }

        let mut rng = Xoshiro256PlusPlus::seed_from_u64(6);
        for _ in 0..256 {
            let a: EF = rng.gen();
            let b: EF = rng.gen();
            let a_arr: [F; 5] = a.as_base_slice().try_into().unwrap();
            let b_arr: [F; 5] = b.as_base_slice().try_into().unwrap();
            let naive = naive_quintic_mul(a_arr, b_arr);
            let fast = a * b;
            assert_eq!(&naive[..], fast.as_base_slice(), "mul mismatch for a={a}, b={b}");
        }
    }

    #[test]
    fn square_vs_mul() {
        let mut rng = Xoshiro256PlusPlus::seed_from_u64(7);
        for _ in 0..256 {
            let a: EF = rng.gen();
            assert_eq!(a.square(), a * a, "square mismatch for {a}");
        }
        for a in [EF::zero(), EF::one(), EF::two(), -EF::one()] {
            assert_eq!(a.square(), a * a);
        }
    }

    fn exp_biguint(mut base: EF, exp: &BigUint) -> EF {
        let bits = exp.to_radix_le(2);
        let mut acc = EF::one();
        for bit in bits {
            if bit == 1 {
                acc *= base;
            }
            base = base.square();
        }
        acc
    }

    #[test]
    fn ext_generator_order() {
        let factors: [(BigUint, u32); 7] = [
            (BigUint::from(2u32), 24),
            (BigUint::from(11u32), 2),
            (BigUint::from(71u32), 1),
            (BigUint::from(127u32), 1),
            (BigUint::from(181u32), 1),
            (BigUint::from(344859791u32), 1),
            (BigUint::from(38435241482589294665521u128), 1),
        ];

        let order_minus_1: BigUint = factors.iter().map(|(p, e)| p.pow(*e)).product();
        assert_eq!(&order_minus_1 + BigUint::from(1u32), EF::order());

        let g = EF::generator();
        assert_eq!(exp_biguint(g, &order_minus_1), EF::one());
        for (q, _) in &factors {
            let exp = &order_minus_1 / q;
            assert_ne!(
                exp_biguint(g, &exp),
                EF::one(),
                "EXT_GENERATOR is not a primitive root: order divides (p^5-1)/{q}"
            );
        }
    }

    #[test]
    fn two_adicity_value() {
        let order_m1 = EF::order() - BigUint::from(1u32);
        let pow24 = BigUint::from(1u64 << 24);
        let pow25 = BigUint::from(1u64 << 25);
        assert_eq!(&order_m1 % &pow24, BigUint::from(0u32));
        assert_ne!(&order_m1 % &pow25, BigUint::from(0u32));

        let g = <EF as TwoAdicField>::two_adic_generator(24);
        let mut pow = g;
        for _ in 0..23 {
            pow = pow.square();
        }
        assert_ne!(pow, EF::one());
        assert_eq!(pow.square(), EF::one());
    }
}
