use core::{
    iter::{Product, Sum},
    ops::{Add, AddAssign, Mul, MulAssign, Neg, Sub, SubAssign},
};

/// Canonical representative in the prime field of order 127 * 2^24 + 1.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
#[repr(transparent)]
pub struct KoalaBear(u32);

impl KoalaBear {
    pub const ORDER: u32 = 0x7f00_0001;
    pub const ZERO: Self = Self(0);
    pub const ONE: Self = Self(1);

    pub const fn from_canonical(value: u32) -> Option<Self> {
        if value < Self::ORDER {
            Some(Self(value))
        } else {
            None
        }
    }

    pub const fn canonical(self) -> u32 {
        self.0
    }

    pub fn pow(self, mut exponent: u32) -> Self {
        let mut result = Self::ONE;
        let mut base = self;
        while exponent != 0 {
            if exponent & 1 != 0 {
                result *= base;
            }
            base *= base;
            exponent >>= 1;
        }
        result
    }

    pub fn inverse(self) -> Option<Self> {
        (self != Self::ZERO).then(|| self.pow(Self::ORDER - 2))
    }

    pub fn two_adic_generator(log_order: u8) -> Option<Self> {
        let squarings = 24u8.checked_sub(log_order)?;
        Some(Self(0x6ac4_9f88).pow(1 << squarings))
    }
}

impl Add for KoalaBear {
    type Output = Self;

    fn add(self, rhs: Self) -> Self {
        let sum = self.0 + rhs.0;
        Self(sum.min(sum.wrapping_sub(Self::ORDER)))
    }
}

impl Sub for KoalaBear {
    type Output = Self;

    fn sub(self, rhs: Self) -> Self {
        let difference = self.0.wrapping_sub(rhs.0);
        Self(difference.min(difference.wrapping_add(Self::ORDER)))
    }
}

impl Mul for KoalaBear {
    type Output = Self;

    fn mul(self, rhs: Self) -> Self {
        Self((u64::from(self.0) * u64::from(rhs.0) % u64::from(Self::ORDER)) as u32)
    }
}

impl Neg for KoalaBear {
    type Output = Self;

    fn neg(self) -> Self {
        Self::ZERO - self
    }
}

/// Coefficients in increasing order modulo X^5 + X^2 - 1.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
#[repr(transparent)]
pub struct Ext5(pub [KoalaBear; 5]);

impl Ext5 {
    pub const ZERO: Self = Self([KoalaBear::ZERO; 5]);
    pub const ONE: Self = Self::from_base(KoalaBear::ONE);

    pub const fn from_base(value: KoalaBear) -> Self {
        let mut result = Self::ZERO;
        result.0[0] = value;
        result
    }

    pub fn scale(self, factor: KoalaBear) -> Self {
        Self(self.0.map(|coefficient| coefficient * factor))
    }
}

impl Add for Ext5 {
    type Output = Self;

    fn add(self, rhs: Self) -> Self {
        Self(core::array::from_fn(|i| self.0[i] + rhs.0[i]))
    }
}

impl Sub for Ext5 {
    type Output = Self;

    fn sub(self, rhs: Self) -> Self {
        Self(core::array::from_fn(|i| self.0[i] - rhs.0[i]))
    }
}

impl Neg for Ext5 {
    type Output = Self;

    fn neg(self) -> Self {
        Self(self.0.map(Neg::neg))
    }
}

impl Mul for Ext5 {
    type Output = Self;

    fn mul(self, rhs: Self) -> Self {
        let mut convolution = [KoalaBear::ZERO; 9];
        for (i, left) in self.0.into_iter().enumerate() {
            for (j, right) in rhs.0.into_iter().enumerate() {
                convolution[i + j] += left * right;
            }
        }
        for i in (5..9).rev() {
            let high = convolution[i];
            convolution[i - 5] += high;
            convolution[i - 3] -= high;
        }
        Self(core::array::from_fn(|i| convolution[i]))
    }
}

macro_rules! field_assignments {
    ($field:ty) => {
        impl AddAssign for $field {
            fn add_assign(&mut self, rhs: Self) {
                *self = *self + rhs;
            }
        }
        impl SubAssign for $field {
            fn sub_assign(&mut self, rhs: Self) {
                *self = *self - rhs;
            }
        }
        impl MulAssign for $field {
            fn mul_assign(&mut self, rhs: Self) {
                *self = *self * rhs;
            }
        }
        impl Sum for $field {
            fn sum<I: Iterator<Item = Self>>(iter: I) -> Self {
                iter.fold(Self::ZERO, Add::add)
            }
        }
        impl Product for $field {
            fn product<I: Iterator<Item = Self>>(iter: I) -> Self {
                iter.fold(Self::ONE, Mul::mul)
            }
        }
    };
}

field_assignments!(KoalaBear);
field_assignments!(Ext5);
