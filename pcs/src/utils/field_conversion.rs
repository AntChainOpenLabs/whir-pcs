use std::mem::ManuallyDrop;
use std::slice;

/// Convert a vector of `BaseArray` elements to a vector of `Base` elements without any
/// reallocations. From Plonky3.
///
/// # Safety
///
/// Assumes that `BaseArray` has the same alignment and memory layout as `[Base; N]`.
#[inline]
pub unsafe fn flatten_to_base<Base, BaseArray>(vec: Vec<BaseArray>) -> Vec<Base> {
    assert_eq!(align_of::<Base>(), align_of::<BaseArray>());
    assert!(size_of::<BaseArray>().is_multiple_of(size_of::<Base>()));

    let d = size_of::<BaseArray>() / size_of::<Base>();
    let mut values = ManuallyDrop::new(vec);
    let new_len = values.len() * d;
    let new_cap = values.capacity() * d;
    let ptr = values.as_mut_ptr() as *mut Base;

    unsafe { Vec::from_raw_parts(ptr, new_len, new_cap) }
}

/// Convert a vector of `Base` elements to a vector of `BaseArray` elements.
/// Inverse of `flatten_to_base`. From Plonky3.
///
/// # Safety
///
/// Assumes that `BaseArray` has the same alignment and memory layout as `[Base; N]`.
#[inline]
pub unsafe fn reconstitute_from_base<Base, BaseArray: Clone>(mut vec: Vec<Base>) -> Vec<BaseArray> {
    assert_eq!(core::mem::align_of::<Base>(), core::mem::align_of::<BaseArray>());
    assert!(size_of::<BaseArray>().is_multiple_of(size_of::<Base>()));

    let d = size_of::<BaseArray>() / size_of::<Base>();
    assert!(vec.len().is_multiple_of(d));

    let new_len = vec.len() / d;
    let cap = vec.capacity();

    if cap.is_multiple_of(d) {
        let mut values = ManuallyDrop::new(vec);
        let new_cap = cap / d;
        let ptr = values.as_mut_ptr() as *mut BaseArray;
        unsafe { Vec::from_raw_parts(ptr, new_len, new_cap) }
    } else {
        let buf_ptr = vec.as_mut_ptr().cast::<BaseArray>();
        let slice = unsafe { slice::from_raw_parts(buf_ptr, new_len) };
        slice.to_vec()
    }
}

#[cfg(test)]
mod tests {
    use crate::koalabear::KoalaBear;
    use p3_field::extension::QuinticTrinomialExtensionField;
    use p3_field::{AbstractExtensionField, AbstractField, ExtensionField, Field, PackedValue};

    use super::*;

    type F = KoalaBear;
    type EF = QuinticTrinomialExtensionField<F>;

    #[test]
    fn flatten_to_base_test() {
        let num_ef = 100;
        let vec_ef: Vec<EF> = (0..num_ef).map(|_| rand::random()).collect();
        let vec_ef2 = vec_ef.clone();

        let vec_f: Vec<F> = unsafe { flatten_to_base(vec_ef) };
        let vec_f_tmp = vec_f.clone();
        let vec_ef3: Vec<EF> = unsafe { reconstitute_from_base(vec_f_tmp) };
        assert_eq!(vec_ef2, vec_ef3);

        let expect_f =
            vec_ef2.iter().flat_map(|ef| ef.as_base_slice()).cloned().collect::<Vec<F>>();
        assert_eq!(vec_f, expect_f);

        let vec_ef: Vec<EF> = (0..num_ef).map(|_| rand::random()).collect();

        let vec_ef_packed: Vec<<EF as ExtensionField<F>>::ExtensionPacking> = vec_ef
            .chunks(<F as Field>::Packing::WIDTH)
            .map(|chunk| {
                <EF as ExtensionField<F>>::ExtensionPacking::from_base_fn(|i| {
                    <F as Field>::Packing::from_fn(|j| {
                        chunk.get(j).map_or_else(F::zero, |value| value.as_base_slice()[i])
                    })
                })
            })
            .collect();

        let vec_ef_packed2 = vec_ef_packed.clone();

        let vec_f_packed: Vec<<F as Field>::Packing> = unsafe { flatten_to_base(vec_ef_packed) };
        let vec_f_packed_tmp = vec_f_packed.clone();
        let vec_ef3_packed: Vec<<EF as ExtensionField<F>>::ExtensionPacking> =
            unsafe { reconstitute_from_base(vec_f_packed_tmp) };
        assert_eq!(vec_ef_packed2, vec_ef3_packed);
        let expect_f_packed = vec_ef_packed2
            .iter()
            .flat_map(|ef| ef.as_base_slice())
            .cloned()
            .collect::<Vec<<F as Field>::Packing>>();

        assert_eq!(vec_f_packed, expect_f_packed);
    }
}
