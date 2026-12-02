//! Optional PCS stage measurements.
use crate::merkle::{MmcsCommitObserver, MmcsCommitPhase};
use std::{collections::BTreeMap, time::Duration};

#[cfg(feature = "profile")]
use std::{cell::RefCell, time::Instant};

#[cfg(feature = "profile")]
thread_local! {
    static PROFILE_MS: RefCell<BTreeMap<&'static str, u128>> = RefCell::new(BTreeMap::new());
}

pub fn reset() {
    #[cfg(feature = "profile")]
    PROFILE_MS.with(|profile| profile.borrow_mut().clear());
}

pub fn take() -> BTreeMap<String, u128> {
    #[cfg(feature = "profile")]
    return PROFILE_MS.with(|profile| {
        std::mem::take(&mut *profile.borrow_mut())
            .into_iter()
            .map(|(key, value)| (key.to_string(), value))
            .collect()
    });

    #[cfg(not(feature = "profile"))]
    BTreeMap::new()
}

#[inline]
pub fn add_ms(label: &'static str, elapsed: u128) {
    #[cfg(feature = "profile")]
    PROFILE_MS.with(|profile| {
        *profile.borrow_mut().entry(label).or_default() += elapsed;
    });

    #[cfg(not(feature = "profile"))]
    let _ = (label, elapsed);
}

#[inline]
pub fn time<T>(label: &'static str, run: impl FnOnce() -> T) -> T {
    let start = Timer::start();
    let output = run();
    add_ms(label, start.elapsed().as_millis());
    output
}

pub struct Timer {
    #[cfg(feature = "profile")]
    start: Instant,
}

impl Timer {
    #[inline]
    pub fn start() -> Self {
        Self {
            #[cfg(feature = "profile")]
            start: Instant::now(),
        }
    }

    #[inline]
    pub fn elapsed(&self) -> Duration {
        #[cfg(feature = "profile")]
        return self.start.elapsed();

        #[cfg(not(feature = "profile"))]
        Duration::ZERO
    }
}

#[derive(Default)]
pub struct MmcsCommitProfiler {
    #[cfg(feature = "profile")]
    leaf_hash_start: Option<Timer>,
    #[cfg(feature = "profile")]
    tree_build_start: Option<Timer>,
}

impl MmcsCommitProfiler {
    pub fn new() -> Self {
        Self::default()
    }
}

impl MmcsCommitObserver for MmcsCommitProfiler {
    #[inline]
    fn start(&mut self, phase: MmcsCommitPhase) {
        #[cfg(feature = "profile")]
        match phase {
            MmcsCommitPhase::LeafHash => self.leaf_hash_start = Some(Timer::start()),
            MmcsCommitPhase::TreeBuild => self.tree_build_start = Some(Timer::start()),
        }
        #[cfg(not(feature = "profile"))]
        let _ = phase;
    }

    #[inline]
    fn end(&mut self, phase: MmcsCommitPhase) {
        #[cfg(feature = "profile")]
        {
            let (slot, label) = match phase {
                MmcsCommitPhase::LeafHash => {
                    (&mut self.leaf_hash_start, "commit.mmcs_leaf_hash_ms")
                }
                MmcsCommitPhase::TreeBuild => {
                    (&mut self.tree_build_start, "commit.mmcs_tree_build_ms")
                }
            };
            if let Some(start) = slot.take() {
                add_ms(label, start.elapsed().as_millis());
            }
        }
        #[cfg(not(feature = "profile"))]
        let _ = phase;
    }
}
