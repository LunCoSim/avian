//! Threads that share the work of a physics step.
//!
//! The solver splits its work many times in each substep, and each part takes only some
//! tens of microseconds. Waking a sleeping thread takes longer than that, so the threads
//! of a [`Crew`] stay awake between the parts and look for the next one. They sleep when
//! no work has come for a while, which is what happens when the step ends.
//!
//! The order in which the parts are done is not defined, so they must not depend on each
//! other.

use alloc::sync::Arc;
use core::{
    cell::UnsafeCell,
    sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering},
    time::Duration,
};
use std::thread::{self, JoinHandle};

use crate::utils::Instant;

/// How long a thread looks for the next part before it sleeps. This is longer than the
/// serial work between two parts of a step.
const PATIENCE: Duration = Duration::from_micros(300);
/// Tries between two looks at the clock.
const TRIES: usize = 64;

/// One division of work: a function to call with each index.
type Job = *const (dyn Fn(usize) + Sync);

/// What the threads share. `claims` holds the number of the job in its upper half, then
/// the number of parts and the number of claimed parts in 16 bits each.
struct Board {
    claims: AtomicU64,
    job: UnsafeCell<Option<Job>>,
    finished: AtomicUsize,
    failed: AtomicBool,
    closed: AtomicBool,
    asleep: Vec<AtomicBool>,
}

// SAFETY: `job` is written only while no part can be claimed, and read only by the holder
// of a claimed part. The function that it points to is `Sync`.
unsafe impl Send for Board {}
// SAFETY: As above.
unsafe impl Sync for Board {}

const PARTS: u64 = 0xffff;

impl Board {
    /// Claim a part of the current job.
    fn claim(&self) -> Option<usize> {
        let mut claims = self.claims.load(Ordering::Acquire);
        loop {
            let (parts, next) = (claims >> 16 & PARTS, claims & PARTS);
            if next >= parts {
                return None;
            }
            match self.claims.compare_exchange_weak(
                claims,
                claims + 1,
                Ordering::AcqRel,
                Ordering::Acquire,
            ) {
                Ok(_) => return Some(next as usize),
                Err(now) => claims = now,
            }
        }
    }

    /// Do one part, if there is one to claim.
    fn work(&self) -> bool {
        let Some(part) = self.claim() else {
            return false;
        };
        let _finish = Finish(self);
        // SAFETY: The claimed part is not finished, so `Crew::run` has not returned and the
        // job that it published is still there.
        unsafe {
            let job = (*self.job.get()).expect("a claimed part has a job");
            (*job)(part);
        }
        true
    }

    /// Work until the crew is dismissed.
    fn attend(&self, member: usize) {
        let mut since = Instant::now();
        while !self.closed.load(Ordering::Acquire) {
            if self.work() {
                since = Instant::now();
                continue;
            }
            for _ in 0..TRIES {
                core::hint::spin_loop();
                let claims = self.claims.load(Ordering::Relaxed);
                if claims & PARTS < claims >> 16 & PARTS {
                    break;
                }
            }
            if since.elapsed() < PATIENCE {
                // Leave the core to other work on a busy computer.
                thread::yield_now();
                continue;
            }
            // Either this sees the next job, or the one who publishes it sees the flag.
            self.asleep[member].store(true, Ordering::SeqCst);
            let claims = self.claims.load(Ordering::SeqCst);
            if claims & PARTS >= claims >> 16 & PARTS && !self.closed.load(Ordering::SeqCst) {
                thread::park();
            }
            self.asleep[member].store(false, Ordering::SeqCst);
            since = Instant::now();
        }
    }
}

/// Counts a claimed part as finished, also when it panics.
struct Finish<'a>(&'a Board);

impl Drop for Finish<'_> {
    fn drop(&mut self) {
        if thread::panicking() {
            self.0.failed.store(true, Ordering::Relaxed);
        }
        self.0.finished.fetch_add(1, Ordering::Release);
    }
}

/// Keeps the job alive until every part is finished, also when the caller's part panics.
struct Wait<'a>(&'a Board, usize);

impl Drop for Wait<'_> {
    fn drop(&mut self) {
        // Parts that are left after a panic are given up.
        while self.0.claim().is_some() {
            self.0.finished.fetch_add(1, Ordering::Release);
        }
        let mut tries = 0_usize;
        while self.0.finished.load(Ordering::Acquire) < self.1 {
            tries += 1;
            if tries.is_multiple_of(TRIES) {
                thread::yield_now();
            } else {
                core::hint::spin_loop();
            }
        }
    }
}

/// Threads that share the work of a physics step.
#[derive(Default)]
pub(crate) struct Crew {
    board: Option<Arc<Board>>,
    members: Vec<JoinHandle<()>>,
}

impl Crew {
    /// Have a thread for each of `parts` parts, the caller's included, but no more than the
    /// compute pool has.
    pub(crate) fn hire(&mut self, parts: usize) {
        let allowed = bevy::tasks::ComputeTaskPool::try_get().map_or(1, |pool| pool.thread_num());
        let members = parts.min(allowed).saturating_sub(1);
        if members <= self.members.len() {
            return;
        }
        self.dismiss();
        let board = Arc::new(Board {
            claims: AtomicU64::new(0),
            job: UnsafeCell::new(None),
            finished: AtomicUsize::new(0),
            failed: AtomicBool::new(false),
            closed: AtomicBool::new(false),
            asleep: (0..members).map(|_| AtomicBool::new(false)).collect(),
        });
        // Fewer threads, or none, only make the step slower.
        self.members = (0..members)
            .map_while(|member| {
                let board = board.clone();
                thread::Builder::new()
                    .name(format!("physics-{member}"))
                    .spawn(move || board.attend(member))
                    .ok()
            })
            .collect();
        self.board = Some(board);
    }

    /// The number of parts that can be worked on at the same time.
    pub(crate) fn len(&self) -> usize {
        self.members.len() + 1
    }

    /// Work on each item. The items are done in any order and on any thread.
    ///
    /// A part must not divide its own work with the same crew.
    pub(crate) fn for_each<T: Send>(&mut self, items: &mut [T], work: impl Fn(&mut T) + Sync) {
        let parts = items.len();
        let board = match &self.board {
            Some(board) if self.len() > 1 && parts > 1 && parts < PARTS as usize => board,
            _ => return items.iter_mut().for_each(work),
        };
        struct Items<T>(*mut T);
        // SAFETY: Each item is used by one thread at a time, and `T` is `Send`.
        unsafe impl<T: Send> Sync for Items<T> {}
        impl<T> Items<T> {
            /// # Safety
            /// The index must be in bounds, and nothing else may use the item.
            #[allow(clippy::mut_from_ref)]
            unsafe fn get(&self, index: usize) -> &mut T {
                // SAFETY: By the contract of this function.
                unsafe { &mut *self.0.add(index) }
            }
        }
        let items = Items(items.as_mut_ptr());
        // SAFETY: Each index below `parts` is claimed once.
        let job = |index: usize| work(unsafe { items.get(index) });
        let job: &(dyn Fn(usize) + Sync) = &job;

        // SAFETY: Every part of the last job is claimed and finished, so no thread reads
        // `job`. Only the lifetime is erased, and `Wait` keeps the function alive until
        // no thread uses it.
        unsafe {
            *board.job.get() = Some(core::mem::transmute::<
                *const (dyn Fn(usize) + Sync + '_),
                *const (dyn Fn(usize) + Sync + 'static),
            >(job));
        }
        board.failed.store(false, Ordering::Relaxed);
        board.finished.store(0, Ordering::Relaxed);
        let number = (board.claims.load(Ordering::Relaxed) >> 32).wrapping_add(1);
        board
            .claims
            .store(number << 32 | (parts as u64) << 16, Ordering::SeqCst);
        for (asleep, member) in board.asleep.iter().zip(&self.members) {
            if asleep.load(Ordering::SeqCst) {
                member.thread().unpark();
            }
        }
        let wait = Wait(board, parts);
        while board.work() {}
        drop(wait);
        assert!(
            !board.failed.load(Ordering::Relaxed),
            "a thread of the physics step panicked"
        );
    }

    fn dismiss(&mut self) {
        if let Some(board) = self.board.take() {
            board.closed.store(true, Ordering::SeqCst);
        }
        for member in self.members.drain(..) {
            member.thread().unpark();
            // A part that panicked was reported when it was done.
            let _ = member.join();
        }
    }
}

impl Drop for Crew {
    fn drop(&mut self) {
        self.dismiss();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn crew(members: usize) -> Crew {
        bevy::tasks::ComputeTaskPool::get_or_init(|| {
            bevy::tasks::TaskPoolBuilder::new().num_threads(4).build()
        });
        let mut crew = Crew::default();
        crew.hire(members);
        crew
    }

    #[test]
    fn every_item_is_done_once() {
        let mut crew = crew(4);
        for round in 0..20_000_usize {
            let mut items = vec![0_usize; round % 9];
            crew.for_each(&mut items, |item| *item += 1);
            assert!(
                items.iter().all(|item| *item == 1),
                "round {round}: {items:?}"
            );
            if round % 4_000 == 0 {
                // The threads fall asleep and must wake up again.
                thread::sleep(PATIENCE * 4);
            }
        }
    }

    #[test]
    fn a_panic_reaches_the_caller_and_the_crew_goes_on() {
        let mut crew = crew(3);
        for bad in 0..6 {
            let mut items: Vec<_> = (0..6).collect();
            let result = std::panic::catch_unwind(core::panic::AssertUnwindSafe(|| {
                crew.for_each(&mut items, |item| assert_ne!(*item, bad));
            }));
            assert!(result.is_err(), "part {bad}");
            let mut items = [0; 6];
            crew.for_each(&mut items, |item| *item = 1);
            assert_eq!(items, [1; 6]);
        }
    }
}
