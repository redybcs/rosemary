//! `ROSEMARY_AUTO_QUALITY`: as much of what Rosemary adds to a picture as leaves so many
//! frames a second.
//!
//! What counts is how long the device works on a frame, not how many there are: where the
//! processor is what holds a game up, a lesser picture would not help. The costliest goes
//! first, and then the scene is drawn smaller. All of it comes back, one at a time and more
//! slowly each time that turns out to be too much.

use std::sync::Mutex;
use std::sync::atomic::{AtomicU32, AtomicU64, AtomicUsize, Ordering};
use std::time::{Duration, Instant};

use static_init::dynamic;

#[dynamic]
static TARGET: Option<f32> = std::env::var("ROSEMARY_AUTO_QUALITY")
    .ok()
    .and_then(|value| value.trim().parse::<f32>().ok())
    .filter(|rate| rate.is_finite() && *rate >= 1.0);

pub(crate) fn on() -> bool {
    TARGET.is_some()
}

/// What can be done without.
#[derive(Clone, Copy, PartialEq, Debug)]
pub(crate) enum Cut {
    /// The light surfaces give one another.
    Bounce,
    /// Shadows of lamps and the sun.
    Shadows,
    Corners,
    /// Some of the scene's width and height.
    Size(f32),
}

/// What there is to do without, in that order.
#[dynamic]
static CUTS: Vec<Cut> = {
    let shade = [
        (crate::shade::wants_bounce(), Cut::Bounce),
        (crate::shade::wants_shadows(), Cut::Shadows),
        (crate::shade::wants_corners(), Cut::Corners),
    ];
    let shade = shade.into_iter().filter(|(wanted, _)| *wanted);
    let sizes = [0.85, 0.7, 0.6, 0.5].map(Cut::Size);
    shade.map(|(_, cut)| cut).chain(sizes).collect()
};

/// How many of [`CUTS`] are made.
static MADE: AtomicUsize = AtomicUsize::new(0);

fn made() -> &'static [Cut] {
    match on() {
        true => &CUTS[..MADE.load(Ordering::Relaxed)],
        false => &[],
    }
}

pub(crate) fn without(cut: Cut) -> bool {
    made().contains(&cut)
}

/// How much of its width and height a scene is to be drawn at, at most.
pub(crate) fn size() -> f32 {
    made().iter().fold(1.0, |least, cut| match cut {
        Cut::Size(size) => size.min(least),
        _ => least,
    })
}

/// How long the device was at work since the last look, and for how many frames.
static NANOS: AtomicU64 = AtomicU64::new(0);
static FRAMES: AtomicU32 = AtomicU32::new(0);

/// The device worked from one of its `ticks` to the other, of so many nanoseconds each.
pub(crate) fn worked([from, to]: [u64; 2], period: f64) {
    /// Work may begin before what was submitted ahead of it is done.
    static UNTIL: AtomicU64 = AtomicU64::new(0);
    if on() {
        let from = UNTIL.fetch_max(to, Ordering::Relaxed).max(from);
        let nanos = to.saturating_sub(from) as f64 * period;
        NANOS.fetch_add(nanos as u64, Ordering::Relaxed);
    }
}

const LOOK: Duration = Duration::from_secs(1);
/// Fewer are of a menu, or of a game that is loading.
const FEWEST: u32 = 10;

/// A frame of a scene is done.
pub(crate) fn frame() {
    static LOOKED: Mutex<Option<(Instant, Governor)>> = Mutex::new(None);
    let Some(target) = *TARGET else {
        return;
    };
    FRAMES.fetch_add(1, Ordering::Relaxed);
    let mut looked = LOOKED.lock().unwrap_or_else(|e| e.into_inner());
    let (at, governor) = looked.get_or_insert_with(|| (Instant::now(), Governor::new()));
    if at.elapsed() < LOOK {
        return;
    }
    *at = Instant::now();
    let frames = FRAMES.swap(0, Ordering::Relaxed);
    let nanos = NANOS.swap(0, Ordering::Relaxed);
    if frames < FEWEST {
        return;
    }
    let share = nanos as f32 / frames as f32 * 1e-9 * target;
    let before = MADE.load(Ordering::Relaxed);
    let after = governor.look(share, before, CUTS.len());
    if after != before {
        MADE.store(after, Ordering::Relaxed);
        crate::gpu::trace(format!("Auto quality: without {:?}", &CUTS[..after]));
    }
}

/// Decides, a second at a time.
struct Governor {
    /// For how many looks there was time to spare, and how many it takes.
    spare: u32,
    patience: u32,
    /// How many looks ago something came back.
    returned: u32,
}

/// How much of a frame's time is too much, and how little is enough for more.
const TOO_MUCH: f32 = 0.95;
const ENOUGH: f32 = 0.65;
const PATIENCE: u32 = 5;
const MOST_PATIENCE: u32 = 160;

impl Governor {
    const fn new() -> Self {
        Self {
            spare: 0,
            patience: PATIENCE,
            returned: u32::MAX,
        }
    }

    /// How many cuts to make of `most`, where a frame takes this `share` of its time with
    /// `made` of them.
    fn look(&mut self, share: f32, made: usize, most: usize) -> usize {
        self.returned = self.returned.saturating_add(1);
        if share > TOO_MUCH {
            self.spare = 0;
            if self.returned <= PATIENCE {
                self.patience = (self.patience * 2).min(MOST_PATIENCE);
            }
            return (made + 1).min(most);
        }
        self.spare = if share < ENOUGH { self.spare + 1 } else { 0 };
        if made == 0 || self.spare < self.patience {
            return made;
        }
        (self.spare, self.returned) = (0, 0);
        made - 1
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// How much is cut over so many looks, where each cut leaves this much of a frame.
    fn cuts(governor: &mut Governor, shares: &[f32], looks: usize) -> Vec<usize> {
        let mut made = 0;
        let next = |_| {
            made = governor.look(shares[made], made, shares.len() - 1);
            made
        };
        (0..looks).map(next).collect()
    }

    #[test]
    fn a_slow_frame_loses_no_more_than_it_has_to() {
        let made = cuts(&mut Governor::new(), &[2.0, 1.2, 0.9, 0.5], 30);
        assert_eq!(made[..3], [1, 2, 2]);
        assert!(made[2..].iter().all(|made| *made == 2));
        // Nor more than there is.
        assert_eq!(cuts(&mut Governor::new(), &[2.0, 1.5], 9), [1; 9]);
        assert_eq!(cuts(&mut Governor::new(), &[0.9, 0.5], 9), [0; 9]);
    }

    #[test]
    fn what_was_too_much_comes_back_ever_more_rarely() {
        // With the cut there is time to spare, and without it too little.
        let made = cuts(&mut Governor::new(), &[1.1, 0.5], 600);
        let returned = made.windows(2).filter(|pair| pair[0] > pair[1]).count();
        assert!((3..=8).contains(&returned), "{returned}");
    }

    #[test]
    fn it_comes_back_once_there_is_time() {
        let mut governor = Governor::new();
        assert_eq!(governor.look(1.5, 0, 3), 1);
        let made = (0..PATIENCE).fold(1, |made, _| governor.look(0.3, made, 3));
        assert_eq!(made, 0);
    }
}
