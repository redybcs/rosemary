//! `ROSEMARY_SHADOW_EVERY` and `ROSEMARY_REFLECTION_EVERY`: draw Roblox's shadow maps, and
//! the small pictures of what is about that surfaces reflect, only every so many times, and
//! use what was drawn last in between.
//!
//! A shadow map is only used again while its light sees it from the very same place: one of
//! the sun's moves along with the camera, and is drawn anew then. What moves in its light
//! throws its shadow that many times less often.
//!
//! FIXME (ACCURACY): this is a deliberate change to what the program drew, told by the shape
//! of the images it draws into.

use std::sync::Mutex;

use ash::vk;
use static_init::dynamic;

/// How often: every so many times, or `None` for each.
fn every(name: &str) -> Option<u32> {
    std::env::var(name).ok().and_then(|value| often(&value))
}

fn often(value: &str) -> Option<u32> {
    let every = value.trim().parse().ok()?;
    (2..=MOST).contains(&every).then_some(every)
}

const MOST: u32 = 60;

#[dynamic]
static SHADOWS: Option<u32> = every("ROSEMARY_SHADOW_EVERY");
#[dynamic]
static REFLECTIONS: Option<u32> = every("ROSEMARY_REFLECTION_EVERY");

pub(crate) fn on() -> bool {
    SHADOWS.is_some() || REFLECTIONS.is_some()
}

type Attachment = (vk::Format, u32, u32);

/// Whether a pass draws a shadow map, which may be used again: see [`shadow`].
pub(crate) fn is_shadow(colors: &[Attachment], depth: Option<Attachment>) -> bool {
    SHADOWS.is_some() && shadow_shaped(colors, depth)
}

fn shadow_shaped(colors: &[Attachment], depth: Option<Attachment>) -> bool {
    colors.is_empty()
        && matches!(depth, Some((vk::Format::D16_UNORM, width, height)) if width == height)
}

/// How much of a shader's constants tells where a light sees from: a matrix.
pub(crate) const SEEN_FROM: usize = 64;

/// The shadow maps, each with where it was drawn from and how often it was used again.
struct Maps(Vec<(vk::Image, [u8; SEEN_FROM], u32)>);

/// More are none that are still drawn.
const MAPS: usize = 64;

impl Maps {
    fn again(&mut self, image: vk::Image, from: &[u8; SEEN_FROM], every: u32) -> bool {
        let Some(map) = self.0.iter_mut().find(|(known, ..)| *known == image) else {
            if self.0.len() == MAPS {
                self.0.remove(0);
            }
            self.0.push((image, *from, 0));
            return false;
        };
        let again = map.1 == *from && map.2 + 1 < every;
        (map.1, map.2) = (*from, if again { map.2 + 1 } else { 0 });
        again
    }
}

/// Whether `image`, about to be drawn as a light sees it `from` there, may stay as it is.
pub(crate) fn shadow(image: vk::Image, from: &[u8; SEEN_FROM]) -> bool {
    static KNOWN: Mutex<Maps> = Mutex::new(Maps(Vec::new()));
    let mut known = KNOWN.lock().unwrap_or_else(|e| e.into_inner());
    SHADOWS.is_some_and(|every| known.again(image, from, every))
}

/// Counts the sides of what is about: a pass that clears its image begins one, and others
/// go on with it.
#[derive(Default)]
struct Sides(u32);

/// A cube has six, and there are two, which take turns.
const BOTH: u32 = 12;

impl Sides {
    /// Whether a pass is of a time that is left out.
    fn left_out(&mut self, begins: bool, every: u32) -> bool {
        let of = self.0.saturating_sub(u32::from(!begins)) / BOTH;
        self.0 = self.0.wrapping_add(u32::from(begins));
        !of.is_multiple_of(every)
    }
}

/// Whether to leave out a pass that draws what is about for surfaces to reflect. `begins` is
/// whether it clears its image first.
pub(crate) fn is_old_reflection(
    colors: &[Attachment],
    depth: Option<Attachment>,
    begins: bool,
) -> bool {
    static DRAWN: Mutex<Sides> = Mutex::new(Sides(0));
    let mut drawn = DRAWN.lock().unwrap_or_else(|e| e.into_inner());
    REFLECTIONS
        .filter(|_| reflection_shaped(colors, depth))
        .is_some_and(|every| drawn.left_out(begins, every))
}

fn reflection_shaped(colors: &[Attachment], depth: Option<Attachment>) -> bool {
    const LARGEST: u32 = 256;
    let ([(vk::Format::B10G11R11_UFLOAT_PACK32, width, height)], Some((format, ..))) =
        (colors, depth)
    else {
        return false;
    };
    width == height && *width <= LARGEST && format == vk::Format::D32_SFLOAT
}

#[cfg(test)]
mod tests {
    use super::*;
    use ash::vk::Handle;

    #[test]
    fn only_a_number_of_times_counts() {
        assert_eq!(often("4"), Some(4));
        for not in ["1", "0", "-2", "61", "two", ""] {
            assert_eq!(often(not), None, "{not}");
        }
    }

    #[test]
    fn a_shadow_map_stays_while_its_light_does_and_not_for_long() {
        let (sun, lamp) = (vk::Image::from_raw(1), vk::Image::from_raw(2));
        let (here, there) = ([1; SEEN_FROM], [2; SEEN_FROM]);
        let mut maps = Maps(Vec::new());
        let again: Vec<_> = (0..7).map(|_| maps.again(lamp, &here, 3)).collect();
        assert_eq!(again, [false, true, true, false, true, true, false]);
        // One that moves is drawn each time, whatever the other does.
        for from in [&here, &there, &here, &there] {
            assert!(!maps.again(sun, from, 3));
        }
        assert!(maps.again(sun, &there, 3) && maps.again(lamp, &here, 3));
        for other in 3..200 {
            maps.again(vk::Image::from_raw(other), &here, 3);
        }
        assert!(maps.0.len() <= MAPS);
    }

    #[test]
    fn both_cubes_are_drawn_whole_and_then_left() {
        let mut sides = Sides::default();
        // Each side begins and is gone on with once.
        let left: Vec<_> = (0..BOTH * 4)
            .flat_map(|_| [true, false].map(|begins| sides.left_out(begins, 2)))
            .collect();
        let of_both = BOTH as usize * 2;
        for (at, times) in left.chunks(of_both).enumerate() {
            assert!(times.iter().all(|left| *left == (at % 2 == 1)), "{at}");
        }
    }

    #[test]
    fn a_scene_is_neither() {
        let screen = vk::Format::A2B10G10R10_UNORM_PACK32;
        let about = vk::Format::B10G11R11_UFLOAT_PACK32;
        let (d16, d32) = (vk::Format::D16_UNORM, vk::Format::D32_SFLOAT);
        let scene = ([(screen, 2560, 1440)], Some((d32, 2560, 1440)));
        assert!(!shadow_shaped(&scene.0, scene.1) && !reflection_shaped(&scene.0, scene.1));
        assert!(shadow_shaped(&[], Some((d16, 2080, 2080))));
        assert!(!shadow_shaped(&[], Some((d32, 2560, 1440))));
        assert!(reflection_shaped(
            &[(about, 128, 128)],
            Some((d32, 128, 128))
        ));
        // One of the smaller pictures bloom is made of.
        assert!(!reflection_shaped(&[(about, 128, 128)], None));
    }
}
