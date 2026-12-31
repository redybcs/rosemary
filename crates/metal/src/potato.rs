//! `ROSEMARY_POTATO=1`: the least of a picture that still shows a game, for the most frames.
//!
//! Roblox's shaders go over from lamps and shadows to the light it keeps of each four studs
//! at some distance from the camera. Here that is no distance at all, so that no shader goes
//! through a lamp or looks up a shadow, and none of the shadows need be drawn. There is no
//! fog, sky, bloom or blur, textures are coarse, the scene is drawn at half the size unless
//! `ROSEMARY_WORLD_SCALE` says otherwise, and nothing of [`crate::shade`] is added.
//!
//! FIXME (ACCURACY): this is a deliberate change to what the program drew. It goes by where
//! Roblox's constants are, and leaves shaders alone that do not look like that.

use std::collections::HashMap;

use ash::vk;
use static_init::dynamic;

use crate::pipeline::clusters::instructions;

#[dynamic]
static ON: bool = std::env::var("ROSEMARY_POTATO").is_ok_and(|value| value == "1");

pub(crate) fn on() -> bool {
    *ON
}

/// How many levels coarser the textures of things are.
pub(crate) const COARSER: f32 = 2.0;

/// Whether nothing a pass draws is in the picture any more: it draws the shadows that
/// lamps or the sun throw, or softens those, or the smaller pictures that bloom is made of.
/// What has no colour is only drawn to be looked up, and softened shadows are kept in tall
/// images. `frame` is the size of the whole picture, if that is known.
pub(crate) fn is_left_out(
    colors: &[(vk::Format, u32, u32)],
    depth: Option<(vk::Format, u32, u32)>,
    frame: Option<(u32, u32)>,
) -> bool {
    // Not those of half the size, which are not told from what glass is drawn with.
    let bloom = |(width, height): (u32, u32)| {
        (2..8).any(|times| {
            let near = |whole: u32, part: u32| (whole >> times).abs_diff(part) <= 1;
            frame.is_some_and(|frame| near(frame.0, width) && near(frame.1, height))
        })
    };
    /// Taller than half of any screen, whose other pictures have this format too.
    const TALL: u32 = 2048;
    match (colors, depth) {
        ([], Some((format, width, height))) => format == vk::Format::D16_UNORM && width == height,
        ([(vk::Format::B10G11R11_UFLOAT_PACK32, width, height)], None) => bloom((*width, *height)),
        ([(vk::Format::R16G16B16A16_SFLOAT, width, height)], None) => {
            height >= width && *height >= TALL
        }
        _ => false,
    }
}

const OP_TYPE_INT: u32 = 21;
const OP_TYPE_FLOAT: u32 = 22;
const OP_TYPE_VECTOR: u32 = 23;
const OP_TYPE_IMAGE: u32 = 25;
const OP_TYPE_ARRAY: u32 = 28;
const OP_TYPE_RUNTIME_ARRAY: u32 = 29;
const OP_TYPE_STRUCT: u32 = 30;
const OP_TYPE_POINTER: u32 = 32;
const OP_CONSTANT: u32 = 43;
const OP_CONSTANT_COMPOSITE: u32 = 44;
const OP_CONSTANT_NULL: u32 = 46;
const OP_FUNCTION: u32 = 54;
const OP_VARIABLE: u32 = 59;
const OP_LOAD: u32 = 61;
const OP_ACCESS_CHAIN: u32 = 65;
const OP_COPY_OBJECT: u32 = 83;
const OP_KILL: u32 = 252;
const OP_DEMOTE: u32 = 5380;
const OP_EXT_INST: u32 = 12;
const OP_IMAGE_SAMPLE_IMPLICIT_LOD: u32 = 87;
const OP_IMAGE_SAMPLE_EXPLICIT_LOD: u32 = 88;
const OP_IMAGE_FETCH: u32 = 95;
const OP_F_MUL: u32 = 133;
const DIM_3D: u32 = 2;
const F_MIN: u32 = 37;

/// Which of a frame's constants these are, and how many there are at least.
const FOG: u32 = 10;
const LAMPS_UNTIL: u32 = 36;
const SHADOWS_UNTIL: u32 = 37;
const CONSTANTS: usize = 46;
/// So near that everything is farther.
const NOWHERE: f32 = -1e9;

/// Of the shader that makes the last picture of the scene's: how many constants it has,
/// how much of each picture there is in it, how far that of bloom goes, and those that no
/// shader of another kind has all of, which are for its colours.
const PICTURE_CONSTANTS: usize = 22;
const SHARES: u32 = 5;
const BLOOM_ENDS: u32 = 15;
const COLOURS: [u32; 5] = [2, 3, 4, 6, 7];

/// What becomes of the result of an instruction.
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
enum Change {
    Nothing,
    Nowhere,
    /// Kept only in some of its four parts.
    Kept([bool; 4]),
}

const NO_FOG: Change = Change::Kept([false, true, false, false]);
/// Nor rays of a sun that is not to be seen either.
const NO_BLUR: Change = Change::Kept([false, true, true, false]);

/// `words` without fog, lamps, shadows, bloom and blur, or `None` where there are none.
pub(crate) fn plain(words: &[u32]) -> Option<Vec<u32>> {
    let mut functions = None;
    // Numbers, types, and what loads and variables are of, by id.
    let mut numbers = HashMap::new();
    let mut types: HashMap<u32, &[u32]> = HashMap::new();
    let mut of = HashMap::new();
    let mut constants = HashMap::new();
    let mut changes = Vec::new();
    // What is known of the last picture's shader, if this is that.
    let mut colours = Vec::new();
    let mut blooms = Vec::new();
    let mut unblurred = Vec::new();
    for (at, i) in instructions(words) {
        match (i[0] & 0xffff, i) {
            (OP_TYPE_INT..=OP_TYPE_POINTER, [_, id, ..]) => {
                types.insert(*id, i);
            }
            (OP_CONSTANT, [_, _, id, value, ..]) => {
                numbers.insert(*id, *value);
            }
            (OP_VARIABLE, [_, kind, id, ..]) => {
                of.insert(*id, *kind);
            }
            (OP_FUNCTION, _) => {
                functions.get_or_insert(at);
            }
            (OP_ACCESS_CHAIN, [_, _, id, base, steps @ ..]) => {
                let steps = steps.iter().map(|step| numbers.get(step).copied());
                let told = of
                    .get(base)
                    .and_then(|pointer| constant(&types, *pointer, steps));
                if let Some(which) = told {
                    constants.insert(*id, which);
                }
            }
            (OP_LOAD, [_, kind, id, from, ..]) => {
                of.insert(*id, *kind);
                let Some(&(_, all, which)) = constants.get(from).filter(|(ty, ..)| ty == kind)
                else {
                    continue;
                };
                match (all, which) {
                    (CONSTANTS.., FOG) => changes.push((at, i, NO_FOG)),
                    (CONSTANTS.., _) => changes.push((at, i, Change::Nowhere)),
                    (_, SHARES) => unblurred.push((at, i, NO_BLUR)),
                    (_, BLOOM_ENDS) => blooms.push(*id),
                    (_, colour) => colours.push(colour),
                }
            }
            (OP_EXT_INST, [_, _, id, _, F_MIN, a, b])
                if blooms.contains(a) || blooms.contains(b) =>
            {
                blooms.push(*id);
            }
            (
                OP_IMAGE_SAMPLE_IMPLICIT_LOD | OP_IMAGE_SAMPLE_EXPLICIT_LOD,
                [_, _, _, _, at_most, ..],
            ) if blooms.contains(at_most) => unblurred.push((at, i, Change::Nothing)),
            (OP_IMAGE_FETCH, [_, _, _, image, ..]) if is_blocks(&types, of.get(image)) => {
                changes.push((at, i, Change::Nothing));
            }
            _ => {}
        }
    }
    if COLOURS.iter().all(|colour| colours.contains(colour)) {
        changes.append(&mut unblurred);
        changes.sort_unstable_by_key(|(at, ..)| *at);
    }
    let functions = functions.filter(|_| !changes.is_empty())?;
    let mut next = words[3];
    let mut new = || {
        next += 1;
        next - 1
    };
    // What the new instructions need, once of each kind.
    let mut before = Vec::new();
    let mut made: HashMap<(u32, Change), u32> = HashMap::new();
    let mut out = Vec::with_capacity(words.len() + 64);
    let mut copied = functions;
    let mut body = Vec::with_capacity(words.len() - functions + 64);
    for (at, i, change) in changes {
        let (kind, id) = (i[1], i[2]);
        body.extend_from_slice(&words[copied..at]);
        copied = at + i.len();
        let value = *made.entry((kind, change)).or_insert_with(|| {
            let value = new();
            match change {
                Change::Kept(parts) => {
                    let number = types[&kind][2];
                    let (zero, one) = (new(), new());
                    before.extend([4 << 16 | OP_CONSTANT, number, zero, 0]);
                    before.extend([4 << 16 | OP_CONSTANT, number, one, 1f32.to_bits()]);
                    before.extend([7 << 16 | OP_CONSTANT_COMPOSITE, kind, value]);
                    before.extend(parts.map(|kept| if kept { one } else { zero }));
                }
                Change::Nothing => before.extend([3 << 16 | OP_CONSTANT_NULL, kind, value]),
                Change::Nowhere => {
                    before.extend([4 << 16 | OP_CONSTANT, kind, value, NOWHERE.to_bits()]);
                }
            }
            value
        });
        if let Change::Kept(_) = change {
            let was = new();
            body.extend_from_slice(i);
            let result = body.len() - i.len() + 2;
            body[result] = was;
            body.extend([5 << 16 | OP_F_MUL, kind, id, was, value]);
        } else {
            body.extend([4 << 16 | OP_COPY_OBJECT, kind, id, value]);
        }
    }
    body.extend_from_slice(&words[copied..]);
    out.extend_from_slice(&words[..functions]);
    out.append(&mut before);
    out.append(&mut body);
    out[3] = next;
    Some(out)
}

/// Which of a frame's constants a shader goes by.
fn constants_of(words: &[u32]) -> std::collections::BTreeSet<u32> {
    let mut numbers = HashMap::new();
    let mut types: HashMap<u32, &[u32]> = HashMap::new();
    let mut pointers = HashMap::new();
    let mut told = std::collections::BTreeSet::<u32>::new();
    for (_, i) in instructions(words) {
        match (i[0] & 0xffff, i) {
            (OP_TYPE_INT..=OP_TYPE_POINTER, [_, id, ..]) => {
                types.insert(*id, i);
            }
            (OP_CONSTANT, [_, _, id, value, ..]) => {
                numbers.insert(*id, *value);
            }
            (OP_VARIABLE, [_, kind, id, ..]) => {
                pointers.insert(*id, *kind);
            }
            (OP_ACCESS_CHAIN, [_, _, _, base, _, _, _, which, ..]) => {
                let whole = pointers.get(base).and_then(|pointer| types.get(pointer));
                // A buffer of an array of a structure of the constants.
                let constants = (0..3).try_fold(*whole.and_then(|p| p.get(3)).unwrap_or(&0), {
                    |kind, _| types.get(&kind).and_then(|kind| kind.get(2)).copied()
                });
                let all = constants.and_then(|kind| types.get(&kind));
                if all.is_some_and(|all| {
                    all[0] & 0xffff == OP_TYPE_STRUCT && all.len() - 2 >= CONSTANTS
                }) {
                    told.extend(numbers.get(which));
                }
            }
            _ => {}
        }
    }
    told
}

/// Whether a fragment shader leaves holes where a texture has them, as a leaf's or a
/// fence's does: it drops what is fainter there than one of a frame's constants.
pub(crate) fn is_cut_out(words: &[u32]) -> bool {
    const FAINTEST: u32 = 43;
    let (told, drops) = (constants_of(words), instructions(words));
    let mut drops = drops.map(|(_, i)| i[0] & 0xffff);
    told.contains(&FAINTEST) && drops.any(|op| [OP_KILL, OP_DEMOTE].contains(&op))
}

/// Whether a fragment shader draws the sky, its sun, stars or clouds: told from all others
/// by which of a frame's constants it goes by.
pub(crate) fn is_sky(words: &[u32]) -> bool {
    const EXPOSURE: u32 = 12;
    const WINDOW: u32 = 32;
    // The camera's, and what there is of the light of the sky.
    const CLOUDS: [u32; 9] = [1, 2, 3, 22, 23, 24, 46, 47, 48];
    let told = constants_of(words);
    let count = |ops: &[u32]| {
        let all = instructions(words).map(|(_, i)| i[0] & 0xffff);
        all.filter(|op| ops.contains(op)).count()
    };
    let samples = count(&[OP_IMAGE_SAMPLE_IMPLICIT_LOD, OP_IMAGE_SAMPLE_EXPLICIT_LOD]);
    let blocks = count(&[OP_IMAGE_FETCH]) > 0;
    let only = |which: &[u32]| told.iter().eq(which);
    !blocks
        && (only(&[EXPOSURE]) && samples == 1
            || only(&[1, 2, 3, EXPOSURE, WINDOW])
            || CLOUDS.iter().all(|which| told.contains(which)) && !told.contains(&EXPOSURE))
}

/// The type, number of members and index of a constant that matters.
fn constant(
    types: &HashMap<u32, &[u32]>,
    pointer: u32,
    steps: impl ExactSizeIterator<Item = Option<u32>>,
) -> Option<(u32, usize, u32)> {
    let mut kind = *types.get(&pointer)?.get(3)?;
    let last = steps.len().checked_sub(1)?;
    for (index, step) in steps.enumerate() {
        let around = types.get(&kind)?;
        kind = match around[0] & 0xffff {
            OP_TYPE_STRUCT => *around.get(2 + step? as usize)?,
            OP_TYPE_ARRAY | OP_TYPE_RUNTIME_ARRAY => around[2],
            _ => return None,
        };
        if index == last {
            let (shape, step) = (types.get(&kind)?, step?);
            let float =
                |id| matches!(types.get(id), Some([head, _, 32]) if head & 0xffff == OP_TYPE_FLOAT);
            let of = |parts| {
                matches!(shape, [head, _, component, count]
                if head & 0xffff == OP_TYPE_VECTOR && *count == parts && float(component))
            };
            let all = around.len() - 2;
            let fits = match (all, step) {
                (CONSTANTS.., FOG) => of(4),
                (CONSTANTS.., LAMPS_UNTIL | SHADOWS_UNTIL) => float(&kind),
                (PICTURE_CONSTANTS, BLOOM_ENDS) => of(2),
                (PICTURE_CONSTANTS, _) if step == SHARES || COLOURS.contains(&step) => of(4),
                _ => false,
            };
            return (fits && around[0] & 0xffff == OP_TYPE_STRUCT).then_some((kind, all, step));
        }
    }
    None
}

/// Whether an image of this type is the one of which lamps reach where.
fn is_blocks(types: &HashMap<u32, &[u32]>, image: Option<&u32>) -> bool {
    let Some([head, _, sampled, DIM_3D, ..]) = image.and_then(|id| types.get(id)) else {
        return false;
    };
    head & 0xffff == OP_TYPE_IMAGE
        && matches!(types.get(sampled), Some([head, _, 32, _]) if head & 0xffff == OP_TYPE_INT)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// As Roblox's: a buffer of a frame's constants, some of them read, and a block.
    fn module(members: usize) -> Vec<u32> {
        let mut words = vec![0x0723_0203, 0x0001_0300, 0, 50, 0];
        let mut op = |code: u32, operands: &[u32]| {
            words.push((operands.len() as u32 + 1) << 16 | code);
            words.extend(operands);
        };
        op(OP_TYPE_INT, &[1, 32, 1]);
        op(OP_TYPE_FLOAT, &[2, 32]);
        op(OP_TYPE_VECTOR, &[3, 2, 4]);
        op(OP_TYPE_VECTOR, &[4, 1, 4]);
        op(OP_TYPE_IMAGE, &[5, 1, DIM_3D, 0, 0, 0, 1, 0]);
        let of = |at| if at < 34 { 3 } else { 2 };
        let all: Vec<_> = std::iter::once(6).chain((0..members).map(of)).collect();
        op(OP_TYPE_STRUCT, &all);
        op(OP_TYPE_STRUCT, &[7, 6]);
        op(OP_TYPE_RUNTIME_ARRAY, &[8, 7]);
        op(OP_TYPE_STRUCT, &[9, 8]);
        op(OP_TYPE_POINTER, &[10, 12, 9]);
        for (id, value) in [(11, 0), (12, 10), (13, 36), (14, 37), (15, 11)] {
            op(OP_CONSTANT, &[1, id, value]);
        }
        op(OP_VARIABLE, &[10, 16, 12]);
        op(OP_FUNCTION, &[17, 18, 0, 19]);
        for (chain, id, which, kind) in [
            (20, 21, 12, 3),
            (22, 23, 13, 2),
            (24, 25, 14, 2),
            (26, 27, 15, 3),
        ] {
            op(OP_ACCESS_CHAIN, &[30, chain, 16, 11, 11, 11, which]);
            op(OP_LOAD, &[kind, id, chain]);
        }
        op(OP_LOAD, &[5, 28, 31]);
        op(OP_IMAGE_FETCH, &[4, 29, 28, 32]);
        words
    }

    #[test]
    fn fog_lamps_and_shadows_are_left_out_of_a_shader() {
        let plain = plain(&module(50)).expect("it has them");
        let all: Vec<_> = instructions(&plain).map(|(_, i)| i.to_vec()).collect();
        let by = |id: u32| all.iter().find(|i| i.len() > 2 && i[2] == id).unwrap();
        // Every id is still made, once.
        for id in [21, 23, 25, 27, 29] {
            assert_eq!(all.iter().filter(|i| i.len() > 2 && i[2] == id).count(), 1);
        }
        assert_eq!(by(21)[0] & 0xffff, OP_F_MUL);
        let keeps = by(by(21)[4])[3..].iter().map(|&id| by(id)[3]);
        assert_eq!(keeps.collect::<Vec<_>>(), [0, 1f32.to_bits(), 0, 0]);
        for id in [23, 25] {
            assert_eq!(by(by(id)[3])[3], NOWHERE.to_bits());
        }
        assert_eq!(by(by(29)[3])[0] & 0xffff, OP_CONSTANT_NULL);
        // The colour beside the fog's is as it was.
        assert_eq!(by(27)[0] & 0xffff, OP_LOAD);
        assert!(plain[3] > 50);
    }

    #[test]
    fn integer_and_half_constants_are_not_fog_or_distances() {
        for (component, width) in [(1, 32), (2, 16)] {
            let mut words = module(50);
            let at = |code| {
                instructions(&words)
                    .find(|(_, i)| i[0] & 0xffff == code)
                    .unwrap()
                    .0
            };
            let (number, vector) = (at(OP_TYPE_FLOAT), at(OP_TYPE_VECTOR));
            words[number + 2] = width;
            words[vector + 2] = component;
            let made = plain(&words).unwrap();
            let loads = instructions(&made).filter(|(_, i)| i[0] & 0xffff == OP_LOAD);
            let ids: Vec<_> = loads.map(|(_, i)| i[2]).collect();
            assert!(ids.contains(&21));
            if width == 16 {
                assert!(ids.contains(&23) && ids.contains(&25));
            }
        }
    }

    #[test]
    fn a_material_is_not_the_sky() {
        assert!(!is_sky(&module(50)));
        assert!(!is_sky(&picture(&COLOURS)));
    }

    #[test]
    fn a_shader_with_other_constants_only_loses_its_lamps() {
        let plain = plain(&module(40)).unwrap();
        let loads = instructions(&plain).filter(|(_, i)| i[0] & 0xffff == OP_LOAD);
        assert_eq!(loads.count(), 5);
    }

    /// Beside [`module`]: the last picture's shader, with its blur, bloom and `colours`.
    fn picture(colours: &[u32]) -> Vec<u32> {
        let mut words = vec![0x0723_0203, 0x0001_0300, 0, 90, 0];
        let mut op = |code: u32, operands: &[u32]| {
            words.push((operands.len() as u32 + 1) << 16 | code);
            words.extend(operands);
        };
        op(OP_TYPE_INT, &[1, 32, 0]);
        op(OP_TYPE_FLOAT, &[2, 32]);
        op(OP_TYPE_VECTOR, &[3, 2, 4]);
        op(OP_TYPE_VECTOR, &[4, 2, 2]);
        let of = |at| if (12..20).contains(&at) { 4 } else { 3 };
        let all: Vec<_> = std::iter::once(6).chain((0..22).map(of)).collect();
        op(OP_TYPE_STRUCT, &all);
        op(OP_TYPE_STRUCT, &[7, 6]);
        op(OP_TYPE_POINTER, &[10, 12, 7]);
        for value in 0..22 {
            op(OP_CONSTANT, &[1, 20 + value, value]);
        }
        op(OP_VARIABLE, &[10, 16, 12]);
        op(OP_FUNCTION, &[17, 18, 0, 19]);
        for (at, colour) in colours.iter().chain(&[SHARES]).enumerate() {
            let at = at as u32;
            op(OP_ACCESS_CHAIN, &[11, 50 + at, 16, 20, 20 + colour]);
            op(OP_LOAD, &[3, 60 + at, 50 + at]);
        }
        op(OP_ACCESS_CHAIN, &[12, 70, 16, 20, 20 + BLOOM_ENDS]);
        op(OP_LOAD, &[4, 71, 70]);
        op(OP_EXT_INST, &[4, 72, 5, F_MIN, 80, 71]);
        op(OP_IMAGE_SAMPLE_IMPLICIT_LOD, &[3, 73, 81, 72, 0]);
        op(OP_IMAGE_SAMPLE_IMPLICIT_LOD, &[3, 74, 82, 80, 0]);
        words
    }

    #[test]
    fn bloom_and_blur_are_left_out_of_the_last_picture_alone() {
        let plain = plain(&picture(&COLOURS)).expect("it has them");
        let made = |id: u32| {
            let made = instructions(&plain).find(|(_, i)| i.len() > 2 && i[2] == id);
            made.unwrap().1.to_vec()
        };
        assert_eq!(made(made(73)[3])[0] & 0xffff, OP_CONSTANT_NULL);
        // The scene itself is still in it.
        assert_eq!(made(74)[0] & 0xffff, OP_IMAGE_SAMPLE_IMPLICIT_LOD);
        let blur = made(65);
        assert_eq!(blur[0] & 0xffff, OP_F_MUL);
        let keeps: Vec<_> = made(blur[4])[3..].iter().map(|&id| made(id)[3]).collect();
        assert_eq!(keeps, [0f32, 1.0, 1.0, 0.0].map(f32::to_bits));
        // What makes the bloom has some of the same constants, not all.
        assert_eq!(super::plain(&picture(&[2, 7])), None);
    }

    /// `ROSEMARY_SPIRV_DIR`: a directory of a program's own shaders, to see what of them
    /// is changed. The changed ones are left beside them, for a validator.
    #[test]
    fn a_programs_own_shaders() {
        let Some(directory) = std::env::var_os("ROSEMARY_SPIRV_DIR") else {
            return;
        };
        for entry in std::fs::read_dir(directory).unwrap().flatten() {
            let path = entry.path().join("0-0.spv");
            let Ok(bytes) = std::fs::read(&path) else {
                continue;
            };
            let words = ash::util::read_spv(&mut std::io::Cursor::new(bytes)).unwrap();
            if is_cut_out(&words) {
                println!("cut {}", entry.file_name().display());
            }
            if is_sky(&words) {
                println!("sky {}", entry.file_name().display());
            }
            for (name, changed) in [
                ("plain", plain(&words)),
                ("telling", crate::gpu::rays::telling(&words)),
                ("gloss", crate::gloss::told_for_test(&words)),
                ("crisp", crate::crisp::halved_for_test(&words)),
                ("clouds", crate::clouds::finer_for_test(&words)),
            ] {
                let Some(changed) = changed else { continue };
                println!("{name} {}", entry.file_name().display());
                let bytes: Vec<u8> = changed.iter().flat_map(|w| w.to_le_bytes()).collect();
                std::fs::write(path.with_file_name(format!("{name}.spv")), bytes).unwrap();
            }
        }
    }

    #[test]
    fn a_scene_and_its_screen_are_no_shadows() {
        let left_out = |colors: &[_], depth| is_left_out(colors, depth, Some((2560, 1440)));
        let bloom = vk::Format::B10G11R11_UFLOAT_PACK32;
        assert!(left_out(&[(bloom, 640, 360)], None) && left_out(&[(bloom, 80, 45)], None));
        assert!(!left_out(&[(bloom, 1280, 720)], None) && !left_out(&[(bloom, 256, 256)], None));
        assert!(!is_left_out(&[(bloom, 640, 360)], None, None));
        let (d16, d32) = (vk::Format::D16_UNORM, vk::Format::D32_SFLOAT);
        let (half, screen) = (
            vk::Format::R16G16B16A16_SFLOAT,
            vk::Format::A2B10G10R10_UNORM_PACK32,
        );
        assert!(left_out(&[], Some((d16, 2080, 2080))));
        assert!(left_out(&[(half, 4096, 7680)], None));
        assert!(left_out(&[(half, 2080, 2080)], None));
        let scene = (screen, 2560, 1440);
        assert!(!left_out(&[scene], Some((d32, 2560, 1440))));
        assert!(!left_out(&[], Some((d32, 2560, 1440))));
        assert!(!left_out(&[(half, 3840, 2160)], None));
        assert!(!left_out(&[(half, 720, 1280)], None));
    }
}
