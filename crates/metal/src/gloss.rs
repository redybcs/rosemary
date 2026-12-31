//! `ROSEMARY_OVERDRIVE`: how rough the surfaces of a scene are and how much they reflect,
//! for rays to find what is to be seen in them.
//!
//! Roblox's shaders work both out for its own light, and tell no one. Those of what hides
//! what is behind it have them written to a buffer as well, for each pixel by the surface
//! nearest there: how near it is comes first in a number, and the greatest one stays. Those
//! of water, which does not hide it, only say that they are.
//!
//! FIXME (ACCURACY): a shader is told by the constants of Roblox's own formulas. One that
//! has others is left alone, and what it draws reflects nothing more than it did.

use std::sync::Mutex;

use ash::vk;

use crate::gpu::{self, Gpu, GpuBuffer};
use crate::pipeline::clusters::{HEADER, instructions};

/// Pixels there is room for, across and down. As `gloss.glsl` has it.
const ACROSS: u32 = 4096;
const DOWN: u32 = 2304;
const PIXELS: u32 = ACROSS * DOWN;

/// The buffer, which is made once and never let go of, and where the device has it.
struct Gloss {
    buffer: vk::Buffer,
    at: u64,
}

/// `None` once it failed.
static GLOSS: Mutex<Option<Option<Gloss>>> = Mutex::new(None);

fn gloss<T>(gpu: &Gpu, of: impl FnOnce(&Gloss) -> T) -> Option<T> {
    let mut gloss = GLOSS.lock().unwrap_or_else(|e| e.into_inner());
    let made = gloss.get_or_insert_with(|| {
        gpu::rays::shared_buffer(gpu, u64::from(PIXELS) * 4)
            .map(|(buffer, at)| Gloss { buffer, at })
            .inspect_err(|reason| gpu::report(format!("Reflections off: {reason}")))
            .ok()
    });
    made.as_ref().map(of)
}

/// The buffer, for a shader to read.
pub(crate) fn buffer(gpu: &Gpu) -> Option<vk::Buffer> {
    gloss(gpu, |gloss| gloss.buffer)
}

/// Forget what was drawn, ahead of the pass that begins a scene so high.
pub(crate) fn clear(gpu: &Gpu, cb: vk::CommandBuffer, height: u32) {
    let size = u64::from(ACROSS) * u64::from(height.min(DOWN)) * 4;
    if let Some(buffer) = buffer(gpu) {
        crate::compute_pass::barrier(&gpu.device, cb);
        // SAFETY: a live buffer with room for that much, outside a render pass.
        unsafe { gpu.device.cmd_fill_buffer(cb, buffer, 0, size, 0) };
        crate::compute_pass::barrier(&gpu.device, cb);
    }
}

/// Whether a shader draws water.
pub(crate) fn is_water(words: &[u32]) -> bool {
    IN_WATER.iter().all(|constant| {
        instructions(words).any(|(_, i)| {
            matches!(i, [head, _, _, value] if head & 0xffff == OP_CONSTANT
                && (f32::from_bits(*value) - constant).abs() < 1e-5)
        })
    })
}

/// The fragment shader `words` telling how it reflects, if it draws what `hides` things, or
/// water.
pub(crate) fn telling(gpu: &Gpu, words: &[u32], hides: bool) -> Option<Vec<u32>> {
    if !hides && !is_water(words) {
        return None;
    }
    // Without the buffer's place, it is not even made for shaders that tell nothing.
    if !knows(words) {
        return None;
    }
    let at = gloss(gpu, |gloss| gloss.at)?;
    told_at(words, at)
}

/// Whether a shader is one of those that can tell.
pub(crate) fn knows(words: &[u32]) -> bool {
    told_at(words, 0).is_some()
}

const OP_EXT_INST_IMPORT: u32 = 11;
const OP_EXT_INST: u32 = 12;
const OP_MEMORY_MODEL: u32 = 14;
const OP_ENTRY_POINT: u32 = 15;
const OP_EXECUTION_MODE: u32 = 16;
const OP_CAPABILITY: u32 = 17;
const OP_TYPE_BOOL: u32 = 20;
const OP_TYPE_INT: u32 = 21;
const OP_TYPE_FLOAT: u32 = 22;
const OP_TYPE_VECTOR: u32 = 23;
const OP_TYPE_POINTER: u32 = 32;
const OP_CONSTANT: u32 = 43;
const OP_CONSTANT_COMPOSITE: u32 = 44;
const OP_FUNCTION: u32 = 54;
const OP_VARIABLE: u32 = 59;
const OP_LOAD: u32 = 61;
const OP_DECORATE: u32 = 71;
const OP_COMPOSITE_EXTRACT: u32 = 81;
const OP_CONVERT_F_TO_U: u32 = 109;
const OP_U_CONVERT: u32 = 113;
const OP_CONVERT_U_TO_PTR: u32 = 120;
const OP_BITCAST: u32 = 124;
const OP_I_ADD: u32 = 128;
const OP_F_ADD: u32 = 129;
const OP_I_MUL: u32 = 132;
const OP_F_MUL: u32 = 133;
const OP_DOT: u32 = 148;
const OP_LOGICAL_AND: u32 = 167;
const OP_SELECT: u32 = 169;
const OP_U_LESS_THAN: u32 = 176;
const OP_SHIFT_RIGHT: u32 = 194;
const OP_SHIFT_LEFT: u32 = 196;
const OP_BITWISE_OR: u32 = 197;
const OP_ATOMIC_U_MAX: u32 = 239;
const OP_LABEL: u32 = 248;
const OP_RETURN: u32 = 253;
const OP_KILL: u32 = 252;
const OP_DEMOTE: u32 = 5380;
const F_CLAMP: u32 = 43;
const U_MIN: u32 = 38;
const FMA: u32 = 50;
const CAPABILITY_INT64: u32 = 11;
const CAPABILITY_ADDRESSES: u32 = 5347;
const BY_ADDRESS: u32 = 5348;
const PHYSICAL_BUFFER: u32 = 5349;
const EARLY_TESTS: u32 = 9;
const DEPTH_REPLACING: u32 = 12;
const BUILTIN: u32 = 11;
const FRAG_COORD: u32 = 15;
const INPUT: u32 = 1;
const VERSION_1_5: u32 = 0x0001_0500;
const DEVICE_SCOPE: u32 = 1;

/// Roblox's roughness is that of a texture or a part, times one and more another.
const ROUGH_FROM: f32 = 0.089;
/// And what is no metal reflects so much.
const NO_METAL: f32 = 0.04;
/// Of the formula for the sky in water, and of no other shader both.
const IN_WATER: [f32; 2] = [0.78, 1.588_235_3];
/// What says so, as `gloss.glsl` has it: nothing else is that smooth.
const WATER_REFLECTS: f32 = 1.0;
const WATER_ROUGH: f32 = 0.0;
/// How many parts of either are told apart, and how much of the depth is left beside them.
const PARTS: f32 = 63.0;
const PART_BITS: u32 = 6;
const DEPTH_LOST: u32 = 10;

fn told_at(words: &[u32], address: u64) -> Option<Vec<u32>> {
    if *words.get(1)? < VERSION_1_5 {
        return None;
    }
    let (mut import, mut model, mut entry) = (None, None, None);
    let mut boolean = None;
    let (mut float, mut uint, mut long, mut three, mut four) = (None, None, None, None, None);
    let (mut coord, mut decorations, mut functions) = (None, None, None);
    let (mut rough_from, mut no_metal, mut no_metals) = (None, None, None);
    let (mut rough, mut reflects) = (None, None);
    let water = is_water(words);
    let mut early = false;
    let mut blocks = 0;
    let mut end = None;
    for (at, i) in instructions(words) {
        match (i[0] & 0xffff, i) {
            // Its depth is that of what is behind a hole, or of its own making. Water says
            // where it is only past its holes.
            (OP_KILL | OP_DEMOTE, _) | (OP_EXECUTION_MODE, [_, _, DEPTH_REPLACING, ..])
                if !water =>
            {
                return None;
            }
            (OP_EXECUTION_MODE, [_, _, EARLY_TESTS]) => early = true,
            (OP_EXT_INST_IMPORT, [_, id, ..]) => import = Some(*id),
            (OP_MEMORY_MODEL, _) => model = Some(at),
            (OP_ENTRY_POINT, [_, _, function, ..]) => {
                if entry.replace((at, i.len(), *function)).is_some() {
                    return None;
                }
            }
            (OP_DECORATE, _) if decorations.is_none() => {
                decorations = Some(at);
                if let [_, id, BUILTIN, FRAG_COORD] = i {
                    coord = Some(*id);
                }
            }
            (OP_DECORATE, [_, id, BUILTIN, FRAG_COORD]) => coord = Some(*id),
            (OP_TYPE_BOOL, [_, id]) => boolean = Some(*id),
            (OP_TYPE_FLOAT, [_, id, 32, ..]) => float = Some(*id),
            (OP_TYPE_INT, [_, id, 32, 0]) => uint = Some(*id),
            (OP_TYPE_INT, [_, id, 64, 0]) => long = Some(*id),
            (OP_TYPE_VECTOR, [_, id, of, 3]) if Some(*of) == float => three = Some(*id),
            (OP_TYPE_VECTOR, [_, id, of, 4]) if Some(*of) == float => four = Some(*id),
            (OP_CONSTANT, [_, of, id, value]) if Some(*of) == float => {
                let near = |to: f32| (f32::from_bits(*value) - to).abs() < 1e-5;
                if near(ROUGH_FROM) {
                    rough_from = Some(*id);
                } else if near(NO_METAL) {
                    no_metal = Some(*id);
                }
            }
            (OP_CONSTANT_COMPOSITE, [_, _, id, of @ ..])
                if of.len() == 3 && of.iter().all(|part| Some(*part) == no_metal) =>
            {
                no_metals = Some(*id);
            }
            (OP_FUNCTION, _) => {
                functions.get_or_insert(at);
            }
            (OP_RETURN, _) => end = Some(at),
            (OP_LABEL, _) => blocks += 1,
            (OP_F_ADD, [_, _, id, a, b]) | (OP_EXT_INST, [_, _, id, _, FMA, _, a, b])
                if rough.is_none()
                    && rough_from.is_some()
                    && [Some(*a), Some(*b)].contains(&rough_from) =>
            {
                rough = Some((at + i.len(), *id, blocks));
            }
            // More of its own colour the more of a metal it is, and less of what others do.
            (OP_EXT_INST, [_, _, id, _, FMA, metal, color, rest])
                if reflects.is_none() && no_metals.is_some() =>
            {
                let less = instructions(words).any(|(_, i)| {
                    matches!(i, [head, _, id, _, FMA, _, a, b]
                        if head & 0xffff == OP_EXT_INST && id == rest
                            && [Some(*a), Some(*b)] == [no_metals; 2])
                });
                if less && metal != color {
                    reflects = Some((at + i.len(), *id, blocks));
                }
            }
            _ => {}
        }
    }
    let (import, model, float) = (import?, model?, float?);
    let ((entry, length, function), decorations, functions) = (entry?, decorations?, functions?);
    let water = water && rough.is_none();
    let (after, rough, block) = match rough {
        Some((after, rough, block)) => (after, Some(rough), block),
        None if water => (end?, None, blocks),
        None => return None,
    };
    // Told together, where both are known.
    let reflects = reflects.filter(|(.., of)| *of == block && !water);
    let after = reflects.map_or(after, |(at, ..)| at.max(after));
    let mut next = words[3];
    let mut new = || {
        next += 1;
        next - 1
    };
    let mut types = Vec::new();
    let mut kind = |known: Option<u32>, made: &[u32]| {
        known.unwrap_or_else(|| {
            let id = new();
            types.extend([(made.len() as u32 + 1) << 16 | made[0], id]);
            types.extend(&made[1..]);
            id
        })
    };
    let boolean = kind(boolean, &[OP_TYPE_BOOL]);
    let uint = kind(uint, &[OP_TYPE_INT, 32, 0]);
    let long = kind(long, &[OP_TYPE_INT, 64, 0]);
    let three = kind(three, &[OP_TYPE_VECTOR, float, 3]);
    let four = kind(four, &[OP_TYPE_VECTOR, float, 4]);
    let to = kind(None, &[OP_TYPE_POINTER, PHYSICAL_BUFFER, uint]);
    let pointer = coord
        .is_none()
        .then(|| kind(None, &[OP_TYPE_POINTER, INPUT, four]));
    let made_coord = pointer.map(|pointer| {
        let id = new();
        types.extend([4 << 16 | OP_VARIABLE, pointer, id, INPUT]);
        id
    });
    let coord = coord.or(made_coord)?;
    let mut constant = |kind: u32, value: u32| {
        let id = new();
        types.extend([4 << 16 | OP_CONSTANT, kind, id, value]);
        id
    };
    let (none, one, parts) = (
        constant(float, 0),
        constant(float, 1f32.to_bits()),
        constant(float, PARTS.to_bits()),
    );
    let usual = constant(
        float,
        match water {
            true => WATER_REFLECTS.to_bits(),
            false => NO_METAL.to_bits(),
        },
    );
    let rough = rough.unwrap_or_else(|| constant(float, WATER_ROUGH.to_bits()));
    let [scope, zero] = [DEVICE_SCOPE, 0].map(|value| constant(uint, value));
    let [across, down, last] = [ACROSS, DOWN, PIXELS - 1].map(|value| constant(uint, value));
    let [part, lost, room] =
        [PART_BITS, DEPTH_LOST, 2 * PART_BITS].map(|value| constant(uint, value));
    let mut wide = |value: u64| {
        let id = new();
        let halves = [value as u32, (value >> 32) as u32];
        types.extend([5 << 16 | OP_CONSTANT, long, id, halves[0], halves[1]]);
        id
    };
    let (four_bytes, base) = (wide(4), wide(address));
    let bright = reflects.map(|_| {
        let parts = [0.2126f32, 0.7152, 0.0722].map(|part| {
            let id = new();
            types.extend([4 << 16 | OP_CONSTANT, float, id, part.to_bits()]);
            id
        });
        let id = new();
        types.extend([6 << 16 | OP_CONSTANT_COMPOSITE, three, id]);
        types.extend(parts);
        id
    });

    let mut body = Vec::new();
    let mut op = |code: u32, kind: u32, operands: &[u32]| {
        let id = new();
        body.extend([(operands.len() as u32 + 3) << 16 | code, kind, id]);
        body.extend(operands);
        id
    };
    let reflects = match reflects.zip(bright) {
        Some(((_, color, _), bright)) => op(OP_DOT, float, &[color, bright]),
        None => usual,
    };
    let mut told = |value: u32| {
        let within = op(OP_EXT_INST, float, &[import, F_CLAMP, value, none, one]);
        let many = op(OP_F_MUL, float, &[within, parts]);
        op(OP_CONVERT_F_TO_U, uint, &[many])
    };
    let (rough, reflects) = (told(rough), told(reflects));
    let place = op(OP_LOAD, four, &[coord]);
    let [x, y, near] = [0, 1, 2].map(|at| op(OP_COMPOSITE_EXTRACT, float, &[place, at]));
    let [x, y] = [x, y].map(|along| op(OP_CONVERT_F_TO_U, uint, &[along]));
    let row = op(OP_I_MUL, uint, &[y, across]);
    let pixel = op(OP_I_ADD, uint, &[row, x]);
    let pixel = op(OP_EXT_INST, uint, &[import, U_MIN, pixel, last]);
    let near = op(OP_BITCAST, uint, &[near]);
    let near = op(OP_SHIFT_RIGHT, uint, &[near, lost]);
    let near = op(OP_SHIFT_LEFT, uint, &[near, room]);
    let rough = op(OP_SHIFT_LEFT, uint, &[rough, part]);
    let both = op(OP_BITWISE_OR, uint, &[rough, reflects]);
    let whole = op(OP_BITWISE_OR, uint, &[near, both]);
    // Outside either edge, taking the maximum with zero leaves the pixel alone.
    let inside_x = op(OP_U_LESS_THAN, boolean, &[x, across]);
    let inside_y = op(OP_U_LESS_THAN, boolean, &[y, down]);
    let inside = op(OP_LOGICAL_AND, boolean, &[inside_x, inside_y]);
    let whole = op(OP_SELECT, uint, &[inside, whole, zero]);
    let pixel = op(OP_U_CONVERT, long, &[pixel]);
    let bytes = op(OP_I_MUL, long, &[pixel, four_bytes]);
    let at = op(OP_I_ADD, long, &[bytes, base]);
    let at = op(OP_CONVERT_U_TO_PTR, to, &[at]);
    op(OP_ATOMIC_U_MAX, uint, &[at, scope, zero, whole]);

    let mut out = Vec::with_capacity(words.len() + types.len() + body.len() + 16);
    out.extend_from_slice(&words[..HEADER]);
    for capability in [CAPABILITY_INT64, CAPABILITY_ADDRESSES] {
        out.extend([2 << 16 | OP_CAPABILITY, capability]);
    }
    let mut copied = HEADER;
    let mut up_to = |out: &mut Vec<u32>, at: usize| {
        out.extend_from_slice(&words[copied..at]);
        copied = at;
    };
    up_to(&mut out, model + 1);
    up_to(&mut out, model + 2);
    *out.last_mut()? = BY_ADDRESS;
    up_to(&mut out, entry + length);
    if let Some(id) = made_coord {
        let head = out.len() - length;
        out[head] += 1 << 16;
        out.push(id);
    }
    // What reads what water says looks for itself whether that is hidden.
    if !early && !water {
        out.extend([3 << 16 | OP_EXECUTION_MODE, function, EARLY_TESTS]);
    }
    up_to(&mut out, decorations);
    if let Some(id) = made_coord {
        out.extend([4 << 16 | OP_DECORATE, id, BUILTIN, FRAG_COORD]);
    }
    up_to(&mut out, functions);
    out.append(&mut types);
    up_to(&mut out, after);
    out.append(&mut body);
    up_to(&mut out, words.len());
    out[3] = next;
    Some(out)
}

/// As a [`GpuBuffer`], for [`crate::compute_pass::Binding`].
pub(crate) fn bound(buffer: vk::Buffer) -> GpuBuffer {
    GpuBuffer {
        buffer,
        length: u64::from(PIXELS) * 4,
        ..GpuBuffer::none()
    }
}

#[cfg(test)]
pub(crate) fn told_for_test(words: &[u32]) -> Option<Vec<u32>> {
    told_at(words, 0x1234_5678_0000)
}

/// What a shader says of a surface at this depth.
#[cfg(test)]
pub(crate) fn said(depth: f32, rough: f32, reflects: f32) -> u32 {
    let parts = |of: f32| (of * PARTS) as u32;
    (depth.to_bits() >> DEPTH_LOST) << (2 * PART_BITS) | parts(rough) << PART_BITS | parts(reflects)
}

/// Have the buffer say this of a picture so wide.
#[cfg(test)]
pub(crate) fn say_for_test(gpu: &Gpu, cb: vk::CommandBuffer, said: &[u32], width: u32) {
    let buffer = buffer(gpu).unwrap();
    // SAFETY: a live buffer with room for each row, outside a render pass.
    unsafe {
        for (y, row) in said.chunks_exact(width as usize).enumerate() {
            let bytes = std::slice::from_raw_parts(row.as_ptr().cast::<u8>(), row.len() * 4);
            let at = y as u64 * u64::from(ACROSS) * 4;
            gpu.device.cmd_update_buffer(cb, buffer, at, bytes);
        }
    }
    crate::compute_pass::barrier(&gpu.device, cb);
}

#[test]
fn a_wide_picture_does_not_spill_into_the_next_row() {
    let mut words = vec![0x0723_0203, VERSION_1_5, 0, 16, 0];
    let mut op = |code: u32, operands: &[u32]| {
        words.push((operands.len() as u32 + 1) << 16 | code);
        words.extend(operands);
    };
    op(
        OP_EXT_INST_IMPORT,
        &[1, 0x4c53_4c47, 0x6474_732e, 0x3035_342e, 0],
    );
    op(OP_MEMORY_MODEL, &[0, 1]);
    op(OP_ENTRY_POINT, &[4, 2, 0x6e69_616d, 0, 3]);
    op(OP_DECORATE, &[3, BUILTIN, FRAG_COORD]);
    op(OP_TYPE_FLOAT, &[4, 32]);
    op(OP_CONSTANT, &[4, 5, IN_WATER[0].to_bits()]);
    op(OP_CONSTANT, &[4, 6, IN_WATER[1].to_bits()]);
    op(OP_FUNCTION, &[7, 2, 0, 8]);
    op(OP_RETURN, &[]);
    let made = told_at(&words, 0).unwrap();
    // Follow the coordinates and water mark to the atomic maximum.
    let writes = |x: u32, y: u32| {
        let mut values = vec![0u32; made[3] as usize];
        for (_, i) in instructions(&made) {
            let at = |n: usize| values[i[n] as usize];
            let float = |n| f32::from_bits(at(n));
            let value = match i[0] & 0xffff {
                OP_CONSTANT => i[3],
                OP_COMPOSITE_EXTRACT => [x as f32, y as f32, 0.5][i[4] as usize].to_bits(),
                OP_EXT_INST if i[4] == F_CLAMP => float(5).clamp(float(6), float(7)).to_bits(),
                OP_F_MUL => (float(3) * float(4)).to_bits(),
                OP_CONVERT_F_TO_U => float(3) as u32,
                OP_BITCAST | OP_U_CONVERT | OP_CONVERT_U_TO_PTR => at(3),
                OP_I_MUL => at(3) * at(4),
                OP_I_ADD => at(3) + at(4),
                OP_EXT_INST if i[4] == U_MIN => at(5).min(at(6)),
                OP_SHIFT_RIGHT => at(3) >> at(4),
                OP_SHIFT_LEFT => at(3) << at(4),
                OP_BITWISE_OR => at(3) | at(4),
                OP_U_LESS_THAN => u32::from(at(3) < at(4)),
                OP_LOGICAL_AND => at(3) & at(4),
                OP_SELECT => {
                    if at(3) != 0 {
                        at(4)
                    } else {
                        at(5)
                    }
                }
                OP_ATOMIC_U_MAX => return (at(3) / 4, at(6)),
                _ => continue,
            };
            values[i[2] as usize] = value;
        }
        panic!("no gloss written");
    };
    assert_eq!(
        writes(ACROSS - 1, DOWN - 1),
        (PIXELS - 1, said(0.5, 0.0, 1.0))
    );
    assert_eq!(writes(ACROSS, 0).1, 0);
    assert_eq!(writes(0, DOWN).1, 0);
}
