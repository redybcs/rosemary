//! `ROSEMARY_SHADOW_SHARPNESS`: soften Roblox's shadows less than it does.
//!
//! What a light sees is put into squares, blurred across and down over so many of them, and
//! looked up as that. Here the blur reaches less far for as many steps: all the way to one,
//! which leaves it none.
//!
//! FIXME (ACCURACY): this is a deliberate change to what the program drew. The blur is told
//! by its steps, which are written into its shaders.

use std::collections::HashMap;

use static_init::dynamic;

use crate::pipeline::clusters::instructions;

#[dynamic]
static SHARPNESS: f32 = crate::shade::strength("ROSEMARY_SHADOW_SHARPNESS");

pub(crate) fn on() -> bool {
    *SHARPNESS > 0.0
}

const OP_TYPE_FLOAT: u32 = 22;
const OP_TYPE_VECTOR: u32 = 23;
const OP_TYPE_IMAGE: u32 = 25;
const OP_CONSTANT: u32 = 43;
const OP_CONSTANT_COMPOSITE: u32 = 44;
const OP_FUNCTION: u32 = 54;
const OP_EXT_INST: u32 = 12;
const OP_IMAGE_SAMPLE: std::ops::RangeInclusive<u32> = 87..=88;
const EXP: u32 = 27;
const OP_LOAD: u32 = 61;
const OP_ACCESS_CHAIN: u32 = 65;
const OP_COMPOSITE_EXTRACT: u32 = 81;
const OP_F_SUB: u32 = 131;
const OP_VECTOR_TIMES_SCALAR: u32 = 142;

/// No blur goes further, in squares.
const FARTHEST: f32 = 32.0;
/// Which of its constants say how far down each step is: four, then those left.
const STEPS: std::ops::RangeInclusive<u32> = 6..=7;

/// The fragment shader `words` with its blur as far as is wanted, if it is one of shadows.
pub(crate) fn crisper(words: &[u32]) -> Option<Vec<u32>> {
    narrowed(words, 1.0 - *SHARPNESS)
}

/// Whether a shader is a blur of shadows.
pub(crate) fn knows(words: &[u32]) -> bool {
    narrowed(words, 1.0).is_some()
}

fn narrowed(words: &[u32], by: f32) -> Option<Vec<u32>> {
    // Numbers by id, each with its type.
    let mut numbers = HashMap::new();
    let mut float = None;
    let mut vectors = Vec::new();
    let mut steps = Vec::new();
    let mut given = Vec::new();
    let mut chains = Vec::new();
    let mut parts = Vec::new();
    let (mut images, mut samples, mut exponents, mut functions) = (0, 0, 0, None);
    for (at, i) in instructions(words) {
        match (i[0] & 0xffff, i) {
            (OP_TYPE_FLOAT, [_, id, 32]) => float = Some(*id),
            (OP_TYPE_VECTOR, [_, id, of, count @ 2..=4]) if Some(*of) == float => {
                vectors.push((*id, *count));
            }
            (OP_TYPE_IMAGE, _) => images += 1,
            (OP_CONSTANT, [_, kind, id, value]) => {
                numbers.insert(*id, (*kind, *value));
            }
            // So many across.
            (OP_CONSTANT_COMPOSITE, [_, kind, _, x, y]) if vectors.contains(&(*kind, 2)) => {
                let (Some((kind, x)), Some((_, y))) = (numbers.get(x), numbers.get(y)) else {
                    continue;
                };
                let (x, y) = (f32::from_bits(*x), f32::from_bits(*y));
                if y == 0.0 && x != 0.0 && x.fract() == 0.0 && x.abs() < FARTHEST {
                    steps.push((at, *kind, x));
                }
            }
            // Or how far down, which it is given.
            (OP_ACCESS_CHAIN, [_, _, id, _, .., of])
                if numbers
                    .get(of)
                    .is_some_and(|(_, value)| STEPS.contains(value)) =>
            {
                chains.push(*id);
            }
            (OP_LOAD, [_, kind, id, from, ..])
                if chains.contains(from) && vectors.iter().any(|(v, _)| v == kind) =>
            {
                given.push((at, *kind, *id));
            }
            (OP_COMPOSITE_EXTRACT, [_, kind, id, of, _])
                if Some(*kind) == float && given.iter().any(|(.., id)| id == of) =>
            {
                parts.push((*of, *id, false));
            }
            // Nothing less such a part is as far up.
            (OP_F_SUB, [_, _, _, nothing, part])
                if numbers
                    .get(nothing)
                    .is_some_and(|(_, value)| f32::from_bits(*value) == 0.0)
                    && let Some((_, _, up)) = parts.iter_mut().find(|(_, id, _)| id == part) =>
            {
                *up = true;
            }
            (OP_EXT_INST, [_, _, _, _, EXP, ..]) => exponents += 1,
            (OP_FUNCTION, _) => {
                functions.get_or_insert(at);
            }
            (op, _) if OP_IMAGE_SAMPLE.contains(&op) => samples += 1,
            _ => {}
        }
    }
    let functions = functions?;
    if images != 1 {
        return None;
    }
    let mut next = words[3];
    let mut new = || {
        next += 1;
        next - 1
    };
    // What goes instead of the instructions at these places.
    let mut made: Vec<(usize, Vec<u32>)> = Vec::new();
    let mut constants = Vec::new();
    // One picture, looked up at each step from one side to the other and in the middle, to
    // make exponents of the depths there; or each as far up as down, of what those are.
    let mut all: Vec<_> = steps.iter().map(|(.., x)| *x as i32).collect();
    all.sort_unstable();
    let reach = all.last().copied().unwrap_or(0);
    let across = exponents > 0
        && samples == all.len() + 1
        && all
            .into_iter()
            .eq((-reach..=reach).filter(|step| *step != 0));
    if across && reach > 0 {
        for (at, kind, x) in steps {
            let x_made = new();
            constants.extend([4 << 16 | OP_CONSTANT, kind, x_made, (x * by).to_bits()]);
            constants.extend(&words[at..at + 5]);
            let last = constants.len() - 2;
            constants[last] = x_made;
            made.push((at, Vec::new()));
        }
    } else if exponents == 0
        && !parts.is_empty()
        && parts.iter().all(|(.., up)| *up)
        && samples == parts.len() * 2 + 1
    {
        let factor = new();
        constants.extend([4 << 16 | OP_CONSTANT, float?, factor, by.to_bits()]);
        for (at, kind, id) in given {
            if !parts.iter().any(|(of, ..)| *of == id) {
                continue;
            }
            let length = (words[at] >> 16) as usize;
            let mut load = words[at..at + length].to_vec();
            let was = new();
            load[2] = was;
            load.extend([5 << 16 | OP_VECTOR_TIMES_SCALAR, kind, id, was, factor]);
            made.push((at, load));
        }
    } else {
        return None;
    }
    let mut out = Vec::with_capacity(words.len() + constants.len() + 64);
    let mut copied = 0;
    made.push((functions, constants));
    made.sort_by_key(|(at, _)| *at);
    for (at, instead) in made {
        out.extend_from_slice(&words[copied..at]);
        out.extend(instead);
        copied = match at == functions {
            true => at,
            false => at + (words[at] >> 16) as usize,
        };
    }
    out.extend_from_slice(&words[copied..]);
    out[3] = next;
    Some(out)
}

#[cfg(test)]
pub(crate) fn halved_for_test(words: &[u32]) -> Option<Vec<u32>> {
    narrowed(words, 0.5)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A blur across by these steps, of as many samples and one more.
    fn blur(steps: &[f32], samples: usize) -> Vec<u32> {
        let mut words = vec![0x0723_0203, 0x0001_0600, 0, 200, 0];
        let mut op = |code: u32, operands: &[u32]| {
            words.push((operands.len() as u32 + 1) << 16 | code);
            words.extend(operands);
        };
        op(22, &[1, 32]);
        op(23, &[2, 1, 2]);
        op(OP_TYPE_IMAGE, &[3, 1, 1, 0, 0, 0, 1, 0]);
        op(OP_CONSTANT, &[1, 10, 0]);
        for (i, step) in steps.iter().enumerate() {
            let i = i as u32;
            op(OP_CONSTANT, &[1, 20 + i, step.to_bits()]);
            op(OP_CONSTANT_COMPOSITE, &[2, 40 + i, 20 + i, 10]);
        }
        op(OP_FUNCTION, &[4, 5, 0, 6]);
        op(OP_EXT_INST, &[1, 60, 7, EXP, 61]);
        for i in 0..samples as u32 {
            op(87, &[8, 70 + i, 9, 9]);
        }
        words
    }

    #[test]
    fn only_float_vectors_that_give_the_steps_are_shortened() {
        let down = |width, component| {
            let mut words = vec![0x0723_0203, 0x0001_0600, 0, 100, 0];
            let mut op = |code: u32, operands: &[u32]| {
                words.push((operands.len() as u32 + 1) << 16 | code);
                words.extend(operands);
            };
            op(OP_TYPE_FLOAT, &[1, width]);
            op(21, &[2, 32, 0]);
            op(OP_TYPE_VECTOR, &[3, component, 4]);
            op(OP_TYPE_IMAGE, &[4, 1, 1, 0, 0, 0, 1, 0]);
            op(OP_CONSTANT, &[2, 5, 6]);
            op(OP_CONSTANT, &[1, 6, 0]);
            op(OP_FUNCTION, &[7, 8, 0, 9]);
            for (chain, kind) in [(10, 3), (11, 1), (12, 3)] {
                op(OP_ACCESS_CHAIN, &[30, chain, 31, 5]);
                op(OP_LOAD, &[kind, chain + 10, chain]);
            }
            op(OP_COMPOSITE_EXTRACT, &[component, 23, 20, 0]);
            op(OP_F_SUB, &[component, 24, 6, 23]);
            for id in 40..43 {
                op(87, &[3, id, 32, 33]);
            }
            words
        };
        let made = narrowed(&down(32, 1), 0.5).unwrap();
        let scaled = instructions(&made).filter(|(_, i)| i[0] & 0xffff == OP_VECTOR_TIMES_SCALAR);
        assert!(scaled.map(|(_, i)| i[2]).eq([20]));
        assert_eq!(narrowed(&down(16, 1), 0.5), None);
        assert_eq!(narrowed(&down(32, 2), 0.5), None);
    }

    #[test]
    fn a_blur_reaches_half_as_far_and_nothing_else_is_one() {
        let steps = [-2.0, -1.0, 1.0, 2.0];
        let halved = narrowed(&blur(&steps, 5), 0.5).expect("it is one");
        let all: Vec<_> = instructions(&halved).map(|(_, i)| i.to_vec()).collect();
        let number = |id: u32| {
            let made = all
                .iter()
                .find(|i| i[0] & 0xffff == OP_CONSTANT && i[2] == id);
            f32::from_bits(made.unwrap()[3])
        };
        for (i, step) in steps.iter().enumerate() {
            let is =
                |m: &&Vec<u32>| m[0] & 0xffff == OP_CONSTANT_COMPOSITE && m[2] == 40 + i as u32;
            let made = all.iter().find(is).expect("each step is still there");
            assert_eq!((number(made[3]), number(made[4])), (step / 2.0, 0.0));
            let made = |m: &&Vec<u32>| m.len() > 2 && m[2] == 40 + i as u32;
            assert_eq!(all.iter().filter(made).count(), 1);
        }
        // A step short, a sample short, or steps of another kind.
        for (steps, samples) in [(&steps[..3], 4), (&steps[..], 4), (&[-1.5, 1.5][..], 3)] {
            assert_eq!(narrowed(&blur(steps, samples), 0.5), None);
        }
    }
}
