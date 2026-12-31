//! `ROSEMARY_CLOUD_DETAIL`: look at Roblox's clouds in so many times as many places on the way
//! through them, which shows finer edges and fewer bands.
//!
//! FIXME (ACCURACY): this is a deliberate change to what the program drew. The shader is told
//! by how high its clouds are, and the number of places by what it is compared with.

use static_init::dynamic;

use crate::pipeline::clusters::instructions;

#[dynamic]
static DETAIL: Option<f32> = std::env::var("ROSEMARY_CLOUD_DETAIL")
    .ok()
    .and_then(|value| detail(&value));

fn detail(value: &str) -> Option<f32> {
    let detail = value.trim().parse::<u8>().ok()?;
    (2..=8).contains(&detail).then_some(f32::from(detail))
}

const OP_CONSTANT: u32 = 43;
const OP_FUNCTION: u32 = 54;
const OP_COMPOSITE_EXTRACT: u32 = 81;
const OP_F_MUL: u32 = 133;
const OP_F_ORD_LESS_THAN_EQUAL: u32 = 188;

/// Of the way to the lowest clouds, around a round world.
const LOWEST: f32 = -946_729.0;
/// Fewer places than this are looked at in less detail.
const FEW: f32 = 9.0;

/// The fragment shader `words` with that much more detail, if it draws clouds.
pub(crate) fn finer(words: &[u32]) -> Option<Vec<u32>> {
    with(words, (*DETAIL)?)
}

/// Whether a shader draws clouds.
pub(crate) fn knows(words: &[u32]) -> bool {
    with(words, 1.0).is_some()
}

fn with(words: &[u32], detail: f32) -> Option<Vec<u32>> {
    let (mut clouds, mut few, mut count, mut functions) = (false, None, None, None);
    for (at, i) in instructions(words) {
        match (i[0] & 0xffff, i) {
            (OP_CONSTANT, [_, _, id, value]) => {
                clouds |= *value == LOWEST.to_bits();
                if *value == FEW.to_bits() {
                    few = Some(*id);
                }
            }
            (OP_FUNCTION, _) => {
                functions.get_or_insert(at);
            }
            (OP_F_ORD_LESS_THAN_EQUAL, [_, _, _, of, to]) if Some(*to) == few => {
                count = Some(*of);
            }
            _ => {}
        }
    }
    let (functions, count) = (functions?, count.filter(|_| clouds)?);
    let (at, float) = instructions(words).find_map(|(at, i)| match i {
        [head, kind, id, _, _] if head & 0xffff == OP_COMPOSITE_EXTRACT && *id == count => {
            Some((at, *kind))
        }
        _ => None,
    })?;
    let [factor, was] = [words[3], words[3] + 1];
    let mut out = Vec::with_capacity(words.len() + 9);
    out.extend_from_slice(&words[..functions]);
    out.extend([4 << 16 | OP_CONSTANT, float, factor, detail.to_bits()]);
    out.extend_from_slice(&words[functions..at + 5]);
    let made = out.len() - 3;
    out[made] = was;
    out.extend([5 << 16 | OP_F_MUL, float, count, was, factor]);
    out.extend_from_slice(&words[at + 5..]);
    out[3] += 2;
    Some(out)
}

#[cfg(test)]
pub(crate) fn finer_for_test(words: &[u32]) -> Option<Vec<u32>> {
    with(words, 3.0)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn clouds_are_looked_at_in_more_places_and_nothing_else_is() {
        assert_eq!((detail("2"), detail("8")), (Some(2.0), Some(8.0)));
        for not in ["1", "9", "2.5", "-2", "more", ""] {
            assert_eq!(detail(not), None, "{not}");
        }
        let shader = |lowest: f32| {
            let mut words = vec![0x0723_0203, 0x0001_0600, 0, 50, 0];
            let mut op = |code: u32, operands: &[u32]| {
                words.push((operands.len() as u32 + 1) << 16 | code);
                words.extend(operands);
            };
            op(OP_CONSTANT, &[1, 10, FEW.to_bits()]);
            op(OP_CONSTANT, &[1, 11, lowest.to_bits()]);
            op(OP_FUNCTION, &[2, 3, 0, 4]);
            op(OP_COMPOSITE_EXTRACT, &[1, 20, 19, 2]);
            op(OP_F_ORD_LESS_THAN_EQUAL, &[5, 21, 20, 10]);
            words
        };
        assert_eq!(with(&shader(1.0), 3.0), None);
        let finer = with(&shader(LOWEST), 3.0).expect("it draws clouds");
        let all: Vec<_> = instructions(&finer).map(|(_, i)| &i[1..]).collect();
        // What was the number is now that of what it was, times the detail.
        assert!(all.contains(&&[1, 51, 19, 2][..]) && all.contains(&&[1, 20, 51, 50][..]));
        assert!(all.contains(&&[1, 50, 3f32.to_bits()][..]));
        assert_eq!(finer[3], 52);
    }
}
