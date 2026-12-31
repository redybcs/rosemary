//! `ROSEMARY_TICK_FPS`: light what a turned camera shows at the edges.
//!
//! Roblox works out which lights reach each part of the picture, in blocks of
//! what its own camera sees, and a fragment looks its block up by where it is.
//! Drawn again from a turned camera, some are beyond the last block, where no
//! light is found. They take the nearest block's here.

use std::collections::HashMap;

pub(crate) const HEADER: usize = 5;
const OP_EXT_INST_IMPORT: u32 = 11;
const OP_EXT_INST: u32 = 12;
const OP_TYPE_INT: u32 = 21;
const OP_TYPE_VECTOR: u32 = 23;
const OP_TYPE_IMAGE: u32 = 25;
const OP_CONSTANT: u32 = 43;
const OP_FUNCTION: u32 = 54;
const OP_LOAD: u32 = 61;
const OP_COMPOSITE_CONSTRUCT: u32 = 80;
const OP_COMPOSITE_EXTRACT: u32 = 81;
const OP_COMPOSITE_INSERT: u32 = 82;
const OP_IMAGE_FETCH: u32 = 95;
const OP_IMAGE_QUERY_SIZE_LOD: u32 = 103;
const OP_CONVERT_F_TO_S: u32 = 110;
const OP_BITCAST: u32 = 124;
const OP_I_SUB: u32 = 130;
const DIM_3D: u32 = 2;
const S_MIN: u32 = 39;
const S_MAX: u32 = 42;

/// The instructions of `words`, each by where it starts.
pub(crate) fn instructions(words: &[u32]) -> impl Iterator<Item = (usize, &[u32])> {
    let mut at = HEADER;
    std::iter::from_fn(move || {
        let length = (*words.get(at)? >> 16) as usize;
        let instruction = words.get(at..at + length).filter(|i| !i.is_empty())?;
        at += length;
        Some((at - length, instruction))
    })
}

/// `words` with blocks looked up in a 3D image of integers kept within it, or
/// `None` if it looks none up, or not as Roblox does.
pub(crate) fn keep_within(words: &[u32]) -> Option<Vec<u32>> {
    // What each id is made by; the types and loads that matter; and the size
    // query to make another like.
    let mut made: HashMap<u32, (usize, &[u32])> = HashMap::new();
    let mut integers = Vec::new();
    let mut images = Vec::new();
    let mut loads = Vec::new();
    let mut fetches = Vec::new();
    let mut size = None;
    let mut extended = None;
    let mut functions = None;
    for (at, i) in instructions(words) {
        match (i[0] & 0xffff, i) {
            (OP_EXT_INST_IMPORT, [_, id, name @ ..]) => {
                if name.starts_with(&[0x4c53_4c47, 0x6474_732e, 0x3035_342e]) {
                    extended = Some(*id);
                }
            }
            (OP_TYPE_INT, [_, id, 32, ..]) => integers.push(*id),
            (OP_TYPE_IMAGE, [_, id, sampled, DIM_3D, ..]) if integers.contains(sampled) => {
                images.push(*id);
            }
            (OP_FUNCTION, _) if functions.is_none() => functions = Some(at),
            (OP_LOAD, [_, kind, id, ..]) if images.contains(kind) => loads.push((*id, at)),
            (OP_IMAGE_FETCH, [_, _, _, image, coordinate, ..]) => {
                if let Some(load) = loads.iter().find(|(id, _)| id == image) {
                    fetches.push((*load, *coordinate));
                }
            }
            (OP_IMAGE_QUERY_SIZE_LOD, [_, kind, _, image, level]) => {
                if loads.iter().any(|(id, _)| id == image) {
                    size = Some((*kind, *level));
                }
            }
            (
                OP_TYPE_VECTOR
                | OP_COMPOSITE_CONSTRUCT
                | OP_COMPOSITE_INSERT
                | OP_CONVERT_F_TO_S
                | OP_BITCAST,
                [_, a, b, ..],
            ) => {
                let id = if i[0] & 0xffff == OP_TYPE_VECTOR {
                    a
                } else {
                    b
                };
                made.insert(*id, (at, i));
            }
            _ => {}
        }
    }
    let ((size_kind, level), extended, functions) = (size?, extended?, functions?);
    let element = made.get(&size_kind)?.1[2];

    // Where each of x and y becomes a whole number, which is all else it is
    // used as too.
    let mut whole: Vec<(usize, u32, u32)> = Vec::new();
    for ((image, loaded), coordinate) in fetches {
        for axis in 0..2 {
            let Some(at) = converted(&made, coordinate, axis) else {
                continue;
            };
            if loaded < at && !whole.iter().any(|(known, ..)| *known == at) {
                whole.push((at, image, axis));
            }
        }
    }
    if whole.is_empty() {
        return None;
    }
    whole.sort_unstable();

    let mut next = words[3];
    let mut new = || {
        next += 1;
        next - 1
    };
    let mut out = Vec::with_capacity(words.len() + 32 * whole.len());
    let (zero, one) = (new(), new());
    let kind = words[whole[0].0 + 1];
    out.extend_from_slice(&words[..functions]);
    out.extend([4 << 16 | OP_CONSTANT, kind, zero, 0]);
    out.extend([4 << 16 | OP_CONSTANT, kind, one, 1]);
    let mut copied = functions;
    for (at, image, axis) in whole {
        let [_, kind, id, value] = words[at..at + 4] else {
            return None;
        };
        out.extend_from_slice(&words[copied..at]);
        copied = at + 4;
        let (number, all, extent, last, least) = (new(), new(), new(), new(), new());
        out.extend([4 << 16 | OP_CONVERT_F_TO_S, kind, number, value]);
        out.extend([
            5 << 16 | OP_IMAGE_QUERY_SIZE_LOD,
            size_kind,
            all,
            image,
            level,
        ]);
        out.extend([5 << 16 | OP_COMPOSITE_EXTRACT, element, extent, all, axis]);
        out.extend([5 << 16 | OP_I_SUB, kind, last, extent, one]);
        out.extend([
            7 << 16 | OP_EXT_INST,
            kind,
            least,
            extended,
            S_MAX,
            number,
            zero,
        ]);
        out.extend([
            7 << 16 | OP_EXT_INST,
            kind,
            id,
            extended,
            S_MIN,
            least,
            last,
        ]);
    }
    out.extend_from_slice(&words[copied..]);
    out[3] = next;
    Some(out)
}

/// Where the number that `axis` of `coordinate` is becomes a whole one.
fn converted(
    made: &HashMap<u32, (usize, &[u32])>,
    mut coordinate: u32,
    axis: u32,
) -> Option<usize> {
    let mut of = Some(axis);
    loop {
        let (at, i) = made.get(&coordinate)?;
        coordinate = match (i[0] & 0xffff, of) {
            (OP_CONVERT_F_TO_S, None) => return Some(*at),
            (OP_BITCAST, _) => i[3],
            (OP_COMPOSITE_CONSTRUCT, Some(axis)) if i.len() == 6 => {
                of = None;
                i[3 + axis as usize]
            }
            (OP_COMPOSITE_INSERT, Some(axis)) if i.len() == 6 => {
                if i[5] == axis {
                    of = None;
                    i[3]
                } else {
                    i[4]
                }
            }
            _ => return None,
        };
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// As Roblox looks its lights up: a place, in whole numbers, both read at
    /// and used to work out where to read next.
    fn module(dimensions: u32) -> Vec<u32> {
        let mut words = vec![0x0723_0203, 0x0001_0300, 0, 50, 0];
        let mut op = |code: u32, operands: &[u32]| {
            words.push((operands.len() as u32 + 1) << 16 | code);
            words.extend(operands);
        };
        op(
            OP_EXT_INST_IMPORT,
            &[1, 0x4c53_4c47, 0x6474_732e, 0x3035_342e, 0],
        );
        op(OP_TYPE_INT, &[2, 32, 0]);
        op(OP_TYPE_VECTOR, &[3, 2, 3]);
        op(OP_TYPE_IMAGE, &[4, 2, dimensions, 0, 0, 0, 1, 0]);
        op(OP_FUNCTION, &[5, 6, 0, 7]);
        op(OP_LOAD, &[4, 8, 9]);
        op(OP_CONVERT_F_TO_S, &[2, 10, 20]);
        op(OP_CONVERT_F_TO_S, &[2, 11, 21]);
        op(OP_CONVERT_F_TO_S, &[2, 12, 22]);
        op(OP_COMPOSITE_INSERT, &[3, 13, 10, 30, 0]);
        op(OP_COMPOSITE_INSERT, &[3, 14, 11, 13, 1]);
        op(OP_COMPOSITE_INSERT, &[3, 15, 12, 14, 2]);
        op(OP_BITCAST, &[3, 16, 15]);
        op(OP_IMAGE_FETCH, &[31, 17, 8, 16, 2, 32]);
        op(OP_IMAGE_QUERY_SIZE_LOD, &[3, 18, 8, 32]);
        words
    }

    #[test]
    fn a_block_beyond_the_last_is_the_last() {
        let words = module(DIM_3D);
        let kept = keep_within(&words).expect("it looks blocks up");
        let all: Vec<_> = instructions(&kept).map(|(_, i)| i.to_vec()).collect();
        // Across and up are kept within, and are still what they were called.
        for (id, value, axis) in [(10, 20, 0), (11, 21, 1)] {
            let at = all.iter().position(|i| i[1..] == [2, i[2], value]).unwrap();
            let [number, all_of, extent, last, least, kept] = &all[at..at + 6] else {
                panic!("no room for it");
            };
            assert_eq!(all_of[3..], [8, 32]);
            assert_eq!(extent[1..], [2, extent[2], all_of[2], axis]);
            assert_eq!(last[3], extent[2]);
            assert_eq!(least[4..6], [S_MAX, number[2]]);
            assert_eq!(kept[1..], [2, id, 1, S_MIN, least[2], last[2]]);
        }
        // How far off is as it was, and every id is below the bound.
        assert!(all.iter().any(|i| i[1..] == [2, 12, 22]));
        assert!(
            all.iter()
                .flatten()
                .filter(|w| **w >= 50 && **w < 99)
                .all(|w| *w < kept[3])
        );
        // Nothing else is touched.
        assert_eq!(keep_within(&module(1)), None);
    }
}
