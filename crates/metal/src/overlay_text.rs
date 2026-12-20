//! Finds the text a program draws over its finished frame for
//! [`control::overlay`].
//!
//! FIXME (ACCURACY): known by the shape of one renderer's debug text, a list of
//! quads with whole-pixel positions and integer texture coordinates over a
//! one-channel font. Left out only while a client of
//! `ROSEMARY_CONTROL_SOCKET` asks.

use ash::vk;
use control::overlay::Glyph;
use objc::object::Id;

use crate::object;
use crate::pipeline::RenderPipeline;
use crate::resource::{Buffer, Texture};

/// Position `f32` x 2, texture coordinates `i16` x 2, colour `u8` x 4.
const STRIDE: usize = 16;
const ATTRIBUTES: [(vk::Format, u32); 3] = [
    (vk::Format::R32G32_SFLOAT, 0),
    (vk::Format::R16G16_SINT, 8),
    (vk::Format::R8G8B8A8_UNORM, 12),
];
const CORNERS: usize = 6;

/// The vertex stream of such text, if that is what `pipeline` draws with
/// `font`.
pub(crate) fn stream(pipeline: &RenderPipeline, font: Id) -> Option<usize> {
    let (binding, attributes) = pipeline.vertex_input()?;
    if binding.stride as usize != STRIDE || attributes.len() != ATTRIBUTES.len() || font.is_null() {
        return None;
    }
    let shaped = ATTRIBUTES.iter().all(|&(format, offset)| {
        attributes
            .iter()
            .any(|a| (a.format, a.offset) == (format, offset))
    });
    // SAFETY: only textures of this crate's are bound.
    let font = &unsafe { object::body_ref::<Texture>(font) }.image;
    (shaped && font.format == vk::Format::R8_UNORM).then_some(binding.binding as usize)
}

/// The text in `count` vertices of `buffer` from `first`.
pub(crate) fn glyphs(buffer: Id, offset: u64, first: u32, count: u32) -> Vec<Glyph> {
    if buffer.is_null() {
        return Vec::new();
    }
    // SAFETY: only buffers of this crate's are bound, and the encoder's
    // command buffer keeps them.
    let inner = &unsafe { object::body_ref::<Buffer>(buffer) }.inner;
    let from = offset + u64::from(first) * STRIDE as u64;
    if inner.contents.is_null() || from >= inner.length {
        return Vec::new();
    }
    let length = (u64::from(count) * STRIDE as u64).min(inner.length - from) as usize;
    // SAFETY: the mapping covers `inner.length` bytes, and this ends in it.
    let bytes = unsafe { std::slice::from_raw_parts(inner.contents.add(from as usize), length) };
    quads(bytes)
}

fn quads(bytes: &[u8]) -> Vec<Glyph> {
    bytes
        .as_chunks::<{ STRIDE * CORNERS }>()
        .0
        .iter()
        .filter_map(|quad| {
            let corners = quad.as_chunks::<STRIDE>().0;
            let float = |at: usize| {
                corners
                    .iter()
                    .map(move |c| f32::from_le_bytes([c[at], c[at + 1], c[at + 2], c[at + 3]]))
            };
            let least = |at: usize| float(at).fold(f32::INFINITY, f32::min);
            let most = |at: usize| float(at).fold(f32::NEG_INFINITY, f32::max);
            let texture = |at: usize| {
                let values = corners
                    .iter()
                    .map(move |c| i16::from_le_bytes([c[at], c[at + 1]]));
                (values.clone().min(), values.max())
            };
            let ((u, u_end), (v, _)) = (texture(8), texture(10));
            // A background has one texel for all of it.
            (u != u_end).then(|| Glyph {
                x: least(0),
                y: least(4),
                width: most(0) - least(0),
                height: most(4) - least(4),
                u: u.unwrap_or_default(),
                v: v.unwrap_or_default(),
            })
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_quad_of_text_is_a_glyph_and_a_background_is_not() {
        let quad = |x: f32, u: i16, u_end: i16| {
            [(0, 0), (1, 0), (0, 1), (1, 0), (1, 1), (0, 1)]
                .iter()
                .flat_map(|&(right, down)| {
                    let mut vertex = [0u8; STRIDE];
                    vertex[..4].copy_from_slice(&(x + 9.0 * right as f32).to_le_bytes());
                    vertex[4..8].copy_from_slice(&(20.0 + 12.0 * down as f32).to_le_bytes());
                    let u = if right == 1 { u_end } else { u };
                    vertex[8..10].copy_from_slice(&u.to_le_bytes());
                    vertex[10..12].copy_from_slice(&(104 * down as i16).to_le_bytes());
                    vertex
                })
                .collect::<Vec<u8>>()
        };
        let mut bytes = quad(50.0, 1200, 1200);
        bytes.extend(quad(55.0, 2752, 2832));
        // A quad cut short is not one.
        bytes.extend([0; STRIDE]);
        let glyph = Glyph {
            x: 55.0,
            y: 20.0,
            width: 9.0,
            height: 12.0,
            u: 2752,
            v: 0,
        };
        assert_eq!(quads(&bytes), [glyph]);
    }
}
