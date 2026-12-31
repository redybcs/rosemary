//! Where each corner of a scene was in the picture a frame ago, for light that is evened out
//! over frames to be found again on what moves: a limb takes its own along.
//!
//! What is kept for rays says where all corners are. It is kept for a frame more, with which
//! of them each draw drew. A draw is the same as one before if it draws the same corners of
//! the same buffers, and is as many as that among those that do.

use std::sync::Mutex;

use ash::vk;

use super::{Fill, Gpu, GpuBuffer};
use crate::hash::FastMap;

/// So many draws are told apart, the first ones.
const DRAWS: usize = 4096;
/// How many there are, by the first triangle of each, and again by which it is.
const LIST_BYTES: u64 = 16 + 2 * DRAWS as u64 * 8;

struct Kept {
    corners: GpuBuffer,
    now: GpuBuffer,
    before: GpuBuffer,
}

// SAFETY: these are only told to the device, and never let go of or changed here.
unsafe impl Send for Kept {}
// SAFETY: as above.
unsafe impl Sync for Kept {}

static KEPT: Mutex<Option<&'static Kept>> = Mutex::new(None);

/// The corners and the draws of the frame before, and the draws of this one, for a shader.
pub(crate) fn kept(gpu: &Gpu, corners: u64) -> Result<[&'static GpuBuffer; 3], String> {
    let mut kept = KEPT.lock().unwrap_or_else(|e| e.into_inner());
    let kept = match *kept {
        Some(kept) => kept,
        None => {
            let list = || gpu.create_private_buffer(LIST_BYTES, Fill::Zero);
            // Never let go of, as what rays go through.
            *kept.insert(Box::leak(Box::new(Kept {
                corners: gpu.create_private_buffer(corners, Fill::Overwritten)?,
                now: list()?,
                before: list()?,
            })))
        }
    };
    Ok([&kept.corners, &kept.before, &kept.now])
}

/// Before anything of a frame is drawn: what is there is of the one before. A frame that is
/// drawn again does this again.
/// `corners` are kept in this much of the buffer.
pub(crate) fn begin(device: &ash::Device, cb: vk::CommandBuffer, corners: (vk::Buffer, u64)) {
    let kept = *KEPT.lock().unwrap_or_else(|e| e.into_inner());
    let Some(kept) = kept else { return };
    crate::compute_pass::barrier(device, cb);
    for (from, to, size) in [
        (corners.0, kept.corners.buffer, corners.1),
        (kept.now.buffer, kept.before.buffer, LIST_BYTES),
    ] {
        // SAFETY: both hold this much, outside a render pass.
        unsafe { device.cmd_copy_buffer(cb, from, to, &[vk::BufferCopy::default().size(size)]) };
    }
    crate::compute_pass::barrier(device, cb);
}

/// The draws of a frame, as they are recorded.
#[derive(Default)]
pub(crate) struct Draws {
    /// The first triangle of each, and which it is.
    all: Vec<[u32; 2]>,
    /// How many there were of each kind.
    alike: FastMap<u64, u32>,
}

impl Draws {
    pub(crate) fn note(&mut self, kind: u64, first: u32) {
        let nth = self.alike.entry(kind).or_insert(0);
        *nth += 1;
        // As murmur ends, for all of it to count in what is left.
        let mut which = kind ^ u64::from(*nth).wrapping_mul(0x9e37_79b9_7f4a_7c15);
        which = (which ^ which >> 33).wrapping_mul(0xff51_afd7_ed55_8ccd);
        self.all.push([first, (which ^ which >> 32) as u32]);
    }

    fn words(&self, kept: u32) -> Vec<u32> {
        let by_first = &self.all[..self.all.len().min(DRAWS)];
        let mut by_which: Vec<_> = by_first
            .iter()
            .map(|[first, which]| [*which, *first])
            .collect();
        by_which.sort_unstable();
        let mut words = vec![0; (LIST_BYTES / 4) as usize];
        words[0] = by_first.len() as u32;
        words[1] = kept;
        words[4..][..by_first.len() * 2].copy_from_slice(by_first.as_flattened());
        words[4 + DRAWS * 2..][..by_which.len() * 2].copy_from_slice(by_which.as_flattened());
        words
    }

    /// Keep which they were, after the pass. Of so many triangles there are corners
    /// where the frame is drawn again.
    pub(crate) fn keep(self, device: &ash::Device, cb: vk::CommandBuffer, most: u32) {
        let kept = *KEPT.lock().unwrap_or_else(|e| e.into_inner());
        let Some(kept) = kept else { return };
        /// So many bytes can be put into a command buffer at once.
        const MOST: usize = 65536;
        let words = self.words(most);
        for (i, some) in words.chunks(MOST / 4).enumerate() {
            // SAFETY: plain numbers, and room for as many, outside a render pass.
            unsafe {
                let bytes = std::slice::from_raw_parts(some.as_ptr().cast(), size_of_val(some));
                device.cmd_update_buffer(cb, kept.now.buffer, (i * MOST) as u64, bytes);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_draw_is_found_again_wherever_it_comes_in_the_next_frame() {
        let told = |draws: &[(u64, u32)]| {
            let mut all = Draws::default();
            draws
                .iter()
                .for_each(|(kind, first)| all.note(*kind, *first));
            all.words(100)
        };
        let first_of = |words: &[u32], which: u32| {
            let list = words[4 + DRAWS * 2..].as_chunks::<2>().0;
            let list = &list[..words[0] as usize];
            assert!(list.is_sorted());
            list.binary_search_by_key(&which, |at| at[0])
                .ok()
                .map(|i| list[i][1])
        };
        // Two of a kind, and one that is new.
        let (was, now) = (
            told(&[(7, 0), (9, 10), (7, 30)]),
            told(&[(5, 0), (7, 4), (7, 14), (9, 34)]),
        );
        let which = |i: usize| now[4 + i * 2 + 1];
        let found = [0, 1, 2, 3].map(|i| first_of(&was, which(i)));
        assert_eq!(found, [None, Some(0), Some(30), Some(10)]);
        // More than there is room for goes without.
        let many: Vec<_> = (0..5000).map(|i| (i, i as u32)).collect();
        assert_eq!(told(&many)[0], DRAWS as u32);
    }
}
