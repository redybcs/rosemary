//! Text a program draws over its finished frame in a draw of its own, such as
//! a debug display: a client may read it as it is drawn, and leave it out.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::Sender;
use std::sync::{Mutex, MutexGuard};

/// One character's box, in the frame's pixels, and where its picture is in the
/// font's texture, in the program's own units.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Glyph {
    pub x: f32,
    pub y: f32,
    pub width: f32,
    pub height: f32,
    pub u: i16,
    pub v: i16,
}

#[derive(Clone)]
pub(crate) struct Text {
    /// When it was drawn, `CLOCK_MONOTONIC` nanoseconds.
    pub time: u64,
    pub glyphs: Vec<Glyph>,
}

struct State {
    hiding: Vec<u64>,
    reading: Vec<Sender<Text>>,
}

static STATE: Mutex<State> = Mutex::new(State {
    hiding: Vec::new(),
    reading: Vec::new(),
});
/// Whether anyone hides or reads, kept beside the lock for the renderer.
static WANTED: AtomicBool = AtomicBool::new(false);

fn change(change: impl FnOnce(&mut State)) {
    let mut state = state();
    change(&mut state);
    let wanted = !state.hiding.is_empty() || !state.reading.is_empty();
    WANTED.store(wanted, Ordering::Release);
}

fn state() -> MutexGuard<'static, State> {
    STATE.lock().unwrap_or_else(|e| e.into_inner())
}

pub(crate) fn hide(client: u64, hidden: bool) {
    change(|state| {
        state.hiding.retain(|hider| *hider != client);
        if hidden {
            state.hiding.push(client);
        }
    });
}

pub(crate) fn hidden() -> bool {
    !state().hiding.is_empty()
}

/// Send the next text drawn to `reader`.
pub(crate) fn read(reader: Sender<Text>) {
    change(|state| state.reading.push(reader));
}

/// Whether the renderer is to look for such text at all.
#[inline]
pub fn wanted() -> bool {
    WANTED.load(Ordering::Acquire)
}

/// The program is drawing such text, which `glyphs` reads. `true` when it is
/// to be left out of the frame.
pub fn drawn(glyphs: impl FnOnce() -> Vec<Glyph>) -> bool {
    let mut hidden = false;
    let mut readers = Vec::new();
    change(|state| {
        hidden = !state.hiding.is_empty();
        readers = std::mem::take(&mut state.reading);
    });
    if !readers.is_empty() {
        let text = Text {
            time: crate::now(),
            glyphs: glyphs(),
        };
        for reader in readers {
            // A reader that gave up is fine.
            let _ = reader.send(text.clone());
        }
    }
    hidden
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn text_is_read_once_and_hidden_until_every_hider_goes() {
        let glyph = Glyph {
            x: 1.0,
            y: 2.0,
            width: 3.0,
            height: 4.0,
            u: 5,
            v: 6,
        };
        assert!(!wanted());
        let (sender, reader) = std::sync::mpsc::channel();
        read(sender);
        assert!(wanted());
        assert!(!drawn(|| vec![glyph]), "reading does not hide");
        assert_eq!(reader.recv().unwrap().glyphs, [glyph]);
        assert!(!wanted());
        hide(1, true);
        hide(2, true);
        hide(1, false);
        assert!(drawn(|| panic!("nobody reads")));
        hide(2, false);
        assert!(!hidden() && !wanted());
    }
}
