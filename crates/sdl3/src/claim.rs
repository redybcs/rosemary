//! One window's input, taken from a program instead of the host's devices.
//!
//! While a window is claimed, [`crate::video::poll`] hands out the claimer's
//! events for it and drops the host's, and everything that asks SDL about
//! focus, the pointer, buttons or modifiers is answered from here. The host's
//! own pointer, focus and windows are never touched, so the window may be
//! hidden or behind others.

use std::collections::{BTreeMap, VecDeque};
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use std::sync::mpsc::Sender;
use std::sync::{Mutex, MutexGuard, OnceLock};
use std::time::{Duration, Instant};

use crate::Window;
use crate::keycodes::{keymod, scancode};
use crate::mouse;
use crate::video::{self, Event, flags};

/// What a claimer does to its window, positions being window points.
#[derive(Clone, Debug, PartialEq)]
pub enum Input {
    Key {
        scancode: u32,
        key: u32,
        /// What it types alone and with Shift, where it types anything.
        types: Option<(char, char)>,
        down: bool,
    },
    MoveTo(f32, f32),
    MoveBy(f32, f32),
    Button {
        button: u8,
        down: bool,
    },
    Scroll(f32, f32),
}

enum Step {
    Claim(u32),
    Input(Input),
    /// Let go of everything held, then [`Step::Unclaim`].
    Release,
    Unclaim,
    /// Answered once the program has been given every step before it.
    Mark(Sender<()>),
}

#[derive(Default)]
struct State {
    steps: VecDeque<Step>,
    /// Held keys by scancode, with their keycodes.
    keys: BTreeMap<u32, u32>,
    buttons: u32,
    modifiers: u16,
    pointer: (f32, f32),
    had_focus: bool,
    /// What the key press last handed out types.
    text: Option<String>,
    last_click: Option<(u8, u8, Instant, (f32, f32))>,
}

static STATE: Mutex<State> = Mutex::new(State {
    steps: VecDeque::new(),
    keys: BTreeMap::new(),
    buttons: 0,
    modifiers: 0,
    pointer: (0.0, 0.0),
    had_focus: false,
    text: None,
    last_click: None,
});
/// The claimed window's id, or zero.
static CLAIMED: AtomicU32 = AtomicU32::new(0);
static PENDING: AtomicBool = AtomicBool::new(false);

const DOUBLE_CLICK: Duration = Duration::from_millis(500);
const DOUBLE_CLICK_SLOP: f32 = 4.0;

fn state() -> MutexGuard<'static, State> {
    STATE.lock().unwrap_or_else(|e| e.into_inner())
}

fn push(steps: impl IntoIterator<Item = Step>) {
    let mut state = state();
    state.steps.extend(steps);
    PENDING.store(true, Ordering::Release);
    drop(state);
    // A program with nothing to do sleeps until SDL has an event.
    video::wake();
}

/// Take over the input of the window with SDL id `window`.
pub fn claim(window: u32) {
    push([Step::Claim(window)]);
}

/// Told of the claimer's motion as it is queued, ahead of the program, and of its keys and
/// buttons.
static LISTENERS: OnceLock<(fn(f32, f32), fn())> = OnceLock::new();

/// Tell `moved` of the claimer's motion and `pressed` of its keys and buttons, as [`crate::wayland::motion`] does of the host's.
pub fn listen(moved: fn(f32, f32), pressed: fn()) {
    let _ = LISTENERS.set((moved, pressed));
}

/// Queue `inputs`; `taken` is told once the program has been given them all.
pub fn send(inputs: Vec<Input>, taken: Sender<()>) {
    let listeners = LISTENERS.get();
    if let Some((moved, _)) = listeners {
        for input in &inputs {
            if let Input::MoveBy(dx, dy) = input {
                moved(*dx, *dy);
            }
        }
    }
    let press = |input: &Input| matches!(input, Input::Key { .. } | Input::Button { .. });
    let pressed = listeners.filter(|_| inputs.iter().any(press));
    push(
        inputs
            .into_iter()
            .map(Step::Input)
            .chain([Step::Mark(taken)]),
    );
    // Once the program can take it in the frame this begins.
    if let Some((_, pressed)) = pressed {
        pressed();
    }
}

/// Drop what the program has not been given yet, let go of everything held
/// and give the window's input back to the host. `taken` is told once the
/// program has been given the releases.
pub fn release(taken: Sender<()>) {
    let mut state = state();
    state
        .steps
        .retain(|step| !matches!(step, Step::Input(_) | Step::Mark(_)));
    drop(state);
    push([Step::Release, Step::Mark(taken)]);
}

/// The scancodes and [`mouse`] buttons the claimer holds down.
pub fn held() -> (Vec<u32>, Vec<u8>) {
    let state = state();
    let buttons = (mouse::LEFT..=mouse::X2)
        .filter(|&button| state.buttons & mouse::mask(button) != 0)
        .collect();
    (state.keys.keys().copied().collect(), buttons)
}

/// Whether any window's input is claimed. From any thread.
#[inline]
pub fn active() -> bool {
    CLAIMED.load(Ordering::Acquire) != 0
}

/// Whether `window`'s input is claimed.
#[inline]
pub fn claims(window: Window) -> bool {
    let claimed = CLAIMED.load(Ordering::Acquire);
    claimed != 0 && !window.is_null() && video::window_id(window) == claimed
}

/// The claimed window, while it exists.
pub(crate) fn window() -> Option<Window> {
    let claimed = CLAIMED.load(Ordering::Acquire);
    if claimed == 0 {
        return None;
    }
    let window = video::window_from_id(claimed);
    (!window.is_null()).then_some(window)
}

/// The pointer in the claimed window, and held buttons.
pub(crate) fn mouse_state() -> Option<(f32, f32, u32)> {
    window()?;
    let state = state();
    Some((state.pointer.0, state.pointer.1, state.buttons))
}

pub(crate) fn modifiers() -> Option<u16> {
    window()?;
    Some(state().modifiers)
}

pub(crate) fn key_down(scancode: u32) -> Option<bool> {
    window()?;
    Some(state().keys.contains_key(&scancode))
}

pub(crate) fn take_text() -> Option<String> {
    window()?;
    state().text.take()
}

/// Move the claimer's pointer for a warp the program asked for. `false` when
/// `window` is not claimed, and the warp is the host's to make.
pub fn warp(window: Window, x: f32, y: f32) -> bool {
    if !claims(window) {
        return false;
    }
    state().pointer = (x, y);
    true
}

/// Whether an event the host sent still goes to the program.
pub(crate) fn admits(event: &Event) -> bool {
    let claimed = CLAIMED.load(Ordering::Acquire);
    if claimed == 0 {
        return true;
    }
    match event {
        Event::WindowFocus { window, .. }
        | Event::WindowMouse { window, .. }
        | Event::Text { window, .. }
        | Event::TextEditing { window, .. }
        | Event::MouseMotion { window, .. }
        | Event::MouseWheel { window, .. }
        | Event::Pinch { window, .. } => *window != claimed,
        // The release of what was held when the claim began still arrives.
        Event::Key {
            window,
            scancode,
            down,
            ..
        } => *window != claimed || (!down && !state().keys.contains_key(scancode)),
        Event::MouseButton {
            window,
            button,
            down,
            ..
        } => *window != claimed || (!down && state().buttons & mouse::mask(*button) == 0),
        _ => true,
    }
}

/// The next event of the claimer's. Video thread only.
pub(crate) fn take() -> Option<Event> {
    if !PENDING.load(Ordering::Acquire) {
        return None;
    }
    loop {
        let mut state = state();
        let Some(step) = state.steps.pop_front() else {
            PENDING.store(false, Ordering::Release);
            return None;
        };
        match step {
            Step::Claim(id) => {
                let window = video::window_from_id(id);
                if window.is_null() {
                    continue;
                }
                let (width, height) = video::window_size(window).unwrap_or((0, 0));
                state.pointer = (width as f32 / 2.0, height as f32 / 2.0);
                state.had_focus = host_focus(window);
                CLAIMED.store(id, Ordering::Release);
                if !state.had_focus {
                    return Some(Event::WindowFocus {
                        window: id,
                        gained: true,
                    });
                }
            }
            Step::Input(input) => {
                let id = CLAIMED.load(Ordering::Acquire);
                let window = video::window_from_id(id);
                if id == 0 || window.is_null() {
                    continue;
                }
                let size = video::window_size(window).unwrap_or((i32::MAX, i32::MAX));
                return Some(state.event(id, size, input));
            }
            Step::Release => {
                let held = state.held();
                state.steps.push_front(Step::Unclaim);
                for input in held {
                    state.steps.push_front(Step::Input(input));
                }
            }
            Step::Unclaim => {
                let id = CLAIMED.swap(0, Ordering::AcqRel);
                let window = video::window_from_id(id);
                let had_focus = state.had_focus;
                *state = State {
                    steps: std::mem::take(&mut state.steps),
                    ..State::default()
                };
                if id == 0 || window.is_null() {
                    continue;
                }
                let focus = host_focus(window);
                // A focus change the host made meanwhile was kept back.
                if !focus || !had_focus {
                    return Some(Event::WindowFocus {
                        window: id,
                        gained: focus,
                    });
                }
            }
            Step::Mark(taken) => {
                let _ = taken.send(());
            }
        }
    }
}

fn host_focus(window: Window) -> bool {
    video::host_window_flags(window) & flags::INPUT_FOCUS != 0
}

fn modifier_bit(code: u32) -> u16 {
    match code {
        scancode::LSHIFT => keymod::LSHIFT,
        scancode::RSHIFT => keymod::RSHIFT,
        scancode::LCTRL => keymod::LCTRL,
        scancode::RCTRL => keymod::RCTRL,
        scancode::LALT => keymod::LALT,
        scancode::RALT => keymod::RALT,
        scancode::LGUI => keymod::LGUI,
        scancode::RGUI => keymod::RGUI,
        _ => 0,
    }
}

impl State {
    /// The releases of everything held.
    fn held(&self) -> Vec<Input> {
        let keys = self.keys.iter().map(|(&scancode, &key)| Input::Key {
            scancode,
            key,
            types: None,
            down: false,
        });
        let buttons = (mouse::LEFT..=mouse::X2)
            .filter(|&button| self.buttons & mouse::mask(button) != 0)
            .map(|button| Input::Button {
                button,
                down: false,
            });
        keys.chain(buttons).collect()
    }

    fn event(&mut self, window: u32, size: (i32, i32), input: Input) -> Event {
        match input {
            Input::Key {
                scancode,
                key,
                types,
                down,
            } => {
                let repeat = match down {
                    true => self.keys.insert(scancode, key).is_some(),
                    false => {
                        self.keys.remove(&scancode);
                        false
                    }
                };
                match down {
                    true => self.modifiers |= modifier_bit(scancode),
                    false => self.modifiers &= !modifier_bit(scancode),
                }
                let chord = self.modifiers & (keymod::CTRL | keymod::GUI) != 0;
                let shifted = self.modifiers & keymod::SHIFT != 0;
                self.text = types.filter(|_| down && !chord).map(|(plain, with_shift)| {
                    match shifted {
                        true => with_shift,
                        false => plain,
                    }
                    .to_string()
                });
                Event::Key {
                    window,
                    scancode,
                    key,
                    modifiers: self.modifiers,
                    down,
                    repeat,
                }
            }
            Input::MoveTo(x, y) => {
                let (dx, dy) = (x - self.pointer.0, y - self.pointer.1);
                self.motion(window, size, dx, dy)
            }
            Input::MoveBy(dx, dy) => self.motion(window, size, dx, dy),
            Input::Button { button, down } => {
                match down {
                    true => self.buttons |= mouse::mask(button),
                    false => self.buttons &= !mouse::mask(button),
                }
                let (x, y) = self.pointer;
                Event::MouseButton {
                    window,
                    button,
                    down,
                    clicks: self.clicks(button, down),
                    x,
                    y,
                }
            }
            Input::Scroll(x, y) => Event::MouseWheel { window, x, y },
        }
    }

    /// The deltas are reported whole, and the position stops at the window's
    /// edge, as SDL's does in relative mode.
    fn motion(&mut self, window: u32, size: (i32, i32), dx: f32, dy: f32) -> Event {
        let within = |at: f32, length: i32| at.clamp(0.0, (length - 1).max(0) as f32);
        self.pointer = (
            within(self.pointer.0 + dx, size.0),
            within(self.pointer.1 + dy, size.1),
        );
        Event::MouseMotion {
            window,
            x: self.pointer.0,
            y: self.pointer.1,
            dx,
            dy,
            buttons: self.buttons,
        }
    }

    fn clicks(&mut self, button: u8, down: bool) -> u8 {
        let at = self.pointer;
        if down {
            let count = match self.last_click {
                Some((last, count, when, from))
                    if last == button
                        && when.elapsed() < DOUBLE_CLICK
                        && (from.0 - at.0).abs() <= DOUBLE_CLICK_SLOP
                        && (from.1 - at.1).abs() <= DOUBLE_CLICK_SLOP =>
                {
                    count.saturating_add(1)
                }
                _ => 1,
            };
            self.last_click = Some((button, count, Instant::now(), at));
        }
        self.last_click
            .filter(|(last, ..)| *last == button)
            .map_or(1, |(_, count, ..)| count)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const SIZE: (i32, i32) = (800, 600);

    fn key(code: u32, down: bool) -> Input {
        Input::Key {
            scancode: code,
            key: code,
            types: None,
            down,
        }
    }

    #[test]
    fn everything_held_is_let_go() {
        let mut state = State::default();
        state.event(1, SIZE, key(scancode::W, true));
        state.event(1, SIZE, key(scancode::A, true));
        state.event(1, SIZE, key(scancode::A, false));
        state.event(
            1,
            SIZE,
            Input::Button {
                button: mouse::RIGHT,
                down: true,
            },
        );
        assert_eq!(
            state.held(),
            [
                key(scancode::W, false),
                Input::Button {
                    button: mouse::RIGHT,
                    down: false
                }
            ]
        );
        for input in state.held() {
            state.event(1, SIZE, input);
        }
        assert!(state.held().is_empty());
    }

    #[test]
    fn relative_motion_keeps_its_deltas_at_the_edge() {
        let mut state = State::default();
        let event = state.event(1, SIZE, Input::MoveBy(-50.0, 900.0));
        assert!(matches!(
            event,
            Event::MouseMotion { x, y, dx, dy, .. }
                if (x, y, dx, dy) == (0.0, 599.0, -50.0, 900.0)
        ));
    }

    #[test]
    fn a_held_modifier_is_on_the_keys_after_it_until_released() {
        let mut state = State::default();
        let modifiers = |event| match event {
            Event::Key { modifiers, .. } => modifiers,
            _ => unreachable!(),
        };
        assert_eq!(
            modifiers(state.event(1, SIZE, key(scancode::LSHIFT, true))),
            keymod::LSHIFT
        );
        assert_eq!(
            modifiers(state.event(1, SIZE, key(scancode::W, true))),
            keymod::LSHIFT
        );
        assert_eq!(
            modifiers(state.event(1, SIZE, key(scancode::LSHIFT, false))),
            0
        );
    }

    #[test]
    fn a_quick_second_press_is_a_double_click() {
        let mut state = State::default();
        let mut press = |down| match state.event(
            1,
            SIZE,
            Input::Button {
                button: mouse::LEFT,
                down,
            },
        ) {
            Event::MouseButton { clicks, .. } => clicks,
            _ => unreachable!(),
        };
        assert_eq!([press(true), press(false)], [1, 1]);
        assert_eq!([press(true), press(false)], [2, 2]);
    }
}
