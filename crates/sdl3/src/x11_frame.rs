//! A resize border around a client-decorated X11 window, outside its content: what
//! [`crate::wayland_frame`] is on Wayland.
//!
//! Four invisible strips lie against the window's sides and hand a press to the window
//! manager as `_NET_WM_MOVERESIZE`. They follow the window from a connection and a thread
//! of their own, so nothing here waits on SDL's display or holds it up.

use crate::{Window, video};
use std::collections::HashMap;
use std::io::{Read, Write};
use std::os::fd::AsRawFd;
use std::os::unix::net::UnixStream;
use std::sync::{Mutex, OnceLock, mpsc};
use x11rb::connection::{Connection, RequestConnection};
use x11rb::errors::ReplyOrIdError;
use x11rb::protocol::Event;
use x11rb::protocol::xproto::{
    AtomEnum, ButtonPressEvent, ChangeWindowAttributesAux, ClientMessageEvent, ColormapAlloc,
    ConfigureWindowAux, ConnectionExt as _, CreateWindowAux, EventMask, MapState, PropMode,
    StackMode, VisualClass, WindowClass,
};
use x11rb::rust_connection::RustConnection;
use x11rb::wrapper::ConnectionExt as _;

x11rb::atom_manager! {
    Atoms: AtomsCookie {
        _NET_WM_MOVERESIZE,
        _NET_WM_ALLOWED_ACTIONS,
        _NET_WM_ACTION_RESIZE,
        _NET_WM_STATE,
        _NET_WM_STATE_MAXIMIZED_VERT,
        _NET_WM_STATE_MAXIMIZED_HORZ,
        _NET_WM_STATE_FULLSCREEN,
        _NET_WM_STATE_HIDDEN,
        _NET_WM_STATE_SKIP_TASKBAR,
        _NET_WM_STATE_SKIP_PAGER,
        _KDE_NET_WM_STATE_SKIP_SWITCHER,
        _NET_WM_WINDOW_TYPE,
        _NET_WM_WINDOW_TYPE_UTILITY,
        _NET_WM_USER_TIME,
        _MOTIF_WM_HINTS,
    }
}

/// `_NET_WM_MOVERESIZE` directions, clockwise from the top left.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
enum Edge {
    TopLeft = 0,
    Top = 1,
    TopRight = 2,
    Right = 3,
    BottomRight = 4,
    Bottom = 5,
    BottomLeft = 6,
    Left = 7,
}

impl Edge {
    const ALL: [Edge; 8] = [
        Edge::TopLeft,
        Edge::Top,
        Edge::TopRight,
        Edge::Right,
        Edge::BottomRight,
        Edge::Bottom,
        Edge::BottomLeft,
        Edge::Left,
    ];

    fn cursor(self) -> &'static str {
        match self {
            Edge::TopLeft => "top_left_corner",
            Edge::Top => "top_side",
            Edge::TopRight => "top_right_corner",
            Edge::Right => "right_side",
            Edge::BottomRight => "bottom_right_corner",
            Edge::Bottom => "bottom_side",
            Edge::BottomLeft => "bottom_left_corner",
            Edge::Left => "left_side",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Rect {
    x: i32,
    y: i32,
    width: i32,
    height: i32,
}

/// One strip, in root coordinates, and the edges along it, in the strip's own.
type Strip = (Rect, [(Edge, Rect); 3]);

/// The strips around a window `frame`, `reach` wide. A corner takes twice the reach along
/// each side, as on Wayland.
fn strips(frame: Rect, reach: i32) -> [Strip; 4] {
    let Rect {
        x,
        y,
        width,
        height,
    } = frame;
    let wide = width + 2 * reach;
    let corner = (2 * reach).min(wide / 2);
    let inner = reach.min(height / 2);
    let across = |left, middle, right| {
        [
            (
                left,
                Rect {
                    x: 0,
                    y: 0,
                    width: corner,
                    height: reach,
                },
            ),
            (
                middle,
                Rect {
                    x: corner,
                    y: 0,
                    width: wide - 2 * corner,
                    height: reach,
                },
            ),
            (
                right,
                Rect {
                    x: wide - corner,
                    y: 0,
                    width: corner,
                    height: reach,
                },
            ),
        ]
    };
    let down = |top, middle, bottom| {
        [
            (
                top,
                Rect {
                    x: 0,
                    y: 0,
                    width: reach,
                    height: inner,
                },
            ),
            (
                middle,
                Rect {
                    x: 0,
                    y: inner,
                    width: reach,
                    height: height - 2 * inner,
                },
            ),
            (
                bottom,
                Rect {
                    x: 0,
                    y: height - inner,
                    width: reach,
                    height: inner,
                },
            ),
        ]
    };
    [
        (
            Rect {
                x: x - reach,
                y: y - reach,
                width: wide,
                height: reach,
            },
            across(Edge::TopLeft, Edge::Top, Edge::TopRight),
        ),
        (
            Rect {
                x: x - reach,
                y: y + height,
                width: wide,
                height: reach,
            },
            across(Edge::BottomLeft, Edge::Bottom, Edge::BottomRight),
        ),
        (
            Rect {
                x: x - reach,
                y,
                width: reach,
                height,
            },
            down(Edge::TopLeft, Edge::Left, Edge::BottomLeft),
        ),
        (
            Rect {
                x: x + width,
                y,
                width: reach,
                height,
            },
            down(Edge::TopRight, Edge::Right, Edge::BottomRight),
        ),
    ]
}

/// What the event pump wants around a window, by its X id: the reach in pixels, or none.
type Wish = (u32, Option<i32>);

struct Worker {
    wishes: mpsc::Sender<Wish>,
    wake: UnixStream,
}

static WORKER: OnceLock<Option<Mutex<Worker>>> = OnceLock::new();
/// The last wish sent for each SDL window, so that the pump sends only changes.
static SENT: Mutex<Option<HashMap<usize, Wish>>> = Mutex::new(None);

fn send(wish: Wish) {
    let worker = WORKER.get_or_init(|| {
        let (wishes, received) = mpsc::channel();
        let (wake, woken) = UnixStream::pair().ok()?;
        woken.set_nonblocking(true).ok()?;
        std::thread::Builder::new()
            .name("rosemary-x11-frame".into())
            .spawn(move || {
                if let Err(error) = run(&received, woken) {
                    eprintln!("rosemary: sdl3: the X11 resize border stopped: {error}");
                }
            })
            .ok()?;
        Some(Mutex::new(Worker { wishes, wake }))
    });
    if let Some(worker) = worker {
        let mut worker = worker.lock().unwrap_or_else(|e| e.into_inner());
        if worker.wishes.send(wish).is_ok() {
            let _ = worker.wake.write(&[0]);
        }
    }
}

/// Gives `window` a border `reach` window points wide while `wanted`. Video thread only,
/// as part of the event pump.
pub fn update(window: Window, wanted: bool, reach: i32) {
    if !video::is_video_thread() {
        return;
    }
    let Some((_, native)) = video::x11_native_window(window) else {
        return;
    };
    let reach = match (
        video::window_size(window),
        video::window_size_in_pixels(window),
    ) {
        (Some((points, _)), Some((pixels, _))) if wanted && points > 0 => {
            Some((f64::from(reach) * f64::from(pixels) / f64::from(points)).round() as i32)
                .filter(|reach| *reach > 0)
        }
        _ => None,
    };
    let wish = (native as u32, reach);
    let mut sent = SENT.lock().unwrap_or_else(|e| e.into_inner());
    let sent = sent.get_or_insert_with(HashMap::new);
    match sent.insert(window as usize, wish) {
        Some(last) if last == wish => return,
        Some((old, _)) if old != wish.0 => send((old, None)),
        None if reach.is_none() => return,
        _ => {}
    }
    send(wish);
}

/// Takes the border of a window about to be destroyed away.
pub fn forget(window: Window) {
    let wish = SENT
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .as_mut()
        .and_then(|sent| sent.remove(&(window as usize)));
    if let Some((native, Some(_))) = wish {
        send((native, None));
    }
}

struct Border {
    reach: i32,
    strips: [u32; 4],
    /// Per strip, the input-only windows of its three edges.
    edges: [[u32; 3]; 4],
    placed: Option<Rect>,
    /// The window manager's frame around the window, or the window itself.
    top: u32,
}

struct Frames {
    conn: RustConnection,
    root: u32,
    atoms: Atoms,
    cursors: [u32; 8],
    /// Under Xwayland a window without a surface never gets the pointer, so the strips are
    /// transparent windows the window manager keeps above theirs. On an X server they are
    /// input-only and unmanaged: without a compositing manager anything else shows.
    visible: Option<(u8, u32, u32)>,
    borders: HashMap<u32, Border>,
}

fn run(wishes: &mpsc::Receiver<Wish>, mut woken: UnixStream) -> Result<(), ReplyOrIdError> {
    let (conn, screen) = match x11rb::connect(None) {
        Ok(connected) => connected,
        Err(error) => {
            eprintln!("rosemary: sdl3: no X11 resize border: {error}");
            return Ok(());
        }
    };
    let mut frames = Frames::new(conn, screen)?;
    loop {
        let mut drained = [0; 64];
        while matches!(woken.read(&mut drained), Ok(read) if read > 0) {}
        loop {
            match wishes.try_recv() {
                Ok((window, Some(reach))) => frames.attach(window, reach)?,
                Ok((window, None)) => frames.detach(window)?,
                Err(mpsc::TryRecvError::Empty) => break,
                Err(mpsc::TryRecvError::Disconnected) => return Ok(()),
            }
        }
        while let Some(event) = frames.conn.poll_for_event()? {
            frames.handle(&event)?;
        }
        frames.conn.flush()?;
        let mut waits =
            [frames.conn.stream().as_raw_fd(), woken.as_raw_fd()].map(|fd| libc::pollfd {
                fd,
                events: libc::POLLIN,
                revents: 0,
            });
        // SAFETY: two live descriptors.
        unsafe { libc::poll(waits.as_mut_ptr(), waits.len() as libc::nfds_t, -1) };
    }
}

impl Frames {
    fn new(conn: RustConnection, screen: usize) -> Result<Self, ReplyOrIdError> {
        let atoms = Atoms::new(&conn)?.reply()?;
        let screen = conn.setup().roots[screen].clone();
        let root = screen.root;
        let xwayland = conn.extension_information("XWAYLAND")?.is_some();
        let visual = screen
            .allowed_depths
            .iter()
            .filter(|depth| xwayland && depth.depth == 32)
            .find_map(|depth| {
                depth
                    .visuals
                    .iter()
                    .find(|visual| visual.class == VisualClass::TRUE_COLOR)
            })
            .map(|visual| visual.visual_id);
        let visible = match visual {
            Some(visual) => {
                let colormap = conn.generate_id()?;
                conn.create_colormap(ColormapAlloc::NONE, colormap, root, visual)?;
                Some((32, visual, colormap))
            }
            None => None,
        };
        let resources = x11rb::resource_manager::new_from_default(&conn)?;
        let theme = x11rb::cursor::Handle::new(
            &conn,
            conn.setup()
                .roots
                .iter()
                .position(|s| s.root == root)
                .unwrap_or(0),
            &resources,
        )?
        .reply()?;
        let mut cursors = [x11rb::NONE; 8];
        for (cursor, edge) in cursors.iter_mut().zip(Edge::ALL) {
            *cursor = theme.load_cursor(&conn, edge.cursor())?;
        }
        Ok(Self {
            conn,
            root,
            atoms,
            cursors,
            visible,
            borders: HashMap::new(),
        })
    }

    fn attach(&mut self, window: u32, reach: i32) -> Result<(), ReplyOrIdError> {
        if let Some(border) = self.borders.get_mut(&window) {
            border.reach = reach;
            border.placed = None;
            return self.place(window);
        }
        let events = EventMask::STRUCTURE_NOTIFY | EventMask::PROPERTY_CHANGE;
        // Errors name a window already gone, and its border with it.
        if self
            .conn
            .change_window_attributes(window, &ChangeWindowAttributesAux::new().event_mask(events))?
            .check()
            .is_err()
        {
            return Ok(());
        }
        let mut strips = [0; 4];
        let mut edges = [[0; 3]; 4];
        let shape = self::strips(
            Rect {
                x: 0,
                y: 0,
                width: 8 * reach,
                height: 8 * reach,
            },
            reach,
        );
        for (at, (_, along)) in shape.iter().enumerate() {
            strips[at] = self.strip(window)?;
            for (edge, (direction, _)) in edges[at].iter_mut().zip(along) {
                *edge = self.conn.generate_id()?;
                let attributes = CreateWindowAux::new()
                    .event_mask(EventMask::BUTTON_PRESS)
                    .cursor(self.cursors[*direction as usize]);
                self.conn.create_window(
                    0,
                    *edge,
                    strips[at],
                    0,
                    0,
                    1,
                    1,
                    0,
                    WindowClass::INPUT_ONLY,
                    0,
                    &attributes,
                )?;
            }
            self.conn.map_subwindows(strips[at])?;
        }
        self.borders.insert(
            window,
            Border {
                reach,
                strips,
                edges,
                placed: None,
                top: window,
            },
        );
        self.place(window)
    }

    fn strip(&self, window: u32) -> Result<u32, ReplyOrIdError> {
        let (conn, atoms) = (&self.conn, &self.atoms);
        let strip = conn.generate_id()?;
        let Some((depth, visual, colormap)) = self.visible else {
            let attributes = CreateWindowAux::new().override_redirect(1);
            conn.create_window(
                0,
                strip,
                self.root,
                0,
                0,
                1,
                1,
                0,
                WindowClass::INPUT_ONLY,
                0,
                &attributes,
            )?;
            return Ok(strip);
        };
        let attributes = CreateWindowAux::new()
            .background_pixel(0)
            .border_pixel(0)
            .colormap(colormap);
        conn.create_window(
            depth,
            strip,
            self.root,
            0,
            0,
            1,
            1,
            0,
            WindowClass::INPUT_OUTPUT,
            visual,
            &attributes,
        )?;
        // Kept just above its window, undecorated, out of every list and never focused.
        conn.change_property32(
            PropMode::REPLACE,
            strip,
            AtomEnum::WM_TRANSIENT_FOR,
            AtomEnum::WINDOW,
            &[window],
        )?;
        conn.change_property32(
            PropMode::REPLACE,
            strip,
            atoms._NET_WM_WINDOW_TYPE,
            AtomEnum::ATOM,
            &[atoms._NET_WM_WINDOW_TYPE_UTILITY],
        )?;
        conn.change_property32(
            PropMode::REPLACE,
            strip,
            atoms._NET_WM_STATE,
            AtomEnum::ATOM,
            &[
                atoms._NET_WM_STATE_SKIP_TASKBAR,
                atoms._NET_WM_STATE_SKIP_PAGER,
                atoms._KDE_NET_WM_STATE_SKIP_SWITCHER,
            ],
        )?;
        conn.change_property32(
            PropMode::REPLACE,
            strip,
            atoms._NET_WM_USER_TIME,
            AtomEnum::CARDINAL,
            &[0],
        )?;
        // MWM_HINTS_DECORATIONS with none of them.
        conn.change_property32(
            PropMode::REPLACE,
            strip,
            atoms._MOTIF_WM_HINTS,
            atoms._MOTIF_WM_HINTS,
            &[2, 0, 0, 0, 0],
        )?;
        x11rb::properties::WmHints {
            input: Some(false),
            ..Default::default()
        }
        .set(conn, strip)?;
        Ok(strip)
    }

    fn detach(&mut self, window: u32) -> Result<(), ReplyOrIdError> {
        if let Some(border) = self.borders.remove(&window) {
            for strip in border.strips {
                self.conn.destroy_window(strip)?;
            }
            self.conn.change_window_attributes(
                window,
                &ChangeWindowAttributesAux::new().event_mask(EventMask::NO_EVENT),
            )?;
        }
        Ok(())
    }

    fn handle(&mut self, event: &Event) -> Result<(), ReplyOrIdError> {
        let moved = match event {
            Event::ButtonPress(press) if press.detail == 1 => return self.press(press),
            Event::DestroyNotify(gone) if self.borders.contains_key(&gone.window) => {
                return self.detach(gone.window);
            }
            Event::ConfigureNotify(moved) => moved.window,
            Event::MapNotify(mapped) => mapped.window,
            Event::UnmapNotify(unmapped) => unmapped.window,
            Event::ReparentNotify(moved) => moved.window,
            Event::PropertyNotify(changed)
                if changed.atom == self.atoms._NET_WM_STATE
                    || changed.atom == self.atoms._NET_WM_ALLOWED_ACTIONS =>
            {
                changed.window
            }
            _ => return Ok(()),
        };
        let windows: Vec<u32> = self
            .borders
            .iter()
            .filter(|(window, border)| **window == moved || border.top == moved)
            .map(|(window, _)| *window)
            .collect();
        windows
            .into_iter()
            .try_for_each(|window| self.place(window))
    }

    /// Asks the window manager to resize the window from the edge pressed.
    fn press(&self, press: &ButtonPressEvent) -> Result<(), ReplyOrIdError> {
        let Some((window, edge)) = self.borders.iter().find_map(|(window, border)| {
            let along = strips(
                Rect {
                    x: 0,
                    y: 0,
                    width: 0,
                    height: 0,
                },
                border.reach,
            );
            border
                .edges
                .iter()
                .zip(along)
                .find_map(|(windows, (_, along))| {
                    let at = windows.iter().position(|edge| *edge == press.event)?;
                    Some((*window, along[at].0))
                })
        }) else {
            return Ok(());
        };
        const SOURCE_APPLICATION: u32 = 1;
        let data = [
            press.root_x as u32,
            press.root_y as u32,
            edge as u32,
            u32::from(press.detail),
            SOURCE_APPLICATION,
        ];
        // The press grabbed the pointer for this client; the window manager needs it.
        self.conn.ungrab_pointer(press.time)?;
        self.conn.send_event(
            false,
            self.root,
            EventMask::SUBSTRUCTURE_REDIRECT | EventMask::SUBSTRUCTURE_NOTIFY,
            ClientMessageEvent::new(32, window, self.atoms._NET_WM_MOVERESIZE, data),
        )?;
        self.conn.flush()?;
        Ok(())
    }

    /// Where the window is, if it can be resized by hand now.
    fn frame(&self, window: u32) -> Result<Option<Rect>, ReplyOrIdError> {
        let (conn, atoms) = (&self.conn, &self.atoms);
        let list =
            |property| conn.get_property(false, window, property, AtomEnum::ATOM, 0, u32::MAX);
        let (shown, size, origin, allowed, state) = (
            conn.get_window_attributes(window)?,
            conn.get_geometry(window)?,
            conn.translate_coordinates(window, self.root, 0, 0)?,
            list(atoms._NET_WM_ALLOWED_ACTIONS)?,
            list(atoms._NET_WM_STATE)?,
        );
        let (Ok(shown), Ok(size), Ok(origin), Ok(allowed), Ok(state)) = (
            shown.reply(),
            size.reply(),
            origin.reply(),
            allowed.reply(),
            state.reply(),
        ) else {
            return Ok(None);
        };
        let has = |reply: &x11rb::protocol::xproto::GetPropertyReply, atoms: &[u32]| {
            reply
                .value32()
                .is_some_and(|mut found| found.any(|atom| atoms.contains(&atom)))
        };
        // A window manager that tiles, or sizes windows its own way, does not allow it.
        let resizable = shown.map_state == MapState::VIEWABLE
            && has(&allowed, &[atoms._NET_WM_ACTION_RESIZE])
            && !has(
                &state,
                &[
                    atoms._NET_WM_STATE_MAXIMIZED_VERT,
                    atoms._NET_WM_STATE_MAXIMIZED_HORZ,
                    atoms._NET_WM_STATE_FULLSCREEN,
                    atoms._NET_WM_STATE_HIDDEN,
                ],
            );
        Ok(resizable.then(|| Rect {
            x: i32::from(origin.dst_x),
            y: i32::from(origin.dst_y),
            width: i32::from(size.width),
            height: i32::from(size.height),
        }))
    }

    fn place(&mut self, window: u32) -> Result<(), ReplyOrIdError> {
        let frame = self.frame(window)?;
        let Some(border) = self.borders.get_mut(&window) else {
            return Ok(());
        };
        let Some(frame) = frame else {
            if border.placed.take().is_some() {
                for strip in border.strips {
                    self.conn.unmap_window(strip)?;
                }
            }
            return Ok(());
        };
        if self.visible.is_none() {
            let top = top_level(&self.conn, self.root, window)?;
            if border.top != top && top != window {
                self.conn.change_window_attributes(
                    top,
                    &ChangeWindowAttributesAux::new().event_mask(EventMask::STRUCTURE_NOTIFY),
                )?;
            }
            border.top = top;
        }
        for ((strip, edges), (outer, along)) in border
            .strips
            .iter()
            .zip(&border.edges)
            .zip(strips(frame, border.reach))
        {
            if border.placed != Some(frame) {
                for (edge, (_, part)) in edges.iter().zip(along) {
                    self.conn.configure_window(*edge, &at(part))?;
                }
                self.conn.configure_window(*strip, &at(outer))?;
                if self.visible.is_some() {
                    // The position is the program's, not the window manager's to choose.
                    let mut hints = x11rb::properties::WmSizeHints::new();
                    let size = (outer.width.max(1), outer.height.max(1));
                    hints.position = Some((
                        x11rb::properties::WmSizeHintsSpecification::UserSpecified,
                        outer.x,
                        outer.y,
                    ));
                    hints.size = Some((
                        x11rb::properties::WmSizeHintsSpecification::UserSpecified,
                        size.0,
                        size.1,
                    ));
                    hints.min_size = Some(size);
                    hints.max_size = Some(size);
                    hints.win_gravity = Some(x11rb::protocol::xproto::Gravity::STATIC);
                    hints.set_normal_hints(&self.conn, *strip)?;
                }
            }
            if self.visible.is_none() {
                let above = ConfigureWindowAux::new()
                    .sibling(border.top)
                    .stack_mode(StackMode::ABOVE);
                self.conn.configure_window(*strip, &above)?;
            }
            if border.placed.is_none() {
                self.conn.map_window(*strip)?;
            }
        }
        border.placed = Some(frame);
        Ok(())
    }
}

fn at(rect: Rect) -> ConfigureWindowAux {
    ConfigureWindowAux::new()
        .x(rect.x)
        .y(rect.y)
        .width(rect.width.max(1) as u32)
        .height(rect.height.max(1) as u32)
}

/// The child of the root `window` is in: the window manager's frame, or itself.
fn top_level(conn: &RustConnection, root: u32, window: u32) -> Result<u32, ReplyOrIdError> {
    let mut top = window;
    while let Ok(tree) = conn.query_tree(top)?.reply() {
        if tree.parent == root || tree.parent == x11rb::NONE {
            break;
        }
        top = tree.parent;
    }
    Ok(top)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_strips_surround_the_window_without_touching_it() {
        let frame = Rect {
            x: 100,
            y: 50,
            width: 400,
            height: 300,
        };
        let reach = 10;
        let at = |x: i32, y: i32| {
            let holds = |r: &Rect, x: i32, y: i32| {
                (r.x..r.x + r.width).contains(&x) && (r.y..r.y + r.height).contains(&y)
            };
            let hits: Vec<Edge> = strips(frame, reach)
                .iter()
                .filter(|(outer, _)| holds(outer, x, y))
                .flat_map(|(outer, along)| {
                    along
                        .iter()
                        .filter(|(_, part)| holds(part, x - outer.x, y - outer.y))
                        .map(|(edge, _)| *edge)
                        .collect::<Vec<_>>()
                })
                .collect();
            assert!(hits.len() <= 1, "{x},{y} is on {hits:?}");
            hits.first().copied()
        };
        for x in 100..500 {
            for y in [50, 200, 349] {
                assert_eq!(at(x, y), None, "inside at {x},{y}");
            }
        }
        assert_eq!(at(300, 49), Some(Edge::Top));
        assert_eq!(at(300, 350), Some(Edge::Bottom));
        assert_eq!(at(99, 200), Some(Edge::Left));
        assert_eq!(at(500, 200), Some(Edge::Right));
        assert_eq!(at(95, 45), Some(Edge::TopLeft));
        assert_eq!(at(95, 55), Some(Edge::TopLeft));
        assert_eq!(at(505, 355), Some(Edge::BottomRight));
        assert_eq!(at(505, 345), Some(Edge::BottomRight));
        assert_eq!(at(89, 200), None);
    }
}
