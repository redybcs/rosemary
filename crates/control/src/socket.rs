//! The socket: one thread that accepts, and one for each client.

use std::io;
use std::os::fd::{AsRawFd, FromRawFd, OwnedFd, RawFd};
use std::os::unix::ffi::OsStrExt;
use std::os::unix::fs::FileTypeExt;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::mpsc::{self, RecvTimeoutError};
use std::sync::{Arc, Mutex, Once};
use std::time::Duration;

use sdl3::claim::{self, Input};

use crate::ENV;
use crate::frames::{self, Frame};
use crate::limit;
use crate::overlay;
use crate::protocol::{self, Request};
use crate::{bodies, clip};

const VERSION: u32 = 1;
const MAX_CLIENTS: usize = 8;
const MAX_PACKET: usize = 16 * 1024;
/// How long the program may take to read its input before the client hears
/// that it has not.
const INPUT_TIMEOUT: Duration = Duration::from_secs(2);
/// How much longer than it asked a client waits for a copy already begun.
const COPY_GRACE: Duration = Duration::from_secs(2);
/// How long a client may leave a reply unread before it is dropped.
const SEND_TIMEOUT_SECONDS: i64 = 5;
/// How long to wait for the program to draw overlay text: several frames.
const OVERLAY_TIMEOUT: Duration = Duration::from_millis(250);
/// The most characters one reply lists.
const MAX_GLYPHS: usize = 256;
/// Between looks at a path another process has.
const RETRY: Duration = Duration::from_secs(1);

/// The client whose input the window takes, or zero.
static INPUT_OWNER: AtomicU64 = AtomicU64::new(0);

pub fn start() {
    static ONCE: Once = Once::new();
    ONCE.call_once(|| {
        let Some(path) = path() else {
            return;
        };
        spawn("control", move || {
            if let Some(listener) = listen_in_turn(&path) {
                accept(&listener);
            }
        });
    });
}

/// [`listen`], waiting for another process on the same path to go.
fn listen_in_turn(path: &Path) -> Option<OwnedFd> {
    let mut told = false;
    loop {
        match listen(path) {
            Ok(listener) => {
                eprintln!("rosemary: control: listening on {}", path.display());
                return Some(listener);
            }
            Err(error) if error.kind() == io::ErrorKind::AddrInUse => {
                if !std::mem::replace(&mut told, true) {
                    eprintln!("rosemary: control: {}: {error}; waiting", path.display());
                }
                std::thread::sleep(RETRY);
            }
            Err(error) => {
                eprintln!("rosemary: control: {}: {error}", path.display());
                return None;
            }
        }
    }
}

fn path() -> Option<PathBuf> {
    let value = std::env::var_os(ENV)?;
    match value.as_bytes() {
        b"1" => match std::env::var_os("XDG_RUNTIME_DIR") {
            Some(directory) => Some(Path::new(&directory).join("rosemary-control.sock")),
            None => {
                eprintln!("rosemary: control: {ENV}=1 needs XDG_RUNTIME_DIR; give a path instead");
                None
            }
        },
        _ => Some(PathBuf::from(value)),
    }
}

fn spawn(name: &str, body: impl FnOnce() + Send + 'static) {
    if let Err(error) = std::thread::Builder::new()
        .name(name.to_owned())
        .spawn(body)
    {
        eprintln!("rosemary: control: no thread: {error}");
    }
}

fn check(result: libc::c_int) -> io::Result<libc::c_int> {
    match result {
        -1 => Err(io::Error::last_os_error()),
        result => Ok(result),
    }
}

fn socket() -> io::Result<OwnedFd> {
    // SAFETY: plain values in; a descriptor this owns out.
    unsafe {
        let fd = check(libc::socket(
            libc::AF_UNIX,
            libc::SOCK_SEQPACKET | libc::SOCK_CLOEXEC,
            0,
        ))?;
        Ok(OwnedFd::from_raw_fd(fd))
    }
}

fn address(path: &Path) -> io::Result<libc::sockaddr_un> {
    // SAFETY: all zeroes is an empty address.
    let mut address: libc::sockaddr_un = unsafe { std::mem::zeroed() };
    address.sun_family = libc::AF_UNIX as libc::sa_family_t;
    let bytes = path.as_os_str().as_bytes();
    if bytes.len() >= address.sun_path.len() || bytes.contains(&0) {
        return Err(io::Error::other("the path is too long for a socket"));
    }
    for (to, from) in address.sun_path.iter_mut().zip(bytes) {
        *to = *from as libc::c_char;
    }
    Ok(address)
}

fn connects(path: &Path) -> io::Result<bool> {
    let socket = socket()?;
    let address = address(path)?;
    // SAFETY: a live socket and a whole address.
    let result = unsafe {
        libc::connect(
            socket.as_raw_fd(),
            (&raw const address).cast(),
            size_of_val(&address) as libc::socklen_t,
        )
    };
    Ok(result == 0)
}

fn listen(path: &Path) -> io::Result<OwnedFd> {
    if let Ok(metadata) = std::fs::symlink_metadata(path) {
        if !metadata.file_type().is_socket() {
            return Err(io::Error::other("exists and is not a socket"));
        }
        if connects(path)? {
            return Err(io::Error::new(
                io::ErrorKind::AddrInUse,
                "another process is listening",
            ));
        }
        std::fs::remove_file(path)?;
    }
    let listener = socket()?;
    let address = address(path)?;
    let fd = listener.as_raw_fd();
    // SAFETY: a live socket and a whole address. The mode is set before the
    // bind, so the file is never open to anyone else.
    unsafe {
        check(libc::fchmod(fd, 0o600))?;
        check(libc::bind(
            fd,
            (&raw const address).cast(),
            size_of_val(&address) as libc::socklen_t,
        ))?;
        check(libc::listen(fd, MAX_CLIENTS as libc::c_int))?;
    }
    Ok(listener)
}

fn same_user(client: &OwnedFd) -> bool {
    let mut peer = libc::ucred {
        pid: 0,
        uid: 0,
        gid: 0,
    };
    let mut length = size_of_val(&peer) as libc::socklen_t;
    // SAFETY: a live socket, and room for the credentials it is told of.
    unsafe {
        libc::getsockopt(
            client.as_raw_fd(),
            libc::SOL_SOCKET,
            libc::SO_PEERCRED,
            (&raw mut peer).cast(),
            &mut length,
        ) == 0
            && peer.uid == libc::geteuid()
    }
}

fn accept(listener: &OwnedFd) {
    static CLIENTS: AtomicUsize = AtomicUsize::new(0);
    static NEXT: AtomicU64 = AtomicU64::new(1);
    loop {
        // SAFETY: a live listening socket.
        let accepted = check(unsafe {
            libc::accept4(
                listener.as_raw_fd(),
                std::ptr::null_mut(),
                std::ptr::null_mut(),
                libc::SOCK_CLOEXEC,
            )
        });
        let client = match accepted {
            // SAFETY: a descriptor just made, owned by nothing else.
            Ok(fd) => unsafe { OwnedFd::from_raw_fd(fd) },
            Err(error) => {
                // Out of descriptors, say: not worth spinning on.
                if error.kind() != io::ErrorKind::Interrupted {
                    std::thread::sleep(Duration::from_millis(100));
                }
                continue;
            }
        };
        if !same_user(&client) || CLIENTS.load(Ordering::Relaxed) >= MAX_CLIENTS {
            continue;
        }
        let timeout = libc::timeval {
            tv_sec: SEND_TIMEOUT_SECONDS,
            tv_usec: 0,
        };
        // SAFETY: a live socket and a whole option value.
        unsafe {
            libc::setsockopt(
                client.as_raw_fd(),
                libc::SOL_SOCKET,
                libc::SO_SNDTIMEO,
                (&raw const timeout).cast(),
                size_of_val(&timeout) as libc::socklen_t,
            )
        };
        CLIENTS.fetch_add(1, Ordering::Relaxed);
        let client = Client {
            id: NEXT.fetch_add(1, Ordering::Relaxed),
            socket: client,
            buffer: Arc::default(),
        };
        spawn("control:client", move || {
            let mut client = client;
            client.serve();
            drop(client);
            CLIENTS.fetch_sub(1, Ordering::Relaxed);
        });
    }
}

/// Memory shared with one client. The renderer writes it only between the
/// client's request and its reply, so the client never reads a torn frame.
struct Shared {
    file: OwnedFd,
    address: usize,
    length: usize,
    /// The client has been sent `file`.
    sent: bool,
}

impl Shared {
    fn new(length: usize) -> io::Result<Self> {
        // SAFETY: a new file of this function's, sized before it is mapped,
        // and sealed so that a client cannot cut it short under the renderer.
        unsafe {
            let fd = check(libc::memfd_create(
                c"rosemary-frame".as_ptr(),
                libc::MFD_CLOEXEC | libc::MFD_ALLOW_SEALING,
            ))?;
            let file = OwnedFd::from_raw_fd(fd);
            check(libc::ftruncate(fd, length as libc::off_t))?;
            check(libc::fcntl(
                fd,
                libc::F_ADD_SEALS,
                libc::F_SEAL_SHRINK | libc::F_SEAL_GROW | libc::F_SEAL_SEAL,
            ))?;
            let address = libc::mmap(
                std::ptr::null_mut(),
                length,
                libc::PROT_READ | libc::PROT_WRITE,
                libc::MAP_SHARED,
                fd,
                0,
            );
            if address == libc::MAP_FAILED {
                return Err(io::Error::last_os_error());
            }
            Ok(Self {
                file,
                address: address as usize,
                length,
                sent: false,
            })
        }
    }
}

impl Drop for Shared {
    fn drop(&mut self) {
        // SAFETY: the mapping `new` made.
        unsafe { libc::munmap(self.address as *mut libc::c_void, self.length) };
    }
}

type Buffer = Arc<Mutex<Option<Shared>>>;

fn write_frame(
    buffer: &Buffer,
    length: usize,
    write: &mut dyn FnMut(&mut [u8]),
) -> Result<(), String> {
    let mut shared = buffer.lock().unwrap_or_else(|e| e.into_inner());
    if shared.as_ref().is_none_or(|shared| shared.length != length) {
        *shared = None;
        *shared = Some(Shared::new(length).map_err(|error| format!("no shared memory: {error}"))?);
    }
    let shared = shared.as_ref().expect("made above");
    // SAFETY: a live mapping of `length` bytes. The client may write to it
    // too, which can spoil only the pixels it reads back.
    write(unsafe { std::slice::from_raw_parts_mut(shared.address as *mut u8, length) });
    Ok(())
}

struct Client {
    id: u64,
    socket: OwnedFd,
    buffer: Buffer,
}

/// The overlay text next drawn with its centre in `area`, for `client`.
fn overlay_text(client: u64, [x, y, width, height]: [f32; 4]) -> Result<String, String> {
    let text = overlay::read(client, OVERLAY_TIMEOUT)
        .ok_or("timeout: the program is drawing no overlay text")?;
    let glyphs: Vec<String> = text
        .glyphs
        .iter()
        .filter(|glyph| {
            let (left, top) = (
                glyph.x + glyph.width / 2.0 - x,
                glyph.y + glyph.height / 2.0 - y,
            );
            (0.0..width).contains(&left) && (0.0..height).contains(&top)
        })
        .map(|g| format!("{},{},{},{},{},{}", g.x, g.y, g.width, g.height, g.u, g.v))
        .collect();
    if glyphs.len() > MAX_GLYPHS {
        return Err(format!("more than {MAX_GLYPHS} characters there"));
    }
    Ok(format!("ok time={} glyphs={}", text.time, glyphs.join(";")))
}

/// The camera of the last frame, without its picture.
fn camera() -> Result<String, String> {
    let frame = frames::last().ok_or("no frame has been presented yet")?;
    let camera = frame
        .camera
        .ok_or("no camera was recognized in the last frame")?;
    Ok(format!(
        "ok frame={} time={}{}",
        frame.number,
        frame.time,
        camera_fields(camera)
    ))
}

fn camera_fields(camera: frames::Camera) -> String {
    let vector = |v: [f32; 3]| v.map(|part| part.to_string()).join(",");
    format!(
        " position={} forward={} up={} fov={}",
        vector(camera.position),
        vector(camera.forward),
        vector(camera.up),
        camera.vertical_fov.to_degrees(),
    )
}

struct Reply {
    text: String,
    file: Option<RawFd>,
}

impl From<String> for Reply {
    fn from(text: String) -> Self {
        Self { text, file: None }
    }
}

impl Client {
    fn serve(&mut self) {
        let mut packet = vec![0u8; MAX_PACKET];
        loop {
            // SAFETY: a live socket and a writable buffer.
            let length = unsafe {
                libc::recv(
                    self.socket.as_raw_fd(),
                    packet.as_mut_ptr().cast(),
                    packet.len(),
                    libc::MSG_TRUNC,
                )
            };
            match length {
                0 => return,
                -1 if io::Error::last_os_error().kind() == io::ErrorKind::Interrupted => continue,
                -1 => return,
                _ => {}
            }
            let answer = packet
                .get(..length as usize)
                .ok_or_else(|| format!("a packet is at most {MAX_PACKET} bytes"))
                .and_then(|packet| std::str::from_utf8(packet).map_err(|_| "not UTF-8".to_owned()))
                .and_then(protocol::parse)
                .and_then(|request| self.answer(request));
            // Held over the send, for the descriptor.
            let mut shared = self.buffer.lock().unwrap_or_else(|e| e.into_inner());
            let reply = answer.unwrap_or_else(|reason| format!("error {reason}").into());
            if self.reply(&reply).is_err() {
                return;
            }
            if reply.file.is_some()
                && let Some(shared) = shared.as_mut()
            {
                shared.sent = true;
            }
        }
    }

    fn answer(&mut self, request: Request) -> Result<Reply, String> {
        match request {
            Request::Status => Ok(self.status().into()),
            Request::OverlayHidden(hidden) => {
                overlay::hide(self.id, hidden);
                Ok("ok".to_owned().into())
            }
            Request::Overlay(area) => overlay_text(self.id, area).map(Reply::from),
            Request::Camera => camera().map(Reply::from),
            Request::Bodies => bodies::last()
                .map(|bodies| format!("ok {}", bodies.described()).into())
                .ok_or_else(|| "no frame has been drawn again yet".to_owned()),
            Request::Frame { after, timeout_ms } => self.frame(after, timeout_ms),
            Request::Input(inputs, wait) => self.input(inputs, wait).map(Reply::from),
            Request::Limit(fps) => {
                limit::set(self.id, fps);
                Ok("ok".to_owned().into())
            }
            Request::Clip(path) => {
                clip::set(self.id, path);
                Ok("ok".to_owned().into())
            }
            Request::Release => {
                self.release();
                Ok("ok".to_owned().into())
            }
        }
    }

    fn status(&self) -> String {
        let last = frames::last().unwrap_or_default();
        let place = last.placement;
        let host = sdl3::video::host_window(place.window);
        let known = |state| match state {
            Some(true) => "yes",
            Some(false) => "no",
            None => "unknown",
        };
        let input = match INPUT_OWNER.load(Ordering::Acquire) {
            0 => "free",
            owner if owner == self.id => "mine",
            _ => "other",
        };
        format!(
            "ok version={VERSION} pid={} now={} window={} frame={} time={} width={} height={} \
             window_width={} window_height={} input={input} \
             held={} pointer={} focused={} minimized={} occluded={} limit={} overlay={}",
            std::process::id(),
            crate::now(),
            place.window,
            last.number,
            last.time,
            place.width,
            place.height,
            place.window_pixels.0,
            place.window_pixels.1,
            protocol::held(claim::held()),
            match appkit::screen::pointer_is_captured() {
                true => "locked",
                false => "free",
            },
            known(host.focused),
            known(host.minimized),
            known(host.occluded),
            limit::fps().map_or("off".to_owned(), |fps| fps.to_string()),
            match overlay::hidden() {
                true => "hidden",
                false => "shown",
            },
        )
    }

    fn frame(&mut self, after: Option<u64>, timeout_ms: u64) -> Result<Reply, String> {
        static NEXT: AtomicU64 = AtomicU64::new(1);
        let id = NEXT.fetch_add(1, Ordering::Relaxed);
        let (done, answer) = mpsc::channel();
        let buffer = self.buffer.clone();
        frames::request(frames::Request {
            id,
            after: after.unwrap_or_else(crate::now),
            sink: Arc::new(move |length, write| write_frame(&buffer, length, write)),
            done,
        });
        let result = match answer.recv_timeout(Duration::from_millis(timeout_ms)) {
            Err(RecvTimeoutError::Timeout) if frames::cancel(id) => {
                return Err("timeout: no such frame was presented".to_owned());
            }
            Err(RecvTimeoutError::Timeout) => answer.recv_timeout(COPY_GRACE),
            result => result,
        };
        let frame = match result {
            Ok(frame) => frame?,
            Err(_) => {
                // The copy may still land: not where the client reads next.
                self.buffer = Buffer::default();
                return Err("the frame was not captured".to_owned());
            }
        };
        let shared = self.buffer.lock().unwrap_or_else(|e| e.into_inner());
        let shared = shared.as_ref().ok_or("the frame was not captured")?;
        let Frame {
            number,
            time,
            placement: place,
            camera,
        } = frame;
        let file = (!shared.sent).then(|| shared.file.as_raw_fd());
        Ok(Reply {
            text: format!(
                "ok window={} frame={number} time={time} width={} height={} stride={} format=BGRA \
                 size={} buffer={}{}",
                place.window,
                place.width,
                place.height,
                place.width * 4,
                shared.length,
                match file {
                    Some(_) => "new",
                    None => "same",
                },
                camera.map(camera_fields).unwrap_or_default(),
            ),
            file,
        })
    }

    fn input(&self, inputs: Vec<Input>, wait: bool) -> Result<String, String> {
        if sdl3::desktop::active() {
            return Err("input is not supported on the virtual desktop".to_owned());
        }
        let place = frames::last()
            .ok_or("no frame has been presented yet")?
            .placement;
        match INPUT_OWNER.compare_exchange(0, self.id, Ordering::AcqRel, Ordering::Acquire) {
            Ok(_) => claim::claim(place.window),
            Err(owner) if owner == self.id => {}
            Err(_) => return Err("another client has the input".to_owned()),
        }
        let inputs = inputs
            .into_iter()
            .map(|input| match input {
                Input::MoveTo(x, y) => {
                    let (x, y) = place.point(x, y);
                    Input::MoveTo(x, y)
                }
                other => other,
            })
            .collect();
        let (taken, answer) = mpsc::channel();
        claim::send(inputs, taken);
        if !wait {
            return Ok(format!("ok time={}", crate::now()));
        }
        match answer.recv_timeout(INPUT_TIMEOUT) {
            Ok(()) => Ok(format!("ok time={}", crate::now())),
            Err(_) => Err("timeout: queued, but the program is not reading input".to_owned()),
        }
    }

    fn release(&self) {
        limit::set(self.id, None);
        clip::set(self.id, None);
        overlay::hide(self.id, false);
        if INPUT_OWNER.load(Ordering::Acquire) == self.id {
            // Queued before the next client's claim can be.
            let (taken, answer) = mpsc::channel();
            claim::release(taken);
            INPUT_OWNER.store(0, Ordering::Release);
            // However long it takes, it is queued ahead of anything later.
            let _ = answer.recv_timeout(INPUT_TIMEOUT);
        }
    }

    fn reply(&self, reply: &Reply) -> io::Result<()> {
        // Aligned as a `cmsghdr` must be, and room for one descriptor.
        let mut control = [0u64; 8];
        let mut part = libc::iovec {
            iov_base: reply.text.as_ptr().cast_mut().cast(),
            iov_len: reply.text.len(),
        };
        // SAFETY: the message points at locals that outlive the call, and its
        // one control header is written inside `control`.
        unsafe {
            let mut message: libc::msghdr = std::mem::zeroed();
            message.msg_iov = &mut part;
            message.msg_iovlen = 1;
            if let Some(file) = reply.file {
                let size = size_of::<RawFd>() as libc::c_uint;
                message.msg_control = control.as_mut_ptr().cast();
                message.msg_controllen = libc::CMSG_SPACE(size) as _;
                let header = libc::CMSG_FIRSTHDR(&message);
                (*header).cmsg_level = libc::SOL_SOCKET;
                (*header).cmsg_type = libc::SCM_RIGHTS;
                (*header).cmsg_len = libc::CMSG_LEN(size) as _;
                libc::CMSG_DATA(header)
                    .cast::<RawFd>()
                    .write_unaligned(file);
            }
            match libc::sendmsg(self.socket.as_raw_fd(), &message, libc::MSG_NOSIGNAL) {
                -1 => Err(io::Error::last_os_error()),
                _ => Ok(()),
            }
        }
    }
}

impl Drop for Client {
    fn drop(&mut self) {
        self.release();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::os::unix::fs::PermissionsExt;

    fn scratch(name: &str) -> PathBuf {
        std::env::temp_dir().join(format!("rosemary-control-{name}-{}", std::process::id()))
    }

    #[test]
    fn the_socket_is_the_users_alone_and_replaces_a_dead_one() {
        let path = scratch("mode");
        let first = listen(&path).expect("listening");
        let mode = std::fs::metadata(&path).unwrap().permissions().mode();
        assert_eq!(mode & 0o777, 0o600);
        assert!(listen(&path).is_err(), "one is live there");
        drop(first);
        drop(listen(&path).expect("the dead socket is replaced"));
        std::fs::remove_file(&path).unwrap();
    }

    #[test]
    fn a_file_that_is_not_a_socket_is_left_alone() {
        let path = scratch("file");
        std::fs::write(&path, "kept").unwrap();
        assert!(listen(&path).is_err());
        assert_eq!(std::fs::read_to_string(&path).unwrap(), "kept");
        std::fs::remove_file(&path).unwrap();
    }

    #[test]
    fn a_client_cannot_shrink_the_shared_frame() {
        let shared = Shared::new(4096).expect("shared memory");
        // SAFETY: a live descriptor.
        assert_eq!(unsafe { libc::ftruncate(shared.file.as_raw_fd(), 0) }, -1);
    }
}
