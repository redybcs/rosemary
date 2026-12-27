use std::cell::Cell;
use std::ffi::c_void;
use std::sync::{Arc, Condvar, Mutex, MutexGuard};

/// `kAudioFormatLinearPCM`.
const FORMAT_LINEAR_PCM: u32 = u32::from_be_bytes(*b"lpcm");

/// `AudioFormatFlags`, the four an output stream can carry.
pub(crate) mod flags {
    pub const IS_FLOAT: u32 = 1 << 0;
    pub const IS_BIG_ENDIAN: u32 = 1 << 1;
    pub const IS_SIGNED_INTEGER: u32 = 1 << 2;
    pub const IS_PACKED: u32 = 1 << 3;
    pub const IS_NON_INTERLEAVED: u32 = 1 << 5;
}

/// `AudioStreamBasicDescription`. Forty bytes, and the layout is ABI.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Format {
    pub sample_rate: f64,
    pub format_id: u32,
    pub format_flags: u32,
    pub bytes_per_packet: u32,
    pub frames_per_packet: u32,
    pub bytes_per_frame: u32,
    pub channels_per_frame: u32,
    pub bits_per_channel: u32,
    pub reserved: u32,
}

const _: () = assert!(size_of::<Format>() == 40);

/// What a unit reports before a guest sets anything: `AudioUnit`'s canonical
/// format, which is what every unit's scopes start at on Apple's.
///
/// Canonical means **non-interleaved** 32-bit float - one buffer per channel,
/// and so `mBytesPerFrame` and `mBytesPerPacket` of four, counting one channel.
/// That is not cosmetic. A program builds its own descriptions by reading a
/// unit's and editing it, and then does its arithmetic in the units the answer
/// implied: a packet is four bytes because a packet is one channel's sample.
/// Answering with an interleaved eight-byte description has such a program
/// asking a converter for twice the packets its buffer holds, and writing the
/// short fills over each other - which plays as the audio it wrote, torn into
/// halving pieces.
impl Default for Format {
    fn default() -> Self {
        Format {
            sample_rate: 44100.0,
            format_id: FORMAT_LINEAR_PCM,
            format_flags: flags::IS_FLOAT | flags::IS_PACKED | flags::IS_NON_INTERLEAVED,
            bytes_per_packet: 4,
            frames_per_packet: 1,
            bytes_per_frame: 4,
            channels_per_frame: 2,
            bits_per_channel: 32,
            reserved: 0,
        }
    }
}

impl Format {
    /// Whether the callback fills one buffer per channel rather than one
    /// interleaved buffer, which changes what `render` has to build.
    pub fn non_interleaved(&self) -> bool {
        self.format_flags & flags::IS_NON_INTERLEAVED != 0
    }

    /// Whether the samples are native-endian 32-bit floats, which is the one
    /// layout [`crate::render`] can mix without converting.
    pub fn is_float32(&self) -> bool {
        self.format_id == FORMAT_LINEAR_PCM
            && self.format_flags & flags::IS_FLOAT != 0
            && self.format_flags & flags::IS_BIG_ENDIAN == 0
            && self.bits_per_channel == 32
    }

    /// Bytes in one frame of the buffer the callback fills.
    ///
    /// For a non-interleaved format `mBytesPerFrame` counts *one* channel, which
    /// is the header's rule and not a quirk of this runtime.
    pub fn bytes_per_frame(&self) -> usize {
        self.bytes_per_frame as usize
    }
}

/// The SDL spec a format asks for, or `None` for one SDL cannot name.
///
/// Refused rather than approximated. A format this converted silently - a
/// big-endian stream, or 24-bit samples - would play as noise, and the guest
/// checked the return value of `AudioUnitSetProperty` precisely so that it
/// would not have to.
pub fn sdl_spec(format: &Format) -> Option<sdl3::AudioSpec> {
    if format.format_id != FORMAT_LINEAR_PCM {
        return None;
    }
    if format.format_flags & flags::IS_BIG_ENDIAN != 0 {
        return None;
    }
    if format.sample_rate <= 0.0 || format.channels_per_frame == 0 {
        return None;
    }
    let sdl_format = match (
        format.format_flags & flags::IS_FLOAT != 0,
        format.bits_per_channel,
    ) {
        (true, 32) => sdl3::audio::format::F32,
        (false, 16) if format.format_flags & flags::IS_SIGNED_INTEGER != 0 => {
            sdl3::audio::format::S16
        }
        _ => return None,
    };
    Some(sdl3::AudioSpec {
        format: sdl_format,
        channels: format.channels_per_frame as i32,
        freq: format.sample_rate as i32,
    })
}

/// An SDL stream attached to a device, destroyed with its last owner.
///
/// Shared, so a call into SDL can own the stream it was handed instead of
/// holding a lock the audio thread takes with SDL's own already held. The last
/// owner must not let go under such a lock either: destroying waits for SDL's.
pub struct Stream(sdl3::AudioStream);

// SAFETY: SDL locks a stream for every call made on it.
unsafe impl Send for Stream {}
// SAFETY: as above.
unsafe impl Sync for Stream {}

/// Streams let go inside one of SDL's callbacks. SDL is still using them there,
/// so a thread of this crate's own destroys them.
struct Reaper {
    started: bool,
    live: usize,
    retired: Vec<Stream>,
}

static REAPER: Mutex<Reaper> = Mutex::new(Reaper {
    started: false,
    live: 0,
    retired: Vec::new(),
});
static RETIRED: Condvar = Condvar::new();

fn reaper() -> MutexGuard<'static, Reaper> {
    REAPER.lock().unwrap_or_else(|e| e.into_inner())
}

thread_local! {
    static IN_CALLBACK: Cell<bool> = const { Cell::new(false) };
}

/// Marks this thread as inside SDL's callback until it is dropped.
pub struct InCallback(bool);

pub fn in_callback() -> InCallback {
    InCallback(IN_CALLBACK.replace(true))
}

impl Drop for InCallback {
    fn drop(&mut self) {
        IN_CALLBACK.set(self.0);
    }
}

impl Stream {
    /// # Safety
    ///
    /// `stream` must be SDL's, with no other owner.
    pub unsafe fn new(stream: sdl3::AudioStream) -> Arc<Stream> {
        let mut reaper = reaper();
        reaper.live += 1;
        // Room for every live stream, so retiring one does not allocate on the
        // audio thread.
        let live = reaper.live;
        reaper.retired.reserve(live);
        if !reaper.started {
            reaper.started = std::thread::Builder::new()
                .name("audio-reaper".into())
                .spawn(reap)
                .is_ok();
        }
        Arc::new(Stream(stream))
    }

    pub fn raw(&self) -> sdl3::AudioStream {
        self.0
    }
}

impl Drop for Stream {
    fn drop(&mut self) {
        if IN_CALLBACK.get() {
            reaper().retired.push(Stream(self.0));
            RETIRED.notify_one();
            return;
        }
        // SAFETY: the last owner, and not inside SDL's callback.
        unsafe { sdl3::audio::destroy(self.0) };
        reaper().live -= 1;
    }
}

fn reap() {
    let mut reaper = reaper();
    loop {
        match reaper.retired.pop() {
            Some(stream) => {
                drop(reaper);
                drop(stream);
                reaper = self::reaper();
            }
            None => reaper = RETIRED.wait(reaper).unwrap_or_else(|e| e.into_inner()),
        }
    }
}

/// Whether `ours` is the stream SDL is calling back for. A callback can outlast
/// its stream's stop, and by then another may have been opened.
pub(crate) fn is_current(ours: &Option<Arc<Stream>>, called: sdl3::AudioStream) -> bool {
    ours.as_ref().is_some_and(|stream| stream.raw() == called)
}

#[cfg(test)]
pub(crate) fn live() -> usize {
    reaper().live
}

/// Open the device for an output unit, paused.
///
/// `handle` is the unit's own, and is what SDL hands back to the callback - so
/// one callback serves every unit and none of them has to outlive the table.
/// The unit's lock must not be held: SDL takes its device lock to open, and
/// holds that lock while [`crate::render::feed`] takes the unit's.
pub fn open(spec: sdl3::AudioSpec, handle: *mut c_void) -> Option<Arc<Stream>> {
    // SAFETY: `crate::render::feed` has the callback's prototype, and `handle`
    // is a key into a table that outlives the process rather than a borrow.
    let stream = unsafe { sdl3::audio::open_playback(spec, Some(crate::render::feed), handle) }?;
    // SAFETY: just opened, and handed to nobody else.
    Some(unsafe { Stream::new(stream) })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The canonical format is the one Apple's units report, and a program
    /// reads it to size its own buffers: one buffer per channel, four bytes to
    /// a frame of it.
    #[test]
    fn the_default_is_the_audio_unit_canonical_format() {
        let canonical = Format::default();
        assert!(canonical.is_float32());
        assert!(canonical.non_interleaved());
        assert_eq!(canonical.bytes_per_frame, 4);
        assert_eq!(canonical.bytes_per_packet, 4);
        assert_eq!(canonical.frames_per_packet, 1);
        assert_eq!(canonical.channels_per_frame, 2);
    }

    #[test]
    fn the_canonical_formats_map_and_the_rest_are_refused() {
        let canonical = Format::default();
        assert_eq!(
            sdl_spec(&canonical),
            Some(sdl3::AudioSpec {
                format: sdl3::audio::format::F32,
                channels: 2,
                freq: 44100,
            })
        );

        let s16 = Format {
            format_flags: flags::IS_SIGNED_INTEGER,
            bits_per_channel: 16,
            bytes_per_frame: 4,
            bytes_per_packet: 4,
            ..canonical
        };
        assert_eq!(
            sdl_spec(&s16).map(|s| s.format),
            Some(sdl3::audio::format::S16)
        );

        // Each of these plays as noise if it is converted rather than refused.
        for bad in [
            Format {
                format_flags: flags::IS_FLOAT | flags::IS_BIG_ENDIAN,
                ..canonical
            },
            Format {
                bits_per_channel: 24,
                format_flags: flags::IS_SIGNED_INTEGER,
                ..canonical
            },
            Format {
                format_id: u32::from_be_bytes(*b"aac "),
                ..canonical
            },
            Format {
                sample_rate: 0.0,
                ..canonical
            },
            Format {
                channels_per_frame: 0,
                ..canonical
            },
        ] {
            assert_eq!(sdl_spec(&bad), None, "{bad:?}");
        }
    }
}
