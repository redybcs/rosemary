//! Frame rate limits clients have set. The slowest applies.

use std::sync::Mutex;
use std::time::Duration;

/// Below this the program's event loop, which may draw on the same thread,
/// would take its input too late.
pub const SLOWEST: u32 = 10;
pub const FASTEST: u32 = 1000;

/// Each limiting client, and its frames a second.
static LIMITS: Mutex<Vec<(u64, u32)>> = Mutex::new(Vec::new());

/// Limit the program for `client`, or stop.
pub(crate) fn set(client: u64, fps: Option<u32>) {
    let mut limits = LIMITS.lock().unwrap_or_else(|e| e.into_inner());
    limits.retain(|(owner, _)| *owner != client);
    limits.extend(fps.map(|fps| (client, fps)));
}

pub(crate) fn fps() -> Option<u32> {
    let limits = LIMITS.lock().unwrap_or_else(|e| e.into_inner());
    limits.iter().map(|(_, fps)| *fps).min()
}

/// The least time between frames a client asks for.
pub fn interval() -> Option<Duration> {
    fps().map(|fps| Duration::from_secs(1) / fps)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_slowest_limit_applies_until_its_client_goes() {
        assert_eq!(interval(), None);
        set(1, Some(60));
        set(2, Some(30));
        assert_eq!(fps(), Some(30));
        set(2, None);
        assert_eq!(interval(), Some(Duration::from_secs(1) / 60));
        set(1, Some(120));
        assert_eq!(fps(), Some(120));
        set(1, None);
        assert_eq!(fps(), None);
    }
}
