//! A file that every picture shown is written to while a client asks for it.

use std::path::PathBuf;
use std::sync::Mutex;

/// Who asked last, and for which file.
static CLIP: Mutex<Option<(u64, PathBuf)>> = Mutex::new(None);

/// Write to `path` for `client`, or stop if it is the one that asked.
pub(crate) fn set(client: u64, path: Option<PathBuf>) {
    let mut clip = CLIP.lock().unwrap_or_else(|e| e.into_inner());
    match path {
        Some(path) => *clip = Some((client, path)),
        None => drop(clip.take_if(|(owner, _)| *owner == client)),
    }
}

/// The file to write to by now.
pub fn path() -> Option<PathBuf> {
    let clip = CLIP.lock().unwrap_or_else(|e| e.into_inner());
    clip.as_ref().map(|(_, path)| path.clone())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_clip_ends_with_the_client_that_asked_for_it() {
        set(1, Some("/a".into()));
        set(2, Some("/b".into()));
        set(1, None);
        assert_eq!(path(), Some("/b".into()));
        set(2, None);
        assert_eq!(path(), None);
    }
}
