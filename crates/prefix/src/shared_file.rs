//! A small file several processes keep state in, each with its own copy of the
//! contents in memory.

use std::fs::{File, Metadata, OpenOptions};
use std::io::{self, ErrorKind, Write};
use std::os::unix::fs::{MetadataExt, OpenOptionsExt};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant, SystemTime};

/// How often the file is looked at again for a change another process made.
const RECHECK: Duration = Duration::from_millis(250);

/// The files hold passwords and session cookies.
const PRIVATE_MODE: u32 = 0o600;

#[derive(Clone, Copy, PartialEq, Eq)]
struct Stamp {
    inode: u64,
    modified: SystemTime,
    length: u64,
}

impl Stamp {
    fn of(metadata: &Metadata) -> Option<Stamp> {
        Some(Stamp {
            inode: metadata.ino(),
            modified: metadata.modified().ok()?,
            length: metadata.len(),
        })
    }

    fn at(path: &Path) -> Option<Stamp> {
        Stamp::of(&std::fs::metadata(path).ok()?)
    }
}

/// What a change passed to [`SharedFile::update`] asks for.
pub enum Edit {
    Keep,
    Write,
    Remove,
}

type Change<T> = Box<dyn Fn(&mut T) + Send>;

pub struct SharedFile<T> {
    pub contents: T,
    /// Whether `contents` is what the file held when it was last looked at.
    pub current: bool,
    /// What [`SharedFile::keep`] was given, in order, with what each is a
    /// change to.
    unsaved: Vec<(Option<String>, Change<T>)>,
    stamp: Option<Stamp>,
    checked: Option<Instant>,
    parse: fn(&[u8]) -> Option<T>,
    write: fn(&T) -> Vec<u8>,
    settings: bool,
}

impl<T: Default> SharedFile<T> {
    /// `parse` answers `None` for bytes it cannot read in full, which are then
    /// never written over. `settings` are no secret, so the file keeps the mode
    /// it has, and are saved from a program's main thread, which does not wait
    /// for the disk.
    pub const fn new(
        empty: T,
        parse: fn(&[u8]) -> Option<T>,
        write: fn(&T) -> Vec<u8>,
        settings: bool,
    ) -> SharedFile<T> {
        SharedFile {
            contents: empty,
            current: false,
            unsaved: Vec::new(),
            stamp: None,
            checked: None,
            parse,
            write,
            settings,
        }
    }

    /// Pick up a change another process made, looking no more often than
    /// [`RECHECK`] unless `force`d. A file that cannot be read leaves
    /// `contents` as it was.
    pub fn refresh(&mut self, path: &Path, force: bool) {
        if !force && self.checked.is_some_and(|at| at.elapsed() < RECHECK) {
            return;
        }
        let first = self.checked.replace(Instant::now()).is_none();
        // Taken before the read, so a write in between is seen next time.
        let stamp = Stamp::at(path);
        if !first && stamp == self.stamp {
            return;
        }
        match self.load(path) {
            Ok(mut contents) => {
                self.apply_unsaved(&mut contents);
                self.contents = contents;
                self.current = self.unsaved.is_empty();
                self.stamp = stamp;
            }
            Err(_) => self.current = false,
        }
    }

    /// Apply the kept changes and then `change` to what the file holds now and
    /// save the result, with no other process able to save in between. On an
    /// error neither the file nor `contents` has changed.
    pub fn update(&mut self, path: &Path, change: impl FnOnce(&mut T) -> Edit) -> io::Result<()> {
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent)?;
        }
        let _lock = lock(path)?;
        let stamp = Stamp::at(path);
        let mut contents = self.load(path)?;
        self.apply_unsaved(&mut contents);
        self.stamp = match change(&mut contents) {
            Edit::Keep if self.unsaved.is_empty() => stamp,
            Edit::Keep | Edit::Write => self.save(path, &(self.write)(&contents))?,
            Edit::Remove => match std::fs::remove_file(path) {
                Err(e) if e.kind() != ErrorKind::NotFound => return Err(e),
                _ => None,
            },
        };
        self.contents = contents;
        self.current = true;
        self.unsaved.clear();
        self.checked = Some(Instant::now());
        Ok(())
    }

    /// Make a change that [`SharedFile::update`] could not save in `contents`
    /// alone, to be saved by the next one that can. It replaces an earlier one
    /// to the same `part`; `None` is a change to everything.
    pub fn keep(&mut self, part: Option<String>, change: impl Fn(&mut T) + Send + 'static) {
        change(&mut self.contents);
        self.current = false;
        self.unsaved
            .retain(|(other, _)| part.is_some() && *other != part);
        self.unsaved.push((part, Box::new(change)));
    }

    fn apply_unsaved(&self, contents: &mut T) {
        for (_, change) in &self.unsaved {
            change(contents);
        }
    }

    fn load(&self, path: &Path) -> io::Result<T> {
        match std::fs::read(path) {
            // What a power cut can leave, with nothing in it to lose.
            Ok(bytes) if bytes.is_empty() => Ok(T::default()),
            Ok(bytes) => (self.parse)(&bytes).ok_or_else(|| {
                io::Error::new(
                    ErrorKind::InvalidData,
                    format!("{} is damaged and was left alone", path.display()),
                )
            }),
            Err(e) if e.kind() == ErrorKind::NotFound => Ok(T::default()),
            Err(e) => Err(e),
        }
    }

    /// Through a temporary file and a rename, so a reader or a crash never
    /// meets half a file. The caller holds the lock.
    fn save(&self, path: &Path, bytes: &[u8]) -> io::Result<Option<Stamp>> {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let temporary = beside(
            path,
            &format!(
                ".{}.{}.tmp",
                std::process::id(),
                NEXT.fetch_add(1, Ordering::Relaxed)
            ),
        );
        // Under the lock, one already there is a crashed process's.
        let _ = std::fs::remove_file(&temporary);
        let mut file = OpenOptions::new()
            .write(true)
            .create_new(true)
            .mode(PRIVATE_MODE)
            .open(&temporary)?;
        let written = (|| {
            file.write_all(bytes)?;
            if !self.settings {
                file.sync_all()?;
            } else if let Ok(old) = std::fs::metadata(path) {
                file.set_permissions(old.permissions())?;
            }
            let stamp = Stamp::of(&file.metadata()?);
            std::fs::rename(&temporary, path)?;
            Ok(stamp)
        })();
        if written.is_err() {
            let _ = std::fs::remove_file(&temporary);
        }
        written
    }
}

/// The exclusive lock on `path`, held until the file is dropped. On a file
/// beside it, because a rename replaces `path` itself.
fn lock(path: &Path) -> io::Result<File> {
    let file = OpenOptions::new()
        .create(true)
        .truncate(false)
        .write(true)
        .mode(PRIVATE_MODE)
        .open(beside(path, ".lock"))?;
    while let Err(e) = file.lock() {
        if e.kind() != ErrorKind::Interrupted {
            return Err(e);
        }
    }
    Ok(file)
}

fn beside(path: &Path, suffix: &str) -> PathBuf {
    let mut name = path.as_os_str().to_owned();
    name.push(suffix);
    name.into()
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::os::unix::fs::PermissionsExt;

    fn scratch(name: &str) -> PathBuf {
        let directory =
            std::env::temp_dir().join(format!("rosemary-shared-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&directory);
        std::fs::create_dir_all(&directory).unwrap();
        directory
    }

    fn store(settings: bool) -> SharedFile<String> {
        SharedFile::new(
            String::new(),
            |bytes| String::from_utf8(bytes.to_vec()).ok(),
            |text| text.clone().into_bytes(),
            settings,
        )
    }

    fn append(store: &mut SharedFile<String>, path: &Path, text: &str) -> io::Result<()> {
        store.update(path, |contents| {
            contents.push_str(text);
            Edit::Write
        })
    }

    #[test]
    fn a_save_waits_for_the_one_before_it() {
        let directory = scratch("lock");
        let path = directory.join("file");
        let held = lock(&path).unwrap();
        let (sender, receiver) = std::sync::mpsc::channel();
        let writer = std::thread::spawn({
            let path = path.clone();
            move || {
                append(&mut store(false), &path, "b").unwrap();
                sender.send(()).unwrap();
            }
        });
        assert!(receiver.recv_timeout(Duration::from_millis(100)).is_err());
        std::fs::write(&path, "a").unwrap();
        drop(held);
        writer.join().unwrap();
        assert_eq!(std::fs::read_to_string(&path).unwrap(), "ab");
        std::fs::remove_dir_all(directory).unwrap();
    }

    #[test]
    fn a_failed_save_leaves_the_old_file_and_no_other() {
        let directory = scratch("failed");
        let path = directory.join("file");
        std::fs::create_dir(&path).unwrap();
        let store = store(false);
        // A directory cannot be renamed over.
        assert!(store.save(&path, b"new").is_err());
        assert_eq!(std::fs::read_dir(&directory).unwrap().count(), 1);
        std::fs::remove_dir_all(directory).unwrap();
    }

    #[test]
    fn a_kept_change_is_saved_by_the_next_save_that_works() {
        let directory = scratch("kept");
        let path = directory.join("file");
        let mut store = store(false);
        append(&mut store, &path, "a").unwrap();
        // A directory cannot be opened for writing.
        let lock = beside(&path, ".lock");
        std::fs::remove_file(&lock).unwrap();
        std::fs::create_dir(&lock).unwrap();
        for (part, text) in [("one", "b"), ("two", "c"), ("one", "d")] {
            assert!(append(&mut store, &path, text).is_err());
            store.keep(Some(part.to_string()), move |contents| {
                contents.push_str(text)
            });
        }
        assert_eq!(store.contents, "abcd");
        // Another process's save does not undo them either.
        std::fs::write(&path, "other").unwrap();
        store.refresh(&path, true);
        assert_eq!(store.contents, "othercd");
        assert!(!store.current);
        std::fs::remove_dir(&lock).unwrap();
        append(&mut store, &path, "e").unwrap();
        append(&mut store, &path, "f").unwrap();
        assert_eq!(std::fs::read_to_string(&path).unwrap(), "othercdef");
        std::fs::remove_dir_all(directory).unwrap();
    }

    #[test]
    fn an_empty_file_can_be_saved_over() {
        let directory = scratch("empty");
        let path = directory.join("file");
        std::fs::write(&path, "").unwrap();
        let mut store = store(true);
        store.parse = |_| None;
        append(&mut store, &path, "a").unwrap();
        assert_eq!(std::fs::read_to_string(&path).unwrap(), "a");
        std::fs::remove_dir_all(directory).unwrap();
    }

    #[test]
    fn a_saved_file_is_private_unless_its_mode_is_kept() {
        let directory = scratch("mode");
        for (keep_mode, expected) in [(false, 0o600), (true, 0o640)] {
            let path = directory.join(format!("{keep_mode}"));
            let mode = || std::fs::metadata(&path).unwrap().permissions().mode() & 0o777;
            append(&mut store(keep_mode), &path, "a").unwrap();
            assert_eq!(mode(), 0o600);
            std::fs::set_permissions(&path, PermissionsExt::from_mode(0o640)).unwrap();
            append(&mut store(keep_mode), &path, "b").unwrap();
            assert_eq!(mode(), expected);
        }
        std::fs::remove_dir_all(directory).unwrap();
    }
}
