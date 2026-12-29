//! Questions about the filesystem a path is on.

use libc::os::fd::RawFd;
use libc::os::ffi::OsStrExt;
use std::ffi::{CStr, CString};
use std::io;
use std::path::{Path, PathBuf};

use crate::sys;

/// Reserves blocks for `length` bytes of `fd` from `offset`, leaving the file's
/// size alone. A host or filesystem that cannot answers
/// [`Unsupported`](io::ErrorKind::Unsupported).
pub fn reserve(fd: RawFd, offset: libc::off_t, length: libc::off_t) -> io::Result<()> {
    sys::reserve(fd, offset, length)
}

/// Make `dest`, which must not exist, a copy of the regular file `source` that
/// shares its blocks until either is written. Nothing is left at `dest` where
/// the host or filesystem cannot; the mode of a copy is the host's choice.
pub fn reflink(source: &Path, dest: &Path) -> io::Result<()> {
    sys::reflink(source, dest)
}

/// Where an absolute path can start.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Root {
    /// What tells it from the host's others; empty for a host that has one.
    pub name: String,
    pub path: PathBuf,
}

/// `/`, or each drive of a host that has those.
pub fn roots() -> Vec<Root> {
    sys::roots()
}

/// Whether the filesystem holding `directory` looks names up without regard
/// to case, so that a lookup that failed by its exact name cannot succeed by
/// another spelling. `false` where the host cannot say.
pub fn folds_case(directory: &CStr) -> bool {
    sys::folds_case(directory)
}

/// Rename `from` to `to`, failing with `AlreadyExists` when anything, a
/// dangling symlink included, already has that name.
pub fn rename_exclusive(from: &Path, to: &Path) -> io::Result<()> {
    let host = |path: &Path| CString::new(path.as_os_str().as_bytes());
    match sys::rename_exclusive(&host(from)?, &host(to)?) {
        // A filesystem without the operation calls its flag invalid.
        Err(cause)
            if cause.kind() == io::ErrorKind::Unsupported
                || [libc::ENOSYS, libc::EINVAL, libc::ENOTSUP, libc::EOPNOTSUPP]
                    .contains(&cause.raw_os_error().unwrap_or(0)) =>
        {
            rename_over_placeholder(from, to)
        }
        // The kernel compares the filesystems before it looks at the name.
        Err(cause)
            if cause.kind() == io::ErrorKind::CrossesDevices
                && std::fs::symlink_metadata(to).is_ok() =>
        {
            Err(io::Error::from_raw_os_error(libc::EEXIST))
        }
        result => result,
    }
}

/// [`rename_exclusive`] for want of a system call: an empty entry claims the
/// name, which only one caller can create, and the rename replaces it.
fn rename_over_placeholder(from: &Path, to: &Path) -> io::Result<()> {
    // A directory may only replace a directory, and a file a file.
    let is_directory = std::fs::symlink_metadata(from)?.is_dir();
    match is_directory {
        true => std::fs::create_dir(to)?,
        false => drop(std::fs::File::create_new(to)?),
    }
    std::fs::rename(from, to).inspect_err(|_| {
        let _ = match is_directory {
            true => std::fs::remove_dir(to),
            false => std::fs::remove_file(to),
        };
    })
}

/// `path` made absolute with its symlinks followed, also where a sandbox lets
/// this process look at the file but not read the directories above it, which a
/// relative path is otherwise resolved through.
pub fn resolve(path: &Path) -> io::Result<PathBuf> {
    match libc::os::fs::canonicalize(path) {
        Err(error) if error.kind() == io::ErrorKind::PermissionDenied => {
            sys::full_path(path).map_err(|_| error)
        }
        resolved => resolved,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn an_exclusive_rename_moves_only_to_a_free_name() {
        let root = std::env::temp_dir().join(format!("starnix-rename-{}", std::process::id()));
        type Rename = fn(&Path, &Path) -> io::Result<()>;
        for rename in [rename_exclusive as Rename, rename_over_placeholder] {
            let _ = std::fs::remove_dir_all(&root);
            std::fs::create_dir_all(root.join("directory/inner")).unwrap();
            std::fs::write(root.join("file"), b"file").unwrap();
            std::fs::write(root.join("taken"), b"taken").unwrap();
            std::os::unix::fs::symlink("nowhere", root.join("dangling")).unwrap();
            let kind = |from: &str, to: &str| {
                rename(&root.join(from), &root.join(to))
                    .err()
                    .map(|e| e.kind())
            };
            let exists = Some(io::ErrorKind::AlreadyExists);
            assert_eq!(kind("file", "taken"), exists);
            assert_eq!(kind("file", "dangling"), exists);
            assert_eq!(kind("file", "file"), exists);
            assert_eq!(kind("directory", "taken"), exists);
            assert_eq!(std::fs::read(root.join("taken")).unwrap(), b"taken");
            assert!(root.join("dangling").is_symlink());

            assert_eq!(kind("missing", "new"), Some(io::ErrorKind::NotFound));
            assert!(kind("directory", "directory/inner/new").is_some());
            assert!(!root.join("new").exists());
            assert!(!root.join("directory/inner/new").exists());

            assert_eq!(kind("file", "new"), None);
            assert_eq!(std::fs::read(root.join("new")).unwrap(), b"file");
            assert_eq!(kind("directory", "moved"), None);
            assert!(root.join("moved/inner").is_dir());
            assert!(!root.join("file").exists() && !root.join("directory").exists());
        }
        std::fs::remove_dir_all(&root).unwrap();
    }

    #[test]
    fn a_missing_directory_does_not_fold_case() {
        assert!(!folds_case(c"/nonexistent/starnix-fs-test"));
    }
}
