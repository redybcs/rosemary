//! How fast things go by the program itself, where a build can tell: this one cannot, and
//! [`crate::redraw`] goes by where they were.

/// How something goes, a second.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Going {
    pub(crate) at: [f32; 3],
    pub(crate) speed: [f32; 3],
    pub(crate) turn: f32,
    /// The same for all that are joined into one body.
    pub(crate) body: u64,
    /// A server says where it is, and it is moved between those places, not by its speed.
    pub(crate) sent: bool,
}

pub(crate) fn going() -> Vec<Going> {
    Vec::new()
}
