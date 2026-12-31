//! How a program's camera and characters move, as the renderer tells it for each frame it
//! draws again: for finding out why something does not look right.
//!
//! Of others than who the camera follows, only how they move and how well that is drawn:
//! where they are would show who is behind a wall.

use std::sync::Mutex;

/// Who the camera follows.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Followed {
    pub place: [f32; 3],
    /// A second.
    pub speed: [f32; 3],
    /// Radians a second, about the world's up.
    pub turn: f32,
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Other {
    /// The same for as long as it is there.
    pub id: u32,
    pub speed: f32,
    pub turn: f32,
    /// How far from where the program has it by now it was drawn before this frame.
    pub off: f32,
    pub parts: u32,
    /// A server moves it.
    pub sent: bool,
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct Bodies {
    /// `CLOCK_MONOTONIC` nanoseconds.
    pub time: u64,
    /// The program's frame, and milliseconds since the one before.
    pub frame: u64,
    pub every: f32,
    /// The game eases its camera, which does not turn at once by the mouse.
    pub eased: bool,
    /// How far from where the program has the camera it was drawn before this frame: in the
    /// world, and in degrees.
    pub camera_off: f32,
    pub camera_turn_off: f32,
    pub followed: Option<Followed>,
    pub others: Vec<Other>,
}

static LAST: Mutex<Option<Bodies>> = Mutex::new(None);

/// A frame is about to be drawn again and again.
pub fn tell(mut bodies: Bodies) {
    bodies.time = crate::now();
    *LAST.lock().unwrap_or_else(|e| e.into_inner()) = Some(bodies);
}

pub(crate) fn last() -> Option<Bodies> {
    LAST.lock().unwrap_or_else(|e| e.into_inner()).clone()
}

impl Bodies {
    /// As a client is told of it.
    pub(crate) fn described(&self) -> String {
        let vector = |v: [f32; 3]| v.map(|part| part.to_string()).join(",");
        let followed = self.followed.map_or_else(String::new, |f| {
            let (place, speed) = (vector(f.place), vector(f.speed));
            format!(" place={place} speed={speed} turn={}", f.turn)
        });
        let others: Vec<String> = self
            .others
            .iter()
            .map(|o| {
                let sent = u8::from(o.sent);
                format!(
                    "{},{},{},{},{},{sent}",
                    o.id, o.speed, o.turn, o.off, o.parts
                )
            })
            .collect();
        let others = match others.is_empty() {
            true => "none".to_owned(),
            false => others.join(";"),
        };
        format!(
            "time={} frame={} every={} camera={} camera_off={} camera_turn_off={}{followed} others={others}",
            self.time,
            self.frame,
            self.every,
            if self.eased { "eased" } else { "direct" },
            self.camera_off,
            self.camera_turn_off,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn others_are_told_of_without_where_they_are() {
        let other = Other {
            id: 3,
            speed: 16.0,
            turn: 0.5,
            off: 0.25,
            parts: 15,
            sent: true,
        };
        let mut bodies = Bodies {
            time: 7,
            frame: 2,
            every: 16.5,
            followed: Some(Followed {
                place: [1.0, 2.0, 3.0],
                speed: [0.0, -4.0, 0.0],
                turn: 0.0,
            }),
            others: vec![
                other,
                Other {
                    id: 4,
                    sent: false,
                    ..other
                },
            ],
            ..Bodies::default()
        };
        assert_eq!(
            bodies.described(),
            "time=7 frame=2 every=16.5 camera=direct camera_off=0 camera_turn_off=0 \
             place=1,2,3 speed=0,-4,0 turn=0 others=3,16,0.5,0.25,15,1;4,16,0.5,0.25,15,0"
        );
        (bodies.followed, bodies.others) = (None, Vec::new());
        assert!(
            bodies
                .described()
                .ends_with("camera_turn_off=0 others=none")
        );
    }
}
