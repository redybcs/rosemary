//! What a client may ask, and how it spells it: one packet of lines, each a
//! word and its arguments.

use sdl3::claim::Input;
use sdl3::mouse;

use crate::keys;
use crate::limit::{FASTEST, SLOWEST};

/// The most lines of input one packet may hold.
const MAX_INPUTS: usize = 256;

#[derive(Debug, PartialEq)]
pub enum Request {
    Status,
    Camera,
    /// How the camera and characters move, and how well that is drawn.
    Bodies,
    /// Leave such text out of the frame, or stop.
    OverlayHidden(bool),
    /// The text drawn within these frame pixels: x, y, width and height.
    Overlay([f32; 4]),
    Frame {
        /// `None`: the next one from now.
        after: Option<u64>,
        timeout_ms: u64,
    },
    /// Positions are the frame's pixels until [`crate::socket`] maps them. And whether to
    /// answer only once the program has taken it.
    Input(Vec<Input>, bool),
    /// Frames a second, or `None` to stop limiting.
    Limit(Option<u32>),
    /// The file to write every picture shown to, or `None` to stop.
    Clip(Option<std::path::PathBuf>),
    Release,
}

const DEFAULT_TIMEOUT_MS: u64 = 1000;
const MAX_TIMEOUT_MS: u64 = 10_000;

const BUTTONS: [(&str, u8); 5] = [
    ("left", mouse::LEFT),
    ("middle", mouse::MIDDLE),
    ("right", mouse::RIGHT),
    ("x1", mouse::X1),
    ("x2", mouse::X2),
];

/// What is held down, as `w,shift,button:left`, or `none`.
pub fn held((scancodes, buttons): (Vec<u32>, Vec<u8>)) -> String {
    let keys = scancodes.into_iter().map(keys::name);
    let buttons = BUTTONS
        .iter()
        .filter(|(_, button)| buttons.contains(button))
        .map(|(name, _)| format!("button:{name}"));
    let held: Vec<String> = keys.chain(buttons).collect();
    match held.is_empty() {
        true => "none".to_owned(),
        false => held.join(","),
    }
}

pub fn parse(packet: &str) -> Result<Request, String> {
    let lines: Vec<&str> = packet
        .lines()
        .map(str::trim)
        .filter(|line| !line.is_empty())
        .collect();
    let first = lines.first().ok_or("empty request")?;
    let words: Vec<&str> = first.split_whitespace().collect();
    let alone = match words[..] {
        ["status"] => Some(Request::Status),
        ["overlay", "hide"] => Some(Request::OverlayHidden(true)),
        ["overlay", "show"] => Some(Request::OverlayHidden(false)),
        ["overlay", x, y, width, height] => Some(overlay([x, y, width, height])?),
        ["camera"] => Some(Request::Camera),
        ["bodies"] => Some(Request::Bodies),
        ["release"] => Some(Request::Release),
        ["limit", option] => Some(limit(option)?),
        ["clip", "off"] => Some(Request::Clip(None)),
        // It may have spaces in it.
        ["clip", ..] => Some(clip(first["clip".len()..].trim())?),
        ["frame", ref options @ ..] => Some(frame(options)?),
        _ => None,
    };
    let soon = first == &"soon";
    match alone {
        Some(request) if lines.len() == 1 => Ok(request),
        Some(_) => Err(format!("{:?} must be a packet of its own", words[0])),
        None if lines.len() > MAX_INPUTS => {
            Err(format!("more than {MAX_INPUTS} inputs in one packet"))
        }
        None => lines
            .into_iter()
            .skip(usize::from(soon))
            .map(input)
            .collect::<Result<_, _>>()
            .map(|inputs| Request::Input(inputs, !soon)),
    }
}

fn overlay(area: [&str; 4]) -> Result<Request, String> {
    let mut numbers = [0.0; 4];
    for (number, word) in numbers.iter_mut().zip(area) {
        *number = word
            .parse::<f32>()
            .ok()
            .filter(|number| number.is_finite())
            .ok_or_else(|| format!("bad overlay area {word:?}"))?;
    }
    Ok(Request::Overlay(numbers))
}

fn limit(option: &str) -> Result<Request, String> {
    if option == "off" {
        return Ok(Request::Limit(None));
    }
    option
        .strip_prefix("fps=")
        .and_then(|fps| fps.parse().ok())
        .filter(|fps| (SLOWEST..=FASTEST).contains(fps))
        .map(|fps| Request::Limit(Some(fps)))
        .ok_or_else(|| format!("limit takes fps={SLOWEST} to fps={FASTEST}, or off"))
}

fn clip(path: &str) -> Result<Request, String> {
    match path.starts_with('/') {
        true => Ok(Request::Clip(Some(path.into()))),
        false => Err("clip takes a whole path, or off".to_owned()),
    }
}

fn frame(options: &[&str]) -> Result<Request, String> {
    let (mut after, mut timeout_ms) = (None, DEFAULT_TIMEOUT_MS);
    for option in options {
        let bad = || format!("bad frame option {option:?}");
        let (name, value) = option.split_once('=').ok_or_else(bad)?;
        let value = value.parse::<u64>().map_err(|_| bad())?;
        match name {
            "after" => after = Some(value),
            "timeout" => timeout_ms = value.min(MAX_TIMEOUT_MS),
            _ => return Err(bad()),
        }
    }
    Ok(Request::Frame { after, timeout_ms })
}

fn input(line: &str) -> Result<Input, String> {
    let bad = || format!("bad request {line:?}");
    let number = |word: &str| {
        word.parse::<f32>()
            .ok()
            .filter(|value| value.is_finite())
            .ok_or_else(bad)
    };
    let down = |word: &str| match word {
        "down" => Ok(true),
        "up" => Ok(false),
        _ => Err(bad()),
    };
    let words: Vec<&str> = line.split_whitespace().collect();
    Ok(match words[..] {
        ["key", state, name] => {
            let key = keys::named(name).ok_or_else(|| format!("no key is named {name:?}"))?;
            Input::Key {
                scancode: key.scancode,
                key: key.keycode,
                types: key.types,
                down: down(state)?,
            }
        }
        ["button", state, name] => Input::Button {
            button: BUTTONS
                .iter()
                .find(|(known, _)| *known == name)
                .ok_or_else(|| format!("no button is named {name:?}"))?
                .1,
            down: down(state)?,
        },
        ["move", x, y] => Input::MoveTo(number(x)?, number(y)?),
        ["motion", dx, dy] => Input::MoveBy(number(dx)?, number(dy)?),
        ["scroll", dx, dy] => Input::Scroll(number(dx)?, number(dy)?),
        _ => return Err(bad()),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_packet_of_inputs_keeps_their_order() {
        assert_eq!(
            parse("move 10 20.5\nbutton down left\nbutton up left\n"),
            Ok(Request::Input(
                vec![
                    Input::MoveTo(10.0, 20.5),
                    Input::Button {
                        button: mouse::LEFT,
                        down: true
                    },
                    Input::Button {
                        button: mouse::LEFT,
                        down: false
                    },
                ],
                true
            ))
        );
    }

    #[test]
    fn frame_options_have_defaults_and_a_longest_wait() {
        assert_eq!(
            parse("frame"),
            Ok(Request::Frame {
                after: None,
                timeout_ms: DEFAULT_TIMEOUT_MS
            })
        );
        assert_eq!(
            parse("frame after=5 timeout=99999999"),
            Ok(Request::Frame {
                after: Some(5),
                timeout_ms: MAX_TIMEOUT_MS
            })
        );
    }

    #[test]
    fn one_bad_line_refuses_the_whole_packet() {
        for packet in [
            "",
            "teleport 1 2",
            "key down w\nkey sideways w",
            "key down nosuch",
            "move nan 3",
            "status\nkey down w",
            "key down w\nstatus",
            "frame after=-1",
        ] {
            assert!(parse(packet).is_err(), "{packet:?}");
        }
    }

    #[test]
    fn overlay_text_is_hidden_shown_or_read_by_area() {
        assert!(matches!(
            parse("overlay hide"),
            Ok(Request::OverlayHidden(true))
        ));
        assert!(matches!(
            parse("overlay show"),
            Ok(Request::OverlayHidden(false))
        ));
        assert!(matches!(
            parse("overlay 1 2 30 4.5"),
            Ok(Request::Overlay([1.0, 2.0, 30.0, 4.5]))
        ));
        assert!(parse("overlay 1 2 3").is_err());
        assert!(parse("overlay 1 2 3 inf").is_err());
    }

    #[test]
    fn a_limit_is_a_sane_rate_or_off() {
        let fps = |packet| match parse(packet) {
            Ok(Request::Limit(fps)) => Ok(fps),
            _ => Err(()),
        };
        assert_eq!(fps("limit fps=60"), Ok(Some(60)));
        assert_eq!(fps("limit off"), Ok(None));
        for bad in [
            "limit",
            "limit 60",
            "limit fps=0",
            "limit fps=x",
            "limit fps=-5",
        ] {
            assert_eq!(fps(bad), Err(()), "{bad}");
        }
        assert!(parse("limit fps=60\nkey down w").is_err());
    }

    #[test]
    fn input_is_waited_for_unless_told_not_to() {
        let motion = || vec![Input::MoveBy(3.0, -4.0)];
        assert_eq!(parse("motion 3 -4"), Ok(Request::Input(motion(), true)));
        assert_eq!(
            parse("soon\nmotion 3 -4"),
            Ok(Request::Input(motion(), false))
        );
        assert!(parse("motion 3 -4\nsoon").is_err());
    }

    #[test]
    fn a_clip_goes_to_a_whole_path() {
        let to = |path: &str| Ok(Request::Clip(Some(path.into())));
        assert_eq!(parse("clip /tmp/a b.raw"), to("/tmp/a b.raw"));
        assert_eq!(parse("clip off"), Ok(Request::Clip(None)));
        assert!(parse("clip a.raw").is_err());
        assert!(parse("clip").is_err());
    }
}
