//! The names a client gives keys, laid out as a US keyboard.

use sdl3::keycodes::scancode;

pub struct Key {
    pub scancode: u32,
    /// The SDL keycode.
    pub keycode: u32,
    /// What it types alone and with Shift.
    pub types: Option<(char, char)>,
}

/// SDL's bit for the keycode of a key that has no character.
const SCANCODE_MASK: u32 = 1 << 30;

const DIGITS_SHIFTED: &[u8; 10] = b")!@#$%^&*(";

const PUNCTUATION: [(&str, u32, char, char); 11] = [
    ("minus", scancode::MINUS, '-', '_'),
    ("equals", scancode::EQUALS, '=', '+'),
    ("leftbracket", scancode::LEFTBRACKET, '[', '{'),
    ("rightbracket", scancode::RIGHTBRACKET, ']', '}'),
    ("backslash", scancode::BACKSLASH, '\\', '|'),
    ("semicolon", scancode::SEMICOLON, ';', ':'),
    ("apostrophe", scancode::APOSTROPHE, '\'', '"'),
    ("grave", scancode::GRAVE, '`', '~'),
    ("comma", scancode::COMMA, ',', '<'),
    ("period", scancode::PERIOD, '.', '>'),
    ("slash", scancode::SLASH, '/', '?'),
];

/// Keys SDL gives an ASCII control character as their keycode.
const CONTROL: [(&str, u32, u32); 5] = [
    ("enter", scancode::RETURN, 0x0d),
    ("escape", scancode::ESCAPE, 0x1b),
    ("backspace", scancode::BACKSPACE, 0x08),
    ("tab", scancode::TAB, 0x09),
    ("delete", scancode::DELETE, 0x7f),
];

const OTHERS: [(&str, u32); 18] = [
    ("shift", scancode::LSHIFT),
    ("rshift", scancode::RSHIFT),
    ("ctrl", scancode::LCTRL),
    ("rctrl", scancode::RCTRL),
    ("alt", scancode::LALT),
    ("ralt", scancode::RALT),
    ("cmd", scancode::LGUI),
    ("rcmd", scancode::RGUI),
    ("capslock", scancode::CAPSLOCK),
    ("left", scancode::LEFT),
    ("right", scancode::RIGHT),
    ("up", scancode::UP),
    ("down", scancode::DOWN),
    ("insert", scancode::INSERT),
    ("home", scancode::HOME),
    ("end", scancode::END),
    ("pageup", scancode::PAGEUP),
    ("pagedown", scancode::PAGEDOWN),
];

fn typing(scancode: u32, plain: char, shifted: char) -> Key {
    Key {
        scancode,
        keycode: plain as u32,
        types: Some((plain, shifted)),
    }
}

fn silent(scancode: u32, keycode: u32) -> Key {
    Key {
        scancode,
        keycode,
        types: None,
    }
}

/// A letter, a digit, `f1` to `f12`, or one of the names above.
pub fn named(name: &str) -> Option<Key> {
    let name = name.to_ascii_lowercase();
    if let &[byte] = name.as_bytes() {
        let character = byte as char;
        match byte {
            b'a'..=b'z' => {
                return Some(typing(
                    scancode::A + u32::from(byte - b'a'),
                    character,
                    character.to_ascii_uppercase(),
                ));
            }
            b'0'..=b'9' => {
                let digit = u32::from(byte - b'0');
                let code = match digit {
                    0 => scancode::KEY_0,
                    _ => scancode::KEY_1 + digit - 1,
                };
                return Some(typing(
                    code,
                    character,
                    DIGITS_SHIFTED[digit as usize] as char,
                ));
            }
            _ => {}
        }
    }
    if name == "space" {
        return Some(typing(scancode::SPACE, ' ', ' '));
    }
    if let Some(number) = name
        .strip_prefix('f')
        .and_then(|number| number.parse::<u32>().ok())
        .filter(|number| (1..=12).contains(number))
    {
        let code = scancode::F1 + number - 1;
        return Some(silent(code, SCANCODE_MASK | code));
    }
    if let Some(&(_, code, plain, shifted)) = PUNCTUATION
        .iter()
        .find(|(known, _, plain, _)| *known == name || name.chars().eq([*plain]))
    {
        return Some(typing(code, plain, shifted));
    }
    if let Some(&(_, code, keycode)) = CONTROL.iter().find(|(known, ..)| *known == name) {
        return Some(silent(code, keycode));
    }
    OTHERS
        .iter()
        .find(|(known, _)| *known == name)
        .map(|&(_, code)| silent(code, SCANCODE_MASK | code))
}

/// The name [`named`] knows a key by.
pub fn name(scancode: u32) -> String {
    let short = (b'a'..=b'z')
        .chain(b'0'..=b'9')
        .map(|byte| (byte as char).to_string())
        .chain((1..=12).map(|number| format!("f{number}")));
    let long = PUNCTUATION
        .iter()
        .map(|known| known.0)
        .chain(CONTROL.iter().map(|known| known.0))
        .chain(OTHERS.iter().map(|known| known.0))
        .chain(["space"])
        .map(str::to_owned);
    short
        .chain(long)
        .find(|name| named(name).is_some_and(|key| key.scancode == scancode))
        .unwrap_or_else(|| scancode.to_string())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn names_reach_the_keys_of_a_us_keyboard() {
        let code = |name| named(name).map(|key| key.scancode);
        assert_eq!(code("w"), Some(scancode::W));
        assert_eq!(code("W"), Some(scancode::W));
        assert_eq!(code("0"), Some(scancode::KEY_0));
        assert_eq!(code("9"), Some(scancode::KEY_9));
        assert_eq!(code("f12"), Some(scancode::F12));
        assert_eq!(code("f"), Some(scancode::F));
        assert_eq!(code("/"), Some(scancode::SLASH));
        assert_eq!(code("slash"), Some(scancode::SLASH));
        assert_eq!(code("shift"), Some(scancode::LSHIFT));
        assert_eq!(code("f13"), None);
        assert_eq!(code(""), None);
        for known in ["q", "0", "f7", "space", "slash", "escape", "rshift"] {
            assert_eq!(name(code(known).unwrap()), known);
        }
    }
}
