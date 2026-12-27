use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

use corefoundation::base::CFTypeRef;
use objc::object::Id;
use objc::sel::Sel;
use prefix::shared_file::{Edit, SharedFile};

use crate::boxed;
use crate::define::{class_methods, methods};

/// One stored cookie.
#[derive(Clone, Debug, Default, PartialEq)]
struct Cookie {
    name: String,
    value: String,
    /// With a leading dot, a domain and the hosts inside it; without one, that
    /// host alone.
    domain: String,
    path: String,
    secure: bool,
    /// Kept from a page's scripts.
    http_only: bool,
    /// Seconds since the epoch, or `None` for a cookie that dies with the
    /// session. A session cookie is not written to the jar.
    expires: Option<i64>,
}

/// What a cookie is matched against.
#[derive(Debug, Default, PartialEq)]
struct Target {
    host: String,
    path: String,
    /// Whether the scheme encrypts what is sent.
    secure: bool,
}

/// RFC 6265 5.1.3: `host` is `domain` or, unless it is an address, inside it.
fn domain_matches(host: &str, domain: &str) -> bool {
    host == domain
        || (host
            .strip_suffix(domain)
            .is_some_and(|rest| rest.ends_with('.'))
            && host.parse::<std::net::IpAddr>().is_err())
}

/// RFC 6265 5.1.4: `path` is `prefix` or below it, not a longer name.
fn path_matches(path: &str, prefix: &str) -> bool {
    path.strip_prefix(prefix)
        .is_some_and(|rest| rest.is_empty() || prefix.ends_with('/') || rest.starts_with('/'))
}

impl Cookie {
    fn matches(&self, target: &Target) -> bool {
        let domain = self.bare_domain();
        let path = match self.path.is_empty() {
            true => "/",
            false => self.path.as_str(),
        };
        !domain.is_empty()
            && (target.secure || !self.secure)
            && match self.domain.starts_with('.') {
                true => domain_matches(&target.host, domain),
                false => target.host == domain,
            }
            && path_matches(&target.path, path)
    }

    fn bare_domain(&self) -> &str {
        self.domain.trim_start_matches('.')
    }

    /// Whether this and `other` name the same cookie, which is what makes a
    /// `-setCookie:` a replacement rather than a second entry. As in RFC 6265,
    /// that one is for a single host does not tell them apart: a jar from an
    /// older build does not say which are.
    fn same_as(&self, other: &Cookie) -> bool {
        self.name == other.name
            && self.bare_domain() == other.bare_domain()
            && self.path == other.path
    }

    fn expired(&self, now: i64) -> bool {
        self.expires.is_some_and(|e| e <= now)
    }

    /// Whether the jar file keeps this. Not a session cookie, which the server
    /// asked to last only as long as the process; not an expired one; and not
    /// one with a separator in it, which the file could not hand back.
    fn persists(&self, now: i64) -> bool {
        self.expires.is_some()
            && !self.expired(now)
            && ![&self.name, &self.value, &self.domain, &self.path]
                .iter()
                .any(|field| field.contains(['\t', '\n']))
    }
}

struct Jar {
    file: SharedFile<Vec<Cookie>>,
    /// Live cookies the file does not keep.
    session: Vec<Cookie>,
}

impl Jar {
    const fn new() -> Jar {
        Jar {
            file: SharedFile::new(Vec::new(), parse, write, false),
            session: Vec::new(),
        }
    }

    fn live(&self, now: i64) -> impl Iterator<Item = &Cookie> {
        self.file
            .contents
            .iter()
            .filter(|c| !self.session.iter().any(|s| s.same_as(c)))
            .chain(&self.session)
            .filter(move |c| !c.expired(now))
    }

    /// Store `cookies`, each in place of the one it names. An expired one only
    /// removes that.
    ///
    /// The file is written at most once, and not at all where it already says
    /// the same: a server repeats its cookies on every response, and a write
    /// waits for the disk.
    fn set(&mut self, path: &Path, cookies: &[Cookie]) {
        let now = now();
        for cookie in cookies {
            self.session.retain(|c| !c.same_as(cookie));
            if !cookie.expired(now) && !cookie.persists(now) {
                self.session.push(cookie.clone());
            }
        }
        self.file.refresh(path, true);
        let kept = &self.file.contents;
        let unchanged = cookies.iter().all(|cookie| {
            let old = kept.iter().find(|c| c.same_as(cookie));
            old == cookie.persists(now).then_some(cookie)
        });
        if self.file.current && unchanged {
            return;
        }
        let saved = self.file.update(path, |kept| {
            kept.retain(|c| !c.expired(now));
            for cookie in cookies {
                keep(kept, cookie);
            }
            Edit::Write
        });
        if let Err(error) = saved {
            eprintln!("rosemary: cookies: not saved: {error}");
            // Still this process's cookies.
            for cookie in cookies {
                let part = format!("{:?}", (&cookie.name, cookie.bare_domain(), &cookie.path));
                let cookie = cookie.clone();
                self.file.keep(Some(part), move |kept| keep(kept, &cookie));
            }
        }
    }

    fn delete(&mut self, path: &Path, cookie: &Cookie) {
        let expired = Cookie {
            expires: Some(0),
            ..cookie.clone()
        };
        self.set(path, &[expired]);
    }
}

/// Put `cookie` in place of the one it names, if the jar file keeps it.
fn keep(kept: &mut Vec<Cookie>, cookie: &Cookie) {
    kept.retain(|c| !c.same_as(cookie));
    if cookie.persists(now()) {
        kept.push(cookie.clone());
    }
}

/// The cookies a URL session sends and saves: its own, which are never on
/// disk, or for `None` those of `+sharedHTTPCookieStorage`.
#[derive(Clone)]
pub(crate) struct Store(Option<Arc<Mutex<Vec<Cookie>>>>);

impl Store {
    pub(crate) const SHARED: Store = Store(None);

    pub(crate) fn private() -> Store {
        Store(Some(Arc::default()))
    }

    pub(crate) fn is_shared(&self) -> bool {
        self.0.is_none()
    }

    fn matching(&self, target: &Target) -> Vec<Cookie> {
        let now = now();
        match &self.0 {
            None => jar()
                .live(now)
                .filter(|c| c.matches(target))
                .cloned()
                .collect(),
            Some(own) => own
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .iter()
                .filter(|c| !c.expired(now) && c.matches(target))
                .cloned()
                .collect(),
        }
    }

    /// The `Cookie` header of a request for `url`, if any cookie is for it.
    pub(crate) fn header(&self, url: &str) -> Option<String> {
        let pairs: Vec<String> = self
            .matching(&split_url(url))
            .iter()
            .map(|c| format!("{}={}", c.name, c.value))
            // A program may store any text, and a header holds no line break.
            .filter(|pair| !pair.contains(|c: char| c.is_ascii_control()))
            .collect();
        (!pairs.is_empty()).then(|| pairs.join("; "))
    }

    /// Store the cookies in a response from `url`.
    pub(crate) fn save<'a>(&self, url: &str, set_cookie: impl Iterator<Item = &'a str>) {
        let host = split_url(url).host;
        let cookies: Vec<Cookie> = set_cookie
            .filter_map(|header| parse_set_cookie(header, &host))
            .collect();
        match &self.0 {
            _ if cookies.is_empty() => {}
            None => set_all(&cookies),
            Some(own) => {
                let now = now();
                let mut own = own.lock().unwrap_or_else(|e| e.into_inner());
                for cookie in cookies {
                    own.retain(|c| !c.same_as(&cookie));
                    if !cookie.expired(now) {
                        own.push(cookie);
                    }
                }
            }
        }
    }
}

fn jar() -> std::sync::MutexGuard<'static, Jar> {
    static JAR: Mutex<Jar> = Mutex::new(Jar::new());
    let mut jar = JAR.lock().unwrap_or_else(|e| e.into_inner());
    jar.file.refresh(store_path(), false);
    jar
}

/// Where the jar lives: one file per app, under the directory macOS keeps
/// cookies in.
///
/// macOS has not shared `+sharedHTTPCookieStorage` between apps since 10.11 -
/// each gets `~/Library/Cookies/<bundle id>.binarycookies` - and programs rely
/// on that.
///
/// Decided once, so the file a jar was loaded from is the file it is saved to
/// even if the main bundle were to change in between.
fn store_path() -> &'static Path {
    static PATH: std::sync::OnceLock<PathBuf> = std::sync::OnceLock::new();
    PATH.get_or_init(|| {
        let identifier = crate::bundle::main().and_then(|bundle| bundle.identifier());
        let home = match cfg!(test) {
            true => std::env::temp_dir().join(format!("rosemary-cookies-{}", std::process::id())),
            false => crate::host_home_directory(),
        };
        home.join("Library/Cookies")
            .join(store_file_name(identifier))
    })
}

/// The jar's file name for the app with this bundle identifier.
///
/// Not `.binarycookies`: the format is this runtime's own, and a file with
/// Apple's name and not Apple's contents is a trap for anything that reads it.
/// An identifier that could leave the directory, or none at all, takes the
/// runtime's name instead.
fn store_file_name(identifier: Option<&str>) -> String {
    let identifier = identifier
        .filter(|id| !id.is_empty() && !id.contains('/') && !id.starts_with('.'))
        .unwrap_or("rosemary");
    format!("{identifier}.cookies.tsv")
}

/// Tab-separated, one cookie per line.
///
/// No escaping, and none is needed: [`Cookie::persists`] keeps a cookie with a
/// tab or a newline out of the file. Older builds did not, so a line with too
/// many fields is one of theirs, which nothing could read back, and is skipped.
///
/// The expiry of an `HttpOnly` cookie has a plus sign, and that of a cookie for
/// one host a leading zero, which older builds read as the same number: a field
/// of its own would make them drop the cookie. They wrote every domain without
/// its dot, so one with no zero is a domain's, as they took it to be.
fn parse(bytes: &[u8]) -> Option<Vec<Cookie>> {
    let text = std::str::from_utf8(bytes).ok()?;
    // Each line was written with its newline: one without is cut short.
    if !text.is_empty() && !text.ends_with('\n') {
        return None;
    }
    let mut cookies = Vec::new();
    for line in text.lines() {
        let fields: Vec<&str> = line.split('\t').collect();
        match fields[..] {
            [name, value, domain, path, secure, expires] => cookies.push(Cookie {
                name: name.to_string(),
                value: value.to_string(),
                domain: match expires.trim_start_matches('+').starts_with('0')
                    || domain.parse::<std::net::IpAddr>().is_ok()
                {
                    true => domain.to_string(),
                    false => format!(".{}", domain.trim_start_matches('.')),
                },
                path: path.to_string(),
                secure: secure == "1",
                http_only: expires.starts_with('+'),
                expires: Some(expires.parse().ok()?),
            }),
            [_, _, _, _, _, _, _, ..] => {}
            _ => return None,
        }
    }
    Some(cookies)
}

fn write(cookies: &Vec<Cookie>) -> Vec<u8> {
    let mut text = String::new();
    for cookie in cookies {
        let Some(expires) = cookie.expires else {
            continue;
        };
        text.push_str(&format!(
            "{}\t{}\t{}\t{}\t{}\t{}{}{expires}\n",
            cookie.name,
            cookie.value,
            cookie.bare_domain(),
            cookie.path,
            u8::from(cookie.secure),
            if cookie.http_only { "+" } else { "" },
            if cookie.domain.starts_with('.') {
                ""
            } else {
                "0"
            },
        ));
    }
    text.into_bytes()
}

fn now() -> i64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |d| d.as_secs() as i64)
}

fn cookie_class() -> &'static objc::class::Class {
    static CLASS: std::sync::OnceLock<&objc::class::Class> = std::sync::OnceLock::new();
    CLASS.get_or_init(|| boxed::register::<Cookie>(c"NSHTTPCookie", None))
}

/// # Safety
///
/// `object` must be null or an object this runtime allocated.
unsafe fn cookie_of<'a>(object: Id) -> Option<&'a Cookie> {
    unsafe { boxed::contents::<Cookie>(object, cookie_class()) }.map(|cookie| &*cookie)
}

fn make_cookie(cookie: Cookie) -> Id {
    boxed::make(cookie_class(), cookie)
}

/// An array that owns `objects`, releasing this call's references to them.
fn owning_array(objects: &[CFTypeRef]) -> Id {
    let array = corefoundation::collections::new_array(
        objects,
        corefoundation::callbacks::Policy::from_type_callbacks(),
        false,
    );
    for object in objects {
        // SAFETY: the array retained it; this was the caller's own reference.
        unsafe { corefoundation::api::CFRelease(*object) };
    }
    array as Id
}

/// The text of an `NSString`, or the empty string for nil.
///
/// # Safety
///
/// `object` must be null or an `NSString`.
unsafe fn text(object: Id) -> String {
    String::from_utf8_lossy(&unsafe { crate::string::bytes(object) }).into_owned()
}

/// What an `NSURL` asks cookies for, from its `-absoluteString`.
///
/// Asked by message rather than read out of the object, because `NSURL` is
/// another module's class and the parse it wants - no port, no query - is this
/// one's business.
///
/// # Safety
///
/// `url` must be null or an object that answers `-absoluteString`.
unsafe fn target_of(url: Id) -> Target {
    if url.is_null() {
        return Target::default();
    }
    // The answer is autoreleased, and a caller's thread may have no pool.
    let pool = objc::arc::pool_push();
    // SAFETY: `-absoluteString` is `id (id, SEL)`.
    let string = unsafe { objc::msg_send!(url, objc::sel::get("absoluteString"); Id) };
    // SAFETY: an `NSString`, or nil.
    let parts = split_url(&unsafe { text(string) });
    objc::arc::pool_pop(pool);
    parts
}

fn split_url(absolute: &str) -> Target {
    let (scheme, rest) = absolute.split_once("://").unwrap_or(("", absolute));
    let rest = rest.split(['?', '#']).next().unwrap_or_default();
    let (authority, path) = match rest.split_once('/') {
        Some((authority, path)) => (authority, format!("/{path}")),
        None => (rest, "/".to_string()),
    };
    // The userinfo and the port are not part of the match.
    let host = authority
        .rsplit_once('@')
        .map_or(authority, |(_, host)| host);
    // The colons of an IPv6 address are inside brackets.
    let host = match host.strip_prefix('[') {
        Some(address) => address.split(']').next(),
        None => host.split(':').next(),
    }
    .unwrap_or_default();
    Target {
        host: host.to_ascii_lowercase(),
        path,
        secure: ["https", "wss"]
            .iter()
            .any(|secure| scheme.eq_ignore_ascii_case(secure)),
    }
}

/// The property for `-isHTTPOnly`, which Apple has no constant for: the key its
/// WebKit uses.
const HTTP_ONLY: &str = "HttpOnly";

/// `+[NSHTTPCookie cookieWithProperties:]`.
///
/// Both spellings of every key: Apple's `NSHTTPCookieName` constants and the
/// bare `Name`/`name` a caller building the dictionary by hand uses. A
/// dictionary with no name or no value is not a cookie and answers nil, which
/// is what Apple's does.
unsafe extern "C" fn cookie_with_properties(_class: Id, _sel: Sel, properties: Id) -> Id {
    let object = |keys: &[&str]| -> Id {
        for key in keys {
            let name = crate::string::from_str(key);
            // SAFETY: `properties` is null or a dictionary, `name` a live string.
            let value = unsafe {
                corefoundation::api::CFDictionaryGetValue(
                    properties as CFTypeRef,
                    name as CFTypeRef,
                )
            };
            // SAFETY: a fresh string this call owns.
            unsafe { corefoundation::api::CFRelease(name as CFTypeRef) };
            if !value.is_null() {
                return value as Id;
            }
        }
        std::ptr::null_mut()
    };
    // SAFETY: whatever the caller put there; read as a string, which answers
    // empty for an object that is not one.
    let get = |keys: &[&str]| -> String { unsafe { text(object(keys)) } };
    let name = get(&["NSHTTPCookieName", "Name", "name"]);
    let value = get(&["NSHTTPCookieValue", "Value", "value"]);
    if name.is_empty() {
        return std::ptr::null_mut();
    }
    // With no domain of its own the cookie takes its origin URL's host, as one
    // from a `Set-Cookie` header takes the host it came from.
    let mut domain = get(&["NSHTTPCookieDomain", "Domain", "domain"]).to_ascii_lowercase();
    if domain.trim_start_matches('.').is_empty() {
        // SAFETY: null or an object this runtime allocated.
        domain =
            unsafe { origin_host(object(&["NSHTTPCookieOriginURL", "OriginURL", "originURL"])) };
    }
    let path = get(&["NSHTTPCookiePath", "Path", "path"]);
    let secure = !get(&["NSHTTPCookieSecure", "Secure", "secure"]).is_empty();
    // SAFETY: null or an object this runtime allocated.
    let http_only = unsafe { flag(object(&[HTTP_ONLY])) };
    // A discarded cookie is a session cookie whatever its expiry says.
    // SAFETY: null or an object this runtime allocated.
    let discard = unsafe { flag(object(&["NSHTTPCookieDiscard", "Discard", "discard"])) };
    let expires = match discard {
        true => None,
        false => unsafe { expiry(object(&["NSHTTPCookieExpires", "Expires", "expires"])) },
    };
    objc::arc::autorelease(make_cookie(Cookie {
        name,
        value,
        domain,
        path: match path.is_empty() {
            true => "/".to_string(),
            false => path,
        },
        secure,
        http_only,
        expires,
    }))
}

/// The host in an `NSHTTPCookieOriginURL`, which Apple's takes as either an
/// `NSURL` or an `NSString`; empty for anything else.
///
/// # Safety
///
/// `value` must be null or an object this runtime allocated.
unsafe fn origin_host(value: Id) -> String {
    if value.is_null() {
        return String::new();
    }
    if unsafe { corefoundation::string::as_string(value as CFTypeRef) }.is_some() {
        // SAFETY: an `NSString`.
        return split_url(&unsafe { text(value) }).host;
    }
    if unsafe { corefoundation::url::as_url(value as CFTypeRef) }.is_some() {
        // SAFETY: an `NSURL`, which answers `-absoluteString`.
        return unsafe { target_of(value) }.host;
    }
    String::new()
}

/// A boolean property such as `NSHTTPCookieDiscard`: the string `"TRUE"` as
/// Apple's constants spell it, or an `NSNumber`/`CFBoolean` a caller put there
/// by hand.
///
/// # Safety
///
/// `value` must be null or an object this runtime allocated.
unsafe fn flag(value: Id) -> bool {
    if value.is_null() {
        return false;
    }
    if value as CFTypeRef == corefoundation::collections::boolean(true) {
        return true;
    }
    if let Some(number) = unsafe { corefoundation::collections::number(value as CFTypeRef) } {
        return number.as_i64() != 0;
    }
    // SAFETY: the caller's obligation; empty for anything but a string.
    let text = unsafe { text(value) };
    ["true", "yes", "1"]
        .iter()
        .any(|t| text.trim().eq_ignore_ascii_case(t))
}

/// The expiry in an `NSHTTPCookieExpires`.
///
/// # Safety
///
/// `value` must be null or an object this runtime allocated.
unsafe fn expiry(value: Id) -> Option<i64> {
    if value.is_null() {
        return None;
    }
    if let Some(seconds) = crate::timer::interval_since_1970(value) {
        return Some(seconds as i64);
    }
    // SAFETY: the caller's obligation; empty for anything but a string.
    let text = unsafe { text(value) };
    parse_expires(text.trim()).or_else(|| text.trim().parse().ok())
}

/// `+[NSHTTPCookie cookiesWithResponseHeaderFields:forURL:]`.
///
/// Only `Set-Cookie`, and only the attributes that decide where a cookie goes
/// back to and who may read it: `Domain`, `Path`, `Secure`, `HttpOnly` and
/// `Max-Age`. `Expires` is a date in
/// one of three formats and `Max-Age` is a number that means the same thing, so
/// the number is the one parsed and an `Expires`-only cookie is kept for the
/// session rather than given an invented lifetime.
unsafe extern "C" fn cookies_with_response_header_fields(
    _class: Id,
    _sel: Sel,
    fields: Id,
    url: Id,
) -> Id {
    // SAFETY: null or an `NSURL`.
    let host = unsafe { target_of(url) }.host;
    let mut made: Vec<CFTypeRef> = Vec::new();
    for key in ["Set-Cookie", "set-cookie"] {
        let name = crate::string::from_str(key);
        // SAFETY: `fields` is null or a dictionary.
        let value = unsafe {
            corefoundation::api::CFDictionaryGetValue(fields as CFTypeRef, name as CFTypeRef)
        };
        // SAFETY: a fresh string this call owns.
        unsafe { corefoundation::api::CFRelease(name as CFTypeRef) };
        if value.is_null() {
            continue;
        }
        // SAFETY: an `NSString`.
        let joined = unsafe { text(value as Id) };
        for header in split_set_cookie(&joined) {
            let parsed = parse_set_cookie(header, &host);
            trace(format_args!(
                "+cookiesWithResponseHeaderFields: {host}: {} -> {}",
                attributes(&header),
                match &parsed {
                    Some(cookie) => format!("{}@{} {}", cookie.name, cookie.domain, life(cookie)),
                    None => "nothing".to_string(),
                }
            ));
            if let Some(cookie) = parsed {
                made.push(make_cookie(cookie) as CFTypeRef);
            }
        }
    }
    objc::arc::autorelease(owning_array(&made))
}

/// The cookies in a `Set-Cookie` value that joined several with ", ". A comma
/// also sits inside an `Expires` date, so a piece starts a cookie only where
/// its first part is a `name=value` pair.
fn split_set_cookie(joined: &str) -> Vec<&str> {
    let mut cookies = Vec::new();
    let mut start = 0;
    for (comma, _) in joined.match_indices(',') {
        let next = &joined[comma + 1..];
        let first = next.split(';').next().unwrap_or_default();
        if first.contains('=') {
            cookies.push(joined[start..comma].trim());
            start = comma + 1;
        }
    }
    cookies.push(joined[start..].trim());
    cookies
}

fn parse_set_cookie(header: &str, host: &str) -> Option<Cookie> {
    let mut parts = header.split(';');
    let (name, value) = parts.next()?.trim().split_once('=')?;
    let mut cookie = Cookie {
        name: name.trim().to_string(),
        value: value.trim().to_string(),
        domain: host.to_string(),
        path: "/".to_string(),
        secure: false,
        http_only: false,
        expires: None,
    };
    if cookie.name.is_empty() {
        return None;
    }
    let mut domain = None;
    for attribute in parts {
        let attribute = attribute.trim();
        let (key, value) = attribute.split_once('=').unwrap_or((attribute, ""));
        match key.to_ascii_lowercase().as_str() {
            // An empty one is ignored, as RFC 6265 has it.
            "domain" if !value.trim().is_empty() => {
                domain = Some(value.trim().trim_start_matches('.').to_ascii_lowercase());
            }
            "path" if !value.is_empty() => cookie.path = value.trim().to_string(),
            "secure" => cookie.secure = true,
            "httponly" => cookie.http_only = true,
            // `Max-Age` wins over `Expires` where both are present, which is
            // RFC 6265's rule.
            "max-age" => {
                cookie.expires = value
                    .trim()
                    .parse::<i64>()
                    .ok()
                    .map(|s| now().saturating_add(s))
            }
            "expires" if cookie.expires.is_none() => cookie.expires = parse_expires(value.trim()),
            _ => {}
        }
    }
    // A server sets cookies for itself and the domains it is in, and for no
    // top-level one.
    // FIXME (ACCURACY): with no public suffix list, "co.uk" is accepted.
    if let Some(domain) = domain {
        let holds_host = domain.contains('.') && domain_matches(host, &domain);
        if !holds_host && domain != host {
            return None;
        }
        // Nothing is inside an address or a top-level domain.
        if holds_host && host.parse::<std::net::IpAddr>().is_err() {
            cookie.domain = format!(".{domain}");
        }
    }
    Some(cookie)
}

/// `Expires=Wed, 21 Oct 2015 07:28:00 GMT` as seconds since the epoch.
fn parse_expires(value: &str) -> Option<i64> {
    let (mut time, mut day, mut month, mut year) = (None, None, None, None);
    for token in value.split(|c: char| !c.is_ascii_alphanumeric() && c != ':') {
        if time.is_none() {
            if let Some(clock) = parse_time(token) {
                time = Some(clock);
                continue;
            }
        }
        if day.is_none() {
            if let Some(number) = parse_number(token, 1..=2) {
                day = Some(number);
                continue;
            }
        }
        if month.is_none() {
            if let Some(number) = parse_month(token) {
                month = Some(number);
                continue;
            }
        }
        if year.is_none() {
            if let Some(number) = parse_number(token, 2..=4) {
                year = Some(number);
            }
        }
    }
    let ((hour, minute, second), day, month, year) = (time?, day?, month?, year?);
    // A two-digit year, in the century the RFC names rather than one guessed at.
    let year = match year {
        70..=99 => year + 1900,
        0..=69 => year + 2000,
        _ => year,
    };
    let sane = (1..=31).contains(&day) && hour < 24 && minute < 60 && second < 60 && year >= 1601;
    sane.then(|| days_from_civil(year, month, day) * 86_400 + hour * 3600 + minute * 60 + second)
}

fn parse_number(token: &str, digits: std::ops::RangeInclusive<usize>) -> Option<i64> {
    digits
        .contains(&token.len())
        .then(|| token.parse().ok())
        .flatten()
}

fn parse_time(token: &str) -> Option<(i64, i64, i64)> {
    let mut fields = token.split(':');
    let mut next = || parse_number(fields.next()?, 1..=2);
    let clock = (next()?, next()?, next()?);
    fields.next().is_none().then_some(clock)
}

fn parse_month(token: &str) -> Option<i64> {
    let name = token.get(..3)?.to_ascii_lowercase();
    let months = [
        "jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec",
    ];
    months.iter().position(|m| *m == name).map(|i| i as i64 + 1)
}

/// Howard Hinnant's `days_from_civil`: days since 1970-01-01 for a proleptic
/// Gregorian date.
///
/// Written out rather than pulled in, because the whole of what this module
/// needs from a date library is this one function, and it is exact for every
/// year - no leap-year table to get wrong at a century boundary.
fn days_from_civil(year: i64, month: i64, day: i64) -> i64 {
    let year = year - i64::from(month <= 2);
    let era = year.div_euclid(400);
    let year_of_era = year - era * 400;
    let day_of_year = (153 * (month + if month > 2 { -3 } else { 9 }) + 2) / 5 + day - 1;
    let day_of_era = year_of_era * 365 + year_of_era / 4 - year_of_era / 100 + day_of_year;
    era * 146_097 + day_of_era - 719_468
}

unsafe extern "C" fn cookie_name(receiver: Id, _sel: Sel) -> Id {
    // SAFETY: an `NSHTTPCookie` this module made.
    autoreleased(unsafe { cookie_of(receiver) }.map_or("", |c| c.name.as_str()))
}

unsafe extern "C" fn cookie_value(receiver: Id, _sel: Sel) -> Id {
    autoreleased(unsafe { cookie_of(receiver) }.map_or("", |c| c.value.as_str()))
}

unsafe extern "C" fn cookie_domain(receiver: Id, _sel: Sel) -> Id {
    autoreleased(unsafe { cookie_of(receiver) }.map_or("", |c| c.domain.as_str()))
}

unsafe extern "C" fn cookie_path(receiver: Id, _sel: Sel) -> Id {
    autoreleased(unsafe { cookie_of(receiver) }.map_or("/", |c| c.path.as_str()))
}

unsafe extern "C" fn cookie_is_secure(receiver: Id, _sel: Sel) -> u8 {
    u8::from(unsafe { cookie_of(receiver) }.is_some_and(|c| c.secure))
}

unsafe extern "C" fn cookie_is_http_only(receiver: Id, _sel: Sel) -> u8 {
    // SAFETY: an `NSHTTPCookie` this module made.
    u8::from(unsafe { cookie_of(receiver) }.is_some_and(|c| c.http_only))
}

/// `-expiresDate`, nil for a session cookie, as Apple's is.
unsafe extern "C" fn cookie_expires_date(receiver: Id, _sel: Sel) -> Id {
    // SAFETY: an `NSHTTPCookie` this module made.
    match unsafe { cookie_of(receiver) }.and_then(|c| c.expires) {
        Some(expires) => crate::timer::date_since_1970(expires as f64),
        None => std::ptr::null_mut(),
    }
}

/// `-isSessionOnly`, which is what "has no expiry" means to a caller deciding
/// whether the cookie is worth keeping.
unsafe extern "C" fn cookie_is_session_only(receiver: Id, _sel: Sel) -> u8 {
    u8::from(unsafe { cookie_of(receiver) }.is_none_or(|c| c.expires.is_none()))
}

/// `-properties`, as the dictionary `+cookieWithProperties:` would take back.
unsafe extern "C" fn cookie_properties(receiver: Id, _sel: Sel) -> Id {
    // SAFETY: an `NSHTTPCookie` this module made.
    let Some(cookie) = (unsafe { cookie_of(receiver) }) else {
        return std::ptr::null_mut();
    };
    let mut pairs: Vec<(CFTypeRef, CFTypeRef)> = [
        ("NSHTTPCookieName", cookie.name.as_str()),
        ("NSHTTPCookieValue", cookie.value.as_str()),
        ("NSHTTPCookieDomain", cookie.domain.as_str()),
        ("NSHTTPCookiePath", cookie.path.as_str()),
        ("NSHTTPCookieVersion", "0"),
    ]
    .into_iter()
    .chain(cookie.secure.then_some(("NSHTTPCookieSecure", "TRUE")))
    .chain(cookie.http_only.then_some((HTTP_ONLY, "TRUE")))
    .chain(
        cookie
            .expires
            .is_none()
            .then_some(("NSHTTPCookieDiscard", "TRUE")),
    )
    .map(|(key, value)| {
        (
            crate::string::from_str(key) as CFTypeRef,
            crate::string::from_str(value) as CFTypeRef,
        )
    })
    .collect();
    if let Some(expires) = cookie.expires {
        let date = crate::timer::date_since_1970(expires as f64);
        // Retained, because the loop below releases every value and this one is
        // autoreleased rather than owned by this call.
        objc::arc::retain(date);
        pairs.push((
            crate::string::from_str("NSHTTPCookieExpires") as CFTypeRef,
            date as CFTypeRef,
        ));
    }
    let dictionary = corefoundation::collections::new_dictionary(
        &pairs,
        corefoundation::callbacks::Policy::from_key_callbacks(),
        corefoundation::callbacks::Policy::from_type_callbacks(),
        false,
    );
    for (key, value) in pairs {
        // SAFETY: the dictionary retained both; these are this call's own
        // references.
        unsafe {
            corefoundation::api::CFRelease(key);
            corefoundation::api::CFRelease(value);
        }
    }
    // SAFETY: a fresh dictionary this call owns.
    unsafe { corefoundation::api::CFAutorelease(dictionary) as Id }
}

/// `ROSEMARY_TRACE_COOKIES=1`: report each call and what it answered.
///
/// A cookie jar is invisible from both ends: a client that asks for a cookie it
/// has never been given and one that is never asked look the same from outside,
/// and the session state that depends on the answer is three HTTP round trips
/// away. This is what tells them apart.
fn trace(what: std::fmt::Arguments) {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();

    if *ON.get_or_init(|| std::env::var_os("ROSEMARY_TRACE_COOKIES").is_some()) {
        eprintln!("rosemary: cookies: {what}");
    }
}

/// A cookie's lifetime, which is what decides whether it reaches the jar file.
fn life(cookie: &Cookie) -> String {
    match cookie.expires {
        Some(expires) => format!("expires {expires}"),
        None => "session only".to_string(),
    }
}

/// A `Set-Cookie` header with its value elided, for [`trace`].
///
/// The name and the attributes are the whole of what decides where the cookie
/// goes and how long it lives; the value is the secret and is not printed.
fn attributes(header: &str) -> String {
    let mut parts = header.split(';');
    let first = parts.next().unwrap_or_default();
    let (name, value) = first.split_once('=').unwrap_or((first, ""));
    std::iter::once(format!("{}=<{} bytes>", name.trim(), value.len()))
        .chain(parts.map(|a| a.trim().to_string()))
        .collect::<Vec<_>>()
        .join("; ")
}

fn autoreleased(text: &str) -> Id {
    let string = crate::string::from_str(text);
    // SAFETY: a fresh object.
    unsafe { corefoundation::api::CFAutorelease(string as CFTypeRef) as Id }
}

/// The one storage. Retained forever, for the reason `NSLocale`'s singleton is:
/// a shared object a guest can release is one it can make dangle.
static SHARED: std::sync::OnceLock<usize> = std::sync::OnceLock::new();

pub(crate) fn shared() -> Id {
    *SHARED.get_or_init(|| {
        let class = objc::class::lookup(c"NSHTTPCookieStorage").expect("registered by `install`");
        let storage = objc::object::create_instance(class, 0);
        objc::arc::make_immortal(storage);
        storage as usize
    }) as Id
}

unsafe extern "C" fn shared_storage(_class: Id, _sel: Sel) -> Id {
    shared()
}

/// An owned array of fresh `NSHTTPCookie`s.
fn cookie_array(cookies: Vec<Cookie>) -> Id {
    let objects: Vec<CFTypeRef> = cookies
        .into_iter()
        .map(|c| make_cookie(c) as CFTypeRef)
        .collect();
    owning_array(&objects)
}

unsafe extern "C" fn storage_cookies(_receiver: Id, _sel: Sel) -> Id {
    let now = now();
    let all: Vec<Cookie> = jar().live(now).cloned().collect();
    trace(format_args!("-cookies -> {} ({})", all.len(), names(&all)));
    objc::arc::autorelease(cookie_array(all))
}

/// The names in a cookie list, for [`trace`].
fn names(cookies: &[Cookie]) -> String {
    cookies
        .iter()
        .map(|c| format!("{}@{}", c.name, c.domain))
        .collect::<Vec<_>>()
        .join(", ")
}

// Roblox's HTTP thread, which has no pool, asks this and the header fields
// for every request; the handoff is what frees what they return.
with_caller!(cookies_for_url, cookies_for_url_from);

unsafe extern "C" fn cookies_for_url_from(_receiver: Id, _sel: Sel, url: Id, ra: usize) -> Id {
    // SAFETY: null or an `NSURL`.
    let target = unsafe { target_of(url) };
    let matching = Store::SHARED.matching(&target);
    trace(format_args!(
        "-cookiesForURL: {}{} -> {} ({})",
        target.host,
        target.path,
        matching.len(),
        names(&matching)
    ));
    // SAFETY: `ra` came from `with_caller!`.
    unsafe { objc::api::return_owned(cookie_array(matching), ra) }
}

fn set_all(cookies: &[Cookie]) {
    for cookie in cookies {
        trace(format_args!(
            "-setCookie: {}@{}{} = {} bytes, {}",
            cookie.name,
            cookie.domain,
            cookie.path,
            cookie.value.len(),
            life(cookie)
        ));
    }
    jar().set(store_path(), cookies);
}

unsafe extern "C" fn set_cookie(_receiver: Id, _sel: Sel, cookie: Id) {
    // SAFETY: null or an `NSHTTPCookie` this module made.
    if let Some(cookie) = unsafe { cookie_of(cookie) } {
        set_all(std::slice::from_ref(cookie));
    }
}

unsafe extern "C" fn delete_cookie(_receiver: Id, _sel: Sel, cookie: Id) {
    let Some(cookie) = (unsafe { cookie_of(cookie) }) else {
        return;
    };
    trace(format_args!(
        "-deleteCookie: {}@{}{}",
        cookie.name, cookie.domain, cookie.path
    ));
    jar().delete(store_path(), cookie);
}

unsafe extern "C" fn set_cookies_for_url(
    _receiver: Id,
    _sel: Sel,
    cookies: Id,
    _url: Id,
    _main_document: Id,
) {
    // SAFETY: null or an `NSArray`.
    let count = unsafe { corefoundation::api::CFArrayGetCount(cookies as CFTypeRef) };
    let cookies: Vec<Cookie> = (0..count)
        .filter_map(|i| {
            // SAFETY: an index the count admits, of an `NSHTTPCookie` this
            // module made.
            unsafe {
                cookie_of(
                    corefoundation::api::CFArrayGetValueAtIndex(cookies as CFTypeRef, i) as Id,
                )
            }
            .cloned()
        })
        .collect();
    set_all(&cookies);
}

// `+[NSHTTPCookie requestHeaderFieldsWithCookies:]`, the inverse of
// `+cookiesWithResponseHeaderFields:forURL:`.
with_caller!(request_header_fields, request_header_fields_from);

unsafe extern "C" fn request_header_fields_from(
    _class: Id,
    _sel: Sel,
    cookies: Id,
    ra: usize,
) -> Id {
    // SAFETY: null or an `NSArray`.
    let count = unsafe { corefoundation::api::CFArrayGetCount(cookies as CFTypeRef) };
    let mut header = String::new();
    for i in 0..count {
        // SAFETY: an index the count admits.
        let object =
            unsafe { corefoundation::api::CFArrayGetValueAtIndex(cookies as CFTypeRef, i) as Id };
        // SAFETY: an `NSHTTPCookie` this module made.
        let Some(cookie) = (unsafe { cookie_of(object) }) else {
            continue;
        };
        if !header.is_empty() {
            header.push_str("; ");
        }
        header.push_str(&format!("{}={}", cookie.name, cookie.value));
    }
    let key = crate::string::from_str("Cookie");
    let value = crate::string::from_str(&header);
    let dictionary = corefoundation::collections::new_dictionary(
        &[(key as CFTypeRef, value as CFTypeRef)],
        corefoundation::callbacks::Policy::from_key_callbacks(),
        corefoundation::callbacks::Policy::from_type_callbacks(),
        false,
    );
    // SAFETY: the dictionary retained both; these are this call's references.
    unsafe {
        corefoundation::api::CFRelease(key as CFTypeRef);
        corefoundation::api::CFRelease(value as CFTypeRef);
    }
    // SAFETY: `ra` came from `with_caller!`.
    unsafe { objc::api::return_owned(dictionary as Id, ra) }
}

/// `-setCookieAcceptPolicy:` and its getter.
///
/// Recorded and not honoured: this storage accepts every cookie it is given.
/// The policy that would change that - "only from the main document domain" -
/// needs the main document URL, which `-setCookies:forURL:mainDocumentURL:`
/// carries and nothing else does, and a program that sets the policy and then
/// reads it back is entitled to see what it set.
static ACCEPT_POLICY: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

unsafe extern "C" fn set_accept_policy(_receiver: Id, _sel: Sel, policy: usize) {
    ACCEPT_POLICY.store(policy, std::sync::atomic::Ordering::Relaxed);
}

unsafe extern "C" fn accept_policy(_receiver: Id, _sel: Sel) -> usize {
    ACCEPT_POLICY.load(std::sync::atomic::Ordering::Relaxed)
}

pub(crate) fn install() {
    let cookie = cookie_class();
    class_methods!(cookie, {
        "cookieWithProperties:" => cookie_with_properties, c"@24@0:8@16";
        "cookiesWithResponseHeaderFields:forURL:" => cookies_with_response_header_fields,
            c"@32@0:8@16@24";
        "requestHeaderFieldsWithCookies:" => request_header_fields, c"@24@0:8@16";
    });
    methods!(cookie, {
        "name" => cookie_name, c"@16@0:8";
        "value" => cookie_value, c"@16@0:8";
        "domain" => cookie_domain, c"@16@0:8";
        "path" => cookie_path, c"@16@0:8";
        "isSecure" => cookie_is_secure, c"c16@0:8";
        "isHTTPOnly" => cookie_is_http_only, c"c16@0:8";
        "expiresDate" => cookie_expires_date, c"@16@0:8";
        "isSessionOnly" => cookie_is_session_only, c"c16@0:8";
        "properties" => cookie_properties, c"@16@0:8";
    });

    let storage =
        corefoundation::base::register(c"NSHTTPCookieStorage", None, size_of::<usize>(), false);
    class_methods!(storage, {
        "sharedHTTPCookieStorage" => shared_storage, c"@16@0:8";
    });
    methods!(storage, {
        "cookies" => storage_cookies, c"@16@0:8";
        "cookiesForURL:" => cookies_for_url, c"@24@0:8@16";
        "setCookie:" => set_cookie, c"v24@0:8@16";
        "deleteCookie:" => delete_cookie, c"v24@0:8@16";
        "setCookies:forURL:mainDocumentURL:" => set_cookies_for_url, c"v40@0:8@16@24@32";
        "setCookieAcceptPolicy:" => set_accept_policy, c"v24@0:8Q16";
        "cookieAcceptPolicy" => accept_policy, c"Q16@0:8";
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    fn target(host: &str, path: &str, secure: bool) -> Target {
        Target {
            host: host.to_string(),
            path: path.to_string(),
            secure,
        }
    }

    #[test]
    fn splits_joined_set_cookie_values_but_not_dates() {
        assert_eq!(
            split_set_cookie("a=1; Expires=Wed, 21 Oct 2037 07:28:00 GMT; Path=/, b=2; Secure"),
            [
                "a=1; Expires=Wed, 21 Oct 2037 07:28:00 GMT; Path=/",
                "b=2; Secure"
            ]
        );
        assert_eq!(split_set_cookie("a=1"), ["a=1"]);
    }

    #[test]
    fn each_app_keeps_its_own_jar() {
        assert_eq!(
            store_file_name(Some("com.test.app1")),
            "com.test.app1.cookies.tsv"
        );
        assert_ne!(
            store_file_name(Some("com.test.app1")),
            store_file_name(Some("com.test.app2"))
        );
        assert_eq!(store_file_name(None), "rosemary.cookies.tsv");
        assert_eq!(store_file_name(Some("")), "rosemary.cookies.tsv");
        assert_eq!(store_file_name(Some("../evil")), "rosemary.cookies.tsv");
        assert_eq!(store_file_name(Some("a/b")), "rosemary.cookies.tsv");
    }

    #[test]
    fn a_url_splits_into_a_host_and_a_path() {
        assert_eq!(
            split_url("HTTPS://www.example.com/home?a=1"),
            target("www.example.com", "/home", true)
        );
        assert_eq!(
            split_url("https://example.com"),
            target("example.com", "/", true)
        );
        assert_eq!(
            split_url("wss://example.com"),
            target("example.com", "/", true)
        );
        // The port and the userinfo are not part of the match.
        assert_eq!(
            split_url("http://user@Example.COM:8080/a/b"),
            target("example.com", "/a/b", false)
        );
        assert_eq!(
            split_url("http://[fe80::1]:8080/a"),
            target("fe80::1", "/a", false)
        );
    }

    /// The rule that decides whether the session cookie goes back out, and the
    /// one worth a test: a cookie set for `.example.com` must reach
    /// `www.example.com` and must not reach `notexample.com`.
    #[test]
    fn a_domain_cookie_matches_subdomains_and_nothing_else() {
        let cookie = Cookie {
            name: "SESSIONID".into(),
            domain: ".example.com".into(),
            path: "/".into(),
            ..Cookie::default()
        };
        assert!(cookie.matches(&target("example.com", "/", false)));
        assert!(cookie.matches(&target("www.example.com", "/home", false)));
        assert!(!cookie.matches(&target("notexample.com", "/", false)));
        assert!(!cookie.matches(&target("example.com.evil.test", "/", false)));
    }

    #[test]
    fn a_set_cookie_header_carries_its_attributes() {
        let cookie = parse_set_cookie(
            "SESSIONID=TOKEN; Domain=.example.com; Path=/; Secure; Max-Age=3600",
            "www.example.com",
        )
        .expect("a cookie");
        assert_eq!(cookie.name, "SESSIONID");
        assert_eq!(cookie.value, "TOKEN");
        assert_eq!(cookie.domain, ".example.com");
        assert!(cookie.secure);
        assert!(cookie.expires.is_some());
    }

    /// The date arithmetic, against three dates whose epoch seconds are known.
    #[test]
    fn a_civil_date_converts_to_the_epoch() {
        assert_eq!(days_from_civil(1970, 1, 1), 0);
        assert_eq!(days_from_civil(2000, 3, 1), 11017);
        assert_eq!(
            parse_expires("Wed, 21 Oct 2015 07:28:00 GMT"),
            Some(1_445_412_480)
        );
    }

    /// A persistent session cookie must retain its expiry date.
    #[test]
    fn an_expires_attribute_is_what_persists_the_session_cookie() {
        let cookie = parse_set_cookie(
            "SESSIONID=TOKEN; Domain=.example.com; Path=/; Expires=Fri, 01 Jan 2100 00:00:00 GMT; Secure",
            "www.example.com",
        )
        .expect("a cookie");
        assert_eq!(cookie.expires, Some(4_102_444_800));
    }

    /// The trace elides the value, which is the secret, and keeps the
    /// attributes, which are what decides whether the cookie is written.
    #[test]
    fn a_traced_header_shows_its_attributes_and_not_its_value() {
        assert_eq!(
            attributes(
                "SESSIONID=SECRET; domain=.example.com; expires=Fri, 01 Jan 2100 00:00:00 GMT"
            ),
            "SESSIONID=<6 bytes>; domain=.example.com; expires=Fri, 01 Jan 2100 00:00:00 GMT"
        );
    }

    /// The round trip through `-properties` and `+cookieWithProperties:` is
    /// what a client does at startup, and an expiry lost across it is the
    /// session cookie cleared from the jar on every relaunch.
    #[test]
    fn a_property_expiry_survives_both_spellings() {
        assert_eq!(
            parse_expires("Fri, 01 Jan 2100 00:00:00 GMT"),
            Some(4_102_444_800)
        );
        // What `-properties` hands back for a cookie with no expiry, and what
        // `+cookieWithProperties:` must not invent one from.
        assert_eq!(parse_expires(""), None);
    }

    /// The three spellings RFC 6265 admits, all of the same instant. The dashed
    /// one is a valid dashed date spelling.
    #[test]
    fn every_spelling_of_a_cookie_date_reads_the_same() {
        let expected = Some(2_734_534_036);
        assert_eq!(parse_expires("Sat, 26-Aug-2056 16:47:16 GMT"), expected);
        assert_eq!(parse_expires("Sat, 26 Aug 2056 16:47:16 GMT"), expected);
        assert_eq!(parse_expires("Sat Aug 26 16:47:16 2056"), expected);
    }

    /// A two-digit year takes the century RFC 6265 names, not one guessed at.
    #[test]
    fn a_two_digit_year_takes_the_rfcs_century() {
        assert_eq!(
            parse_expires("Wed, 21-Oct-15 07:28:00 GMT"),
            parse_expires("Wed, 21 Oct 2015 07:28:00 GMT")
        );
        assert_eq!(
            parse_expires("Thu, 01-Jan-70 00:00:00 GMT"),
            parse_expires("Thu, 01 Jan 1970 00:00:00 GMT")
        );
    }

    /// A date with a field missing is a *session* cookie, not a cookie with an
    /// invented date.
    #[test]
    fn an_unreadable_date_is_refused_rather_than_guessed_at() {
        assert_eq!(parse_expires("nonsense"), None);
        assert_eq!(parse_expires("Sat, 26 Aug 2056 GMT"), None);
        assert_eq!(parse_expires("16:47:16"), None);
        // Out of range rather than wrapped into the next month.
        assert_eq!(parse_expires("Sat, 32 Aug 2056 16:47:16 GMT"), None);
        assert_eq!(parse_expires("Sat, 26 Aug 2056 25:47:16 GMT"), None);
    }

    /// A header with no `Domain` belongs to the host that sent it.
    #[test]
    fn a_set_cookie_without_a_domain_takes_the_hosts() {
        let cookie = parse_set_cookie("a=b", "www.example.com").expect("a cookie");
        assert_eq!(cookie.domain, "www.example.com");
        assert_eq!(cookie.path, "/");
        assert_eq!(cookie.expires, None);
    }

    #[test]
    fn a_secure_cookie_goes_only_to_https() {
        let cookie = Cookie {
            domain: "example.com".into(),
            secure: true,
            ..Cookie::default()
        };
        assert!(cookie.matches(&target("example.com", "/", true)));
        assert!(!cookie.matches(&target("example.com", "/", false)));
    }

    #[test]
    fn a_path_covers_what_is_below_it_and_not_a_longer_name() {
        assert!(path_matches("/foo", "/foo"));
        assert!(path_matches("/foo/bar", "/foo"));
        assert!(path_matches("/foo/bar", "/foo/"));
        assert!(!path_matches("/foobar", "/foo"));
        assert!(!path_matches("/foo", "/foo/"));
        assert!(path_matches("/anything", "/"));
    }

    #[test]
    fn a_server_sets_cookies_only_for_domains_it_is_in() {
        let domain = |host: &str, domain: &str| {
            parse_set_cookie(&format!("a=b; Domain={domain}"), host).map(|c| c.domain)
        };
        assert_eq!(
            domain("www.example.com", ".example.com").as_deref(),
            Some(".example.com")
        );
        assert_eq!(domain("10.0.0.1", "10.0.0.1").as_deref(), Some("10.0.0.1"));
        assert_eq!(
            domain("localhost", "localhost").as_deref(),
            Some("localhost")
        );
        assert_eq!(domain("example.com", "").as_deref(), Some("example.com"));
        assert_eq!(domain("evil.test", "example.com"), None);
        assert_eq!(domain("notexample.com", "example.com"), None);
        assert_eq!(domain("example.com", "www.example.com"), None);
        assert_eq!(domain("example.com", "com"), None);
        assert_eq!(domain("10.0.0.1", "0.0.1"), None);
    }

    fn scratch(name: &str) -> PathBuf {
        let directory =
            std::env::temp_dir().join(format!("rosemary-cookies-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&directory);
        std::fs::create_dir_all(&directory).unwrap();
        directory.join("jar.tsv")
    }

    fn cookie(name: &str, expires: Option<i64>) -> Cookie {
        Cookie {
            name: name.into(),
            value: "v".into(),
            domain: "example.com".into(),
            path: "/".into(),
            expires,
            ..Cookie::default()
        }
    }

    fn live(jar: &Jar) -> Vec<&str> {
        jar.live(now()).map(|c| c.name.as_str()).collect()
    }

    /// 2100, for a cookie that outlives the test.
    const LATER: Option<i64> = Some(4_102_444_800);

    #[test]
    fn two_processes_saving_in_turn_keep_both_cookies() {
        let path = scratch("turns");
        let (mut a, mut b) = (Jar::new(), Jar::new());
        a.file.refresh(&path, true);
        b.set(&path, &[cookie("b", LATER)]);
        a.set(&path, &[cookie("a", LATER), cookie("session", None)]);
        b.file.refresh(&path, true);
        assert_eq!(live(&a), ["b", "a", "session"]);
        assert_eq!(live(&b), ["b", "a"]);
        b.delete(&path, &cookie("a", LATER));
        a.file.refresh(&path, true);
        assert_eq!(live(&a), ["b", "session"]);
        std::fs::remove_dir_all(path.parent().unwrap()).unwrap();
    }

    #[test]
    fn http_only_survives_the_header_the_properties_and_the_jar() {
        crate::bootstrap();
        let made = parse_set_cookie("a=b; Max-Age=3600; HttpOnly", "example.com").unwrap();
        assert!(made.http_only);
        let pool = objc::arc::pool_push();
        let object = objc::arc::autorelease(make_cookie(made.clone()));
        let nil = std::ptr::null_mut();
        // SAFETY: a cookie, and the dictionary it makes of itself.
        unsafe {
            let sel = objc::sel::get("isHTTPOnly");
            assert_eq!(cookie_is_http_only(object, sel), 1);
            let copy = cookie_with_properties(nil, sel, cookie_properties(object, sel));
            assert_eq!(cookie_of(copy), Some(&made));
        }
        objc::arc::pool_pop(pool);

        let jar = vec![made, cookie("plain", LATER)];
        let written = write(&jar);
        assert_eq!(parse(&written), Some(jar.clone()));
        // What an older build makes of each line: six fields, the last a number.
        for (line, cookie) in std::str::from_utf8(&written).unwrap().lines().zip(&jar) {
            let fields: Vec<&str> = line.split('\t').collect();
            assert_eq!(fields.len(), 6);
            assert_eq!(fields[5].parse().ok(), cookie.expires);
        }
    }

    #[test]
    fn a_cookie_with_no_domain_stays_with_its_host() {
        let host_only = parse_set_cookie("a=b; Max-Age=3600", "example.com").unwrap();
        let domain = parse_set_cookie("a=b; Max-Age=3600; Domain=example.com", "example.com");
        for (cookie, reaches_subdomain) in [(host_only, false), (domain.unwrap(), true)] {
            assert!(cookie.matches(&target("example.com", "/", false)));
            let subdomain = target("other.example.com", "/", false);
            assert_eq!(cookie.matches(&subdomain), reaches_subdomain);
            // And after a restart.
            assert_eq!(parse(&write(&vec![cookie.clone()])), Some(vec![cookie]));
        }
    }

    #[test]
    fn a_jar_from_an_older_build_still_logs_in() {
        let path = scratch("older");
        std::fs::write(&path, "sid\told\twww.example.com\t/\t1\t+4102444800\n").unwrap();
        let mut jar = Jar::new();
        jar.file.refresh(&path, true);
        let sent = |jar: &Jar, host: &str| -> Vec<String> {
            jar.live(now())
                .filter(|c| c.matches(&target(host, "/", true)))
                .map(|c| c.value.clone())
                .collect()
        };
        assert_eq!(sent(&jar, "www.example.com"), ["old"]);
        assert_eq!(sent(&jar, "api.www.example.com"), ["old"]);
        // The server's next cookie takes its place, not one beside it.
        let next = parse_set_cookie("sid=new; Secure; Max-Age=3600", "www.example.com").unwrap();
        jar.set(&path, &[next]);
        assert_eq!(sent(&jar, "www.example.com"), ["new"]);
        assert!(sent(&jar, "api.www.example.com").is_empty());
        std::fs::remove_dir_all(path.parent().unwrap()).unwrap();
    }

    #[test]
    fn a_change_that_could_not_be_saved_is_saved_with_the_next() {
        let path = scratch("unsaved");
        let mut jar = Jar::new();
        jar.set(&path, &[cookie("logout", LATER)]);
        // A directory cannot be opened for writing.
        let lock = path.with_file_name("jar.tsv.lock");
        std::fs::remove_file(&lock).unwrap();
        std::fs::create_dir(&lock).unwrap();
        jar.delete(&path, &cookie("logout", LATER));
        jar.set(&path, &[cookie("login", LATER)]);
        assert_eq!(live(&jar), ["login"]);
        std::fs::remove_dir(&lock).unwrap();
        jar.set(&path, &[cookie("other", LATER)]);
        assert_eq!(live(&jar), ["login", "other"]);
        let kept = parse(&std::fs::read(&path).unwrap()).unwrap();
        assert_eq!(kept, [cookie("login", LATER), cookie("other", LATER)]);
        std::fs::remove_dir_all(path.parent().unwrap()).unwrap();
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn a_released_cookie_gives_its_memory_back() {
        const VALUE: usize = 4 << 20;
        const COUNT: usize = 64;
        crate::bootstrap();
        let resident = || {
            let status = std::fs::read_to_string("/proc/self/status").unwrap();
            let line = status.lines().find_map(|l| l.strip_prefix("VmRSS:"));
            let kilobytes: usize = line.unwrap().trim_end_matches("kB").trim().parse().unwrap();
            kilobytes << 10
        };
        let before = resident();
        for _ in 0..COUNT {
            objc::arc::release(make_cookie(Cookie {
                value: "v".repeat(VALUE),
                ..Cookie::default()
            }));
        }
        let grown = resident().saturating_sub(before);
        assert!(grown < VALUE * COUNT / 2, "{grown} bytes kept");
    }

    #[test]
    fn a_cookie_the_jar_already_has_is_not_written_again() {
        let path = scratch("repeat");
        let mut jar = Jar::new();
        jar.set(&path, &[cookie("a", LATER)]);
        let inode = || std::os::unix::fs::MetadataExt::ino(&std::fs::metadata(&path).unwrap());
        // Held open, so the number is not given to a new file.
        let _held = std::fs::File::open(&path).unwrap();
        let before = inode();
        jar.set(&path, &[cookie("a", LATER), cookie("session", None)]);
        assert_eq!(inode(), before);
        jar.set(&path, &[cookie("a", None)]);
        assert_ne!(inode(), before, "now a session cookie");
        std::fs::remove_dir_all(path.parent().unwrap()).unwrap();
    }

    #[test]
    fn a_damaged_jar_is_left_alone() {
        let path = scratch("damaged");
        let cut = "a\tv\texample.com\t/\t0\t41024";
        std::fs::write(&path, cut).unwrap();
        let mut jar = Jar::new();
        jar.set(&path, &[cookie("b", LATER)]);
        assert_eq!(live(&jar), ["b"], "the program keeps its own cookie");
        assert_eq!(std::fs::read_to_string(&path).unwrap(), cut);
        std::fs::remove_dir_all(path.parent().unwrap()).unwrap();
    }

    #[test]
    fn a_cookie_with_a_tab_does_not_damage_the_jar() {
        let path = scratch("tab");
        let mut tabbed = cookie("tabbed", LATER);
        tabbed.value = "a\tb".into();
        let mut jar = Jar::new();
        jar.set(&path, &[tabbed, cookie("a", LATER)]);
        assert_eq!(live(&jar), ["a", "tabbed"]);
        let kept = parse(&std::fs::read(&path).unwrap()).unwrap();
        assert_eq!(kept, [cookie("a", LATER)]);
        std::fs::remove_dir_all(path.parent().unwrap()).unwrap();
    }
}
