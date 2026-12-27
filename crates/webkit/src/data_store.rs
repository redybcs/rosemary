use std::ffi::{c_int, c_uint};
use std::rc::Rc;
use std::sync::{Arc, OnceLock};

use corefoundation::base::CFTypeRef;
use foundation::boxed;
use objc::class::Class;
use objc::object::Id;
use objc::sel::Sel;
use serde_json::{Value, json};

use crate::bridge::{self, Pending};
use crate::engine::{self, Block, Changing, Engine};
use crate::send;
use crate::wpe::{self, GList, Ptr};

/// The session of a non-persistent data store: a `WebKitNetworkSession` that
/// keeps everything in memory, made on first use, and gone with the last of the
/// store, its cookie store and the views made with it.
#[derive(Default)]
struct Ephemeral(OnceLock<usize>);

impl Ephemeral {
    fn session(&self, api: &wpe::Api) -> Ptr {
        // SAFETY: a new session, whose reference this owns.
        *self
            .0
            .get_or_init(|| unsafe { (api.webkit_network_session_new_ephemeral)() } as usize)
            as Ptr
    }
}

impl Drop for Ephemeral {
    fn drop(&mut self) {
        if let (Some(session), Ok(api)) = (self.0.get(), wpe::api()) {
            engine::unref(api, *session);
        }
    }
}

/// What a non-persistent `WKWebsiteDataStore` holds. The default one holds
/// nothing, and its session is the engine's.
struct Store {
    ephemeral: Arc<Ephemeral>,
    /// Its retained `WKHTTPCookieStore`, which holds the same [`Ephemeral`].
    cookies: usize,
}

impl Drop for Store {
    fn drop(&mut self) {
        objc::arc::release(self.cookies as Id);
    }
}

fn store_class() -> &'static Class {
    static CLASS: OnceLock<&Class> = OnceLock::new();
    CLASS.get_or_init(|| boxed::register::<Store>(c"WKWebsiteDataStore", None))
}

fn cookie_store_class() -> &'static Class {
    static CLASS: OnceLock<&Class> = OnceLock::new();
    CLASS.get_or_init(|| boxed::register::<Arc<Ephemeral>>(c"WKHTTPCookieStore", None))
}

/// # Safety
///
/// `store` must be null or an object this runtime allocated.
unsafe fn contents_of<'a>(store: Id) -> Option<&'a Store> {
    unsafe { boxed::contents::<Store>(store, store_class()) }.map(|store| &*store)
}

/// The `WebKitNetworkSession` of a view whose data store is `store`; the
/// default one for null.
///
/// # Safety
///
/// `store` must be null or an object this runtime allocated.
pub unsafe fn session(store: Id, engine: &Engine) -> Ptr {
    match unsafe { contents_of(store) } {
        Some(store) => store.ephemeral.session(engine.api),
        None => engine.session as Ptr,
    }
}

/// Say that a non-persistent data store, or its cookie store, does not stay
/// apart: the bridge has one session.
///
/// # Safety
///
/// `store` must be null or an object this runtime allocated.
pub unsafe fn warn_if_shared(store: Id) {
    if unsafe { contents_of(store).is_some() || ephemeral_of(store).is_some() } {
        engine::warn_once("a non-persistent data store shares the web view bridge's session");
    }
}

/// `+defaultDataStore`: one per process, and never freed.
pub fn default_store() -> Id {
    static DEFAULT: OnceLock<usize> = OnceLock::new();
    *DEFAULT.get_or_init(|| objc::object::create_instance(store_class(), 0) as usize) as Id
}

unsafe extern "C" fn default_data_store(_class: Id, _sel: Sel) -> Id {
    default_store()
}

/// `+nonPersistentDataStore`: a new store each time, which shares nothing.
unsafe extern "C" fn non_persistent_data_store(_class: Id, _sel: Sel) -> Id {
    let ephemeral = Arc::<Ephemeral>::default();
    let cookies = boxed::make(cookie_store_class(), ephemeral.clone()) as usize;
    objc::arc::autorelease(boxed::make(store_class(), Store { ephemeral, cookies }))
}

/// The default data store's cookie store.
fn cookie_store() -> Id {
    static STORE: OnceLock<usize> = OnceLock::new();
    *STORE.get_or_init(|| objc::object::create_instance(cookie_store_class(), 0) as usize) as Id
}

unsafe extern "C" fn http_cookie_store(receiver: Id, _sel: Sel) -> Id {
    // SAFETY: a data store.
    unsafe { contents_of(receiver) }.map_or_else(cookie_store, |store| store.cookies as Id)
}

fn empty_array() -> Id {
    let array = corefoundation::collections::new_array(
        &[],
        corefoundation::callbacks::Policy::from_type_callbacks(),
        false,
    );
    objc::arc::autorelease(array as Id)
}

/// The website data types a guest can name, each the text of its constant, and
/// what WPE calls them.
///
/// The offline cache is one WPE no longer has, so there is never any.
pub const DATA_TYPES: [(&str, c_uint); 9] = [
    ("WKWebsiteDataTypeCookies", wpe::WEBSITE_DATA_COOKIES),
    ("WKWebsiteDataTypeDiskCache", wpe::WEBSITE_DATA_DISK_CACHE),
    ("WKWebsiteDataTypeFetchCache", wpe::WEBSITE_DATA_DOM_CACHE),
    (
        "WKWebsiteDataTypeIndexedDBDatabases",
        wpe::WEBSITE_DATA_INDEXEDDB_DATABASES,
    ),
    (
        "WKWebsiteDataTypeLocalStorage",
        wpe::WEBSITE_DATA_LOCAL_STORAGE,
    ),
    (
        "WKWebsiteDataTypeMemoryCache",
        wpe::WEBSITE_DATA_MEMORY_CACHE,
    ),
    (
        "WKWebsiteDataTypeOfflineWebApplicationCache",
        wpe::WEBSITE_DATA_OFFLINE_APPLICATION_CACHE,
    ),
    (
        "WKWebsiteDataTypeServiceWorkerRegistrations",
        wpe::WEBSITE_DATA_SERVICE_WORKER_REGISTRATIONS,
    ),
    (
        "WKWebsiteDataTypeSessionStorage",
        wpe::WEBSITE_DATA_SESSION_STORAGE,
    ),
];

/// What the `NSSet` at `types` asks for.
///
/// # Safety
///
/// `types` must be null or an `NSSet`.
unsafe fn flags_of(types: Id) -> c_uint {
    if types.is_null() {
        return 0;
    }
    // SAFETY: the caller's obligation; `-allObjects` is `id (id, SEL)`.
    let names = unsafe { foundation::elements_of(send!(types, "allObjects"; Id)) };
    let names = names.unwrap_or_default().into_iter();
    names
        .map(|name| engine::text_of(name as Id))
        .filter_map(|name| DATA_TYPES.iter().find(|(known, _)| *known == name))
        .fold(0, |flags, (_, flag)| flags | flag)
}

/// An autoreleased `NSSet` of the types in `flags`.
fn type_set(flags: c_uint) -> Id {
    let names: Vec<CFTypeRef> = DATA_TYPES
        .iter()
        .filter(|(_, flag)| flags & flag != 0)
        .map(|(name, _)| foundation::notification::name_object(name) as usize as CFTypeRef)
        .collect();
    let policy = corefoundation::callbacks::Policy::from_type_callbacks();
    objc::arc::autorelease(corefoundation::collections::new_set(&names, policy) as Id)
}

unsafe extern "C" fn all_website_data_types(_class: Id, _sel: Sel) -> Id {
    type_set(c_uint::MAX)
}

/// A `WKWebsiteDataRecord`: a `WebKitWebsiteData` it owns.
struct Record(usize);

impl Drop for Record {
    fn drop(&mut self) {
        if let Ok(api) = wpe::api() {
            // SAFETY: the one reference, which is counted atomically.
            unsafe { (api.webkit_website_data_unref)(self.0 as Ptr) };
        }
    }
}

fn record_class() -> &'static Class {
    static CLASS: OnceLock<&Class> = OnceLock::new();
    CLASS.get_or_init(|| boxed::register::<Record>(c"WKWebsiteDataRecord", None))
}

/// The `WebKitWebsiteData` of the record at `object`.
///
/// # Safety
///
/// `object` must be null or an object this runtime allocated.
unsafe fn data_of(object: Id) -> Option<Ptr> {
    unsafe { boxed::contents::<Record>(object, record_class()) }.map(|record| record.0 as Ptr)
}

unsafe extern "C" fn record_name(receiver: Id, _sel: Sel) -> Id {
    // SAFETY: a record, whose data owns its name.
    match (unsafe { data_of(receiver) }, wpe::api()) {
        (Some(data), Ok(api)) => {
            engine::string(&unsafe { wpe::text((api.webkit_website_data_get_name)(data)) })
        }
        _ => std::ptr::null_mut(),
    }
}

unsafe extern "C" fn record_types(receiver: Id, _sel: Sel) -> Id {
    // SAFETY: a record.
    match (unsafe { data_of(receiver) }, wpe::api()) {
        (Some(data), Ok(api)) => type_set(unsafe { (api.webkit_website_data_get_types)(data) }),
        _ => type_set(0),
    }
}

/// The engine, whose sessions keep website data. A bridge keeps its views' own,
/// and has no message for it; a WebKit1 view's is here all the same.
fn data_engine() -> Option<&'static Engine> {
    if bridge::get().is_some() {
        engine::warn_once("website data the web view bridge keeps can be neither read nor removed");
        if !engine::has_run() {
            return None;
        }
    }
    engine::get()
}

/// The `WebKitWebsiteDataManager` of the data store at `store`.
///
/// # Safety
///
/// `store` must be null or an object this runtime allocated.
unsafe fn data_manager(store: Id, engine: &Engine) -> Ptr {
    // SAFETY: the caller's obligation, and a live session.
    unsafe { (engine.api.webkit_network_session_get_website_data_manager)(session(store, engine)) }
}

/// A pending answer from a data store's session, which it keeps alive.
struct Fetch {
    completion: Block,
    _session: Option<Arc<Ephemeral>>,
}

unsafe extern "C" fn records_ready(source: Ptr, result: Ptr, data: Ptr) {
    // SAFETY: the box `fetch_data_records` leaked for this call.
    let fetch = unsafe { Box::from_raw(data as *mut Fetch) };
    let Some(engine) = engine::get() else {
        return;
    };
    let api = engine.api;
    let mut error = std::ptr::null_mut();
    // SAFETY: the manager and result this callback was invoked with.
    let list =
        unsafe { (api.webkit_website_data_manager_fetch_finish)(source, result, &mut error) };
    // SAFETY: the error the call above may have set.
    if let Some((_, message)) = unsafe { wpe::take_error(api, error) } {
        engine::warn_once(&format!("reading website data failed: {message}"));
    }
    let mut records = Vec::new();
    let mut node = list;
    while !node.is_null() {
        // SAFETY: a node of a list this call now owns; each record takes over
        // the reference in it.
        unsafe {
            records.push(boxed::make(record_class(), Record((*node).data as usize)) as CFTypeRef);
            node = (*node).next;
        }
    }
    // SAFETY: the list's nodes; their data went to the records.
    unsafe { (api.g_list_free)(list) };
    let pool = objc::arc::pool_push();
    let array = autoreleased_array(&records);
    for record in records {
        // The array has its own reference.
        objc::arc::release(record as Id);
    }
    if !engine::exiting() {
        fetch.completion.call1(array);
    }
    objc::arc::pool_pop(pool);
}

/// `-fetchDataRecordsOfTypes:completionHandler:`.
unsafe extern "C" fn fetch_data_records(receiver: Id, _sel: Sel, types: Id, completion: Id) {
    let Some(completion) = Block::copy(completion) else {
        return;
    };
    // SAFETY: an `NSSet`.
    let flags = unsafe { flags_of(types) };
    let Some(engine) = data_engine().filter(|_| flags != 0) else {
        engine::defer(move || completion.call1(empty_array()));
        return;
    };
    // SAFETY: a data store, and its session's manager; the callback takes the
    // box back.
    unsafe {
        let fetch = Box::new(Fetch {
            completion,
            _session: contents_of(receiver).map(|store| store.ephemeral.clone()),
        });
        (engine.api.webkit_website_data_manager_fetch)(
            data_manager(receiver, engine),
            flags,
            std::ptr::null_mut(),
            Some(records_ready),
            Box::into_raw(fetch) as Ptr,
        )
    };
}

/// A removal, shared by the requests it takes and finished with the last.
struct Removal {
    completion: Option<Block>,
    _session: Option<Arc<Ephemeral>>,
    _changing: Changing,
}

impl Removal {
    /// # Safety
    ///
    /// `store` must be a data store.
    unsafe fn new(store: Id, completion: Option<Block>) -> Rc<Removal> {
        Rc::new(Removal {
            completion,
            _session: unsafe { contents_of(store) }.map(|store| store.ephemeral.clone()),
            _changing: Changing::new(),
        })
    }
}

/// WebKit's answer to a removal is always that it is done.
unsafe extern "C" fn removed(_source: Ptr, _result: Ptr, data: Ptr) {
    // SAFETY: the count a request took for this call.
    let removal = unsafe { Rc::from_raw(data as *const Removal) };
    let Some(removal) = Rc::into_inner(removal) else {
        return;
    };
    if let Some(completion) = &removal.completion
        && !engine::exiting()
    {
        let pool = objc::arc::pool_push();
        completion.call0();
        objc::arc::pool_pop(pool);
    }
}

/// Answer a removal there was nothing to do for.
fn nothing_removed(completion: Option<Block>) {
    if let Some(completion) = completion {
        engine::defer(move || completion.call0());
    }
}

/// `-removeDataOfTypes:forDataRecords:completionHandler:`.
unsafe extern "C" fn remove_data_for_records(
    receiver: Id,
    _sel: Sel,
    types: Id,
    records: Id,
    completion: Id,
) {
    let completion = Block::copy(completion);
    // SAFETY: an `NSSet`, and an `NSArray` of records.
    let (flags, mut nodes) = unsafe {
        let records = foundation::elements_of(records).unwrap_or_default();
        let nodes: Vec<GList> = records
            .into_iter()
            .filter_map(|record| data_of(record as Id))
            .map(|data| GList {
                data,
                next: std::ptr::null_mut(),
                prev: std::ptr::null_mut(),
            })
            .collect();
        (flags_of(types), nodes)
    };
    let Some(engine) = data_engine().filter(|_| flags != 0 && !nodes.is_empty()) else {
        nothing_removed(completion);
        return;
    };
    let first = nodes.as_mut_ptr();
    for at in 1..nodes.len() {
        // SAFETY: two neighbours in the vector.
        unsafe { (*first.add(at - 1)).next = first.add(at) };
    }
    // SAFETY: the store's manager, and a list it reads before it returns; the
    // callback takes the count back.
    unsafe {
        let removal = Removal::new(receiver, completion);
        (engine.api.webkit_website_data_manager_remove)(
            data_manager(receiver, engine),
            flags,
            first,
            std::ptr::null_mut(),
            Some(removed),
            Rc::into_raw(removal) as Ptr,
        )
    };
}

/// The requests that clear `flags` of what changed since `since`, both times in
/// seconds since 1970: types, and how far back in microseconds, where 0 is all.
///
/// FIXME (ACCURACY): libsoup does not say when a cookie was set, and WebKit then
/// keeps them all. Every cookie goes instead, so that a login does.
fn clearings(flags: c_uint, since: f64, now: f64) -> Vec<(c_uint, i64)> {
    const EVERYTHING: i64 = 0;
    const MICROSECONDS: f64 = 1e6;
    if since > now {
        return Vec::new();
    }
    // As WebKit's own removal by record: the salts tell visits apart too.
    let cookies = match flags & wpe::WEBSITE_DATA_COOKIES {
        0 => 0,
        cookies => cookies | wpe::WEBSITE_DATA_DEVICE_ID_HASH_SALT,
    };
    let others = flags & !wpe::WEBSITE_DATA_COOKIES;
    let clearings = match since <= 0.0 {
        true => vec![(cookies | others, EVERYTHING)],
        false => vec![
            (cookies, EVERYTHING),
            (others, (((now - since) * MICROSECONDS) as i64).max(1)),
        ],
    };
    clearings
        .into_iter()
        .filter(|(flags, _)| *flags != 0)
        .collect()
}

/// `-removeDataOfTypes:modifiedSince:completionHandler:`.
unsafe extern "C" fn remove_data_modified_since(
    receiver: Id,
    _sel: Sel,
    types: Id,
    date: Id,
    completion: Id,
) {
    let completion = Block::copy(completion);
    let now = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0.0, |now| now.as_secs_f64());
    let since = foundation::timer::interval_since_1970(date).unwrap_or(0.0);
    // SAFETY: an `NSSet`.
    let clearings = clearings(unsafe { flags_of(types) }, since, now);
    let Some(engine) = data_engine().filter(|_| !clearings.is_empty()) else {
        nothing_removed(completion);
        return;
    };
    // SAFETY: the store's manager; each callback takes its count back.
    unsafe {
        let removal = Removal::new(receiver, completion);
        for (flags, span) in clearings {
            (engine.api.webkit_website_data_manager_clear)(
                data_manager(receiver, engine),
                flags,
                span,
                std::ptr::null_mut(),
                Some(removed),
                Rc::into_raw(removal.clone()) as Ptr,
            );
        }
    }
}

/// # Safety
///
/// `store` must be null or an object this runtime allocated.
unsafe fn ephemeral_of<'a>(store: Id) -> Option<&'a Arc<Ephemeral>> {
    unsafe { boxed::contents::<Arc<Ephemeral>>(store, cookie_store_class()) }.map(|e| &*e)
}

/// The `WebKitCookieManager` behind the `WKHTTPCookieStore` at `store`.
///
/// # Safety
///
/// `store` must be null or an object this runtime allocated.
unsafe fn cookie_manager(store: Id, engine: &Engine) -> Ptr {
    let session = match unsafe { ephemeral_of(store) } {
        Some(ephemeral) => ephemeral.session(engine.api),
        None => engine.session as Ptr,
    };
    // SAFETY: a live session.
    unsafe { (engine.api.webkit_network_session_get_cookie_manager)(session) }
}

/// What a cookie store holds, however it is reached.
struct Cookie {
    name: String,
    value: String,
    domain: String,
    path: String,
    secure: bool,
    http_only: bool,
    /// Seconds since 1970; `None` for a session cookie.
    expires: Option<i64>,
}

fn ns_cookie(cookie: &Cookie) -> Id {
    let mut pairs: Vec<(Id, Id)> = [
        ("NSHTTPCookieName", cookie.name.as_str()),
        ("NSHTTPCookieValue", cookie.value.as_str()),
        ("NSHTTPCookieDomain", cookie.domain.as_str()),
        ("NSHTTPCookiePath", cookie.path.as_str()),
    ]
    .into_iter()
    .chain(cookie.secure.then_some(("NSHTTPCookieSecure", "TRUE")))
    .chain(cookie.http_only.then_some(("HttpOnly", "TRUE")))
    .map(|(key, value)| (engine::string(key), engine::string(value)))
    .collect();
    if let Some(seconds) = cookie.expires {
        pairs.push((
            engine::string("NSHTTPCookieExpires"),
            foundation::timer::date_since_1970(seconds as f64),
        ));
    }
    let pairs: Vec<(CFTypeRef, CFTypeRef)> = pairs
        .into_iter()
        .map(|(key, value)| (key as CFTypeRef, value as CFTypeRef))
        .collect();
    let properties = corefoundation::collections::new_dictionary(
        &pairs,
        corefoundation::callbacks::Policy::from_type_callbacks(),
        corefoundation::callbacks::Policy::from_type_callbacks(),
        false,
    );
    let class = objc::class::lookup(c"NSHTTPCookie").expect("registered by Foundation");
    // SAFETY: `+cookieWithProperties:` is `id (Class, SEL, NSDictionary *)`.
    let cookie = unsafe {
        send!(objc::class::ptr(class) as Id, "cookieWithProperties:", properties as Id => Id; Id)
    };
    objc::arc::release(properties as Id);
    cookie
}

/// What an `NSHTTPCookie` holds. A leading dot on the domain means to
/// Foundation what it does to libsoup, which finds a cookie by it.
///
/// # Safety
///
/// `cookie` must be an `NSHTTPCookie`.
unsafe fn read_cookie(cookie: Id) -> Cookie {
    // SAFETY: the caller's obligation; each accessor is `id (id, SEL)`.
    let (name, value, domain, path, secure, http_only, expires) = unsafe {
        (
            engine::text_of(send!(cookie, "name"; Id)),
            engine::text_of(send!(cookie, "value"; Id)),
            engine::text_of(send!(cookie, "domain"; Id)),
            engine::text_of(send!(cookie, "path"; Id)),
            send!(cookie, "isSecure"; u8) != 0,
            send!(cookie, "isHTTPOnly"; u8) != 0,
            send!(cookie, "expiresDate"; Id),
        )
    };
    let path = match path.is_empty() {
        true => "/".to_string(),
        false => path,
    };
    let expires = (!expires.is_null())
        // SAFETY: an `NSDate`; `-timeIntervalSince1970` is `double (id, SEL)`.
        .then(|| unsafe { send!(expires, "timeIntervalSince1970"; f64) } as i64);
    Cookie {
        name,
        value,
        domain,
        path,
        secure,
        http_only,
        expires,
    }
}

fn autoreleased_array(objects: &[CFTypeRef]) -> Id {
    let array = corefoundation::collections::new_array(
        objects,
        corefoundation::callbacks::Policy::from_type_callbacks(),
        false,
    );
    objc::arc::autorelease(array as Id)
}

/// The bridge's reply to `cookies-get`.
pub(crate) fn cookies_reply(completion: &Block, reply: &Value) {
    if let Some(error) = reply["error"].as_str() {
        engine::warn_once(&format!("reading cookies failed: {error}"));
    }
    let objects: Vec<CFTypeRef> = reply["value"]
        .as_array()
        .into_iter()
        .flatten()
        .map(|cookie| {
            let field = |key: &str| cookie[key].as_str().unwrap_or_default().to_string();
            ns_cookie(&Cookie {
                name: field("name"),
                value: field("value"),
                domain: field("domain"),
                path: field("path"),
                secure: cookie["secure"].as_bool().unwrap_or_default(),
                http_only: cookie["httpOnly"].as_bool().unwrap_or_default(),
                expires: cookie["expires"].as_i64(),
            })
        })
        .filter(|object| !object.is_null())
        .map(|object| object as CFTypeRef)
        .collect();
    completion.call1(autoreleased_array(&objects));
}

/// The `NSHTTPCookie` for a libsoup cookie.
///
/// # Safety
///
/// `cookie` must be a live `SoupCookie`.
unsafe fn cookie_object(api: &wpe::Api, cookie: Ptr) -> Id {
    // SAFETY: the caller's obligation; each getter returns a string the cookie owns.
    let (name, value, domain, path, secure, http_only, expires) = unsafe {
        (
            wpe::text((api.soup_cookie_get_name)(cookie)),
            wpe::text((api.soup_cookie_get_value)(cookie)),
            wpe::text((api.soup_cookie_get_domain)(cookie)),
            wpe::text((api.soup_cookie_get_path)(cookie)),
            (api.soup_cookie_get_secure)(cookie) != 0,
            (api.soup_cookie_get_http_only)(cookie) != 0,
            (api.soup_cookie_get_expires)(cookie),
        )
    };
    let expires = (!expires.is_null())
        // SAFETY: a `GDateTime` the cookie owns.
        .then(|| unsafe { (api.g_date_time_to_unix)(expires) });
    ns_cookie(&Cookie {
        name,
        value,
        domain,
        path,
        secure,
        http_only,
        expires,
    })
}

/// A libsoup cookie for an `NSHTTPCookie`, owned by the caller.
///
/// # Safety
///
/// `cookie` must be an `NSHTTPCookie`.
unsafe fn soup_cookie(api: &wpe::Api, cookie: Id) -> Ptr {
    // SAFETY: the caller's obligation.
    let cookie = unsafe { read_cookie(cookie) };
    let (name, value, domain, path) = (
        wpe::c_string(&cookie.name),
        wpe::c_string(&cookie.value),
        wpe::c_string(&cookie.domain),
        wpe::c_string(&cookie.path),
    );
    // SAFETY: four NUL-terminated strings, which the cookie copies; -1 is a
    // session cookie until an expiry is set below.
    let soup = unsafe {
        (api.soup_cookie_new)(
            name.as_ptr(),
            value.as_ptr(),
            domain.as_ptr(),
            path.as_ptr(),
            -1,
        )
    };
    // SAFETY: a fresh cookie.
    unsafe {
        (api.soup_cookie_set_secure)(soup, c_int::from(cookie.secure));
        (api.soup_cookie_set_http_only)(soup, c_int::from(cookie.http_only));
        if let Some(seconds) = cookie.expires {
            let date = (api.g_date_time_new_from_unix_utc)(seconds);
            if !date.is_null() {
                (api.soup_cookie_set_expires)(soup, date);
                (api.g_date_time_unref)(date);
            }
        }
    }
    soup
}

unsafe extern "C" fn all_cookies_ready(source: Ptr, result: Ptr, data: Ptr) {
    // SAFETY: the box `get_all_cookies` leaked for this call.
    let completion = unsafe { Box::from_raw(data as *mut Block) };
    let Some(engine) = engine::get() else {
        return;
    };
    let api = engine.api;
    let pool = objc::arc::pool_push();
    let mut error = std::ptr::null_mut();
    // SAFETY: the manager and result this callback was invoked with.
    let list =
        unsafe { (api.webkit_cookie_manager_get_all_cookies_finish)(source, result, &mut error) };
    if let Some((_, message)) = unsafe { wpe::take_error(api, error) } {
        engine::warn_once(&format!("reading cookies failed: {message}"));
    }
    let mut objects = Vec::new();
    let mut node = list;
    while !node.is_null() {
        // SAFETY: a node of a list of `SoupCookie`s this call now owns.
        unsafe {
            let cookie = (*node).data;
            let object = cookie_object(api, cookie);
            if !object.is_null() {
                objects.push(object as CFTypeRef);
            }
            (api.soup_cookie_free)(cookie);
            node = (*(node as *const GList)).next;
        }
    }
    // SAFETY: the list's nodes; their data was freed above.
    unsafe { (api.g_list_free)(list) };
    if engine::tracing() {
        eprintln!(
            "rosemary: webkit: getAllCookies: {} cookie(s)",
            objects.len()
        );
    }
    let array = corefoundation::collections::new_array(
        &objects,
        corefoundation::callbacks::Policy::from_type_callbacks(),
        false,
    );
    completion.call1(objc::arc::autorelease(array as Id));
    objc::arc::pool_pop(pool);
}

unsafe extern "C" fn get_all_cookies(receiver: Id, _sel: Sel, completion: Id) {
    let Some(completion) = Block::copy(completion) else {
        return;
    };
    if let Some(bridge) = bridge::get() {
        // SAFETY: a cookie store.
        unsafe { warn_if_shared(receiver) };
        bridge.request(json!({ "op": "cookies-get" }), Pending::Cookies(completion));
        return;
    }
    let Some(engine) = engine::get() else {
        engine::defer(move || completion.call1(empty_array()));
        return;
    };
    let data = Box::into_raw(Box::new(completion)) as Ptr;
    // SAFETY: the engine's cookie manager; the callback takes the box back.
    unsafe {
        (engine.api.webkit_cookie_manager_get_all_cookies)(
            cookie_manager(receiver, engine),
            std::ptr::null_mut(),
            Some(all_cookies_ready),
            data,
        )
    };
}

/// A pending add or delete: the cookie to free and the handler to call.
struct Change {
    soup: usize,
    completion: Option<Block>,
    adding: bool,
    _changing: Changing,
}

unsafe extern "C" fn change_ready(source: Ptr, result: Ptr, data: Ptr) {
    // SAFETY: the box `change_cookie` leaked for this call.
    let change = unsafe { Box::from_raw(data as *mut Change) };
    let Some(engine) = engine::get() else {
        return;
    };
    let api = engine.api;
    let mut error = std::ptr::null_mut();
    // SAFETY: the manager and result this callback was invoked with.
    unsafe {
        match change.adding {
            true => (api.webkit_cookie_manager_add_cookie_finish)(source, result, &mut error),
            false => (api.webkit_cookie_manager_delete_cookie_finish)(source, result, &mut error),
        };
        if let Some((_, message)) = wpe::take_error(api, error) {
            engine::warn_once(&format!("changing a cookie failed: {message}"));
        }
        (api.soup_cookie_free)(change.soup as Ptr);
    }
    if let Some(completion) = change.completion.filter(|_| !engine::exiting()) {
        let pool = objc::arc::pool_push();
        completion.call0();
        objc::arc::pool_pop(pool);
    }
}

fn change_cookie(store: Id, cookie: Id, completion: Id, adding: bool) {
    let completion = Block::copy(completion);
    if let Some(bridge) = bridge::get().filter(|_| !cookie.is_null()) {
        // SAFETY: a cookie store.
        unsafe { warn_if_shared(store) };
        // SAFETY: an `NSHTTPCookie`, checked non-nil above.
        let cookie = unsafe { read_cookie(cookie) };
        let message = json!({
            "op": if adding { "cookie-set" } else { "cookie-delete" },
            "cookie": {
                "name": cookie.name,
                "value": cookie.value,
                "domain": cookie.domain,
                "path": cookie.path,
                "secure": cookie.secure,
                "httpOnly": cookie.http_only,
                "expires": cookie.expires,
            },
        });
        match completion {
            Some(completion) => bridge.request(message, Pending::CookieChange(completion)),
            None => bridge.send(message),
        }
        return;
    }
    let Some(engine) = engine::get().filter(|_| !cookie.is_null()) else {
        if let Some(completion) = completion {
            engine::defer(move || completion.call0());
        }
        return;
    };
    let api = engine.api;
    // SAFETY: an `NSHTTPCookie`, checked non-nil above.
    let soup = unsafe { soup_cookie(api, cookie) };
    if engine::tracing() {
        eprintln!(
            "rosemary: webkit: {} cookie {}",
            if adding { "setting" } else { "deleting" },
            // SAFETY: a live cookie.
            unsafe { wpe::text((api.soup_cookie_get_name)(soup)) }
        );
    }
    let change = Box::into_raw(Box::new(Change {
        soup: soup as usize,
        completion,
        adding,
        _changing: Changing::new(),
    })) as Ptr;
    // SAFETY: the cookie store the message was sent to.
    let manager = unsafe { cookie_manager(store, engine) };
    // SAFETY: the store's manager and a cookie it copies; the callback takes
    // the box back and frees the cookie.
    unsafe {
        match adding {
            true => (api.webkit_cookie_manager_add_cookie)(
                manager,
                soup,
                std::ptr::null_mut(),
                Some(change_ready),
                change,
            ),
            false => (api.webkit_cookie_manager_delete_cookie)(
                manager,
                soup,
                std::ptr::null_mut(),
                Some(change_ready),
                change,
            ),
        }
    }
}

unsafe extern "C" fn set_cookie(receiver: Id, _sel: Sel, cookie: Id, completion: Id) {
    change_cookie(receiver, cookie, completion, true);
}

unsafe extern "C" fn delete_cookie(receiver: Id, _sel: Sel, cookie: Id, completion: Id) {
    change_cookie(receiver, cookie, completion, false);
}

pub fn install() {
    let store = store_class();
    crate::class_methods!(store, {
        "defaultDataStore" => default_data_store, c"@16@0:8";
        "nonPersistentDataStore" => non_persistent_data_store, c"@16@0:8";
        "allWebsiteDataTypes" => all_website_data_types, c"@16@0:8";
    });
    crate::methods!(store, {
        "httpCookieStore" => http_cookie_store, c"@16@0:8";
        "fetchDataRecordsOfTypes:completionHandler:" => fetch_data_records, c"v32@0:8@16@?24";
        "removeDataOfTypes:forDataRecords:completionHandler:" => remove_data_for_records, c"v40@0:8@16@24@?32";
        "removeDataOfTypes:modifiedSince:completionHandler:" => remove_data_modified_since, c"v40@0:8@16@24@?32";
    });

    crate::methods!(record_class(), {
        "displayName" => record_name, c"@16@0:8";
        "dataTypes" => record_types, c"@16@0:8";
    });

    let cookies = cookie_store_class();
    crate::methods!(cookies, {
        "getAllCookies:" => get_all_cookies, c"v24@0:8@?16";
        "setCookie:completionHandler:" => set_cookie, c"v32@0:8@16@?24";
        "deleteCookie:completionHandler:" => delete_cookie, c"v32@0:8@16@?24";
    });
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::os::unix::fs::PermissionsExt;
    use std::time::{Duration, Instant};

    fn cookie(name: &str, http_only: bool) -> Cookie {
        Cookie {
            name: name.to_string(),
            value: "v".to_string(),
            domain: ".example.com".to_string(),
            path: "/".to_string(),
            secure: false,
            http_only,
            // 2100.
            expires: Some(4_102_444_800),
        }
    }

    fn api() -> Option<&'static wpe::Api> {
        crate::bootstrap();
        wpe::api()
            .inspect_err(|why| eprintln!("skipping: {why}"))
            .ok()
    }

    #[test]
    fn http_only_reaches_the_web_view_and_comes_back() {
        let Some(api) = api() else {
            return;
        };
        let pool = objc::arc::pool_push();
        for http_only in [true, false] {
            // SAFETY: a cookie each way, the second freed here.
            unsafe {
                let soup = soup_cookie(api, ns_cookie(&cookie("a", http_only)));
                assert_eq!((api.soup_cookie_get_http_only)(soup) != 0, http_only);
                let back = read_cookie(cookie_object(api, soup));
                assert_eq!(back.http_only, http_only);
                (api.soup_cookie_free)(soup);
            }
        }
        objc::arc::pool_pop(pool);
    }

    #[test]
    fn a_deleted_cookie_is_named_by_the_domain_it_is_stored_under() {
        crate::bootstrap();
        let pool = objc::arc::pool_push();
        for domain in ["www.example.com", ".example.com", "127.0.0.1"] {
            let mut stored = cookie("a", false);
            stored.domain = domain.to_string();
            // SAFETY: the cookie `getAllCookies:` answers, read as a delete reads it.
            let named = unsafe { read_cookie(ns_cookie(&stored)) };
            assert_eq!(named.domain, domain);
        }
        objc::arc::pool_pop(pool);
    }

    #[test]
    fn a_non_persistent_store_shares_nothing_with_the_default_one() {
        crate::bootstrap();
        let pool = objc::arc::pool_push();
        let class = objc::class::ptr(store_class()) as Id;
        // SAFETY: each message is sent with its method's prototype.
        unsafe {
            let default = send!(class, "defaultDataStore"; Id);
            let first = send!(class, "nonPersistentDataStore"; Id);
            let second = send!(class, "nonPersistentDataStore"; Id);
            let cookies = |store: Id| send!(store, "httpCookieStore"; Id);
            assert!(contents_of(default).is_none() && ephemeral_of(cookies(default)).is_none());
            assert_eq!(cookies(first), cookies(first));
            let session = |store: Id| {
                let own = &contents_of(store).expect("its own session").ephemeral;
                assert!(Arc::ptr_eq(own, ephemeral_of(cookies(store)).unwrap()));
                Arc::as_ptr(own)
            };
            assert_ne!(session(first), session(second));
            let configuration = crate::configuration::new_configuration();
            send!(configuration, "setWebsiteDataStore:", first => Id; ());
            assert_eq!(crate::configuration::data_store_of(configuration), first);
            objc::arc::release(configuration);
        }
        objc::arc::pool_pop(pool);
    }

    unsafe extern "C" fn finished(_source: Ptr, result: Ptr, data: Ptr) {
        // SAFETY: the slot `wait` lent, and a result kept past this callback.
        unsafe {
            (wpe::api().unwrap().g_object_ref)(result);
            *(data as *mut Ptr) = result;
        }
    }

    /// The `GAsyncResult` of what `start` starts.
    fn wait(api: &wpe::Api, start: impl FnOnce(Ptr)) -> Ptr {
        let mut result: Ptr = std::ptr::null_mut();
        let slot = &raw mut result;
        start(slot as Ptr);
        let deadline = Instant::now() + Duration::from_secs(20);
        // SAFETY: the default context, on the one thread that uses WebKit.
        while unsafe { slot.read_volatile() }.is_null() {
            assert!(Instant::now() < deadline, "WebKit never answered");
            unsafe { (api.g_main_context_iteration)(std::ptr::null_mut(), 0) };
            std::thread::sleep(Duration::from_millis(1));
        }
        result
    }

    fn add(api: &wpe::Api, manager: Ptr, cookie: &Cookie) {
        // SAFETY: a live manager, and a cookie freed once it has been added.
        unsafe {
            let soup = soup_cookie(api, ns_cookie(cookie));
            let null = std::ptr::null_mut();
            let result = wait(api, |slot| {
                (api.webkit_cookie_manager_add_cookie)(manager, soup, null, Some(finished), slot)
            });
            let error = std::ptr::null_mut();
            assert_ne!(
                (api.webkit_cookie_manager_add_cookie_finish)(manager, result, error),
                0
            );
            (api.g_object_unref)(result);
            (api.soup_cookie_free)(soup);
        }
    }

    /// Each cookie's name and whether it is `HttpOnly`.
    fn all(api: &wpe::Api, manager: Ptr) -> Vec<(String, bool)> {
        let mut found = Vec::new();
        // SAFETY: a live manager, whose answer is this call's to free; the few
        // cookies are left to the end of the test.
        unsafe {
            let null = std::ptr::null_mut();
            let result = wait(api, |slot| {
                (api.webkit_cookie_manager_get_all_cookies)(manager, null, Some(finished), slot)
            });
            let error = std::ptr::null_mut();
            let mut node =
                (api.webkit_cookie_manager_get_all_cookies_finish)(manager, result, error);
            while !node.is_null() {
                let cookie = (*node).data;
                found.push((
                    wpe::text((api.soup_cookie_get_name)(cookie)),
                    (api.soup_cookie_get_http_only)(cookie) != 0,
                ));
                node = (*node).next;
            }
            (api.g_object_unref)(result);
        }
        found
    }

    #[test]
    fn a_clear_reaches_back_to_its_date_and_takes_every_cookie() {
        const COOKIES: c_uint = wpe::WEBSITE_DATA_COOKIES | wpe::WEBSITE_DATA_DEVICE_ID_HASH_SALT;
        const CACHE: c_uint = wpe::WEBSITE_DATA_DISK_CACHE;
        let both = wpe::WEBSITE_DATA_COOKIES | CACHE;
        assert_eq!(clearings(both, 0.0, 100.0), [(COOKIES | CACHE, 0)]);
        let since = [(COOKIES, 0), (CACHE, 10_000_000)];
        assert_eq!(clearings(both, 90.0, 100.0), since);
        // Never 0, which would be everything.
        assert_eq!(clearings(CACHE, 100.0, 100.0), [(CACHE, 1)]);
        assert!(clearings(both, 101.0, 100.0).is_empty());
    }

    #[test]
    fn a_set_of_types_names_what_webkit_keeps() {
        crate::bootstrap();
        let pool = objc::arc::pool_push();
        let class = objc::class::ptr(store_class()) as Id;
        // SAFETY: a class method with no arguments, and the set it answers.
        unsafe {
            let all = send!(class, "allWebsiteDataTypes"; Id);
            let expected = DATA_TYPES.iter().fold(0, |flags, (_, flag)| flags | flag);
            assert_eq!(flags_of(all), expected);
            let cookies = type_set(wpe::WEBSITE_DATA_COOKIES);
            assert_eq!(flags_of(cookies), wpe::WEBSITE_DATA_COOKIES);
        }
        objc::arc::pool_pop(pool);
    }

    const STEP: &str = "ROSEMARY_TEST_WEBSITE_DATA_STEP";
    thread_local! {
        static ANSWER: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    }

    unsafe extern "C" fn answered(_: *mut engine::HostBlock<()>, answer: Id) {
        ANSWER.set(objc::arc::retain(answer) as usize);
    }

    unsafe extern "C" fn done(_: *mut engine::HostBlock<()>) {
        ANSWER.set(1);
    }

    /// The retained object a completion handler was called with, or 1.
    fn answer() -> usize {
        let engine = engine::get().expect("WPE WebKit must start");
        let deadline = Instant::now() + Duration::from_secs(20);
        loop {
            // SAFETY: the default context, on the thread WPE runs on.
            unsafe { (engine.api.g_main_context_iteration)(std::ptr::null_mut(), 0) };
            engine::run_deferred();
            match ANSWER.take() {
                0 => assert!(Instant::now() < deadline, "no answer"),
                answer => return answer,
            }
            std::thread::sleep(Duration::from_millis(1));
        }
    }

    /// One run of a program, as a guest writes it.
    fn run_step(step: &str) {
        crate::bootstrap();
        let _pool = objc::arc::pool_push();
        // SAFETY: each message is sent with its method's prototype.
        unsafe {
            let stores = objc::class::ptr(store_class()) as Id;
            let store = send!(stores, "defaultDataStore"; Id);
            let cookies = send!(store, "httpCookieStore"; Id);
            let all = send!(stores, "allWebsiteDataTypes"; Id);
            let done = engine::host_block(done as *const std::ffi::c_void, ());
            let answered = engine::host_block(answered as *const std::ffi::c_void, ());
            let names = || {
                send!(cookies, "getAllCookies:", answered => Id; ());
                let mut names: Vec<String> = foundation::elements_of(answer() as Id)
                    .unwrap()
                    .into_iter()
                    .map(|cookie| engine::text_of(send!(cookie as Id, "name"; Id)))
                    .collect();
                names.sort();
                names
            };
            let clear = |date: Id| {
                send!(store, "removeDataOfTypes:modifiedSince:completionHandler:",
                    all => Id, date => Id, done => Id; ());
            };
            let set = |name: &str, domain: &str| {
                let mut login = cookie(name, true);
                login.domain = domain.to_string();
                send!(cookies, "setCookie:completionHandler:",
                    ns_cookie(&login) => Id, done => Id; ());
            };
            match step {
                "log in" => {
                    set("one", ".example.com");
                    answer();
                    set("two", ".example.org");
                    answer();
                    assert_eq!(names(), ["one", "two"]);
                }
                "still in" => assert_eq!(names(), ["one", "two"]),
                "out" => assert!(names().is_empty()),
                "clear" => {
                    clear(foundation::timer::date_since_1970(0.0));
                    answer();
                    assert!(names().is_empty());
                }
                "clear and quit" => clear(foundation::timer::date_since_1970(1.0)),
                "remove one, then the rest" => {
                    let fetch = || {
                        send!(store, "fetchDataRecordsOfTypes:completionHandler:",
                            all => Id, answered => Id; ());
                        answer() as Id
                    };
                    let records = fetch();
                    let list = foundation::elements_of(records).unwrap();
                    let one = list.into_iter().map(|record| record as Id).find(|record| {
                        engine::text_of(send!(*record, "displayName"; Id)) == "example.com"
                    });
                    let one = one.expect("a record for the site");
                    let types = flags_of(send!(one, "dataTypes"; Id));
                    assert_ne!(types & wpe::WEBSITE_DATA_COOKIES, 0);
                    let remove = |records: Id| {
                        send!(store, "removeDataOfTypes:forDataRecords:completionHandler:",
                            all => Id, records => Id, done => Id; ());
                        answer();
                    };
                    remove(autoreleased_array(&[one as CFTypeRef]));
                    assert_eq!(names(), ["two"]);
                    remove(fetch());
                    assert!(names().is_empty());
                }
                step => panic!("no step {step}"),
            }
        }
        darwin::exit::finalize(0);
        std::process::exit(0);
    }

    /// Each step is a process, so what one leaves is what a restart finds.
    #[test]
    #[ignore = "starts WPE WebKit and a private compositor; run alone"]
    fn a_logout_removes_a_login_for_good() {
        if let Ok(step) = std::env::var(STEP) {
            run_step(&step);
        }
        let home =
            std::env::temp_dir().join(format!("rosemary-website-data-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&home);
        std::fs::create_dir_all(&home).unwrap();
        let steps = [
            "log in",
            "still in",
            "clear",
            "out",
            "log in",
            "remove one, then the rest",
            "out",
            "log in",
            "clear and quit",
            "out",
        ];
        for step in steps {
            let status = std::process::Command::new(std::env::current_exe().unwrap())
                .args(["--ignored", "--nocapture", "--exact"])
                .arg("data_store::tests::a_logout_removes_a_login_for_good")
                .env(STEP, step)
                .env("HOME", &home)
                .env_remove("ROSEMARY_PREFIX")
                .status()
                .unwrap();
            assert!(status.success(), "{step}");
        }
        std::fs::remove_dir_all(&home).unwrap();
    }

    #[test]
    #[ignore = "starts WPE WebKit's network process; run alone"]
    fn web_view_cookies_are_kept_and_a_private_views_are_not() {
        let api = api().expect("WPE WebKit");
        let pool = objc::arc::pool_push();
        let root = std::env::temp_dir().join(format!("secrets2-webkit-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let (data, cache) = (root.join("data"), root.join("cache"));
        let open = || engine::persistent_session(api, &data, &cache).unwrap();
        // SAFETY: sessions this test owns.
        let manager = |session| unsafe { (api.webkit_network_session_get_cookie_manager)(session) };

        let first = open();
        add(api, manager(first), &cookie("kept", true));
        engine::unref(api, first as usize);

        let private = Ephemeral::default();
        add(
            api,
            manager(private.session(api)),
            &cookie("private", false),
        );
        let named = |name: &str, http_only| vec![(name.to_string(), http_only)];
        assert_eq!(
            all(api, manager(private.session(api))),
            named("private", false)
        );

        let second = open();
        assert_eq!(all(api, manager(second)), named("kept", true));
        engine::unref(api, second as usize);

        for file in std::fs::read_dir(&data).unwrap().map(Result::unwrap) {
            if file
                .file_name()
                .to_string_lossy()
                .starts_with("cookies.sqlite")
            {
                assert_eq!(file.metadata().unwrap().permissions().mode() & 0o777, 0o600);
            }
        }
        drop(private);
        objc::arc::pool_pop(pool);
        std::fs::remove_dir_all(&root).unwrap();
    }
}
