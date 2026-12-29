#![allow(non_snake_case)]

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::Mutex;

use corefoundation::base::CFTypeRef;
use prefix::shared_file::{Edit, SharedFile};

/// `OSStatus`, in the values these calls answer with.
pub(crate) type OSStatus = i32;
pub(crate) const SUCCESS: OSStatus = 0;
/// `errSecItemNotFound`.
pub(crate) const ITEM_NOT_FOUND: OSStatus = -25300;
/// `errSecDuplicateItem`.
pub(crate) const DUPLICATE_ITEM: OSStatus = -25299;
/// `errSecParam`.
pub(crate) const PARAM: OSStatus = -50;
/// `errSecIO`: the store could not be read or written.
const IO: OSStatus = -36;

/// The attribute names a query is built from, as their documented string
/// values.
///
/// The values matter and are not the symbol names: `kSecClass` is the string
/// `"class"`, and a caller that builds its query dictionary by hand - or reads
/// one back - uses the string. Published as data as well, because each is a
/// `CFStringRef` **variable**: unbound it binds to zero and the guest's
/// `CFDictionarySetValue` key is address zero.
pub const KEYS: &[(&str, &str)] = &[
    ("_kSecClass", "class"),
    ("_kSecClassGenericPassword", "genp"),
    ("_kSecClassInternetPassword", "inet"),
    ("_kSecAttrService", "svce"),
    ("_kSecAttrAccount", "acct"),
    ("_kSecAttrServer", "srvr"),
    ("_kSecAttrProtocol", "ptcl"),
    ("_kSecAttrProtocolFTPProxy", "ftpx"),
    ("_kSecAttrProtocolHTTPProxy", "htpx"),
    ("_kSecAttrProtocolHTTPSProxy", "htsx"),
    ("_kSecAttrPort", "port"),
    ("_kSecAttrPath", "path"),
    ("_kSecAttrLabel", "labl"),
    ("_kSecAttrAccessible", "pdmn"),
    ("_kSecAttrAccessibleAfterFirstUnlock", "ck"),
    ("_kSecAttrAccessibleWhenUnlocked", "ak"),
    ("_kSecValueData", "v_Data"),
    ("_kSecReturnData", "r_Data"),
    ("_kSecReturnAttributes", "r_Attributes"),
    ("_kSecMatchLimit", "m_Limit"),
    ("_kSecMatchLimitOne", "m_LimitOne"),
    ("_kSecMatchLimitAll", "m_LimitAll"),
    ("_kSecReturnRef", "r_Ref"),
    ("_kSecReturnPersistentRef", "r_PersistentRef"),
    ("_kSecAttrComment", "icmt"),
    ("_kSecAttrDescription", "desc"),
    ("_kSecKeyAlgorithmRSAEncryptionRaw", "algid:encrypt:RSA:raw"),
    ("_kSecTransformInputAttributeName", "INPUT"),
    // Item, key and code-signing dictionary keys.
    ("_kSecAttrAccessControl", "accc"),
    ("_kSecAttrAccessGroup", "agrp"),
    ("_kSecAttrAccessibleAfterFirstUnlockThisDeviceOnly", "cku"),
    ("_kSecAttrAccessibleWhenUnlockedThisDeviceOnly", "aku"),
    ("_kSecAttrApplicationLabel", "klbl"),
    ("_kSecAttrApplicationTag", "atag"),
    ("_kSecAttrCanSign", "sign"),
    ("_kSecAttrCreationDate", "cdat"),
    ("_kSecAttrIsPermanent", "perm"),
    ("_kSecAttrKeySizeInBits", "bsiz"),
    ("_kSecAttrKeyType", "type"),
    ("_kSecAttrKeyTypeECSECPrimeRandom", "73"),
    ("_kSecAttrModificationDate", "mdat"),
    ("_kSecAttrSynchronizable", "sync"),
    ("_kSecAttrTokenID", "tkid"),
    ("_kSecAttrTokenIDSecureEnclave", "com.apple.setoken"),
    ("_kSecAttrType", "type"),
    ("_kSecCFErrorResourceAltered", "SecCSResourceAltered"),
    ("_kSecCFErrorResourceMissing", "SecCSResourceMissing"),
    ("_kSecClassCertificate", "cert"),
    ("_kSecClassIdentity", "idnt"),
    ("_kSecClassKey", "keys"),
    ("_kSecCodeInfoCertificates", "certificates"),
    ("_kSecCodeInfoMainExecutable", "main-executable"),
    ("_kSecCodeInfoPList", "info-plist"),
    ("_kSecCodeInfoUnique", "unique"),
    ("_kSecCodeSignerEntitlements", "entitlements"),
    ("_kSecCodeSignerFlags", "flags"),
    ("_kSecCodeSignerIdentity", "signer"),
    ("_kSecGuestAttributeAudit", "audit"),
    ("_kSecGuestAttributeDynamicCode", "dynamicCode"),
    (
        "_kSecGuestAttributeDynamicCodeInfoPlist",
        "dynamicCodeInfoPlist",
    ),
    ("_kSecGuestAttributePid", "pid"),
    (
        "_kSecKeyAlgorithmECDSASignatureDigestX962SHA1",
        "algid:sign:ECDSA:digest-X962:SHA1",
    ),
    (
        "_kSecKeyAlgorithmECDSASignatureDigestX962SHA256",
        "algid:sign:ECDSA:digest-X962:SHA256",
    ),
    (
        "_kSecKeyAlgorithmECDSASignatureDigestX962SHA384",
        "algid:sign:ECDSA:digest-X962:SHA384",
    ),
    (
        "_kSecKeyAlgorithmECDSASignatureDigestX962SHA512",
        "algid:sign:ECDSA:digest-X962:SHA512",
    ),
    (
        "_kSecKeyAlgorithmECDSASignatureMessageX962SHA256",
        "algid:sign:ECDSA:message-X962:SHA256",
    ),
    (
        "_kSecKeyAlgorithmRSASignatureDigestPKCS1v15SHA1",
        "algid:sign:RSA:digest-PKCS1v15:SHA1",
    ),
    (
        "_kSecKeyAlgorithmRSASignatureDigestPKCS1v15SHA256",
        "algid:sign:RSA:digest-PKCS1v15:SHA256",
    ),
    (
        "_kSecKeyAlgorithmRSASignatureDigestPKCS1v15SHA384",
        "algid:sign:RSA:digest-PKCS1v15:SHA384",
    ),
    (
        "_kSecKeyAlgorithmRSASignatureDigestPKCS1v15SHA512",
        "algid:sign:RSA:digest-PKCS1v15:SHA512",
    ),
    (
        "_kSecKeyAlgorithmRSASignatureDigestPSSSHA256",
        "algid:sign:RSA:digest-PSS:SHA256:SHA256:32",
    ),
    (
        "_kSecKeyAlgorithmRSASignatureDigestPSSSHA384",
        "algid:sign:RSA:digest-PSS:SHA384:SHA384:48",
    ),
    (
        "_kSecKeyAlgorithmRSASignatureDigestPSSSHA512",
        "algid:sign:RSA:digest-PSS:SHA512:SHA512:64",
    ),
    ("_kSecKeyAlgorithmRSASignatureRaw", "algid:sign:RSA:raw"),
    ("_kSecPrivateKeyAttrs", "private"),
    ("_kSecReturnPersistentRef", "r_PersistentRef"),
    ("_kSecUseAuthenticationContext", "u_AuthCtx"),
    ("_kSecUseDataProtectionKeychain", "nleg"),
    ("_kSecValueRef", "v_Ref"),
];

const INTERNET_PASSWORD: &str = "inet";

/// Where an internet password is for: server, protocol, port and path.
const PLACE: [&str; 4] = ["srvr", "ptcl", "port", "path"];

/// What identifies an item: its class, its service and its account, and for an
/// internet password its [`PLACE`] too.
///
/// Not the whole attribute set. Apple's primary key is these, and an item that
/// matched on more would be one a caller could never find again after storing
/// it with a label it did not repeat.
#[derive(Clone, Debug, Default, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) struct Identity {
    class: String,
    pub(crate) service: String,
    pub(crate) account: String,
    /// Empty text for what the item was stored without.
    place: [String; PLACE.len()],
}

impl Identity {
    pub(crate) fn generic(service: String, account: String) -> Self {
        Self {
            class: "genp".to_string(),
            service,
            account,
            place: Default::default(),
        }
    }
}

/// The items a dictionary names. A part of the identity it leaves out matches
/// any item, as Apple's does.
#[derive(Clone, Default)]
struct Query {
    class: String,
    service: Option<String>,
    account: Option<String>,
    place: [Option<String>; PLACE.len()],
    /// `kSecMatchLimit`, or `None` where the dictionary does not say: one item
    /// for a lookup, every item for a change.
    limit: Option<usize>,
}

impl Query {
    fn matches(&self, item: &Identity) -> bool {
        let named = [&self.service, &self.account];
        let have = [&item.service, &item.account];
        self.class == item.class
            && (named.into_iter().chain(&self.place))
                .zip(have.into_iter().chain(&item.place))
                .all(|(wanted, have)| wanted.as_ref().is_none_or(|wanted| wanted == have))
    }

    /// Whether a change may act on what this matches: not where it names nothing
    /// but a class.
    ///
    /// FIXME (ACCURACY): macOS changes every such item the caller may use. The
    /// file is shared by every program and does not say whose an item is, so
    /// here that would reach the others' too.
    fn narrows(&self) -> bool {
        let named = [&self.service, &self.account];
        named.into_iter().chain(&self.place).any(Option::is_some)
    }

    fn identity(self) -> Identity {
        Identity {
            class: self.class,
            service: self.service.unwrap_or_default(),
            account: self.account.unwrap_or_default(),
            place: self.place.map(Option::unwrap_or_default),
        }
    }
}

type Items = BTreeMap<Identity, Vec<u8>>;
type Store = SharedFile<Items>;

const fn new_store() -> Store {
    SharedFile::new(Items::new(), parse, write, false)
}

static ITEMS: Mutex<Store> = Mutex::new(new_store());

fn items() -> std::sync::MutexGuard<'static, Store> {
    ITEMS.lock().unwrap_or_else(|e| e.into_inner())
}

/// The first generic password matching the names given; `None` matches any.
pub(crate) fn find_generic(
    service: Option<&str>,
    account: Option<&str>,
) -> Option<(Identity, Vec<u8>)> {
    let mut store = items();
    store.refresh(&store_path(), true);
    store
        .contents
        .iter()
        .find(|(identity, _)| {
            identity.class == "genp"
                && service.is_none_or(|service| identity.service == service)
                && account.is_none_or(|account| identity.account == account)
        })
        .map(|(identity, value)| (identity.clone(), value.clone()))
}

/// Store `value`, or `false` if there is an item of that identity or the store
/// could not be written.
pub(crate) fn add(identity: Identity, value: Vec<u8>) -> bool {
    insert(&mut items(), &store_path(), identity, value) == SUCCESS
}

/// Delete the item, or `false` if there is none.
pub(crate) fn remove(identity: &Identity) -> bool {
    let status = change(&mut items(), &store_path(), |items| {
        match items.remove(identity) {
            Some(_) => SUCCESS,
            None => ITEM_NOT_FOUND,
        }
    });
    status == SUCCESS
}

fn store_path() -> PathBuf {
    foundation::host_home_directory().join("Library/Keychains/rosemary-items.tsv")
}

/// Tab-separated, with the value hex-encoded.
///
/// Hex rather than raw bytes because the value is a `CFData` and may hold
/// anything, including a tab, a newline or a zero - and the fields before it
/// are the identity, which must stay readable for the file to be debuggable.
///
/// A line has either class, service and account as they are, or those and the
/// [`PLACE`] with [`escape`] applied. The short form is all older builds know.
fn parse(bytes: &[u8]) -> Option<Items> {
    let text = std::str::from_utf8(bytes).ok()?;
    // Each line was written with its newline: one without is cut short, and
    // its value may still be valid hex.
    if !text.is_empty() && !text.ends_with('\n') {
        return None;
    }
    text.lines()
        .map(|line| {
            let fields: Vec<&str> = line.split('\t').collect();
            let (identity, value) = match fields[..] {
                [class, service, account, value] => (
                    Identity {
                        class: class.to_string(),
                        service: service.to_string(),
                        account: account.to_string(),
                        ..Identity::default()
                    },
                    value,
                ),
                [class, service, account, server, protocol, port, path, value] => (
                    Identity {
                        class: unescape(class),
                        service: unescape(service),
                        account: unescape(account),
                        place: [server, protocol, port, path].map(unescape),
                    },
                    value,
                ),
                _ => return None,
            };
            Some((identity, from_hex(value)?))
        })
        .collect()
}

fn write(items: &Items) -> Vec<u8> {
    let mut text = String::new();
    for (identity, value) in items {
        let Identity {
            class,
            service,
            account,
            place,
        } = identity;
        let named = [class, service, account];
        let short = place.iter().all(String::is_empty)
            && !named.iter().any(|field| field.contains(['\t', '\n']));
        if short {
            for field in named {
                text.push_str(field);
                text.push('\t');
            }
        } else {
            for field in named.into_iter().chain(place) {
                text.push_str(&escape(field));
                text.push('\t');
            }
        }
        text.push_str(&to_hex(value));
        text.push('\n');
    }
    text.into_bytes()
}

fn escape(field: &str) -> String {
    field
        .replace('%', "%25")
        .replace('\t', "%09")
        .replace('\n', "%0A")
}

fn unescape(field: &str) -> String {
    corefoundation::url::percent_decode(field, &[])
}

/// Save what `change` makes of the items, if it answers [`SUCCESS`].
fn change(store: &mut Store, path: &Path, change: impl FnOnce(&mut Items) -> OSStatus) -> OSStatus {
    let mut status = SUCCESS;
    let saved = store.update(path, |items| {
        status = change(items);
        match status {
            SUCCESS => Edit::Write,
            _ => Edit::Keep,
        }
    });
    match saved {
        Ok(()) => status,
        Err(error) => {
            eprintln!("rosemary: keychain: {error}");
            IO
        }
    }
}

fn insert(store: &mut Store, path: &Path, identity: Identity, data: Vec<u8>) -> OSStatus {
    change(store, path, |items| {
        if items.contains_key(&identity) {
            return DUPLICATE_ITEM;
        }
        items.insert(identity, data);
        SUCCESS
    })
}

type Found<'a> = Vec<(&'a Identity, &'a Vec<u8>)>;

/// The items `query` names, of which there is at least one.
fn find<'a>(store: &'a mut Store, path: &Path, query: &Query) -> Result<Found<'a>, OSStatus> {
    store.refresh(path, true);
    if !store.current {
        return Err(IO);
    }
    let found: Found = store
        .contents
        .iter()
        .filter(|(identity, _)| query.matches(identity))
        .take(query.limit.unwrap_or(1))
        .collect();
    match found.is_empty() {
        true => Err(ITEM_NOT_FOUND),
        false => Ok(found),
    }
}

fn delete(store: &mut Store, path: &Path, query: &Query) -> OSStatus {
    change(store, path, |items| {
        if !query.narrows() {
            return ITEM_NOT_FOUND;
        }
        let before = items.len();
        let mut left = query.limit.unwrap_or(usize::MAX);
        items.retain(|identity, _| {
            let remove = left > 0 && query.matches(identity);
            left -= usize::from(remove);
            !remove
        });
        match items.len() == before {
            true => ITEM_NOT_FOUND,
            false => SUCCESS,
        }
    })
}

fn update(store: &mut Store, path: &Path, query: &Query, data: &[u8]) -> OSStatus {
    change(store, path, |items| {
        if !query.narrows() {
            return ITEM_NOT_FOUND;
        }
        let mut status = ITEM_NOT_FOUND;
        let named = items
            .iter_mut()
            .filter(|(identity, _)| query.matches(identity));
        for (_, value) in named.take(query.limit.unwrap_or(usize::MAX)) {
            *value = data.to_vec();
            status = SUCCESS;
        }
        status
    })
}

fn to_hex(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

fn from_hex(text: &str) -> Option<Vec<u8>> {
    if !text.len().is_multiple_of(2) || !text.is_ascii() {
        return None;
    }
    (0..text.len())
        .step_by(2)
        .map(|i| u8::from_str_radix(&text[i..i + 2], 16).ok())
        .collect()
}

/// The object at `key` in `query`, or null.
///
/// # Safety
///
/// `query` must be null or a `CFDictionary`.
unsafe fn object(query: CFTypeRef, key: &str) -> CFTypeRef {
    let name = foundation::string::from_str(key);
    // SAFETY: the caller's obligation for `query`; `name` is a live string.
    let value = unsafe { corefoundation::api::CFDictionaryGetValue(query, name as CFTypeRef) };
    // SAFETY: a fresh string this call owns.
    unsafe { corefoundation::api::CFRelease(name as CFTypeRef) };
    value
}

/// The value at `key` in `query`, as text: a string, or data holding one in
/// UTF-8, which Apple's keychain takes for the same name. Anything else is a
/// parameter error, since reading it as empty would make every such item one.
///
/// # Safety
///
/// `query` must be null or a `CFDictionary`.
unsafe fn attribute(query: CFTypeRef, key: &str) -> Result<Option<String>, OSStatus> {
    let value = unsafe { object(query, key) };
    if value.is_null() {
        return Ok(None);
    }
    // SAFETY: a live object; `None` for anything but data.
    if let Some(data) = unsafe { corefoundation::collections::data(value) } {
        return String::from_utf8(data.clone()).map(Some).map_err(|_| PARAM);
    }
    let string = objc::class::lookup(c"NSString").ok_or(PARAM)?;
    // SAFETY: a live object.
    if !unsafe { corefoundation::base::is_kind_of(value, string) } {
        return Err(PARAM);
    }
    // SAFETY: as above, and a string.
    let bytes = unsafe { foundation::string::bytes(value as objc::object::Id) };
    Ok(Some(String::from_utf8_lossy(&bytes).into_owned()))
}

/// The attributes in a query that say how to look, where, or what to do with
/// what is found, besides those that begin with `r_` or `u_`. None of them
/// tells one of this store's items from another.
const NO_CONDITION: [&str; 8] = [
    "class",
    "v_Data",
    "m_Limit",
    "m_SearchList",
    "agrp",
    "pdmn",
    "sync",
    "nleg",
];

/// Whether `query` has a condition on something this store does not keep, such
/// as a label.
///
/// # Safety
///
/// `query` must be null or a `CFDictionary`.
unsafe fn has_unknown_condition(query: CFTypeRef) -> bool {
    // SAFETY: the caller's obligation.
    let Some(contents) = (unsafe { corefoundation::collections::dictionary(query) }) else {
        return false;
    };
    contents.entries().iter().any(|(key, _)| {
        // SAFETY: a live key, read as a string.
        let key = unsafe { foundation::string::bytes(*key as objc::object::Id) };
        let key = String::from_utf8_lossy(&key);
        let known = ["svce", "acct"].iter().chain(&PLACE).chain(&NO_CONDITION);
        !key.starts_with("r_") && !key.starts_with("u_") && !known.into_iter().any(|k| *k == key)
    })
}

/// What `query` asks for, or a parameter error: no class, which Apple requires,
/// a name that is not text, or a limit that is none.
///
/// # Safety
///
/// `query` must be null or a `CFDictionary`.
unsafe fn query_of(query: CFTypeRef) -> Result<Query, OSStatus> {
    let class = unsafe { attribute(query, "class") }?.ok_or(PARAM)?;
    let mut place: [Option<String>; PLACE.len()] = Default::default();
    if class == INTERNET_PASSWORD {
        for (part, key) in place.iter_mut().zip(PLACE) {
            // The port is a number.
            // SAFETY: the caller's obligation; `None` for any other object.
            *part = match unsafe { corefoundation::collections::number(object(query, key)) } {
                Some(number) => Some(number.as_i64().to_string()),
                None => unsafe { attribute(query, key) }?,
            };
        }
    }
    // A condition that cannot be checked must not widen what a change reaches:
    // deleting "the item with this label" is not deleting them all. There an
    // absent part is one the item was stored without.
    let absent = unsafe { has_unknown_condition(query) }.then(String::new);
    let limit = unsafe { object(query, "m_Limit") };
    let limit = match limit.is_null() {
        true => None,
        // SAFETY: a live object.
        false => Some(unsafe { limit_of(limit) }.ok_or(PARAM)?),
    };
    Ok(Query {
        class,
        service: unsafe { attribute(query, "svce") }?.or(absent.clone()),
        account: unsafe { attribute(query, "acct") }?.or(absent),
        place,
        limit,
    })
}

/// A `kSecMatchLimit`: a number of items, or one of its two constants.
///
/// # Safety
///
/// `value` must be an object this runtime allocated.
unsafe fn limit_of(value: CFTypeRef) -> Option<usize> {
    // SAFETY: the caller's obligation; `None` for any other object.
    if let Some(number) = unsafe { corefoundation::collections::number(value) } {
        return usize::try_from(number.as_i64()).ok().filter(|n| *n > 0);
    }
    // SAFETY: as above; empty for anything but a string.
    match &unsafe { foundation::string::bytes(value as objc::object::Id) }[..] {
        b"m_LimitOne" => Some(1),
        b"m_LimitAll" => Some(usize::MAX),
        _ => None,
    }
}

/// Whether a `kSecReturn...` key in `query` is true.
///
/// # Safety
///
/// `query` must be null or a `CFDictionary`.
unsafe fn asks(query: CFTypeRef, key: &str) -> bool {
    let value = unsafe { object(query, key) };
    value == corefoundation::collections::boolean(true)
        // SAFETY: whatever the caller stored; `None` for anything but a number.
        || unsafe { corefoundation::collections::number(value) }.is_some_and(|n| n.as_i64() != 0)
}

/// An item's attributes, with its value under `kSecValueData` if there is one.
///
/// FIXME (ACCURACY): only what the store keeps: no label, dates or
/// accessibility.
fn attributes(identity: &Identity, value: Option<&Vec<u8>>) -> CFTypeRef {
    let string = |text: &str| foundation::string::from_str(text) as CFTypeRef;
    let named = [
        ("class", &identity.class),
        ("svce", &identity.service),
        ("acct", &identity.account),
    ];
    let mut pairs: Vec<(CFTypeRef, CFTypeRef)> = named
        .into_iter()
        .chain(PLACE.into_iter().zip(&identity.place))
        .filter(|(_, text)| !text.is_empty())
        .map(|(key, text)| {
            let value = match text.parse() {
                Ok(port) if key == "port" => corefoundation::collections::new_number(
                    corefoundation::collections::Number::Integer(port),
                ),
                _ => string(text),
            };
            (string(key), value)
        })
        .collect();
    if let Some(value) = value {
        let data = corefoundation::collections::new_data(value.clone());
        pairs.push((string("v_Data"), data));
    }
    let dictionary = corefoundation::collections::new_dictionary(
        &pairs,
        corefoundation::callbacks::Policy::from_key_callbacks(),
        corefoundation::callbacks::Policy::from_type_callbacks(),
        false,
    );
    for (key, value) in pairs {
        // SAFETY: the dictionary retained both; these are this call's own.
        unsafe {
            corefoundation::api::CFRelease(key);
            corefoundation::api::CFRelease(value);
        }
    }
    dictionary
}

/// The bytes of the `kSecValueData` in `query`, if it has one.
///
/// # Safety
///
/// `query` must be null or a `CFDictionary`.
unsafe fn value_data(query: CFTypeRef) -> Option<Vec<u8>> {
    let value = unsafe { object(query, "v_Data") };
    if value.is_null() {
        return None;
    }
    // A `CFData` or a string, and **type-checked** rather than read as bytes on
    // the strength of the key it was under. `CFDataGetLength` on an object that
    // is not a `CFData` reads a length out of another type's field, and the
    // first thing done with a length is to allocate it: the failure is
    // `memory allocation of 140733193388032 bytes failed`, in this runtime,
    // nowhere near the call that passed the wrong object.
    //
    // SAFETY: the caller's obligation; both accessors answer `None` for an
    // object of the wrong class.
    if let Some(data) = unsafe { corefoundation::collections::data(value) } {
        return Some(data.clone());
    }
    // SAFETY: as above - answers empty for anything that is not a string.
    let text = unsafe { foundation::string::bytes(value as objc::object::Id) };
    (!text.is_empty()).then_some(text)
}

/// `OSStatus SecItemAdd(CFDictionaryRef attributes, CFTypeRef *result)`.
///
/// `errSecDuplicateItem` for an identity already stored, which is Apple's
/// answer and the one a caller branches on to decide between `SecItemAdd` and
/// `SecItemUpdate`.
///
/// # Safety
///
/// `attributes` is null or a `CFDictionary`; `result` is null or writable.
pub unsafe extern "C" fn SecItemAdd(attributes: CFTypeRef, result: *mut CFTypeRef) -> OSStatus {
    if !result.is_null() {
        // Nothing is returned: `kSecReturnData` on an *add* asks for the item
        // back, and this store has nothing to say about it that the caller did
        // not just provide.
        unsafe { result.write(std::ptr::null_mut()) };
    }
    if attributes.is_null() {
        return PARAM;
    }
    let identity = match unsafe { query_of(attributes) } {
        Ok(query) => query.identity(),
        Err(status) => return status,
    };
    let Some(data) = (unsafe { value_data(attributes) }) else {
        return PARAM;
    };
    insert(&mut items(), &store_path(), identity, data)
}

/// `OSStatus SecItemCopyMatching(CFDictionaryRef query, CFTypeRef *result)`.
///
/// `kSecReturnData` alone answers an item's data, and `kSecReturnAttributes` a
/// dictionary, which holds the data too where both are asked for; neither
/// answers only the status. A `kSecMatchLimit` above one makes it an array.
///
/// There is no `SecKeychainItemRef` here and no call takes a persistent
/// reference, so asking for either is a parameter error.
///
/// # Safety
///
/// As [`SecItemAdd`].
pub unsafe extern "C" fn SecItemCopyMatching(query: CFTypeRef, result: *mut CFTypeRef) -> OSStatus {
    // SAFETY: the caller's obligation.
    unsafe { copy_matching(&mut items(), &store_path(), query, result) }
}

/// # Safety
///
/// As [`SecItemAdd`].
unsafe fn copy_matching(
    store: &mut Store,
    path: &Path,
    query: CFTypeRef,
    result: *mut CFTypeRef,
) -> OSStatus {
    if !result.is_null() {
        unsafe { result.write(std::ptr::null_mut()) };
    }
    if query.is_null() {
        return PARAM;
    }
    let wanted = match unsafe { query_of(query) } {
        Ok(wanted) => wanted,
        Err(status) => return status,
    };
    let (data, dictionary) = unsafe { (asks(query, "r_Data"), asks(query, "r_Attributes")) };
    let reference = unsafe { asks(query, "r_Ref") || asks(query, "r_PersistentRef") };
    if reference && !result.is_null() {
        return PARAM;
    }
    let found = match find(store, path, &wanted) {
        Ok(found) => found,
        Err(status) => return status,
    };
    if result.is_null() || !(data || dictionary) {
        // A query that asks for nothing back is asking only whether the item
        // is there, which it is.
        return SUCCESS;
    }
    let mut objects = found.into_iter().map(|(identity, value)| match dictionary {
        true => attributes(identity, data.then_some(value)),
        false => corefoundation::collections::new_data(value.clone()),
    });
    let object = if wanted.limit.unwrap_or(1) == 1 {
        objects.next().expect("`find` answers at least one")
    } else {
        let objects: Vec<CFTypeRef> = objects.collect();
        let array = corefoundation::collections::new_array(
            &objects,
            corefoundation::callbacks::Policy::from_type_callbacks(),
            false,
        );
        for object in objects {
            // SAFETY: the array retained it; this is this call's own reference.
            unsafe { corefoundation::api::CFRelease(object) };
        }
        array
    };
    // SAFETY: a `Copy`, so the caller owns what it is handed.
    unsafe { result.write(object) };
    SUCCESS
}

/// `OSStatus SecItemDelete(CFDictionaryRef query)`.
///
/// # Safety
///
/// `query` is null or a `CFDictionary`.
pub unsafe extern "C" fn SecItemDelete(query: CFTypeRef) -> OSStatus {
    if query.is_null() {
        return PARAM;
    }
    match unsafe { query_of(query) } {
        Ok(query) => delete(&mut items(), &store_path(), &query),
        Err(status) => status,
    }
}

/// `OSStatus SecItemUpdate(CFDictionaryRef query, CFDictionaryRef changes)`.
///
/// Only the value changes. An update that renamed the account would move the
/// item to an identity the caller did not ask about, and no caller in this tree
/// sends one.
///
/// # Safety
///
/// Both are null or `CFDictionary`s.
pub unsafe extern "C" fn SecItemUpdate(query: CFTypeRef, changes: CFTypeRef) -> OSStatus {
    if query.is_null() || changes.is_null() {
        return PARAM;
    }
    let query = match unsafe { query_of(query) } {
        Ok(query) => query,
        Err(status) => return status,
    };
    let Some(data) = (unsafe { value_data(changes) }) else {
        return PARAM;
    };
    update(&mut items(), &store_path(), &query, &data)
}

exports::exports! {
    functions {
        "SecItemAdd" => SecItemAdd,
        "SecItemCopyMatching" => SecItemCopyMatching,
        "SecItemDelete" => SecItemDelete,
        "SecItemUpdate" => SecItemUpdate,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The value of the one item `query` names.
    fn find(store: &mut Store, path: &Path, query: &Query) -> Result<Vec<u8>, OSStatus> {
        super::find(store, path, query).map(|found| found[0].1.clone())
    }

    #[test]
    fn hex_round_trips_every_byte() {
        let bytes: Vec<u8> = (0..=255u8).collect();
        assert_eq!(from_hex(&to_hex(&bytes)), Some(bytes));
    }

    /// An odd-length line is a truncated file, not an item with half a byte.
    #[test]
    fn a_malformed_value_is_refused_rather_than_half_read() {
        assert_eq!(from_hex("abc"), None);
        assert_eq!(from_hex("zz"), None);
    }

    /// A store path nothing else uses, in a directory of its own.
    fn scratch(name: &str) -> PathBuf {
        let directory =
            std::env::temp_dir().join(format!("rosemary-keychain-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&directory);
        std::fs::create_dir_all(&directory).unwrap();
        directory.join("items.tsv")
    }

    fn generic(account: &str) -> Query {
        Query {
            class: "genp".to_string(),
            service: Some("service".to_string()),
            account: Some(account.to_string()),
            ..Query::default()
        }
    }

    fn internet(server: Option<&str>) -> Query {
        Query {
            class: INTERNET_PASSWORD.to_string(),
            account: Some("bob".to_string()),
            place: [server.map(str::to_string), None, None, None],
            ..Query::default()
        }
    }

    fn finish(path: &Path) {
        std::fs::remove_dir_all(path.parent().unwrap()).unwrap();
    }

    #[test]
    fn two_programs_saving_in_turn_keep_both_items() {
        let path = scratch("turns");
        let (mut a, mut b) = (new_store(), new_store());
        assert_eq!(find(&mut a, &path, &generic("b")), Err(ITEM_NOT_FOUND));
        assert_eq!(
            insert(&mut b, &path, generic("b").identity(), vec![2]),
            SUCCESS
        );
        assert_eq!(
            insert(&mut a, &path, generic("a").identity(), vec![1]),
            SUCCESS
        );
        for store in [&mut a, &mut b, &mut new_store()] {
            assert_eq!(find(store, &path, &generic("a")), Ok(vec![1]));
            assert_eq!(find(store, &path, &generic("b")), Ok(vec![2]));
        }
        finish(&path);
    }

    #[test]
    fn a_damaged_file_is_an_error_and_is_left_alone() {
        let path = scratch("damaged");
        // Not text, no such line, and a value cut at a whole byte.
        for damaged in [&b"\xff\xfe"[..], b"nonsense\n", b"genp\tservice\ta\t0102"] {
            std::fs::write(&path, damaged).unwrap();
            let mut store = new_store();
            assert_eq!(find(&mut store, &path, &generic("a")), Err(IO));
            assert_eq!(
                insert(&mut store, &path, generic("b").identity(), vec![1]),
                IO
            );
            assert_eq!(update(&mut store, &path, &generic("a"), &[1]), IO);
            assert_eq!(delete(&mut store, &path, &generic("a")), IO);
            assert_eq!(std::fs::read(&path).unwrap(), damaged);
        }
        finish(&path);
    }

    #[test]
    fn an_older_file_loads_without_answering_for_a_named_server() {
        let path = scratch("older");
        let older = "genp\tservice\tDOMAIN%09\\a\t01\ninet\t\tbob\t02\n";
        std::fs::write(&path, older).unwrap();
        let mut store = new_store();
        assert_eq!(
            find(&mut store, &path, &generic("DOMAIN%09\\a")),
            Ok(vec![1])
        );
        assert_eq!(find(&mut store, &path, &internet(None)), Ok(vec![2]));
        assert_eq!(
            find(&mut store, &path, &internet(Some("a.test"))),
            Err(ITEM_NOT_FOUND)
        );
        assert_eq!(write(&store.contents), older.as_bytes());
        finish(&path);
    }

    #[test]
    fn one_account_on_two_servers_is_two_items() {
        let path = scratch("servers");
        let mut store = new_store();
        for (server, value) in [("a.test", 1), ("b.test", 2)] {
            let identity = internet(Some(server)).identity();
            assert_eq!(insert(&mut store, &path, identity, vec![value]), SUCCESS);
        }
        let b = internet(Some("b.test"));
        assert_eq!(update(&mut store, &path, &b, &[3]), SUCCESS);
        let mut reloaded = new_store();
        let a = internet(Some("a.test"));
        assert_eq!(find(&mut reloaded, &path, &a), Ok(vec![1]));
        assert_eq!(find(&mut reloaded, &path, &b), Ok(vec![3]));
        assert_eq!(delete(&mut reloaded, &path, &a), SUCCESS);
        assert_eq!(find(&mut store, &path, &a), Err(ITEM_NOT_FOUND));
        assert_eq!(find(&mut store, &path, &b), Ok(vec![3]));
        finish(&path);
    }

    #[test]
    fn an_identity_with_a_separator_in_it_survives_the_file() {
        let mut item = internet(Some("a.test"));
        item.account = Some("100%25\t\n".to_string());
        item.place[2] = Some("443".to_string());
        let items = Items::from([(item.identity(), vec![1])]);
        assert_eq!(parse(&write(&items)), Some(items));
    }

    fn string(text: &str) -> CFTypeRef {
        foundation::string::from_str(text) as CFTypeRef
    }

    fn number(value: i64) -> CFTypeRef {
        corefoundation::collections::new_number(corefoundation::collections::Number::Integer(value))
    }

    fn yes() -> CFTypeRef {
        corefoundation::collections::boolean(true)
    }

    /// A query with `more` in it, for a generic password unless that says.
    fn dictionary(more: &[(&str, CFTypeRef)]) -> CFTypeRef {
        foundation::bootstrap();
        let mut pairs: Vec<(&str, CFTypeRef)> = more.to_vec();
        if !more.iter().any(|(key, _)| *key == "class") {
            pairs.push(("class", string("genp")));
        }
        let pairs: Vec<_> = pairs.iter().map(|(k, v)| (string(k), *v)).collect();
        corefoundation::collections::new_dictionary(
            &pairs,
            corefoundation::callbacks::Policy::from_key_callbacks(),
            corefoundation::callbacks::Policy::from_type_callbacks(),
            false,
        )
    }

    fn query(more: &[(&str, CFTypeRef)]) -> Query {
        // SAFETY: a dictionary this test made.
        unsafe { query_of(dictionary(more)) }.unwrap()
    }

    fn data(bytes: &[u8]) -> CFTypeRef {
        corefoundation::collections::new_data(bytes.to_vec())
    }

    #[test]
    fn accounts_given_as_data_are_separate_items() {
        foundation::bootstrap();
        let path = scratch("data-accounts");
        // Saved by a build that read every such account as empty.
        std::fs::write(&path, "genp\tservice\t\t09\ngenp\tservice\ttyped\t08\n").unwrap();
        let mut store = new_store();
        let service = ("svce", string("service"));
        let named = |account| query(&[service, ("acct", account)]);
        for (account, value) in [("access", 1), ("refresh", 2)] {
            let identity = named(data(account.as_bytes())).identity();
            assert_eq!(insert(&mut store, &path, identity, vec![value]), SUCCESS);
        }
        let mut reloaded = new_store();
        let mut read = |account| find(&mut reloaded, &path, &named(account));
        assert_eq!(read(data(b"access")), Ok(vec![1]));
        assert_eq!(read(data(b"refresh")), Ok(vec![2]));
        // The same name as a string is the same item, as is an older one.
        assert_eq!(read(string("access")), Ok(vec![1]));
        assert_eq!(read(data(b"typed")), Ok(vec![8]));
        assert_eq!(read(string("")), Ok(vec![9]));
        for refused in [data(b"\xff"), number(1)] {
            // SAFETY: a dictionary this test made.
            let answer = unsafe { query_of(dictionary(&[service, ("acct", refused)])) };
            assert_eq!(answer.err(), Some(PARAM));
        }
        finish(&path);
    }

    /// The port is a `CFNumber`, unlike the other parts of the identity.
    #[test]
    fn a_dictionary_names_a_server_and_a_port() {
        foundation::bootstrap();
        let query = query(&[
            ("class", string(INTERNET_PASSWORD)),
            ("srvr", string("a.test")),
            ("port", number(8443)),
        ]);
        let expected = [Some("a.test"), None, Some("8443"), None];
        assert_eq!(query.place, expected.map(|p| p.map(str::to_string)));
    }

    /// A store of accounts "a" and "b", and one of another service.
    fn three_items(path: &Path) -> Store {
        let mut store = new_store();
        let mut other = generic("c");
        other.service = Some("other".to_string());
        for (item, value) in [(generic("a"), 1), (generic("b"), 2), (other, 3)] {
            assert_eq!(
                insert(&mut store, path, item.identity(), vec![value]),
                SUCCESS
            );
        }
        store
    }

    #[test]
    fn what_a_query_leaves_out_matches_any_item() {
        foundation::bootstrap();
        let path = scratch("absent");
        let mut store = three_items(&path);
        let service = query(&[("svce", string("service"))]);
        assert_eq!(find(&mut store, &path, &service), Ok(vec![1]));
        let account = query(&[("acct", string("b"))]);
        assert_eq!(find(&mut store, &path, &account), Ok(vec![2]));
        let empty = query(&[("svce", string("service")), ("acct", string(""))]);
        assert_eq!(find(&mut store, &path, &empty), Err(ITEM_NOT_FOUND));

        assert_eq!(update(&mut store, &path, &service, &[9]), SUCCESS);
        let values = |store: &Store| store.contents.values().map(|v| v[0]).collect::<Vec<_>>();
        assert_eq!(values(&store), [3, 9, 9]);
        let one = query(&[
            ("svce", string("service")),
            ("m_Limit", string("m_LimitOne")),
        ]);
        assert_eq!(delete(&mut store, &path, &one), SUCCESS);
        assert_eq!(values(&store), [3, 9]);
        assert_eq!(delete(&mut store, &path, &service), SUCCESS);
        assert_eq!(values(&store), [3], "another service's item stays");
        finish(&path);
    }

    #[test]
    fn a_change_that_names_only_a_class_leaves_every_item() {
        foundation::bootstrap();
        let path = scratch("class");
        let mut store = three_items(&path);
        let before = store.contents.clone();
        let class = query(&[]);
        assert_eq!(delete(&mut store, &path, &class), ITEM_NOT_FOUND);
        assert_eq!(update(&mut store, &path, &class, &[9]), ITEM_NOT_FOUND);
        assert_eq!(parse(&std::fs::read(&path).unwrap()), Some(before));
        assert!(find(&mut store, &path, &class).is_ok(), "a lookup may");
        finish(&path);
    }

    #[test]
    fn a_condition_that_cannot_be_checked_does_not_match_every_item() {
        foundation::bootstrap();
        let path = scratch("label");
        let mut store = three_items(&path);
        let label = ("labl", string("mine"));
        let labelled = query(&[("svce", string("service")), label]);
        assert_eq!(delete(&mut store, &path, &labelled), ITEM_NOT_FOUND);
        let whole = query(&[("svce", string("service")), ("acct", string("a")), label]);
        assert_eq!(find(&mut store, &path, &whole), Ok(vec![1]));
        // Where the item is, and not which one it is.
        let group = query(&[("svce", string("service")), ("agrp", string("group"))]);
        assert_eq!(find(&mut store, &path, &group), Ok(vec![1]));
        finish(&path);
    }

    #[test]
    fn a_result_has_the_shape_that_was_asked_for() {
        use corefoundation::collections::{array, data, dictionary as entries};
        foundation::bootstrap();
        let path = scratch("shape");
        let mut store = three_items(&path);
        let mut copy = |more: &[(&str, CFTypeRef)]| {
            let mut result: CFTypeRef = std::ptr::null();
            let mut pairs = vec![("svce", string("service"))];
            pairs.extend_from_slice(more);
            // SAFETY: a dictionary this test made, and a writable result.
            let status =
                unsafe { copy_matching(&mut store, &path, dictionary(&pairs), &mut result) };
            (status, result)
        };
        let nothing = std::ptr::null();
        // SAFETY: an attribute dictionary `copy` made.
        let text = |item, key: &str| unsafe { attribute(item, key) }.unwrap();
        let all = ("m_Limit", string("m_LimitAll"));
        let (data_key, attributes_key) = (("r_Data", yes()), ("r_Attributes", yes()));
        // SAFETY: results `copy` just made, each checked for its class.
        unsafe {
            assert_eq!(copy(&[]), (SUCCESS, nothing));
            let (_, only) = copy(&[data_key]);
            assert_eq!(data(only), Some(&mut vec![1]));

            let (_, one) = copy(&[attributes_key]);
            assert_eq!(text(one, "acct").as_deref(), Some("a"));
            assert_eq!(text(one, "svce").as_deref(), Some("service"));
            assert!(
                object(one, "v_Data").is_null(),
                "the data was not asked for"
            );
            let (_, both) = copy(&[data_key, attributes_key]);
            assert_eq!(data(object(both, "v_Data")), Some(&mut vec![1]));

            let (_, many) = copy(&[attributes_key, all]);
            let many = &array(many).expect("an array").values;
            assert_eq!(many.len(), 2);
            assert_eq!(text(many[1], "acct").as_deref(), Some("b"));
            let (_, many) = copy(&[data_key, all]);
            let many = &array(many).expect("an array").values;
            assert_eq!(data(many[1]), Some(&mut vec![2]));
            // An array even of one, where more were allowed.
            let (_, single) = copy(&[data_key, ("m_Limit", number(5)), ("acct", string("a"))]);
            assert_eq!(array(single).expect("an array").values.len(), 1);
            let (_, first) = copy(&[data_key, ("m_Limit", number(1))]);
            assert!(entries(first).is_none() && data(first).is_some());

            for refused in [
                ("r_Ref", yes()),
                ("r_PersistentRef", yes()),
                ("m_Limit", number(0)),
                ("m_Limit", string("many")),
            ] {
                assert_eq!(copy(&[refused, data_key]), (PARAM, nothing));
            }
            let absent = ("acct", string("nobody"));
            assert_eq!(copy(&[absent, all, data_key]), (ITEM_NOT_FOUND, nothing));
        }
        finish(&path);
    }

    #[test]
    fn a_query_without_a_class_is_refused() {
        foundation::bootstrap();
        let empty = corefoundation::collections::new_dictionary(
            &[],
            corefoundation::callbacks::Policy::from_key_callbacks(),
            corefoundation::callbacks::Policy::from_type_callbacks(),
            false,
        );
        // SAFETY: a dictionary this test made; it is refused before the store
        // is opened.
        unsafe { assert_eq!(query_of(empty).err(), Some(PARAM)) };
    }
}
