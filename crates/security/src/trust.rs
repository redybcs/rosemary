//! Certificates, the basic X.509 policy, and trust evaluation.
//!
//! A program that runs its own TLS stack hands the server's chain to
//! `SecTrustEvaluate` and connects only if it is trusted. The chain is checked
//! for real - signatures, validity dates, and a path to a root - because an
//! answer of "trusted" for anything would turn every such program into one that
//! accepts any server.

#![allow(non_snake_case)]

use std::ffi::c_void;

use corefoundation::base::CFTypeRef;
use objc::class::Class;
use objc::object::Id;
use rustls_pki_types::{CertificateDer, UnixTime};

type OSStatus = i32;
const SUCCESS: OSStatus = 0;
/// `errSecParam`.
const PARAM: OSStatus = -50;

/// `SecTrustResultType`.
mod result {
    /// `kSecTrustResultUnspecified`: trusted, with no explicit user setting.
    pub const UNSPECIFIED: u32 = 4;
    /// `kSecTrustResultRecoverableTrustFailure`: untrusted, but well formed.
    pub const RECOVERABLE: u32 = 5;
    /// `kSecTrustResultFatalTrustFailure`: a certificate could not be used at all.
    pub const FATAL: u32 = 6;
}

/// `errSecNotTrusted`, the error of a chain with no path to a trusted anchor.
const NOT_TRUSTED: OSStatus = -67843;
/// `errSecCertificateExpired`.
const CERTIFICATE_EXPIRED: OSStatus = -67818;
/// `errSecHostNameMismatch`.
const HOST_NAME_MISMATCH: OSStatus = -67602;
/// `errSecDecode`: a certificate that is not DER X.509.
const DECODE: OSStatus = -26275;
/// The domain of the `CFError` [`SecTrustEvaluateWithError`] makes.
const OSSTATUS_ERROR_DOMAIN: &str = "NSOSStatusErrorDomain";
/// `kCFAbsoluteTimeIntervalSince1970`: CoreFoundation's epoch, 2001, in Unix time.
const ABSOLUTE_TIME_SINCE_1970: f64 = 978_307_200.0;

/// `errSecNoTrustSettings`: the domain holds no trust settings.
const NO_TRUST_SETTINGS: OSStatus = -25263;
/// `errSecItemNotFound`.
const ITEM_NOT_FOUND: OSStatus = -25300;

/// `kSecTrustSettingsDomainSystem`: the system's own roots, which on this host
/// are its CA bundle. The user and admin domains hold no settings here.
const DOMAIN_SYSTEM: u32 = 2;

const POLICY_OID: &str = "SecPolicyOid";
/// `kSecPolicyAppleX509Basic`, the OID of [`SecPolicyCreateBasicX509`].
const POLICY_APPLE_X509_BASIC: &str = "1.2.840.113635.100.1.2";
/// `kSecPolicyAppleSSL`, the OID of [`SecPolicyCreateSSL`].
const POLICY_APPLE_SSL: &str = "1.2.840.113635.100.1.3";

/// The policy key globals, as (Mach-O name, value).
pub const KEYS: &[(&str, &str)] = &[
    ("_kSecPolicyOid", POLICY_OID),
    ("_kSecPolicyAppleX509Basic", POLICY_APPLE_X509_BASIC),
    ("_kSecPolicyAppleSSL", POLICY_APPLE_SSL),
    ("_kSecPolicyClient", "SecPolicyClient"),
];

/// `kSecTrustOptionAllowExpired`.
const ALLOW_EXPIRED: u32 = 0x1;
/// `kSecTrustOptionAllowExpiredRoot`.
const ALLOW_EXPIRED_ROOT: u32 = 0x8;

#[derive(Clone)]
enum Policy {
    /// `SecPolicyCreateBasicX509`: a chain to a trusted root, no name and no
    /// extended key usage required.
    BasicX509,
    /// `SecPolicyCreateSSL`: the chain also has to be for a TLS server (or a
    /// client), and for `host` when one is named.
    Ssl { server: bool, host: Option<String> },
}

struct Trust {
    chain: Vec<Vec<u8>>,
    options: u32,
    policy: Policy,
    /// `SecTrustSetAnchorCertificates`: anchors beside, or instead of, the
    /// built-in roots.
    anchors: Option<Vec<Vec<u8>>>,
    anchors_only: bool,
    /// `SecTrustSetVerifyDate`, as CoreFoundation absolute time.
    verify_date: Option<f64>,
}

enum Payload {
    Certificate(Vec<u8>),
    Policy(Policy),
    Trust(Trust),
}

#[repr(C)]
struct Body {
    isa: *const Class,
    payload: *mut Payload,
}

fn class() -> &'static Class {
    static CLASS: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    let pointer = *CLASS.get_or_init(|| {
        let class =
            corefoundation::base::register(c"__R3SecTrustObject", None, size_of::<Body>(), true);
        class.replace_method(
            objc::sel::get("dealloc"),
            dealloc as *const c_void,
            c"v16@0:8",
        );
        objc::class::ptr(class) as usize
    });
    // SAFETY: a class registered above and kept for the process.
    unsafe { objc::class::from_ptr(pointer as *const Class).expect("a trust object class") }
}

unsafe extern "C" fn dealloc(receiver: Id, _sel: objc::sel::Sel) {
    // SAFETY: this class's layout, and the payload `new` boxed.
    unsafe {
        let body = receiver as *mut Body;
        drop(Box::from_raw((*body).payload));
        objc::arc::finalize(receiver);
    }
}

/// A handle holding `payload`, owned by the caller.
fn new(payload: Payload) -> CFTypeRef {
    // SAFETY: `Body` is the registered layout.
    let body = unsafe { corefoundation::base::allocate::<Body>(class()) };
    if body.is_null() {
        return std::ptr::null();
    }
    // SAFETY: a freshly allocated body.
    unsafe { (*body).payload = Box::into_raw(Box::new(payload)) };
    body as CFTypeRef
}

/// The payload of one of these handles, or `None` for anything else.
///
/// # Safety
///
/// `object` is null or an object this runtime allocated, live for `'a`.
unsafe fn payload<'a>(object: CFTypeRef) -> Option<&'a mut Payload> {
    // SAFETY: the caller's guarantee.
    if object.is_null() || !unsafe { corefoundation::base::is_kind_of(object, class()) } {
        return None;
    }
    // SAFETY: a body of this class, whose payload lives as long as it does.
    Some(unsafe { &mut *(*(object as *const Body)).payload })
}

/// `object` itself, or each element if it is a `CFArray`.
///
/// # Safety
///
/// `object` is null or a live CoreFoundation object.
unsafe fn one_or_many(object: CFTypeRef) -> Vec<CFTypeRef> {
    use corefoundation::api::{
        CFArrayGetCount, CFArrayGetTypeID, CFArrayGetValueAtIndex, CFGetTypeID,
    };
    if object.is_null() {
        return Vec::new();
    }
    // SAFETY: a live object, and an array when its type says so.
    unsafe {
        if CFGetTypeID(object) != CFArrayGetTypeID() {
            return vec![object];
        }
        (0..CFArrayGetCount(object))
            .map(|i| CFArrayGetValueAtIndex(object, i))
            .collect()
    }
}

/// `SecCertificateRef SecCertificateCreateWithData(CFAllocatorRef, CFDataRef)`.
///
/// Null unless the bytes are one DER-encoded X.509 certificate, as Apple's.
///
/// # Safety
///
/// `data` is null or a live `CFData`.
pub unsafe extern "C" fn SecCertificateCreateWithData(
    _allocator: CFTypeRef,
    data: CFTypeRef,
) -> CFTypeRef {
    if data.is_null() {
        return std::ptr::null();
    }
    // SAFETY: a live `CFData`, whose bytes stay put while it does.
    let bytes = unsafe {
        let length = corefoundation::api::CFDataGetLength(data);
        let base = corefoundation::api::CFDataGetBytePtr(data);
        if base.is_null() || length <= 0 {
            return std::ptr::null();
        }
        std::slice::from_raw_parts(base, length as usize).to_vec()
    };
    let der = CertificateDer::from(bytes.as_slice());
    if webpki::EndEntityCert::try_from(&der).is_err() {
        return std::ptr::null();
    }
    new(Payload::Certificate(bytes))
}

/// The host's root certificates, the same set the guest's
/// `SystemRootCertificates.keychain` holds.
fn host_anchors() -> &'static [Vec<u8>] {
    prefix::keychain::host_anchors()
}

/// `OSStatus SecTrustCopyAnchorCertificates(CFArrayRef *anchors)`.
///
/// # Safety
///
/// `anchors` is null or writable.
pub unsafe extern "C" fn SecTrustCopyAnchorCertificates(anchors: *mut CFTypeRef) -> OSStatus {
    if anchors.is_null() {
        return PARAM;
    }
    let certificates: Vec<CFTypeRef> = host_anchors()
        .iter()
        .map(|der| new(Payload::Certificate(der.clone())))
        .filter(|certificate| !certificate.is_null())
        .collect();
    let array = corefoundation::collections::new_array(
        &certificates,
        corefoundation::callbacks::Policy::from_type_callbacks(),
        false,
    );
    for certificate in certificates {
        // SAFETY: the array took its own reference.
        unsafe { corefoundation::api::CFRelease(certificate) };
    }
    // SAFETY: writable, per the caller.
    unsafe { anchors.write(array) };
    SUCCESS
}

/// `OSStatus SecTrustSettingsCopyCertificates(SecTrustSettingsDomain domain,
/// CFArrayRef *certArray)`: the system domain's roots are the host's anchors.
///
/// # Safety
///
/// `certificates` is null or writable.
pub unsafe extern "C" fn SecTrustSettingsCopyCertificates(
    domain: u32,
    certificates: *mut CFTypeRef,
) -> OSStatus {
    if domain != DOMAIN_SYSTEM {
        return NO_TRUST_SETTINGS;
    }
    // SAFETY: as the caller states.
    unsafe { SecTrustCopyAnchorCertificates(certificates) }
}

/// `OSStatus SecTrustSettingsCopyTrustSettings(SecCertificateRef,
/// SecTrustSettingsDomain, CFArrayRef *trustSettings)`
///
/// An empty array for a system root, which Apple documents as "always trusted
/// as a root"; nothing for any other certificate or domain.
///
/// # Safety
///
/// `certificate` is null or an object; `settings` is null or writable.
pub unsafe extern "C" fn SecTrustSettingsCopyTrustSettings(
    certificate: CFTypeRef,
    domain: u32,
    settings: *mut CFTypeRef,
) -> OSStatus {
    if settings.is_null() {
        return PARAM;
    }
    // SAFETY: as the caller states.
    let Some(der) = (unsafe { der_of(certificate) }) else {
        return PARAM;
    };
    if domain != DOMAIN_SYSTEM || !host_anchors().iter().any(|anchor| anchor == der) {
        return ITEM_NOT_FOUND;
    }
    let empty = corefoundation::collections::new_array(
        &[],
        corefoundation::callbacks::Policy::from_type_callbacks(),
        false,
    );
    // SAFETY: writable, per the caller.
    unsafe { settings.write(empty) };
    SUCCESS
}

/// `CFDictionaryRef SecPolicyCopyProperties(SecPolicyRef)`: the policy's OID.
///
/// # Safety
///
/// `policy` is null or an object.
pub unsafe extern "C" fn SecPolicyCopyProperties(policy: CFTypeRef) -> CFTypeRef {
    // SAFETY: as the caller states.
    let oid = match unsafe { payload(policy) } {
        Some(Payload::Policy(Policy::BasicX509)) => POLICY_APPLE_X509_BASIC,
        Some(Payload::Policy(Policy::Ssl { .. })) => POLICY_APPLE_SSL,
        _ => return std::ptr::null(),
    };
    let key = foundation::notification::name_object(POLICY_OID) as CFTypeRef;
    let oid = foundation::notification::name_object(oid) as CFTypeRef;
    corefoundation::collections::new_dictionary(
        &[(key, oid)],
        corefoundation::callbacks::Policy::from_key_callbacks(),
        corefoundation::callbacks::Policy::from_type_callbacks(),
        false,
    )
}

/// The DER bytes of a certificate handle.
///
/// # Safety
///
/// As [`payload`].
unsafe fn der_of<'a>(certificate: CFTypeRef) -> Option<&'a [u8]> {
    // SAFETY: the caller's guarantee.
    match unsafe { payload(certificate) } {
        Some(Payload::Certificate(der)) => Some(der),
        _ => None,
    }
}

/// `CFDataRef SecCertificateCopyData(SecCertificateRef)`.
///
/// # Safety
///
/// `certificate` is null or a live object.
pub unsafe extern "C" fn SecCertificateCopyData(certificate: CFTypeRef) -> CFTypeRef {
    // SAFETY: the caller's guarantee.
    match unsafe { der_of(certificate) } {
        Some(der) => corefoundation::collections::new_data(der.to_vec()),
        None => std::ptr::null(),
    }
}

/// `OSStatus SecCertificateGetData(SecCertificateRef, CSSM_DATA *)`.
///
/// `CSSM_DATA` is a length and a pointer, `size_t` wide on LP64. The pointer is
/// into the certificate, which is what Apple hands back too: valid for as long
/// as the caller holds the certificate.
///
/// # Safety
///
/// `certificate` is null or a live object, and `data` is null or writable.
pub unsafe extern "C" fn SecCertificateGetData(
    certificate: CFTypeRef,
    data: *mut (usize, *const u8),
) -> OSStatus {
    // SAFETY: the caller's guarantee.
    let Some(der) = (unsafe { der_of(certificate) }) else {
        return PARAM;
    };
    if data.is_null() {
        return PARAM;
    }
    // SAFETY: writable, per the caller.
    unsafe { data.write((der.len(), der.as_ptr())) };
    SUCCESS
}

/// `SecPolicyRef SecPolicyCreateBasicX509(void)`.
///
/// # Safety
///
/// None beyond being called as the C function it is.
pub unsafe extern "C" fn SecPolicyCreateBasicX509() -> CFTypeRef {
    new(Payload::Policy(Policy::BasicX509))
}

/// `SecPolicyRef SecPolicyCreateSSL(Boolean server, CFStringRef hostname)`.
///
/// # Safety
///
/// `hostname` is null or a live string.
pub unsafe extern "C" fn SecPolicyCreateSSL(server: u8, hostname: CFTypeRef) -> CFTypeRef {
    let host = (!hostname.is_null())
        // SAFETY: a live string, per the caller.
        .then(|| String::from_utf8_lossy(&unsafe { foundation::string::bytes(hostname as Id) }).into_owned())
        .filter(|host| !host.is_empty());
    new(Payload::Policy(Policy::Ssl {
        server: server != 0,
        host,
    }))
}

/// `OSStatus SecTrustCreateWithCertificates(CFTypeRef certificates, CFTypeRef
/// policies, SecTrustRef *trust)`.
///
/// `certificates` is one certificate or an array, the leaf first. The basic
/// X.509 and SSL policies are known; any other is refused rather than
/// evaluated as if it were one of them. With both, the SSL one is the stricter
/// and is the one applied.
///
/// # Safety
///
/// Both are null or live objects, and `trust` is null or writable.
pub unsafe extern "C" fn SecTrustCreateWithCertificates(
    certificates: CFTypeRef,
    policies: CFTypeRef,
    trust: *mut CFTypeRef,
) -> OSStatus {
    if trust.is_null() {
        return PARAM;
    }
    let mut chain = Vec::new();
    // SAFETY: the caller's guarantee.
    for certificate in unsafe { one_or_many(certificates) } {
        // SAFETY: an element of a live array, or the object itself.
        match unsafe { payload(certificate) } {
            Some(Payload::Certificate(der)) => chain.push(der.clone()),
            _ => return PARAM,
        }
    }
    let mut chosen = Policy::BasicX509;
    // SAFETY: the caller's guarantee.
    for policy in unsafe { one_or_many(policies) } {
        // SAFETY: as above.
        match unsafe { payload(policy) } {
            Some(Payload::Policy(ssl @ Policy::Ssl { .. })) => chosen = ssl.clone(),
            Some(Payload::Policy(Policy::BasicX509)) => {}
            _ => {
                eprintln!(
                    "rosemary: security: SecTrustCreateWithCertificates: only the basic X.509 and SSL policies are supported"
                );
                return PARAM;
            }
        }
    }
    if chain.is_empty() {
        return PARAM;
    }
    let made = Trust {
        chain,
        options: 0,
        policy: chosen,
        anchors: None,
        anchors_only: false,
        verify_date: None,
    };
    // SAFETY: writable, checked above.
    unsafe { trust.write(new(Payload::Trust(made))) };
    SUCCESS
}

/// `OSStatus SecTrustSetOptions(SecTrustRef, SecTrustOptionFlags)`.
///
/// # Safety
///
/// `trust` is null or a live object.
pub unsafe extern "C" fn SecTrustSetOptions(trust: CFTypeRef, flags: u32) -> OSStatus {
    // SAFETY: the caller's guarantee.
    match unsafe { trust_of(trust) } {
        Some(trust) => {
            trust.options = flags;
            SUCCESS
        }
        None => PARAM,
    }
}

/// The trust object behind a handle, or `None` for anything else.
///
/// # Safety
///
/// As [`payload`].
unsafe fn trust_of<'a>(trust: CFTypeRef) -> Option<&'a mut Trust> {
    // SAFETY: the caller's guarantee.
    match unsafe { payload(trust) } {
        Some(Payload::Trust(trust)) => Some(trust),
        _ => None,
    }
}

/// `OSStatus SecTrustSetAnchorCertificates(SecTrustRef, CFArrayRef)`. Setting
/// anchors trusts them alone, until `SecTrustSetAnchorCertificatesOnly` says
/// otherwise; null goes back to the built-in roots.
///
/// # Safety
///
/// `trust` and `anchors` are null or live objects.
pub unsafe extern "C" fn SecTrustSetAnchorCertificates(trust: CFTypeRef, anchors: CFTypeRef) -> OSStatus {
    // SAFETY: the caller's guarantee.
    let Some(trust) = (unsafe { trust_of(trust) }) else {
        return PARAM;
    };
    if anchors.is_null() {
        trust.anchors = None;
        trust.anchors_only = false;
        return SUCCESS;
    }
    let mut ders = Vec::new();
    // SAFETY: the caller's guarantee.
    for anchor in unsafe { one_or_many(anchors) } {
        // SAFETY: an element of a live array.
        match unsafe { der_of(anchor) } {
            Some(der) => ders.push(der.to_vec()),
            None => return PARAM,
        }
    }
    trust.anchors = Some(ders);
    trust.anchors_only = true;
    SUCCESS
}

/// `OSStatus SecTrustSetAnchorCertificatesOnly(SecTrustRef, Boolean)`.
///
/// # Safety
///
/// `trust` is null or a live object.
pub unsafe extern "C" fn SecTrustSetAnchorCertificatesOnly(trust: CFTypeRef, only: u8) -> OSStatus {
    // SAFETY: the caller's guarantee.
    match unsafe { trust_of(trust) } {
        Some(trust) => {
            trust.anchors_only = only != 0;
            SUCCESS
        }
        None => PARAM,
    }
}

/// `OSStatus SecTrustSetVerifyDate(SecTrustRef, CFDateRef)`.
///
/// # Safety
///
/// `trust` and `date` are null or live objects.
pub unsafe extern "C" fn SecTrustSetVerifyDate(trust: CFTypeRef, date: CFTypeRef) -> OSStatus {
    // SAFETY: the caller's guarantee.
    let Some(trust) = (unsafe { trust_of(trust) }) else {
        return PARAM;
    };
    if date.is_null() {
        return PARAM;
    }
    trust.verify_date = Some(foundation::timer::date_of(date as Id));
    SUCCESS
}

/// `OSStatus SecTrustSetOCSPResponse(SecTrustRef, CFTypeRef)`.
///
/// FIXME (ACCURACY): a stapled response is accepted and not read; evaluation
/// checks no revocation, as [`SecTrustEvaluate`] never has.
///
/// # Safety
///
/// `trust` is null or a live object.
pub unsafe extern "C" fn SecTrustSetOCSPResponse(trust: CFTypeRef, _response: CFTypeRef) -> OSStatus {
    // SAFETY: the caller's guarantee.
    match unsafe { trust_of(trust) } {
        Some(_) => SUCCESS,
        None => PARAM,
    }
}

/// The basic policy's extended key usage check, which is none: a certificate
/// restricted to some purpose is still a valid X.509 certificate.
struct AnyUsage;

impl webpki::ExtendedKeyUsageValidator for AnyUsage {
    fn validate(&self, _iter: webpki::KeyPurposeIdIter<'_, '_>) -> Result<(), webpki::Error> {
        Ok(())
    }
}

/// Why a chain is not trusted.
#[derive(Debug, PartialEq)]
enum Failure {
    /// A certificate could not be used at all.
    Undecodable,
    Expired,
    HostName,
    Untrusted,
}

impl Failure {
    fn result(&self) -> u32 {
        match self {
            Failure::Undecodable => result::FATAL,
            _ => result::RECOVERABLE,
        }
    }

    fn status(&self) -> OSStatus {
        match self {
            Failure::Undecodable => DECODE,
            Failure::Expired => CERTIFICATE_EXPIRED,
            Failure::HostName => HOST_NAME_MISMATCH,
            Failure::Untrusted => NOT_TRUSTED,
        }
    }
}

/// Evaluate a trust's chain (leaf first) under its policy, anchors and date.
///
/// FIXME (ACCURACY): the built-in anchors are Mozilla's root program
/// (`webpki-roots`), not the keychain's. The two sets largely agree for public
/// servers; a root only Apple ships is untrusted here.
fn evaluate(trust: &Trust) -> Result<(), Failure> {
    let Some((leaf, rest)) = trust.chain.split_first() else {
        return Err(Failure::Undecodable);
    };
    let leaf = CertificateDer::from(leaf.as_slice());
    let Ok(end_entity) = webpki::EndEntityCert::try_from(&leaf) else {
        return Err(Failure::Undecodable);
    };
    let intermediates: Vec<_> = rest
        .iter()
        .map(|der| CertificateDer::from(der.as_slice()))
        .collect();
    let anchor_ders: Vec<_> = trust
        .anchors
        .iter()
        .flatten()
        .map(|der| CertificateDer::from(der.as_slice()))
        .collect();
    let mut roots: Vec<_> = anchor_ders
        .iter()
        .filter_map(|der| webpki::anchor_from_trusted_cert(der).ok())
        .collect();
    if trust.anchors.is_none() || !trust.anchors_only {
        roots.extend(webpki_roots::TLS_SERVER_ROOTS.iter().cloned());
    }
    let mut time = match trust.verify_date {
        Some(absolute) => UnixTime::since_unix_epoch(std::time::Duration::from_secs_f64(
            (absolute + ABSOLUTE_TIME_SINCE_1970).max(0.0),
        )),
        None => UnixTime::now(),
    };
    // An allowed expiry is honoured by asking again at the moment the expired
    // certificate was last valid - a few times, since each step back can land
    // before another certificate's start.
    let mut verified = Err(Failure::Untrusted);
    for _ in 0..4 {
        let attempt = match &trust.policy {
            Policy::BasicX509 => verify(&end_entity, &roots, &intermediates, time, AnyUsage),
            Policy::Ssl { server: true, .. } => verify(
                &end_entity,
                &roots,
                &intermediates,
                time,
                webpki::KeyUsage::server_auth(),
            ),
            Policy::Ssl { server: false, .. } => verify(
                &end_entity,
                &roots,
                &intermediates,
                time,
                webpki::KeyUsage::client_auth(),
            ),
        };
        match attempt {
            Ok(()) => {
                verified = Ok(());
                break;
            }
            Err(webpki::Error::CertExpired { not_after, .. })
                if trust.options & (ALLOW_EXPIRED | ALLOW_EXPIRED_ROOT) != 0 =>
            {
                time = not_after;
            }
            Err(webpki::Error::CertExpired { .. } | webpki::Error::CertNotValidYet { .. }) => {
                return Err(Failure::Expired);
            }
            Err(_) => return Err(Failure::Untrusted),
        }
    }
    verified?;
    if let Policy::Ssl { host: Some(host), .. } = &trust.policy {
        let name = rustls_pki_types::ServerName::try_from(host.as_str())
            .map_err(|_| Failure::HostName)?;
        end_entity
            .verify_is_valid_for_subject_name(&name)
            .map_err(|_| Failure::HostName)?;
    }
    Ok(())
}

fn verify(
    end_entity: &webpki::EndEntityCert<'_>,
    roots: &[rustls_pki_types::TrustAnchor<'_>],
    intermediates: &[CertificateDer<'_>],
    time: UnixTime,
    usage: impl webpki::ExtendedKeyUsageValidator,
) -> Result<(), webpki::Error> {
    end_entity
        .verify_for_usage(
            webpki::ALL_VERIFICATION_ALGS,
            roots,
            intermediates,
            time,
            usage,
            None,
            None,
        )
        .map(|_| ())
}

/// `OSStatus SecTrustEvaluate(SecTrustRef, SecTrustResultType *)`.
///
/// # Safety
///
/// `trust` is null or a live object, and `out` is null or writable.
pub unsafe extern "C" fn SecTrustEvaluate(trust: CFTypeRef, out: *mut u32) -> OSStatus {
    // SAFETY: the caller's guarantee.
    let Some(trust) = (unsafe { trust_of(trust) }) else {
        return PARAM;
    };
    let verdict = match evaluate(trust) {
        Ok(()) => result::UNSPECIFIED,
        Err(failure) => failure.result(),
    };
    if !out.is_null() {
        // SAFETY: writable, per the caller.
        unsafe { out.write(verdict) };
    }
    SUCCESS
}

/// `bool SecTrustEvaluateWithError(SecTrustRef, CFErrorRef *error)`: trusted,
/// or not with the reason as an `NSOSStatusErrorDomain` error.
///
/// # Safety
///
/// `trust` is null or a live object, and `error` is null or writable.
pub unsafe extern "C" fn SecTrustEvaluateWithError(trust: CFTypeRef, error: *mut CFTypeRef) -> u8 {
    // SAFETY: the caller's guarantee.
    let failure = match unsafe { trust_of(trust) } {
        Some(trust) => evaluate(trust).err(),
        None => Some(Failure::Untrusted),
    };
    let made = failure.as_ref().map(|failure| {
        foundation::error::create(
            OSSTATUS_ERROR_DOMAIN,
            i64::from(failure.status()),
            &format!("The certificate chain is not trusted ({failure:?})"),
            &[],
        ) as CFTypeRef
    });
    match (error.is_null(), made) {
        // SAFETY: writable, per the caller; the error is the caller's at +1.
        (false, made) => unsafe { error.write(made.unwrap_or(std::ptr::null())) },
        (true, Some(made)) => objc::arc::release(made as Id),
        (true, None) => {}
    }
    u8::from(failure.is_none())
}

/// `CFStringRef SecCertificateCopySubjectSummary(SecCertificateRef)`: the
/// subject's common name, or its first attribute when it has none.
///
/// # Safety
///
/// `certificate` is null or a live object.
pub unsafe extern "C" fn SecCertificateCopySubjectSummary(certificate: CFTypeRef) -> CFTypeRef {
    // SAFETY: the caller's guarantee.
    let Some(der) = (unsafe { der_of(certificate) }) else {
        return std::ptr::null();
    };
    match subject_summary(der) {
        Some(summary) => foundation::string::from_str(&summary) as CFTypeRef,
        None => std::ptr::null(),
    }
}

/// DER tags read by [`subject_summary`].
mod der {
    pub const SEQUENCE: u8 = 0x30;
    pub const SET: u8 = 0x31;
    pub const OID: u8 = 0x06;
    pub const EXPLICIT_VERSION: u8 = 0xa0;
    /// `id-at-commonName`, 2.5.4.3, as DER content.
    pub const COMMON_NAME: &[u8] = &[0x55, 0x04, 0x03];
}

/// One DER element: its tag, its contents, and what follows it.
fn element(input: &[u8]) -> Option<(u8, &[u8], &[u8])> {
    let (&tag, rest) = input.split_first()?;
    let (&first, rest) = rest.split_first()?;
    let (length, rest) = match first {
        short if short & 0x80 == 0 => (usize::from(short), rest),
        long => {
            let count = usize::from(long & 0x7f);
            let (bytes, rest) = (rest.get(..count)?, rest.get(count..)?);
            (bytes.iter().fold(0usize, |n, &b| (n << 8) | usize::from(b)), rest)
        }
    };
    Some((tag, rest.get(..length)?, rest.get(length..)?))
}

/// The subject name's common name (or first attribute) of a DER certificate.
fn subject_summary(der: &[u8]) -> Option<String> {
    let (_, certificate, _) = element(der).filter(|(tag, ..)| *tag == der::SEQUENCE)?;
    let (_, mut tbs, _) = element(certificate).filter(|(tag, ..)| *tag == der::SEQUENCE)?;
    if tbs.first() == Some(&der::EXPLICIT_VERSION) {
        tbs = element(tbs)?.2;
    }
    // Serial number, signature algorithm, issuer and validity come first.
    for _ in 0..4 {
        tbs = element(tbs)?.2;
    }
    let (_, mut names, _) = element(tbs).filter(|(tag, ..)| *tag == der::SEQUENCE)?;
    let mut first = None;
    while let Some((tag, set, rest)) = element(names) {
        names = rest;
        if tag != der::SET {
            continue;
        }
        let Some((_, attribute, _)) = element(set) else {
            continue;
        };
        let Some((der::OID, oid, value)) = element(attribute) else {
            continue;
        };
        let Some((_, text, _)) = element(value) else {
            continue;
        };
        let text = String::from_utf8_lossy(text).into_owned();
        if oid == der::COMMON_NAME {
            return Some(text);
        }
        first.get_or_insert(text);
    }
    first
}

/// `int SecRandomCopyBytes(SecRandomRef, size_t, void *)`. The generator
/// argument is `kSecRandomDefault` - null - in every caller.
///
/// # Safety
///
/// `bytes` is writable for `count` bytes.
pub unsafe extern "C" fn SecRandomCopyBytes(_rnd: CFTypeRef, count: usize, bytes: *mut u8) -> i32 {
    if count == 0 {
        return 0;
    }
    if bytes.is_null() {
        return -1;
    }
    // SAFETY: the caller's guarantee.
    let buffer = unsafe { std::slice::from_raw_parts_mut(bytes, count) };
    match getrandom::fill(buffer) {
        Ok(()) => 0,
        Err(_) => -1,
    }
}

exports::exports! {
    functions {
        "SecCertificateCreateWithData" => SecCertificateCreateWithData,
        "SecPolicyCreateBasicX509" => SecPolicyCreateBasicX509,
        "SecTrustCreateWithCertificates" => SecTrustCreateWithCertificates,
        "SecTrustSetOptions" => SecTrustSetOptions,
        "SecTrustEvaluate" => SecTrustEvaluate,
        "SecTrustEvaluateWithError" => SecTrustEvaluateWithError,
        "SecPolicyCreateSSL" => SecPolicyCreateSSL,
        "SecTrustSetAnchorCertificates" => SecTrustSetAnchorCertificates,
        "SecTrustSetAnchorCertificatesOnly" => SecTrustSetAnchorCertificatesOnly,
        "SecTrustSetVerifyDate" => SecTrustSetVerifyDate,
        "SecTrustSetOCSPResponse" => SecTrustSetOCSPResponse,
        "SecCertificateCopySubjectSummary" => SecCertificateCopySubjectSummary,
        "SecRandomCopyBytes" => SecRandomCopyBytes,
        "SecTrustCopyAnchorCertificates" => SecTrustCopyAnchorCertificates,
        "SecTrustSettingsCopyCertificates" => SecTrustSettingsCopyCertificates,
        "SecTrustSettingsCopyTrustSettings" => SecTrustSettingsCopyTrustSettings,
        "SecPolicyCopyProperties" => SecPolicyCopyProperties,
        "SecCertificateCopyData" => SecCertificateCopyData,
        "SecCertificateGetData" => SecCertificateGetData,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Every anchor reads back as the bytes it was made from, through both
    /// spellings of the question.
    #[test]
    fn anchors_read_back_as_their_der() {
        let mut array: CFTypeRef = std::ptr::null();
        assert_eq!(
            unsafe { SecTrustCopyAnchorCertificates(&mut array) },
            SUCCESS
        );
        let count = unsafe { corefoundation::api::CFArrayGetCount(array) };
        if count == 0 {
            // A host with no CA bundle, which is a host and not a failure.
            return;
        }
        let first = unsafe { corefoundation::api::CFArrayGetValueAtIndex(array, 0) };
        let data = unsafe { SecCertificateCopyData(first) };
        let length = unsafe { corefoundation::api::CFDataGetLength(data) } as usize;
        let mut cssm = (0usize, std::ptr::null::<u8>());
        assert_eq!(unsafe { SecCertificateGetData(first, &mut cssm) }, SUCCESS);
        assert_eq!(cssm.0, length);
        assert_eq!(host_anchors()[0].len(), length);
    }

    /// A certificate that chains to nothing: well formed, so it is accepted as a
    /// certificate, but evaluation must not call it trusted.
    #[test]
    fn a_self_signed_certificate_is_not_trusted() {
        objc::bootstrap();
        let der = self_signed();
        let data = data(&der);
        let mut trust = std::ptr::null();
        let mut verdict = 0;
        // SAFETY: objects this test made, and writable out-parameters.
        unsafe {
            let certificate = SecCertificateCreateWithData(std::ptr::null(), data);
            assert!(!certificate.is_null(), "a DER certificate is accepted");
            let policy = SecPolicyCreateBasicX509();
            assert_eq!(
                SecTrustCreateWithCertificates(certificate, policy, &mut trust),
                SUCCESS
            );
            assert_eq!(SecTrustSetOptions(trust, ALLOW_EXPIRED), SUCCESS);
            assert_eq!(SecTrustEvaluate(trust, &mut verdict), SUCCESS);
            assert_eq!(verdict, result::RECOVERABLE);
            for object in [trust, policy, certificate, data] {
                corefoundation::api::CFRelease(object);
            }
        }
    }

    #[test]
    fn bytes_that_are_not_a_certificate_make_no_certificate() {
        objc::bootstrap();
        let data = data(b"not a certificate");
        // SAFETY: a `CFData` this test made.
        unsafe {
            assert!(SecCertificateCreateWithData(std::ptr::null(), data).is_null());
            corefoundation::api::CFRelease(data);
        }
    }

    #[test]
    fn random_bytes_fill_the_buffer() {
        let mut buffer = [0u8; 64];
        // SAFETY: a writable buffer of the stated length.
        assert_eq!(
            unsafe { SecRandomCopyBytes(std::ptr::null(), buffer.len(), buffer.as_mut_ptr()) },
            0
        );
        assert!(buffer.iter().any(|&b| b != 0));
    }

    /// A self-signed P-256 certificate, `CN=rosemary test`, valid for a century
    /// from its making so the test does not expire.
    fn self_signed() -> Vec<u8> {
        include_bytes!("testdata/self_signed.der").to_vec()
    }

    const TEST_CA: &[u8] = include_bytes!("testdata/test_ca.der");
    const TEST_LEAF: &[u8] = include_bytes!("testdata/test_leaf.der");

    fn ssl_trust(host: &str, anchors: Option<Vec<Vec<u8>>>) -> Trust {
        Trust {
            chain: vec![TEST_LEAF.to_vec()],
            options: 0,
            policy: Policy::Ssl {
                server: true,
                host: Some(host.to_string()),
            },
            anchors_only: anchors.is_some(),
            anchors,
            verify_date: None,
        }
    }

    #[test]
    fn a_server_chain_to_a_set_anchor_is_trusted_for_its_name_only() {
        let anchors = Some(vec![TEST_CA.to_vec()]);
        assert_eq!(evaluate(&ssl_trust("studio.test", anchors.clone())), Ok(()));
        assert_eq!(evaluate(&ssl_trust("other.test", anchors)), Err(Failure::HostName));
        assert_eq!(evaluate(&ssl_trust("studio.test", None)), Err(Failure::Untrusted), "not a built-in root");
    }

    #[test]
    fn a_verify_date_before_the_certificate_is_not_trusted() {
        let mut trust = ssl_trust("studio.test", Some(vec![TEST_CA.to_vec()]));
        trust.verify_date = Some(0.0);
        assert_eq!(evaluate(&trust), Err(Failure::Expired));
    }

    #[test]
    fn the_subject_summary_is_the_common_name() {
        assert_eq!(subject_summary(TEST_LEAF).as_deref(), Some("studio.test"));
        assert_eq!(subject_summary(TEST_CA).as_deref(), Some("Rosemary Test CA"));
        assert_eq!(subject_summary(b"not der"), None);
    }

    fn data(bytes: &[u8]) -> CFTypeRef {
        // SAFETY: a live slice of the stated length.
        unsafe {
            corefoundation::api::CFDataCreate(std::ptr::null(), bytes.as_ptr(), bytes.len() as _)
        }
    }
}
