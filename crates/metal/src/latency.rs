//! NVIDIA Reflex through `VK_NV_low_latency2`, opt in with `ROSEMARY_REFLEX`,
//! or with `ROSEMARY_LATE_WARP`, as Frame Warp comes only with Reflex.
//!
//! Metal has no frame markers of its own, so a frame's edges are inferred: the
//! guest's commit of a command buffer that presents ends its render
//! submission, and the guest thread then sleeps until the driver says the next
//! frame should start. Its simulation, and the input it reads, begin after
//! that sleep instead of a queue's worth of frames early.

use ash::vk;
use static_init::dynamic;
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::time::Duration;

/// The longest the guest thread waits for the driver's wake-up. The driver
/// never signals for a swapchain destroyed under it, and a frame must not
/// stall on that.
const SLEEP_LIMIT: Duration = Duration::from_millis(100);
const MICROS_PER_SECOND: u32 = 1_000_000;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) struct Mode {
    /// `lowLatencyBoost`: the driver keeps GPU clocks up between frames.
    boost: bool,
    /// `minimumIntervalUs`: a frame-rate cap the driver paces to; zero for none.
    minimum_interval_us: u32,
}

impl Mode {
    fn parse(reflex: Option<&str>, fps: Option<&str>) -> Option<Self> {
        let boost = match reflex? {
            "0" | "" | "off" => return None,
            "boost" => true,
            _ => false,
        };
        let minimum_interval_us = fps
            .and_then(|fps| fps.parse::<u32>().ok())
            .filter(|fps| *fps > 0)
            .map_or(0, |fps| MICROS_PER_SECOND / fps);
        Some(Self {
            boost,
            minimum_interval_us,
        })
    }
}

/// The mode `ROSEMARY_REFLEX` (`1`, or `boost`) and `ROSEMARY_REFLEX_FPS` ask
/// for, if any.
pub(crate) fn requested() -> Option<Mode> {
    #[dynamic]
    static MODE: Option<Mode> = Mode::parse(
        std::env::var("ROSEMARY_REFLEX")
            .ok()
            .as_deref()
            .or(crate::latewarp::enabled().then_some("1")),
        std::env::var("ROSEMARY_REFLEX_FPS").ok().as_deref(),
    );
    *MODE
}

pub(crate) struct Latency {
    api: ash::nv::low_latency2::Device,
    mode: Mode,
    /// A timeline semaphore `vkLatencySleepNV` signals, and the last value
    /// asked of it.
    wake: vk::Semaphore,
    wake_value: AtomicU64,
    /// The swapchain the markers and sleeps go to: the newest one made with
    /// latency mode on, or null once it is destroyed.
    swapchain: Mutex<vk::SwapchainKHR>,
    /// The guest frame being simulated or recorded, which is the present id
    /// it will be shown with. Ids start at one: zero means none in
    /// `VkPresentIdKHR`.
    frame: AtomicU64,
    /// Whether the current frame has submitted any work yet.
    submitting: AtomicBool,
    /// The newest frame handed to presentation, and the newest present id
    /// already given to the driver, which must only increase.
    queued: AtomicU64,
    presented: AtomicU64,
}

impl Latency {
    /// # Safety
    ///
    /// `device` must have `VK_NV_low_latency2`, `VK_KHR_present_id` and
    /// timeline semaphores enabled.
    pub(crate) unsafe fn new(
        instance: &ash::Instance,
        device: &ash::Device,
        mode: Mode,
    ) -> Result<Self, String> {
        let mut kind = vk::SemaphoreTypeCreateInfo::default()
            .semaphore_type(vk::SemaphoreType::TIMELINE)
            .initial_value(0);
        let info = vk::SemaphoreCreateInfo::default().push_next(&mut kind);
        // SAFETY: the caller's device has timeline semaphores.
        let wake = unsafe { device.create_semaphore(&info, None) }
            .map_err(|error| format!("vkCreateSemaphore for Reflex failed: {error:?}"))?;
        Ok(Self {
            api: ash::nv::low_latency2::Device::new(instance, device),
            mode,
            wake,
            wake_value: AtomicU64::new(0),
            swapchain: Mutex::new(vk::SwapchainKHR::null()),
            frame: AtomicU64::new(1),
            submitting: AtomicBool::new(false),
            queued: AtomicU64::new(0),
            presented: AtomicU64::new(0),
        })
    }

    /// Chain this into the create info of a swapchain which should be paced.
    pub(crate) fn swapchain_info() -> vk::SwapchainLatencyCreateInfoNV<'static> {
        vk::SwapchainLatencyCreateInfoNV::default().latency_mode_enable(true)
    }

    /// Pace `swapchain`, which was made with [`Self::swapchain_info`].
    pub(crate) fn attach(&self, swapchain: vk::SwapchainKHR) {
        let info = vk::LatencySleepModeInfoNV::default()
            .low_latency_mode(true)
            .low_latency_boost(self.mode.boost)
            .minimum_interval_us(self.mode.minimum_interval_us);
        // SAFETY: a live swapchain of this device's, made with latency mode.
        if let Err(error) = unsafe { self.api.set_latency_sleep_mode(swapchain, Some(&info)) } {
            crate::gpu::report_once(format!("Reflex: vkSetLatencySleepModeNV failed: {error:?}"));
            return;
        }
        *self.swapchain.lock().expect("Reflex swapchain") = swapchain;
        // A new swapchain's ids start afresh above zero.
        self.presented.store(0, Ordering::Release);
        // Once: a resize makes a new swapchain, and the mode is the same.
        crate::gpu::report_once(format!("Reflex on: {:?}", self.mode));
    }

    /// Stop using `swapchain`, before it is destroyed.
    pub(crate) fn forget(&self, swapchain: vk::SwapchainKHR) {
        let mut current = self.swapchain.lock().expect("Reflex swapchain");
        if *current == swapchain {
            *current = vk::SwapchainKHR::null();
        }
    }

    fn mark(&self, swapchain: vk::SwapchainKHR, frame: u64, marker: vk::LatencyMarkerNV) {
        if swapchain == vk::SwapchainKHR::null() {
            return;
        }
        let info = vk::SetLatencyMarkerInfoNV::default()
            .present_id(frame)
            .marker(marker);
        // SAFETY: the swapchain is live while its lock is held by the caller.
        unsafe { self.api.set_latency_marker(swapchain, &info) };
    }

    fn mark_current(&self, frame: u64, marker: vk::LatencyMarkerNV) {
        let swapchain = self.swapchain.lock().expect("Reflex swapchain");
        self.mark(*swapchain, frame, marker);
    }

    /// The guest commits a command buffer; `presents` when it carries the
    /// frame's present, which ends the frame.
    pub(crate) fn committed(&self, device: &ash::Device, presents: bool) {
        let frame = self.frame.load(Ordering::Acquire);
        if !self.submitting.swap(true, Ordering::AcqRel) {
            self.mark_current(frame, vk::LatencyMarkerNV::SIMULATION_END);
            self.mark_current(frame, vk::LatencyMarkerNV::RENDERSUBMIT_START);
        }
        if !presents {
            return;
        }
        self.mark_current(frame, vk::LatencyMarkerNV::RENDERSUBMIT_END);
        self.queued.fetch_max(frame, Ordering::AcqRel);
        self.sleep(device);
        let next = frame + 1;
        self.frame.store(next, Ordering::Release);
        self.submitting.store(false, Ordering::Release);
        self.mark_current(next, vk::LatencyMarkerNV::SIMULATION_START);
    }

    /// Wait until the driver says the next frame should begin.
    fn sleep(&self, device: &ash::Device) {
        let value = self.wake_value.fetch_add(1, Ordering::AcqRel) + 1;
        {
            let swapchain = self.swapchain.lock().expect("Reflex swapchain");
            if *swapchain == vk::SwapchainKHR::null() {
                return;
            }
            let info = vk::LatencySleepInfoNV::default()
                .signal_semaphore(self.wake)
                .value(value);
            // SAFETY: the swapchain is live while its lock is held, and the
            // semaphore is this device's.
            if let Err(error) = unsafe { self.api.latency_sleep(*swapchain, &info) } {
                crate::gpu::trace(format!("vkLatencySleepNV failed: {error:?}"));
                return;
            }
        }
        let semaphores = [self.wake];
        let values = [value];
        let wait = vk::SemaphoreWaitInfo::default()
            .semaphores(&semaphores)
            .values(&values);
        // SAFETY: a timeline semaphore of this device's. A timeout is not an
        // error here: see `SLEEP_LIMIT`.
        let _ = unsafe { device.wait_semaphores(&wait, SLEEP_LIMIT.as_nanos() as u64) };
    }

    /// The present id for the next present to `swapchain`, if it is the paced
    /// one and a newer frame than its last present has been queued. A
    /// compositor may show the same frame twice; ids must only increase.
    pub(crate) fn present_id(&self, swapchain: vk::SwapchainKHR) -> Option<u64> {
        if *self.swapchain.lock().expect("Reflex swapchain") != swapchain {
            return None;
        }
        let queued = self.queued.load(Ordering::Acquire);
        let previous = self.presented.fetch_max(queued, Ordering::AcqRel);
        (queued > previous).then_some(queued)
    }

    pub(crate) fn presenting(&self, swapchain: vk::SwapchainKHR, id: u64, done: bool) {
        let swapchain_now = self.swapchain.lock().expect("Reflex swapchain");
        if *swapchain_now != swapchain {
            return;
        }
        let marker = if done {
            vk::LatencyMarkerNV::PRESENT_END
        } else {
            vk::LatencyMarkerNV::PRESENT_START
        };
        self.mark(swapchain, id, marker);
    }
}

#[cfg(test)]
mod tests {
    use super::Mode;

    #[test]
    fn reflex_modes_parse_from_the_environment() {
        assert_eq!(Mode::parse(None, None), None);
        assert_eq!(Mode::parse(Some("0"), None), None);
        let on = Mode::parse(Some("1"), None).unwrap();
        assert!(!on.boost);
        assert_eq!(on.minimum_interval_us, 0);
        assert!(Mode::parse(Some("boost"), None).unwrap().boost);
        let capped = Mode::parse(Some("1"), Some("144")).unwrap();
        assert_eq!(capped.minimum_interval_us, 1_000_000 / 144);
        assert_eq!(
            Mode::parse(Some("1"), Some("0"))
                .unwrap()
                .minimum_interval_us,
            0
        );
    }
}
