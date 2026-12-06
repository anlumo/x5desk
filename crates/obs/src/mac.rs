//! The IOSurfaces of the frames (macOS): looked up from the port that came with a frame, checked, and handed to OBS's
//! texture import. Hand-declared, so the plugin needs no crate beyond libc and mach2.
#[cfg(test)]
use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};
use std::{ffi::c_void, ptr::NonNull};

/// 'BGRA' (kCVPixelFormatType_32BGRA): what the app sends and OBS imports on both of its renderers.
pub const BGRA: u32 = 0x4247_5241;

/// An IOSurfaceRef we hold one reference of. Drop: CFRelease. IOSurface is a kernel object; its refs are thread-safe.
pub struct Surf(NonNull<c_void>);

unsafe impl Send for Surf {}

/// Surf values alive, in tests: each frame's references must go again.
#[cfg(test)]
pub static LIVE: AtomicUsize = AtomicUsize::new(0);

impl Surf {
    /// The surface `port` names (IOSurfaceLookupFromMachPort); the port right stays the caller's.
    pub fn lookup(port: u32) -> Option<Surf> {
        let s = NonNull::new(unsafe { IOSurfaceLookupFromMachPort(port) }).map(Surf);
        #[cfg(test)]
        LIVE.fetch_add(s.is_some() as usize, Relaxed);
        s
    }

    /// IOSurfaceGetID: the same in every process for one surface.
    pub fn id(&self) -> u32 {
        unsafe { IOSurfaceGetID(self.raw()) }
    }

    /// IOSurfaceGetPixelFormat
    pub fn format(&self) -> u32 {
        unsafe { IOSurfaceGetPixelFormat(self.raw()) }
    }

    /// (width, height)
    pub fn size(&self) -> (u32, u32) {
        let (w, h) = unsafe {
            (
                IOSurfaceGetWidth(self.raw()),
                IOSurfaceGetHeight(self.raw()),
            )
        };
        (
            w.try_into().unwrap_or(u32::MAX),
            h.try_into().unwrap_or(u32::MAX),
        )
    }

    pub fn raw(&self) -> *mut c_void {
        self.0.as_ptr()
    }
}

impl Clone for Surf {
    fn clone(&self) -> Surf {
        #[cfg(test)]
        LIVE.fetch_add(1, Relaxed);
        Surf(NonNull::new(unsafe { CFRetain(self.raw()) }).expect("CFRetain"))
    }
}

impl Drop for Surf {
    fn drop(&mut self) {
        #[cfg(test)]
        LIVE.fetch_sub(1, Relaxed);
        unsafe { CFRelease(self.raw()) }
    }
}

#[link(name = "IOSurface", kind = "framework")]
unsafe extern "C" {
    fn IOSurfaceLookupFromMachPort(port: u32) -> *mut c_void;
    fn IOSurfaceGetID(s: *mut c_void) -> u32;
    fn IOSurfaceGetPixelFormat(s: *mut c_void) -> u32;
    fn IOSurfaceGetWidth(s: *mut c_void) -> usize;
    fn IOSurfaceGetHeight(s: *mut c_void) -> usize;
}

#[link(name = "CoreFoundation", kind = "framework")]
unsafe extern "C" {
    fn CFRetain(cf: *mut c_void) -> *mut c_void;
    fn CFRelease(cf: *mut c_void);
}
