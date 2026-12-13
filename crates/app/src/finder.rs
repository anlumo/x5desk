//! What macOS asks of the app through Apple events and the app menu (macOS only): files to open, and its Quit.
//!
//! Files: a double-click or Open With in Finder, a drop on the Dock icon, `open <file>`. They come as kAEOpenDocuments
//! Apple events, which winit 0.30 leaves to AppKit's own handler, and that has nobody to give them to (winit's
//! application delegate has no `application:openURLs:`, the app no NSDocument). [`watch`], from main() before eframe
//! runs, puts a handler of ours in its place at the one point that works: `-[NSApplication finishLaunching]` installs
//! AppKit's handlers, posts NSApplicationWillFinishLaunchingNotification, dispatches the launch's event (`oapp`, or
//! `odoc` with the files) and only then sends `applicationDidFinishLaunching:`, where winit starts and eframe calls the
//! app creator. One installed before is replaced by AppKit's, one installed in the app creator misses the launch's
//! files (both tried). The handler queues the paths and wakes the UI, which takes them each frame ([`take`]) and opens
//! them in the Library, never as a drop onto the Edit place's timeline; the launch's wait for its first frame.
//!
//! Quit: a plain Quit becomes the window's close, which the quit question may hold up (`quit.rs`), instead of AppKit's
//! `terminate:`, whose end no question can stop. The app menu's Quit (Cmd-Q), which winit's menu sends to `terminate:`,
//! is retargeted at the app's start ([`reroute`]); kAEQuitApplication (the Dock's Quit, a script's `quit`, the
//! session's end) gets a handler of ours beside `odoc`'s. The menu's Quit and a plain quit event both ask for the close
//! through the window's inbox (`inbox.rs`); the window unhides the app if it was hidden (Cmd-H: the Dock's Quit does
//! not unhide it) as it asks. A quit whose reason (kAEQuitReason) says the session ends (log out, restart, shut down,
//! quit all: [`ends`]) goes on to `terminate:` at once instead, with no question and no inbox: its
//! applicationWillTerminate reaches eframe's `on_exit`, whose end is bounded (the agents' hand-back too), then AppKit
//! exits.
//!
//! Safe: Apple events and menu actions arrive on the main thread from the event loop, between winit's callbacks, not
//! inside an egui pass (the test hooks' presses and events too: [`press_quit`], [`send_quit`], [`send_open`] and
//! [`hide`] perform on the main thread's run loop, as a key press or another process's event comes); the handlers take
//! a queue's lock only to push, then ask egui's context (thread safe) for a repaint, and cannot panic. Launching and
//! reopening (a click on the Dock icon) stay AppKit's, and AppKit still sends `applicationDidFinishLaunching:` after a
//! launch `odoc` of ours (tried). NSAppleEventManager's `setEventHandler:…` is the documented way to override an AppKit
//! handler (from `applicationWillFinishLaunching:`, which winit's delegate lacks: its notification is the same point),
//! and winit's own classes stay untouched (its menu item only gets another target and action).

use crate::inbox::{self, Ask};
use eframe::egui;
use objc2::{
    ClassType, MainThreadMarker, MainThreadOnly, define_class, msg_send,
    rc::Retained,
    runtime::{AnyObject, Bool, NSObject},
    sel,
};
use objc2_app_kit::{NSApplication, NSApplicationWillFinishLaunchingNotification, NSMenuItem};
use objc2_foundation::{
    NSAppleEventDescriptor, NSAppleEventManager, NSNotification, NSNotificationCenter,
};
use std::{
    path::PathBuf,
    sync::{Mutex, MutexGuard, PoisonError},
};

/// The files asked for that the UI has not taken yet, and its context once it is up.
static Q: Mutex<(Vec<PathBuf>, Option<egui::Context>)> = Mutex::new((Vec::new(), None));

fn q() -> MutexGuard<'static, (Vec<PathBuf>, Option<egui::Context>)> {
    Q.lock().unwrap_or_else(PoisonError::into_inner)
}

/// A FourCharCode (event class, event id, keyword).
const fn code(c: &[u8; 4]) -> u32 {
    u32::from_be_bytes(*c)
}

define_class!(
    // SAFETY: NSObject has no subclassing requirements, and Handler implements no Drop
    #[unsafe(super(NSObject))]
    #[thread_kind = MainThreadOnly]
    #[name = "X5deskAppleEvents"]
    struct Handler;

    impl Handler {
        /// NSApplicationWillFinishLaunchingNotification: AppKit's handlers are in, the launch's event comes next.
        #[unsafe(method(launching:))]
        fn launching(&self, _: &NSNotification) {
            let m = NSAppleEventManager::sharedAppleEventManager();
            // SAFETY: `open:reply:` and `quitEvent:reply:` are ours, with the arguments the manager passes; the
            // handler lives for good
            unsafe {
                let _: () = msg_send![&m, setEventHandler: self, andSelector: sel!(open:reply:),
                    forEventClass: code(b"aevt"), andEventID: code(b"odoc")];
                let _: () = msg_send![&m, setEventHandler: self, andSelector: sel!(quitEvent:reply:),
                    forEventClass: code(b"aevt"), andEventID: code(b"quit")];
            }
        }

        /// kAEOpenDocuments
        #[unsafe(method(open:reply:))]
        fn open(&self, ev: &NSAppleEventDescriptor, _reply: &NSAppleEventDescriptor) {
            push(files(ev))
        }

        /// kAEQuitApplication: the session ends ([`ends`]): AppKit's own quit at once, else the window's close. Only
        /// an event this process sent itself from another thread, which nothing does ([`send_quit`] sends from the
        /// main thread's run loop), comes off the main thread, where nothing of AppKit's may be touched: the window's
        /// close.
        #[unsafe(method(quitEvent:reply:))]
        fn quit_event(&self, ev: &NSAppleEventDescriptor, _reply: &NSAppleEventDescriptor) {
            let r = reason(ev);
            let Some(m) = MainThreadMarker::new().filter(|_| ends(r)) else {
                return inbox::push(Ask::Close);
            };
            let w = r.map_or(String::new(), |c| String::from_utf8_lossy(&c.to_be_bytes()).into_owned());
            eprintln!("x5desk: quit: the session ends ({w}): x5desk quits without asking");
            NSApplication::sharedApplication(m).terminate(None)
        }

        /// The test hooks' events ([`send_quit`], [`send_open`]), sent from the main thread's run loop: an Apple event
        /// a process sends itself is handled at once, on the thread that sends it, so here it is handled between
        /// winit's callbacks, as AppKit hands on one from another process.
        #[unsafe(method(sendEvent:))]
        fn send_now(ev: &NSAppleEventDescriptor) {
            let none: *mut *mut AnyObject = std::ptr::null_mut();
            // SAFETY: the send with its options (kAENoReply), a timeout in seconds and no error out-parameter
            let r: Option<Retained<NSAppleEventDescriptor>> =
                unsafe { msg_send![ev, sendEventWithOptions: 1usize, timeout: 10.0f64, error: none] };
            if r.is_none() {
                eprintln!("x5desk: the test hook's Apple event was not sent")
            }
        }

        /// The test hook's press of the app menu's Quit ([`press_quit`]), on the main thread's run loop as Cmd-Q's.
        #[unsafe(method(pressQuit:))]
        fn press_quit_now(_: Option<&AnyObject>) {
            let Some(mtm) = MainThreadMarker::new() else {
                return;
            };
            match quit_items(mtm).into_iter().next() {
                Some((m, n, _)) => m.performActionForItemAtIndex(n),
                None => eprintln!("x5desk: askquit: the app menu has no Quit"),
            }
        }

        /// The test hook's Hide ([`hide`]), on the main thread's run loop as Cmd-H's (AppKit hides the app soon after).
        #[unsafe(method(hideApp:))]
        fn hide_now(_: Option<&AnyObject>) {
            if let Some(mtm) = MainThreadMarker::new() {
                NSApplication::sharedApplication(mtm).hide(None)
            }
        }

        /// The app menu's Quit (Cmd-Q), retargeted here ([`reroute`]): the window's close.
        #[unsafe(method(quit:))]
        fn quit(&self, _sender: Option<&AnyObject>) {
            inbox::push(Ask::Close)
        }
    }
);

/// kAEQuitReason, the reason a kAEQuitApplication may carry.
const WHY: u32 = code(b"why?");

/// Reasons that say the session ends (AERegistry.h): kAELogOut, kAEReallyLogOut, kAEShowRestartDialog,
/// kAEShowShutdownDialog, kAERestart, kAEShutDown, and kAEQuitAll, which the header lists with the last three as
/// kAEQuitReason's values.
const ENDS: [&[u8; 4]; 7] = [
    b"logo", b"rlgo", b"rrst", b"rsdn", b"rest", b"shut", b"quia",
];

/// Whether a quit with reason `r` comes from the session's end (log out, restart, shut down, quit all): it goes on to
/// AppKit's `terminate:` with no question; none (a plain Quit: the Dock's, a script's) or any other: the window's
/// close.
pub fn ends(r: Option<u32>) -> bool {
    r.is_some_and(|r| ENDS.iter().any(|c| code(c) == r))
}

/// A quit event's reason, as a parameter or an attribute (either is seen), a type or an enumerated code.
fn reason(ev: &NSAppleEventDescriptor) -> Option<u32> {
    // SAFETY: paramDescriptorForKeyword: and attributeDescriptorForKeyword: take an AEKeyword, return a descriptor or
    // nil
    let (p, a): (
        Option<Retained<NSAppleEventDescriptor>>,
        Option<Retained<NSAppleEventDescriptor>>,
    ) = unsafe {
        (
            msg_send![ev, paramDescriptorForKeyword: WHY],
            msg_send![ev, attributeDescriptorForKeyword: WHY],
        )
    };
    let d = p.or(a)?;
    Some(d.typeCodeValue())
        .filter(|&c| c != 0)
        .or(Some(d.enumCodeValue()).filter(|&c| c != 0))
}

/// The app menu's Quit item: winit's (`terminate:`), or ours once [`reroute`]d.
fn quit_items(
    mtm: MainThreadMarker,
) -> Vec<(Retained<objc2_app_kit::NSMenu>, isize, Retained<NSMenuItem>)> {
    let Some(bar) = NSApplication::sharedApplication(mtm).mainMenu() else {
        return vec![];
    };
    let quit = |i: &NSMenuItem| {
        i.action()
            .is_some_and(|a| a == sel!(terminate:) || a == sel!(quit:))
    };
    let mut v = vec![];
    for top in bar.itemArray().iter() {
        let Some(m) = top.submenu() else { continue };
        for (n, i) in m.itemArray().iter().enumerate() {
            if quit(&i) {
                v.push((m.clone(), n as isize, i.clone()))
            }
        }
    }
    v
}

/// Retargets the app menu's Quit (winit's, `terminate:`) at the window's close; main thread, once winit's menu is up
/// (the app creator). Said on stderr when there is none.
pub fn reroute() {
    let Some(mtm) = MainThreadMarker::new() else {
        return;
    };
    let v = quit_items(mtm);
    if v.is_empty() {
        return eprintln!(
            "x5desk: the app menu has no Quit to reroute: Cmd-Q quits without asking"
        );
    }
    // SAFETY: NSObject's init
    let h: Retained<Handler> = unsafe { msg_send![Handler::alloc(mtm), init] };
    for (_, _, i) in v {
        // SAFETY: the target is a Handler, which implements `quit:` (a menu item's action, taking the sender)
        unsafe {
            i.setTarget(Some(&h));
            i.setAction(Some(sel!(quit:)));
        }
    }
    // a menu item keeps no hold on its target
    std::mem::forget(h);
}

/// An Apple event of class `aevt`, id `id`, to this process by its pid, its parameter `param` under `key`.
fn to_me(
    id: &[u8; 4],
    param: Option<(u32, &NSAppleEventDescriptor)>,
) -> Retained<NSAppleEventDescriptor> {
    let pid = std::process::id() as i32;
    // SAFETY: the class methods and setter with their argument types (pid_t; AEEventClass, AEEventID, the target,
    // AEReturnID, AETransactionID; a descriptor and an AEKeyword)
    unsafe {
        let to: Retained<NSAppleEventDescriptor> =
            msg_send![NSAppleEventDescriptor::class(), descriptorWithProcessIdentifier: pid];
        let e: Retained<NSAppleEventDescriptor> = msg_send![
            NSAppleEventDescriptor::class(),
            appleEventWithEventClass: code(b"aevt"), eventID: code(id),
            targetDescriptor: &*to, returnID: -1i16, transactionID: 0i32
        ];
        if let Some((k, d)) = param {
            let _: () = msg_send![&e, setParamDescriptor: d, forKeyword: k];
        }
        e
    }
}

/// Sends event `e` from the main thread's run loop, no reply waited for; any thread.
fn send(e: &NSAppleEventDescriptor) {
    // SAFETY: NSObject's perform on the main thread: a selector of the class's, which takes the event; an object; a
    // BOOL
    unsafe {
        let _: () = msg_send![Handler::class(), performSelectorOnMainThread: sel!(sendEvent:),
            withObject: e, waitUntilDone: Bool::NO];
    }
}

/// Sends this process a kAEQuitApplication by its pid, through the Apple event manager as the Dock or the session's end
/// does, its reason `why` (the test hook's `aequit=`); any thread: sent from the main thread's run loop, no reply
/// waited for.
pub fn send_quit(why: Option<u32>) {
    let r = why.map(NSAppleEventDescriptor::descriptorWithTypeCode);
    send(&to_me(b"quit", r.as_deref().map(|r| (WHY, r))))
}

/// Sends this process a kAEOpenDocuments with file `p` by its pid, as Finder's Open does (the test hook's `aeopen=`);
/// any thread, as [`send_quit`].
pub fn send_open(p: &std::path::Path) {
    let Some(u) = objc2_foundation::NSURL::from_file_path(p) else {
        return eprintln!("x5desk: aeopen: no file URL for {}", p.display());
    };
    let l = NSAppleEventDescriptor::listDescriptor();
    l.insertDescriptor_atIndex(&NSAppleEventDescriptor::descriptorWithFileURL(&u), 0);
    send(&to_me(b"odoc", Some((code(b"----"), &l))))
}

/// Presses the app menu's Quit as Cmd-Q does, through its target and action, from the main thread's run loop between
/// winit's callbacks (the test hook's `askquit=`); any thread.
pub fn press_quit() {
    perform(sel!(pressQuit:))
}

/// Hides the app as Cmd-H does (the test hook's `hide=`), from the main thread's run loop; any thread.
pub fn hide() {
    perform(sel!(hideApp:))
}

/// The handler's class method `s` (taking nil) on the main thread's run loop, not waited for.
fn perform(s: objc2::runtime::Sel) {
    let none: Option<&AnyObject> = None;
    // SAFETY: NSObject's perform on the main thread: a selector of the class's that takes an object (nil), a BOOL
    unsafe {
        let _: () = msg_send![Handler::class(), performSelectorOnMainThread: s, withObject: none,
            waitUntilDone: Bool::NO];
    }
}

/// Watches for the open-documents and quit requests; main thread, before eframe runs.
pub fn watch() {
    let Some(mtm) = MainThreadMarker::new() else {
        return;
    };
    // SAFETY: NSObject's init
    let h: Retained<Handler> = unsafe { msg_send![Handler::alloc(mtm), init] };
    // SAFETY: `launching:` is the handler's, taking the notification; the name is AppKit's constant
    unsafe {
        NSNotificationCenter::defaultCenter().addObserver_selector_name_object(
            &h,
            sel!(launching:),
            Some(NSApplicationWillFinishLaunchingNotification),
            None,
        )
    };
    // neither the center nor the event manager keeps it
    std::mem::forget(h);
}

/// The UI's context, woken when a request comes.
pub fn wake(ctx: &egui::Context) {
    q().1 = Some(ctx.clone());
}

/// The files asked for since the last call.
pub fn take() -> Vec<PathBuf> {
    std::mem::take(&mut q().0)
}

/// The event's direct object: a list of file URLs, or one.
fn files(ev: &NSAppleEventDescriptor) -> Vec<PathBuf> {
    // SAFETY: paramDescriptorForKeyword: takes an AEKeyword, returns a descriptor or nil
    let d: Option<Retained<NSAppleEventDescriptor>> =
        unsafe { msg_send![ev, paramDescriptorForKeyword: code(b"----")] };
    let Some(d) = d else { return vec![] };
    let v = match d.numberOfItems() {
        // not a list
        0 => vec![d],
        n => (1..=n).filter_map(|i| d.descriptorAtIndex(i)).collect(),
    };
    // the URL's path as sent (its file system representation decomposes "ä"; the Library and the editor canonicalise
    // either way, which gives the name as stored)
    v.iter()
        .filter_map(|d| Some(PathBuf::from(d.fileURLValue()?.path()?.to_string())))
        .collect()
}

fn push(v: Vec<PathBuf>) {
    if v.is_empty() {
        return;
    }
    let ctx = {
        let mut g = q();
        g.0.extend(v);
        g.1.clone()
    };
    if let Some(c) = ctx {
        // a minimised window runs no UI to take them: back, as a document app shows what it opens
        c.send_viewport_cmd(egui::ViewportCommand::Minimized(false));
        c.request_repaint();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use objc2_foundation::NSURL;
    use std::path::Path;

    /// An `odoc` event with that direct object.
    fn odoc(d: &NSAppleEventDescriptor) -> Retained<NSAppleEventDescriptor> {
        let none: Option<&NSAppleEventDescriptor> = None;
        // SAFETY: the class method and setter with their argument types (AEEventClass, AEEventID, the target,
        // AEReturnID, AETransactionID; the descriptor and its AEKeyword)
        unsafe {
            let e: Retained<NSAppleEventDescriptor> = msg_send![
                NSAppleEventDescriptor::class(),
                appleEventWithEventClass: code(b"aevt"), eventID: code(b"odoc"),
                targetDescriptor: none, returnID: -1i16, transactionID: 0i32
            ];
            let _: () = msg_send![&e, setParamDescriptor: d, forKeyword: code(b"----")];
            e
        }
    }

    fn url(p: &str) -> Retained<NSAppleEventDescriptor> {
        NSAppleEventDescriptor::descriptorWithFileURL(&NSURL::from_file_path(p).unwrap())
    }

    /// A list of files (LaunchServices), one file (AppleScript's `open`), nothing that is a file; queued until taken.
    #[test]
    fn odoc_files() {
        let l = NSAppleEventDescriptor::listDescriptor();
        for p in ["/v/VID_1_00_001.insv", "/v/ä b.mp4"] {
            l.insertDescriptor_atIndex(&url(p), 0);
        }
        let two = files(&odoc(&l));
        assert_eq!(
            two,
            [Path::new("/v/VID_1_00_001.insv"), Path::new("/v/ä b.mp4")]
        );
        assert_eq!(
            files(&odoc(&url("/v/IMG.insp"))),
            [Path::new("/v/IMG.insp")]
        );
        assert!(files(&odoc(&NSAppleEventDescriptor::nullDescriptor())).is_empty());
        push(two.clone());
        assert_eq!(take(), two);
        assert!(take().is_empty());
    }

    /// A kAEQuitApplication event, its reason `why` (a type code, or with `en` an enumerated one) as a parameter or
    /// (`attr`) an attribute.
    fn quit(why: Option<&[u8; 4]>, en: bool, attr: bool) -> Retained<NSAppleEventDescriptor> {
        let none: Option<&NSAppleEventDescriptor> = None;
        // SAFETY: as `odoc`'s; the setters take a descriptor and an AEKeyword
        unsafe {
            let e: Retained<NSAppleEventDescriptor> = msg_send![
                NSAppleEventDescriptor::class(),
                appleEventWithEventClass: code(b"aevt"), eventID: code(b"quit"),
                targetDescriptor: none, returnID: -1i16, transactionID: 0i32
            ];
            if let Some(w) = why {
                let d = match en {
                    true => NSAppleEventDescriptor::descriptorWithEnumCode(code(w)),
                    false => NSAppleEventDescriptor::descriptorWithTypeCode(code(w)),
                };
                match attr {
                    true => {
                        let _: () = msg_send![&e, setAttributeDescriptor: &*d, forKeyword: WHY];
                    }
                    false => {
                        let _: () = msg_send![&e, setParamDescriptor: &*d, forKeyword: WHY];
                    }
                }
            }
            e
        }
    }

    /// The reroute's decision: a plain quit (no reason, the Dock's or a script's) and one of another reason become the
    /// window's close, which may ask; one whose reason says the session ends (log out, restart, shut down, quit all;
    /// a type or an enumerated code, a parameter or an attribute) goes on to AppKit's quit without asking.
    #[test]
    fn quit_reasons() {
        assert_eq!(reason(&quit(None, false, false)), None);
        assert!(
            !ends(reason(&quit(None, false, false))),
            "a plain quit asks"
        );
        for c in ENDS {
            for (en, attr) in [(false, false), (true, false), (false, true)] {
                let r = reason(&quit(Some(c), en, attr));
                assert_eq!(r, Some(code(c)), "{c:?} en {en} attr {attr}");
                assert!(ends(r), "{c:?}");
            }
        }
        for c in [b"quit", b"slep", b"xxxx"] {
            assert!(!ends(reason(&quit(Some(c), false, false))), "{c:?} asks");
        }
        assert!(!ends(None) && ends(Some(code(b"rlgo"))));
    }
}
