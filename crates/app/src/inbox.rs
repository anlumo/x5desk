//! What other threads and AppKit's callbacks ask of the window, carried out in its `logic` pass (`App::logic`, which
//! eframe also runs while the window is hidden, after a repaint request): each push wakes the window, and the pass
//! takes the queue with `mem::take` (it runs twice in a discarded pass). An ask before the window is up waits for it
//! ([`wake`]). Asks that want an answer carry their own sender.

use eframe::egui;
use std::{
    path::PathBuf,
    sync::{Arc, Mutex, MutexGuard, PoisonError},
};

/// What is asked.
#[derive(Debug, PartialEq)]
pub enum Ask {
    /// a close as by the window's close button, which the unsaved project's question or the quit question may hold
    /// up: macOS's plain Quit (the app menu's, Cmd-Q, the Dock's: `finder.rs`) and the test hook's `askclose=`
    Close,
    /// an agent's open in the Viewer (`open_file`, `library::agent`), answered through it
    Open(Arc<crate::library::agent::Opening>),
    /// a file opened as the user opens one, a drop's way (the Library shown with it): the test hook's `uopen=`
    Show(PathBuf),
    /// the project changed as an edit changes it (its denoise, an undo step): the test hook's `pedit=`; `logic` only
    /// counts it and the next `ui` pass changes the project (none while the window is hidden), as the user's edits
    /// are made, so no ask touches the project between a `ui` pass and the next `logic` (`finder::ASKS` takes the
    /// project as the end of the last `ui` pass saw it)
    Edit,
    /// a menu command (`menu.rs`): macOS's bar (an item's `run:`, the Edit responder's actions, `menu/mac.rs`) and the
    /// test hook's `menu=` without it; `fronted`, the bar's `run:` showed the window for it already (`finder::front`).
    /// `logic` runs Mark Highlight at once, drops a command on the window's content while it is hidden, brings a
    /// minimised window back for one that shows something, and queues the rest for the next `ui` pass
    Menu {
        cmd: crate::menu::Cmd,
        fronted: bool,
    },
}

/// The asks not taken yet, and the window's context once it is up.
static Q: Mutex<(Vec<Ask>, Option<egui::Context>)> = Mutex::new((Vec::new(), None));

fn q() -> MutexGuard<'static, (Vec<Ask>, Option<egui::Context>)> {
    Q.lock().unwrap_or_else(PoisonError::into_inner)
}

/// The window's context, woken by each ask: those asked before it was up are taken at its next pass.
pub fn wake(ctx: &egui::Context) {
    let mut g = q();
    g.1 = Some(ctx.clone());
    if !g.0.is_empty() {
        ctx.request_repaint()
    }
}

/// Asks `a` and wakes the window (a repaint request, so a hidden window runs its `logic` pass).
pub fn push(a: Ask) {
    push_all([a])
}

/// Asks `asks` together, so one `logic` pass takes them all (the test hook's `menu=`: a file's items run in one `ui`
/// pass), and wakes the window.
pub fn push_all(asks: impl IntoIterator<Item = Ask>) {
    let ctx = {
        let mut g = q();
        g.0.extend(asks);
        g.1.clone()
    };
    if let Some(c) = ctx {
        c.request_repaint()
    }
}

/// The asks since the last call.
pub fn take() -> Vec<Ask> {
    std::mem::take(&mut q().0)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A context with no repaint pending (its first passes run).
    fn calm() -> egui::Context {
        let ctx = egui::Context::default();
        for _ in 0..3 {
            let mut o = ctx.run_ui(Default::default(), |_| {});
            o.textures_delta.clear();
        }
        assert!(!ctx.has_requested_repaint());
        ctx
    }

    /// Asks wait for the window's context and wake it once it is there, then each push wakes it; each is taken once;
    /// several pushed at once are taken together, in order.
    #[test]
    fn asks() {
        let ctx = calm();
        wake(&ctx);
        assert!(!ctx.has_requested_repaint(), "nothing waits");
        let ctx = calm();
        q().1 = None;
        push(Ask::Close);
        assert!(!ctx.has_requested_repaint());
        wake(&ctx);
        assert!(ctx.has_requested_repaint(), "woken for what waited");
        assert_eq!(take(), [Ask::Close]);
        assert!(take().is_empty());
        let ctx = calm();
        wake(&ctx);
        push(Ask::Close);
        assert!(ctx.has_requested_repaint(), "woken by a push");
        push(Ask::Close);
        assert_eq!(take().len(), 2);
        // a menu command likewise, taken once
        let m = Ask::Menu {
            cmd: crate::menu::Cmd::Place(1),
            fronted: false,
        };
        let ctx = calm();
        wake(&ctx);
        push(Ask::Menu {
            cmd: crate::menu::Cmd::Place(1),
            fronted: false,
        });
        assert!(ctx.has_requested_repaint(), "woken by a menu's ask");
        assert_eq!(take(), [m]);
        assert!(take().is_empty());
        // several at once, taken together, in order
        let ctx = calm();
        wake(&ctx);
        let menu = |p| Ask::Menu {
            cmd: crate::menu::Cmd::Place(p),
            fronted: false,
        };
        push_all([menu(2), menu(0)]);
        assert!(ctx.has_requested_repaint(), "woken");
        assert_eq!(take(), [menu(2), menu(0)]);
    }
}
