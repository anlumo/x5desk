//! The exports in Activity (`crate::activity`): a row per job (name, what it makes, progress, speed and time left
//! while it runs; Cancel, Retry, Remove, Show in folder, Open), what its buttons do, Clear finished.

use super::*;
use crate::{
    activity::{Act, Kind, Row, mmss},
    viewer,
};

/// A row's state: the bar's fill (None: no bar), its two lines, and whether it failed.
pub(crate) fn status(st: &St, before: Option<&str>) -> (Option<f32>, String, String, bool) {
    let f = |k: usize, n: usize| Some(k as f32 / n.max(1) as f32);
    match st {
        St::Queued => {
            let s = before.map_or(t("next").into(), |b| tr!("after {b}", b));
            (None, t("Queued").into(), s, false)
        }
        St::Pass(k, n, w) => (
            f(*k, *n),
            tr!("Finding {what}", what = t(w)),
            tr!("{k} of {n} frames", k, n),
            false,
        ),
        St::Run(p) if p.done == 0 => (Some(0.0), t("Starting").into(), String::new(), false),
        St::Run(p) => (
            f(p.done as usize, p.total as usize),
            tr!("{k} of {n} frames", k = p.done, n = p.total),
            tr!(
                "{fps} frames/s · {eta} left",
                fps = format_args!("{:.1}", p.fps),
                eta = mmss(p.eta)
            ),
            false,
        ),
        St::Done(_, s) => (None, tr!("Done in {t}", t = mmss(*s)), String::new(), false),
        St::Failed(e) => (None, t("Failed").into(), e.clone(), true),
        St::Cancelled => (None, t("Canceled").into(), String::new(), false),
    }
}

/// A job's group: running 0, waiting 1, finished 2.
fn group(s: &St) -> usize {
    match s {
        St::Pass(..) | St::Run(_) => 0,
        St::Queued => 1,
        _ => 2,
    }
}

/// Shows `p` in the file manager: macOS and Windows with the file selected, elsewhere its folder (`xdg-open`).
pub(crate) fn reveal(p: &Path) -> Result<(), String> {
    use std::process::Command;
    #[cfg(target_os = "macos")]
    let c = Command::new("open").arg("-R").arg(p).spawn();
    #[cfg(windows)]
    let c = Command::new("explorer")
        .arg(format!("/select,{}", p.display()))
        .spawn();
    #[cfg(all(unix, not(target_os = "macos")))]
    let c = Command::new("xdg-open")
        .arg(p.parent().unwrap_or(p))
        .spawn();
    let mut c = c.map_err(|e| tr!("Show in folder: {e}", e))?;
    // reaped off the UI thread
    thread::spawn(move || c.wait());
    Ok(())
}

impl Exp {
    /// The jobs as Activity's rows, in their order.
    pub(crate) fn rows(&self) -> Vec<Row> {
        let sts: Vec<St> = self.items.iter().map(|i| i.st()).collect();
        let run = sts.iter().any(|s| group(s) == 0);
        let mut prev: Option<&Path> = None;
        let mut v = vec![];
        for (i, (it, st)) in self.items.iter().zip(&sts).enumerate() {
            let g = group(st);
            // a waiting job comes after the one before it, the first after the one running
            let before = match (g, prev) {
                (1, Some(p)) => Some(name(p)),
                (1, None) if run => Some(t("the export running now").into()),
                _ => None,
            };
            if g == 1 {
                prev = Some(&it.path)
            }
            let (bar, s1, mut s2, bad) = status(st, before.as_deref());
            let mut why = None;
            // a failure naming the job's own file first: the reason alone, all of it on hover
            let dir = it.path.parent().map(|d| d.display().to_string());
            if let (St::Failed(e), Some(d)) = (st, dir)
                && let Some((_, r)) = e.strip_prefix(&d).and_then(|e| e.split_once(": "))
            {
                (s2, why) = (r.into(), Some(e.clone()));
            }
            if let St::Done(p, _) = st {
                s2 = match (p.total, std::fs::metadata(&it.path)) {
                    (1, _) => t("JPEG").into(),
                    (_, Ok(m)) => crate::camera::mb(m.len()),
                    _ => String::new(),
                };
                why = Some(it.note()).filter(|n| !n.is_empty());
            }
            let acts = match st {
                St::Queued | St::Pass(..) | St::Run(_) => vec![Act::Cancel],
                St::Done(..) => vec![Act::Show, Act::Open],
                _ if it.again.is_some() => vec![Act::Retry, Act::Remove],
                _ => vec![Act::Remove],
            };
            let icon = match it.path.extension().is_some_and(|e| e == "jpg") {
                true => viewer::GRAB,
                false => viewer::EXPORT,
            };
            v.push(Row {
                kind: Kind::Export,
                i,
                grp: g,
                icon,
                name: name(&it.path),
                tip: it.path.display().to_string(),
                sub: it.sub.clone(),
                bar,
                s1,
                s2,
                why,
                bad,
                acts,
            });
        }
        v
    }

    /// Does `a` to job `i`: returns a finished output to open in the Library.
    pub(crate) fn act(&mut self, i: usize, a: Act) -> Result<Option<PathBuf>, String> {
        let Some(it) = self.items.get(i) else {
            return Ok(None);
        };
        match a {
            Act::Cancel | Act::Stop => it.stop.store(true, Relaxed),
            Act::Open => return Ok(Some(it.path.clone())),
            Act::Show => reveal(&it.path)?,
            Act::Retry => self.retry(i)?,
            Act::Remove => _ = self.take(i),
            Act::Resume => {}
        }
        Ok(None)
    }

    /// Clear finished: the done, failed and cancelled jobs off the list.
    pub(crate) fn clear(&mut self) {
        self.items.retain(|i| !i.over());
        if let Some(n) = &mut self.log {
            *n = 0;
        }
    }
}

/// A path's file name.
fn name(p: &Path) -> String {
    p.file_name()
        .map_or(String::new(), |n| n.to_string_lossy().into())
}
