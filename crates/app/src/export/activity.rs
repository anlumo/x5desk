//! Activity, the rail's place for jobs: the exports in rows (name, tag, what it makes, progress, speed and time left
//! while it runs; cancel, retry, show in folder, open) grouped running, waiting and finished, Clear finished; at the
//! side where they go and the disk's free space. The downloads and the agents' jobs join it in its own stage.

use super::{sheet::small, *};
use crate::{theme::*, viewer};
use egui::{Align, FontId, Layout, Sense, Ui, pos2, vec2};

/// What a row's button asks for.
#[derive(Clone, Copy)]
enum Act {
    Cancel,
    Open,
    Show,
    Retry,
    Remove,
}

/// `1:12`: a job's time.
fn mmss(s: f64) -> String {
    let s = s.max(0.0) as u64;
    match s {
        0..3600 => format!("{}:{:02}", s / 60, s % 60),
        _ => format!("{}:{:02}:{:02}", s / 3600, s / 60 % 60, s % 60),
    }
}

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
    /// Activity; returns a finished output to open in the library.
    pub fn ui(&mut self, ui: &mut Ui) -> Option<PathBuf> {
        let sts: Vec<St> = self.items.iter().map(|i| i.st()).collect();
        let n = |g| sts.iter().filter(|s| group(s) == g).count();
        let (run, wait, over) = (n(0), n(1), n(2));
        let mut clear = false;
        egui::Panel::top("activity head")
            .frame(egui::Frame::new().inner_margin(egui::Margin::symmetric(20, 14)))
            .show(ui, |ui| {
                ui.horizontal(|ui| {
                    ui.vertical(|ui| {
                        ui.spacing_mut().item_spacing.y = 2.0;
                        ui.label(
                            egui::RichText::new(t("Activity"))
                                .font(semibold(20.0))
                                .color(TEXT),
                        );
                        let s = match (run, wait) {
                            (0, 0) => t("Nothing running · exports").into(),
                            (r, 0) => tr!("{r} running · exports", r),
                            (0, w) => tr!("{w} waiting · exports", w),
                            (r, w) => tr!("{r} running · {w} waiting · exports", r, w),
                        };
                        ui.label(egui::RichText::new(s).size(12.0).color(QUIET));
                    });
                    ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                        clear = btn(ui, None, "Clear finished", false, false, None, over > 0)
                            .on_hover_text(t(
                                "Take the done, failed and canceled jobs off the list",
                            ))
                            .clicked();
                    });
                });
                if let Some(e) = &self.err {
                    ui.colored_label(DANGER, e);
                }
            });
        if clear {
            self.items.retain(|i| !i.over());
            if let Some(n) = &mut self.log {
                *n = 0;
            }
        }
        if ui.available_width() >= 880.0 {
            egui::Panel::right("activity side")
                .resizable(false)
                .exact_size(300.0)
                .frame(
                    egui::Frame::new()
                        .fill(PANEL)
                        .inner_margin(egui::Margin::symmetric(16, 18)),
                )
                .show(ui, |ui| self.side(ui));
        }
        let mut acts = vec![];
        egui::CentralPanel::no_frame().show(ui, |ui| {
            egui::ScrollArea::vertical()
                .auto_shrink(false)
                .show(ui, |ui| {
                    egui::Frame::new()
                        .inner_margin(egui::Margin {
                            left: 20,
                            right: 20,
                            top: 18,
                            bottom: 24,
                        })
                        .show(ui, |ui| acts = self.list(ui, &sts, run))
                })
        });
        let mut open = None;
        // the last first: an index stays valid while later ones go
        acts.sort_by_key(|a| std::cmp::Reverse(a.0));
        for (i, a) in acts {
            let it = &self.items[i];
            match a {
                Act::Cancel => it.stop.store(true, Relaxed),
                Act::Open => open = Some(it.path.clone()),
                Act::Show => self.err = reveal(&it.path).err(),
                Act::Retry => self.err = self.retry(i).err(),
                Act::Remove => _ = self.take(i),
            }
        }
        open
    }

    /// The jobs in their groups (`sts`: their states, `run` of them running); what their buttons ask for.
    fn list(&self, ui: &mut Ui, sts: &[St], run: usize) -> Vec<(usize, Act)> {
        ui.set_width(ui.available_width());
        ui.spacing_mut().item_spacing.y = 18.0;
        if self.items.is_empty() {
            let s = "Nothing yet. Export… in the Viewer, the Library, the editor or Effects queues a job here; it \
                     runs while you keep working.";
            viewer::text(ui, s, 13.0, SECOND);
        }
        let mut acts = vec![];
        for (g, title) in ["Running", "Waiting", "Finished"].into_iter().enumerate() {
            let mine: Vec<usize> = (0..sts.len()).filter(|&i| group(&sts[i]) == g).collect();
            if mine.is_empty() {
                continue;
            }
            ui.vertical(|ui| {
                ui.spacing_mut().item_spacing.y = 6.0;
                ui.horizontal(|ui| {
                    caps(ui, title);
                    let n = egui::RichText::new(mine.len().to_string()).font(medium(11.0));
                    ui.label(n.color(QUIET));
                });
                for (j, &i) in mine.iter().enumerate() {
                    // a waiting job comes after the one before it, the first after the one running
                    let before = match (g, j) {
                        (1, 0) if run > 0 => Some(t("the export running now").into()),
                        (1, j) if j > 0 => Some(name(&self.items[mine[j - 1]].path)),
                        _ => None,
                    };
                    if let Some(a) = self.row(ui, i, &sts[i], before.as_deref()) {
                        acts.push((i, a))
                    }
                }
            });
        }
        acts
    }

    /// One job's row; what its buttons ask for.
    fn row(&self, ui: &mut Ui, i: usize, st: &St, before: Option<&str>) -> Option<Act> {
        let it = &self.items[i];
        let (bar, s1, mut s2, bad) = status(st, before);
        let mut tip = None;
        // a failure naming the job's own file first: the reason alone, all of it on hover
        let dir = it.path.parent().map(|d| d.display().to_string());
        if let (St::Failed(e), Some(d)) = (st, dir)
            && let Some((_, r)) = e.strip_prefix(&d).and_then(|e| e.split_once(": "))
        {
            (s2, tip) = (r.into(), Some(e.clone()));
        }
        if let St::Done(p, _) = st {
            s2 = match (p.total, std::fs::metadata(&it.path)) {
                (1, _) => t("JPEG").into(),
                (_, Ok(m)) => crate::camera::mb(m.len()),
                _ => String::new(),
            };
            tip = Some(it.note()).filter(|n| !n.is_empty());
        }
        let acts: &[(&str, Act)] = match st {
            St::Queued | St::Pass(..) | St::Run(_) => &[("Cancel", Act::Cancel)],
            St::Done(..) => &[("Show in folder", Act::Show), ("Open", Act::Open)],
            _ if it.again.is_some() => &[("Retry", Act::Retry), ("Remove", Act::Remove)],
            _ => &[("Remove", Act::Remove)],
        };
        let mut hit = None;
        egui::Frame::new()
            .fill(SURFACE)
            .stroke((1.0, DIVIDER))
            .corner_radius(10)
            .inner_margin(egui::Margin::symmetric(14, 10))
            .show(ui, |ui| {
                // as tall as the name, its line and the bar: the parts centred in it
                let h = if bar.is_some() { 49.0 } else { 37.0 };
                let w = ui.available_width();
                ui.allocate_ui_with_layout(
                    vec2(w, h),
                    Layout::left_to_right(Align::Center),
                    |ui| {
                        ui.set_height(h);
                        ui.spacing_mut().item_spacing.x = 14.0;
                        let (r, _) = ui.allocate_exact_size(vec2(32.0, 32.0), Sense::hover());
                        let p = ui.painter();
                        p.rect(r, 8.0, RAISED, (1.0, LINE), egui::StrokeKind::Inside);
                        let d = if it.path.extension().is_some_and(|e| e == "jpg") {
                            viewer::GRAB
                        } else {
                            viewer::EXPORT
                        };
                        icon(
                            p,
                            egui::Rect::from_center_size(r.center(), vec2(18.0, 18.0)),
                            d,
                            2.0,
                            SECOND,
                        );
                        // the buttons' and the status column's widths, the rest for the name
                        let aw: f32 = (acts.iter())
                            .map(|a| {
                                ui.painter()
                                    .layout_no_wrap(t(a.0).into(), medium(12.0), TEXT)
                                    .size()
                                    .x
                                    + 28.0
                            })
                            .sum();
                        let sw = if ui.available_width() > 720.0 {
                            220.0
                        } else {
                            170.0
                        };
                        let mw = (ui.available_width() - aw - sw - 28.0).max(120.0);
                        ui.allocate_ui_with_layout(
                            vec2(mw, 0.0),
                            Layout::top_down(Align::Min),
                            |ui| {
                                ui.set_width(mw);
                                ui.spacing_mut().item_spacing.y = 3.0;
                                // the name, cut short to leave its tag room
                                let p = ui.painter();
                                let g = p.layout_no_wrap(t("Export").into(), medium(11.0), SECOND);
                                let mut j = egui::text::LayoutJob::simple_singleline(
                                    name(&it.path),
                                    semibold(13.0),
                                    TEXT,
                                );
                                j.wrap = egui::text::TextWrapping::truncate_at_width(
                                    mw - g.size().x - 20.0,
                                );
                                let n = p.layout_job(j);
                                let (r, res) =
                                    ui.allocate_exact_size(vec2(mw, 18.0), Sense::hover());
                                let y = r.center().y;
                                let tag = egui::Rect::from_center_size(
                                    pos2(r.left() + n.size().x + 14.0 + g.size().x / 2.0, y),
                                    g.size() + vec2(12.0, 2.0),
                                );
                                let p = ui.painter();
                                p.galley(pos2(r.left(), y - n.size().y / 2.0), n, TEXT);
                                p.rect(tag, 4.0, RAISED, (1.0, LINE), egui::StrokeKind::Inside);
                                p.galley(tag.center() - g.size() / 2.0, g, SECOND);
                                res.on_hover_text(it.path.display().to_string());
                                ui.add(
                                    egui::Label::new(
                                        egui::RichText::new(&it.sub).size(12.0).color(QUIET),
                                    )
                                    .truncate(),
                                )
                                .on_hover_text(&it.name);
                                if let Some(f) = bar {
                                    ui.add_space(5.0);
                                    let (r, _) =
                                        ui.allocate_exact_size(vec2(mw, 4.0), Sense::hover());
                                    ui.painter().rect_filled(r, 2.0, LINE);
                                    let fr = egui::Rect::from_min_size(
                                        r.min,
                                        vec2(r.width() * f.clamp(0.0, 1.0), 4.0),
                                    );
                                    ui.painter().rect_filled(fr, 2.0, TEXT);
                                }
                            },
                        );
                        ui.allocate_ui_with_layout(
                            vec2(sw, 0.0),
                            Layout::top_down(Align::Min),
                            |ui| {
                                ui.set_width(sw);
                                ui.spacing_mut().item_spacing.y = 2.0;
                                let c = if bad { DANGER } else { TEXT };
                                let r = ui.add(
                                    egui::Label::new(egui::RichText::new(&s1).size(12.0).color(c))
                                        .truncate(),
                                );
                                if let Some(t) = &tip {
                                    r.on_hover_text(t);
                                }
                                if !s2.is_empty() {
                                    ui.add(
                                        egui::Label::new(
                                            egui::RichText::new(&s2).size(12.0).color(QUIET),
                                        )
                                        .truncate(),
                                    )
                                    .on_hover_text(tip.as_ref().unwrap_or(&s2));
                                }
                            },
                        );
                        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                            ui.spacing_mut().item_spacing.x = 6.0;
                            for (s, a) in acts.iter().rev() {
                                if small(ui, s, true).clicked() {
                                    hit = Some(*a)
                                }
                            }
                        });
                    },
                );
            });
        hit
    }

    /// Where exports go, the disk's free space.
    fn side(&mut self, ui: &mut Ui) {
        ui.spacing_mut().item_spacing.y = 10.0;
        caps(ui, "Where files go");
        ui.horizontal(|ui| {
            ui.label(egui::RichText::new(t("Exports")).size(12.0).color(QUIET));
            ui.add(
                egui::Label::new(
                    egui::RichText::new(sheet::tilde(&self.dest)).font(FontId::monospace(12.0)),
                )
                .wrap(),
            )
            .on_hover_text(self.dest.display().to_string());
        });
        viewer::text(
            ui,
            "Each export can go elsewhere: Save as, in the Export sheet.",
            12.0,
            QUIET,
        );
        ui.add_space(12.0);
        caps(ui, "This disk");
        // looked up again every few seconds
        if (self.disk.as_ref()).is_none_or(|d| d.0.elapsed().as_secs() >= 5 || d.1 != self.dest) {
            self.disk = Some((
                Instant::now(),
                self.dest.clone(),
                sheet::free_at(&self.dest),
            ));
        }
        let free = self.disk.as_ref().and_then(|d| d.2);
        let s = free.map_or(t("Its free space is unknown").into(), |f| {
            tr!("{size} free", size = sheet::about(f))
        });
        ui.label(egui::RichText::new(s).size(12.0).color(SECOND));
    }
}

/// A path's file name.
fn name(p: &Path) -> String {
    p.file_name()
        .map_or(String::new(), |n| n.to_string_lossy().into())
}
