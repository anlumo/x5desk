//! The effects (PLAN.md milestone 9, group 14) on crate effects, in the editor's Effects tab: the selected clip's
//! recording, the clip's span the range it starts with (`Editor::spec`). Each effect with its parameters; a preview
//! (the effect over the range up to its out point at preview size, on a thread, shown as the frame it makes); "Export"
//! (the Export sheet for a job with the effect as its hook, 360) and, for the editing presets, "Add to timeline" (their
//! clips onto the timeline's end), "Replace the clip" or "Export" (flat). The effects that need a still camera check
//! the gyro over the range and warn; they stitch with the direction lock (every frame into the same world directions).
//! The subject effects take a tracking run of the recording (the editor's, else the Viewer's), re-expressed in the
//! frame the effect stitches with; Passing Vehicle takes the vehicles overtaking close by that an auto framing run of
//! it found. New Sky takes a picture the user picks (or a gradient of its own) and turns it with the gyro so it stays
//! put in the world.

use crate::{
    BURN, GATE, ai,
    export::{
        Exp, Lab as Job, Maker, PRESETS, Spec, Tl,
        sheet::{bar as inline, row},
    },
    gyro,
    l10n::t,
    theme::*,
    viewer,
};
use effects::{Clones, Light, Map};
use eframe::egui::{self, Ui, vec2};
use glam::Quat;
use std::{
    path::PathBuf,
    sync::{
        Arc, Mutex,
        atomic::{AtomicBool, Ordering::Relaxed},
        mpsc,
    },
    thread,
};
use stitch::View;
use video::Gpu;

/// Preview width (2:1), the last stretch of the range an accumulating preview runs over (frames), the turn (degrees)
/// past which a still-camera effect warns: a camera on a stick held still sways by about 5° (v627, v635 on a
/// railing), one carried along turns by tens.
const PW: u32 = 2048;
const SPAN: usize = 300;
const TURN: f64 = 10.0;
/// Why Passing Vehicle has no pass to follow.
const NO_PASSES: &str = "Key the clip by auto framing (Reframe) first, or tick Auto framing in the Viewer: its analysis \
                         finds the vehicles overtaking close by";
/// New Sky's gradients (`effects::gradient`): name, zenith, horizon.
const GRADS: [(&str, [u8; 3], [u8; 3]); 2] = [
    ("Clear", [40, 95, 190], [190, 215, 240]),
    ("Dusk", [25, 35, 90], [250, 160, 90]),
];
/// New Sky's preview: the last frames of the range (the mask's memory lasts a fraction of a second).
const SKY_SPAN: usize = 30;
/// The editing presets' preview: cells of a 2 × 2 grid.
const CW: u32 = 640;
const CH: u32 = 360;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Fx {
    Empty,
    Trails,
    Stack,
    Delay,
    Freeze,
    Echo,
    Planets,
    Sky,
    StopMotion,
    Orbit,
    Roll,
    Framing,
    Spin,
    PullOut,
    Dolly,
    Passing,
}

/// Effects: kind, name, key (test hook, file names), what it does.
#[rustfmt::skip]
pub const FXS: [(Fx, &str, &str, &str); 16] = [
    (Fx::Empty,      "Empty Scene",     "empty",    "The median of frames across the range: whoever passes by is gone (a still camera)"),
    (Fx::Trails,     "Light Trails",    "trails",   "Bright lights leave trails (a still camera)"),
    (Fx::Stack,      "Frame Stack",     "stack",    "Frames stacked: the noise settles, or with Maximum the stars draw trails (a still camera)"),
    (Fx::Delay,      "Frame Delay",     "delay",    "Each part of the picture lags behind by its place: a time slice"),
    (Fx::Freeze,     "Freeze Trail",    "freeze",   "Copies of the tracked subject stay behind as it moves (a still camera)"),
    (Fx::Echo,       "Echo Trail",      "echo",     "The tracked subject's past selves follow it (a still camera)"),
    (Fx::Planets,    "Planet Pair",     "planets",  "The tiny planet and its sky world side by side"),
    (Fx::Sky,        "New Sky",         "sky",      "The sky replaced by a panorama that stays put in the world"),
    (Fx::StopMotion, "Stop Motion",     "stopmotion", "Freeze frames a step of source apart"),
    (Fx::Orbit,      "Orbit Lapse",     "orbit",    "A hyperlapse orbiting out of a tiny planet"),
    (Fx::Roll,       "Roll Lapse",      "roll",     "A hyperlapse rolling the world over"),
    (Fx::Framing,    "Subject Framing", "framing",  "Framed on the tracked subject"),
    (Fx::Spin,       "Subject Spin",    "spin",     "Framed on the tracked subject while the picture turns"),
    (Fx::PullOut,    "Pull Out",        "pullout",  "Framed on the tracked subject, pulling out into a tiny planet"),
    (Fx::Dolly,      "Dolly Zoom",      "dolly",    "The tracked subject keeps its size while the background moves"),
    (Fx::Passing,    "Passing Vehicle", "passing",  "Follows a vehicle overtaking close by (found by the player's Auto framing)"),
];

impl Fx {
    pub fn parse(s: &str) -> Option<Fx> {
        FXS.iter().find(|f| f.2 == s).map(|f| f.0)
    }

    fn name(self) -> &'static str {
        FXS.iter().find(|f| f.0 == self).unwrap().1
    }

    fn key(self) -> &'static str {
        FXS.iter().find(|f| f.0 == self).unwrap().2
    }

    /// An editing preset (clips for the editor), not a pass on the frames.
    pub fn cut(self) -> bool {
        matches!(
            self,
            Fx::StopMotion
                | Fx::Orbit
                | Fx::Roll
                | Fx::Framing
                | Fx::Spin
                | Fx::PullOut
                | Fx::Dolly
                | Fx::Passing
        )
    }

    /// Needs a still camera: checks the gyro, stitches with the direction lock.
    fn still(self) -> bool {
        matches!(
            self,
            Fx::Empty | Fx::Trails | Fx::Stack | Fx::Freeze | Fx::Echo
        )
    }

    /// Needs the tracked subject.
    fn subject(self) -> bool {
        matches!(
            self,
            Fx::Freeze | Fx::Echo | Fx::Framing | Fx::Spin | Fx::PullOut | Fx::Dolly
        )
    }
}

/// The effects' parameters.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct P {
    /// Empty Scene: frames in the median
    pub n: u32,
    /// Light Trails: the light that enters, its half-life (s; 0 keeps it)
    pub light: Light,
    pub half: f32,
    /// Frame Stack: the maximum (trails) instead of the mean
    pub max: bool,
    /// Frame Delay: the largest delay (s), where it lags (0 by longitude from the view, 1 around the view, 2 left to
    /// right, 3 top to bottom), reversed
    pub span: f64,
    pub map: u8,
    pub rev: bool,
    /// Freeze Trail: a copy each `gap` of the subject's widths, `copies` shown; Echo Trail: `copies` selves `lag` s
    /// apart
    pub gap: f32,
    pub copies: u32,
    pub lag: f64,
    /// Planet Pair: stacked instead of side by side
    pub tall: bool,
    /// New Sky without a picture: the gradient (`GRADS`); how far the new sky's colour moves to the old one's
    pub grad: usize,
    pub tone: f32,
    /// editing presets: hyperlapse speed, turns, Stop Motion's step (s), the subject's share of the frame height,
    /// Pull Out's pull (s), Dolly Zoom's first field of view and Passing Vehicle's (°), the pass Passing Vehicle
    /// follows
    pub speed: f64,
    pub turns: f32,
    pub step: f64,
    pub fill: f32,
    pub out: f64,
    pub fov: f32,
    pub pass: usize,
}

impl Default for P {
    fn default() -> P {
        P {
            n: 16,
            light: Light {
                thr: 0.45,
                soft: 0.2,
                ..Light::default()
            },
            half: 4.0,
            max: false,
            span: 1.0,
            map: 0,
            rev: false,
            gap: 1.2,
            copies: 6,
            lag: 0.6,
            tall: false,
            grad: 0,
            tone: 0.6,
            speed: 4.0,
            turns: 1.0,
            step: 0.5,
            fill: 0.45,
            out: 2.0,
            fov: 80.0,
            pass: 0,
        }
    }
}

/// What the screen hands over: an effect job for the Export sheet, a timeline for it, or clips for the editor (with
/// the stabilisation their views are in).
pub enum Ask {
    Export(Spec, crate::export::Set, [f64; 2], Job),
    Timeline(Tl, crate::export::Set),
    Editor(edit::Timeline, (gyro::Mode, f64)),
}

/// A preview being made: its state, the picture (RGBA, w, h).
struct Pre {
    st: Mutex<ai::St>,
    px: Mutex<Option<(Vec<u8>, u32, u32)>>,
    stop: AtomicBool,
}

/// The gyro's turn (degrees) over a range (s) of a file.
type Turn = (PathBuf, [f64; 2], Option<f64>);

/// Test hook: the effect, the range, make the preview, export with these tokens (a preset key), open the Export sheet
/// for it as Export… does.
#[derive(Clone, Debug, Default)]
pub struct Hook {
    pub on: bool,
    pub fx: Option<Fx>,
    pub range: Option<[f64; 2]>,
    pub pre: bool,
    pub exp: Option<String>,
    pub sheet: bool,
}

pub struct Lab {
    g: Arc<Gpu>,
    cx: stitch::Ctx,
    ctx: egui::Context,
    pub fx: Fx,
    pub p: P,
    /// the selected clip's recording, its span (s), the tracking run and auto framing run of it (over), the range (s)
    src: Option<Spec>,
    span: Option<[f64; 2]>,
    trk: Option<Arc<ai::Track>>,
    frm: Option<Arc<ai::Track>>,
    pub range: [f64; 2],
    /// the gyro's turn over the range (degrees) for (file, range), a check out
    turn: Option<Turn>,
    tq: Option<mpsc::Receiver<Turn>>,
    pre: Option<(Fx, Arc<Pre>)>,
    /// the preview made, whether the tab has scrolled to it since, whether the viewer shows it large
    tex: Option<(Fx, egui::TextureHandle)>,
    seen: bool,
    pub big: bool,
    /// export preset: 360 for the passes, flat for the editing presets
    pano: usize,
    flat: usize,
    pub ask: Option<Ask>,
    pub err: Option<String>,
    hook: Option<Hook>,
    /// the test hook started the preview: show the screen
    pub show: bool,
    /// New Sky's picture (None: a gradient), the file dialog picking one
    pub sky: Option<PathBuf>,
    dlg: Option<mpsc::Receiver<Option<PathBuf>>>,
}

impl Lab {
    pub fn new(g: &Arc<Gpu>, cx: &stitch::Ctx, ctx: &egui::Context, hook: Option<Hook>) -> Lab {
        Lab {
            g: g.clone(),
            cx: cx.clone(),
            ctx: ctx.clone(),
            fx: hook.as_ref().and_then(|h| h.fx).unwrap_or(Fx::Trails),
            p: P::default(),
            src: None,
            span: None,
            trk: None,
            frm: None,
            range: [0.0; 2],
            turn: None,
            tq: None,
            pre: None,
            tex: None,
            seen: true,
            big: false,
            pano: 1,
            flat: 4,
            ask: None,
            err: None,
            hook,
            show: false,
            sky: None,
            dlg: None,
        }
    }

    /// Starts on Effects (test hook).
    pub fn first(&self) -> bool {
        self.hook.as_ref().is_some_and(|h| h.on)
    }

    /// The stabilisation an effect stitches with: the direction lock (no smoothing) for a still camera, else the
    /// source's.
    fn stab(&self, s: &Spec) -> (gyro::Mode, f64) {
        match self.fx.still() {
            true => (Some(stab::Lock::Direction), 0.0),
            false => (s.stab, s.smooth),
        }
    }

    /// Every frame: the recording and its span (the editor's selected clip: the range it starts with, else the whole
    /// recording), finished tracking and auto framing runs; replies; the test hook's steps.
    pub fn tick(
        &mut self,
        src: Option<(Spec, [f64; 2])>,
        trk: Option<Arc<ai::Track>>,
        frm: Option<Arc<ai::Track>>,
    ) {
        let (src, span) = src
            .filter(|s| !s.0.photo && s.0.files.len() == 1)
            .map_or((None, None), |(s, c)| (Some(s), Some(c)));
        if src.as_ref().map(|s| &s.files) != self.src.as_ref().map(|s| &s.files)
            || span != self.span
        {
            self.range = span
                .or(src.as_ref().map(|s| [0.0, s.dur]))
                .unwrap_or([0.0; 2]);
            (self.tex, self.turn, self.err) = (None, None, None);
            if let Some(r) = self.hook.as_ref().and_then(|h| h.range) {
                self.range = r;
            }
        }
        (self.src, self.span) = (src, span);
        self.trk = trk.filter(|t| t.st() == ai::St::Done);
        self.frm = frm.filter(|t| t.st() == ai::St::Done);
        if let Some(r) = &self.tq
            && let Ok(x) = r.try_recv()
        {
            (self.turn, self.tq) = (Some(x), None);
        }
        if let Some(r) = &self.dlg
            && let Ok(x) = r.try_recv()
        {
            self.dlg = None;
            if x.is_some() {
                (self.sky, self.tex) = (x, None);
            }
        }
        // the gyro's turn over the range, when the range or the clip changed
        if let Some(s) = &self.src
            && self.tq.is_none()
            && self
                .turn
                .as_ref()
                .is_none_or(|t| t.0 != s.files[0] || t.1 != self.range)
        {
            let (tx, rx) = mpsc::channel();
            let (f, r, ctx) = (s.files[0].clone(), self.range, self.ctx.clone());
            thread::spawn(move || {
                let t = effects::Clip::open(&f).ok().and_then(|c| {
                    let k0 = crate::clip::frame_at(&c.times, r[0]);
                    let k1 = crate::clip::frame_at(&c.times, r[1]);
                    c.turn(&(k0..=k1).step_by(5).collect::<Vec<_>>())
                });
                let _ = tx.send((f, r, t));
                ctx.request_repaint();
            });
            self.tq = Some(rx);
        }
        if let Some((fx, p)) = &self.pre
            && p.st.lock().unwrap_or_else(|e| e.into_inner()).over()
        {
            match p.st.lock().unwrap_or_else(|e| e.into_inner()).clone() {
                ai::St::Done => {
                    if let Some((px, w, h)) = p.px.lock().unwrap_or_else(|e| e.into_inner()).take()
                    {
                        let img =
                            egui::ColorImage::from_rgba_unmultiplied([w as usize, h as usize], &px);
                        self.tex = Some((
                            *fx,
                            self.ctx.load_texture("effects", img, Default::default()),
                        ));
                        self.seen = false;
                    }
                }
                ai::St::Cancelled => {}
                st => self.err = Some(st.line("Preview")),
            }
            self.pre = None;
        }
        // test hook: the preview, then the export, once the source (and a subject, if needed) is there
        if let Some(h) = &mut self.hook
            && self.src.is_some()
            && (!self.fx.subject() || self.trk.is_some())
            && (self.fx != Fx::Passing || self.frm.is_some())
            && self.pre.is_none()
        {
            if h.pre {
                h.pre = false;
                self.show = true;
                self.preview();
            } else if let Some(k) = h.exp.take() {
                let key = k.split(':').next().unwrap_or("");
                match PRESETS.iter().position(|p| p.0 == key) {
                    Some(i) if PRESETS[i].2 => self.pano = i,
                    Some(i) => self.flat = i,
                    None => eprintln!("x5desk lab: no preset {key}"),
                }
                let x = crate::export::parse(Default::default(), &k);
                if let Err(e) = x.and_then(|x| self.export(Some(x))) {
                    eprintln!("x5desk lab: {e}");
                    self.err = Some(e);
                }
            } else {
                // the sheet's request goes as Export…'s, not queued at once: with the hook done
                let sheet = h.sheet;
                self.hook = None;
                if let Err(e) = if sheet { self.export(None) } else { Ok(()) } {
                    eprintln!("x5desk lab: {e}");
                    self.err = Some(e);
                }
            }
        }
        if self.pre.is_some() {
            self.ctx
                .request_repaint_after(std::time::Duration::from_millis(100));
        }
    }

    /// Nothing pending (test hook): no preview being made, the hook's steps done.
    pub fn idle(&self) -> bool {
        self.pre.is_none() && self.hook.is_none() && self.ask.is_none()
    }

    /// The test hook drives the screen.
    pub fn hooked(&self) -> bool {
        self.hook.is_some()
    }

    /// The auto framing run of the recording and its passes (none while it is not there).
    fn passes(&self) -> Option<(&ai::Track, &[track::Pass])> {
        let s = self.src.as_ref()?;
        let t = self.frm.as_deref().filter(|t| t.file == s.files[0])?;
        Some((t, t.passes.get()?))
    }

    /// Passing Vehicle's range: pass `i` from a second before its last detection behind to a second after its first
    /// ahead.
    fn around(&mut self, i: usize) {
        let r = (self.passes()).and_then(|(t, p)| {
            let (x, ts) = (p.get(i)?, t.times.get()?);
            Some([(ts[x.a] - 1.0).max(0.0), ts[x.b] + 1.0])
        });
        if let (Some(r), Some(s)) = (r, &self.src) {
            (self.p.pass, self.range) = (i, [r[0], r[1].min(s.dur)]);
        }
    }

    /// The tracked subject per frame from the track's first frame, in the frame of `s` stitched with `st`, with the
    /// track's first frame; why not.
    fn boxes(&self, st: (gyro::Mode, f64)) -> Result<(usize, ai::Boxes), String> {
        let s = self.src.as_ref().ok_or(t("no clip"))?;
        let k = (self.trk.as_ref())
            .filter(|k| k.file == s.files[0])
            .ok_or(t("Track a subject in the player first"))?;
        Ok((k.k0, k.boxes(st)?))
    }

    /// The effect's hook maker for a job whose output frame k shows source frame `k0` + k of a clip at `fps`.
    fn maker(&self, fps: f64, k0: usize) -> Result<Maker, String> {
        let (fx, p, cx, pic) = (self.fx, self.p, self.cx.clone(), self.sky.clone());
        let s = self.src.as_ref().ok_or(t("no clip"))?;
        let (view, file, st) = (s.view, s.files[0].clone(), self.stab(s));
        let sub = match fx.subject() {
            true => Some(self.boxes(self.stab(s))?),
            false => None,
        };
        let frames = ((self.range[1] - self.range[0]) * fps).max(1.0) as u64;
        Ok(Box::new(move |g, w, h, f| {
            let sx = effects::Ctx::new(&g.device, &g.queue);
            let subj = move |k: u64| {
                let (t0, b) = sub.as_ref()?;
                *b.get((k0 + k as usize).checked_sub(*t0)?)?
            };
            Ok(match fx {
                Fx::Empty => {
                    // the ring spans the range: every `every`-th frame enters it
                    let n = p.n.clamp(2, 64);
                    effects::Median::new(&sx, w, h, n, f).hook(frames.div_ceil(n as u64).max(1))
                }
                Fx::Trails => {
                    let light = Light {
                        decay: match p.half {
                            h if h > 0.0 => 0.5f32.powf(1.0 / (h * fps as f32)),
                            _ => 1.0,
                        },
                        ..p.light
                    };
                    effects::Trails::new(&sx, w, h, f, light).hook([0.0, f64::INFINITY])
                }
                Fx::Stack => effects::Stack::new(&sx, w, h, p.max).hook(|_| Quat::IDENTITY),
                Fx::Delay => {
                    let n = ((p.span * fps).round() as u32 + 1).clamp(2, 64);
                    let d = track::dir(view.yaw, view.pitch);
                    let map =
                        [Map::Lon(d), Map::Dir(d), Map::Cols, Map::Rows][p.map.min(3) as usize];
                    let mut x = effects::Delay::new(&sx, w, h, n, f, map);
                    x.rev = p.rev;
                    x.hook()
                }
                Fx::Freeze | Fx::Echo => {
                    let m = match fx {
                        Fx::Freeze => Clones::Freeze {
                            gap: p.gap,
                            n: p.copies.clamp(1, 16),
                        },
                        _ => Clones::Echo {
                            lag: ((p.lag * fps).round() as u32).max(1),
                            n: p.copies.clamp(1, 8),
                        },
                    };
                    // the person network runs through burn, which submits from this thread: under BURN, as
                    // crate export's RAFT (a job calls its hook outside GATE)
                    let mut h = {
                        let _b = BURN.lock();
                        effects::Cuts::new(g, &sx, m.slots(), 512, f)?.hook(m, subj)?
                    };
                    Box::new(move |x: export::Fx| {
                        let _b = BURN.lock();
                        h(x)
                    })
                }
                Fx::Planets => {
                    let mut x = effects::Planets::new(&cx, f);
                    x.tall = p.tall;
                    x.hook()
                }
                Fx::Sky => {
                    let (px, pw, ph) = match &pic {
                        Some(f) => {
                            let (px, w, h) = match f
                                .extension()
                                .is_some_and(|e| e.eq_ignore_ascii_case("png"))
                            {
                                true => fx::Image::png(
                                    &std::fs::read(f)
                                        .map_err(|e| format!("{}: {e}", f.display()))?,
                                )
                                .map(|i| (i.px, i.w, i.h))?,
                                false => crate::photo::load(f)?,
                            };
                            if let Some(e) = crate::photo::flat(f, w, h) {
                                return Err(format!("{}: {e}", f.display()));
                            }
                            (px, w, h)
                        }
                        None => {
                            let (_, top, hor) = GRADS[p.grad.min(GRADS.len() - 1)];
                            (effects::gradient(2048, top, hor), 2048, 1024)
                        }
                    };
                    // frame k's directions in the world: the stitch's pose and the gyro's orientation
                    let c = effects::Clip::open(&file)?;
                    let ps = ai::poses(&c, st)?;
                    let q: Vec<Quat> = (k0..c.times.len())
                        .map(|k| c.world(k, ps.as_deref()).unwrap_or_default())
                        .collect();
                    let mut x = {
                        let _b = BURN.lock();
                        effects::Sky::new(g, &sx, &px, pw, ph)?
                    };
                    x.tone = p.tone;
                    // the first frame stitched and pushed once: its sky is found before the job reaches it (burn
                    // under BURN, never inside GATE)
                    let mut gate = Some(GATE.read());
                    c.frames(
                        g,
                        &cx,
                        w,
                        false,
                        &[k0],
                        |k| c.pose(k, ps.as_deref()),
                        |tex, _| {
                            gate.take();
                            let mut e = g.device.create_command_encoder(&Default::default());
                            {
                                let _b = BURN.lock();
                                x.push(&mut e, tex, q[0], 0.0)?;
                            }
                            gate = Some(GATE.read());
                            g.queue.submit([e.finish()]);
                            Ok(())
                        },
                    )?;
                    drop(gate);
                    let mut h = x.hook(move |k| q.get(k as usize).copied().unwrap_or_default());
                    Box::new(move |x: export::Fx| {
                        let _b = BURN.lock();
                        h(x)
                    })
                }
                _ => return Err(tr!("{name} is an editing preset", name = t(fx.name()))),
            })
        }))
    }

    /// An editing preset's timeline (one clip of the source) and the stabilisation its views are in.
    pub(crate) fn timeline(&self) -> Result<(edit::Timeline, (gyro::Mode, f64)), String> {
        let s = self
            .src
            .as_ref()
            .ok_or(t("Select a clip on the timeline first."))?;
        let (fps, dur) = crate::export::probe(&s.files[0])?;
        let [a, b] = self.range;
        let p = self.p;
        let (_, _, _, [w, h], ..) = PRESETS[self.flat];
        let aspect = w as f32 / h as f32;
        let v = crate::editor::to_edit(&s.view);
        let ramp = (0.15 * (b - a)).min(1.0);
        // the subject over time: the smoothed path, the box sizes where the tracker had it
        let subj = || -> Result<(Vec<effects::cut::Subj>, (gyro::Mode, f64)), String> {
            let t = (self.trk.as_ref())
                .filter(|t| t.file == s.files[0])
                .ok_or(crate::l10n::t("Track a subject in the player first"))?;
            let (ts, smp) = (
                t.times.get().ok_or(crate::l10n::t("no track"))?,
                t.smp.lock().unwrap_or_else(|e| e.into_inner()),
            );
            let v = (smp.iter().enumerate())
                .filter(|(_, x)| {
                    matches!(
                        x.state,
                        track::State::Tracked | track::State::Checked | track::State::Found
                    )
                })
                .filter_map(|(i, x)| {
                    Some(effects::cut::Subj {
                        t: *ts.get(t.k0 + i)?,
                        dir: t.dir(t.k0 + i)?,
                        size: x.size,
                    })
                })
                .collect();
            Ok((v, t.stab))
        };
        let own = (s.stab, s.smooth);
        let e = |e: edit::Error| e.0;
        let (clips, st) = match self.fx {
            Fx::StopMotion => (
                effects::cut::stop_motion(0, a, b, p.step, (p.step / p.speed).max(fps.t(1)))
                    .map_err(e)?,
                own,
            ),
            Fx::Orbit => (
                vec![effects::cut::orbit(0, a, b, p.speed, ramp, v, p.turns, 1.0).map_err(e)?],
                own,
            ),
            Fx::Roll => (
                vec![effects::cut::roll(0, a, b, p.speed, ramp, v, p.turns).map_err(e)?],
                own,
            ),
            Fx::Framing | Fx::Spin | Fx::PullOut | Fx::Dolly => {
                let (x, st) = subj()?;
                let c = match self.fx {
                    Fx::Framing => effects::cut::framing(0, a, b, &x, p.fill, aspect, 0.5),
                    Fx::Spin => effects::cut::spin(0, a, b, &x, p.fill, aspect, p.turns),
                    Fx::PullOut => effects::cut::pull_out(0, a, b, &x, p.fill, aspect, p.out),
                    _ => effects::cut::dolly(0, a, b, &x, p.fov, 0.5),
                };
                (vec![c.map_err(e)?], st)
            }
            Fx::Passing => {
                let (t, ps) = self.passes().ok_or(crate::l10n::t(NO_PASSES))?;
                let x = ps.get(p.pass).ok_or(crate::l10n::t(
                    "Auto framing found no vehicle overtaking close by",
                ))?;
                let ts = t.times.get().ok_or(crate::l10n::t("no auto framing"))?;
                let v: Vec<effects::cut::Subj> = (x.path.iter())
                    .map(|&(k, dir, size)| effects::cut::Subj {
                        t: ts[k],
                        dir,
                        size,
                    })
                    .collect();
                // a key at every detection: the vehicle sweeps 100° and more past abeam within a second
                let c = effects::cut::passing(0, a, b, &v, p.fov, 0.1);
                (vec![c.map_err(e)?], t.stab)
            }
            _ => {
                return Err(tr!(
                    "{name} is a pass on the frames",
                    name = t(self.fx.name())
                ));
            }
        };
        let tl =
            effects::cut::timeline(&s.files[0].to_string_lossy(), dur, fps, clips).map_err(e)?;
        Ok((tl, st))
    }

    /// Hands the effect over: a pass as a 360 job (or the editing preset as a flat timeline job) with the export
    /// settings `x` (None: the defaults) and the screen's preset.
    pub fn export(&mut self, x: Option<crate::export::Set>) -> Result<(), String> {
        let s = self
            .src
            .clone()
            .ok_or(t("Select a clip on the timeline first."))?;
        let mut x = x.unwrap_or_default();
        if self.fx.cut() {
            let (tl, st) = self.timeline()?;
            x.apply(self.flat);
            let name = format!(
                "{}_{}",
                s.files[0]
                    .file_stem()
                    .map_or("x5".into(), |n| n.to_string_lossy()),
                self.fx.key()
            );
            self.ask = Some(Ask::Timeline(
                Tl {
                    name,
                    files: vec![s.files.clone()],
                    tl,
                    looks: Default::default(),
                    over: vec![],
                    denoise: None,
                    wind: None,
                    stab: st.0,
                    smooth: st.1,
                },
                x,
            ));
            return Ok(());
        }
        let (fps, _) = crate::export::probe(&s.files[0])?;
        let r = fps.num as f64 / fps.den as f64;
        let k0 = crate::clip::frame_at(&effects::Clip::open(&s.files[0])?.times, self.range[0]);
        let hook = self.maker(r, k0)?;
        x.apply(self.pano);
        let st = self.stab(&s);
        // output frame k is source frame k0 + k: the source's frame rate
        // (the export's face and plate blur runs before the effect, on the sphere: what the effect keeps is
        // blurred)
        (x.stab, x.smooth, x.fps) = (st.0, st.1, None);
        self.ask = Some(Ask::Export(
            s,
            x,
            self.range,
            Job {
                key: self.fx.key(),
                name: self.fx.name().into(),
                hook: Mutex::new(Some(hook)),
                flat: self.fx == Fx::Planets,
            },
        ));
        Ok(())
    }

    /// Makes the preview on a thread: a pass over the range's last `SPAN` frames (Empty Scene: `n` frames across it,
    /// New Sky: `SKY_SPAN`) at `PW` wide, its last frame; an editing preset's timeline at four times through its
    /// views.
    pub fn preview(&mut self) {
        let Some(s) = self.src.clone() else { return };
        if let Some((_, p)) = &self.pre {
            p.stop.store(true, Relaxed);
        }
        let pre = Arc::new(Pre {
            st: Mutex::new(ai::St::Wait),
            px: Mutex::new(None),
            stop: AtomicBool::new(false),
        });
        let st = self.stab(&s);
        let job = match self.fx.cut() {
            true => self.timeline().map(|(tl, st)| (None, Some(tl), st)),
            false => crate::export::probe(&s.files[0]).and_then(|(fps, _)| {
                let r = fps.num as f64 / fps.den as f64;
                let t = effects::Clip::open(&s.files[0])?.times;
                let mut k0 = crate::clip::frame_at(&t, self.range[0]);
                // New Sky starts its last frames before the out point: its maker stitches the first of them
                if self.fx == Fx::Sky {
                    let k1 = t.partition_point(|&x| x < self.range[1] - 1e-3);
                    k0 = k0.max(k1.saturating_sub(SKY_SPAN + 1));
                }
                Ok((Some((self.maker(r, k0)?, k0)), None, st))
            }),
        };
        let (mk, tl, st) = match job {
            Ok(j) => j,
            Err(e) => {
                self.err = Some(e);
                return;
            }
        };
        let (g, cx, ctx, p, fx, range, nm) = (
            self.g.clone(),
            self.cx.clone(),
            self.ctx.clone(),
            pre.clone(),
            self.fx,
            self.range,
            self.p.n.clamp(2, 64) as usize,
        );
        thread::Builder::new()
            .name("effects preview".into())
            .spawn(move || {
                let _a = crate::awake::hold();
                let r = crate::export::scoped(&g.device, || {
                    let c = effects::Clip::open(&s.files[0])?;
                    let ps = ai::poses(&c, st)?;
                    let pose = |k| c.pose(k, ps.as_deref());
                    let stop = || match p.stop.load(Relaxed) {
                        true => Err(ai::CANCELLED.to_string()),
                        false => Ok(()),
                    };
                    let mut out = None;
                    match (mk, tl) {
                        (Some((mk, k0)), _) => {
                            let k1 = c
                                .times
                                .partition_point(|&t| t < range[1] - 1e-3)
                                .max(k0 + 1)
                                - 1;
                            let mut ks: Vec<usize> = match fx {
                                Fx::Empty => {
                                    (0..nm).map(|i| k0 + (k1 - k0) * i / (nm - 1)).collect()
                                }
                                _ => (k1.saturating_sub(SPAN).max(k0)..=k1).collect(),
                            };
                            ks.dedup();
                            // the maker and the hook take BURN where they run burn: never inside GATE
                            let mut h = mk(&g, PW, PW / 2, wgpu::TextureFormat::Rgba8Unorm)?;
                            let (n, mut i) = (ks.len(), 0);
                            let mut gate = Some(GATE.read());
                            c.frames(&g, &cx, PW, false, &ks, pose, |tex, k| {
                                stop()?;
                                gate.take();
                                let mut e = g.device.create_command_encoder(&Default::default());
                                // Empty Scene's preview: every frame into the median
                                h(export::Fx {
                                    enc: &mut e,
                                    tex,
                                    k: if fx == Fx::Empty { 0 } else { (k - k0) as u64 },
                                    t: c.times[k] - c.times[k0],
                                    sub: &mut |e| crate::export::sub(&g, e),
                                });
                                gate = Some(GATE.read());
                                g.queue.submit([e.finish()]);
                                i += 1;
                                *p.st.lock().unwrap_or_else(|e| e.into_inner()) = ai::St::Run(i, n);
                                ctx.request_repaint();
                                if i == n {
                                    out = Some((
                                        stitch::read_texture(&g.device, &g.queue, tex),
                                        PW,
                                        PW / 2,
                                    ));
                                }
                                Ok(())
                            })?;
                        }
                        (_, Some(tl)) => {
                            // four output times through the timeline's views, each from its source frame
                            let d = tl.dur();
                            let mut want: Vec<(usize, View, usize)> = (0..4)
                                .filter_map(|i| {
                                    let e = tl.at((d * i as f64 / 3.0)
                                        .min(d - tl.out.fps.t(1))
                                        .max(0.0))?;
                                    Some((
                                        crate::clip::frame_at(&c.times, e.src),
                                        export::view(&e.view),
                                        i,
                                    ))
                                })
                                .collect();
                            want.sort_by_key(|w| w.0);
                            let ks: Vec<usize> = want.iter().map(|w| w.0).collect();
                            let grid = g.device.create_texture(&wgpu::TextureDescriptor {
                                label: Some("effects preview"),
                                size: wgpu::Extent3d {
                                    width: 2 * CW,
                                    height: 2 * CH,
                                    depth_or_array_layers: 1,
                                },
                                mip_level_count: 1,
                                sample_count: 1,
                                dimension: wgpu::TextureDimension::D2,
                                format: wgpu::TextureFormat::Rgba8Unorm,
                                usage: wgpu::TextureUsages::RENDER_ATTACHMENT
                                    | wgpu::TextureUsages::COPY_SRC,
                                view_formats: &[],
                            });
                            let gv = grid.create_view(&Default::default());
                            let pv = stitch::Preview::pano(&cx, wgpu::TextureFormat::Rgba8Unorm);
                            let (n, mut done) = (want.len(), 0);
                            let mut gate = Some(GATE.read());
                            c.frames(&g, &cx, PW, false, &ks, pose, |tex, k| {
                                stop()?;
                                // a surface configure the UI retries gets its turn between frames
                                gate.take();
                                gate = Some(GATE.read());
                                let pano = cx.pano(&tex.create_view(&Default::default()));
                                for (_, v, i) in want.iter().filter(|w| w.0 == k) {
                                    let r = [(i % 2) as u32 * CW, (i / 2) as u32 * CH]
                                        .map(|x| x as f32);
                                    pv.set(v, [r[0], r[1], CW as f32, CH as f32]);
                                    let mut e =
                                        g.device.create_command_encoder(&Default::default());
                                    {
                                        let mut rp =
                                            e.begin_render_pass(&wgpu::RenderPassDescriptor {
                                                label: Some("effects preview"),
                                                color_attachments: &[Some(
                                                    wgpu::RenderPassColorAttachment {
                                                        view: &gv,
                                                        depth_slice: None,
                                                        resolve_target: None,
                                                        ops: wgpu::Operations {
                                                            load: match done {
                                                                0 => wgpu::LoadOp::Clear(
                                                                    wgpu::Color::BLACK,
                                                                ),
                                                                _ => wgpu::LoadOp::Load,
                                                            },
                                                            store: wgpu::StoreOp::Store,
                                                        },
                                                    },
                                                )],
                                                ..Default::default()
                                            });
                                        rp.set_viewport(r[0], r[1], CW as f32, CH as f32, 0.0, 1.0);
                                        pv.draw(&mut rp, &pano);
                                    }
                                    g.queue.submit([e.finish()]);
                                    done += 1;
                                    *p.st.lock().unwrap_or_else(|e| e.into_inner()) =
                                        ai::St::Run(done, n);
                                }
                                ctx.request_repaint();
                                Ok(())
                            })?;
                            out = Some((
                                stitch::read_texture(&g.device, &g.queue, &grid),
                                2 * CW,
                                2 * CH,
                            ));
                        }
                        _ => {}
                    }
                    out.ok_or_else(|| crate::l10n::t("nothing to preview").to_string())
                });
                *p.st.lock().unwrap_or_else(|e| e.into_inner()) = match r {
                    Ok(x) => {
                        *p.px.lock().unwrap_or_else(|e| e.into_inner()) = Some(x);
                        ai::St::Done
                    }
                    Err(_) if p.stop.load(Relaxed) => ai::St::Cancelled,
                    Err(e) => ai::St::Failed(e),
                };
                ctx.request_repaint();
            })
            .expect("effects preview thread");
        self.pre = Some((self.fx, pre));
    }

    /// The preview for the viewer to show large (and its size), while it is asked to.
    pub fn large(&self) -> Option<(egui::TextureId, egui::Vec2)> {
        let t = self.tex.as_ref().filter(|t| self.big && t.0 == self.fx)?;
        Some((t.1.id(), t.1.size_vec2()))
    }

    /// The editor's Effects tab on the selected clip's recording: the effect, what it does, its range (the clip's span
    /// at first), its parameters and output, what it needs, Preview with the preview under it, Export (the Export
    /// sheet), and for the editing presets Add to timeline and Replace the clip. True when Replace the clip was
    /// clicked: the editor puts [`Lab::timeline`] in the clip's place.
    pub fn tab(&mut self, ui: &mut Ui, exp: crate::export::Set) -> bool {
        let Some(s) = self.src.clone() else {
            viewer::text(
                ui,
                "The clip's recording has no full-resolution file.",
                13.0,
                SECOND,
            );
            return false;
        };
        let (fx, found) = (self.fx, self.passes().map_or(0, |p| p.1.len()));
        egui::ComboBox::from_id_salt("lab fx")
            .width(ui.available_width())
            .height(520.0)
            .selected_text(t(fx.name()))
            .show_ui(ui, |ui| {
                for (i, (f, n, _, d)) in FXS.iter().enumerate() {
                    match i {
                        0 => caps(ui, "On the frames"),
                        8 => {
                            ui.separator();
                            caps(ui, "Editing presets");
                        }
                        _ => {}
                    }
                    // offered once auto framing found a vehicle overtaking close by
                    if ui
                        .add_enabled(*f != Fx::Passing || found > 0, egui::Button::selectable(fx == *f, t(n)))
                        .on_hover_text(t(d))
                        .on_disabled_hover_text(t(match self.passes() {
                            Some(_) => "Auto framing found no vehicle overtaking close by in this recording",
                            None => NO_PASSES,
                        }))
                        .clicked()
                        && fx != *f
                    {
                        (self.fx, self.err) = (*f, None);
                        if *f == Fx::Passing {
                            self.around(if self.p.pass < found { self.p.pass } else { 0 });
                        }
                    }
                }
            });
        let fx = self.fx;
        viewer::text(ui, FXS.iter().find(|f| f.0 == fx).unwrap().3, 12.0, QUIET);
        // the range: the clip's span, or another stretch of its recording
        ui.horizontal(|ui| {
            ui.label(egui::RichText::new(t("Range")).size(12.0).color(SECOND));
            let [a, b] = &mut self.range;
            let tc = |v| {
                egui::DragValue::new(v)
                    .range(0.0..=s.dur)
                    .speed(0.05)
                    .custom_formatter(|t, _| viewer::mmss(t))
            };
            ui.add(tc(a)).on_hover_text(t("From, in the recording"));
            ui.label(egui::RichText::new("–").color(QUIET));
            ui.add(tc(b)).on_hover_text(t("To, in the recording"));
            *a = a.min(*b);
            if let Some(c) = self.span
                && viewer::quiet(ui, None, "The clip's", self.range == c)
                    .on_hover_text(t("The clip's span of its recording"))
                    .clicked()
            {
                self.range = c;
            }
        });
        // Passing Vehicle's passes: when, which side
        let pl: Vec<String> = (self.passes().and_then(|(t, p)| Some((t.times.get()?, p)))).map_or(
            vec![],
            |(ts, p)| {
                (p.iter())
                    .map(|x| {
                        let t = format_args!("{:.1}", ts[x.at]);
                        match x.right {
                            false => tr!("{t} s on the left", t),
                            true => tr!("{t} s on the right", t),
                        }
                    })
                    .collect()
            },
        );
        let mut chosen = None;
        let p = &mut self.p;
        // a parameter's slider: `v` as shown with `d` decimals and `unit`; the value when it changed
        let num =
            |ui: &mut Ui, id: &str, n: &str, v: f64, lo: f64, hi: f64, d: usize, unit: &str| {
                let (mut x, s) = (v as f32, format!("{v:.d$}{}", t(unit)));
                let r = inline(ui, id, n, 112.0, &mut x, lo as f32, hi as f32, true, &s);
                r.changed().then_some(x as f64)
            };
        match fx {
            Fx::Empty => {
                if let Some(x) = num(ui, "lab n", "Frames", p.n as f64, 2.0, 64.0, 0, "") {
                    p.n = x.round() as u32;
                }
            }
            Fx::Trails => {
                let l = &mut p.light;
                if let Some(x) = num(ui, "lab thr", "Threshold", l.thr as f64, 0.0, 1.0, 2, "") {
                    l.thr = x as f32;
                }
                if let Some(x) = num(ui, "lab soft", "Softness", l.soft as f64, 0.01, 1.0, 2, "") {
                    l.soft = x as f32;
                }
                if let Some(x) = num(
                    ui,
                    "lab half",
                    "Half-life (0: keep)",
                    p.half as f64,
                    0.0,
                    20.0,
                    1,
                    " s",
                ) {
                    p.half = x as f32;
                }
                if let Some(x) = num(ui, "lab gain", "Gain", l.gain as f64, 0.1, 4.0, 2, "") {
                    l.gain = x as f32;
                }
                if row(
                    ui,
                    "Add light",
                    Some("Else the lighter of the two"),
                    l.add,
                    "How a trail blends in",
                ) {
                    l.add = !l.add;
                }
            }
            Fx::Stack => {
                let names = ["Mean (less noise)", "Maximum (star trails)"];
                if let Some(i) =
                    viewer::seg(ui, "lab stack", &names, Some(p.max as usize), 1, 13.0, &[])
                {
                    p.max = i == 1;
                }
            }
            Fx::Delay => {
                if let Some(x) = num(ui, "lab span", "Largest delay", p.span, 0.05, 2.0, 2, " s") {
                    p.span = x;
                }
                ui.label(egui::RichText::new(t("Lag by")).size(12.0).color(SECOND));
                let names = ["Longitude", "Angle from the view", "Columns", "Rows"];
                if let Some(i) =
                    viewer::seg(ui, "lab map", &names, Some(p.map as usize), 2, 12.0, &[])
                {
                    p.map = i as u8;
                }
                if row(ui, "Reverse", None, p.rev, "The other way round") {
                    p.rev = !p.rev;
                }
            }
            Fx::Freeze => {
                if let Some(x) = num(
                    ui,
                    "lab gap",
                    "Spacing (widths)",
                    p.gap as f64,
                    0.3,
                    4.0,
                    2,
                    "",
                ) {
                    p.gap = x as f32;
                }
                if let Some(x) = num(
                    ui,
                    "lab copies",
                    "Copies",
                    p.copies as f64,
                    1.0,
                    16.0,
                    0,
                    "",
                ) {
                    p.copies = x.round() as u32;
                }
            }
            Fx::Echo => {
                if let Some(x) = num(ui, "lab copies", "Selves", p.copies as f64, 1.0, 8.0, 0, "") {
                    p.copies = x.round() as u32;
                }
                if let Some(x) = num(ui, "lab lag", "Apart", p.lag, 0.1, 2.0, 2, " s") {
                    p.lag = x;
                }
            }
            Fx::Planets => {
                if row(
                    ui,
                    "Stacked",
                    Some("Else side by side"),
                    p.tall,
                    "The two worlds' layout",
                ) {
                    p.tall = !p.tall;
                }
            }
            Fx::Sky => {
                let mut names: Vec<&str> = GRADS.iter().map(|g| g.0).collect();
                names.push("Picture…");
                let cur = if self.sky.is_some() {
                    GRADS.len()
                } else {
                    p.grad
                };
                let tips = [
                    "",
                    "",
                    "A 360 picture (equirect, 2:1; JPEG or PNG) to put in the sky",
                ];
                match viewer::seg(ui, "lab sky", &names, Some(cur), 3, 12.0, &tips) {
                    Some(i) if i < GRADS.len() => (p.grad, self.sky) = (i, None),
                    Some(_) if self.dlg.is_none() => {
                        let (tx, rx) = mpsc::channel();
                        let ctx = self.ctx.clone();
                        // the portal dialog blocks: off the UI thread
                        thread::spawn(move || {
                            let f = rfd::FileDialog::new()
                                .add_filter(t("360 picture"), &["jpg", "jpeg", "insp", "png"]);
                            let _ = tx.send(f.pick_file());
                            ctx.request_repaint();
                        });
                        self.dlg = Some(rx);
                    }
                    _ => {}
                }
                if let Some(f) = &self.sky {
                    let n = f
                        .file_name()
                        .map_or(String::new(), |n| n.to_string_lossy().into());
                    ui.label(
                        egui::RichText::new(n)
                            .font(egui::FontId::monospace(12.0))
                            .color(SECOND),
                    );
                }
                if let Some(x) = num(
                    ui,
                    "lab tone",
                    "Match the scene",
                    p.tone as f64,
                    0.0,
                    1.0,
                    2,
                    "",
                ) {
                    p.tone = x as f32;
                }
            }
            Fx::StopMotion => {
                if let Some(x) = num(ui, "lab step", "Step", p.step, 0.05, 5.0, 2, " s") {
                    p.step = x;
                }
                if let Some(x) = num(ui, "lab speed", "Speed", p.speed, 1.0, 16.0, 1, "×") {
                    p.speed = x;
                }
            }
            Fx::Orbit | Fx::Roll => {
                if let Some(x) = num(ui, "lab speed", "Speed", p.speed, 1.0, 16.0, 1, "×") {
                    p.speed = x;
                }
                if let Some(x) = num(ui, "lab turns", "Turns", p.turns as f64, -4.0, 4.0, 2, "") {
                    p.turns = x as f32;
                }
            }
            Fx::Framing | Fx::Spin | Fx::PullOut => {
                if let Some(x) = num(
                    ui,
                    "lab fill",
                    "Subject height",
                    p.fill as f64,
                    0.1,
                    1.0,
                    2,
                    "",
                ) {
                    p.fill = x as f32;
                }
                if fx == Fx::Spin
                    && let Some(x) = num(ui, "lab turns", "Turns", p.turns as f64, -4.0, 4.0, 2, "")
                {
                    p.turns = x as f32;
                }
                if fx == Fx::PullOut
                    && let Some(x) = num(ui, "lab out", "Pull out over", p.out, 0.5, 10.0, 1, " s")
                {
                    p.out = x;
                }
            }
            Fx::Dolly => {
                if let Some(x) = num(
                    ui,
                    "lab fov",
                    "First field of view",
                    p.fov as f64,
                    20.0,
                    150.0,
                    0,
                    "°",
                ) {
                    p.fov = x as f32;
                }
            }
            Fx::Passing => {
                egui::ComboBox::from_id_salt("lab pass")
                    .width(ui.available_width())
                    .selected_text(pl.get(p.pass).map_or("", |x| x.as_str()))
                    .show_ui(ui, |ui| {
                        for (i, x) in pl.iter().enumerate() {
                            if ui.selectable_label(p.pass == i, x).clicked() {
                                chosen = Some(i);
                            }
                        }
                    })
                    .response
                    .on_hover_text(t("The vehicle to follow"));
                if let Some(x) = num(
                    ui,
                    "lab fov",
                    "Field of view",
                    p.fov as f64,
                    20.0,
                    150.0,
                    0,
                    "°",
                ) {
                    p.fov = x as f32;
                }
            }
        }
        ui.horizontal(|ui| {
            ui.label(egui::RichText::new(t("Output")).size(12.0).color(SECOND));
            let pick = if fx.cut() {
                &mut self.flat
            } else {
                &mut self.pano
            };
            egui::ComboBox::from_id_salt("lab preset")
                .width(ui.available_width())
                .selected_text(t(PRESETS[*pick].1))
                .show_ui(ui, |ui| {
                    for (i, x) in PRESETS.iter().enumerate().filter(|x| x.1.2 != fx.cut()) {
                        ui.selectable_value(pick, i, t(x.1));
                    }
                });
        });
        if let Some(i) = chosen {
            self.around(i);
        }
        // what the effect needs: a still camera, the tracked subject, a vehicle found
        let mut need =
            |s: String, bad: bool| viewer::text(ui, &s, 12.0, if bad { DANGER } else { QUIET });
        if fx.still() {
            match &self.turn {
                Some((_, _, Some(d))) if *d > TURN => need(
                    tr!(
                        "The camera turned {d}° over the range (gyro): {name} needs a still camera. The direction \
                         lock takes the turning out, not a camera that moves.",
                        d = format_args!("{d:.1}"),
                        name = t(fx.name())
                    ),
                    true,
                ),
                Some((_, _, Some(d))) => need(
                    tr!(
                        "The camera held still: it turned {d}° over the range (gyro).",
                        d = format_args!("{d:.1}")
                    ),
                    false,
                ),
                Some((_, _, None)) => need(
                    t("No gyro record: whether the camera held still is unknown.").into(),
                    true,
                ),
                None => need(t("Checking the gyro…").into(), false),
            }
        }
        if fx.subject() {
            match self.trk.as_ref().filter(|t| t.file == s.files[0]) {
                Some(k) => {
                    let n = k.smp.lock().unwrap_or_else(|e| e.into_inner()).len();
                    need(
                        tr!(
                            "Subject: the tracking run, {n} frames from frame {k}.",
                            n,
                            k = k.k0
                        ),
                        false,
                    )
                }
                None => need(
                    t("Follow a subject first (Reframe), or track one in the Viewer").into(),
                    true,
                ),
            }
        }
        if fx == Fx::Passing {
            match self.passes() {
                Some((_, p)) if !p.is_empty() => need(
                    tr!(
                        "{n} vehicles overtaking close by (auto framing): the range is the chosen one's pass.",
                        n = p.len()
                    ),
                    false,
                ),
                Some(_) => need(
                    t("Auto framing found no vehicle overtaking close by in this recording").into(),
                    true,
                ),
                None => need(t(NO_PASSES).into(), true),
            }
        }
        let mut swap = false;
        ui.horizontal_wrapped(|ui| {
            ui.spacing_mut().item_spacing = vec2(6.0, 6.0);
            let busy = self.pre.is_some();
            if btn(ui, None, "Preview", false, false, None, !busy)
                .on_hover_text(t(match fx.cut() {
                    true => "The start, a third, two thirds and the end through its views",
                    false => "The range's out point as the effect leaves it (360)",
                }))
                .clicked()
            {
                self.err = None;
                self.preview();
            }
            if btn(
                ui,
                Some(viewer::EXPORT),
                "Export…",
                false,
                false,
                None,
                true,
            )
            .on_hover_text(t("The Export sheet for the effect alone"))
            .clicked()
                && let Err(e) = self.export(Some(exp))
            {
                self.err = Some(e);
            }
            if fx.cut() {
                if btn(ui, None, "Add to timeline", false, false, None, true)
                    .on_hover_text(t("Its clips onto the end of the timeline"))
                    .clicked()
                {
                    match self.timeline() {
                        Ok((tl, st)) => self.ask = Some(Ask::Editor(tl, st)),
                        Err(e) => self.err = Some(e),
                    }
                }
                swap = btn(ui, None, "Replace the clip", false, false, None, true)
                    .on_hover_text(t("Its clips in place of the selected clip"))
                    .clicked();
            }
        });
        if let Some((_, p)) = &self.pre {
            ui.horizontal_wrapped(|ui| {
                let s =
                    p.st.lock()
                        .unwrap_or_else(|e| e.into_inner())
                        .line("Preview");
                viewer::text(ui, &s, 12.0, SECOND);
                if viewer::quiet(ui, None, "Cancel", false).clicked() {
                    p.stop.store(true, Relaxed);
                }
            });
        }
        if let Some(e) = &self.err {
            viewer::text(ui, e, 12.0, DANGER);
        }
        if let Some((_, t)) = self.tex.as_ref().filter(|t| t.0 == fx) {
            let (w, sz) = (ui.available_width(), t.size_vec2());
            let i = egui::Image::new((t.id(), vec2(w, w * sz.y / sz.x))).corner_radius(6);
            let r = ui
                .add(i.sense(egui::Sense::click()))
                .on_hover_text(crate::l10n::t(match self.big {
                    true => "Shown large in the viewer: click to put the frame back",
                    false => "Click to see it large in the viewer",
                }));
            // a new preview scrolls into view
            if !std::mem::replace(&mut self.seen, true) {
                r.scroll_to_me(Some(egui::Align::Max));
            }
            if r.clicked() {
                self.big = !self.big;
            }
        }
        swap
    }
}

/// Hands an Effects request to the Export sheet (`now`, the test hook: queued at once) or the editor; true when it
/// went to the editor.
pub fn send(
    a: Ask,
    exp: &mut Exp,
    ed: &mut crate::editor::Editor,
    now: bool,
) -> Result<bool, String> {
    match a {
        Ask::Export(s, x, r, j) if now => exp.lab(s, x, r, j).map(|_| false),
        Ask::Export(s, x, r, j) => {
            exp.open_lab(s, x, r, j);
            Ok(false)
        }
        Ask::Timeline(t, x) if now => exp.timeline(t, x, None).map(|_| false),
        Ask::Timeline(t, x) => {
            exp.open_tl(t, x, Some(false));
            Ok(false)
        }
        Ask::Editor(tl, st) => ed.put(tl, st).map(|_| true),
    }
}

#[cfg(test)]
mod tests;
