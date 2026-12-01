//! Following a person on a live 360° source: the camera's live preview or Webcam Mode's 2880 × 1440 picture
//! ([`Source::aim`]). A thread of its own ([`run`]) draws each new picture the source holds (while the outputs run, the
//! one they took last) as an equirect at the source's size and steps crate track's subject tracker on it; the subject's
//! direction, smoothed causally ([`Smooth`]), becomes the source's view, so the outputs' flat picture turns with them
//! and the preview as sent shows it; while the view follows them, their sample goes to the source too
//! (`Source::followed`), for the background behind them on OBS's view source. The models are taken per step
//! (`ai::MODELS.try_with`): while another AI job holds them (an export's privacy pass, the Viewer's tracking or pick)
//! the thread skips pictures and says it waits. Armed, it finds the people and animals on the newest picture for the
//! preview's boxes; a click's direction picks the one there on the picture of the moment (`Ai::pick`) and starts the
//! tracker on it. It ends with its source (stopped, gone with the camera, failed) and when the Stream place drops it
//! (another source, Stop); neither the UI nor the output thread ever waits for it.

use super::{Source, Src, mono};
use crate::{
    BURN, GATE,
    ai::{self, MODELS},
    feed::Samples,
    l10n::t,
    theme::AMBER,
};
use eframe::egui;
use glam::Vec3;
use std::{
    collections::VecDeque,
    sync::{
        Arc, Mutex, MutexGuard, Weak,
        atomic::{AtomicBool, Ordering::Relaxed},
    },
    thread,
    time::{Duration, Instant},
};
use track::{Det, Sample, State};
use video::Gpu;

/// Armed: the people found again at most this often (ns), each time on the newest picture.
const FIND: u64 = 300_000_000;
/// The wait for a new picture, and for the models while another job holds them.
const POLL: Duration = Duration::from_millis(2);
const HELD: Duration = Duration::from_millis(20);
/// The subject's box and tag while the thread waits for the models: drawn at this opacity, where it was last seen.
pub const DIM: f32 = 0.4;

/// What the Stream place asks of the follower and what it found.
#[derive(Clone, Debug, Default)]
pub struct Fs {
    /// find the people for the boxes (Pick someone pressed); pick the one at this direction (a click while armed);
    /// turn the view with the subject (the follow switch)
    pub arm: bool,
    pub at: Option<Vec3>,
    pub follow: bool,
    /// the people and animals on a recent picture (armed; None until found), the subject's last sample and the
    /// samples so far, another job holding the models, the last failure (a pick that found nobody, the thread's),
    /// the thread ended
    pub dets: Option<Vec<Det>>,
    pub smp: Option<Sample>,
    pub steps: u64,
    pub wait: bool,
    pub note: Option<String>,
    pub over: bool,
}

/// The thread's measurements: per step its picture's draw and step (ms), and from the picture seen to the view set
/// (ms); the pictures it stepped none of while it tracked (newer ones came, or the models were held); the passes that
/// found the models held.
#[derive(Clone, Default)]
pub struct Stats {
    pub step: Samples,
    pub lat: Samples,
    pub skip: u64,
    pub waits: u64,
}

struct Sh {
    stop: AtomicBool,
    fs: Mutex<Fs>,
    n: Mutex<Stats>,
}

fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}

/// The follower of one live source: dropping it ends its thread, which the drop does not wait for.
pub struct Follow {
    sh: Arc<Sh>,
    pub src: Weak<Mutex<dyn Source + Send>>,
}

impl Drop for Follow {
    fn drop(&mut self) {
        self.sh.stop.store(true, Relaxed);
        // the outputs' background stops with following, not at the thread's next step (which sees `stop`)
        if let Some(s) = self.src.upgrade()
            && let Some(m) = s.lock().unwrap().followed()
        {
            *m = None;
        }
    }
}

impl Follow {
    /// Starts on `src`, armed, the view turned once someone is picked; `hook`: the state on stderr every 5 s.
    pub fn start(g: &Arc<Gpu>, ctx: &egui::Context, src: &Src, hook: bool) -> Follow {
        let sh = Arc::new(Sh {
            stop: AtomicBool::new(false),
            fs: Mutex::new(Fs {
                arm: true,
                follow: true,
                ..Default::default()
            }),
            n: Mutex::default(),
        });
        let (g, c, s, w) = (g.clone(), ctx.clone(), sh.clone(), Arc::downgrade(src));
        thread::Builder::new()
            .name("live follow".into())
            .spawn(move || {
                let _a = crate::awake::hold();
                let r = crate::export::scoped(&g.device, || run(&g, &c, &s, &w, hook));
                if let Some(x) = w.upgrade()
                    && let Some(m) = x.lock().unwrap().followed()
                {
                    *m = None;
                }
                let mut f = lock(&s.fs);
                (f.over, f.smp, f.wait) = (true, None, false);
                if let Err(e) = r {
                    f.note = Some(tr!("Following failed: {e}", e));
                }
                c.request_repaint();
            })
            .expect("live follow thread");
        Follow {
            sh,
            src: Arc::downgrade(src),
        }
    }

    /// The state, to read or to ask (held only for that: the thread takes it at each step).
    pub fn fs(&self) -> MutexGuard<'_, Fs> {
        lock(&self.sh.fs)
    }

    #[cfg(test)]
    pub fn stats(&self) -> Stats {
        lock(&self.sh.n).clone()
    }

    /// The preview's boxes over the picture of view `v` in rect `r`: the people found (armed) in amber, the subject in
    /// its state's look (`ai::edge`), dimmed (`DIM`) while the thread waits for the models. The subject's box on the
    /// picture and its state, if it shows.
    pub fn boxes(
        &self,
        p: &egui::Painter,
        r: egui::Rect,
        v: &stitch::View,
    ) -> Option<(egui::Rect, State)> {
        let f = self.fs();
        // clipped to the picture: a box across the equirect's edge shows on both sides
        let mut pr = p.with_clip_rect(r);
        if f.arm
            && let Some(ds) = &f.dets
        {
            for d in ds {
                for l in ai::outline(v, r, d.dir, d.size) {
                    pr.line(l, egui::Stroke::new(2.0, AMBER));
                }
            }
        }
        let s = f.smp?;
        if f.wait {
            pr.multiply_opacity(DIM);
        }
        let mut b = egui::Rect::NOTHING;
        for l in ai::outline(v, r, s.raw, s.size) {
            b = l.iter().fold(b, |b, q| b.union(egui::Rect::from_pos(*q)));
            ai::edge(&pr, l, s.state);
        }
        b.is_positive().then_some((b.intersect(r), s.state))
    }
}

/// The subject's direction smoothed causally, for the view: the box centres of the last 3 σ (`ai::SIGMA`, the offline
/// track's), each weighted by its tracker confidence and a half Gaussian of its age, as `track::smooth` weighs both
/// sides offline. Missing and lost samples (no confidence) carry no weight: the last direction holds meanwhile. Lags a
/// subject moving evenly by σ·√(2/π), 0.2 s.
#[derive(Default)]
struct Smooth {
    q: VecDeque<(u64, Vec3, f32)>,
    last: Option<Vec3>,
}

impl Smooth {
    /// Takes sample `s` of the picture seen at `t` (ns); the direction now.
    fn push(&mut self, t: u64, s: &Sample) -> Option<Vec3> {
        let r = (3.0 * ai::SIGMA * 1e9) as u64;
        self.q.push_back((t, s.raw, s.score));
        while self.q.front().is_some_and(|x| t.saturating_sub(x.0) > r) {
            self.q.pop_front();
        }
        let a: Vec3 = (self.q.iter())
            .map(|&(u, d, w)| {
                let x = t.saturating_sub(u) as f64 * 1e-9 / ai::SIGMA;
                d * w * (-x * x / 2.0).exp() as f32
            })
            .sum();
        self.last = a.try_normalize().or(self.last);
        self.last
    }
}

/// The follower's thread until its source ends (Ok) or it is stopped: a step per new picture while it has something
/// to do (the people to find, a pick, the subject).
fn run(
    g: &Arc<Gpu>,
    ctx: &egui::Context,
    sh: &Sh,
    src: &Weak<Mutex<dyn Source + Send>>,
    hook: bool,
) -> Result<(), String> {
    let (mut tex, mut tr, mut sm) = (
        None::<wgpu::TextureView>,
        None::<track::Tracker>,
        Smooth::default(),
    );
    // the picture stepped last, when the people were found last, the models warmed up, the next report (hook)
    let (mut last, mut found, mut warm, mut told) =
        (0, 0, false, Instant::now() + Duration::from_secs(5));
    while !sh.stop.load(Relaxed) {
        if hook && Instant::now() >= told {
            told += Duration::from_secs(5);
            tell(sh);
        }
        let Some(s) = src.upgrade() else {
            return Ok(());
        };
        // with a click, the boxes it may have been on
        let (arm, at, seen) = {
            let f = lock(&sh.fs);
            (f.arm, f.at, f.at.and(f.dets.clone()))
        };
        let t0 = mono();
        let find = arm && at.is_none() && t0 >= found + FIND;
        let Some((n, size)) = s.lock().unwrap().aim().map(|(_, n, s)| (n, s)) else {
            return Ok(());
        };
        if n == last || n == 0 || !(tr.is_some() || at.is_some() || find) {
            drop(s);
            thread::sleep(POLL);
            continue;
        }
        // warmed up first, holding no source: that takes seconds on the first use
        if !warm {
            drop(s);
            match MODELS.try_with(g, true, Some(ctx), |_| Ok(())) {
                Some(r) => {
                    r?;
                    warm = true;
                }
                None => held(sh, ctx),
            }
            continue;
        }
        if tex
            .as_ref()
            .is_none_or(|v| [v.texture().width(), v.texture().height()] != size)
        {
            tex = Some(equirect(g, size));
        }
        let v = tex.as_ref().unwrap();
        let r = MODELS.try_with(g, false, Some(ctx), |ai| {
            // the picture held now, as the 360° outputs get it; the models wait for the draw, never the reverse
            let drawn = {
                let _g = GATE.read();
                let mut x = s.lock().unwrap();
                x.ready() && {
                    x.draw(v, size, true);
                    true
                }
            };
            if !drawn {
                return Ok(None);
            }
            let p = ai.pano(v);
            let _b = BURN.lock();
            // a click's subject: the person or animal there on this picture, tracked from it; else, after a click on
            // a box found before, the one nearest it now within its size (they moved off the click: a box is up to
            // `FIND` old)
            let picked = at.map(|d| {
                let x = (ai.pick(&p, d))
                    .or_else(|| {
                        let b = track::at(seen?, d)?;
                        let c = track::Cam::new(b.dir, Vec3::Z, glam::Vec2::ONE);
                        (ai.detect(&p, &[c], 0.3).into_iter())
                            .filter(|x| track::alive(x.cls))
                            .map(|x| (x.dir.angle_between(b.dir).to_degrees(), x))
                            .filter(|x| x.0 < b.size.max_element())
                            .min_by(|a, b| a.0.total_cmp(&b.0))
                            .map(|x| x.1)
                    })
                    .ok_or(t("Tracking: no person or animal there"))?;
                let mut t = track::Tracker::new(ai, &p, x.into())?;
                t.fps = 30.0;
                tr = Some(t);
                Ok::<_, String>(x)
            });
            let dets = find.then(|| {
                (ai.detect(&p, &track::sphere(), 0.3).into_iter())
                    .filter(|d| track::alive(d.cls))
                    .collect::<Vec<_>>()
            });
            let smp = match &picked {
                Some(Ok(x)) => Some(Sample {
                    raw: x.dir,
                    dir: x.dir,
                    size: x.size,
                    score: 1.0,
                    state: State::Tracked,
                }),
                _ => tr.as_mut().map(|t| t.step(ai, &p)),
            };
            Ok(Some((picked, dets, smp)))
        });
        let Some(r) = r else {
            drop(s);
            held(sh, ctx);
            continue;
        };
        let Some((picked, dets, smp)) = r? else {
            drop(s);
            thread::sleep(POLL);
            continue;
        };
        let t1 = mono();
        if tr.is_some() && last > 0 && picked.is_none() {
            lock(&sh.n).skip += n.saturating_sub(last + 1);
        }
        last = n;
        let (mut dir, mut new) = (None, false);
        let follow = {
            let mut f = lock(&sh.fs);
            new |= std::mem::take(&mut f.wait);
            if let Some(p) = picked {
                f.at = f.at.filter(|a| Some(*a) != at);
                new = true;
                match p {
                    Ok(_) => {
                        (f.arm, f.dets, f.note, f.follow, f.steps) = (false, None, None, true, 0);
                        sm = Smooth::default();
                    }
                    Err(e) => f.note = Some(e),
                }
            }
            if let Some(d) = dets {
                (f.dets, found, new) = (Some(d), t0, true);
            }
            if let Some(x) = smp {
                new |= f.smp.is_none_or(|o| o.state != x.state);
                (f.smp, f.steps, dir) = (Some(x), f.steps + 1, sm.push(t0, &x));
            }
            f.follow
        };
        // the view, and the subject kept by the source for the outputs' background, unless stopped meanwhile (under
        // the source's lock, as Follow's drop clears it)
        {
            let mut x = s.lock().unwrap();
            if !sh.stop.load(Relaxed) {
                if let Some(d) = dir.filter(|_| follow)
                    && let Some((v, ..)) = x.aim()
                {
                    [v.yaw, v.pitch] = track::yaw_pitch(d);
                }
                if let Some(m) = x.followed() {
                    *m = smp.filter(|_| follow);
                }
            }
        }
        // a source's last reference may be this one: dropped outside GATE (it joins the source's threads)
        drop(s);
        if smp.is_some() {
            let mut m = lock(&sh.n);
            m.step.push((t1 - t0) as f32 * 1e-6);
            m.lat.push((mono() - t0) as f32 * 1e-6);
        }
        if new {
            ctx.request_repaint();
        }
    }
    Ok(())
}

/// Another job holds the models: said, and waited for a little.
fn held(sh: &Sh, ctx: &egui::Context) {
    lock(&sh.n).waits += 1;
    if !std::mem::replace(&mut lock(&sh.fs).wait, true) {
        ctx.request_repaint();
    }
    thread::sleep(HELD);
}

/// The equirect the follower draws the source's picture into, `size`.
fn equirect(g: &Gpu, [w, h]: [u32; 2]) -> wgpu::TextureView {
    g.device
        .create_texture(&wgpu::TextureDescriptor {
            label: Some("live follow"),
            size: wgpu::Extent3d {
                width: w,
                height: h,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8Unorm,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        })
        .create_view(&Default::default())
}

/// Test hook: the follower's state on stderr.
fn tell(sh: &Sh) {
    let (f, n) = (lock(&sh.fs).clone(), lock(&sh.n).clone());
    let ms = |s: &Samples| {
        let [a, b, c] = s.pct();
        format!("p50 {a:.1} p99 {b:.1} max {c:.1}")
    };
    eprintln!(
        "x5desk follow: {} steps, step ms {}, picture to view ms {}, {} pictures not stepped, {} waits for the \
         models; {:?}{}",
        f.steps,
        ms(&n.step),
        ms(&n.lat),
        n.skip,
        n.waits,
        f.smp.map(|s| (s.state, track::yaw_pitch(s.raw))),
        if f.wait { "; waiting" } else { "" }
    );
}

#[cfg(test)]
mod tests;
