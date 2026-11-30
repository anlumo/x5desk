//! Settings screen and the app's preferences, `key=value` lines in `<config>/x5desk/settings`: the default export
//! preset, the audio output, the thumbnail cache's limit, this installation's client id (the camera remembers it once
//! its user allows the connection, over Bluetooth and Wi-Fi), and the Export sheet's settings and the editor's wind
//! filter and denoise as the user last left them (`export.<key>`, `editor.<key>`: [`vals`]; the export folder picked
//! last, `export_dest`), the text's locale (`lang`, a tag of `l10n::LOCALES`; none: the system's). The download folder
//! and auto-connect stay in the camera screen's own file (`camera`); this page edits them through it. Dates read
//! YYYY-MM-DD, sizes in decimal units.

use crate::{
    album,
    camera::Cam,
    editor::doc,
    export::{self, PRESETS, Set},
    l10n::{self, t},
};
use cpal::traits::{DeviceTrait, HostTrait};
use eframe::egui;
use std::{
    fs::File,
    io::Read,
    path::PathBuf,
    sync::{
        Condvar, Mutex,
        mpsc::{self, Receiver, Sender},
    },
    thread,
};
use video::{Codec, Gpu};

#[derive(Clone, Debug, PartialEq)]
pub struct Prefs {
    /// export preset key (`export::PRESETS`)
    pub preset: Option<String>,
    /// cpal output device id; None: the system default
    pub audio: Option<String>,
    /// thumbnail cache limit, bytes
    pub cache: u64,
    pub id: String,
    /// the Export sheet's settings as the user last left them (`export::Exp::kept`); None: never set
    pub exp: Option<Set>,
    /// the editor's wind filter and denoise strengths the user set last (`editor::Editor::last`)
    pub ed: (Option<f32>, Option<f32>),
    /// the export folder the user picked last (`export::Exp::picked`)
    pub dest: Option<PathBuf>,
    /// the locale picked in Settings (`l10n::LOCALES`); None: the system's
    pub lang: Option<usize>,
    file: Option<PathBuf>,
    /// a test hook's (`prefs=`): no thumbnail cache, as without a file
    hook: bool,
}

/// A setting as a prefs value: `put` writes it, `get` reads it back (None: unreadable).
trait Val: Sized {
    fn put(&self) -> String;
    fn get(s: &str) -> Option<Self>;
}

/// A [`Val`] in place ([`vals`]): `take` keeps the value there when `s` is unreadable.
trait Field {
    fn text(&self) -> String;
    fn take(&mut self, s: &str);
}

impl<T: Val> Field for T {
    fn text(&self) -> String {
        self.put()
    }

    fn take(&mut self, s: &str) {
        if let Some(v) = T::get(s) {
            *self = v
        }
    }
}

macro_rules! val {
    ($($t:ty),*) => {$(
        impl Val for $t {
            fn put(&self) -> String {
                self.to_string()
            }

            fn get(s: &str) -> Option<$t> {
                s.parse().ok()
            }
        }
    )*};
}
val!(bool, u8, u32);

impl Val for f32 {
    /// the shortest text that reads back to the same bits
    fn put(&self) -> String {
        self.to_string()
    }

    /// finite only: a NaN never equals itself, and the settings would differ from the saved ones (and be saved) every
    /// frame
    fn get(s: &str) -> Option<f32> {
        s.parse().ok().filter(|v: &f32| v.is_finite())
    }
}

impl<T: Val> Val for Option<T> {
    fn put(&self) -> String {
        self.as_ref().map_or("none".into(), T::put)
    }

    fn get(s: &str) -> Option<Option<T>> {
        match s {
            "none" => Some(None),
            s => T::get(s).map(Some),
        }
    }
}

/// A frame rate, `num/den`.
impl Val for (u32, u32) {
    fn put(&self) -> String {
        format!("{}/{}", self.0, self.1)
    }

    fn get(s: &str) -> Option<(u32, u32)> {
        let (a, b) = s.split_once('/')?;
        Some((a.parse().ok()?, b.parse().ok()?)).filter(|r| r.0 > 0 && r.1 > 0)
    }
}

impl Val for Codec {
    fn put(&self) -> String {
        format!("{self:?}")
    }

    fn get(s: &str) -> Option<Codec> {
        [Codec::H264, Codec::H265]
            .into_iter()
            .find(|c| c.put() == s)
    }
}

impl Val for fx::Look {
    fn put(&self) -> String {
        format!("{self:?}")
    }

    fn get(s: &str) -> Option<fx::Look> {
        fx::Look::ALL.into_iter().find(|l| l.put() == s)
    }
}

/// The Export sheet's settings by prefs key (`export.<key>`), the adjustments by the project file's (`doc::ADJ`).
/// Apart: the preset, by its key (`Prefs::save`); the stabilisation and its smoothing, which each clip brings
/// (`export::Exp::source`).
fn vals(x: &mut Set) -> impl Iterator<Item = (&'static str, &mut dyn Field)> {
    let v: [(&str, &mut dyn Field); 18] = [
        ("pano", &mut x.pano),
        ("w", &mut x.w),
        ("h", &mut x.h),
        ("codec", &mut x.codec),
        ("deep", &mut x.deep),
        ("mbps", &mut x.mbps),
        ("qp", &mut x.qp),
        ("fps", &mut x.fps),
        ("raft", &mut x.raft),
        ("colour", &mut x.colour),
        ("look", &mut x.look),
        ("amt", &mut x.amt),
        ("faces", &mut x.faces),
        ("plates", &mut x.plates),
        ("wind", &mut x.wind),
        ("denoise", &mut x.denoise),
        ("jq", &mut x.jq),
        ("nr", &mut x.nr),
    ];
    let a = doc::ADJ.map(|a| a.0).into_iter();
    v.into_iter()
        .chain(a.zip(doc::adj(&mut x.adj).map(|p| p as &mut dyn Field)))
}

/// The editor's by prefs key (`editor.<key>`).
fn eds(e: &mut (Option<f32>, Option<f32>)) -> [(&'static str, &mut dyn Field); 2] {
    [("wind", &mut e.0), ("denoise", &mut e.1)]
}

/// The value of the last `<pre><k>=` line of `t`.
fn line<'a>(t: &'a str, pre: &str, k: &str) -> Option<&'a str> {
    (t.lines().rev()).find_map(|l| l.strip_prefix(pre)?.strip_prefix(k)?.strip_prefix('='))
}

/// The output the player, the live outputs and the editor's preview play on ([`output`]): [`Prefs::audio`], set by
/// the Settings screen.
static AUDIO: Out = Out::new(media::audio::device);

/// An output device looked up off the UI thread (an id lists ALSA's devices): the newest pick looked up so far (its
/// id, the device with that id when there was one), the picks made, the newest one looked up; the lookup
/// (`media::audio::device`).
struct Out {
    m: Mutex<(Option<String>, Option<cpal::Device>, u32, u32)>,
    c: Condvar,
    look: fn(Option<&str>) -> Option<cpal::Device>,
}

/// A pick's lookup result, handed over when it drops: also when the lookup panics, which left every later `get` (each
/// file opened) waiting.
struct Done(&'static Out, u32, Option<String>, Option<cpal::Device>);

impl Drop for Done {
    fn drop(&mut self) {
        let mut m = self.0.m.lock().unwrap_or_else(|e| e.into_inner());
        // an earlier pick whose lookup ends later changes nothing
        if self.1 > m.3 {
            (m.0, m.1, m.3) = (self.2.take(), self.3.take(), self.1);
        }
        self.0.c.notify_all();
    }
}

/// Whether `d` is the device with this id (as [`Prefs::audio`] keeps it).
fn is(d: &cpal::Device, id: &str) -> bool {
    d.id().is_ok_and(|x| x.to_string() == id)
}

impl Out {
    const fn new(look: fn(Option<&str>) -> Option<cpal::Device>) -> Out {
        Out {
            m: Mutex::new((None, None, 0, 0)),
            c: Condvar::new(),
            look,
        }
    }

    /// Looks up the device with this id (as [`Prefs::audio`] keeps it) on a thread of its own. Unknown or None: the
    /// system default, as it is at each `get`.
    fn pick(&'static self, id: Option<String>) {
        let n = {
            let mut m = self.m.lock().unwrap();
            m.2 += 1;
            m.2
        };
        thread::spawn(move || {
            let mut d = Done(self, n, id, None);
            if let Some(i) = d.2.as_deref() {
                d.3 = (self.look)(Some(i)).filter(|x| is(x, i));
            }
        });
    }

    /// The newest pick's device, else the system default; waits while its lookup runs. macOS: a picked device that was
    /// not there at the pick or is gone since (the device kept names it by CoreAudio's id, which lasts while it is
    /// connected) is looked up again here, and kept when found: one back under a new id plays there again.
    fn get(&self) -> Option<cpal::Device> {
        let def = || cpal::default_host().default_output_device();
        let m = self.c.wait_while(self.m.lock().unwrap(), |m| m.3 < m.2);
        let m = m.unwrap();
        let d = m.1.clone();
        #[cfg(target_os = "macos")]
        if let Some(i) = (m.0.clone()).filter(|i| !d.as_ref().is_some_and(|d| is(d, i))) {
            let (n, look) = (m.2, self.look);
            drop(m);
            // a lookup that panics gives the default, as at the pick
            let d = std::panic::catch_unwind(|| look(Some(&i)));
            let d = d.ok().flatten().filter(|x| is(x, &i));
            let mut m = self.m.lock().unwrap();
            // unless a newer pick came meanwhile
            if m.2 == n {
                m.1 = d.clone();
            }
            drop(m);
            return d.or_else(def);
        }
        drop(m);
        d.or_else(def)
    }
}

/// The output device the user picked, else the system default. Waits for a lookup under way (just after a pick):
/// never call it on the UI thread.
pub fn output() -> Option<cpal::Device> {
    AUDIO.get()
}

/// A random (version 4) UUID.
fn uuid() -> String {
    let mut b = [0u8; 16];
    if let Err(e) = File::open("/dev/urandom").and_then(|mut f| f.read_exact(&mut b)) {
        eprintln!("x5desk: /dev/urandom: {e}");
    }
    (b[6], b[8]) = (b[6] & 0x0f | 0x40, b[8] & 0x3f | 0x80);
    let h: String = b.iter().map(|x| format!("{x:02x}")).collect();
    format!(
        "{}-{}-{}-{}-{}",
        &h[..8],
        &h[8..12],
        &h[12..16],
        &h[16..20],
        &h[20..]
    )
}

impl Prefs {
    /// `None`: nothing persists (a test hook without `prefs=`); a missing id is made and saved. Each remembered
    /// setting that reads is taken, the default for one missing or unreadable.
    pub fn load(file: Option<PathBuf>) -> Prefs {
        let mut p = Prefs {
            preset: None,
            audio: None,
            cache: album::CAP,
            id: String::new(),
            exp: None,
            ed: (None, None),
            dest: None,
            lang: None,
            file,
            hook: false,
        };
        let t = p
            .file
            .as_ref()
            .and_then(|f| std::fs::read_to_string(f).ok())
            .unwrap_or_default();
        for l in t.lines() {
            match l.split_once('=') {
                Some(("preset", v)) => p.preset = Some(v.into()),
                Some(("audio", v)) => p.audio = Some(v.into()),
                Some(("cache", v)) => p.cache = v.parse().unwrap_or(p.cache),
                Some(("id", v)) => p.id = v.into(),
                Some(("export_dest", v)) => p.dest = Some(v.into()),
                Some(("lang", v)) => p.lang = l10n::find(v),
                _ => {}
            }
        }
        if t.lines().any(|l| l.starts_with("export.")) {
            let mut x = Set::default();
            for (k, v) in vals(&mut x) {
                if let Some(s) = line(&t, "export.", k) {
                    v.take(s)
                }
            }
            match line(&t, "export.", "preset") {
                Some("none") => x.preset = None,
                Some(k) => x.preset = PRESETS.iter().position(|e| e.0 == k).or(x.preset),
                None => {}
            }
            // a preset whose format the lines changed: custom settings
            x.settle();
            p.exp = Some(x);
        }
        for (k, v) in eds(&mut p.ed) {
            if let Some(s) = line(&t, "editor.", k) {
                v.take(s)
            }
        }
        if p.id.is_empty() {
            p.id = uuid();
            p.save();
        }
        p
    }

    /// A test hook's (`prefs=<file>`): `file` persists as the user's would, but there is no thumbnail cache.
    pub fn hook(file: Option<PathBuf>) -> Prefs {
        Prefs {
            hook: true,
            ..Prefs::load(file)
        }
    }

    pub fn save(&self) {
        let Some(f) = &self.file else { return };
        let mut s = String::new();
        for (k, v) in [
            ("preset", self.preset.clone()),
            ("audio", self.audio.clone()),
            ("cache", Some(self.cache.to_string())),
            ("id", Some(self.id.clone())),
            // a path that isn't UTF-8 isn't kept
            (
                "export_dest",
                self.dest.as_ref().and_then(|d| d.to_str()).map(Into::into),
            ),
            ("lang", self.lang.map(|i| l10n::LOCALES[i].0.into())),
        ] {
            if let Some(v) = v {
                s += &format!("{k}={v}\n");
            }
        }
        if let Some(mut x) = self.exp {
            s += &format!(
                "export.preset={}\n",
                x.preset.map_or("none", |i| PRESETS[i].0)
            );
            for (k, v) in vals(&mut x) {
                s += &format!("export.{k}={}\n", v.text());
            }
        }
        let mut e = self.ed;
        for (k, v) in eds(&mut e) {
            s += &format!("editor.{k}={}\n", v.text());
        }
        let t = f.with_extension("new");
        let r = f
            .parent()
            .map_or(Ok(()), crate::private)
            .and_then(|_| std::fs::write(&t, s))
            .and_then(|_| std::fs::rename(&t, f));
        if let Err(e) = r {
            eprintln!("{}: {e}", f.display());
        }
    }

    /// The thumbnail cache at its limit; none when nothing persists or under a test hook (the user's cache is neither
    /// read, written nor trimmed).
    pub fn thumbs(&self) -> album::Cache {
        let mut c = match self.file {
            Some(_) if !self.hook => album::Cache::new(),
            _ => album::Cache::at(None),
        };
        c.cap = self.cache;
        c
    }

    /// The Export sheet's settings at start: as the user left them, else the defaults in the default preset's format.
    pub fn set(&self) -> Set {
        self.exp.unwrap_or_else(|| {
            let mut x = Set::default();
            if let Some(i) = self.preset() {
                x.apply(i)
            }
            x
        })
    }

    /// The text's locale: the one picked, else the system's; under a test hook the one picked, else the source.
    pub fn locale(&self) -> usize {
        match self.hook {
            true => self.lang.unwrap_or(0),
            false => l10n::pick(self.lang, &l10n::system()),
        }
    }

    /// The default preset's index.
    pub fn preset(&self) -> Option<usize> {
        let k = self.preset.as_deref()?;
        export::PRESETS.iter().position(|p| p.0 == k)
    }
}

/// Cache limits offered, MB.
const CAPS: [u64; 5] = [250, 500, 1000, 2000, 5000];

fn mb(b: u64) -> String {
    match b {
        0..1_000_000_000 => tr!("{n} MB", n = format_args!("{:.1}", b as f64 / 1e6)),
        _ => tr!("{n} GB", n = format_args!("{:.2}", b as f64 / 1e9)),
    }
}

pub struct Settings {
    pub p: Prefs,
    /// the shared device: name and value per row (source text where it is words)
    gpu: Vec<(&'static str, String)>,
    /// its decode checks' counts, which change ([`checks`])
    #[cfg(target_os = "linux")]
    checks: std::sync::Arc<video::gpu::Checks>,
    cache: album::Cache,
    /// the thumbnail cache's files and bytes, measured when the page opens
    usage: Option<Usage>,
    /// the cache thread (a directory of up to ~5000 files): trims to a limit (None: only measures), sends the usage
    io: Option<(Sender<Option<u64>>, Receiver<Usage>)>,
    /// output devices (id, name), listed on a thread when the page first opens: ALSA takes a while
    outs: Vec<(String, String)>,
    listing: Option<Receiver<Vec<(String, String)>>>,
    listed: bool,
    /// the frame it was last drawn in
    shown: Option<u64>,
}

type Usage = (usize, u64);

/// The driver's name and version as wgpu has them, the backend when it has none (Metal: the system's own).
pub fn driver(i: &wgpu::AdapterInfo) -> String {
    let v: Vec<&str> = [&i.driver, &i.driver_info]
        .iter()
        .map(|s| s.trim())
        .filter(|s| !s.is_empty())
        .collect();
    match v.is_empty() {
        true => format!("{:?}", i.backend),
        false => v.join(" "),
    }
}

/// The Graphics page's decode checks row: the pictures a redo recovered and those that could not be decoded since the
/// start, the memory the redos read (the host's fails more often); none where decodes aren't checked (RADV reports no
/// decode status).
#[cfg(target_os = "linux")]
fn checks(c: &video::gpu::Checks) -> Option<String> {
    use std::sync::atomic::Ordering::Relaxed;
    let (r, f) = (c.redone.load(Relaxed), c.failed.load(Relaxed));
    let m = c
        .read()
        .map_or(String::new(), |m| tr!(" (redone from {m} memory)", m));
    c.on.then(|| {
        trn!(
            r,
            "{r} picture recovered{m}, {f} could not be decoded",
            "{r} pictures recovered{m}, {f} could not be decoded",
            r,
            m,
            f
        )
    })
}

/// Codec operations of a video queue, as text.
#[cfg(target_os = "linux")]
fn ops(f: ash::vk::VideoCodecOperationFlagsKHR) -> String {
    use ash::vk::VideoCodecOperationFlagsKHR as V;
    let v: Vec<&str> = [
        (V::DECODE_H264, "H.264"),
        (V::DECODE_H265, "H.265"),
        (V::ENCODE_H264, "H.264"),
        (V::ENCODE_H265, "H.265"),
    ]
    .iter()
    .filter(|x| f.contains(x.0))
    .map(|x| x.1)
    .collect();
    if v.is_empty() {
        "none".into()
    } else {
        v.join(", ")
    }
}

impl Settings {
    pub fn new(g: &Gpu, p: Prefs) -> Settings {
        let i = g.adapter.get_info();
        let mut gpu = vec![
            ("Adapter", i.name.clone()),
            (
                "Type",
                format!(
                    "{:?} ({:04x}:{:04x}), {:?}",
                    i.device_type, i.vendor, i.device, i.backend
                ),
            ),
            ("Driver", driver(&i)),
        ];
        if let Some(w) = &g.passed_over {
            gpu.insert(1, ("Passed over", w.clone()));
        }
        #[cfg(target_os = "linux")]
        let gpu = [
            gpu,
            vec![
                ("Video decode", ops(g.dec.ops)),
                (
                    "Video encode",
                    g.enc.as_ref().map_or("none".into(), |q| ops(q.ops)),
                ),
                (
                    "DMA-BUF export",
                    match g.mem_fd.is_some() {
                        true => "yes (OBS, PipeWire camera)".into(),
                        false => "no".into(),
                    },
                ),
            ],
        ]
        .concat();
        #[cfg(target_os = "macos")]
        let gpu = [
            gpu,
            vec![
                ("Video decode", "VideoToolbox: H.264, H.265".into()),
                ("Video encode", "VideoToolbox: H.264, H.265".into()),
                (
                    "DMA-BUF export",
                    "no (OBS, PipeWire camera: Linux only)".into(),
                ),
            ],
        ]
        .concat();
        let cache = p.thumbs();
        AUDIO.pick(p.audio.clone());
        Settings {
            p,
            gpu,
            #[cfg(target_os = "linux")]
            checks: g.checks.clone(),
            cache,
            usage: None,
            io: None,
            outs: vec![],
            listing: None,
            listed: false,
            shown: None,
        }
    }

    /// Has the cache thread trim the cache to `cap` (None: only measure it) and measure it.
    fn disk(&mut self, ctx: &egui::Context, cap: Option<u64>) {
        let (tx, _) = self.io.get_or_insert_with(|| {
            let ((tx, rx), (utx, urx)) = (mpsc::channel(), mpsc::channel());
            let (c, ctx) = (self.cache.clone(), ctx.clone());
            thread::spawn(move || {
                for cap in rx {
                    if let Some(x) = cap {
                        c.trim(x)
                    }
                    if utx.send(c.usage()).is_err() {
                        break;
                    }
                    ctx.request_repaint();
                }
            });
            (tx, urx)
        });
        let _ = tx.send(cap);
    }

    /// `frame`: the UI frame number (a page shown again after a gap is measured again).
    pub fn ui(&mut self, ui: &mut egui::Ui, frame: u64, cam: &mut Cam, exp: &mut export::Exp) {
        if let Some((_, rx)) = &self.io {
            self.usage = rx.try_iter().last().or(self.usage);
        }
        if self.shown.map(|s| s + 1) != Some(frame) {
            self.disk(ui.ctx(), None);
        }
        self.shown = Some(frame);
        if !self.listed {
            self.listed = true;
            let (tx, rx) = mpsc::channel();
            let c = ui.ctx().clone();
            thread::spawn(move || {
                let v = cpal::default_host()
                    .output_devices()
                    .map(|d| {
                        d.filter_map(|d| {
                            let n = d.description().ok()?.name().to_string();
                            Some((d.id().ok()?.to_string(), n))
                        })
                        .collect()
                    })
                    .unwrap_or_default();
                let _ = tx.send(v);
                c.request_repaint();
            });
            self.listing = Some(rx);
        }
        if let Some(v) = self.listing.as_ref().and_then(|r| r.try_recv().ok()) {
            (self.outs, self.listing) = (v, None);
        }
        let grid = |ui: &mut egui::Ui, id: &str, f: &mut dyn FnMut(&mut egui::Ui)| {
            egui::Grid::new(id)
                .num_columns(2)
                .spacing([24.0, 8.0])
                .min_col_width(160.0)
                .show(ui, |ui| f(ui));
        };
        let weak = ui.visuals().weak_text_color();
        egui::ScrollArea::vertical().auto_shrink(false).show(ui, |ui| {
            ui.heading(t("General"));
            grid(ui, "set general", &mut |ui| {
                ui.label(t("Language"));
                let mut v = vec!["System"];
                v.extend(l10n::LOCALES.map(|l| l.1));
                let tip = "The system's language where x5desk has it, else English (US)";
                let cur = Some(self.p.lang.map_or(0, |i| i + 1));
                let w = egui::vec2(120.0 * v.len() as f32, 36.0);
                let pick = ui.allocate_ui(w, |ui| crate::viewer::seg(ui, "set lang", &v, cur, v.len(), 13.0, &[tip]));
                if let Some(i) = pick.inner.filter(|&i| Some(i) != cur) {
                    self.p.lang = i.checked_sub(1);
                    self.p.save();
                    l10n::set(self.p.locale());
                }
                ui.end_row();
                ui.label("");
                ui.colored_label(
                    weak,
                    t("Dates read year-month-day, sizes are in decimal units (1 MB = 1 000 000 bytes)."),
                );
                ui.end_row();
                ui.label(t("Download folder"));
                ui.horizontal_wrapped(|ui| {
                    ui.monospace(cam.dest().display().to_string());
                    if ui.button(t("Change…")).clicked() {
                        cam.pick_dest();
                    }
                });
                ui.end_row();
                ui.label("");
                ui.colored_label(
                    weak,
                    t("Camera downloads and card imports go here; the Library lists the recordings in it."),
                );
                ui.end_row();
                ui.label(t("Default export preset"));
                let cur = self.p.preset();
                egui::ComboBox::from_id_salt("set preset")
                    .selected_text(export::PRESETS[cur.unwrap_or(0)].1)
                    .width(260.0)
                    .show_ui(ui, |ui| {
                        for (i, x) in export::PRESETS.iter().enumerate() {
                            if ui.selectable_label(cur.unwrap_or(0) == i, x.1).clicked() {
                                self.p.preset = Some(x.0.into());
                                exp.preset(i);
                                self.p.exp = exp.kept;
                                self.p.save();
                            }
                        }
                    });
                ui.end_row();
            });
            ui.add_space(12.0);
            ui.heading(t("Audio"));
            grid(ui, "set audio", &mut |ui| {
                ui.label(t("Output"));
                let name = |id: &Option<String>| match id {
                    None => t("System default").to_string(),
                    Some(i) => (self.outs.iter().find(|o| o.0 == *i)).map_or(i.clone(), |o| o.1.clone()),
                };
                let mut pick = None;
                egui::ComboBox::from_id_salt("set audio out")
                    .selected_text(name(&self.p.audio))
                    .width(320.0)
                    .show_ui(ui, |ui| {
                        if ui.selectable_label(self.p.audio.is_none(), t("System default")).clicked() {
                            pick = Some(None);
                        }
                        for (i, n) in &self.outs {
                            if ui.selectable_label(self.p.audio.as_ref() == Some(i), n).on_hover_text(i).clicked() {
                                pick = Some(Some(i.clone()));
                            }
                        }
                        if self.listing.is_some() {
                            ui.label(t("Listing devices…"));
                        }
                    });
                if let Some(a) = pick {
                    AUDIO.pick(a.clone());
                    self.p.audio = a;
                    self.p.save();
                }
                ui.end_row();
                ui.label("");
                ui.colored_label(
                    weak,
                    t("The player and the live outputs play here from the next file opened, the editor's preview from \
                     its next start."),
                );
                ui.end_row();
            });
            ui.add_space(12.0);
            ui.heading(t("Thumbnail cache"));
            grid(ui, "set cache", &mut |ui| {
                ui.label(t("In use"));
                ui.horizontal(|ui| {
                    match (self.cache.dir(), self.usage) {
                        (None, _) => ui.label(t("no cache folder")),
                        (_, Some((n, b))) => ui.label(tr!("{n} thumbnails, {size}", n, size = mb(b))),
                        _ => ui.label(t("measuring…")),
                    };
                    if ui.button(t("Clear")).on_hover_text(t("Thumbnails come from the camera again")).clicked() {
                        self.disk(ui.ctx(), Some(0));
                    }
                });
                ui.end_row();
                ui.label(t("Limit"));
                let mut c = self.p.cache;
                egui::ComboBox::from_id_salt("set cache cap")
                    .selected_text(mb(c))
                    .show_ui(ui, |ui| {
                        for m in CAPS {
                            ui.selectable_value(&mut c, m * 1_000_000, mb(m * 1_000_000));
                        }
                        // the limit of an older version, or one set by hand
                        if !CAPS.contains(&(self.p.cache / 1_000_000)) {
                            ui.selectable_value(&mut c, self.p.cache, mb(self.p.cache));
                        }
                    });
                if c != self.p.cache {
                    (self.p.cache, self.cache.cap) = (c, c);
                    self.p.save();
                    // the least recently used go first
                    self.disk(ui.ctx(), Some(c));
                }
                ui.end_row();
                ui.label(t("Folder"));
                ui.monospace(self.cache.dir().map_or(t("none").into(), |d| d.display().to_string()));
                ui.end_row();
            });
            ui.add_space(12.0);
            ui.heading(t("Graphics"));
            grid(ui, "set gpu", &mut |ui| {
                for (k, v) in &self.gpu {
                    ui.label(t(k));
                    ui.label(t(v));
                    ui.end_row();
                }
                #[cfg(target_os = "linux")]
                if let Some(v) = checks(&self.checks) {
                    ui.label(t("Decode checks"));
                    ui.label(v);
                    ui.end_row();
                    ui.label("");
                    ui.colored_label(
                        weak,
                        t("The driver reports whether each picture finished decoding. One it left unfinished is decoded \
                         again before it is shown or exported: recovered pictures are correct. One still unfinished \
                         after three tries is used as it came out. Counted since x5desk started."),
                    );
                    ui.end_row();
                }
            });
            ui.add_space(12.0);
            ui.heading(t("Camera link"));
            grid(ui, "set id", &mut |ui| {
                ui.label(t("Client id"));
                ui.monospace(&self.p.id);
                ui.end_row();
                ui.label("");
                ui.colored_label(
                    weak,
                    t("The camera remembers this computer by it once you allow the connection on the camera."),
                );
                ui.end_row();
            });
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Saved and read back; a new file gets an id of its own, kept across loads; unknown lines are skipped. The
    /// language: none (System) until picked, a tag of `l10n::LOCALES` after, an unknown one System again; under a
    /// test hook the source unless one is picked.
    #[test]
    fn persist() {
        let d = std::env::var_os("X5_FIXTURES")
            .map_or_else(std::env::temp_dir, PathBuf::from)
            .join(format!("x5desk-settings-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        let f = d.join("settings");
        let mut p = Prefs::load(Some(f.clone()));
        assert_eq!(
            (p.preset(), p.audio.as_ref(), p.cache, p.lang),
            (None, None, album::CAP, None)
        );
        let id = p.id.clone();
        assert!(id.len() == 36 && id.as_bytes()[14] == b'4', "{id}");
        assert_ne!(id, Prefs::load(None).id);
        (p.preset, p.audio, p.cache, p.lang) = (
            Some("flat1080".into()),
            Some("alsa:pipewire".into()),
            500_000_000,
            l10n::find("en-GB"),
        );
        p.save();
        std::fs::write(&f, std::fs::read_to_string(&f).unwrap() + "colour=blue\n").unwrap();
        let q = Prefs::load(Some(f.clone()));
        assert_eq!(q, p);
        assert_eq!(q.preset(), Some(4));
        assert!(
            std::fs::read_to_string(&f)
                .unwrap()
                .contains("\nlang=en-GB\n")
        );
        std::fs::write(&f, std::fs::read_to_string(&f).unwrap() + "lang=xx-YY\n").unwrap();
        assert_eq!(Prefs::load(Some(f.clone())).lang, None);
        // a test hook's: the one picked, else the source, never the system's
        let h = Prefs::hook(None);
        assert_eq!((h.locale(), Prefs { lang: p.lang, ..h }.locale()), (0, 1));
        std::fs::remove_dir_all(&d).unwrap();
    }

    /// A fresh directory for a prefs file: `<X5_FIXTURES or the temp dir>/x5desk-<n>-<pid>`.
    fn tmp(n: &str) -> PathBuf {
        let d = std::env::var_os("X5_FIXTURES")
            .map_or_else(std::env::temp_dir, PathBuf::from)
            .join(format!("x5desk-{n}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).unwrap();
        d
    }

    /// What the Export sheet and the editor's sound settings remember goes through the prefs lines and back bit for
    /// bit (Debug prints each float's shortest text that reads back to it: −0 and 0.1 + 0.2 included): every setting
    /// off its default, a custom set and one still a preset's. The stabilisation is no line: each clip brings its own.
    #[test]
    fn remembered() {
        let d = tmp("remembered");
        let f = d.join("settings");
        let mut p = Prefs::load(Some(f.clone()));
        let mut x = Set::default();
        x.apply(4);
        let mut x = Set {
            preset: None,
            w: 2560,
            h: 1440,
            mbps: 17.3,
            qp: Some(31),
            fps: Some((30000, 1001)),
            raft: false,
            colour: false,
            look: Some(fx::Look::TealOrange),
            amt: 0.1 + 0.2,
            faces: true,
            plates: true,
            denoise: Some(1.0 / 3.0),
            wind: Some(0.35),
            jq: 77,
            nr: 1e-7,
            ..x
        };
        let mut n = 1.0f32;
        for v in doc::adj(&mut x.adj) {
            n *= -0.7;
            *v = n;
        }
        x.adj.exposure = -0.0;
        let mut y = Set::default();
        y.apply(2);
        (y.look, y.nr) = (Some(fx::Look::Mono), 0.0);
        for (k, ed, dest) in [
            (x, (Some(0.1), None), Some("/media/disk/x5 exports".into())),
            (y, (None, Some(1.0)), None),
        ] {
            (p.exp, p.ed, p.dest) = (Some(k), ed, dest);
            p.save();
            let q = Prefs::load(Some(f.clone()));
            assert_eq!(format!("{q:?}"), format!("{p:?}"));
            assert_eq!(q, p);
        }
        let s = std::fs::read_to_string(&f).unwrap();
        println!("{s}");
        assert!(
            s.contains("export.preset=pano8k\n") && !s.contains("stab") && !s.contains("smooth")
        );
        std::fs::remove_dir_all(&d).unwrap();
    }

    /// A missing or unreadable remembered setting takes its default alone, the others are read; a preset whose format
    /// the lines changed is custom settings, one whose format they keep stays that preset.
    #[test]
    fn remembered_partial() {
        let d = tmp("partial");
        let f = d.join("settings");
        let t = "id=0\nexport.preset=pano4k\nexport.w=wide\nexport.codec=H266\nexport.mbps=NaN\nexport.look=Sepia\n\
                 export.fps=30/0\nexport.wind=0.4\nexport.denoise=\nexport.jq=300\nexport.raft=false\n\
                 export.exposure=0.5\nexport.qp=none\neditor.wind=loud\neditor.denoise=0.6\n";
        std::fs::write(&f, t).unwrap();
        let p = Prefs::load(Some(f.clone()));
        let mut x = Set {
            preset: None,
            wind: Some(0.4),
            raft: false,
            ..Set::default()
        };
        x.adj.exposure = 0.5;
        assert_eq!((p.exp, p.ed), (Some(x), (None, Some(0.6))));
        let t = (t.replace("w=wide", "w=3840\nexport.h=1920\nexport.deep=false"))
            .replace("mbps=NaN", "mbps=60");
        std::fs::write(&f, t).unwrap();
        let k = Prefs::load(Some(f.clone())).exp.unwrap();
        assert_eq!(
            (k.preset, k.w, k.mbps, k.wind),
            (Some(1), 3840, 60.0, Some(0.4))
        );
        std::fs::remove_dir_all(&d).unwrap();
    }

    /// A file from before (the default preset, the output, the cache's limit, the id) reads as it did: nothing
    /// remembered, the Export sheet at start the defaults in the default preset's format; saving it writes no
    /// Export sheet lines.
    #[test]
    fn old_file() {
        let d = tmp("old");
        let f = d.join("settings");
        let id = "0d6c2f1e-58a4-4b7c-9f3e-2a1b5c6d7e8f";
        let t = format!("preset=flat4k\naudio=alsa:pipewire\ncache=500000000\nid={id}\n");
        std::fs::write(&f, &t).unwrap();
        let p = Prefs::load(Some(f.clone()));
        assert_eq!(
            (p.preset(), p.audio.as_deref(), p.cache, p.id.as_str()),
            (Some(5), Some("alsa:pipewire"), 500_000_000, id)
        );
        assert_eq!((p.exp, p.ed), (None, (None, None)));
        let mut x = Set::default();
        x.apply(5);
        assert_eq!(p.set(), x);
        p.save();
        let s = std::fs::read_to_string(&f).unwrap();
        assert!(s.starts_with(&t) && !s.contains("export."), "{s}");
        std::fs::remove_dir_all(&d).unwrap();
    }

    /// The Export sheet at start: the defaults; in the default preset's format when one is picked; the remembered
    /// settings when there are any, whatever the default preset (picking one gives them its format:
    /// `export::tests::kept`).
    #[test]
    fn default_preset() {
        let mut p = Prefs::load(None);
        assert_eq!(p.set(), Set::default());
        p.preset = Some("vert1080".into());
        let mut x = Set::default();
        x.apply(6);
        assert_eq!(p.set(), x);
        let k = Set {
            look: Some(fx::Look::Film),
            ..Set::default()
        };
        p.exp = Some(k);
        assert_eq!(p.set(), k);
    }

    /// The output device, looked up off the UI thread: every listed id as the page stores it finds that device
    /// (cpal's `device_by_id` took ALSA's `sysdefault:CARD=x` and `usbstream:CARD=x` for other ids and played on the
    /// default), an unknown one gives the default, and of two picks in a row the later wins whichever lookup ends
    /// first.
    #[test]
    fn out() {
        // not AUDIO: other tests play on it
        static O: Out = Out::new(media::audio::device);
        let h = cpal::default_host();
        let id = |d: Option<cpal::Device>| Some(d?.id().ok()?.to_string());
        let outs: Vec<String> = (h.output_devices().into_iter().flatten())
            .filter_map(|d| id(Some(d)))
            .collect();
        let t0 = std::time::Instant::now();
        let bad: Vec<&String> = (outs.iter())
            .filter(|i| {
                O.pick(Some(i.to_string()));
                id(O.get()).as_ref() != Some(i)
            })
            .collect();
        println!(
            "{} output devices, {:.1} ms a lookup; found as another: {bad:?}",
            outs.len(),
            t0.elapsed().as_secs_f64() * 1e3 / outs.len().max(1) as f64
        );
        assert!(bad.is_empty());
        if let [.., a, b] = &outs[..] {
            O.pick(Some(a.clone()));
            O.pick(Some(b.clone()));
            assert_eq!(id(O.get()).as_ref(), Some(b));
        }
        O.pick(Some("alsa:no such device".into()));
        assert_eq!(id(O.get()), id(h.default_output_device()));
    }

    /// A lookup that panics still counts as done: `get` gives the system default instead of waiting for good (every
    /// file opened after it would hang), and the next pick is looked up as usual.
    #[test]
    fn out_panic() {
        static O: Out = Out::new(|i| match i {
            Some("panic") => panic!("a lookup that panics (this test)"),
            i => media::audio::device(i),
        });
        let id = |d: Option<cpal::Device>| Some(d?.id().ok()?.to_string());
        let def = id(cpal::default_host().default_output_device());
        let get = || {
            let (tx, rx) = mpsc::channel();
            thread::spawn(move || tx.send(id(O.get())));
            rx.recv_timeout(std::time::Duration::from_secs(10))
        };
        O.pick(Some("panic".into()));
        assert_eq!(get(), Ok(def.clone()), "waits for the lookup that panicked");
        O.pick(None);
        assert_eq!(get(), Ok(def));
    }

    /// macOS: a picked device that was not there at its pick, or whose kept device now names another one or none
    /// (CoreAudio's ids last while a device is connected), is looked up again at the next `get` and kept: one back
    /// under a new id plays there again.
    #[cfg(target_os = "macos")]
    #[test]
    fn out_again() {
        static O: Out = Out::new(media::audio::device);
        let id = |d: &cpal::Device| d.id().unwrap().to_string();
        let outs: Vec<cpal::Device> =
            (cpal::default_host().output_devices().into_iter().flatten()).collect();
        let Some(a) = outs.first() else {
            eprintln!("no output device: skipped");
            return;
        };
        let kept = || O.m.lock().unwrap().1.as_ref().map(id);
        *O.m.lock().unwrap() = (Some(id(a)), None, 1, 1);
        let t0 = std::time::Instant::now();
        let got = O.get().as_ref().map(id);
        let (ms, n) = (t0.elapsed().as_secs_f64() * 1e3, outs.len());
        println!("{n} output devices; {ms:.2} ms to look one up again");
        assert_eq!(got, Some(id(a)), "not there at the pick");
        assert_eq!(kept(), Some(id(a)));
        if let Some(b) = outs.get(1) {
            O.m.lock().unwrap().1 = Some(b.clone());
            let got = O.get().as_ref().map(id);
            assert_eq!(got, Some(id(a)), "kept as another device");
            assert_eq!(kept(), Some(id(a)));
        }
    }

    /// The page reads and trims the thumbnail cache on a thread of its own: its first frame (pass 1 here, which the
    /// page took for a continuation and never measured) has no number yet, the usage follows, Clear's request (limit
    /// 0) empties the cache; a test hook's prefs have no cache.
    #[test]
    fn cache_thread() {
        let d = std::env::var_os("X5_FIXTURES")
            .map_or_else(std::env::temp_dir, PathBuf::from)
            .join(format!("x5desk-thumbs-{}", std::process::id()));
        let t = d.join("thumbs");
        std::fs::create_dir_all(&t).unwrap();
        for i in 0..3 {
            std::fs::write(t.join(format!("{i:016x}")), [0u8; 100]).unwrap();
        }
        let g = std::sync::Arc::new(Gpu::new().unwrap());
        let cx = stitch::Ctx::new(&g.device, &g.queue);
        let ctx = egui::Context::default();
        // one pass per frame: a second one (the grids' first layout) would take the thread's answer in the same frame
        ctx.options_mut(|o| o.max_passes = 1.try_into().unwrap());
        let p = Prefs::load(None);
        assert!(p.thumbs().dir().is_none());
        let mut cam = Cam::new(
            &ctx,
            None,
            &[],
            false,
            None,
            &p,
            None,
            (crate::bt::sim(false), vec![]),
            false,
        );
        let mut exp = export::Exp::new(&g, &cx, &ctx, Some(d.join("out")), false);
        let mut s = Settings::new(&g, p);
        s.cache = album::Cache::at(Some(t.clone()));
        let mut n = 0;
        let mut frame = |s: &mut Settings| {
            n += 1;
            let mut o = ctx.run_ui(Default::default(), |ui| s.ui(ui, n, &mut cam, &mut exp));
            // no renderer takes them
            o.textures_delta.clear();
            s.usage
        };
        type F<'a> = dyn FnMut(&mut Settings) -> Option<Usage> + 'a;
        let until = |s: &mut Settings, f: &mut F, u| {
            let t0 = std::time::Instant::now();
            while f(s) != Some(u) {
                assert!(t0.elapsed().as_secs() < 10, "{:?}", s.usage);
                thread::sleep(std::time::Duration::from_millis(5));
            }
        };
        assert_eq!(frame(&mut s), None, "the UI thread read the cache");
        until(&mut s, &mut frame, (3, 300));
        s.disk(&egui::Context::default(), Some(0));
        until(&mut s, &mut frame, (0, 0));
        assert_eq!(std::fs::read_dir(&t).unwrap().count(), 0);
        drop((s, frame));
        std::fs::remove_dir_all(&d).unwrap();
    }

    /// Graphics' decode checks row: none where decodes aren't checked (RADV); where they are (NVIDIA), pictures
    /// `Decoder::fake` marks unfinished are redone, and the device's count over two decoders, one gone already, rises
    /// by the pictures they recovered, which the row says.
    #[cfg(target_os = "linux")]
    #[test]
    fn decode_checks() {
        use std::sync::atomic::Ordering::Relaxed;
        use video::{Codec, Decoder, check};
        let g = Gpu::new().unwrap();
        let s = Settings::new(&g, Prefs::load(None));
        let row = || checks(&s.checks);
        if !g.checks.on {
            println!("{}: decodes not checked, no row", g.adapter.get_info().name);
            return assert_eq!(row(), None);
        }
        let (side, mut sum) = (256, 0);
        assert_eq!(
            row().as_deref(),
            Some("0 pictures recovered, 0 could not be decoded")
        );
        for _ in 0..2 {
            let mut d =
                Decoder::new(&g, Codec::H264, &check::sets(side, true), side, side).unwrap();
            assert!([1, 2, 4].iter().all(|&f| d.fake(f, false)));
            for k in 0..3 {
                for au in [check::flat(side, k, 128), check::skip(side, 1)] {
                    let f = d.decode(&g, &[&au]).unwrap();
                    d.release(&g, f);
                }
            }
            let t0 = std::time::Instant::now();
            while d.ready() < d.frame {
                assert!(
                    t0.elapsed().as_secs() < 10,
                    "{} of {} ready",
                    d.ready(),
                    d.frame
                );
                thread::sleep(std::time::Duration::from_millis(5));
            }
            assert!(
                d.redone() >= 3 && d.failed() == 0,
                "{} redone, {} failed",
                d.redone(),
                d.failed()
            );
            sum += d.redone();
        }
        let r = row().unwrap();
        println!("{sum} redone: {r}");
        assert_eq!(g.checks.redone.load(Relaxed), sum);
        assert!(
            r.starts_with(&format!("{sum} pictures recovered (redone from ")),
            "{r}"
        );
        assert!(r.ends_with(", 0 could not be decoded"), "{r}");
    }
}
