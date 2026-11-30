//! The Camera place: the X5 over USB or Wi-Fi. The camera worker (`cam::camera`) owns the link: it follows USB hotplug,
//! connects (automatically if wanted; the sync runs on the link's thread and a disconnect or quit cancels it), reads
//! identity, battery, storage, Wi-Fi and clock, sets the camera clock (on every connect of the app's own, its answers
//! not waited for), lists the album, fetches thumbnails (disk cache first, the ones on screen first), runs the download
//! queue and the camera commands, and follows the camera's notifications. The UI sends it commands and draws what it
//! reports. The capture side (`capture.rs`) shares the session through [`cam::camera::Tap`]: the handle, and the
//! live-preview packets and notifications, which the events thread hands it directly.
//!
//! One screen: the header (the camera's name and state; link, firmware and clock; battery, card, time left; Live
//! preview | Webcam Mode; the camera's details; Disconnect), the picture and one side panel of faces: shooting (the
//! capture side's), the camera's details (identity, clock and Sync time, the capture worker's state, the camera's
//! Wi-Fi, Format), connecting (USB and Auto-connect, Bluetooth and Wi-Fi: `bt`; a camera that joined the user's
//! network, station mode, connects here over Wi-Fi). Not connected, the picture's place says what is happening and how
//! to connect, and the panel shows the connecting face. The downloads list sits in Activity's place until Activity's
//! own stage takes the downloads in.
//!
//! The album can show a mounted card instead (`disk`: the X5 in USB mass-storage mode, or its card in a reader): the
//! worker watches the mount table, lists the card's DCIM with the same grouping, reads thumbnails from the trailers,
//! and imports through the download queue. The album shows in the Library's browser (`library::browse`), which draws
//! it through the album's state and actions here: its items, thumbnail textures, download, delete, favorite and the
//! confirmations.

use crate::{
    album::{self, Cache, Item, Kind},
    bt,
    capture::{Capture, Src, pills, pills_w},
    conf, disk,
    dl::{self, St},
    l10n::{t, tx},
    theme::*,
    viewer,
};
pub use cam::camera::{
    Cmd, Conn, Connect, Info, Stats, Taps, Up, Worker, battery, clock, empty, level, low,
};
use eframe::{egui, egui_wgpu::RenderState};
use link::{Camera, Plug, pb};
use std::{
    cell::Cell,
    collections::{HashMap, HashSet},
    path::{Path, PathBuf},
    sync::{
        Arc, Mutex,
        atomic::{AtomicBool, Ordering::Relaxed},
        mpsc::{self, Receiver},
    },
    thread,
    time::{Duration, SystemTime},
};

/// Thumbnail textures a [`Shelf`] keeps (320 × 160 RGBA, 200 KB each): the least recently drawn go first.
const TEX: usize = 512;

/// Thumbnail textures by item key (`None`: the item has none) and the frame they were last drawn in: past [`TEX`], one
/// not asked for is not kept, and at the end of a frame the least recently drawn go, never one drawn in it.
#[derive(Default)]
pub struct Shelf {
    map: HashMap<String, (Option<egui::TextureHandle>, Cell<u64>)>,
    frame: u64,
}

impl Shelf {
    /// The texture once its answer came (`Some(None)`: the item has none); counts as drawn in this frame.
    pub fn get(&self, k: &str) -> Option<Option<&egui::TextureHandle>> {
        let t = self.map.get(k)?;
        t.1.set(self.frame);
        Some(t.0.as_ref())
    }

    /// An answer for `k`; past the cap kept only when `asked` (on screen).
    pub fn put(
        &mut self,
        ctx: &egui::Context,
        k: String,
        t: Option<(u32, u32, Vec<u8>)>,
        asked: bool,
    ) {
        if t.is_some() && self.map.len() >= TEX && !asked {
            return;
        }
        let t = t.map(|(w, h, px)| {
            let img = egui::ColorImage::from_rgba_unmultiplied([w as usize, h as usize], &px);
            ctx.load_texture(format!("thumb {k}"), img, egui::TextureOptions::LINEAR)
        });
        self.map.insert(k, (t, Cell::new(self.frame)));
    }

    /// After a frame that drew thumbnails: past the cap the least recently drawn go, down to three quarters of it.
    pub fn end(&mut self) {
        let f = self.frame;
        if self.map.len() > TEX {
            let mut s: Vec<(u64, String)> = (self.map.iter())
                .filter(|t| t.1.1.get() < f)
                .map(|(k, t)| (t.1.get(), k.clone()))
                .collect();
            s.sort_unstable();
            for (_, k) in s.iter().take(self.map.len() - TEX * 3 / 4) {
                self.map.remove(k);
            }
        }
        self.frame += 1;
    }

    #[cfg(test)]
    pub fn count(&self) -> usize {
        self.map.len()
    }

    pub fn has(&self, k: &str) -> bool {
        self.map.contains_key(k)
    }

    pub fn clear(&mut self) {
        self.map.clear()
    }
}

/// Destination folder and auto-connect, as `key=value` lines in `<config>/x5desk/camera`.
struct Set {
    dest: PathBuf,
    auto: bool,
    file: Option<PathBuf>,
}

impl Set {
    fn load(file: Option<PathBuf>) -> Set {
        let mut s = Set {
            dest: crate::videos()
                .unwrap_or_else(|| PathBuf::from("."))
                .join("x5desk"),
            auto: true,
            file,
        };
        let t = s
            .file
            .as_ref()
            .and_then(|f| std::fs::read_to_string(f).ok())
            .unwrap_or_default();
        for l in t.lines() {
            match l.split_once('=') {
                Some(("dest", v)) => s.dest = v.into(),
                Some(("auto", v)) => s.auto = v == "1",
                _ => {}
            }
        }
        s
    }

    fn save(&self) {
        let Some(f) = &self.file else { return };
        let s = format!("dest={}\nauto={}\n", self.dest.display(), self.auto as u8);
        if let Err(e) = f
            .parent()
            .map_or(Ok(()), crate::private)
            .and_then(|_| std::fs::write(f, s))
        {
            eprintln!("{}: {e}", f.display());
        }
    }
}

/// What the `camera=` hook asks to start on: the downloads (Activity's place), the camera's details, its connection
/// (Bluetooth and Wi-Fi). The album is the Library's.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Pane {
    Downloads,
    Settings,
    Wireless,
}

/// The side panel's faces: shooting (the capture controls), the camera's details, connecting (USB, Bluetooth, Wi-Fi).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Face {
    Shoot,
    Info,
    Link,
}

impl Pane {
    pub fn parse(s: &str) -> Option<Pane> {
        Some(match s {
            "downloads" => Pane::Downloads,
            "settings" => Pane::Settings,
            "wireless" => Pane::Wireless,
            _ => return None,
        })
    }

    /// The panel's face a start on `p` shows: the camera's details for `settings`, Bluetooth and Wi-Fi for `wireless`,
    /// else shooting (the downloads are Activity's).
    pub fn face(p: Option<Pane>) -> Face {
        match p {
            Some(Pane::Settings) => Face::Info,
            Some(Pane::Wireless) => Face::Link,
            _ => Face::Shoot,
        }
    }
}

/// A camera change waiting for the user's confirmation.
enum Ask {
    /// URIs, items, items not downloaded
    Delete(Vec<String>, usize, usize),
    Fav(Vec<(String, bool)>),
    Format,
    Time,
}

pub fn mb(b: u64) -> String {
    match b {
        0..1_000_000_000 => tr!("{n} MB", n = format_args!("{:.1}", b as f64 / 1e6)),
        _ => tr!("{n} GB", n = format_args!("{:.2}", b as f64 / 1e9)),
    }
}

pub fn dur(ms: u64) -> String {
    let s = ms / 1000;
    match s {
        0..3600 => format!("{}:{:02}", s / 60, s % 60),
        _ => format!("{}:{:02}:{:02}", s / 3600, s / 60 % 60, s % 60),
    }
}

/// The Clock row: the camera clock minus this computer's, s.
fn skew(s: i64) -> String {
    match s {
        -2..=2 => t("in sync with this computer").into(),
        s => tr!("{s} s from this computer", s = format_args!("{s:+}")),
    }
}

pub fn storage(s: &pb::Storage) -> String {
    use pb::Card::*;
    match s.card() {
        Ok => tr!(
            "{free} free of {total}",
            free = mb(s.free),
            total = mb(s.total)
        ),
        Missing => t("no SD card").into(),
        Full => t("SD card full").into(),
        Unformatted => t("SD card needs formatting").into(),
        Formatting => t("formatting").into(),
        x => format!("{x:?}"),
    }
}

pub struct Cam {
    w: Worker,
    pub tap: Taps,
    q: dl::Shared,
    auto: Arc<AtomicBool>,
    set: Set,
    pub info: Info,
    items: Vec<Item>,
    /// the album's thumbnail textures
    tex: Shelf,
    /// items whose files are all in the destination folder
    have: HashSet<String>,
    /// counts changes of the album and of what is downloaded (the Library redoes its tiles)
    pub rev: u64,
    stats: Option<Stats>,
    pub face: Face,
    /// the Library is to show the album (a connect from Bluetooth and Wi-Fi)
    pub show: bool,
    /// test hook: say which camera connected (the runs must never reach the real one)
    log: bool,
    ask: Option<Ask>,
    typed: String,
    pw: bool,
    note: Option<(String, bool)>,
    dlg: Option<Receiver<Option<PathBuf>>>,
    wanted: Vec<String>,
    ctx: egui::Context,
    /// Bluetooth and Wi-Fi (none in tests of the rest)
    pub bt: Option<bt::Bt>,
    /// the client id the camera authorizes
    id: String,
    /// the worker follows the bus
    usb: bool,
    /// test hook: import a card's whole album once it is listed
    pub import: bool,
}

/// The bar's camera state, and the rail's camera chip's tooltip. A mounted disk of the camera's own is the X5 in U-disk
/// mode (Webcam Mode has no disk), whatever the bus scan says; the scan's [`Plug::Disk`] (`070a:4027`) is the X5 as a
/// disk not mounted (yet), or the first seconds of app mode.
pub fn status(i: &Info) -> String {
    let app = t(
        "choose Android App on its USB menu for the full features (settings, capture, live preview)",
    );
    match (i.conn, i.plug, &i.id) {
        (Conn::On, _, Some(id)) => tr!(
            "{model} · firmware {firmware}",
            model = id.model,
            firmware = id.firmware
        ),
        (Conn::Connecting, ..) => match i.since.map_or(0, |t| t.elapsed().as_secs()) {
            s @ 3.. => tr!("Connecting… no answer for {s} s (gives up at 30 s)", s),
            _ => t("Connecting…").into(),
        },
        (_, Some(Plug::App), _) => t("X5 found").into(),
        (_, p, _) => match (i.disk.iter().find(|v| v.cam.is_some()), &i.src) {
            (Some(v), Some(r)) if *r == v.root => {
                tr!(
                    "Camera in U-disk mode: the Library shows its card; {app}",
                    app
                )
            }
            (Some(_), _) => tr!(
                "Camera in U-disk mode: pick its card in the Library; {app}",
                app
            ),
            _ if p == Some(Plug::Disk) => tr!(
                "Camera in U-disk mode (or starting): its card shows in the Library once mounted; {app}",
                app
            ),
            _ if p == Some(Plug::Other) => {
                t("Insta360 camera in another USB mode: choose Android App on its USB menu").into()
            }
            (_, Some(_)) => {
                t("No camera: the Library shows a card; connect the X5 by USB in app mode").into()
            }
            _ => t("No camera: connect the X5 by USB in app mode").into(),
        },
    }
}

impl Cam {
    /// `usb`: follow the bus and connect (off for test-hook runs of other screens); `dls`: camera URIs to queue
    /// (test hook); `sim`: connect to this (a simulated camera) at once instead. `p`: the client id and the
    /// thumbnail cache ([`Prefs::thumbs`](crate::settings::Prefs::thumbs)); `disks`: where to look for mounted cards;
    /// `ble`: the Bluetooth adapter and commands to run at once (test hook); `keep`: the camera settings and the
    /// download queue are the user's (not under the hook: neither read nor written).
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        ctx: &egui::Context,
        pane: Option<Pane>,
        dls: &[String],
        usb: bool,
        sim: Option<Connect>,
        p: &crate::settings::Prefs,
        disks: Option<disk::Watch>,
        ble: (bt::Open, Vec<bt::Cmd>),
        keep: bool,
    ) -> Cam {
        let cfg = crate::xdg("XDG_CONFIG_HOME", ".config").map(|d| d.join("x5desk"));
        let cfg = cfg.filter(|_| keep);
        let set = Set::load(cfg.as_ref().map(|d| d.join("camera")));
        let mut q = dl::Queue::load(cfg.map(|d| d.join("downloads")));
        for u in dls {
            q.add(u, set.dest.join(album::name(u)));
        }
        let q = Arc::new(Mutex::new(q));
        let s = sim.is_some();
        let mut c = Cam::with(
            ctx,
            pane,
            set,
            q,
            sim.unwrap_or_else(|| Box::new(Camera::usb)),
            p.thumbs(),
            usb && !s,
        );
        if s {
            let _ = c.w.tx.send(Cmd::Plug(Plug::App));
            let _ = c.w.tx.send(Cmd::Connect { clock: true });
        }
        if let Some(d) = disks {
            let _ = c.w.tx.send(Cmd::Watch(d));
        }
        c.id.clone_from(&p.id);
        c.bt = Some(bt::Bt::new(ctx, ble.0, p.id.clone(), ble.1));
        c.log = !keep;
        c
    }

    pub fn dest(&self) -> &Path {
        &self.set.dest
    }

    /// `save`: also in the camera settings file (not for the test hook's folder).
    pub fn set_dest(&mut self, d: PathBuf, save: bool) {
        self.set.dest = d;
        if save {
            self.set.save()
        } else {
            self.set.file = None
        }
        self.mark();
    }

    /// Asks for another download folder (the portal dialog blocks: off the UI thread); [`Cam::tick`] takes it.
    pub fn pick_dest(&mut self) {
        if self.dlg.is_some() {
            return;
        }
        let (tx, rx) = mpsc::channel();
        let (ctx, d) = (self.ctx.clone(), self.set.dest.clone());
        thread::spawn(move || {
            let _ = tx.send(rfd::FileDialog::new().set_directory(d).pick_folder());
            ctx.request_repaint();
        });
        self.dlg = Some(rx);
    }

    fn with(
        ctx: &egui::Context,
        pane: Option<Pane>,
        set: Set,
        q: dl::Shared,
        connect: Connect,
        cache: Cache,
        usb: bool,
    ) -> Cam {
        let auto = Arc::new(AtomicBool::new(set.auto));
        let (c, tap) = (ctx.clone(), Taps::default());
        let w = Worker::spawn(
            connect,
            q.clone(),
            cache,
            auto.clone(),
            usb,
            tap.clone(),
            move || c.request_repaint(),
        );
        Cam {
            w,
            tap,
            q,
            auto,
            set,
            info: Info::default(),
            items: vec![],
            tex: Shelf::default(),
            have: HashSet::new(),
            rev: 0,
            stats: None,
            face: Pane::face(pane),
            show: false,
            log: false,
            ask: None,
            typed: String::new(),
            pw: false,
            note: None,
            dlg: None,
            wanted: vec![],
            ctx: ctx.clone(),
            bt: None,
            id: String::new(),
            usb,
            import: false,
        }
    }

    /// Recordings in the destination folder and finished downloads elsewhere, one file per recording, oldest
    /// first (for the Library: what is there, also after the queue let go of it).
    pub fn done(&self) -> Vec<PathBuf> {
        let q = self.q.lock().unwrap();
        let mut v: Vec<(SystemTime, PathBuf)> = std::fs::read_dir(&self.set.dest)
            .into_iter()
            .flatten()
            .filter_map(|e| Some(e.ok()?.path()))
            .chain(
                q.v.iter()
                    .filter(|d| d.st == St::Done)
                    .map(|d| d.dst.clone()),
            )
            .filter(|p| {
                p.extension().is_some_and(|e| {
                    ["insv", "lrv", "mp4"]
                        .iter()
                        .any(|x| e.eq_ignore_ascii_case(x))
                })
            })
            .filter_map(|p| Some((std::fs::metadata(&p).ok()?.modified().ok()?, p)))
            .collect();
        v.sort_by(|a, b| b.cmp(a));
        let mut seen = HashSet::new();
        v.retain(|x| {
            seen.insert(crate::library::key(
                &x.1.file_name().unwrap_or_default().to_string_lossy(),
            ))
        });
        v.into_iter().rev().map(|x| x.1).collect()
    }

    /// A Camera screen whose worker is the caller: reports go in through the sender, commands come out of the receiver.
    #[cfg(test)]
    pub fn headless(dest: PathBuf, q: dl::Shared) -> (Cam, mpsc::Sender<Up>, Receiver<Cmd>) {
        let set = Set {
            dest,
            auto: false,
            file: None,
        };
        let none: Connect = Box::new(|| Err(link::Error::NoDevice).into());
        let ctx = egui::Context::default();
        let mut c = Cam::with(&ctx, None, set, q, none, Cache::at(None), false);
        let ((tx, crx), (utx, rx)) = (mpsc::channel(), mpsc::channel());
        c.w = Worker::fake(tx, rx);
        (c, utx, crx)
    }

    /// The album: the camera's items, or the card's ([`Cam::card`]).
    pub fn items(&self) -> &[Item] {
        &self.items
    }

    /// The card the album shows (its mount point); none: the camera's album.
    pub fn card(&self) -> Option<&Path> {
        self.info.src.as_deref()
    }

    /// The album's commands that change the camera work: it is connected and the album is its own.
    pub fn on(&self) -> bool {
        self.info.conn == Conn::On && self.info.src.is_none()
    }

    /// All of the item's files are in the download folder.
    pub fn have(&self, k: &str) -> bool {
        self.have.contains(k)
    }

    /// The item's thumbnail once its answer came (`Some(None)`: it has none); counts as drawn in this frame.
    pub fn thumb(&self, k: &str) -> Option<Option<&egui::TextureHandle>> {
        self.tex.get(k)
    }

    /// After a frame that drew the album: the thumbnails it lacked go first (`want`, as shown), and the textures past
    /// the cap go, the least recently drawn first, never one drawn in this frame.
    pub fn drawn(&mut self, want: Vec<String>) {
        self.tex.end();
        if !want.is_empty() && want != self.wanted {
            let _ = self.w.tx.send(Cmd::Want(want.clone()));
            self.wanted = want;
        }
    }

    /// Shows a card's album (its mount point), or the camera's.
    pub fn source(&self, r: Option<PathBuf>) {
        if r != self.info.src {
            let _ = self.w.tx.send(Cmd::Source(r));
        }
    }

    pub fn refresh(&self) {
        let _ = self.w.tx.send(Cmd::Refresh);
    }

    /// Copies the items' files into the download folder: from the camera, or a card's imported.
    pub fn download(&self, its: &[&Item]) {
        let mut q = self.q.lock().unwrap();
        for u in its.iter().flat_map(|it| &it.uris) {
            let dst = self.set.dest.join(album::name(u));
            match &self.info.src {
                Some(r) => q.add(&format!("file://{}", r.join(&u[1..]).display()), dst),
                None => q.add(u, dst),
            }
        }
        q.save();
    }

    /// Asks to delete the items from the camera.
    pub fn delete(&mut self, its: &[&Item]) {
        let u: Vec<String> = its.iter().flat_map(|it| it.uris.clone()).collect();
        let not = its.iter().filter(|it| !self.have.contains(&it.key)).count();
        self.ask = Some(Ask::Delete(u, its.len(), not));
    }

    /// Asks to mark the items as favorites on the camera, or to unmark them.
    pub fn fav(&mut self, its: &[&Item], on: bool) {
        self.ask = Some(Ask::Fav(
            its.iter().map(|it| (it.flag().to_owned(), on)).collect(),
        ));
    }

    /// Any of the item's files waits in the download queue or is on its way.
    pub fn queued(&self, it: &Item) -> bool {
        let q = self.q.lock().unwrap();
        let d: Vec<PathBuf> = (it.uris.iter())
            .map(|u| self.set.dest.join(album::name(u)))
            .collect();
        q.v.iter().any(|x| x.st != St::Done && d.contains(&x.dst))
    }

    /// The file an item opens from: the downloaded one, else straight from the card; none for what opens nowhere or
    /// a camera item not downloaded.
    pub fn file(&self, it: &Item) -> Option<PathBuf> {
        let have = self.have.contains(&it.key);
        let ok = it.kind == Kind::Video || crate::photo::is(Path::new(&it.uris[0]));
        match (&self.info.src, have) {
            _ if !ok => None,
            (Some(r), false) => Some(r.join(&it.uris[0][1..])),
            (_, true) => Some(self.set.dest.join(album::name(&it.uris[0]))),
            _ => None,
        }
    }

    /// Nothing pending: the bus was looked at, an automatic connection was tried, an album has its thumbnails, a
    /// card's too, Bluetooth and Wi-Fi's flows are done while shown (test hook).
    pub fn idle(&self) -> bool {
        let i = &self.info;
        let link = self.face == Face::Link || i.conn != Conn::On;
        (i.plug.is_some() || !self.usb)
            && (i.src.is_none() || self.stats.is_some())
            && (!link || self.bt.as_ref().is_none_or(bt::Bt::idle))
            && match i.conn {
                Conn::Connecting => false,
                Conn::On => i.busy || self.stats.is_some(),
                Conn::Off => i.plug != Some(Plug::App) || !self.set.auto || i.tries > 0,
            }
    }

    /// Which items' files are all in the download folder.
    fn mark(&mut self) {
        let d: HashSet<std::ffi::OsString> = std::fs::read_dir(&self.set.dest)
            .into_iter()
            .flatten()
            .filter_map(|e| Some(e.ok()?.file_name()))
            .collect();
        self.have = self
            .items
            .iter()
            .filter(|it| {
                it.uris
                    .iter()
                    .all(|u| d.contains(std::ffi::OsStr::new(album::name(u))))
            })
            .map(|it| it.key.clone())
            .collect();
        self.rev += 1;
    }

    /// Every frame: takes what the worker reported. Returns files that finished downloading.
    pub fn tick(&mut self) -> Vec<PathBuf> {
        let mut done = vec![];
        while let Ok(u) = self.w.rx.try_recv() {
            match u {
                Up::Info(i) => {
                    // a card's album stays when the camera goes, another source's goes
                    if i.conn != Conn::On && self.info.conn == Conn::On && i.src.is_none()
                        || i.src != self.info.src
                    {
                        (self.items, self.stats) = (vec![], None);
                        self.tex.clear();
                        self.wanted.clear();
                        self.rev += 1;
                    }
                    if let Some(id) = i.id.as_ref().filter(|_| self.log && self.info.id.is_none()) {
                        eprintln!("x5desk: camera {} serial {} connected", id.model, id.serial)
                    }
                    self.info = i
                }
                Up::Album(v, _) => {
                    self.items = v;
                    self.mark();
                    if let Some(r) = self.info.src.as_ref().filter(|_| self.import) {
                        self.import = false;
                        let mut q = self.q.lock().unwrap();
                        for u in self.items.iter().flat_map(|it| &it.uris) {
                            let src = format!("file://{}", r.join(&u[1..]).display());
                            q.add(&src, self.set.dest.join(album::name(u)));
                        }
                        q.save();
                    }
                }
                Up::Thumb(k, t) => {
                    // a big card: the ones off screen wait until they are shown, the worker sends them again then
                    let w = self.wanted.contains(&k);
                    self.tex.put(&self.ctx, k, t, w)
                }
                Up::Done(p) => {
                    self.mark();
                    done.push(p)
                }
                Up::Note(s, e) => {
                    if e {
                        eprintln!("x5desk: camera: {s}")
                    }
                    self.note = Some((s, e))
                }
                Up::Stats(s) => {
                    eprintln!(
                        "x5desk: album of {} items listed in {:.0} ms; thumbnails: {} from the camera ({}) and {} \
                         from the cache in {:.2} s",
                        self.items.len(),
                        s.list_ms,
                        s.cam,
                        mb(s.bytes as u64),
                        s.cached,
                        s.secs
                    );
                    self.stats = Some(s)
                }
            }
        }
        if let Some(r) = &self.dlg
            && let Ok(p) = r.try_recv()
        {
            self.dlg = None;
            if let Some(p) = p {
                self.set_dest(p, true)
            }
        }
        if self.q.lock().unwrap().v.iter().any(|d| d.st == St::Running) {
            self.ctx.request_repaint_after(Duration::from_millis(250));
        }
        if let Some(b) = &mut self.bt {
            b.tick()
        }
        done
    }

    /// The Camera place: the header; with the camera connected (or Webcam Mode) the picture and the panel's face, without
    /// it the way to connect beside the panel's connection face.
    pub fn ui(&mut self, ui: &mut egui::Ui, rs: &RenderState, cap: &mut Capture) {
        egui::Panel::top("cam head")
            .frame(egui::Frame::new().inner_margin(egui::Margin::symmetric(20, 12)))
            .show(ui, |ui| self.head(ui, cap));
        self.dialog(ui.ctx());
        let on = self.info.conn == Conn::On;
        let web = cap.src == Src::Webcam;
        let face = if on { self.face } else { Face::Link };
        let w = if ui.available_width() >= 1100.0 {
            340.0
        } else {
            300.0
        };
        egui::Panel::right("cam side")
            .resizable(false)
            .exact_size(w)
            .frame(egui::Frame::new().fill(PANEL))
            .show(ui, |ui| {
                egui::ScrollArea::vertical()
                    .auto_shrink(false)
                    .show(ui, |ui| {
                        ui.spacing_mut().item_spacing.y = 0.0;
                        if web {
                            cap.webcam(ui);
                        }
                        if face != Face::Shoot && on {
                            viewer::section(ui, false, |ui| {
                                if viewer::quiet(ui, Some(BACK), "Shooting", false).clicked() {
                                    self.face = Face::Shoot
                                }
                            });
                        }
                        match face {
                            Face::Shoot => cap.shoot(ui),
                            Face::Info => self.info(ui, cap.facts()),
                            Face::Link => self.link(ui),
                        }
                    })
            });
        egui::CentralPanel::no_frame().show(ui, |ui| match on || web {
            true => cap.picture(ui, rs),
            false => self.empty(ui),
        });
    }

    /// The header's second line: link, firmware and clock, or what the bus shows; its tooltip.
    fn line(&self) -> (String, String) {
        let i = &self.info;
        let auto = t(match self.set.auto {
            true => "auto-connect on",
            false => "auto-connect off",
        });
        let s = match (i.conn, &i.id, i.plug) {
            (Conn::On, Some(id), p) => {
                let via = t(if p == Some(Plug::App) { "USB" } else { "Wi-Fi" });
                let c = i
                    .skew
                    .map_or(t("clock set to this computer's").into(), |s| {
                        tr!("clock {skew}", skew = skew(s))
                    });
                let s = tr!(
                    "{via} · firmware {firmware} · {c}",
                    via,
                    firmware = id.firmware,
                    c
                );
                let tip = t(
                    "x5desk sets the camera's clock and time zone to this computer's on every connect (Sync \
                             time, in the camera's details, sets it again); the X5 doesn't report its clock back (fw \
                             v1.13.21)",
                );
                return (s, tip.into());
            }
            (Conn::Connecting, ..) => match i.since.map_or(0, |t| t.elapsed().as_secs()) {
                s @ 3.. => tr!("no answer for {s} s (gives up at 30 s)", s),
                _ => t("asking the camera…").into(),
            },
            (_, _, Some(Plug::App)) => tr!("on USB in app mode · {auto}", auto),
            (_, _, Some(Plug::Disk)) => t("on USB in U-disk mode").into(),
            (_, _, Some(Plug::Other)) => t("on USB in another mode").into(),
            _ => tr!("not on USB · {auto}", auto),
        };
        (s, status(i))
    }

    /// The header: the camera's name, state and line; battery, card, time left; Live preview | Webcam Mode, the
    /// camera's details, Disconnect (Cancel while connecting).
    fn head(&mut self, ui: &mut egui::Ui, cap: &mut Capture) {
        let (line, tip) = self.line();
        let i = &self.info;
        let (on, st) = (i.conn == Conn::On, &cap.st);
        let since = st.since.filter(|_| on && crate::capture::running(st.cap));
        let (state, c) = match i.conn {
            Conn::On => match since {
                Some(s) => (
                    tr!("Recording {t}", t = dur(s.elapsed().as_millis() as u64)),
                    RECORD,
                ),
                None => (t("Connected").into(), GREEN),
            },
            Conn::Connecting => (t("Connecting…").into(), SECOND),
            Conn::Off if i.plug == Some(Plug::App) => (t("Found on USB").into(), SECOND),
            Conn::Off => (t("Not connected").into(), QUIET),
        };
        if i.conn == Conn::Connecting || since.is_some() {
            ui.ctx().request_repaint_after(Duration::from_secs(1));
        }
        let model = (i.id.as_ref().filter(|_| on)).map_or("Insta360 X5", |x| &x.model);
        ui.horizontal_wrapped(|ui| {
            ui.spacing_mut().item_spacing = egui::vec2(8.0, 8.0);
            tile(ui, 36.0);
            ui.add_space(2.0);
            ui.vertical(|ui| {
                ui.spacing_mut().item_spacing.y = 1.0;
                ui.horizontal(|ui| {
                    ui.label(egui::RichText::new(model).font(semibold(15.0)).color(TEXT));
                    let (r, _) =
                        ui.allocate_exact_size(egui::vec2(7.0, 14.0), egui::Sense::hover());
                    ui.painter().circle_filled(r.center(), 3.5, c);
                    ui.add_space(-3.0);
                    ui.label(egui::RichText::new(state).font(medium(12.0)).color(c));
                });
                ui.label(egui::RichText::new(line).size(12.0).color(QUIET))
                    .on_hover_text(tip);
            });
            ui.add_space(6.0);
            if on {
                if let Some(b) = st.o.battery.as_ref().or(i.battery.as_ref()) {
                    let ((l, chg), lo) = (level(b), low(b));
                    let s = match chg {
                        true => tr!("{l} % · charging", l),
                        false => tr!("{l} %", l),
                    };
                    let tip = match lo {
                        true => "Charge the camera: it shuts down when the battery is empty",
                        false => "The camera's battery",
                    };
                    chip(
                        ui,
                        Lead::Battery(l, lo),
                        &s,
                        if lo { DANGER } else { TEXT },
                        tip,
                    );
                }
                if let Some(s) = st.o.storage.as_ref().or(i.storage.as_ref()) {
                    match s.card() {
                        pb::Card::Ok => {
                            let used = 1.0 - s.free as f32 / s.total.max(1) as f32;
                            let c = if s.free < 2_000_000_000 { DANGER } else { TEXT };
                            let f = tr!("{size} free", size = mb(s.free));
                            chip(
                                ui,
                                Lead::Bar(used),
                                &f,
                                c,
                                &tr!("SD card: {state}", state = storage(s)),
                            )
                        }
                        _ => chip(ui, Lead::No, &storage(s), DANGER, ""),
                    }
                }
                let photo = st.mode.as_deref().is_some_and(conf::photo);
                match (
                    photo,
                    st.o.photos_left,
                    st.o.video_left.max(st.po.time_left),
                ) {
                    (true, n, _) if n > 0 => {
                        chip(ui, Lead::No, &tr!("{n} photos left", n), TEXT, "")
                    }
                    (false, _, x) if x > 0 => {
                        let s = tr!(
                            "{t} h of video left",
                            t = format_args!("{}:{:02}", x / 3600, x / 60 % 60)
                        );
                        chip(ui, Lead::No, &s, TEXT, "At the current resolution")
                    }
                    _ => {}
                }
                if let Some(t) = st
                    .temp
                    .as_ref()
                    .filter(|t| t.level >= pb::Temp::High as i32)
                {
                    let s = tr!("Hot · {c} °C", c = t.celsius);
                    chip(
                        ui,
                        Lead::No,
                        &s,
                        DANGER,
                        "The camera is hot: it may stop recording",
                    )
                }
                if let Some((n, true)) = &self.note {
                    let n = tx(n);
                    let s: String = n.chars().take(40).collect();
                    chip(ui, Lead::No, &s, DANGER, &n)
                }
            }
            // at the right: on this row, or right-aligned on the next one when it doesn't fit
            let items = ["Live preview", "Webcam Mode"];
            let tips = [
                "The camera in app mode (USB): its preview, stitched here",
                "The camera in Webcam Mode (UVC): its own 360° equirect or flat picture",
            ];
            // Cancel here only over Webcam Mode: the not-connected state has its own
            let b = match i.conn {
                Conn::On => Some("Disconnect"),
                Conn::Connecting if cap.src == Src::Webcam => Some("Cancel"),
                _ => None,
            };
            let pw = pills_w(ui, &items, 13.0);
            let bw = b.map_or(0.0, |s| {
                ui.painter()
                    .layout_no_wrap(t(s).into(), medium(13.0), TEXT)
                    .size()
                    .x
                    + 36.0
            });
            let w = pw + bw + if on { 42.0 } else { 0.0 };
            if ui.available_size_before_wrap().x < w {
                ui.end_row();
            }
            ui.add_space((ui.available_size_before_wrap().x - w).max(0.0));
            let (r, _) = ui.allocate_exact_size(egui::vec2(pw, 34.0), egui::Sense::hover());
            if let Some(k) = pills(
                ui,
                r,
                "src",
                &items,
                Some(cap.src as usize),
                false,
                &tips,
                13.0,
            ) {
                cap.src = [Src::Preview, Src::Webcam][k];
            }
            if on {
                let tip = "This camera: its details, clock, Wi-Fi, SD card, connection";
                if viewer::ghost(ui, INFO, tip, self.face != Face::Shoot).clicked() {
                    self.face = match self.face {
                        Face::Shoot => Face::Info,
                        _ => Face::Shoot,
                    };
                }
            }
            if let Some(s) = b
                && btn(ui, None, s, false, false, None, true).clicked()
            {
                let _ = self.w.tx.send(Cmd::Disconnect);
            }
        });
    }

    /// Auto-connect's switch.
    fn auto(&mut self, ui: &mut egui::Ui) {
        let tip = "Connect as soon as the X5 shows up on USB in app mode";
        if viewer::row(ui, "Auto-connect", self.set.auto, tip) {
            self.set.auto = !self.set.auto;
            self.auto.store(self.set.auto, Relaxed);
            self.set.save();
            // a camera already plugged in gets no plug event
            if self.set.auto && self.info.conn == Conn::Off && self.info.plug == Some(Plug::App) {
                let _ = self.w.tx.send(Cmd::Connect { clock: true });
            }
        }
    }

    /// Not connected: what is happening, the last error, the next step, the ways to connect.
    fn empty(&mut self, ui: &mut egui::Ui) {
        let r = ui.available_rect_before_wrap();
        ui.painter().rect_filled(r, 0.0, VIDEO);
        let i = &self.info;
        let title = t(match (i.conn, i.plug) {
            (Conn::Connecting, _) => "Connecting to the X5…",
            (_, Some(Plug::App)) => "X5 found on USB",
            (_, Some(Plug::Disk)) => "Camera in U-disk mode",
            (_, Some(Plug::Other)) => "Camera in another USB mode",
            _ => "No camera connected",
        });
        let s = match (i.conn, i.plug) {
            (Conn::Off, Some(Plug::App)) => {
                t("The X5 is on USB in app mode: connect for its live preview, modes and settings.")
                    .into()
            }
            _ => status(i),
        };
        let err = self
            .note
            .clone()
            .filter(|n| n.1)
            .map(|n| (tx(&n.0).into_owned(), n.1));
        let act = match (i.conn, i.plug) {
            (Conn::Off, Some(Plug::App)) => Some(("Connect", true)),
            (Conn::Connecting, _) => Some(("Cancel", false)),
            _ => None,
        };
        let cw = (r.width() - 48.0).min(480.0);
        egui::ScrollArea::vertical()
            .auto_shrink(false)
            .show(ui, |ui| {
                ui.add_space(((r.height() - 400.0) / 2.0).max(24.0));
                ui.horizontal(|ui| {
                    ui.add_space((r.width() - cw) / 2.0);
                    ui.vertical(|ui| {
                        ui.set_width(cw);
                        ui.spacing_mut().item_spacing.y = 8.0;
                        tile(ui, 48.0);
                        ui.label(egui::RichText::new(title).font(semibold(20.0)).color(TEXT));
                        viewer::text(ui, &s, 13.0, SECOND);
                        if let Some((e, _)) = &err {
                            viewer::text(ui, e, 13.0, DANGER);
                        }
                        if let Some((a, main)) = act {
                            ui.add_space(4.0);
                            if btn(ui, None, a, main, false, None, true).clicked() {
                                let c = match main {
                                    true => Cmd::Connect { clock: true },
                                    false => Cmd::Disconnect,
                                };
                                let _ = self.w.tx.send(c);
                            }
                        }
                        ui.add_space(14.0);
                        caps(ui, "Ways to connect");
                        for (k, v) in [
                            (
                                "USB",
                                "Plug the X5 in and choose Android App on its USB menu: settings, capture and the live \
                                 preview. With Auto-connect on, x5desk connects by itself.",
                            ),
                            (
                                "Wi-Fi",
                                "A camera that joined your network (station mode) connects at its address: under \
                                 Bluetooth and Wi-Fi, at the side.",
                            ),
                            (
                                "Bluetooth",
                                "Wakes a camera in standby, pairs, reads its own network, and has it join yours.",
                            ),
                        ] {
                            ui.add_space(-4.0);
                            ui.label(egui::RichText::new(t(k)).font(semibold(13.0)).color(TEXT));
                            ui.add_space(-6.0);
                            viewer::text(ui, v, 12.0, SECOND);
                        }
                    });
                });
            });
    }

    /// The panel's connection face: USB with Auto-connect, then Bluetooth and Wi-Fi (`bt`).
    fn link(&mut self, ui: &mut egui::Ui) {
        let usb = self.info.plug == Some(Plug::App);
        viewer::section(ui, false, |ui| {
            caps(ui, "USB");
            let s = "Plug the X5 in and choose Android App on its USB menu.";
            viewer::text(ui, s, 12.0, SECOND);
            self.auto(ui);
        });
        let mut a = None;
        viewer::section(ui, true, |ui| {
            caps(ui, "Bluetooth and Wi-Fi");
            if let Some(b) = &mut self.bt {
                a = b.ui(ui, usb)
            }
        });
        match a {
            Some(bt::Act::Usb) => {
                self.show = true;
                if self.info.conn == Conn::Off && usb {
                    let _ = self.w.tx.send(Cmd::Connect { clock: true });
                }
            }
            Some(bt::Act::Wifi(ip)) => {
                let (id, clock) = (self.id.clone(), true);
                let _ = self.w.tx.send(Cmd::Wifi { ip, id, clock });
                self.show = true;
            }
            None => {}
        }
    }

    /// The panel's face of the camera's details: identity, battery, card, clock (Sync time), what the capture worker
    /// knows, the camera's Wi-Fi, Format, Auto-connect and the way to Bluetooth and Wi-Fi.
    fn info(&mut self, ui: &mut egui::Ui, facts: Vec<(&'static str, String, bool)>) {
        let i = self.info.clone();
        let Some(id) = i.id.as_ref().filter(|_| i.conn == Conn::On) else {
            return;
        };
        viewer::section(ui, false, |ui| {
            caps(ui, "This camera");
            ui.spacing_mut().item_spacing.y = 6.0;
            let unknown = || t("unknown").to_string();
            kv(ui, "Model", &id.model, TEXT);
            kv(ui, "Firmware", &id.firmware, TEXT);
            kv(ui, "Serial number", &id.serial, TEXT);
            kv(
                ui,
                "Battery",
                &i.battery.as_ref().map_or_else(unknown, battery),
                TEXT,
            );
            kv(
                ui,
                "Storage",
                &i.storage.as_ref().map_or_else(unknown, storage),
                TEXT,
            );
            // the X5 leaves the clock out of its answer (fw v1.13.21)
            let c = i.skew.map_or(t("not reported by the camera").into(), skew);
            kv(ui, "Clock", &c, TEXT);
            ui.add_space(4.0);
            if btn(ui, None, "Sync time…", false, false, None, true)
                .on_hover_text(t("Set the camera clock and time zone to this computer's"))
                .clicked()
            {
                self.ask = Some(Ask::Time);
            }
        });
        if !facts.is_empty() {
            viewer::section(ui, false, |ui| {
                caps(ui, "Capture");
                ui.spacing_mut().item_spacing.y = 6.0;
                for (k, v, w) in facts {
                    kv(ui, k, &v, if w { DANGER } else { TEXT });
                }
            });
        }
        viewer::section(ui, false, |ui| {
            caps(ui, "Camera Wi-Fi");
            ui.spacing_mut().item_spacing.y = 6.0;
            match &i.wifi {
                Some((ssid, pw)) => {
                    kv(ui, "Name", ssid, TEXT);
                    let p = match self.pw {
                        true => pw.clone(),
                        false => "•".repeat(pw.chars().count()),
                    };
                    kv(ui, "Password", &p, TEXT);
                    let s = if self.pw { "Hide" } else { "Show" };
                    if viewer::quiet(ui, None, s, self.pw).clicked() {
                        self.pw = !self.pw;
                    }
                }
                None => viewer::text(ui, "The camera did not report its Wi-Fi.", 12.0, QUIET),
            }
        });
        viewer::section(ui, false, |ui| {
            caps(ui, "SD card");
            if btn(ui, None, "Format SD card…", false, true, None, true).clicked() {
                self.typed.clear();
                self.ask = Some(Ask::Format);
            }
        });
        viewer::section(ui, true, |ui| {
            caps(ui, "Connection");
            self.auto(ui);
            if viewer::quiet(ui, Some(NEXT), "Bluetooth and Wi-Fi", false).clicked() {
                self.face = Face::Link;
            }
            if let Some((n, e)) = &self.note {
                viewer::text(ui, &tx(n), 12.0, if *e { DANGER } else { QUIET });
            }
        });
    }

    /// The downloads, in Activity's place until Activity's own stage lists them with the exports. Returns a downloaded
    /// file to open in the Library.
    pub fn queue(&mut self, ui: &mut egui::Ui) -> Option<PathBuf> {
        let n = (self.q.lock().unwrap().v.iter())
            .filter(|d| d.st != St::Done)
            .count();
        egui::Frame::new()
            .inner_margin(egui::Margin::symmetric(20, 14))
            .show(ui, |ui| {
                ui.spacing_mut().item_spacing.y = 2.0;
                ui.label(
                    egui::RichText::new(t("Downloads"))
                        .font(semibold(20.0))
                        .color(TEXT),
                );
                let s = match n {
                    0 => t("Nothing waiting · from the camera and cards").into(),
                    n => tr!("{n} waiting or running · from the camera and cards", n),
                };
                ui.label(egui::RichText::new(s).size(12.0).color(QUIET));
                ui.add_space(10.0);
                ui.spacing_mut().item_spacing.y = 6.0;
                self.downloads(ui)
            })
            .inner
    }

    fn downloads(&mut self, ui: &mut egui::Ui) -> Option<PathBuf> {
        let mut open = None;
        // wrapped: a row wider than the panel widens it for everything below, the bars ran off the window
        ui.horizontal_wrapped(|ui| {
            ui.label(t("Destination"));
            ui.monospace(self.set.dest.display().to_string());
            if ui.button(t("Change…")).clicked() {
                self.pick_dest();
            }
            if ui.button(t("Clear finished")).clicked() {
                let mut q = self.q.lock().unwrap();
                q.clear_done();
                q.save();
            }
        });
        ui.separator();
        let mut q = self.q.lock().unwrap();
        if q.v.is_empty() {
            ui.label(t(
                "Nothing queued. Select files of the camera or a card in the Library and press Download (Import for a card).",
            ));
            return None;
        }
        let (mut act, on, vols) = (None, self.info.conn == Conn::On, &self.info.disk);
        egui::ScrollArea::vertical()
            .auto_shrink(false)
            .show(ui, |ui| {
                // the bar comes last: only the last grid column gets the width that is left, so a narrow window clips nothing
                egui::Grid::new("dls")
                    .num_columns(3)
                    .striped(true)
                    .spacing([12.0, 6.0])
                    .show(ui, |ui| {
                        for (i, d) in q.v.iter().enumerate() {
                            ui.label(d.name());
                            let (n, t) = (d.prog.done.load(Relaxed), d.prog.total.load(Relaxed));
                            let f = if t > 0 { n as f32 / t as f32 } else { 0.0 };
                            let mut s = match d.st {
                                St::Running if t > 0 => tr!(
                                    "{done} of {total} · {rate} MB/s",
                                    done = mb(n),
                                    total = mb(t),
                                    rate = format_args!("{:.1}", d.rate / 1e6)
                                ),
                                St::Running => crate::l10n::t("starting…").into(),
                                // the worker's mount table, not a stat of every queued file each frame
                                St::Queued => match dl::local(&d.uri) {
                                    Some(p) if !vols.iter().any(|v| p.starts_with(&v.root)) => {
                                        crate::l10n::t("queued: waiting for the card").into()
                                    }
                                    None if !on => {
                                        crate::l10n::t("queued: waiting for the camera").into()
                                    }
                                    _ => crate::l10n::t("queued").into(),
                                },
                                St::Paused if t > 0 => {
                                    tr!("stopped at {done} of {total}", done = mb(n), total = mb(t))
                                }
                                St::Paused => crate::l10n::t("stopped").into(),
                                St::Done => crate::l10n::t("done").into(),
                                St::Failed => tr!("failed: {e}", e = tx(&d.err)),
                            };
                            if !d.err.is_empty() && d.st != St::Failed {
                                s = format!("{s} · {}", tx(&d.err))
                            }
                            ui.horizontal(|ui| {
                                match d.st {
                                    St::Running | St::Queued => {
                                        if ui.button(crate::l10n::t("Cancel")).clicked() {
                                            act = Some((i, 0))
                                        }
                                    }
                                    St::Paused | St::Failed => {
                                        if ui.button(crate::l10n::t("Resume")).clicked() {
                                            act = Some((i, 1))
                                        }
                                    }
                                    St::Done => {
                                        let v = matches!(
                                            album::name(&d.uri).rsplit('.').next(),
                                            Some("insv" | "lrv" | "mp4" | "jpg" | "insp")
                                        );
                                        if ui
                                            .add_enabled(
                                                v,
                                                egui::Button::new(crate::l10n::t("Open")),
                                            )
                                            .clicked()
                                        {
                                            open = Some(d.dst.clone())
                                        }
                                    }
                                }
                                if d.st != St::Running
                                    && ui.button(crate::l10n::t("Remove")).clicked()
                                {
                                    act = Some((i, 2))
                                }
                            });
                            let f = if d.st == St::Done { 1.0 } else { f };
                            ui.add(egui::ProgressBar::new(f).text(s));
                            ui.end_row();
                        }
                    });
            });
        if let Some((i, a)) = act {
            match a {
                0 => q.cancel(i),
                1 => q.resume(i),
                _ => q.remove(i),
            }
            q.save();
        }
        open
    }

    /// The confirmation of a camera change (the Library's too).
    pub fn dialog(&mut self, ctx: &egui::Context) {
        let Some(a) = &self.ask else { return };
        let mut go = None;
        let r = egui::Modal::new(egui::Id::unique("cam ask")).show(ctx, |ui| {
            ui.set_max_width(420.0);
            ui.heading(t(match a {
                Ask::Delete(..) => "Delete",
                Ask::Fav(..) => "Favorites",
                Ask::Format => "Format SD card",
                Ask::Time => "Sync time",
            }));
            let (ok, ready) = match a {
                Ask::Delete(u, n, not) => {
                    ui.label(trn!(
                        *n,
                        "Delete {n} item ({files} files) from the camera? This cannot be undone.",
                        "Delete {n} items ({files} files) from the camera? This cannot be undone.",
                        n,
                        files = u.len()
                    ));
                    if *not > 0 {
                        ui.colored_label(ui.visuals().warn_fg_color, tr!("{not} of them are not downloaded.", not));
                    }
                    ("Delete", true)
                }
                Ask::Fav(v) => {
                    let (on, n) = (v.first().is_some_and(|f| f.1), v.len());
                    ui.label(match on {
                        true => trn!(n, "Mark {n} item as favorite on the camera?", "Mark {n} items as favorite on the camera?", n),
                        false => trn!(n, "Unmark {n} item as favorite on the camera?", "Unmark {n} items as favorite on the camera?", n),
                    });
                    (if on { "Mark" } else { "Unmark" }, true)
                }
                Ask::Format => {
                    ui.label(t("Format the camera's SD card? Everything on it is erased, including files not downloaded."));
                    ui.label(t("Type FORMAT to confirm."));
                    ui.add(egui::TextEdit::singleline(&mut self.typed).desired_width(120.0));
                    ("Format", self.typed == "FORMAT")
                }
                Ask::Time => {
                    let (_, _, off, tz, s) = clock();
                    ui.label(tr!(
                        "Set the camera clock to this computer's: {s}, {tz} (UTC{off})?",
                        s,
                        tz,
                        off = format_args!("{:+03}:{:02}", off / 3600, off.abs() / 60 % 60)
                    ));
                    ("Set", true)
                }
            };
            ui.add_space(8.0);
            ui.horizontal(|ui| {
                if ui.add_enabled(ready, egui::Button::new(t(ok))).clicked() {
                    go = Some(true);
                }
                if ui.button(t("Cancel")).clicked() {
                    go = Some(false);
                }
            });
        });
        if r.should_close() && go.is_none() {
            go = Some(false);
        }
        if let Some(g) = go {
            let a = self.ask.take().unwrap();
            if g {
                let c = match a {
                    Ask::Delete(u, ..) => Cmd::Delete(u),
                    Ask::Fav(v) => Cmd::Fav(v),
                    Ask::Format => Cmd::Format,
                    Ask::Time => Cmd::Time,
                };
                let _ = self.w.tx.send(c);
            }
        }
    }
}

/// The design's icons (24 × 24 grid): the camera, back, onward, information.
const CAMERA: &str = "M8 3h8a2 2 0 0 1 2 2v14a2 2 0 0 1-2 2H8a2 2 0 0 1-2-2V5a2 2 0 0 1 2-2z \
                      M12 7.5a2.5 2.5 0 1 0 0 5a2.5 2.5 0 1 0 0-5z";
const BACK: &str = "M15 6l-6 6 6 6";
const NEXT: &str = "M9 6l6 6-6 6";
const INFO: &str = "M12 21a9 9 0 1 0 0-18a9 9 0 0 0 0 18z M12 11v5 M12 7.5v.5";

/// The camera's tile, `s` square.
fn tile(ui: &mut egui::Ui, s: f32) {
    let (r, _) = ui.allocate_exact_size(egui::vec2(s, s), egui::Sense::hover());
    let p = ui.painter();
    p.rect(r, s / 4.0, RAISED, (1.0, LINE), egui::StrokeKind::Inside);
    let i = egui::Rect::from_center_size(r.center(), egui::vec2(s / 2.0, s / 2.0));
    icon(p, i, CAMERA, 1.75, TEXT);
}

/// What leads a header chip: nothing, the battery at its level (low: the danger colour), a bar filled this far.
enum Lead {
    No,
    Battery(u32, bool),
    Bar(f32),
}

/// A chip of the header, 30 tall: its lead and `s` in `c`.
fn chip(ui: &mut egui::Ui, lead: Lead, s: &str, c: egui::Color32, tip: &str) {
    let (s, tip) = (t(s), t(tip));
    let g = (ui.painter()).layout_no_wrap(s.into(), egui::FontId::proportional(12.0), c);
    let lw = match lead {
        Lead::No => 0.0,
        Lead::Battery(..) => 22.0,
        Lead::Bar(_) => 56.0,
    };
    let size = egui::vec2(g.size().x + lw + 20.0, 30.0);
    let (r, res) = ui.allocate_exact_size(size, egui::Sense::hover());
    let p = ui.painter();
    p.rect(r, 8.0, SURFACE, (1.0, DIVIDER), egui::StrokeKind::Inside);
    let (x, y) = (r.left() + 10.0, r.center().y);
    match lead {
        Lead::No => {}
        Lead::Battery(l, lo) => {
            // the design's battery on its 24 grid, 16 points
            let o = egui::pos2(x, y - 8.0);
            let at = |a: f32, b: f32| o + egui::vec2(a, b) * (16.0 / 24.0);
            let body = egui::Rect::from_min_max(at(3.0, 7.0), at(19.0, 17.0));
            p.rect_stroke(body, 1.5, (1.2, SECOND), egui::StrokeKind::Middle);
            p.line_segment([at(21.0, 10.5), at(21.0, 13.5)], (1.2, SECOND));
            let f = l.min(100) as f32 / 100.0;
            let fill = egui::Rect::from_min_max(at(5.0, 9.0), at(5.0 + 12.0 * f, 15.0));
            p.rect_filled(fill, 0.5, if lo { DANGER } else { GREEN });
        }
        Lead::Bar(f) => {
            let rail = egui::Rect::from_min_size(egui::pos2(x, y - 2.0), egui::vec2(48.0, 4.0));
            p.rect_filled(rail, 2.0, LINE);
            let w = 48.0 * f.clamp(0.0, 1.0);
            p.rect_filled(
                egui::Rect::from_min_size(rail.min, egui::vec2(w, 4.0)),
                2.0,
                SECOND,
            );
        }
    }
    p.galley(egui::pos2(x + lw, y - g.size().y / 2.0), g, c);
    if !tip.is_empty() {
        res.on_hover_text(tip);
    }
}

/// A row of the camera's details: `k`, and `v` in `c` wrapped beside it.
fn kv(ui: &mut egui::Ui, k: &str, v: &str, c: egui::Color32) {
    ui.horizontal_top(|ui| {
        let (r, _) = ui.allocate_exact_size(egui::vec2(104.0, 16.0), egui::Sense::hover());
        let f = egui::FontId::proportional(12.0);
        ui.painter()
            .text(r.left_top(), egui::Align2::LEFT_TOP, t(k), f, QUIET);
        ui.add(egui::Label::new(egui::RichText::new(v).size(12.0).color(c)).wrap());
    });
}

#[cfg(test)]
mod tests;
