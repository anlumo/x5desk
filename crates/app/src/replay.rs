//! A simulated X5 for runs without the camera (tests, the `replay=` hook): link's simulated camera, so the real I/O
//! thread, framing, session and the app's workers all run. It answers what the app asks (identity, settings with the
//! live calibration and the media clock, capture status, params, `/CONF`) and, on START_PREVIEW, streams a recorded
//! live preview (`x5 live` output: `<p>.h264` with `<p>.timestamps.txt`, IMU in `<p>.30`) at its recorded timestamps in
//! real time, looping, on its own camera clock, in pairs as the X5 sends it over USB. Writes and capture commands are
//! logged and answered 200; a mode switch and a recording's or timelapse's start and stop are remembered, so the
//! settings, the capture state and its notification report them (the Camera screen's shots in those states), nothing
//! more. Its album is empty unless it is given one ([`Replay::card`], the `replay=`
//! hook's [`album`]): cam's fake card answers the album's requests and serves its files, the thumbnails are the sample
//! clips' trailer pictures.

use crate::camera::{Cmd, Connect};
use cam::sim::{self, Fake};
use link::{Camera, Plug, Sim, code, pb, stream};
use prost::Message;
use std::{
    ops::Range,
    path::Path,
    sync::{
        Arc, Mutex,
        atomic::{AtomicBool, Ordering::Relaxed},
        mpsc::Sender,
    },
    thread,
    time::{Duration, Instant},
};

/// A recorded preview: per video packet its camera ms and bytes in `es`; the IMU samples (56 bytes each).
pub struct Rec {
    pub aus: Vec<(u64, Range<usize>)>,
    pub es: Vec<u8>,
    pub imu: Vec<u8>,
}

impl Rec {
    /// `<p>.h264` and its `.timestamps.txt` ("ts bytes" per packet); `.30` if there.
    pub fn load(p: &Path) -> Result<Rec, String> {
        let r = |e: &str| {
            let f = p.with_extension(e);
            std::fs::read(&f).map_err(|x| format!("{}: {x}", f.display()))
        };
        let (es, ts) = (r("h264")?, r("timestamps.txt")?);
        let mut o = 0;
        let mut aus = vec![];
        for l in String::from_utf8_lossy(&ts).lines() {
            let mut w = l.split_whitespace().map(|x| x.parse::<u64>());
            let (Some(Ok(t)), Some(Ok(n))) = (w.next(), w.next()) else {
                return Err(format!("timestamps: bad line {l:?}"));
            };
            let n = n as usize;
            if o + n > es.len() {
                return Err("timestamps: more bytes than the stream".into());
            }
            aus.push((t, o..o + n));
            o += n;
        }
        let imu = r("30").unwrap_or_default();
        Ok(Rec { aus, es, imu })
    }

    /// Recorded ms from the first stamped packet to the last.
    fn span(&self) -> u64 {
        let t = self.aus.iter().map(|a| a.0).filter(|&t| t > 0);
        t.clone().max().unwrap_or(0) - t.min().unwrap_or(0)
    }
}

/// What the simulated camera serves.
pub struct Replay {
    pub rec: Rec,
    /// the v3 calibration (setting `calib_v3`) and the live window crop (side, offset) it was calibrated with
    pub cal: String,
    pub crop: (u32, [i32; 2]),
    pub conf: Option<Vec<u8>>,
    /// every request: code and body (tests)
    pub log: Mutex<Vec<(u16, Vec<u8>)>>,
    /// the battery level it reports, %
    pub battery: u32,
    /// the album: a fake card and the thumbnails (trailer NV12 records) its files show, by URI
    pub card: Option<(Fake, Vec<Vec<u8>>)>,
    /// answers nothing: a camera in app mode that never answers (the `chold` hook: the Camera screen connecting, then
    /// its error)
    pub mute: bool,
    /// the running session's control (the `cdrop=` and `dgap=` hooks')
    pub sim: Mutex<Option<Sim>>,
    /// its download rate, bytes/s and connection
    pub rate: u64,
}

/// The `replay=` hook's album: recordings over two days (each with its proxy), a photo, an AEB shot of three brackets
/// with their raws, two favourites; files of an X5's sizes, one zeroed buffer per kind. `VID_20260117_141148_00_635`
/// is the sample v635's name (a download folder with v635 under it has it downloaded).
pub fn album() -> Fake {
    let mut n: Vec<String> = [
        ("VID", "20260116_152935", "603"),
        ("VID", "20260116_154751", "605"),
        ("VID", "20260117_135131", "631"),
        ("VID", "20260117_141148", "635"),
    ]
    .iter()
    .flat_map(|(_, t, k)| {
        [
            format!("VID_{t}_00_{k}.insv"),
            format!("LRV_{t}_01_{k}.lrv"),
        ]
    })
    .collect();
    n.push("IMG_20260116_174103_00_620.jpg".into());
    for k in 640..643 {
        n.extend(["insp", "dng"].map(|e| format!("IMG_20260117_163412_00_{k}.{e}")));
    }
    let f = sim::card(&n.iter().map(String::as_str).collect::<Vec<_>>());
    {
        let mut c = f.lock().unwrap();
        let sized = |m: usize| std::sync::Arc::new(vec![0u8; m << 20]);
        let by = [
            ("insv", sized(900)),
            ("lrv", sized(60)),
            ("jpg", sized(12)),
            ("insp", sized(21)),
            ("dng", sized(78)),
        ];
        for u in c.uris.clone() {
            let b = by.iter().find(|b| u.ends_with(b.0)).unwrap();
            c.data.insert(u, b.1.clone());
        }
        let first = c.uris[9].clone();
        for (i, u) in c
            .uris
            .clone()
            .iter()
            .filter(|u| u.ends_with(".insp"))
            .enumerate()
        {
            let g = pb::metadata::Group {
                kind: 4,
                index: 2 * i as u32,
                identify: first.clone(),
            };
            c.groups.insert(u.clone(), g);
        }
        c.favs = vec![(c.uris[4].clone(), true), (first, true)];
    }
    f
}

/// The trailer thumbnails of the sample clips in `dir` that are there (`v606`, `v627`, `v635`).
pub fn pics(dir: &Path) -> Vec<Vec<u8>> {
    ["v606", "v627", "v635"]
        .iter()
        .filter_map(|v| {
            let t = media::insv::Trailer::open(dir.join(format!("{v}.insv"))).ok()?;
            let mut b = vec![];
            t.get(media::insv::THUMBNAIL, &mut b).ok()?.then_some(b)
        })
        .collect()
}

impl Replay {
    /// The recording `h264`, the calibration of `insv` (a file from the same camera: its v3 calibration string, which the
    /// X5 also reports as setting `calib_v3`, and its window crop), `/CONF` from `conf`.
    pub fn open(h264: &Path, insv: &Path, conf: Option<&Path>) -> Result<Replay, String> {
        let t = media::insv::Trailer::open(insv).map_err(|e| format!("{}: {e}", insv.display()))?;
        let mut b = vec![];
        t.get(media::insv::METADATA, &mut b)
            .map_err(|e| e.to_string())?;
        let x = pb::Metadata::decode(&b[..]).map_err(|e| e.to_string())?;
        Ok(Replay {
            rec: Rec::load(h264)?,
            cal: x.calib_v3,
            crop: (
                t.meta.crop as u32,
                [t.meta.shift[0] as i32, t.meta.shift[1] as i32],
            ),
            conf: conf
                .map(|c| std::fs::read(c).map_err(|e| format!("{}: {e}", c.display())))
                .transpose()?,
            log: Mutex::new(vec![]),
            battery: 80,
            card: None,
            mute: false,
            sim: Mutex::new(None),
            rate: 50_000_000,
        })
    }
}

/// The `cdrop=` hook: `after` its first session began the camera stalls ([`Sim::stall`]), `off` later it leaves the bus
/// ([`Sim::unplug`]) and 3 s after that it is back as a disk (`070a:4027`), as an X5 that left app mode did; the
/// camera worker hears of the bus on `bus` as from its hotplug watch. Each step is said on stderr.
pub fn cdrop(r: Arc<Replay>, after: Duration, off: Duration, bus: Sender<Cmd>) {
    thread::spawn(move || {
        let t0 = Instant::now();
        let s = loop {
            if let Some(s) = r.sim.lock().unwrap().clone() {
                break s;
            }
            if t0.elapsed() > Duration::from_secs(120) {
                return eprintln!("x5desk: cdrop: no session in 120 s");
            }
            thread::sleep(Duration::from_millis(20));
        };
        thread::sleep(after);
        eprintln!("x5desk: cdrop: the camera stalls");
        s.stall();
        thread::sleep(off);
        eprintln!("x5desk: cdrop: the camera leaves the bus");
        s.unplug();
        let _ = bus.send(Cmd::Plug(Plug::None));
        thread::sleep(Duration::from_secs(3));
        eprintln!("x5desk: cdrop: the camera is back as a disk");
        let _ = bus.send(Cmd::Plug(Plug::Disk));
    });
}

/// The simulated camera's clock: ms since it booted 278 s before the session (a real one's clock is its uptime).
fn clock(e: Instant) -> u64 {
    278_000 + e.elapsed().as_millis() as u64
}

/// Streams the recording until `stop`, each packet stamped on the camera clock and sent at the recorded time of the
/// odd one of its pair: the X5 holds every other frame back for the next (half its packet intervals under 17 ms,
/// measured 2026-10-25). The IMU in packets of 40 samples, each sent once its last sample is due. The packets stamped
/// 0 that lead a recording (right after a boot, its first IDR among them) go out at once and stamped 0 in the first
/// round, and a frame apart before the round's first stamped packet in the later ones: every round starts on that IDR.
fn stream(r: Arc<Replay>, s: Sim, e: Instant, stop: Arc<AtomicBool>) {
    let rec = &r.rec;
    let (c0, t0) = (clock(e), Instant::now());
    let first = rec.aus.iter().map(|a| a.0).find(|&t| t > 0).unwrap_or(0);
    let z = rec.aus.iter().take_while(|a| a.0 == 0).count();
    // the recorded time of packet j, a leading one stamped 0 counted a frame apart before the first stamped one
    let rt = |j: usize| match rec.aus[j].0 {
        0 => first.saturating_sub(33 * z.saturating_sub(j) as u64),
        t => t,
    };
    let lap = rec.span() + 33 * (z as u64 + 1);
    let imu = rec.imu.as_chunks::<{ 56 * 40 }>().0;
    let its = |c: &[u8]| i64::from_le_bytes(c[c.len() - 56..][..8].try_into().unwrap()) as u64;
    let note = pb::LiveNote {
        width: 2656,
        height: 1328,
        fps: 30,
        crop: Some(pb::Crop {
            src_w: 5376,
            src_h: 5376,
            dst_w: r.crop.0,
            dst_h: r.crop.0,
            x: r.crop.1[0],
            y: r.crop.1[1],
        }),
    };
    s.note(8234, &note.encode_to_vec());
    for k in 0u64.. {
        let (mut gi, sh) = (0, k * lap);
        // ms after t0 of packet j (lap ≥ 33 (z + 1) keeps it from going negative); None: at once, stamped 0
        let at = |j: usize| {
            (rec.aus.get(j))
                .filter(|a| k > 0 || a.0 > 0)
                .map(|_| rt(j) + sh - first)
        };
        for (j, (_, b)) in rec.aus.iter().enumerate() {
            let rel = at(j);
            let send = rel.map_or(0, |r| at(j | 1).map_or(r, |o| o.max(r)));
            if let Some(d) =
                (t0 + Duration::from_millis(send)).checked_duration_since(Instant::now())
            {
                thread::sleep(d);
            }
            if stop.load(Relaxed) {
                return;
            }
            // the IMU due by this frame, its stamps moved onto the camera clock as the frame's
            while gi < imu.len() && its(&imu[gi]) <= rel.map_or(first, |_| rt(j)) {
                let mut b = imu[gi];
                for c in b.as_chunks_mut::<56>().0 {
                    let x = i64::from_le_bytes(c[..8].try_into().unwrap()) as u64;
                    c[..8].copy_from_slice(
                        &((x + c0 + sh).saturating_sub(first) as i64).to_le_bytes(),
                    );
                }
                s.frame(stream::GYRO, 0, &b);
                gi += 1;
            }
            let ts = rel.map_or(0, |r| c0 + r);
            s.frame(stream::VIDEO, ts, &rec.es[b.clone()]);
        }
    }
}

/// Answers like the X5 for what the app sends.
fn handler(
    r: Arc<Replay>,
    sim: Arc<Mutex<Option<Sim>>>,
) -> impl FnMut(u16, &[u8]) -> (u16, Vec<u8>) + Send + 'static {
    let (e, mut live) = (Instant::now(), None::<Arc<AtomicBool>>);
    // the sub-modes a switch set (video, photo: VIDEO_NONE in a photo mode) and the capture a start began
    let (mut sub, mut cap) = (
        (pb::VideoMode::VideoNormal as i32, 0),
        None::<(i32, Instant)>,
    );
    let mut album = r.card.as_ref().map(|c| sim::handler(c.0.clone()));
    move |c, b| {
        r.log.lock().unwrap().push((c, b.to_vec()));
        if r.mute {
            return (0, vec![]);
        }
        let ok = |m: &dyn Fn() -> Vec<u8>| (200, m());
        use code::*;
        let files = [
            LIST_FILES,
            LIST_ENTRIES,
            READ_FAVORITES,
            DELETE_FILES,
            SET_FAVORITES,
        ];
        if let Some(h) = album.as_mut().filter(|_| files.contains(&c)) {
            return h(c, b);
        }
        match c {
            code::READ_SETTINGS => ok(&|| {
                let o = pb::Settings {
                    model: "Insta360 X5".into(),
                    serial: "SIM0001".into(),
                    firmware: "v1.13.21".into(),
                    battery: Some(pb::Battery {
                        level: r.battery,
                        ..Default::default()
                    }),
                    storage: Some(pb::Storage {
                        free: 400_000_000_000,
                        total: 512_000_000_000,
                        ..Default::default()
                    }),
                    calib_v3: r.cal.clone(),
                    media_clock: clock(e) as i64,
                    video_mode: sub.0,
                    photo_mode: sub.1,
                    lens: pb::Lens::Both as i32,
                    stitching: true,
                    video_left: 7200,
                    temp: 41,
                    ..Default::default()
                };
                pb::ReadSettingsReply {
                    keys: vec![],
                    settings: Some(o),
                }
                .encode_to_vec()
            }),
            code::READ_PARAMS => ok(&|| {
                let x = pb::params::Exposure {
                    program: pb::params::exposure::Program::FullAuto as i32,
                    ..Default::default()
                };
                let o = pb::Params {
                    // RESOLUTION_2880_2880_30: 5.7K30, numbered by the lens
                    resolution: 10,
                    video_exposure: Some(x),
                    photo_exposure: Some(x),
                    time_left: 7200,
                    ..Default::default()
                };
                pb::ReadParamsReply { params: Some(o) }.encode_to_vec()
            }),
            code::LOCATE_FILE if r.conf.is_some() => ok(&|| {
                pb::LocateFileReply {
                    uri: "/CONF".into(),
                    version: 71,
                }
                .encode_to_vec()
            }),
            code::LOCATE_FILE => (500, vec![]),
            code::LIST_FILES => ok(&|| pb::ListFilesReply::default().encode_to_vec()),
            // a sample's picture per file
            code::READ_EXTRA if r.card.as_ref().is_some_and(|c| !c.1.is_empty()) => {
                let p = &r.card.as_ref().unwrap().1;
                let u = pb::ReadExtra::decode(b).map(|q| q.uri).unwrap_or_default();
                let h = u
                    .bytes()
                    .fold(7usize, |a, x| a.wrapping_mul(31) ^ x as usize);
                (200, p[h % p.len()].clone())
            }
            code::WRITE_SETTINGS => {
                let q = pb::WriteSettings::decode(b).unwrap_or_default();
                let (has, v) = (
                    |t: pb::Setting| q.keys.contains(&(t as i32)),
                    q.settings.unwrap_or_default(),
                );
                if has(pb::Setting::PhotoMode) {
                    sub = (pb::VideoMode::VideoNone as i32, v.photo_mode)
                }
                if has(pb::Setting::VideoMode) {
                    sub.0 = v.video_mode
                }
                (200, vec![])
            }
            code::CAPTURE_STATUS => ok(&|| {
                let s = cap.map(|(state, t)| pb::CaptureStatus {
                    state,
                    elapsed: t.elapsed().as_secs() as u32,
                });
                pb::CaptureStatusReply { status: s }.encode_to_vec()
            }),
            code::START_RECORDING | code::START_LAPSE | code::STOP_RECORDING | code::STOP_LAPSE => {
                use pb::CaptureState as C;
                cap = match c {
                    code::START_RECORDING => Some((C::Recording as i32, Instant::now())),
                    code::START_LAPSE => Some((C::TimelapseRecording as i32, Instant::now())),
                    _ => None,
                };
                let n = pb::CaptureNote {
                    state: cap.map_or(0, |x| x.0),
                    elapsed: 0,
                };
                if let Some(s) = sim.lock().unwrap().as_ref() {
                    s.note(8208, &n.encode_to_vec())
                }
                (200, vec![])
            }
            code::START_PREVIEW => {
                if let Some(s) = sim.lock().unwrap().clone()
                    && live.is_none()
                {
                    let stop = Arc::new(AtomicBool::new(false));
                    let (r, st) = (r.clone(), stop.clone());
                    thread::Builder::new()
                        .name("replay".into())
                        .spawn(move || stream(r, s, e, st))
                        .expect("replay thread");
                    live = Some(stop);
                }
                (200, vec![])
            }
            code::STOP_PREVIEW => {
                if let Some(s) = live.take() {
                    s.store(true, Relaxed);
                }
                (200, vec![])
            }
            _ => (200, vec![]),
        }
    }
}

/// The `dgap=` hook: every `every` the running session's file server pauses for `d` ([`Sim::pause`]).
pub fn dgap(r: Arc<Replay>, every: Duration, d: Duration) {
    thread::spawn(move || {
        loop {
            thread::sleep(every);
            if let Some(s) = r.sim.lock().unwrap().as_ref() {
                s.pause(d)
            }
        }
    });
}

/// The camera worker's connection to the simulated camera.
pub fn connect(r: Arc<Replay>) -> Connect {
    Box::new(move || {
        let s = Arc::new(Mutex::new(None));
        let rr = r.clone();
        let files = move |u: &str| match u {
            "/CONF" => rr.conf.clone().map(Arc::new),
            _ => rr.card.as_ref()?.0.lock().unwrap().data.get(u).cloned(),
        };
        match Camera::sim(handler(r.clone(), s.clone()), files, r.rate) {
            Ok((c, ev, sim)) => {
                *r.sim.lock().unwrap() = Some(sim.clone());
                *s.lock().unwrap() = Some(sim);
                Ok((c, ev)).into()
            }
            Err(e) => Err(e).into(),
        }
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A recording that starts with packets stamped 0 (after a boot: its first IDR and the frames after it) loops onto
    /// that IDR: every round sends every packet in order, the first round those stamped 0 at once and stamped 0, the
    /// later rounds a frame apart before the round's first stamped packet, the stamps rising.
    #[test]
    fn rounds() {
        let ts = [0, 0, 0, 1000, 1033, 1066];
        let rec = Rec {
            aus: (ts.iter().enumerate())
                .map(|(j, &t)| (t, j..j + 1))
                .collect(),
            es: (0..ts.len() as u8).collect(),
            imu: vec![],
        };
        let r = Replay {
            rec,
            cal: String::new(),
            crop: (0, [0; 2]),
            conf: None,
            log: Mutex::new(vec![]),
            battery: 80,
            card: None,
            mute: false,
            sim: Mutex::new(None),
            rate: 50_000_000,
        };
        let (c, ev) = connect(Arc::new(r))().wait().unwrap();
        c.live_start().wait().unwrap();
        let mut got = vec![];
        while got.len() < 3 * ts.len() {
            match ev.recv_timeout(Duration::from_secs(5)) {
                Ok(link::Event::Frame(f)) if f.kind == stream::VIDEO => got.push((f.data[0], f.ts)),
                Ok(_) => {}
                Err(e) => panic!("{e}: {got:?}"),
            }
        }
        let ids: Vec<u8> = got.iter().map(|g| g.0).collect();
        assert_eq!(ids, [[0, 1, 2, 3, 4, 5]; 3].concat(), "{got:?}");
        assert!(got[..3].iter().all(|g| g.1 == 0), "{got:?}");
        assert!(got[3..].windows(2).all(|w| w[1].1 > w[0].1), "{got:?}");
    }

    /// A mode switch and a timelapse's start and stop are remembered: the settings report the mode, the capture status
    /// the timelapse (and its notification goes out), then idle again.
    #[test]
    fn modes_and_capture() {
        let r = Replay {
            rec: Rec {
                aus: vec![],
                es: vec![],
                imu: vec![],
            },
            cal: String::new(),
            crop: (0, [0; 2]),
            conf: None,
            log: Mutex::new(vec![]),
            battery: 80,
            card: None,
            mute: false,
            sim: Mutex::new(None),
            rate: 50_000_000,
        };
        let (c, ev) = connect(Arc::new(r))().wait().unwrap();
        use pb::{CaptureState as C, Setting::*};
        let mode =
            |c: &Camera| crate::conf::current(&c.settings(&[PhotoMode, VideoMode]).wait().unwrap());
        assert_eq!(mode(&c).as_deref(), Some("VIDEO_NORMAL"));
        c.set_mode(link::Mode::Photo(pb::PhotoMode::PhotoSingle))
            .wait()
            .unwrap();
        assert_eq!(mode(&c).as_deref(), Some("PHOTO_SINGLE"));
        c.set_mode(link::Mode::Video(pb::VideoMode::VideoTimelapse))
            .wait()
            .unwrap();
        assert_eq!(mode(&c).as_deref(), Some("VIDEO_TIMELAPSE"));
        let st = |c: &Camera| c.capture_status().wait().unwrap().state;
        assert_eq!(st(&c), C::Idle as i32);
        c.start_timelapse(pb::LapseMode::Video).wait().unwrap();
        assert_eq!(st(&c), C::TimelapseRecording as i32);
        let n = (0..50).find_map(|_| match ev.recv_timeout(Duration::from_secs(5)) {
            Ok(link::Event::Note(link::Note::Capture(x))) => Some(x.state),
            _ => None,
        });
        assert_eq!(n, Some(C::TimelapseRecording as i32));
        c.stop_timelapse(pb::LapseMode::Video).wait().unwrap();
        assert_eq!(st(&c), C::Idle as i32);
    }
}
