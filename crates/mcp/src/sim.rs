//! `--sim`: the host on cam's simulated X5 (`cam::sim`: link's simulated camera on a fake card, its real session,
//! framing and tunnel) instead of USB, and a fake mounted card, all under a temp dir of its own (agent folder, card,
//! log, the kept queue and jobs) that goes when the host does; tests across hosts give a dir that stays. Nothing of the
//! user's config, cache, videos or USB is touched. The scrub tests look for two secrets in everything a client receives
//! and in the log: [`MARKER`], which the host knows from its start (they pass it in arguments before a connect), and
//! the camera's access-point password [`AP`], which it learns only from the camera, as a real host does.
//!
//! Processes on one dir share one camera as on USB: a session takes an `flock` on `<dir>/usb.lock` ([`LOCK`]) and
//! holds it while it lives (the sessions of one [`Sim`] share it); a connect while another holds it is refused as a
//! claim another process holds is ("in use": `link::Error::in_use`). Each session opened, each refusal and each clock
//! the camera is given is a line in `<dir>/camera.log` ([`CAMLOG`]: `<pid> connected`, `<pid> in use`, `<pid> clock`),
//! which process tests read. The fake card's album, and what sessions change on it (captures, deletes, favourites),
//! is each process's own, in memory: processes on one dir list the same names, not one album.

use cam::{
    camera::Connect,
    sim::{self, Fake},
};
use link::Camera;
use std::{
    fs::{File, OpenOptions, TryLockError},
    io::{self, Write},
    path::{Path, PathBuf},
    sync::{
        Arc, Mutex, Weak,
        atomic::{AtomicBool, AtomicU32, Ordering::Relaxed},
    },
};

/// A secret a `--sim` host knows from its start (as if learnt): it must never reach a client or the log.
pub const MARKER: &str = "x5sim-AP-pw-4f7c1e9a";

/// The simulated camera's access-point password: a secret the host learns only from the camera's options, which must
/// never reach a client or the log either.
pub const AP: &str = "x5sim-camera-only-pw-b2d9e5a7";

/// The Wi-Fi client id under `--sim` (a secret as the real one is).
pub const ID: &str = "00000000-0000-4000-8000-00000000c11d";

/// The lock a session of the simulated camera holds in its dir, as a USB claim: another process's connect is refused.
pub const LOCK: &str = "usb.lock";

/// What the simulated camera did, a line each, in its dir (module doc).
pub const CAMLOG: &str = "camera.log";

/// What a connect gets while another process holds the simulated camera (or [`Sim::held`] says so): nusb's text for
/// macOS's refused claim, as an error that reads as one (`link::Error::in_use`).
pub fn in_use() -> link::Error {
    link::Error::Io(io::Error::new(
        io::ErrorKind::ResourceBusy,
        "could not open interface for exclusive access (0xe00002c5)",
    ))
}

/// The fake card's files, under `DCIM/Camera01`.
pub const CARD: [&str; 3] = [
    "VID_20260201_101010_00_700.insv",
    "LRV_20260201_101010_01_700.lrv",
    "IMG_20260201_111111_00_701.jpg",
];

/// How the simulated camera serves its files.
#[derive(Clone, Debug)]
pub struct Opts {
    /// bytes/s per tunnel connection (a download uses 4)
    pub rate: u64,
    /// bytes of each video and proxy file
    pub size: usize,
    /// the dir to use instead of a temp dir of its own: kept as it is, at the start and at the end, so a later host
    /// finds the agent folder, the queue and the jobs there (tests across hosts)
    pub dir: Option<PathBuf>,
}

impl Default for Opts {
    fn default() -> Opts {
        Opts {
            rate: 8_000_000,
            size: 1_000_000,
            dir: None,
        }
    }
}

/// The simulated camera and the temp dirs of a `--sim` host.
pub struct Sim {
    /// cam's fake card behind the simulated camera: its files, bytes, requests
    pub fake: Fake,
    /// bytes/s per tunnel connection
    pub rate: u64,
    /// the temp dir everything below is in
    pub dir: PathBuf,
    /// the fake card's mount point (a `DCIM` inside)
    pub card: PathBuf,
    /// the agent folder
    pub agent: PathBuf,
    /// the call log
    pub log: PathBuf,
    /// another process holds the camera's USB interface: a connect fails as nusb's does on macOS ([`in_use`]), also
    /// without `usb.lock`
    pub held: Arc<AtomicBool>,
    /// the dir is the caller's ([`Opts::dir`]): it stays
    keep: bool,
    /// `usb.lock` while a session of this one holds it
    lock: Arc<Mutex<Weak<File>>>,
}

/// Bytes of a file that tell files and offsets apart.
pub fn bytes(name: &str, n: usize) -> Vec<u8> {
    let s = name
        .bytes()
        .fold(7u32, |a, b| a.wrapping_mul(31).wrapping_add(b as u32));
    (0..n as u32)
        .map(|i| (i.wrapping_mul(2_654_435_761).wrapping_add(s) >> 13) as u8)
        .collect()
}

impl Sim {
    /// Makes the temp dirs, the fake card and the simulated camera's files.
    pub fn new(o: &Opts) -> std::io::Result<Sim> {
        static N: AtomicU32 = AtomicU32::new(0);
        let dir = o.dir.clone().unwrap_or_else(|| {
            std::env::temp_dir().join(format!(
                "x5desk-mcp-sim-{}-{}",
                std::process::id(),
                N.fetch_add(1, Relaxed)
            ))
        });
        if o.dir.is_none() {
            let _ = std::fs::remove_dir_all(&dir);
        }
        let (card, agent) = (dir.join("card"), dir.join("agent"));
        let dcim = card.join("DCIM").join("Camera01");
        std::fs::create_dir_all(&dcim)?;
        for n in CARD {
            std::fs::write(dcim.join(n), bytes(n, 50_000))?;
        }
        let fake = sim::card(&sim::NAMES);
        {
            let mut c = fake.lock().unwrap();
            c.ap = Some(("X5 SIM001.OSC".into(), AP.into()));
            sim::capture(&mut c);
            for u in c.uris.clone() {
                let n = cam::album::name(&u);
                let k = match n.rsplit_once('.').map(|e| e.1) {
                    Some("insv" | "lrv") => o.size,
                    _ => 60_000,
                };
                c.data.insert(u.clone(), Arc::new(bytes(n, k)));
            }
        }
        Ok(Sim {
            fake,
            rate: o.rate,
            log: dir.join("mcp.log"),
            dir,
            card,
            agent,
            held: Arc::default(),
            keep: o.dir.is_some(),
            lock: Arc::default(),
        })
    }

    /// The worker's connections: to the fake card at the rate, each session holding `usb.lock` (module doc).
    pub fn connect(&self) -> Connect {
        let (f, rate, held) = (self.fake.clone(), self.rate, self.held.clone());
        let (dir, lock) = (self.dir.clone(), self.lock.clone());
        Box::new(move || {
            let claim = match held.load(Relaxed) {
                true => Err(in_use()),
                false => claim(&dir, &lock),
            };
            let claim = match claim {
                Ok(l) => l,
                Err(e) => {
                    said(&dir, "in use");
                    return Err(e).into();
                }
            };
            let ff = f.clone();
            let files = move |u: &str| {
                let mut c = ff.lock().unwrap();
                *c.opens.entry(u.into()).or_default() += 1;
                c.data.get(u).cloned()
            };
            // the claim goes with the session's I/O thread, which owns the handler; each clock the camera is given said
            let (mut h, f2, d2) = (sim::handler(f.clone()), f.clone(), dir.clone());
            let req = move |code: u16, b: &[u8]| {
                let _ = &claim;
                let clk = f2.lock().unwrap().clk;
                let r = h(code, b);
                if code == link::code::WRITE_SETTINGS && f2.lock().unwrap().clk != clk {
                    said(&d2, "clock")
                }
                r
            };
            // the session's control kept: capture's notifications go through it
            Camera::sim(req, files, rate)
                .map(|(c, ev, s)| {
                    f.lock().unwrap().link = Some(s);
                    said(&dir, "connected");
                    (c, ev)
                })
                .into()
        })
    }
}

/// `<dir>/usb.lock` for a session: the one a session of this [`Sim`] holds, else taken now; refused ([`in_use`]) while
/// another process (or another `Sim` on the dir) holds it.
fn claim(dir: &Path, held: &Mutex<Weak<File>>) -> link::Result<Arc<File>> {
    let mut g = held.lock().unwrap();
    if let Some(f) = g.upgrade() {
        return Ok(f);
    }
    let f = OpenOptions::new()
        .read(true)
        .write(true)
        .create(true)
        .truncate(false)
        .open(dir.join(LOCK))?;
    match f.try_lock() {
        Ok(()) => {
            let f = Arc::new(f);
            *g = Arc::downgrade(&f);
            Ok(f)
        }
        Err(TryLockError::WouldBlock) => Err(in_use()),
        Err(TryLockError::Error(e)) => Err(e.into()),
    }
}

/// A line of [`CAMLOG`]: this process's id and `what`.
fn said(dir: &Path, what: &str) {
    let f = OpenOptions::new()
        .create(true)
        .append(true)
        .open(dir.join(CAMLOG));
    if let Ok(mut f) = f {
        let _ = writeln!(f, "{} {what}", std::process::id());
    }
}

impl Drop for Sim {
    fn drop(&mut self) {
        if !self.keep {
            let _ = std::fs::remove_dir_all(&self.dir);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::{Duration, Instant};

    /// The lines of `<dir>/camera.log` naming this process.
    fn said(d: &Path) -> Vec<String> {
        let me = format!("{} ", std::process::id());
        (std::fs::read_to_string(d.join(CAMLOG))
            .unwrap_or_default()
            .lines())
        .filter_map(|l| l.strip_prefix(&me).map(String::from))
        .collect()
    }

    /// Two simulated cameras on one dir are one camera: while a session of the first lives, the second's connect is
    /// refused as a claim another process holds (in use), and goes through once that session closed; the first's own
    /// sessions follow each other at once; each session, refusal and clock is a line of `camera.log`.
    #[test]
    fn usb_lock() {
        let d = std::env::temp_dir().join(format!("x5desk-mcp-usblock-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        let o = Opts {
            dir: Some(d.clone()),
            ..Default::default()
        };
        let (a, b) = (Sim::new(&o).unwrap(), Sim::new(&o).unwrap());
        let (mut ca, mut cb) = (a.connect(), b.connect());
        let (c, _ev) = ca().wait().unwrap();
        let e = cb().wait().err().expect("refused while the first holds it");
        assert!(e.in_use(), "{e}");
        assert!(e.to_string().contains("exclusive access"), "{e}");
        c.close().wait().unwrap();
        drop((c, _ev));
        // the session's I/O thread lets go of the claim as it ends
        let end = Instant::now() + Duration::from_secs(5);
        let (c, ev) = loop {
            match cb().wait() {
                Ok(x) => break x,
                Err(e) if e.in_use() && Instant::now() < end => {
                    std::thread::sleep(Duration::from_millis(20))
                }
                Err(e) => panic!("{e}"),
            }
        };
        // the second's sessions follow each other at once, and the first is refused meanwhile
        let (c2, ev2) = cb().wait().expect("a session of the same camera");
        assert!(ca().wait().err().is_some_and(|e| e.in_use()));
        drop((c, ev, c2, ev2));
        let s = said(&d);
        assert!(s.iter().filter(|l| *l == "connected").count() >= 3, "{s:?}");
        assert!(s.iter().filter(|l| *l == "in use").count() >= 2, "{s:?}");
        drop((a, b));
        let _ = std::fs::remove_dir_all(&d);
    }
}
