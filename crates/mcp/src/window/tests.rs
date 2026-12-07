//! The takeover in process: temp sockets under the temp dir (flock conflicts between separate opens hold in one
//! process too), simulated cameras, mcp's fake render backend for busy renders. Headless hosts as `x5desk mcp` runs
//! them: a front over `Elect`, or a host with its accept loop whose end after a yield comes as its front's would; the
//! window a test-owned camera worker and capture worker on a simulated X5 of its own.

use super::*;
use crate::{
    Tiers,
    config::Source,
    endpoint::Role,
    front::{Elect, Front},
    host::{ACT, CLOSING, LEASE, LEASED, LENT, RETRY, SHUTTING, TOOK, YIELDING},
    render::{Backend, GpuSt, Render},
    server::render::tests::{F, REC, fake, info},
    sim,
};
use cam::{
    album::Cache,
    camera::{Taps, Worker},
    capture, dl,
};
use link::{code, pb};
use prost::Message;
use rmcp::{
    RoleClient, ServerHandler, ServiceExt, model::CallToolRequestParams, service::RunningService,
};
use serde_json::{Value, json};
use std::{
    path::Path,
    sync::atomic::{AtomicUsize, Ordering::SeqCst},
};
use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};

pub(crate) type Cli = RunningService<RoleClient, ()>;

/// A test's dir under the temp dir (named short: its socket fits `sun_path`), with a recording to export; gone when
/// it drops.
pub(crate) struct Dir(pub(crate) PathBuf);

impl Dir {
    pub(crate) fn new(name: &str) -> Dir {
        let d = std::env::temp_dir().join(format!("x5t-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).unwrap();
        std::fs::write(d.join(REC), b"x").unwrap();
        assert!(
            d.join("s").as_os_str().len() < endpoint::SUN,
            "{}",
            d.display()
        );
        Dir(d)
    }

    pub(crate) fn sock(&self) -> PathBuf {
        self.0.join("s")
    }

    /// The hosts' dir: agent folder, log and kept files, a headless host's simulated camera's too.
    pub(crate) fn state(&self) -> PathBuf {
        self.0.join("h")
    }

    pub(crate) fn log(&self) -> String {
        std::fs::read_to_string(self.state().join("mcp.log")).unwrap_or_default()
    }
}

impl Drop for Dir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn tiers() -> Option<Source> {
    Some(Source::Fixed(Tiers::parse("read,local,camera").unwrap()))
}

/// A headless host's options: its simulated camera and files in the state dir, the dir's recording readable, fake `f`
/// as its GPU.
fn opts(d: &Dir, f: Option<&Arc<F>>) -> Opts {
    Opts {
        sim: Some(sim::Opts {
            dir: Some(d.state()),
            ..Default::default()
        }),
        tiers: tiers(),
        allow: vec![d.0.clone()],
        backend: Backend {
            render: f.map(|f| f.clone() as Arc<dyn Render>),
        },
        ..Default::default()
    }
}

/// The window's host's options: its files in the state dir (the headless host's: one `mcp-downloads.lock`).
pub(crate) fn wopts(d: &Dir) -> Opts {
    Opts {
        dir: Some(d.state()),
        tiers: tiers(),
        ..Default::default()
    }
}

/// A headless host on the endpoint (as `Elect` hosts) with its accept loop; once it closes (a yield), shut down as its
/// front does.
async fn headless(d: &Dir, f: Option<&Arc<F>>) -> Arc<Host> {
    host_at(d, opts(d, f), true).await
}

/// A headless host with options `o` on the endpoint with its accept loop; `shut`: shut down once it closes.
async fn host_at(d: &Dir, o: Opts, shut: bool) -> Arc<Host> {
    let Role::Host(l) = endpoint::elect(&d.sock()).await.unwrap() else {
        panic!("it hosts")
    };
    let h = Host::new(o).await.unwrap();
    std::fs::create_dir_all(h.agent()).unwrap();
    tokio::spawn(front::accept(h.clone(), l, CancellationToken::new()));
    if shut {
        let h2 = h.clone();
        tokio::spawn(async move {
            h2.closed().await;
            h2.shutdown().await
        });
    }
    h
}

pub(crate) async fn client(h: &Arc<Host>) -> Cli {
    let (a, b) = tokio::io::duplex(1 << 20);
    let (r, w) = tokio::io::split(b);
    let hh = h.clone();
    tokio::spawn(async move { hh.serve(r, w, "test", None).await });
    ().serve(a).await.unwrap()
}

/// A call's JSON, or its error's text.
pub(crate) async fn call(c: &Cli, n: &str, a: Value) -> Result<Value, String> {
    let p =
        CallToolRequestParams::new(n.to_string()).with_arguments(a.as_object().unwrap().clone());
    let r = c.call_tool(p).await.unwrap();
    let t = (r.content.first().and_then(|c| c.as_text())).map(|t| t.text.clone());
    match r.is_error {
        Some(true) => Err(t.unwrap_or_default()),
        _ => Ok(r.structured_content.unwrap_or_default()),
    }
}

pub(crate) async fn until(secs: f64, mut f: impl FnMut() -> bool) -> bool {
    let end = Instant::now() + Duration::from_secs_f64(secs);
    while Instant::now() < end {
        if f() {
            return true;
        }
        tokio::time::sleep(Duration::from_millis(20)).await
    }
    f()
}

fn ask(token: &str, force: bool, want: bool) -> Ask {
    Ask {
        force,
        want_camera: want,
        token: token.into(),
        stop: Arc::default(),
    }
}

/// [`endpoint::take`] on a blocking thread.
async fn take(p: &Path, a: Ask) -> Take {
    let p = p.to_path_buf();
    tokio::task::spawn_blocking(move || endpoint::take(&p, &a))
        .await
        .unwrap()
}

/// A yield (not forced) written on a connection of its own to the host at `p`: the answer's `result`.
async fn raw_yield(p: &Path) -> Value {
    let p = p.to_path_buf();
    tokio::task::spawn_blocking(move || {
        use std::io::{BufRead, Write};
        let s = net::UnixStream::connect(&p).unwrap();
        let meta = json!({
            "io.modelcontextprotocol/protocolVersion": "2026-07-28",
            "io.modelcontextprotocol/clientCapabilities": {},
            "io.modelcontextprotocol/clientInfo": { "name": "t", "version": "1" },
        });
        let y = json!({ "force": false, "want_camera": false, "token": "raw", "_meta": meta });
        let m = json!({ "jsonrpc": "2.0", "id": 1, "method": "x5desk/yield", "params": y });
        writeln!(&s, "{m}").unwrap();
        s.set_read_timeout(Some(Duration::from_secs(5))).unwrap();
        let mut r = std::io::BufReader::new(&s);
        loop {
            let mut l = String::new();
            r.read_line(&mut l).unwrap();
            let v: Value = serde_json::from_str(&l).unwrap();
            if v["id"] == 1 {
                return v["result"].clone();
            }
        }
    })
    .await
    .unwrap()
}

/// An export of the dir's recording: its handle (the fake's run stays unfinished until it is cancelled).
async fn export(c: &Cli, d: &Dir, f: &F) -> String {
    let n = f.runs.lock().unwrap().len();
    let p = d.0.join(REC).display().to_string();
    let v = call(c, "export", json!({ "path": p })).await.unwrap();
    assert!(until(5.0, || f.runs.lock().unwrap().len() > n).await);
    v["job"].as_str().unwrap().into()
}

/// How render job `j` of host `h` ended: state and why.
fn ended(h: &Host, j: &str) -> Option<(String, String)> {
    let jobs = h.sh.jobs.lock().unwrap();
    let r = jobs.r.v.iter().find(|r| r.h == j)?;
    r.end.as_ref().map(|e| (e.state.clone(), e.err.clone()))
}

fn conn(h: &Host) -> Link {
    h.with(|s| s.info.conn)
}

/// Whether simulated camera `s` had its clock set.
fn clocked(s: &sim::Sim) -> bool {
    use pb::Setting::*;
    (s.fake.lock().unwrap().log.iter()).any(|(_, c, b)| {
        *c == code::WRITE_SETTINGS
            && pb::WriteSettings::decode(&b[..]).is_ok_and(|q| {
                [Clock, UtcOffset, Zone]
                    .iter()
                    .any(|t| q.keys.contains(&(*t as i32)))
            })
    })
}

/// x5desk's window as the test plays it: its camera worker and capture worker on a simulated X5 of its own, plugged in
/// for the app and not connected (its auto-connect turned on only after the plug, as when another process held the
/// camera), its queue, its own reports read for its camera's state.
pub(crate) struct Win {
    sim: sim::Sim,
    w: Worker,
    cw: capture::Worker,
    tap: Taps,
    q: dl::Shared,
    auto: Arc<AtomicBool>,
    info: Arc<Mutex<Info>>,
}

impl Win {
    pub(crate) async fn new(d: &Dir, auto: bool) -> Win {
        Win::plugged(d, auto, Plug::App).await
    }

    /// A window whose camera is plugged in as `plug` (for the app, a disk, …).
    async fn plugged(d: &Dir, auto: bool, plug: Plug) -> Win {
        let sim = sim::Sim::new(&sim::Opts {
            dir: Some(d.0.join("w")),
            ..Default::default()
        })
        .unwrap();
        let tap = Taps::default();
        let mut cw = capture::Worker::spawn(|| {});
        let crx = std::mem::replace(&mut cw.rx, mpsc::channel().1);
        std::thread::spawn(move || for _ in crx {});
        let (q, a) = (dl::Shared::default(), Arc::new(AtomicBool::new(false)));
        let mut w = Worker::spawn(
            sim.connect(),
            q.clone(),
            Cache::at(None),
            a.clone(),
            false,
            tap.clone(),
            || {},
        );
        let info = Arc::new(Mutex::new(Info::default()));
        let rx = std::mem::replace(&mut w.rx, mpsc::channel().1);
        let i2 = info.clone();
        std::thread::spawn(move || {
            for u in rx {
                if let Up::Info(i) = u {
                    *i2.lock().unwrap() = i
                }
            }
        });
        let _ = w.tx.send(Cmd::Plug(plug));
        let x = Win {
            sim,
            w,
            cw,
            tap,
            q,
            auto: a,
            info,
        };
        assert!(until(5.0, || x.info.lock().unwrap().plug == Some(plug)).await);
        x.auto.store(auto, Relaxed);
        x
    }

    pub(crate) fn attach(&self) -> Attach {
        Attach {
            cam: self.w.tx.clone(),
            cap: self.cw.tx.clone(),
            tap: self.tap.clone(),
            queue: dl::Ro::new(&self.q),
            auto: self.auto.clone(),
            sim: true,
            uses: Arc::new(|| false),
            encoding: Arc::new(|| None),
        }
    }

    fn conn(&self) -> Link {
        self.info.lock().unwrap().conn
    }
}

/// Hosting for the window `w` at the dir's endpoint.
fn start(d: &Dir, w: &Win) -> Hosting {
    Hosting::start(wopts(d), w.attach(), d.sock()).unwrap()
}

/// Ends `hs` with `bound` off the runtime's threads: whether it came within it, and how long it took (within 10 s, or
/// the test fails instead of hanging).
pub(crate) async fn end(hs: Hosting, bound: Duration) -> (bool, Duration) {
    let (tx, rx) = std::sync::mpsc::channel();
    std::thread::spawn(move || {
        let t = Instant::now();
        let r = hs.end_blocking(bound);
        let _ = tx.send((r, t.elapsed()));
    });
    tokio::task::spawn_blocking(move || rx.recv_timeout(Duration::from_secs(10)))
        .await
        .unwrap()
        .expect("end_blocking returned within 10 s")
}

/// A front's client on 2025-11-25 (it initializes once), by its lines.
struct Stdio {
    tx: tokio::sync::mpsc::UnboundedSender<Vec<u8>>,
    rx: std::sync::mpsc::Receiver<Vec<u8>>,
    n: u64,
}

impl Stdio {
    fn send(&self, v: Value) {
        let mut b = serde_json::to_vec(&v).unwrap();
        b.push(b'\n');
        self.tx.send(b).unwrap()
    }

    /// The next line within `secs`.
    async fn next(&self, secs: f64) -> Option<Value> {
        let r = tokio::task::block_in_place(|| self.rx.recv_timeout(Duration::from_secs_f64(secs)));
        r.ok().map(|b| serde_json::from_slice(&b).unwrap())
    }

    /// Request `method` sent: its answer within `secs`, the lines before it kept in `notes`.
    async fn ask(&mut self, method: &str, params: Value, notes: &mut Vec<Value>) -> Value {
        self.n += 1;
        let id = self.n;
        self.send(json!({ "jsonrpc": "2.0", "id": id, "method": method, "params": params }));
        loop {
            let v = self.next(30.0).await.expect("an answer");
            if v["id"] == id {
                return v;
            }
            notes.push(v)
        }
    }

    /// `status` through the front, called again while it answers "host ended" (a switch).
    async fn status(&mut self, notes: &mut Vec<Value>) -> Value {
        for _ in 0..50 {
            let v = self
                .ask(
                    "tools/call",
                    json!({ "name": "status", "arguments": {} }),
                    notes,
                )
                .await;
            if v["error"]["code"] != -32603 {
                return v["result"]["structuredContent"].clone();
            }
            tokio::time::sleep(Duration::from_millis(200)).await
        }
        panic!("no status")
    }
}

/// A front over `Elect` (`x5desk mcp` with options `o` at the dir's endpoint) and its 2025-11-25 client, initialized.
async fn front(d: &Dir, o: Opts) -> (Stdio, CancellationToken, JoinHandle<Result<(), String>>) {
    let (tx, mut irx) = tokio::sync::mpsc::unbounded_channel();
    let (otx, rx) = std::sync::mpsc::channel();
    let stop = CancellationToken::new();
    let (s2, p) = (stop.clone(), d.sock());
    let t = tokio::spawn(async move {
        let mut f = Front::new(Elect::new(o, Some(p)), None);
        let r = f.run(&mut irx, &otx, &s2).await;
        f.end().await;
        r
    });
    let mut c = Stdio { tx, rx, n: 0 };
    let init = json!({
        "protocolVersion": "2025-11-25", "capabilities": {}, "clientInfo": { "name": "t", "version": "1" },
    });
    let r = c.ask("initialize", init, &mut vec![]).await;
    assert_eq!(r["result"]["protocolVersion"], "2025-11-25", "{r}");
    c.send(json!({ "jsonrpc": "2.0", "method": "notifications/initialized" }));
    (c, stop, t)
}

/// The window takes over from a front's headless host: the host yields, its front shuts it down (the GPU's idle memory
/// freed once), elects again and proxies to the window, replaying its client's handshake; the client hears
/// `tools/list_changed` after the replay and keeps working, now against the window's host. The window's end hands back:
/// its socket gone, the front hosts headless again.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn takes_over() {
    let d = Dir::new("over");
    let f = fake();
    let (mut c, stop, ft) = front(&d, opts(&d, Some(&f))).await;
    let mut notes = vec![];
    let st = c.status(&mut notes).await;
    assert_eq!(st["host"]["kind"], "headless", "{st}");
    let w = Win::new(&d, false).await;
    let hs = start(&d, &w);
    let t = Instant::now();
    assert!(
        until(30.0, || matches!(hs.state(), HostSt::Hosting { .. })).await,
        "{:?}",
        hs.state()
    );
    // the client's next lines: the list's change after the replay
    let heard = |n: &[Value]| {
        n.iter()
            .any(|v| v["method"] == "notifications/tools/list_changed")
    };
    while !heard(&notes) && t.elapsed() < Duration::from_secs(30) {
        if let Some(v) = c.next(1.0).await {
            notes.push(v)
        }
    }
    assert!(heard(&notes), "{notes:?}");
    let st = c.status(&mut notes).await;
    assert_eq!(st["host"]["kind"], "window", "{st}");
    assert!(until(5.0, || f.trims.load(SeqCst) == 1).await, "trimmed");
    assert_eq!(w.conn(), Link::Off, "its auto-connect off: no connect");
    // the window's own connection: a 2026-07-28 job_list answered, whatever the tiers
    let s = hs.local().expect("a connection of the window's own");
    let a = tokio::task::spawn_blocking(move || {
        use std::io::{BufRead, Write};
        let meta = json!({
            "io.modelcontextprotocol/protocolVersion": "2026-07-28",
            "io.modelcontextprotocol/clientCapabilities": {},
            "io.modelcontextprotocol/clientInfo": { "name": "x5desk window", "version": "1" },
        });
        let p = json!({ "name": "job_list", "arguments": {}, "_meta": meta });
        let m = json!({ "jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": p });
        writeln!(&s, "{m}").unwrap();
        s.set_read_timeout(Some(Duration::from_secs(10))).unwrap();
        let mut l = String::new();
        std::io::BufReader::new(&s).read_line(&mut l).unwrap();
        (serde_json::from_str::<Value>(&l).unwrap(), s)
    });
    let (a, _s) = a.await.unwrap();
    assert!(a["result"]["structuredContent"]["jobs"].is_array(), "{a}");
    assert!(
        until(5.0, || matches!(hs.state(), HostSt::Hosting { clients: 1 })).await,
        "the front, not the window's own: {:?}",
        hs.state()
    );
    let log = d.log();
    assert!(log.contains("yields to x5desk's window"), "{log}");
    let (done, took) = end(hs, END).await;
    assert!(done, "{took:?}");
    // the front's host gone, it hosts headless again
    let st = c.status(&mut notes).await;
    assert_eq!(st["host"]["kind"], "headless", "{st}");
    stop.cancel();
    assert_eq!(ft.await.unwrap(), Ok(()));
    assert!(!d.sock().exists(), "the front's host removed its socket");
    assert_eq!(
        f.trims.load(SeqCst),
        1,
        "once: none at an end without a yield"
    );
}

/// A yield an agent sends through a front's stdio is answered there (-32601) and never reaches the host, which keeps
/// hosting (that the front drops such a notification too, `front::tests::own_methods` shows).
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn stdio_yield() {
    let d = Dir::new("stdio");
    let (mut c, stop, ft) = front(&d, opts(&d, None)).await;
    let mut notes = vec![];
    let y = json!({ "force": true, "want_camera": true, "token": "agent" });
    c.send(json!({ "jsonrpc": "2.0", "method": "x5desk/yield", "params": y }));
    let r = c.ask("x5desk/yield", y, &mut notes).await;
    assert_eq!(r["error"]["code"], -32601, "{r}");
    assert!(notes.is_empty(), "{notes:?}");
    tokio::time::sleep(Duration::from_millis(300)).await;
    let st = c.status(&mut notes).await;
    assert_eq!(st["host"]["kind"], "headless", "{st}");
    let log = d.log();
    assert!(!log.contains("yields to"), "{log}");
    stop.cancel();
    assert_eq!(ft.await.unwrap(), Ok(()));
}

/// A host busy with a render: the window's wait (the camera kept: it does not want it) refuses new renders and
/// recordings; another window's ask is refused; `force` cancels the render ("x5desk's window took over") and the host
/// yields.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn busy() {
    let d = Dir::new("busy");
    let f = fake();
    *f.gpu.lock().unwrap() = GpuSt::Ready(info());
    let h = headless(&d, Some(&f)).await;
    let c = client(&h).await;
    call(&c, "camera_connect", json!({})).await.unwrap();
    let j = export(&c, &d, &f).await;
    let Take::Busy(b) = take(&d.sock(), ask("a", false, false)).await else {
        panic!("busy")
    };
    assert_eq!(
        (b.renders.len(), b.renders[0].0.as_str(), b.lent, b.retry),
        (1, j.as_str(), false, RETRY),
        "{b:?}"
    );
    assert_eq!(conn(&h), Link::On, "kept");
    let p = d.0.join(REC).display().to_string();
    for (n, a) in [
        ("export", json!({ "path": p })),
        ("render_still", json!({ "path": p })),
        ("capture_record", json!({ "action": "start" })),
    ] {
        let e = call(&c, n, a).await.unwrap_err();
        assert!(e.contains(LEASED), "{n}: {e}");
    }
    let v = call(&c, "camera_connect", json!({})).await.unwrap();
    assert_eq!(v["note"], "connected already", "{v}");
    let t = take(&d.sock(), ask("b", false, true)).await;
    assert!(
        matches!(&t, Take::Refused { why } if why == "another window is taking over"),
        "{t:?}"
    );
    assert!(ended(&h, &j).is_none() && !h.yielded(), "no ask cancels");
    let t = take(&d.sock(), ask("a", true, false)).await;
    assert!(matches!(t, Take::Bound(_)), "{t:?}");
    assert!(h.yielded() && f.run(0).stop.load(SeqCst));
    assert!(until(5.0, || ended(&h, &j).is_some()).await);
    assert_eq!(
        ended(&h, &j),
        Some(("cancelled".to_string(), TOOK.to_string()))
    );
    drop(t);
    h.shutdown().await;
}

/// A busy host lends a window that wants it the camera: its session closed, camera calls refused, new renders too;
/// the wait lapses without an ask: the camera this host's again, connected again without the clock.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn lends() {
    let d = Dir::new("lend");
    let f = fake();
    *f.gpu.lock().unwrap() = GpuSt::Ready(info());
    let h = headless(&d, Some(&f)).await;
    let c = client(&h).await;
    call(&c, "camera_connect", json!({})).await.unwrap();
    export(&c, &d, &f).await;
    let Take::Busy(b) = take(&d.sock(), ask("a", false, true)).await else {
        panic!("busy")
    };
    // the wait counts from the answer
    let t = Instant::now();
    assert!(b.lent, "{b:?}");
    assert_eq!(conn(&h), Link::Off, "its session closed before the answer");
    for (n, a) in [
        ("camera_connect", json!({})),
        ("capture_mode", json!({ "mode": "Video" })),
        ("camera_release", json!({})),
    ] {
        let e = call(&c, n, a).await.unwrap_err();
        assert!(e.contains(LENT), "{n}: {e}");
    }
    let e = call(&c, "export", json!({ "path": d.0.join(REC) }))
        .await
        .unwrap_err();
    assert!(e.contains(LEASED), "{e}");
    assert!(
        until(10.0, || conn(&h) == Link::On).await,
        "connected again"
    );
    let early = LEASE - Duration::from_millis(100);
    assert!(
        t.elapsed() >= early,
        "not before the wait lapsed: {:?}",
        t.elapsed()
    );
    assert!(h.sh.lease.lock().unwrap().is_none(), "ended");
    assert!(!clocked(h.sim().unwrap()), "no clock");
    let log = d.log();
    assert!(log.contains("lent the camera to x5desk's window"), "{log}");
    assert!(
        log.contains("no longer waits to take over: the camera is this host's again"),
        "{log}"
    );
    let v = call(&c, "camera_connect", json!({})).await.unwrap();
    assert_eq!(v["note"], "connected already", "{v}");
    h.shutdown().await;
}

/// A host recording: busy, the camera kept though the window wants it; once the recording stopped, it yields.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn recording() {
    let d = Dir::new("rec");
    let h = headless(&d, None).await;
    let c = client(&h).await;
    call(&c, "camera_connect", json!({})).await.unwrap();
    call(&c, "capture_mode", json!({ "mode": "VIDEO_NORMAL" }))
        .await
        .unwrap();
    call(&c, "capture_record", json!({ "action": "start" }))
        .await
        .unwrap();
    let Take::Busy(b) = take(&d.sock(), ask("a", false, true)).await else {
        panic!("busy")
    };
    assert!(b.recording.is_some() && !b.lent, "{b:?}");
    assert_eq!(conn(&h), Link::On);
    call(&c, "capture_record", json!({ "action": "stop" }))
        .await
        .unwrap();
    let t = take(&d.sock(), ask("a", false, true)).await;
    assert!(matches!(t, Take::Bound(_)), "{t:?}");
    h.shutdown().await;
}

/// A host attached to x5desk's window refuses a yield: "x5desk's window already hosts".
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn window_refuses() {
    let d = Dir::new("win");
    let w = Win::new(&d, false).await;
    let h = Host::attach(wopts(&d), w.attach()).await.unwrap();
    let Role::Host(l) = endpoint::elect(&d.sock()).await.unwrap() else {
        panic!("it hosts")
    };
    tokio::spawn(front::accept(h.clone(), l, CancellationToken::new()));
    let t = take(&d.sock(), ask("b", true, true)).await;
    assert!(
        matches!(&t, Take::Refused { why } if why == "x5desk's window already hosts"),
        "{t:?}"
    );
    assert!(!h.yielded() && !h.is_closed());
    // its end begun (the window closes): every call refused
    let c = client(&h).await;
    h.sh.yielding.store(true, SeqCst);
    let e = call(&c, "status", json!({})).await.unwrap_err();
    assert!(e.contains(CLOSING), "{e}");
    h.shutdown().await;
}

/// An rmcp server without the yield (an older x5desk mcp) answers METHOD_NOT_FOUND: [`Take::Old`].
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn older() {
    struct Old;
    impl ServerHandler for Old {}
    let d = Dir::new("old");
    let Role::Host(mut l) = endpoint::elect(&d.sock()).await.unwrap() else {
        panic!("it hosts")
    };
    tokio::spawn(async move {
        while let Ok((r, w)) = l.accept().await {
            tokio::spawn(async move {
                if let Ok(s) = Old.serve((r, w)).await {
                    let _ = s.waiting().await;
                }
            });
        }
    });
    let t = take(&d.sock(), ask("a", false, false)).await;
    assert!(matches!(t, Take::Old), "{t:?}");
    let w = Win::new(&d, false).await;
    let hs = start(&d, &w);
    let old = || hs.state() == HostSt::Client { why: OLD.into() };
    assert!(until(10.0, old).await, "{:?}", hs.state());
    let (done, _) = end(hs, END).await;
    assert!(done);
}

/// A host whose listener and connection go before an answer (its start failed after it bound) is stale: the window
/// elects again under the lock and binds.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn stale() {
    let d = Dir::new("stale");
    let Role::Host(mut l) = endpoint::elect(&d.sock()).await.unwrap() else {
        panic!("it hosts")
    };
    tokio::spawn(async move {
        let (r, w) = l.accept().await.unwrap();
        let mut s = String::new();
        BufReader::new(r).read_line(&mut s).await.unwrap();
        drop(l);
        drop(w)
    });
    let t = take(&d.sock(), ask("a", false, false)).await;
    assert!(matches!(t, Take::Bound(_)), "{t:?}");
    assert!(d.sock().exists());
    drop(t);
    assert!(!d.sock().exists(), "removed with its listener");
}

/// A slow answer: the window lets go of the election's lock after `HOLD`, so another elector is not stalled longer;
/// it takes the lock again once the host yields, and binds once the host's socket refuses connections. The yield is a
/// 2026-07-28 request with the window's arguments.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn slow_answer() {
    let d = Dir::new("slow");
    let Role::Host(mut l) = endpoint::elect(&d.sock()).await.unwrap() else {
        panic!("it hosts")
    };
    let (tx, rx) = tokio::sync::oneshot::channel();
    let host = tokio::spawn(async move {
        let (r, mut w) = l.accept().await.unwrap();
        let mut s = String::new();
        BufReader::new(r).read_line(&mut s).await.unwrap();
        tokio::time::sleep(endpoint::HOLD * 2).await;
        let a = r#"{"jsonrpc":"2.0","id":1,"result":{"state":"yielding","stops":{"downloads":0,"camera":false}}}"#;
        w.write_all(format!("{a}\n").as_bytes()).await.unwrap();
        let _ = tx.send(());
        tokio::time::sleep(Duration::from_millis(500)).await;
        // its listener first, then its connections, as a host's end
        drop(l);
        drop(w);
        s
    });
    let p = d.sock();
    let t0 = Instant::now();
    let w = tokio::spawn(async move { take(&p, ask("a", false, true)).await });
    tokio::time::sleep(Duration::from_millis(300)).await;
    let t = Instant::now();
    let Role::Proxy(..) = endpoint::elect(&d.sock()).await.unwrap() else {
        panic!("a proxy of the host")
    };
    let e = t.elapsed();
    assert!(
        e >= Duration::from_millis(300)
            && t0.elapsed() < endpoint::HOLD * 2 - Duration::from_millis(200),
        "waited for the lock while the window held it, not longer than {:?}: {e:?}",
        endpoint::HOLD
    );
    // an elector just after the answer waits for the lock the window took again, and finds the window
    rx.await.unwrap();
    tokio::time::sleep(Duration::from_millis(100)).await;
    let p = d.sock();
    // its connection kept open (its output held) until accepted: a peer gone first fails the accept
    let late = tokio::spawn(async move { endpoint::elect(&p).await });
    let r = w.await.unwrap();
    let Take::Bound(mut l) = r else {
        panic!("{r:?}")
    };
    let got = tokio::time::timeout(Duration::from_secs(3), l.accept()).await;
    assert!(
        matches!(got, Ok(Ok(_))),
        "the late elector connected to the window: {:?}",
        got.map(|r| r.map(|_| ()))
    );
    assert!(
        matches!(late.await.unwrap(), Ok(Role::Proxy(..))),
        "a proxy"
    );
    let v: Value = serde_json::from_str(&host.await.unwrap()).unwrap();
    assert_eq!(
        (&v["method"], &v["id"], &v["params"]["force"]),
        (&json!("x5desk/yield"), &json!(1), &json!(false))
    );
    assert_eq!(
        (&v["params"]["want_camera"], &v["params"]["token"]),
        (&json!(true), &json!("a"))
    );
    let m = &v["params"]["_meta"];
    assert_eq!(m["io.modelcontextprotocol/protocolVersion"], "2026-07-28");
    assert_eq!(
        m["io.modelcontextprotocol/clientInfo"]["name"],
        "x5desk window"
    );
}

/// The window's end while its takeover waits for the election's lock (another holds it) returns within its bound,
/// and the takeover is given up: no socket bound once the lock is free.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn end_while_locked() {
    let d = Dir::new("lockd");
    let l = std::fs::OpenOptions::new()
        .read(true)
        .write(true)
        .create(true)
        .truncate(false)
        .open(d.0.join("s.lock"))
        .unwrap();
    l.lock().unwrap();
    let w = Win::new(&d, false).await;
    let hs = start(&d, &w);
    tokio::time::sleep(Duration::from_millis(300)).await;
    assert_eq!(hs.state(), HostSt::Starting);
    let (done, took) = end(hs, Duration::from_secs(1)).await;
    assert!(done && took < Duration::from_millis(1500), "{took:?}");
    drop(l);
    tokio::time::sleep(Duration::from_millis(300)).await;
    assert!(!d.sock().exists(), "the takeover gave up");
}

/// A host that never answers: the window stays a client (the reason said) and asks again later. Its end begun
/// (`end_async`) and then waited for comes within the bound.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn silent() {
    let d = Dir::new("silent");
    let Role::Host(mut l) = endpoint::elect(&d.sock()).await.unwrap() else {
        panic!("it hosts")
    };
    let n = Arc::new(AtomicUsize::new(0));
    let n2 = n.clone();
    tokio::spawn(async move {
        let mut kept = vec![];
        while let Ok(c) = l.accept().await {
            n2.fetch_add(1, SeqCst);
            kept.push(c)
        }
    });
    let w = Win::new(&d, false).await;
    let hs = start(&d, &w);
    let st = || hs.state();
    assert!(
        until(ANSWER.as_secs_f64() + 3.0, || matches!(
            st(),
            HostSt::Client { why } if why.contains("did not answer")
        ))
        .await,
        "{:?}",
        st()
    );
    assert!(
        until(AGAIN.as_secs_f64() + 2.0, || n.load(SeqCst) >= 2).await,
        "asked again"
    );
    // begun without a wait, then waited for
    hs.end_async();
    let (done, _) = end(hs, END).await;
    assert!(done);
}

/// A busy host lends the window the camera at its first ask: its session closed, the window's own connect then (with
/// the clock); asked again with the same token, its wait lasts; "Take over now" cancels the render ("x5desk's window
/// took over") and the window hosts (its Disconnect meanwhile standing), its agents' tools on its camera.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn lent_then_now() {
    let d = Dir::new("now");
    let f = fake();
    *f.gpu.lock().unwrap() = GpuSt::Ready(info());
    let h = headless(&d, Some(&f)).await;
    let c = client(&h).await;
    call(&c, "camera_connect", json!({})).await.unwrap();
    let j = export(&c, &d, &f).await;
    let w = Win::new(&d, true).await;
    assert_eq!(w.conn(), Link::Off);
    let hs = start(&d, &w);
    let lent = || matches!(hs.state(), HostSt::Waiting { busy } if busy.lent);
    assert!(until(10.0, lent).await, "{:?}", hs.state());
    assert_eq!(conn(&h), Link::Off, "lent");
    assert!(
        until(10.0, || w.conn() == Link::On).await,
        "the window connected"
    );
    assert!(until(5.0, || clocked(&w.sim)).await, "with the clock");
    let e = call(&c, "camera_connect", json!({})).await.unwrap_err();
    assert!(e.contains(LENT), "{e}");
    // lent at the first ask (the window's camera read before it)
    let log = d.log();
    let at = log.find("lent the camera").expect("lent");
    assert!(
        log.find("endpoint 2 connected").is_none_or(|i| i > at),
        "{log}"
    );
    // asked again with the same token, its wait lasts: still lent well past a wait's length
    let tok = h.sh.leased().expect("a wait").token;
    tokio::time::sleep(LEASE * 3).await;
    assert!(lent(), "{:?}", hs.state());
    assert_eq!(conn(&h), Link::Off, "still lent");
    let e = call(&c, "camera_connect", json!({})).await.unwrap_err();
    assert!(e.contains(LENT), "{e}");
    assert_eq!(h.sh.leased().map(|l| l.token), Some(tok));
    let log = d.log();
    assert_eq!(
        log.matches("window waits to take over once").count(),
        1,
        "{log}"
    );
    assert!(!log.contains("no longer waits"), "{log}");
    // the window's Disconnect meanwhile stands once it hosts
    w.w.tx.send(Cmd::Disconnect).unwrap();
    assert!(until(5.0, || w.conn() == Link::Off).await);
    hs.take_now();
    assert!(
        until(30.0, || matches!(hs.state(), HostSt::Hosting { .. })).await,
        "{:?}",
        hs.state()
    );
    assert_eq!(
        ended(&h, &j),
        Some(("cancelled".to_string(), TOOK.to_string()))
    );
    tokio::time::sleep(Duration::from_millis(500)).await;
    assert_eq!(w.conn(), Link::Off, "no connect after a lend's");
    w.w.tx.send(Cmd::Connect { clock: true }).unwrap();
    assert!(until(10.0, || w.conn() == Link::On).await);
    let s = tokio::net::UnixStream::connect(d.sock()).await.unwrap();
    let a = ().serve(s).await.unwrap();
    let st = call(&a, "status", json!({})).await.unwrap();
    assert_eq!(
        (&st["host"]["kind"], &st["camera"]["connection"]),
        (&json!("window"), &json!("on")),
        "{st}"
    );
    drop(a);
    let (done, took) = end(hs, END).await;
    assert!(done, "{took:?}");
    assert!(!d.sock().exists(), "the socket handed back");
}

/// A host that yields to a window (a raw yield, no `force`) answers first, while a camera write is still in flight,
/// with what stops (its download, its session); every call refused from then on before Pause and the tier gate; its
/// serving ends once the write is done.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn yielding_refuses() {
    let d = Dir::new("ylds");
    let so = sim::Opts {
        dir: Some(d.state()),
        rate: 50_000,
        ..Default::default()
    };
    let o = Opts {
        sim: Some(so),
        ..opts(&d, None)
    };
    let h = host_at(&d, o, true).await;
    let c = client(&h).await;
    call(&c, "camera_connect", json!({})).await.unwrap();
    let l = call(&c, "album_list", json!({ "limit": 500 }))
        .await
        .unwrap();
    let v = "VID_20260116_152935_00_603.insv";
    let k = (l["items"].as_array().unwrap().iter())
        .find(|i| i["files"].as_array().unwrap().iter().any(|x| x == v))
        .unwrap_or_else(|| panic!("no {v}: {l}"))["key"]
        .clone();
    call(&c, "album_download", json!({ "keys": [k] }))
        .await
        .unwrap();
    let g = h.sh.act.lock().await;
    let t = Instant::now();
    let a = raw_yield(&d.sock()).await;
    assert!(t.elapsed() < Duration::from_secs(1), "{:?}", t.elapsed());
    assert_eq!(a["state"], "yielding", "{a}");
    assert!(
        a["stops"]["downloads"].as_u64() >= Some(1) && a["stops"]["camera"] == true,
        "{a}"
    );
    // `camera_delete`: its tier is not enabled
    for (n, x) in [
        ("status", json!({})),
        ("camera_delete", json!({ "keys": [] })),
    ] {
        let e = call(&c, n, x).await.unwrap_err();
        assert!(e.contains(YIELDING), "{n}: {e}");
    }
    h.pause(true);
    let e = call(&c, "album_list", json!({})).await.unwrap_err();
    assert!(e.contains(YIELDING), "{e}");
    tokio::time::sleep(Duration::from_millis(300)).await;
    assert!(!h.is_closed(), "its serving ends after the camera write");
    drop(g);
    assert!(until(5.0, || h.is_closed()).await);
}

/// Once the window hosts without a lend before, its own connect goes (the clock set) when its auto-connect is on and
/// the camera plugged in for the app: the headless host had the camera's session, and set no clock. The window's end
/// refuses calls at once (CLOSING), before its host's serving ends.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn bound_connects() {
    let d = Dir::new("bconn");
    let h = headless(&d, None).await;
    let c = client(&h).await;
    call(&c, "camera_connect", json!({})).await.unwrap();
    let w = Win::new(&d, true).await;
    assert_eq!(w.conn(), Link::Off);
    let hs = start(&d, &w);
    let hosting = || matches!(hs.state(), HostSt::Hosting { .. });
    assert!(until(30.0, hosting).await, "{:?}", hs.state());
    assert!(
        until(10.0, || w.conn() == Link::On).await,
        "the window connected"
    );
    assert!(until(5.0, || clocked(&w.sim)).await, "with the clock");
    assert!(!clocked(h.sim().unwrap()), "the headless host set none");
    let wh = hs.host().expect("the window's host");
    let s = tokio::net::UnixStream::connect(d.sock()).await.unwrap();
    let a = ().serve(s).await.unwrap();
    call(&a, "status", json!({})).await.unwrap();
    hs.end_async();
    assert!(wh.yielded(), "calls refused from the end's start");
    assert_eq!(hs.state(), HostSt::Ending, "not hosting once the end began");
    // refused, or its serving ended already
    let p = CallToolRequestParams::new("status").with_arguments(Default::default());
    if let Ok(r) = a.call_tool(p).await {
        let t = (r.content.first().and_then(|c| c.as_text())).map(|t| t.text.clone());
        assert!(
            r.is_error == Some(true) && t.as_deref().is_some_and(|t| t.contains(CLOSING)),
            "{t:?}"
        );
    }
    drop(a);
    let (done, took) = end(hs, END).await;
    assert!(done, "{took:?}");
}

/// A busy host keeps the camera from a window that does not want it (its auto-connect off), however often it asks.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn kept() {
    let d = Dir::new("kept");
    let f = fake();
    *f.gpu.lock().unwrap() = GpuSt::Ready(info());
    let h = headless(&d, Some(&f)).await;
    let c = client(&h).await;
    call(&c, "camera_connect", json!({})).await.unwrap();
    export(&c, &d, &f).await;
    let w = Win::new(&d, false).await;
    let hs = start(&d, &w);
    let waits = || matches!(hs.state(), HostSt::Waiting { .. });
    assert!(until(10.0, waits).await, "{:?}", hs.state());
    tokio::time::sleep(RETRY * 3).await;
    assert!(
        matches!(hs.state(), HostSt::Waiting { busy } if !busy.lent),
        "{:?}",
        hs.state()
    );
    assert_eq!((conn(&h), w.conn()), (Link::On, Link::Off));
    hs.end_async();
    assert_eq!(hs.state(), HostSt::Ending);
    let (done, _) = end(hs, END).await;
    assert!(done);
    h.shutdown().await;
}

/// `force` stops the host's own recording before its serving ends.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn forced_recording() {
    let d = Dir::new("frec");
    // not shut down when it closes: whatever stopped the recording was the yield
    let h = host_at(&d, opts(&d, None), false).await;
    let c = client(&h).await;
    call(&c, "camera_connect", json!({})).await.unwrap();
    call(&c, "capture_mode", json!({ "mode": "VIDEO_NORMAL" }))
        .await
        .unwrap();
    call(&c, "capture_record", json!({ "action": "start" }))
        .await
        .unwrap();
    assert!(until(5.0, || h.with(crate::host::capturing)).await);
    let t = take(&d.sock(), ask("a", true, true)).await;
    assert!(matches!(t, Take::Bound(_)), "{t:?}");
    assert!(h.recording().is_none(), "stopped before its serving ended");
    let stops = (h.sim().unwrap().fake.lock().unwrap().log.iter())
        .filter(|(_, c, _)| *c == code::STOP_RECORDING)
        .count();
    assert_eq!(stops, 1);
    drop(t);
    h.shutdown().await;
}

/// A host without a session lends the camera all the same; when the wait lapses it stays without one (none to
/// connect again).
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn lend_offline() {
    let d = Dir::new("loff");
    let f = fake();
    *f.gpu.lock().unwrap() = GpuSt::Ready(info());
    let h = headless(&d, Some(&f)).await;
    let c = client(&h).await;
    export(&c, &d, &f).await;
    let Take::Busy(b) = take(&d.sock(), ask("a", false, true)).await else {
        panic!("busy")
    };
    assert!(b.lent, "{b:?}");
    let l = h.sh.leased().expect("a wait");
    assert!(l.lent && !l.had, "{l:?}");
    assert!(until(10.0, || h.sh.leased().is_none()).await, "lapsed");
    tokio::time::sleep(Duration::from_secs(1)).await;
    assert_eq!(conn(&h), Link::Off);
    let n = h.sim().unwrap().fake.lock().unwrap().log.len();
    assert_eq!(n, 0, "nothing sent to its camera");
    let log = d.log();
    assert!(log.contains("the camera is this host's again"), "{log}");
    h.shutdown().await;
}

/// A timed recording's start under way, or a delete running: busy, and the camera kept though the window wants it.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn no_lend() {
    let d = Dir::new("nolend");
    let h = headless(&d, None).await;
    let c = client(&h).await;
    call(&c, "camera_connect", json!({})).await.unwrap();
    h.sh.timed.store(true, SeqCst);
    let Take::Busy(b) = take(&d.sock(), ask("a", false, true)).await else {
        panic!("busy")
    };
    assert!(b.timed && !b.lent, "{b:?}");
    assert_eq!(conn(&h), Link::On);
    h.sh.timed.store(false, SeqCst);
    h.sh.st.lock().unwrap().deleting = Some(0);
    let Take::Busy(b) = take(&d.sock(), ask("a", false, true)).await else {
        panic!("busy")
    };
    assert!(b.deleting && !b.lent, "{b:?}");
    assert_eq!(conn(&h), Link::On);
    h.sh.st.lock().unwrap().deleting = None;
    let t = take(&d.sock(), ask("a", false, true)).await;
    assert!(matches!(t, Take::Bound(_)), "{t:?}");
    drop(t);
    h.shutdown().await;
}

/// The window's host cannot start after the takeover (an `--allow-dir` gone): the window says why and asks no host
/// to yield again on its own; the front's host that yielded hosts headless again.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn attach_fails() {
    let d = Dir::new("afail");
    let (mut c, stop, ft) = front(&d, opts(&d, None)).await;
    let mut notes = vec![];
    let st = c.status(&mut notes).await;
    assert_eq!(st["host"]["kind"], "headless", "{st}");
    let w = Win::new(&d, false).await;
    let o = Opts {
        allow: vec![d.0.join("gone")],
        ..wopts(&d)
    };
    let hs = Hosting::start(o, w.attach(), d.sock()).unwrap();
    let failed = || matches!(hs.state(), HostSt::Failed(e) if e.contains("--allow-dir"));
    assert!(until(30.0, failed).await, "{:?}", hs.state());
    let st = c.status(&mut notes).await;
    assert_eq!(st["host"]["kind"], "headless", "{st}");
    tokio::time::sleep(AGAIN * 3).await;
    assert!(failed(), "{:?}", hs.state());
    let log = d.log();
    assert_eq!(log.matches("yields to x5desk's window").count(), 1, "{log}");
    let (done, _) = end(hs, END).await;
    assert!(done);
    stop.cancel();
    assert_eq!(ft.await.unwrap(), Ok(()));
}

/// The window cannot bind (its dir not writable): it says why, binds nothing and asks again only when told to (also
/// once it could bind).
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn bind_error() {
    use std::os::unix::fs::PermissionsExt;
    /// The dir's mode given back when it drops (before the dir is removed).
    struct Mode(PathBuf);
    impl Drop for Mode {
        fn drop(&mut self) {
            let _ = std::fs::set_permissions(&self.0, std::fs::Permissions::from_mode(0o700));
        }
    }
    // SAFETY: geteuid has no preconditions and cannot fail.
    if unsafe { libc::geteuid() } == 0 {
        eprintln!("bind_error skipped: root binds in a dir of mode 0500");
        return;
    }
    let d = Dir::new("bind");
    let w = Win::new(&d, false).await;
    std::fs::write(d.0.join("s.lock"), b"").unwrap();
    std::fs::set_permissions(&d.0, std::fs::Permissions::from_mode(0o500)).unwrap();
    let m = Mode(d.0.clone());
    let hs = start(&d, &w);
    let failed = || matches!(hs.state(), HostSt::Failed(e) if e.contains("os error 13"));
    assert!(until(10.0, failed).await, "{:?}", hs.state());
    assert!(!d.sock().exists());
    drop(m);
    tokio::time::sleep(AGAIN * 2).await;
    assert!(failed(), "not asked again on its own: {:?}", hs.state());
    hs.retry();
    let hosting = || matches!(hs.state(), HostSt::Hosting { .. });
    assert!(until(10.0, hosting).await, "{:?}", hs.state());
    let (done, _) = end(hs, END).await;
    assert!(done);
}

/// A render whose call passed its first look before the window's wait began is refused when it reserves.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn lease_reserve() {
    let d = Dir::new("resv");
    let f = fake();
    *f.gpu.lock().unwrap() = GpuSt::Ready(info());
    let h = headless(&d, Some(&f)).await;
    let c = Arc::new(client(&h).await);
    export(&c, &d, &f).await;
    // the second export held in the backend's check
    let (tx, rx) = mpsc::channel();
    *f.gate.lock().unwrap() = Some(rx);
    let n = f.checks.load(SeqCst);
    let (c2, p) = (c.clone(), d.0.join(REC).display().to_string());
    let second = tokio::spawn(async move { call(&c2, "export", json!({ "path": p })).await });
    assert!(until(5.0, || f.checks.load(SeqCst) > n).await);
    let Take::Busy(b) = take(&d.sock(), ask("a", false, false)).await else {
        panic!("busy")
    };
    assert_eq!(b.renders.len(), 1, "{b:?}");
    tx.send(()).unwrap();
    let e = second.await.unwrap().unwrap_err();
    assert!(e.contains(LEASED), "{e}");
    assert_eq!(f.runs.lock().unwrap().len(), 1, "no second render");
    h.shutdown().await;
}

/// The window's wait counts from the host's answer: a lend that waited for a camera write in flight for most of a wait
/// leaves the window a whole one, and its next ask on time finds the camera still lent.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn lease_from_answer() {
    let d = Dir::new("lfa");
    let f = fake();
    *f.gpu.lock().unwrap() = GpuSt::Ready(info());
    let h = headless(&d, Some(&f)).await;
    let c = client(&h).await;
    call(&c, "camera_connect", json!({})).await.unwrap();
    export(&c, &d, &f).await;
    let g = h.sh.act.lock().await;
    let p = d.sock();
    let t = tokio::spawn(async move { take(&p, ask("a", false, true)).await });
    tokio::time::sleep(LEASE - RETRY).await;
    drop(g);
    let Take::Busy(b) = t.await.unwrap() else {
        panic!("busy")
    };
    assert!(b.lent, "{b:?}");
    let l = h.sh.leased().expect("the wait lasts");
    let left = l.until.saturating_duration_since(Instant::now());
    assert!(left > LEASE - RETRY, "{left:?}");
    tokio::time::sleep(RETRY).await;
    let Take::Busy(b) = take(&d.sock(), ask("a", false, true)).await else {
        panic!("busy")
    };
    assert!(b.lent && conn(&h) == Link::Off, "{b:?}");
    let log = d.log();
    assert!(!log.contains("no longer waits"), "{log}");
    h.shutdown().await;
}

/// The window's end while its takeover waits for an answer gives the takeover up at once: its connection closes
/// before the host would answer, the end comes within its bound, and nothing is bound.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn end_in_answer() {
    let d = Dir::new("endans");
    let Role::Host(mut l) = endpoint::elect(&d.sock()).await.unwrap() else {
        panic!("it hosts")
    };
    let (tx, rx) = tokio::sync::oneshot::channel();
    let host = tokio::spawn(async move {
        let (r, mut w) = l.accept().await.unwrap();
        let mut r = BufReader::new(r);
        let mut s = String::new();
        r.read_line(&mut s).await.unwrap();
        let _ = tx.send(());
        let mut b = String::new();
        let eof = tokio::time::timeout(Duration::from_secs(2), r.read_line(&mut b)).await;
        let gave_up = matches!(eof, Ok(Ok(0)));
        if !gave_up {
            let a = r#"{"jsonrpc":"2.0","id":1,"result":{"state":"yielding","stops":{"downloads":0,"camera":false}}}"#;
            let _ = w.write_all(format!("{a}\n").as_bytes()).await;
            tokio::time::sleep(Duration::from_millis(100)).await;
        }
        drop(l);
        drop(w);
        gave_up
    });
    let w = Win::new(&d, false).await;
    let hs = start(&d, &w);
    rx.await.unwrap();
    tokio::time::sleep(Duration::from_millis(300)).await;
    let (done, took) = end(hs, Duration::from_secs(1)).await;
    assert!(done && took < Duration::from_millis(1500), "{took:?}");
    assert!(
        host.await.unwrap(),
        "its connection closed before an answer"
    );
    tokio::time::sleep(Duration::from_millis(300)).await;
    assert!(!d.sock().exists(), "nothing bound");
}

/// A host at the dir's endpoint that reads each connection's line and closes it without an answer, its listener kept:
/// how many yields it read.
async fn dropping(d: &Dir) -> Arc<AtomicUsize> {
    let Role::Host(mut l) = endpoint::elect(&d.sock()).await.unwrap() else {
        panic!("it hosts")
    };
    let n = Arc::new(AtomicUsize::new(0));
    let n2 = n.clone();
    tokio::spawn(async move {
        // a look's probe may be gone before it is accepted (an error): the next one
        loop {
            let Ok((r, w)) = l.accept().await else {
                continue;
            };
            let n = n2.clone();
            tokio::spawn(async move {
                let mut s = String::new();
                let _ = BufReader::new(r).read_line(&mut s).await;
                if s.contains("x5desk/yield") {
                    n.fetch_add(1, SeqCst);
                }
                drop(w)
            });
        }
    });
    n
}

/// A host that closes the connection on the yield without an answer while its socket still takes connections: no
/// failure but [`Take::Dropped`] after three tries, and the window stays a client that asks again.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn dropped() {
    let d = Dir::new("drop");
    let n = dropping(&d).await;
    let t = take(&d.sock(), ask("a", false, false)).await;
    assert!(matches!(t, Take::Dropped), "{t:?}");
    assert_eq!(n.load(SeqCst), 3);
    let w = Win::new(&d, false).await;
    let hs = start(&d, &w);
    let client = || {
        hs.state()
            == HostSt::Client {
                why: DROPPED.into(),
            }
    };
    assert!(until(10.0, client).await, "{:?}", hs.state());
    assert!(
        until(AGAIN.as_secs_f64() + 5.0, || n.load(SeqCst) >= 7).await,
        "asked again: {}",
        n.load(SeqCst)
    );
    let (done, _) = end(hs, END).await;
    assert!(done);
}

/// The window lets go of the election's lock once it held it for `HOLD`, also across hosts that drop the yield: an
/// elector waiting meanwhile is not stalled longer.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn hold_tries() {
    let d = Dir::new("holdt");
    dropping(&d).await;
    let p = d.sock();
    let t0 = Instant::now();
    let w = tokio::spawn(async move { take(&p, ask("a", false, false)).await });
    tokio::time::sleep(Duration::from_millis(300)).await;
    let Role::Proxy(..) = endpoint::elect(&d.sock()).await.unwrap() else {
        panic!("a proxy of the host")
    };
    let e = t0.elapsed();
    assert!(
        e < endpoint::HOLD + Duration::from_millis(500),
        "the lock held past {:?}: {e:?}",
        endpoint::HOLD
    );
    let t = w.await.unwrap();
    assert!(matches!(t, Take::Dropped), "{t:?}");
}

/// A socket that still takes connections a moment after the yielding host's connection ended is another host's: the
/// window looks at the socket again under the lock and asks that one in turn.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn asked_in_turn() {
    let d = Dir::new("turn");
    let Role::Host(mut l) = endpoint::elect(&d.sock()).await.unwrap() else {
        panic!("it hosts")
    };
    let n = Arc::new(AtomicUsize::new(0));
    let n2 = n.clone();
    tokio::spawn(async move {
        loop {
            let Ok((r, mut w)) = l.accept().await else {
                continue;
            };
            let n = n2.clone();
            tokio::spawn(async move {
                let mut s = String::new();
                let _ = BufReader::new(r).read_line(&mut s).await;
                if !s.contains("x5desk/yield") {
                    return;
                }
                let a = match n.fetch_add(1, SeqCst) {
                    0 => {
                        json!({ "state": "yielding", "stops": { "downloads": 0, "camera": false } })
                    }
                    _ => json!({ "state": "refused", "why": "x" }),
                };
                let m = json!({ "jsonrpc": "2.0", "id": 1, "result": a });
                let _ = w.write_all(format!("{m}\n").as_bytes()).await;
            });
        }
    });
    let t = take(&d.sock(), ask("a", false, false)).await;
    assert!(matches!(&t, Take::Refused { why } if why == "x"), "{t:?}");
    assert_eq!(n.load(SeqCst), 2);
}

/// Ended on a runtime's thread (an async caller, a drop inside a task): no panic (tokio ends no runtime there), and
/// the end comes within its bound all the same.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn end_in_runtime() {
    let d = Dir::new("endrt");
    let w = Win::new(&d, false).await;
    let hosting = |hs: &Hosting| matches!(hs.state(), HostSt::Hosting { .. });
    let hs = start(&d, &w);
    assert!(until(10.0, || hosting(&hs)).await, "{:?}", hs.state());
    let t = Instant::now();
    assert!(hs.end_blocking(END), "{:?}", t.elapsed());
    assert!(!d.sock().exists());
    let hs = start(&d, &w);
    assert!(until(10.0, || hosting(&hs)).await, "{:?}", hs.state());
    drop(hs);
    assert!(!d.sock().exists());
}

/// Camera calls already in line for the camera's turn behind a lend send nothing once it comes: refused (the camera
/// lent), the host stays off.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn lent_queued() {
    let d = Dir::new("lentq");
    let f = fake();
    *f.gpu.lock().unwrap() = GpuSt::Ready(info());
    let h = headless(&d, Some(&f)).await;
    let c = Arc::new(client(&h).await);
    call(&c, "camera_connect", json!({})).await.unwrap();
    export(&c, &d, &f).await;
    let g = h.sh.act.lock().await;
    let p = d.sock();
    let t = tokio::spawn(async move { take(&p, ask("a", false, true)).await });
    assert!(until(5.0, || d.log().contains("window waits to take over")).await);
    tokio::time::sleep(Duration::from_millis(100)).await;
    // past their calls' own look (nothing lent yet), then in line behind the lend
    let mut q = vec![];
    for (n, a) in [
        ("camera_connect", json!({})),
        ("capture_mode", json!({ "mode": "VIDEO_NORMAL" })),
    ] {
        let c = c.clone();
        q.push((n, tokio::spawn(async move { call(&c, n, a).await })));
        tokio::time::sleep(Duration::from_millis(100)).await;
    }
    drop(g);
    let Take::Busy(b) = t.await.unwrap() else {
        panic!("busy")
    };
    assert!(b.lent, "{b:?}");
    for (n, x) in q {
        let e = x.await.unwrap().unwrap_err();
        assert!(e.contains(LENT), "{n}: {e}");
    }
    tokio::time::sleep(Duration::from_millis(500)).await;
    assert_eq!(conn(&h), Link::Off, "not connected again");
    h.shutdown().await;
}

/// A camera write in line for the camera's turn when the host yields sends nothing once its turn comes.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn yield_queued() {
    let d = Dir::new("yldq");
    let h = headless(&d, None).await;
    let c = Arc::new(client(&h).await);
    call(&c, "camera_connect", json!({})).await.unwrap();
    let g = h.sh.act.lock().await;
    let c2 = c.clone();
    let q =
        tokio::spawn(
            async move { call(&c2, "capture_mode", json!({ "mode": "VIDEO_NORMAL" })).await },
        );
    tokio::time::sleep(Duration::from_millis(200)).await;
    let a = raw_yield(&d.sock()).await;
    assert_eq!(a["state"], "yielding", "{a}");
    let n = h.sim().unwrap().fake.lock().unwrap().log.len();
    drop(g);
    let e = q.await.unwrap().unwrap_err();
    assert!(e.contains(SHUTTING), "{e}");
    let m = h.sim().unwrap().fake.lock().unwrap().log.len();
    assert_eq!(m, n, "nothing sent to the camera");
    h.shutdown().await;
}

/// Agents paused before the window hosts stay paused once it does.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn paused_before() {
    let d = Dir::new("pbef");
    let l = std::fs::OpenOptions::new()
        .read(true)
        .write(true)
        .create(true)
        .truncate(false)
        .open(d.0.join("s.lock"))
        .unwrap();
    l.lock().unwrap();
    let w = Win::new(&d, false).await;
    let hs = start(&d, &w);
    tokio::time::sleep(Duration::from_millis(200)).await;
    assert_eq!(hs.state(), HostSt::Starting);
    hs.pause(true);
    drop(l);
    let hosting = || matches!(hs.state(), HostSt::Hosting { .. });
    assert!(until(10.0, hosting).await, "{:?}", hs.state());
    let s = tokio::net::UnixStream::connect(d.sock()).await.unwrap();
    let a = ().serve(s).await.unwrap();
    let e = call(&a, "album_list", json!({})).await.unwrap_err();
    assert!(e.contains("paused agents"), "{e}");
    call(&a, "status", json!({})).await.unwrap();
    assert!(hs.paused());
    drop(a);
    let (done, _) = end(hs, END).await;
    assert!(done);
}

/// The window's own connect after a lend fails (the camera still in use: nothing retries it), so once the window
/// hosts its own connect goes again, with the clock.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn lent_refused() {
    let d = Dir::new("lref");
    let f = fake();
    *f.gpu.lock().unwrap() = GpuSt::Ready(info());
    let h = headless(&d, Some(&f)).await;
    let c = client(&h).await;
    call(&c, "camera_connect", json!({})).await.unwrap();
    export(&c, &d, &f).await;
    let w = Win::new(&d, true).await;
    w.sim.held.store(true, SeqCst);
    let hs = start(&d, &w);
    let lent = || matches!(hs.state(), HostSt::Waiting { busy } if busy.lent);
    assert!(until(10.0, lent).await, "{:?}", hs.state());
    tokio::time::sleep(RETRY * 3).await;
    assert_eq!(w.conn(), Link::Off, "its connect refused");
    w.sim.held.store(false, SeqCst);
    hs.take_now();
    let hosting = || matches!(hs.state(), HostSt::Hosting { .. });
    assert!(until(30.0, hosting).await, "{:?}", hs.state());
    assert!(
        until(10.0, || w.conn() == Link::On).await,
        "the window connected once it hosts"
    );
    assert!(until(5.0, || clocked(&w.sim)).await, "with the clock");
    let (done, _) = end(hs, END).await;
    assert!(done);
}

/// A lend that gave up waiting for a camera write (the camera kept) answers [`ACT`] after the wait began: the wait
/// counts from the answer, so the window's next ask on time finds it its own still.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn lease_at_answer() {
    assert!(
        ACT < LEASE && LEASE < ACT + RETRY,
        "the test needs {ACT:?} < {LEASE:?} < ACT + RETRY"
    );
    let d = Dir::new("lans");
    let f = fake();
    *f.gpu.lock().unwrap() = GpuSt::Ready(info());
    let h = headless(&d, Some(&f)).await;
    let c = client(&h).await;
    call(&c, "camera_connect", json!({})).await.unwrap();
    export(&c, &d, &f).await;
    let g = h.sh.act.lock().await;
    let Take::Busy(b) = take(&d.sock(), ask("a", false, true)).await else {
        panic!("busy")
    };
    assert!(!b.lent, "the lend gave up: {b:?}");
    drop(g);
    tokio::time::sleep(RETRY).await;
    let Take::Busy(b) = take(&d.sock(), ask("a", false, true)).await else {
        panic!("busy")
    };
    assert!(b.lent, "{b:?}");
    let log = d.log();
    assert!(!log.contains("no longer waits"), "{log}");
    assert_eq!(
        log.matches("window waits to take over once").count(),
        1,
        "{log}"
    );
    h.shutdown().await;
}

/// A host whose start failed after it bound drops the yield's connection a moment before its listener: the window
/// waits for its socket to refuse connections and binds, asking it no more.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn stale_late() {
    let d = Dir::new("stlate");
    let Role::Host(mut l) = endpoint::elect(&d.sock()).await.unwrap() else {
        panic!("it hosts")
    };
    let n = Arc::new(AtomicUsize::new(0));
    let n2 = n.clone();
    tokio::spawn(async move {
        let end = tokio::time::sleep(Duration::from_millis(300));
        tokio::pin!(end);
        loop {
            let (r, w) = tokio::select! {
                _ = &mut end => break,
                r = l.accept() => match r {
                    Ok(c) => c,
                    Err(_) => continue,
                },
            };
            let n = n2.clone();
            tokio::spawn(async move {
                let mut s = String::new();
                let _ = BufReader::new(r).read_line(&mut s).await;
                if s.contains("x5desk/yield") {
                    n.fetch_add(1, SeqCst);
                }
                drop(w)
            });
        }
        drop(l)
    });
    let t = take(&d.sock(), ask("a", false, false)).await;
    assert!(matches!(t, Take::Bound(_)), "{t:?}");
    assert_eq!(n.load(SeqCst), 1, "asked once");
}

/// A trim that never returns (a burn call stuck in a GPU driver holds what it waits for) does not hold the front whose
/// host yielded: it elects again, proxies to the window and its client is answered there.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn trim_stuck() {
    let d = Dir::new("trims");
    let f = fake();
    // never opened: its sender's drop at the test's end lets the trim's thread go
    let (_gate, rx) = mpsc::channel::<()>();
    *f.trim_gate.lock().unwrap() = Some(rx);
    let (mut c, stop, ft) = front(&d, opts(&d, Some(&f))).await;
    let mut notes = vec![];
    let st = c.status(&mut notes).await;
    assert_eq!(st["host"]["kind"], "headless", "{st}");
    let w = Win::new(&d, false).await;
    let hs = start(&d, &w);
    let hosting = || matches!(hs.state(), HostSt::Hosting { .. });
    assert!(until(30.0, hosting).await, "{:?}", hs.state());
    assert!(
        until(5.0, || f.trims.load(SeqCst) == 1).await,
        "the trim began"
    );
    let heard = |n: &[Value]| {
        n.iter()
            .any(|v| v["method"] == "notifications/tools/list_changed")
    };
    let t = Instant::now();
    while !heard(&notes) && t.elapsed() < Duration::from_secs(5) {
        if let Some(v) = c.next(0.5).await {
            notes.push(v)
        }
    }
    assert!(heard(&notes), "the front proxies to the window: {notes:?}");
    let st = c.status(&mut notes).await;
    assert_eq!(st["host"]["kind"], "window", "{st}");
    let (done, took) = end(hs, END).await;
    assert!(done, "{took:?}");
    stop.cancel();
    assert_eq!(ft.await.unwrap(), Ok(()));
}

/// The window's end while its host waits for the kept files (a host that ends holds their lock): the attach is
/// dropped at once, the socket going with it, and nothing takes the kept files once the other host lets go.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn end_in_attach() {
    let d = Dir::new("endatt");
    std::fs::create_dir_all(d.state()).unwrap();
    let kf = d.state().join("mcp-downloads.lock");
    let k = crate::config::lock_file(&kf).unwrap();
    k.lock().unwrap();
    let w = Win::new(&d, false).await;
    let hs = start(&d, &w);
    assert!(until(5.0, || d.sock().exists()).await, "bound");
    tokio::time::sleep(Duration::from_millis(200)).await;
    assert_eq!(hs.state(), HostSt::Starting, "waits for the kept files");
    hs.end_async();
    assert!(
        until(1.0, || !d.sock().exists()).await,
        "the socket went with the attach"
    );
    drop(k);
    tokio::time::sleep(Duration::from_millis(300)).await;
    let k = crate::config::lock_file(&kf).unwrap();
    assert!(k.try_lock().is_ok(), "no attach left took the kept files");
    drop(k);
    let (done, took) = end(hs, Duration::from_secs(1)).await;
    assert!(done && took < Duration::from_millis(1500), "{took:?}");
    assert!(!d.sock().exists());
}

/// A window whose camera is not plugged in for the app (as a disk) does not want it, its auto-connect on all the same:
/// a busy host keeps it, and once the window hosts no connect of the window's own goes.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn unplugged() {
    let d = Dir::new("unplug");
    let f = fake();
    *f.gpu.lock().unwrap() = GpuSt::Ready(info());
    let h = headless(&d, Some(&f)).await;
    let c = client(&h).await;
    call(&c, "camera_connect", json!({})).await.unwrap();
    export(&c, &d, &f).await;
    let w = Win::plugged(&d, true, Plug::Disk).await;
    let hs = start(&d, &w);
    let waits = || matches!(hs.state(), HostSt::Waiting { .. });
    assert!(until(10.0, waits).await, "{:?}", hs.state());
    tokio::time::sleep(RETRY * 3).await;
    assert!(
        matches!(hs.state(), HostSt::Waiting { busy } if !busy.lent),
        "{:?}",
        hs.state()
    );
    assert_eq!((conn(&h), w.conn()), (Link::On, Link::Off));
    hs.take_now();
    let hosting = || matches!(hs.state(), HostSt::Hosting { .. });
    assert!(until(30.0, hosting).await, "{:?}", hs.state());
    tokio::time::sleep(Duration::from_millis(500)).await;
    assert_eq!(w.conn(), Link::Off, "no connect of the window's own");
    assert!(!clocked(&w.sim));
    let (done, _) = end(hs, END).await;
    assert!(done);
}

/// A recording whose call passed its first look before the window's wait began, then waited for the camera's turn, is
/// refused once its turn comes: none starts while the window waits.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn lease_capture() {
    let d = Dir::new("lcap");
    let f = fake();
    *f.gpu.lock().unwrap() = GpuSt::Ready(info());
    let h = headless(&d, Some(&f)).await;
    let c = Arc::new(client(&h).await);
    call(&c, "camera_connect", json!({})).await.unwrap();
    call(&c, "capture_mode", json!({ "mode": "VIDEO_NORMAL" }))
        .await
        .unwrap();
    export(&c, &d, &f).await;
    let g = h.sh.act.lock().await;
    let c2 = c.clone();
    let rec =
        tokio::spawn(
            async move { call(&c2, "capture_record", json!({ "action": "start" })).await },
        );
    tokio::time::sleep(Duration::from_millis(200)).await;
    let Take::Busy(b) = take(&d.sock(), ask("a", false, false)).await else {
        panic!("busy")
    };
    assert!(!b.lent && b.recording.is_none(), "{b:?}");
    drop(g);
    let e = rec.await.unwrap().unwrap_err();
    assert!(e.contains(LEASED), "{e}");
    let starts = (h.sim().unwrap().fake.lock().unwrap().log.iter())
        .filter(|(_, c, _)| *c == code::START_RECORDING)
        .count();
    assert_eq!(starts, 0, "no recording started");
    h.shutdown().await;
}

/// A render whose call passed its first look before the host said it yields is refused where it reserves: none begins
/// once the host yields.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn yield_reserve() {
    let d = Dir::new("yresv");
    let f = fake();
    *f.gpu.lock().unwrap() = GpuSt::Ready(info());
    let h = headless(&d, Some(&f)).await;
    let c = Arc::new(client(&h).await);
    // the export held in the backend's check: the host idle meanwhile
    let (tx, rx) = mpsc::channel();
    *f.gate.lock().unwrap() = Some(rx);
    let (c2, p) = (c.clone(), d.0.join(REC).display().to_string());
    let r = tokio::spawn(async move { call(&c2, "export", json!({ "path": p })).await });
    assert!(until(5.0, || f.checks.load(SeqCst) > 0).await);
    // its serving kept on (a camera write in flight) while the export goes on
    let g = h.sh.act.lock().await;
    let a = raw_yield(&d.sock()).await;
    assert_eq!(a["state"], "yielding", "{a}");
    tx.send(()).unwrap();
    let e = r.await.unwrap().unwrap_err();
    assert!(e.contains(YIELDING), "{e}");
    assert!(f.runs.lock().unwrap().is_empty(), "no render");
    drop(g);
    assert!(until(5.0, || h.is_closed()).await);
}

/// Hosting's wrappers of its host's methods: their defaults before it hosts; then an agent's export and recording
/// through the window's host as Activity reads them, the recording's stop and the window's Stop.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn wraps() {
    let d = Dir::new("wraps");
    let f = fake();
    *f.gpu.lock().unwrap() = GpuSt::Ready(info());
    let l = std::fs::OpenOptions::new()
        .read(true)
        .write(true)
        .create(true)
        .truncate(false)
        .open(d.0.join("s.lock"))
        .unwrap();
    l.lock().unwrap();
    let w = Win::new(&d, false).await;
    let o = Opts {
        allow: vec![d.0.clone()],
        backend: Backend {
            render: Some(f.clone() as Arc<dyn Render>),
        },
        ..wopts(&d)
    };
    std::fs::create_dir_all(d.state().join("agent")).unwrap();
    let hs = Hosting::start(o, w.attach(), d.sock()).unwrap();
    tokio::time::sleep(Duration::from_millis(200)).await;
    assert_eq!(hs.state(), HostSt::Starting);
    assert!(hs.unfinished().is_empty() && hs.calls().is_empty());
    assert_eq!((hs.memory(), hs.recording()), (None, None));
    assert_eq!((hs.stop_jobs(), hs.stop_own()), (0, None));
    drop(l);
    let hosting = || matches!(hs.state(), HostSt::Hosting { .. });
    assert!(until(10.0, hosting).await, "{:?}", hs.state());
    let s = tokio::net::UnixStream::connect(d.sock()).await.unwrap();
    let a = ().serve(s).await.unwrap();
    let j = export(&a, &d, &f).await;
    call(&a, "camera_connect", json!({})).await.unwrap();
    call(&a, "capture_mode", json!({ "mode": "VIDEO_NORMAL" }))
        .await
        .unwrap();
    call(&a, "capture_record", json!({ "action": "start" }))
        .await
        .unwrap();
    let h = hs.host().unwrap();
    assert!(until(5.0, || h.with(crate::host::capturing)).await);
    let u = hs.unfinished();
    let rs: Vec<&str> = u.renders.iter().map(|r| r.0.as_str()).collect();
    assert_eq!(rs, [j.as_str()]);
    assert!(u.recording.is_some() && hs.recording().is_some());
    let calls = hs.calls();
    assert!(
        calls.iter().any(|(_, l)| l.contains(" export ")),
        "{calls:?}"
    );
    assert_eq!(hs.memory(), None, "the kept files the window's host's");
    let r = tokio::task::block_in_place(|| hs.stop_own());
    assert!(
        r.as_deref()
            .is_some_and(|l| l.starts_with("stopped the recording this host started")),
        "{r:?}"
    );
    assert!(hs.recording().is_none());
    assert_eq!(hs.stop_jobs(), 1);
    assert!(f.run(0).stop.load(SeqCst), "the render told to stop");
    drop(a);
    let (done, _) = end(hs, END).await;
    assert!(done);
}

/// A camera write that never ends does not keep a host that yields serving: it ends after [`ACT`] all the same.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn yield_act() {
    let d = Dir::new("yact");
    let h = headless(&d, None).await;
    let g = h.sh.act.lock().await;
    let t = Instant::now();
    let a = raw_yield(&d.sock()).await;
    assert_eq!(a["state"], "yielding", "{a}");
    assert!(
        until(ACT.as_secs_f64() + 1.0, || h.is_closed()).await,
        "its serving ended, the write still in flight"
    );
    assert!(t.elapsed() >= ACT, "it waited: {:?}", t.elapsed());
    drop(g);
}

/// A host that says it yields but does not end: the window binds nothing, stays a client and says why.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn yield_stuck() {
    let d = Dir::new("ystuck");
    let Role::Host(mut l) = endpoint::elect(&d.sock()).await.unwrap() else {
        panic!("it hosts")
    };
    tokio::spawn(async move {
        loop {
            let Ok((r, mut w)) = l.accept().await else {
                continue;
            };
            tokio::spawn(async move {
                let mut r = BufReader::new(r);
                let mut s = String::new();
                let _ = r.read_line(&mut s).await;
                if s.contains("x5desk/yield") {
                    let a = json!({ "state": "yielding", "stops": { "downloads": 0, "camera": false } });
                    let m = json!({ "jsonrpc": "2.0", "id": 1, "result": a });
                    let _ = w.write_all(format!("{m}\n").as_bytes()).await;
                }
                // the connection kept open
                tokio::time::sleep(Duration::from_secs(60)).await;
                drop((r, w))
            });
        }
    });
    let t = take(&d.sock(), ask("a", false, false)).await;
    assert!(matches!(t, Take::Silent { yielded: true }), "{t:?}");
    let w = Win::new(&d, false).await;
    let hs = start(&d, &w);
    let stuck = || matches!(hs.state(), HostSt::Client { why } if why.contains("did not end"));
    assert!(
        until(endpoint::POLL.as_secs_f64() + 3.0, stuck).await,
        "{:?}",
        hs.state()
    );
    let (done, _) = end(hs, END).await;
    assert!(done);
}
