//! x5desk's window hosting agents end to end (unix): the real binary's window under the test hook with
//! `X5DESK_MCP_ENDPOINT` on a socket in a temp dir, its camera mcp's simulated X5 (`msim=<dir>`, one camera with the
//! `x5desk mcp --sim` processes given `X5DESK_TEST=mcp-sim-dir=<dir>`: its `usb.lock`, its `camera.log`), its agents'
//! files and tiers file in `agents=<dir>`, closed by the hook's `close=<file>`. Home, config, cache, data, runtime and
//! temp dirs point into the temp dir (on macOS `CFFIXED_USER_HOME` too); no real camera, no user's endpoint. Clients
//! are `x5desk mcp --sim` processes driven over stdio with JSON-RPC lines (2025-11-25, and 2026-07-28 with `_meta`):
//! - `hosts`: `status.host.kind` is `window` for both; the window's own connect, the only one with the clock (an
//!   agent's connect sets none); `album_download` into the agent folder over the window's lane; `capture_mode` through
//!   its capture worker; a `render_still` on synth runs in a `render-worker` child of the window (its pid in the log,
//!   the window alive, no GPU error of its own); its Library and Exports untouched; closed by the hook while an
//!   agent's export runs: exit 0, the endpoint handed back (the socket a new one), a front hosts headless within the
//!   bound, the export settled as the window's close, the worker gone.
//! - `takeover`: the window starts while a headless `--sim` host on the same dir hosts and holds the camera: it takes
//!   over, the headless front proxies to it, one connect of the window's (the clock set), no refusal said.
//! - `sigterm`: SIGTERM to the window mid-export (the crash path), holding the camera: of two fronts one finds its
//!   socket stale and hosts headless, the other proxies to it; the export the window's worker ran is settled as its
//!   host's leaving it, the worker gone, `usb.lock` free.
//! - `split`: another `x5desk mcp` on another endpoint holds the camera: the window refuses to host and says why.
//! - `splitkept`: the same with the kept files shared (Linux's split: two XDG_RUNTIME_DIRs, one XDG_CONFIG_HOME): the
//!   window waits for them, keeps its own in memory and refuses; the other host's jobs and files untouched.
//! - `activity`: Activity's connection reaches the window's host: its reading shows an agent's export running, and its
//!   Cancel (the hook's `acancel`) cancels it there.
//! - `actown`: that connection is the window's own (client `window`): with every tier off Activity still reads the
//!   export and cancels it (the hook's `acancel=<file>`, once the tiers are off); its reading is not logged and it
//!   never connects over the endpoint.
//! - `actswitch`: while a headless host on the same dir runs an agent's export (the window waits), Activity reads and
//!   cancels it over the endpoint; the window then takes over and Activity reads and cancels the next export over the
//!   window's own connection, the window not restarted.
//! - `card`: Settings' AI agents' line on the window's hosting (said on stderr under the hook): hosting with its
//!   agents counted, a second window, an older `x5desk mcp` (a host the test plays), the split endpoint.
//! - `second`: a second window on the endpoint stays a client and says why; its own camera auto-connects.
//! - `noep`: the hook without `X5DESK_MCP_ENDPOINT`: nobody hosts, the camera auto-connects at once.
//! - `uses`: the window uses its camera's session (the Camera place with its live preview asked for; the Camera place
//!   alone; an output on the preview alone): an agent's camera_release leaves it.
//! - `encoding`: the window's user's export runs (begun once the render worker is warm, on the window's `--gpu` pick):
//!   an agent's export is held back until it ended.
//! - `tiers`: the tiers are `<agents>/mcp`'s: none lists no tools, `read` its tools alone; closed with no client, its
//!   socket is gone.
//! - `lost`: the lost GPU alert's restart (`on_exit`) and egui's panic on a lost device (the window's drop) each end
//!   the hosting, an agent's export settled as the window's close; a window started again takes over.
//!
//! Not libtest (`harness = false`), as the Syphon test: the cases run one after another (each opens the GPU: a window
//! and a render worker), and where no display exists (no GUI session on macOS, no `DISPLAY` on Linux) it says so and
//! passes. It reads libtest's arguments as one test named `window` would ([`wanted`]); `X5_WINDOW_CASES=<name>,…` runs
//! those cases only.

fn main() {
    if !wanted(std::env::args().skip(1).collect()) {
        return;
    }
    #[cfg(not(unix))]
    println!("window: unix only (the window hosts agents on unix)");
    #[cfg(unix)]
    unix::main()
}

/// Whether libtest's arguments `a` run a test named `window`: not with a filter it doesn't hold (`--exact`: isn't),
/// one it holds after `--skip`, or `--ignored`; `--list` answered as libtest does (none with `--ignored`), not run.
fn wanted(a: Vec<String>) -> bool {
    let exact = a.iter().any(|x| x == "--exact");
    let hit = |f: &str| {
        if exact {
            f == "window"
        } else {
            "window".contains(f)
        }
    };
    let (mut free, mut skip, mut list, mut ignored) = (vec![], vec![], false, false);
    let mut it = a.iter();
    while let Some(x) = it.next() {
        match x.as_str() {
            "--list" => list = true,
            "--ignored" => ignored = true,
            "--skip" => skip.extend(it.next()),
            // libtest's options that take a value
            "--test-threads" | "--logfile" | "--format" | "--color" | "--shuffle-seed" | "-Z" => {
                it.next();
            }
            x if x.starts_with('-') => {}
            x => free.push(x),
        }
    }
    let run = !ignored
        && (free.is_empty() || free.iter().any(|f| hit(f)))
        && !skip.iter().any(|s| hit(s));
    if list {
        if run {
            println!("window: test");
        }
        return false;
    }
    run
}

#[cfg(unix)]
mod unix {
    use serde_json::{Value, json};
    use std::{
        io::{BufRead, BufReader, Read, Write},
        os::unix::fs::{MetadataExt, PermissionsExt},
        path::{Path, PathBuf},
        process::{Child, ChildStdin, Command, Stdio},
        sync::{Arc, Mutex, mpsc},
        time::{Duration, Instant},
    };

    /// The bound the window's end has (`mcp::window::END`), with the exit's own wait (`ENDING`, 5 s) after it.
    const END: Duration = Duration::from_secs(7 + 5 + 3);

    pub fn main() {
        if let Some(why) = no_display() {
            println!("window: skipped: {why}");
            return;
        }
        let t0 = Instant::now();
        // `X5_WINDOW_CASES=<name>,…`: those cases only
        let only = std::env::var("X5_WINDOW_CASES").ok();
        let want = |n: &str| only.as_deref().is_none_or(|o| o.split(',').any(|x| x == n));
        for (name, f) in [
            ("hosts", hosts as fn()),
            ("takeover", takeover),
            ("sigterm", sigterm),
            ("split", split),
            ("splitkept", split_kept),
            ("activity", activity),
            ("actown", act_own),
            ("actswitch", act_switch),
            ("card", card),
            ("second", second),
            ("noep", noep),
            ("uses", uses),
            ("encoding", encoding),
            ("tiers", tiers),
            ("lost", lost),
        ] {
            if !want(name) {
                continue;
            }
            let t = Instant::now();
            f();
            println!(
                "window: {name}: passed in {:.1} s",
                t.elapsed().as_secs_f64()
            );
        }
        println!("window: passed in {:.1} s", t0.elapsed().as_secs_f64());
    }

    /// Why no window can open here, if none can: macOS without a GUI session (`CGSessionCopyCurrentDictionary` gives
    /// none, as over ssh), Linux without `DISPLAY` (X11 or XWayland; the window runs with `WAYLAND_DISPLAY` removed).
    fn no_display() -> Option<String> {
        #[cfg(target_os = "macos")]
        {
            #[link(name = "CoreGraphics", kind = "framework")]
            unsafe extern "C" {
                fn CGSessionCopyCurrentDictionary() -> *const std::ffi::c_void;
            }
            #[link(name = "CoreFoundation", kind = "framework")]
            unsafe extern "C" {
                fn CFRelease(cf: *const std::ffi::c_void);
            }
            // SAFETY: the call takes nothing and returns an owned dictionary or null; a non-null one is released once
            let d = unsafe { CGSessionCopyCurrentDictionary() };
            if d.is_null() {
                return Some("no GUI session (not logged in at the console, or over ssh)".into());
            }
            // SAFETY: `d` is the owned, non-null dictionary the call above returned
            unsafe { CFRelease(d) };
            None
        }
        #[cfg(not(target_os = "macos"))]
        match std::env::var_os("DISPLAY").filter(|d| !d.is_empty()) {
            Some(_) => None,
            None => Some("no DISPLAY (X11 or XWayland)".into()),
        }
    }

    /// When the case began, for what it prints.
    fn secs(t: Instant) -> String {
        format!("{:.1} s", t.elapsed().as_secs_f64())
    }

    /// A case's temp dir: the dirs the processes take for home, config, cache, data, runtime and temp, the agents'
    /// and simulated camera's dir `d` (`agents=`, `msim=`, `mcp-sim-dir=`) and endpoints; removed when it drops.
    struct Tmp {
        t: PathBuf,
        d: PathBuf,
    }

    impl Tmp {
        fn new(name: &str) -> Tmp {
            let t = std::env::temp_dir().join(format!("x5win-{name}-{}", std::process::id()));
            let _ = std::fs::remove_dir_all(&t);
            for s in ["home", "cfg", "cache", "data", "tmp", "run", "d"] {
                std::fs::create_dir_all(t.join(s)).unwrap();
            }
            std::fs::set_permissions(t.join("run"), std::fs::Permissions::from_mode(0o700))
                .unwrap();
            let d = t.join("d");
            std::fs::write(d.join("mcp"), "tiers = read,local,camera\n").unwrap();
            let x = Tmp { t, d };
            assert!(
                x.sock("e1").as_os_str().len() < 100,
                "{}: too long for sun_path",
                x.sock("e1").display()
            );
            x
        }

        /// An endpoint of the case.
        fn sock(&self, n: &str) -> PathBuf {
            self.t.join(format!("{n}.sock"))
        }

        /// `x5desk` with the case's dirs and endpoint `ep`; its `X5DESK_TEST` `test`.
        fn cmd(&self, ep: &Path, test: &str) -> Command {
            let mut c = Command::new(env!("CARGO_BIN_EXE_x5desk"));
            c.env("X5DESK_MCP_ENDPOINT", ep)
                .env("X5DESK_TEST", test)
                .env("HOME", self.t.join("home"))
                .env("CFFIXED_USER_HOME", self.t.join("home"))
                .env("XDG_CONFIG_HOME", self.t.join("cfg"))
                .env("XDG_CACHE_HOME", self.t.join("cache"))
                .env("XDG_DATA_HOME", self.t.join("data"))
                .env("XDG_RUNTIME_DIR", self.t.join("run"))
                .env("TMPDIR", self.t.join("tmp"))
                .env("X5DESK_MCP_TIERS", "read,local,camera")
                .env_remove("X5DESK_SHOT")
                .env_remove("X5DESK_SHOT_AFTER")
                .env_remove("WAYLAND_DISPLAY")
                .env_remove("X5_CAMERA")
                .env_remove("X5_CAMERA_AGENT")
                .env_remove("X5_OBS");
            c
        }

        /// The window on endpoint `ep`, its agents' dir `agents`, its camera the simulated one in `cam`, closed once
        /// `<agents>/close` exists; its stdout and stderr in `<t>/<name>.log`.
        fn window(&self, name: &str, ep: &Path, agents: &Path, cam: &Path) -> Win {
            self.window_with(name, ep, agents, cam, "")
        }

        /// [`Tmp::window`] with more of the hook's tokens (`more`, after a comma).
        fn window_with(&self, name: &str, ep: &Path, agents: &Path, cam: &Path, more: &str) -> Win {
            self.window_at(name, Some(ep), agents, cam, more, &[])
        }

        /// [`Tmp::window_with`] on endpoint `ep` (none: without `X5DESK_MCP_ENDPOINT`), the files `args` opened.
        fn window_at(
            &self,
            name: &str,
            ep: Option<&Path>,
            agents: &Path,
            cam: &Path,
            more: &str,
            args: &[&Path],
        ) -> Win {
            let test = format!(
                "agents={},msim={},close={}{more}",
                agents.display(),
                cam.display(),
                agents.join("close").display()
            );
            let log = self.t.join(format!("{name}.log"));
            let f = std::fs::File::create(&log).unwrap();
            let mut c = self.cmd(ep.unwrap_or(Path::new("")), &test);
            if ep.is_none() {
                c.env_remove("X5DESK_MCP_ENDPOINT");
            }
            let c = c
                .args(args)
                .stdin(Stdio::null())
                .stdout(f.try_clone().unwrap())
                .stderr(f)
                .spawn()
                .unwrap();
            println!("  window {name}: pid {}", c.id());
            Win {
                c,
                log,
                close: agents.join("close"),
            }
        }

        /// `x5desk mcp --sim` on endpoint `ep`, its simulated camera and kept files in `cam` (`mcp-sim-dir=`), a
        /// 2025-11-25 client unless `modern`.
        fn mcp(&self, ep: &Path, cam: &Path, modern: bool) -> Kid {
            let mut c = self.cmd(ep, &format!("mcp-sim-dir={}", cam.display()));
            c.args(["mcp", "--sim"]);
            let mut k = Kid::spawn(c);
            k.modern = modern;
            if !modern {
                k.init();
            }
            k
        }

        /// A case's dir for a second window's agents' and camera dirs, its tiers file as `d`'s.
        fn dir(&self, n: &str) -> PathBuf {
            let d = self.t.join(n);
            std::fs::create_dir_all(&d).unwrap();
            std::fs::write(d.join("mcp"), "tiers = read,local,camera\n").unwrap();
            d
        }

        /// Sockets under the case's dirs.
        fn sockets(&self) -> Vec<PathBuf> {
            fn walk(d: &Path, v: &mut Vec<PathBuf>) {
                for e in std::fs::read_dir(d).into_iter().flatten().flatten() {
                    let (p, t) = (e.path(), e.file_type().unwrap());
                    if t.is_dir() {
                        walk(&p, v)
                    } else if std::os::unix::fs::FileTypeExt::is_socket(&t) {
                        v.push(p)
                    }
                }
            }
            let mut v = vec![];
            walk(&self.t, &mut v);
            v
        }

        /// Files under the home dir that a download or an export makes (the window's Library and Exports folders).
        fn media(&self) -> Vec<PathBuf> {
            fn walk(d: &Path, v: &mut Vec<PathBuf>) {
                for e in std::fs::read_dir(d).into_iter().flatten().flatten() {
                    let p = e.path();
                    if p.is_dir() {
                        walk(&p, v)
                    } else if (p.extension().and_then(|e| e.to_str()))
                        .is_some_and(|e| ["insv", "lrv", "jpg", "mp4", "part"].contains(&e))
                    {
                        v.push(p)
                    }
                }
            }
            let mut v = vec![];
            walk(&self.t.join("home"), &mut v);
            v
        }
    }

    impl Drop for Tmp {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.t);
        }
    }

    /// The window process: killed and reaped when it drops (also when a check fails); its output in `log`.
    struct Win {
        c: Child,
        log: PathBuf,
        close: PathBuf,
    }

    impl Win {
        fn pid(&self) -> u32 {
            self.c.id()
        }

        fn out(&self) -> String {
            std::fs::read_to_string(&self.log).unwrap_or_default()
        }

        /// Its output once it holds `s` (up to `secs`).
        fn said(&self, s: &str, secs: f64) -> String {
            let end = Instant::now() + Duration::from_secs_f64(secs);
            loop {
                let o = self.out();
                if o.contains(s) {
                    return o;
                }
                assert!(
                    Instant::now() < end,
                    "no {s:?} in the window's output:\n{o}"
                );
                std::thread::sleep(Duration::from_millis(50))
            }
        }

        fn alive(&mut self) -> bool {
            self.c.try_wait().unwrap().is_none()
        }

        /// Closed by the hook (`close=`): its exit status within `END`; the file gone again (for a window started next
        /// on the dir).
        fn close(&mut self) -> std::process::ExitStatus {
            std::fs::write(&self.close, b"").unwrap();
            let s = self.wait(END);
            let _ = std::fs::remove_file(&self.close);
            s
        }

        fn wait(&mut self, d: Duration) -> std::process::ExitStatus {
            let end = Instant::now() + d;
            loop {
                if let Some(s) = self.c.try_wait().unwrap() {
                    return s;
                }
                assert!(
                    Instant::now() < end,
                    "the window still runs:\n{}",
                    self.out()
                );
                std::thread::sleep(Duration::from_millis(50))
            }
        }
    }

    impl Drop for Win {
        fn drop(&mut self) {
            let _ = self.c.kill();
            let _ = self.c.wait();
            // a check failed: what it said
            if std::thread::panicking() {
                println!("--- window {} ---\n{}", self.pid(), self.out());
            }
        }
    }

    /// A running `x5desk mcp`: killed and reaped when it drops.
    struct Kid {
        c: Child,
        stdin: Option<ChildStdin>,
        out: mpsc::Receiver<String>,
        err: Arc<Mutex<String>>,
        next: u64,
        /// a 2026-07-28 client: no handshake, its version and capabilities in every request's `_meta`
        modern: bool,
    }

    impl Drop for Kid {
        fn drop(&mut self) {
            let _ = self.c.kill();
            let _ = self.c.wait();
        }
    }

    impl Kid {
        fn spawn(mut c: Command) -> Kid {
            c.stdin(Stdio::piped())
                .stdout(Stdio::piped())
                .stderr(Stdio::piped());
            let mut c = c.spawn().unwrap();
            let (tx, out) = mpsc::channel();
            let o = c.stdout.take().unwrap();
            std::thread::spawn(move || {
                for l in BufReader::new(o).lines() {
                    let Ok(l) = l else { break };
                    let _ = tx.send(l);
                }
            });
            let err = Arc::new(Mutex::new(String::new()));
            let (mut e, ee) = (c.stderr.take().unwrap(), err.clone());
            std::thread::spawn(move || {
                let mut b = [0; 4096];
                while let Ok(n @ 1..) = e.read(&mut b) {
                    ee.lock()
                        .unwrap()
                        .push_str(&String::from_utf8_lossy(&b[..n]));
                }
            });
            Kid {
                stdin: c.stdin.take(),
                c,
                out,
                err,
                next: 0,
                modern: false,
            }
        }

        fn pid(&self) -> u32 {
            self.c.id()
        }

        fn stderr(&self) -> String {
            self.err.lock().unwrap().clone()
        }

        fn request(&mut self, method: &str, mut params: Value) -> u64 {
            self.next += 1;
            let id = self.next;
            if self.modern {
                params["_meta"] = json!({
                    "io.modelcontextprotocol/protocolVersion": "2026-07-28",
                    "io.modelcontextprotocol/clientCapabilities": {},
                    "io.modelcontextprotocol/clientInfo": { "name": "x5desk-test", "version": "1" },
                });
            }
            let v = json!({ "jsonrpc": "2.0", "id": id, "method": method, "params": params });
            let i = self.stdin.as_mut().unwrap();
            writeln!(i, "{v}").unwrap();
            i.flush().unwrap();
            id
        }

        /// The answer to request `id` within `secs`, notifications skipped.
        fn answer(&mut self, id: u64, secs: u64) -> Value {
            let end = Instant::now() + Duration::from_secs(secs);
            loop {
                let left = end.saturating_duration_since(Instant::now());
                let l = (self.out.recv_timeout(left)).unwrap_or_else(|e| {
                    panic!("no answer to {id}: {e}; stderr:\n{}", self.stderr())
                });
                let v: Value = serde_json::from_str(&l).unwrap();
                if v["id"] == id {
                    return v;
                }
            }
        }

        fn init(&mut self) {
            let p = json!({
                "protocolVersion": "2025-11-25",
                "capabilities": {},
                "clientInfo": { "name": "x5desk-test", "version": "1" },
            });
            let id = self.request("initialize", p);
            let r = self.answer(id, 60);
            assert_eq!(r["result"]["protocolVersion"], "2025-11-25", "{r}");
            let i = self.stdin.as_mut().unwrap();
            writeln!(
                i,
                "{}",
                json!({ "jsonrpc": "2.0", "method": "notifications/initialized" })
            )
            .unwrap();
            i.flush().unwrap();
        }

        /// A tool call's answer within `secs`: a result or an error.
        fn call_in(&mut self, name: &str, args: Value, secs: u64) -> Value {
            let id = self.request("tools/call", json!({ "name": name, "arguments": args }));
            self.answer(id, secs)
        }

        fn call(&mut self, name: &str, args: Value) -> Value {
            self.call_in(name, args, 30)
        }

        /// A tool call's JSON (a done still's from its first text block), which must succeed.
        fn ok(&mut self, name: &str, args: Value) -> Value {
            let r = self.call(name, args);
            assert_eq!(r["result"]["isError"], false, "{name}: {r}");
            data(&r)
        }

        /// `status` once its host is of kind `kind` (calls meeting a host's end, -32603, tried again; up to `secs`).
        fn kind(&mut self, kind: &str, secs: f64) -> Value {
            let end = Instant::now() + Duration::from_secs_f64(secs);
            loop {
                let r = self.call("status", json!({}));
                if let Some(e) = r.get("error") {
                    assert_eq!(e["code"], -32603, "{r}");
                } else {
                    let s = &r["result"]["structuredContent"];
                    if s["host"]["kind"] == kind {
                        let v = if self.modern {
                            "2026-07-28"
                        } else {
                            "2025-11-25"
                        };
                        assert_eq!(s["protocol"], v, "{s}");
                        return s.clone();
                    }
                }
                assert!(
                    Instant::now() < end,
                    "no {kind} host: {r}; stderr:\n{}",
                    self.stderr()
                );
                std::thread::sleep(Duration::from_millis(100));
            }
        }

        /// Job `job`'s state once `f` holds (looked at every 100 ms, up to `secs`).
        fn until(&mut self, job: &Value, secs: u64, f: impl Fn(&Value) -> bool) -> Value {
            let end = Instant::now() + Duration::from_secs(secs);
            loop {
                let v = self.ok("job_status", json!({ "job": job }));
                if f(&v) {
                    return v;
                }
                assert!(Instant::now() < end, "{v}; stderr:\n{}", self.stderr());
                std::thread::sleep(Duration::from_millis(100));
            }
        }

        /// stdin's end: its exit status within 20 s.
        fn close(&mut self) -> std::process::ExitStatus {
            drop(self.stdin.take());
            let end = Instant::now() + Duration::from_secs(20);
            loop {
                if let Some(s) = self.c.try_wait().unwrap() {
                    return s;
                }
                assert!(
                    Instant::now() < end,
                    "still running; stderr:\n{}",
                    self.stderr()
                );
                std::thread::sleep(Duration::from_millis(50));
            }
        }
    }

    /// A tool result's JSON: its structured content, else (a done still) its first text block.
    fn data(r: &Value) -> Value {
        match &r["result"]["structuredContent"] {
            Value::Null => {
                serde_json::from_str(r["result"]["content"][0]["text"].as_str().unwrap()).unwrap()
            }
            s => s.clone(),
        }
    }

    /// Lines `<pid> <what>` of the simulated camera's log in `cam` for process `pid`.
    fn camlog(cam: &Path, pid: u32, what: &str) -> usize {
        let l = std::fs::read_to_string(cam.join("camera.log")).unwrap_or_default();
        l.lines().filter(|l| *l == format!("{pid} {what}")).count()
    }

    /// Whether another process holds the simulated camera in `cam` (its `usb.lock`).
    fn locked(cam: &Path) -> bool {
        let f = std::fs::OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .truncate(false)
            .open(cam.join("usb.lock"))
            .unwrap();
        matches!(f.try_lock(), Err(std::fs::TryLockError::WouldBlock))
    }

    /// A socket file's identity: inode and change time (an inode freed and taken again has another).
    fn sock(p: &Path) -> Option<(u64, i64, i64)> {
        let m = std::fs::symlink_metadata(p).ok()?;
        Some((m.ino(), m.ctime(), m.ctime_nsec()))
    }

    /// The tools a client lists.
    fn tools(k: &mut Kid) -> Vec<String> {
        let id = k.request("tools/list", json!({}));
        let r = k.answer(id, 30);
        (r["result"]["tools"]
            .as_array()
            .unwrap_or_else(|| panic!("{r}"))
            .iter())
        .map(|t| t["name"].as_str().unwrap().to_string())
        .collect()
    }

    /// Once `f` holds (looked at every 50 ms, up to `secs`).
    fn until(secs: f64, mut f: impl FnMut() -> bool) -> bool {
        let end = Instant::now() + Duration::from_secs_f64(secs);
        loop {
            if f() {
                return true;
            }
            if Instant::now() >= end {
                return false;
            }
            std::thread::sleep(Duration::from_millis(50))
        }
    }

    /// Whether process `pid` is gone (or a zombie of another's).
    fn gone(pid: u32) -> bool {
        // SAFETY: kill(2) with signal 0 only checks that the process exists
        let r = unsafe { libc::kill(pid as i32, 0) };
        r != 0 || ppid(pid).is_none()
    }

    /// Process `pid`'s parent, by `ps`.
    fn ppid(pid: u32) -> Option<u32> {
        let o = Command::new("ps")
            .args(["-o", "ppid=", "-o", "stat=", "-p", &pid.to_string()])
            .output()
            .ok()?;
        let s = String::from_utf8_lossy(&o.stdout).to_string();
        let mut w = s.split_whitespace();
        let p = w.next()?.parse().ok()?;
        // a zombie: gone as far as these tests go
        (!w.next().is_some_and(|x| x.starts_with('Z'))).then_some(p)
    }

    /// Process `pid`'s command line, by `ps`.
    fn args(pid: u32) -> String {
        let o = Command::new("ps")
            .args(["-o", "args=", "-p", &pid.to_string()])
            .output()
            .unwrap();
        String::from_utf8_lossy(&o.stdout).trim().to_string()
    }

    /// The first GPU `x5desk --gpu list` names.
    fn first_gpu(t: &Tmp) -> String {
        let o = (t.cmd(Path::new(""), "").args(["--gpu", "list"]).output()).unwrap();
        let s = String::from_utf8_lossy(&o.stdout).to_string();
        let l = s.lines().find_map(|l| l.trim_start().strip_prefix("0: "));
        let l = l.unwrap_or_else(|| panic!("no GPU listed: {s}"));
        l.split(';').next().unwrap().trim().to_string()
    }

    /// An agent's export of `src` (pano57) through `k`, once it made 3 frames: its job.
    fn exporting(k: &mut Kid, src: &Path) -> Value {
        let x = json!({ "path": src, "preset": "pano57", "raft": false, "stabilisation": "off" });
        let r = k.call_in("export", x, 120);
        assert_eq!(r["result"]["isError"], false, "{r}");
        let j = data(&r)["job"].clone();
        k.until(&j, 120, |v| {
            v["frames_done"].as_u64().is_some_and(|n| n >= 3)
        });
        j
    }

    /// The Library's downloaded list and the camera's download rows as the window said them at its end.
    fn library(o: &str) -> &str {
        let l = o
            .lines()
            .find(|l| l.starts_with("x5desk: library: downloaded "));
        l.unwrap_or_else(|| panic!("no library line:\n{o}"))
    }

    /// The pid of the render worker the host's log `log` names last.
    fn worker(log: &Path) -> Option<u32> {
        let l = std::fs::read_to_string(log).ok()?;
        let i = l.rfind("for agents started (pid ")?;
        let s = &l[i + "for agents started (pid ".len()..];
        s[..s.find(')')?].parse().ok()
    }

    /// The album item that holds file `name`: its key.
    fn key(k: &mut Kid, name: &str) -> Value {
        let l = k.ok("album_list", json!({ "limit": 500 }));
        (l["items"].as_array().unwrap().iter())
            .find(|i| i["files"].as_array().unwrap().iter().any(|x| x == name))
            .unwrap_or_else(|| panic!("no {name}: {l}"))["key"]
            .clone()
    }

    /// synth's recording, 300 frames of 256² a lens, in the agent folder (a read root of the agents' host).
    fn synth(d: &Path) -> PathBuf {
        let p = d.join("agent").join("synth300.insv");
        std::fs::create_dir_all(p.parent().unwrap()).unwrap();
        export::synth::insv(&p, 300, 256).unwrap();
        p
    }

    /// A shorter one, 72 frames, beside it: the window's own export of it takes some seconds.
    fn short(d: &Path) -> PathBuf {
        let p = d.join("agent").join("synth72.insv");
        export::synth::insv(&p, 72, 256).unwrap();
        p
    }

    /// A longer one, 1800 frames (a minute), beside it: an export of it outlasts a case.
    fn long(d: &Path) -> PathBuf {
        let p = d.join("agent").join("synth1800.insv");
        std::fs::create_dir_all(p.parent().unwrap()).unwrap();
        export::synth::insv(&p, 1800, 256).unwrap();
        p
    }

    /// The window hosts from its start: both clients' host is `window`, the window's own connect the only one with the
    /// clock, a download into the agent folder, a capture command, a still in its render worker; closed by the hook,
    /// the endpoint goes back to a front, the worker with the window.
    fn hosts() {
        let t = Tmp::new("hosts");
        let d = t.d.clone();
        let src = synth(&d);
        let ep = t.sock("e1");
        let mut w = t.window("hosts", &ep, &d, &d);
        let t0 = Instant::now();
        assert!(until(60.0, || ep.exists()), "no socket:\n{}", w.out());
        println!("  bound in {}", secs(t0));
        let mut a = t.mcp(&ep, &d, false);
        let mut b = t.mcp(&ep, &d, true);
        let s = a.kind("window", 30.0);
        assert!(
            s["client"].as_str().unwrap().starts_with("endpoint "),
            "{s}"
        );
        b.kind("window", 10.0);
        println!("  hosting in {}", secs(t0));
        // the window's own connect, with the clock, before it served
        let c = a.ok("camera_status", json!({}));
        assert_eq!(c["connection"], "on", "{c}");
        assert_eq!(c["session"], "x5desk's window's", "{c}");
        let wp = w.pid();
        assert!(
            until(5.0, || camlog(&d, wp, "clock") == 1),
            "the window's clock"
        );
        assert_eq!(camlog(&d, wp, "connected"), 1);
        // a download over the window's lane, into the agent folder
        let n = "VID_20260116_152935_00_603.insv";
        let k = key(&mut a, n);
        let j = a.ok("album_download", json!({ "keys": [k] }));
        let r = a.ok("job_wait", json!({ "job": j["job"], "wait_s": 30 }));
        assert_eq!(r["state"], "done", "{r}");
        let files = r["files"].as_array().unwrap();
        assert!(!files.is_empty(), "{r}");
        for f in files {
            let p = PathBuf::from(f["path"].as_str().unwrap());
            assert!(p.starts_with(d.join("agent")), "{}", p.display());
            let n = p.file_name().unwrap().to_str().unwrap();
            let size = match n.rsplit_once('.').map(|x| x.1) {
                Some("insv" | "lrv") => 1_000_000,
                _ => 60_000,
            };
            assert_eq!(std::fs::read(&p).unwrap(), mcp::sim::bytes(n, size), "{n}");
        }
        // capture through the window's capture worker
        let m = b.ok("capture_mode", json!({ "mode": "VIDEO_NORMAL" }));
        println!("  capture_mode: {m}");
        let cs = b.ok("capture_status", json!({}));
        assert_eq!(cs["mode"]["name"], "VIDEO_NORMAL", "{cs}");
        // an agent's own session sets no clock
        let r = a.ok("camera_release", json!({}));
        assert_eq!(
            r["connection"], "off",
            "nothing of the window's uses it: {r}"
        );
        assert_eq!(a.ok("camera_connect", json!({}))["connection"], "on");
        let s = a.ok("camera_status", json!({}));
        assert_eq!(s["session"], "an agent's (camera_connect)", "{s}");
        assert_eq!(camlog(&d, wp, "connected"), 2);
        std::thread::sleep(Duration::from_millis(500));
        assert_eq!(
            camlog(&d, wp, "clock"),
            1,
            "an agent's connect sets no clock"
        );
        // a still in the window's render worker
        let st = json!({ "path": src, "output": 360, "width": 1920, "raft": false, "time_s": 1 });
        let r = a.call_in("render_still", st, 120);
        assert_eq!(r["result"]["isError"], false, "{r}");
        let v = data(&r);
        assert_eq!(v["state"], "done", "{v}");
        let log = d.join("mcp.log");
        let wk = worker(&log).unwrap_or_else(|| {
            panic!(
                "no worker in the log:\n{}",
                std::fs::read_to_string(&log).unwrap_or_default()
            )
        });
        assert_eq!(
            ppid(wk),
            Some(wp),
            "the render worker is the window's child"
        );
        let cmd = args(wk);
        assert!(cmd.contains("mcp render-worker"), "{cmd}");
        assert!(!cmd.contains("--gpu"), "no pick, none of its own: {cmd}");
        println!("  the worker: {cmd}");
        assert!(w.alive(), "the window lives:\n{}", w.out());
        let o = w.out();
        assert!(!o.contains("wgpu error") && !o.contains("panicked"), "{o}");
        let l = std::fs::read_to_string(&log).unwrap();
        assert!(
            l.contains("gpu-check: passed"),
            "the worker's own self-test: {l}"
        );
        println!("  still in worker {wk} by {}", secs(t0));
        // the window's Library and Exports untouched: no media under its home, no job of its Exports (each printed)
        assert_eq!(t.media(), Vec::<PathBuf>::new());
        assert!(!w.out().contains("x5desk export:"), "{}", w.out());
        // closed while an agent's export runs in the worker
        let j = exporting(&mut a, &src);
        let id = sock(&ep).expect("the window's socket");
        let t1 = Instant::now();
        let x = w.close();
        assert!(x.success(), "{x:?}:\n{}", w.out());
        let o = w.out();
        assert!(
            o.contains("x5desk: agents: the endpoint handed back in"),
            "{o}"
        );
        println!("  closed in {}", secs(t1));
        // the agent's download joined neither the Library's downloaded list nor the window's download rows
        let lib = library(&o);
        println!("  {lib}");
        assert!(lib.ends_with("downloaded []; download rows []"), "{lib}");
        assert!(gone(wk), "the render worker went with the window");
        // a front hosts headless within the hand-back's bound (7 s) and a little, on a socket of its own
        a.kind("headless", 20.0);
        let took = t1.elapsed();
        println!("  a front hosts {} after the close", secs(t1));
        assert!(took < Duration::from_secs(7 + 4), "{took:?}");
        b.kind("headless", 10.0);
        assert!(
            sock(&ep).is_some_and(|i| i != id),
            "the window's socket removed"
        );
        let v = a.ok("job_status", json!({ "job": j }));
        assert_eq!(
            (&v["state"], &v["note"]),
            (&json!("cancelled"), &json!("x5desk's window closed")),
            "{v}"
        );
        let part = PathBuf::from(format!("{}.part", v["path"].as_str().unwrap()));
        assert!(!part.exists(), "its .part settled: {}", part.display());
        assert!(!w.out().contains("x5desk export:"), "{}", w.out());
        assert!(a.close().success(), "{}", a.stderr());
        assert!(b.close().success(), "{}", b.stderr());
        assert_eq!(t.media(), Vec::<PathBuf>::new());
        let cfg: Vec<_> = std::fs::read_dir(t.t.join("cfg"))
            .unwrap()
            .flatten()
            .collect();
        assert!(
            (cfg.iter()).all(|e| !e.path().join("mcp-downloads").exists()),
            "no kept files in the config dir: {cfg:?}"
        );
    }

    /// The window starts while a headless host on the same dir hosts with the camera's session of an agent: it takes
    /// over, the headless front proxies to it, the window connects once (the clock set) and is never refused.
    fn takeover() {
        let t = Tmp::new("take");
        let d = t.d.clone();
        let ep = t.sock("e1");
        let mut a = t.mcp(&ep, &d, false);
        a.kind("headless", 30.0);
        assert_eq!(a.ok("camera_connect", json!({}))["connection"], "on");
        assert_eq!(
            camlog(&d, a.pid(), "clock"),
            0,
            "an agent's connect sets no clock"
        );
        let t0 = Instant::now();
        let mut w = t.window("take", &ep, &d, &d);
        let s = a.kind("window", 60.0);
        println!("  taken over in {}", secs(t0));
        assert!(
            s["client"].as_str().unwrap().starts_with("endpoint "),
            "proxied: {s}"
        );
        assert!(
            a.stderr().contains("x5desk's window took over"),
            "{}",
            a.stderr()
        );
        let wp = w.pid();
        assert!(
            until(10.0, || camlog(&d, wp, "clock") == 1),
            "the window's clock"
        );
        assert_eq!(
            camlog(&d, wp, "connected"),
            1,
            "one connect of the window's"
        );
        // it did not race the host: no refused connect of its own said (its auto-connect deferred); one refused a
        // moment after the yield, while the host's link let go of the claim, is tried again quietly
        let o = w.out();
        assert!(!o.contains("x5desk: camera: connect:"), "{o}");
        println!(
            "  refused claims of the window's: {}",
            camlog(&d, wp, "in use")
        );
        assert_eq!(camlog(&d, a.pid(), "clock"), 0);
        let c = a.ok("camera_status", json!({}));
        assert_eq!(
            (&c["connection"], &c["session"]),
            (&json!("on"), &json!("x5desk's window's")),
            "{c}"
        );
        assert!(w.close().success(), "{}", w.out());
        a.kind("headless", 20.0);
        assert!(a.close().success(), "{}", a.stderr());
    }

    /// SIGTERM to a hosting window (no `on_exit`: the crash path): a front finds its socket stale and hosts headless on
    /// the same dir, the export the window's worker ran settled as its host's leaving it, the worker gone, the
    /// simulated camera free for the new host.
    fn sigterm() {
        let t = Tmp::new("term");
        let d = t.d.clone();
        let src = synth(&d);
        let ep = t.sock("e1");
        let mut w = t.window("term", &ep, &d, &d);
        assert!(until(60.0, || ep.exists()), "no socket:\n{}", w.out());
        let mut a = t.mcp(&ep, &d, false);
        a.kind("window", 30.0);
        let x = json!({ "path": src, "preset": "pano57", "raft": false, "stabilisation": "off" });
        let r = a.call_in("export", x, 120);
        assert_eq!(r["result"]["isError"], false, "{r}");
        let j = data(&r)["job"].clone();
        let at5 = |v: &Value| v["frames_done"].as_u64().is_some_and(|n| n >= 5);
        a.until(&j, 120, at5);
        let wk = worker(&d.join("mcp.log")).expect("the worker in the log");
        assert_eq!(ppid(wk), Some(w.pid()));
        // the window holds the simulated camera
        assert_eq!(camlog(&d, w.pid(), "connected"), 1);
        assert!(locked(&d), "usb.lock the window's");
        let mut b = t.mcp(&ep, &d, true);
        b.kind("window", 10.0);
        // SAFETY: kill(2) on the window this test started, not reaped yet
        assert_eq!(unsafe { libc::kill(w.pid() as i32, libc::SIGTERM) }, 0);
        let x = w.wait(Duration::from_secs(5));
        assert!(!x.success(), "{x:?}");
        let t0 = Instant::now();
        let sa = a.kind("headless", 20.0);
        println!("  a front hosts {} after the SIGTERM", secs(t0));
        let sb = b.kind("headless", 20.0);
        assert_eq!(sa["host"]["id"], sb["host"]["id"], "one host: {sa} {sb}");
        let v = a.ok("job_status", json!({ "job": j }));
        assert_eq!(
            (&v["state"], &v["note"]),
            (
                &json!("cancelled"),
                &json!("its host ended before it finished")
            ),
            "{v}"
        );
        let part = PathBuf::from(format!("{}.part", v["path"].as_str().unwrap()));
        assert!(!part.exists(), "its .part settled: {}", part.display());
        assert!(
            until(5.0, || gone(wk)),
            "the worker ended at its stdin's end"
        );
        assert_eq!(
            a.ok("camera_connect", json!({}))["connection"],
            "on",
            "usb.lock free"
        );
        assert_eq!(
            camlog(&d, a.pid(), "connected") + camlog(&d, b.pid(), "connected"),
            1
        );
        assert!(!w.out().contains("x5desk export:"), "{}", w.out());
        assert!(a.close().success(), "{}", a.stderr());
        assert!(b.close().success(), "{}", b.stderr());
    }

    /// Another `x5desk mcp` on another endpoint (another XDG_RUNTIME_DIR or XDG_CONFIG_HOME) holds the camera: the
    /// window bound its own, then its connect is refused as another process's claim, so it hosts no agents (its
    /// socket goes) and says why on stderr and in its host's log; a client of its endpoint hosts headless.
    fn split() {
        let t = Tmp::new("split");
        let d = t.d.clone();
        let (e1, e2) = (t.sock("e1"), t.sock("e2"));
        let mut h = t.mcp(&e2, &d, false);
        h.kind("headless", 30.0);
        assert_eq!(h.ok("camera_connect", json!({}))["connection"], "on");
        let wd = t.t.join("w");
        std::fs::create_dir_all(&wd).unwrap();
        std::fs::write(wd.join("mcp"), "tiers = read,local,camera\n").unwrap();
        let mut w = t.window("split", &e1, &wd, &d);
        let o = w.said(
            "x5desk: agents: the camera is in use by another process",
            60.0,
        );
        println!(
            "  {}",
            o.lines()
                .find(|l| l.contains("agents: the camera"))
                .unwrap()
        );
        assert!(until(10.0, || !e1.exists()), "no socket of the window's");
        let l = std::fs::read_to_string(wd.join("mcp.log")).unwrap();
        assert!(
            l.contains("x5desk's window does not host: the camera is in use"),
            "{l}"
        );
        assert!(camlog(&d, w.pid(), "in use") >= 1, "its connect refused");
        assert_eq!(camlog(&d, w.pid(), "connected"), 0);
        // its Camera pane's note, once: the quiet tries say nothing
        let n = |o: &str| {
            o.matches("x5desk: camera: connect: could not open interface")
                .count()
        };
        assert!(until(5.0, || n(&w.out()) == 1), "{}", w.out());
        // nobody hosts on the window's endpoint: a client there hosts itself
        let other = t.t.join("o");
        let mut c = t.mcp(&e1, &other, false);
        c.kind("headless", 30.0);
        assert!(w.alive());
        assert!(w.close().success(), "{}", w.out());
        assert!(c.close().success(), "{}", c.stderr());
        assert_eq!(
            h.ok("camera_status", json!({}))["connection"],
            "on",
            "the other host kept it"
        );
        assert!(h.close().success(), "{}", h.stderr());
    }

    /// The split endpoint as Linux gives it with two XDG_RUNTIME_DIRs and one XDG_CONFIG_HOME: the other host, on
    /// another endpoint, holds the camera and the kept files the window's host would take (`agents=` its
    /// `mcp-sim-dir=`), with a download job kept and an export running. The window waits for them (`HANDOVER`, 15 s),
    /// keeps its own in memory, then refuses to host (within that and `CLAIM`); the other host's jobs go on, its kept
    /// files as they were.
    fn split_kept() {
        let t = Tmp::new("skept");
        let d = t.d.clone();
        let src = long(&d);
        let (e1, e2) = (t.sock("e1"), t.sock("e2"));
        let mut h = t.mcp(&e2, &d, false);
        h.kind("headless", 30.0);
        assert_eq!(h.ok("camera_connect", json!({}))["connection"], "on");
        let k = key(&mut h, "VID_20260116_152935_00_603.insv");
        let jd = h.ok("album_download", json!({ "keys": [k] }))["job"].clone();
        let r = h.ok("job_wait", json!({ "job": jd, "wait_s": 30 }));
        assert_eq!(r["state"], "done", "{r}");
        let je = exporting(&mut h, &src);
        let kept = || ["mcp-downloads", "mcp-jobs"].map(|n| std::fs::read(d.join(n)).ok());
        let k0 = kept();
        assert!(k0[0].is_some(), "the other host's kept queue");
        let t0 = Instant::now();
        let mut w = t.window("skept", &e1, &d, &d);
        let o = w.said(
            "x5desk: agents: the camera is in use by another process",
            60.0,
        );
        let took = t0.elapsed();
        println!("  refused {} after the start", secs(t0));
        assert!(took < Duration::from_secs(15 + 5 + 10), "{took:?}");
        let first = o.lines().find(|l| l.starts_with("x5desk: agents:"));
        assert!(
            first.is_some_and(|l| l.contains("the camera is in use")),
            "{o}"
        );
        assert!(until(10.0, || !e1.exists()), "no socket of the window's");
        let l = std::fs::read_to_string(d.join("mcp.log")).unwrap_or_default();
        assert!(
            l.contains("another host holds the download queue, so this host's stays in memory"),
            "{l}"
        );
        assert!(
            l.contains("x5desk's window does not host: the camera is in use"),
            "{l}"
        );
        assert!(w.alive());
        assert!(w.close().success(), "{}", w.out());
        let v = h.ok("job_status", json!({ "job": jd }));
        assert_eq!(v["state"], "done", "{v}");
        let v = h.ok("job_status", json!({ "job": je }));
        println!("  the other host's export: {} {}", v["state"], v["note"]);
        assert!(
            v["state"] == "running" || v["state"] == "done",
            "left alone: {v}"
        );
        assert_eq!(kept(), k0, "its kept files as they were");
        assert_eq!(h.ok("camera_status", json!({}))["connection"], "on");
        h.ok("job_cancel", json!({ "job": je }));
        assert!(h.close().success(), "{}", h.stderr());
    }

    /// Activity's agents' rows while the window hosts: its reading of the window's host and its Cancel there.
    fn activity() {
        let t = Tmp::new("act");
        let d = t.d.clone();
        let src = synth(&d);
        let ep = t.sock("e1");
        let mut w = t.window_with("act", &ep, &d, &d, ",activity=agents,acancel");
        assert!(until(60.0, || ep.exists()), "no socket:\n{}", w.out());
        let mut a = t.mcp(&ep, &d, false);
        a.kind("window", 30.0);
        let x = json!({ "path": src, "preset": "pano57", "raft": false, "stabilisation": "off" });
        let r = a.call_in("export", x, 120);
        assert_eq!(r["result"]["isError"], false, "{r}");
        let j = data(&r)["job"].clone();
        let o = w.said("pressing Cancel on the agent's job", 60.0);
        assert!(o.contains(j.as_str().unwrap()), "{o}");
        let v = a.until(&j, 30, |v| v["finished"] == true);
        assert_eq!(v["state"], "cancelled", "{v}");
        let log = || std::fs::read_to_string(d.join("mcp.log")).unwrap_or_default();
        let job_cancel = || {
            log()
                .lines()
                .any(|l| l.contains(" job_cancel ") && !l.contains("endpoint 1 "))
        };
        assert!(
            until(5.0, job_cancel),
            "Activity's cancel in the window's host's log:\n{}",
            log()
        );
        assert!(w.close().success(), "{}", w.out());
        assert!(!w.out().contains("x5desk export:"), "{}", w.out());
        assert!(a.close().success(), "{}", a.stderr());
    }

    /// The window's host's log in `d` (`mcp.log`).
    fn log(d: &Path) -> String {
        std::fs::read_to_string(d.join("mcp.log")).unwrap_or_default()
    }

    /// Activity over the window's own connection while it hosts (client `window`): every tier off as its host sees
    /// it (no tools listed, the agent's calls refused), its reading still shows the agent's export running and its
    /// Cancel (the hook's, once `go` exists, which is two of its rounds after the tiers went off: the reading pressed
    /// on is one taken with them off) ends it; none of its job_list calls is logged, nor is any connection but the
    /// agent's made over the endpoint.
    fn act_own() {
        let t = Tmp::new("actown");
        let d = t.d.clone();
        let src = long(&d);
        let ep = t.sock("e1");
        let go = t.t.join("go");
        let more = format!(",activity=agents,acancel={}", go.display());
        let mut w = t.window_with("actown", &ep, &d, &d, &more);
        assert!(until(60.0, || ep.exists()), "no socket:\n{}", w.out());
        let mut a = t.mcp(&ep, &d, false);
        a.kind("window", 30.0);
        let j = exporting(&mut a, &src);
        let h = j.as_str().unwrap().to_string();
        std::fs::write(d.join("mcp"), "tiers = \n").unwrap();
        assert!(until(10.0, || tools(&mut a).is_empty()), "the tiers off");
        let r = a.call("job_status", json!({ "job": j }));
        assert_eq!(r["result"]["isError"], true, "{r}");
        // Activity reads once a second: a reading taken before the tiers went off is gone by then
        std::thread::sleep(Duration::from_millis(2500));
        assert!(!w.out().contains("pressing Cancel"), "{}", w.out());
        std::fs::write(&go, b"").unwrap();
        let o = w.said("pressing Cancel on the agent's job", 30.0);
        assert!(o.contains(&h), "{o}");
        let done = format!("window job_cancel {{\"job\":\"{h}\"}} ok");
        assert!(until(10.0, || log(&d).contains(&done)), "{}", log(&d));
        std::fs::write(d.join("mcp"), "tiers = read,local,camera\n").unwrap();
        assert!(until(10.0, || !tools(&mut a).is_empty()), "the tiers on");
        let v = a.until(&j, 30, |v| v["finished"] == true);
        assert_eq!(v["state"], "cancelled", "{v}");
        let l = log(&d);
        assert!(l.contains("window connected"), "{l}");
        assert!(!l.contains(" job_list {"), "Activity's reading logged: {l}");
        assert!(
            l.contains("endpoint 1 connected") && !l.contains("endpoint 2 connected"),
            "the agent's connection alone over the endpoint: {l}"
        );
        assert!(w.close().success(), "{}", w.out());
        assert!(a.close().success(), "{}", a.stderr());
    }

    /// Activity over the endpoint while another process hosts, then over the window's own connection once the window
    /// took over, the window not restarted (alive, its host started once): a headless host on the same dir runs an
    /// agent's export, so the window waits; Activity reads it over an endpoint connection of that host's and cancels it
    /// there (the hook's `acancel`); that host, idle, yields; an agent's export through the window is read and
    /// cancelled over the window's own connection, no job_list logged after it opened. Activity holds no connection
    /// at the switch (no job is unfinished then): a switch under a reading is `activity::tests::own_or_endpoint`'s and
    /// `own_waits`' (and stage 6's switch test's, with a rate-limited download).
    fn act_switch() {
        let t = Tmp::new("actsw");
        let d = t.d.clone();
        let src = long(&d);
        let ep = t.sock("e1");
        let mut a = t.mcp(&ep, &d, false);
        a.kind("headless", 30.0);
        let j1 = exporting(&mut a, &src);
        let h1 = j1.as_str().unwrap().to_string();
        let mut w = t.window_with("actsw", &ep, &d, &d, ",activity=agents,acancel");
        let t0 = Instant::now();
        w.said(&format!("pressing Cancel on the agent's job {h1}"), 60.0);
        let v = a.until(&j1, 30, |v| v["finished"] == true);
        assert_eq!(v["state"], "cancelled", "{v}");
        let over = |l: &str, h: &str| {
            (l.lines()).any(|x| {
                x.contains(" endpoint ")
                    && x.contains(&format!(" job_cancel {{\"job\":\"{h}\"}} ok"))
            })
        };
        // a call is logged once it returned: the job can be seen finished before
        let ok = until(10.0, || over(&log(&d), &h1));
        assert!(ok, "the headless host's, over the endpoint: {}", log(&d));
        let l = log(&d);
        assert!(!l.contains("window connected"), "{l}");
        assert!(l.contains(" job_list {"), "its reading there: {l}");
        let s = a.kind("window", 60.0);
        println!(
            "  taken over {} after the window's start: {}",
            secs(t0),
            s["host"]["id"]
        );
        let j2 = exporting(&mut a, &src);
        let h2 = j2.as_str().unwrap().to_string();
        w.said(&format!("pressing Cancel on the agent's job {h2}"), 60.0);
        let v = a.until(&j2, 30, |v| v["finished"] == true);
        assert_eq!(v["state"], "cancelled", "{v}");
        let done = format!("window job_cancel {{\"job\":\"{h2}\"}} ok");
        assert!(until(10.0, || log(&d).contains(&done)), "{}", log(&d));
        let l = log(&d);
        let at = l
            .find("window connected")
            .unwrap_or_else(|| panic!("no window connection: {l}"));
        assert!(l[at..].contains(&done), "{l}");
        assert!(
            !l[at..].contains(" job_list {"),
            "a job_list after the switch: {l}"
        );
        let started = l.matches(" started in x5desk's window").count();
        assert!(w.alive() && started == 1, "{started} starts: {}", w.out());
        assert!(w.close().success(), "{}", w.out());
        a.kind("headless", 20.0);
        assert!(a.close().success(), "{}", a.stderr());
    }

    /// An older `x5desk mcp` as the test plays it at `p`: every request answered -32601, as rmcp's default answers
    /// `x5desk/yield`; its socket goes when it drops.
    struct Old(PathBuf);

    impl Old {
        fn bind(p: &Path) -> Old {
            let l = std::os::unix::net::UnixListener::bind(p).unwrap();
            std::thread::spawn(move || {
                for s in l.incoming() {
                    let Ok(s) = s else { return };
                    std::thread::spawn(move || {
                        let mut w = s.try_clone().unwrap();
                        for line in BufReader::new(s).lines() {
                            let Ok(line) = line else { return };
                            let v: Value = serde_json::from_str(&line).unwrap_or_default();
                            if v.get("id").is_some() {
                                let e = json!({ "code": -32601, "message": "Method not found" });
                                let a = json!({ "jsonrpc": "2.0", "id": v["id"], "error": e });
                                let _ = writeln!(w, "{a}");
                            }
                        }
                    });
                }
            });
            Old(p.to_path_buf())
        }
    }

    impl Drop for Old {
        fn drop(&mut self) {
            let _ = std::fs::remove_file(&self.0);
        }
    }

    /// Settings' AI agents' line on the window's hosting, as the hook says it on stderr when it changes: hosting, with
    /// no agent connected, then one; a second window on that endpoint: another window hosts; an older `x5desk mcp`
    /// hosting; the split endpoint (another `x5desk mcp` on another endpoint holds the camera).
    fn card() {
        let t = Tmp::new("card");
        let d = t.d.clone();
        let ep = t.sock("e1");
        let line = |w: &Win, s: &str| w.said(&format!("x5desk: settings: agents: {s}\n"), 60.0);
        let mut w = t.window_with("card1", &ep, &d, &d, ",settings=agents");
        line(&w, "Agents work through this window: 0 agents connected");
        let mut a = t.mcp(&ep, &d, false);
        a.kind("window", 30.0);
        line(&w, "Agents work through this window: 1 agent connected");
        let d2 = t.dir("d2");
        let mut w2 = t.window_with("card2", &ep, &d2, &d2, ",settings=agents");
        line(
            &w2,
            "Another x5desk window hosts agents; this one takes over once it closes",
        );
        assert!(w2.close().success(), "{}", w2.out());
        assert!(w.close().success(), "{}", w.out());
        a.kind("headless", 20.0);
        assert!(a.close().success(), "{}", a.stderr());
        let e3 = t.sock("e3");
        let old = Old::bind(&e3);
        let d3 = t.dir("d3");
        let mut w3 = t.window_with("card3", &e3, &d3, &d3, ",settings=agents");
        line(
            &w3,
            "An older x5desk mcp hosts agents and cannot hand them to this window; restart the agent's session",
        );
        assert!(w3.close().success(), "{}", w3.out());
        drop(old);
        let (e4, e5) = (t.sock("e4"), t.sock("e5"));
        let d4 = t.dir("d4");
        let mut h = t.mcp(&e4, &d4, false);
        h.kind("headless", 30.0);
        assert_eq!(h.ok("camera_connect", json!({}))["connection"], "on");
        let d5 = t.dir("d5");
        let mut w4 = t.window_with("card4", &e5, &d5, &d4, ",settings=agents");
        line(
            &w4,
            "Another process holds the camera (an x5desk mcp on another endpoint, or another app): this window hosts \
             agents once its own camera is connected",
        );
        assert!(w4.close().success(), "{}", w4.out());
        assert!(h.close().success(), "{}", h.stderr());
    }

    /// A second window on the endpoint the first hosts: refused, it stays a client and says why (stderr, its agents'
    /// log), its camera (its own) auto-connected as without hosting; clients keep the first's host.
    fn second() {
        let t = Tmp::new("second");
        let d = t.d.clone();
        let ep = t.sock("e1");
        let mut w = t.window("second1", &ep, &d, &d);
        assert!(until(60.0, || ep.exists()), "no socket:\n{}", w.out());
        let mut a = t.mcp(&ep, &d, false);
        let id = a.kind("window", 30.0)["host"]["id"].clone();
        let d2 = t.dir("d2");
        let mut w2 = t.window("second2", &ep, &d2, &d2);
        let o = w2.said("x5desk: agents: x5desk's window already hosts", 60.0);
        let p2 = w2.pid();
        assert!(until(10.0, || camlog(&d2, p2, "clock") == 1), "{o}");
        assert_eq!(camlog(&d2, p2, "connected"), 1);
        let l = std::fs::read_to_string(d2.join("mcp.log")).unwrap_or_default();
        assert!(
            l.contains("x5desk's window does not host: x5desk's window already hosts"),
            "{l}"
        );
        std::thread::sleep(Duration::from_secs(1));
        assert!(w2.alive(), "{}", w2.out());
        let s = a.kind("window", 10.0);
        assert_eq!(s["host"]["id"], id, "the first window's host: {s}");
        assert!(w2.close().success(), "{}", w2.out());
        assert!(!w2.out().contains("handed back"), "{}", w2.out());
        assert_eq!(a.kind("window", 10.0)["host"]["id"], id);
        assert!(w.close().success(), "{}", w.out());
        a.kind("headless", 20.0);
        assert!(a.close().success(), "{}", a.stderr());
    }

    /// The hook without `X5DESK_MCP_ENDPOINT`: nobody hosts (no socket anywhere, nothing said of agents), and the
    /// window's camera auto-connects at once, as before the window hosted (the clock set).
    fn noep() {
        let t = Tmp::new("noep");
        let d = t.d.clone();
        let mut w = t.window_at("noep", None, &d, &d, "", &[]);
        let wp = w.pid();
        assert!(
            until(60.0, || camlog(&d, wp, "clock") == 1),
            "connected with the clock:\n{}",
            w.out()
        );
        assert_eq!(camlog(&d, wp, "connected"), 1);
        assert_eq!(t.sockets(), Vec::<PathBuf>::new());
        assert!(w.close().success(), "{}", w.out());
        let o = w.out();
        assert!(!o.contains("x5desk: agents:"), "{o}");
        assert_eq!(t.sockets(), Vec::<PathBuf>::new());
    }

    /// The window uses its camera's session: its Camera place with the live preview asked for (`capture`), the Camera
    /// place alone (`camera=settings`: no preview), an output on the preview alone (the Stream place, `obs` on
    /// `src=preview`, no preview): each time an agent's camera_release leaves the session.
    fn uses() {
        // what the window says once it uses the session so (the outputs' state, printed every 5 s under the hook)
        for (name, more, ready) in [
            ("uses", ",capture", None),
            ("place", ",camera=settings", None),
            ("outpv", ",live,obs,src=preview", Some("; OBS ")),
        ] {
            let t = Tmp::new(name);
            let d = t.d.clone();
            let ep = t.sock("e1");
            let mut w = t.window_with(name, &ep, &d, &d, more);
            assert!(until(60.0, || ep.exists()), "no socket:\n{}", w.out());
            let mut a = t.mcp(&ep, &d, false);
            a.kind("window", 30.0);
            assert_eq!(a.ok("camera_status", json!({}))["connection"], "on");
            if let Some(x) = ready {
                w.said(x, 15.0);
            }
            let r = a.ok("camera_release", json!({}));
            assert_eq!(r["connection"], "on", "{name}: {r}\n{}", w.out());
            assert_eq!(
                r["note"], "x5desk's window still uses the camera; it stays connected",
                "{name}: {r}"
            );
            assert_eq!(a.ok("camera_status", json!({}))["connection"], "on");
            assert_eq!(camlog(&d, w.pid(), "connected"), 1, "{name}");
            println!("  {name}: kept");
            assert!(w.close().success(), "{}", w.out());
            assert!(a.close().success(), "{}", a.stderr());
        }
    }

    /// The window encodes its user's export (the hook's `export=` of the file it shows, begun once `exportfile=`'s file
    /// is there; the run ends with that queue): an agent's export is held back meanwhile, its record saying what the
    /// window encodes, until that export ended. The window runs on its `--gpu` pick, its render worker too, warm (a
    /// still) before the user's export begins, so an agent's export reaches the hold however fast that export is.
    fn encoding() {
        let t = Tmp::new("enc");
        let d = t.d.clone();
        let src = synth(&d);
        let ep = t.sock("e1");
        let go = t.t.join("go");
        let flag = format!("--gpu={}", first_gpu(&t));
        // a flat one of 72 frames, long enough to be seen held over many looks (synth has no IMU: the player's
        // stabilisation off)
        let more = format!(",stab=off,export=flat1080,exportfile={}", go.display());
        let files = [Path::new(&flag), &short(&d)];
        let mut w = t.window_at("enc", Some(&ep), &d, &d, &more, &files);
        assert!(until(60.0, || ep.exists()), "no socket:\n{}", w.out());
        let mut a = t.mcp(&ep, &d, false);
        a.kind("window", 30.0);
        let st = json!({ "path": src, "output": 360, "width": 1920, "raft": false, "time_s": 1 });
        let r = a.call_in("render_still", st, 120);
        assert_eq!(r["result"]["isError"], false, "{r}");
        let wk = worker(&d.join("mcp.log")).expect("the worker in the log");
        let cmd = args(wk);
        assert!(cmd.contains(&flag), "the window's pick: {cmd}");
        println!("  the worker: {cmd}");
        let user = |w: &Win| w.out().contains("x5desk export:");
        // the file shown: the user's export waits for its file alone, nothing of the user's encodes (an agent's
        // export is not held back)
        w.said("x5desk: exportfile: the exports wait for", 60.0);
        let x = json!({ "path": src, "preset": "pano57", "raft": false, "stabilisation": "off" });
        let r = a.call_in("export", x.clone(), 120);
        assert_eq!(r["result"]["isError"], false, "{r}");
        let j = data(&r)["job"].clone();
        let v = a.ok("job_status", json!({ "job": j }));
        assert_ne!(
            v["phase"], "window_encoding",
            "the user's export waits for its file: {v}"
        );
        a.ok("job_cancel", json!({ "job": j }));
        assert!(!user(&w), "{}", w.out());
        std::fs::write(&go, b"").unwrap();
        // once the user's export runs (asked again until it does)
        let end = Instant::now() + Duration::from_secs(60);
        let (j, v) = loop {
            let r = a.call_in("export", x.clone(), 120);
            assert_eq!(r["result"]["isError"], false, "{r}");
            let j = data(&r)["job"].clone();
            let v = a.ok("job_status", json!({ "job": j }));
            if v["phase"] == "window_encoding" {
                break (j, v);
            }
            assert!(!user(&w), "the user's export ended first: {v}\n{}", w.out());
            assert!(Instant::now() < end, "never held back: {v}\n{}", w.out());
            a.ok("job_cancel", json!({ "job": j }));
            std::thread::sleep(Duration::from_millis(300));
        };
        let held = v["waiting_for"].as_str().unwrap_or_default().to_string();
        println!("  held: {held}");
        assert!(
            held.starts_with("x5desk's window is encoding: its user's export "),
            "{v}"
        );
        let mut n = 0;
        while !user(&w) && w.alive() {
            let v = a.ok("job_status", json!({ "job": j }));
            if v["phase"] != "window_encoding" {
                // let go once the user's export ended: its line is printed at the window's next frame
                w.said("x5desk export:", 2.0);
                break;
            }
            n += 1;
            std::thread::sleep(Duration::from_millis(200));
        }
        println!("  held over {n} looks");
        assert!(
            w.said("x5desk export:", 120.0).contains(": done,"),
            "{}",
            w.out()
        );
        // the run ends with its queue: the agent's export leaves the window's host with it
        let x = w.wait(Duration::from_secs(30));
        assert!(x.success(), "{x:?}:\n{}", w.out());
        let v = a.until(&j, 30, |v| v["finished"] == true);
        println!("  the agent's export: {} {}", v["state"], v["note"]);
        assert!(a.close().success(), "{}", a.stderr());
    }

    /// The window's tiers are its agents' config (`<agents>/mcp`), never the environment's nor the GUI's: with none
    /// it hosts and lists no tools; once the file enables `read` it lists that tier's alone.
    fn tiers() {
        let t = Tmp::new("tiers");
        let d = t.d.clone();
        std::fs::write(d.join("mcp"), "tiers = \n").unwrap();
        let ep = t.sock("e1");
        let mut w = t.window("tiers", &ep, &d, &d);
        assert!(until(60.0, || ep.exists()), "no socket:\n{}", w.out());
        let mut a = t.mcp(&ep, &d, false);
        assert_eq!(tools(&mut a), Vec::<String>::new());
        let l = std::fs::read_to_string(d.join("mcp.log")).unwrap_or_default();
        assert!(l.contains("started in x5desk's window"), "{l}");
        std::fs::write(d.join("mcp"), "tiers = read\n").unwrap();
        let mut v = vec![];
        assert!(
            until(10.0, || {
                v = tools(&mut a);
                !v.is_empty()
            }),
            "no tools"
        );
        assert!(v.contains(&"status".to_string()), "{v:?}");
        for x in ["camera_connect", "album_download", "export", "capture_mode"] {
            assert!(!v.contains(&x.to_string()), "{x}: {v:?}");
        }
        let s = a.kind("window", 10.0);
        assert_eq!(s["tiers"], json!(["read"]), "{s}");
        // no client left to elect again: the window's end removes its socket
        assert!(a.close().success(), "{}", a.stderr());
        assert!(ep.exists());
        assert!(w.close().success(), "{}", w.out());
        assert!(!ep.exists(), "the window's socket removed");
    }

    /// The lost GPU alert's restart: a GPU lost last time that is not here was the Settings pick, so the alert shows at
    /// the start; its choice `again` once `lostfile` exists (the hook's restart says what it would start): `on_exit`
    /// ends the hosting while an agent's export runs (settled as the window's close), the endpoint goes back to a front
    /// within the bound, and a window started again takes over. Then the window's device lost (`gpu-lose`): egui's
    /// renderer panics out of the event loop (on this Mac before any alert), and the window's drop ends the hosting the
    /// same way (an agent's export settled as the window's close, not as a host that just died).
    fn lost() {
        let t = Tmp::new("lost");
        let d = t.d.clone();
        let src = long(&d);
        let ep = t.sock("e1");
        let prefs = t.t.join("prefs");
        std::fs::write(&prefs, "gpu=x5desk test GPU\n").unwrap();
        let mark = "name=x5desk test GPU\nvendor=0\ndevice=0\ndriver=test\nat=0\nwhy=a test's\n";
        std::fs::write(t.t.join("gpu-lost"), mark).unwrap();
        let go = t.t.join("go");
        let more = format!(
            ",lost=again,lostfile={},prefs={}",
            go.display(),
            prefs.display()
        );
        let mut w = t.window_with("lost", &ep, &d, &d, &more);
        assert!(until(60.0, || ep.exists()), "no socket:\n{}", w.out());
        let mut a = t.mcp(&ep, &d, false);
        a.kind("window", 30.0);
        let j = exporting(&mut a, &src);
        let wk = worker(&d.join("mcp.log")).expect("the worker in the log");
        // the pick is not here: the window on Automatic, so the worker too
        let cmd = args(wk);
        assert!(!cmd.contains("--gpu"), "{cmd}");
        std::fs::write(&go, b"").unwrap();
        let t1 = Instant::now();
        let x = w.wait(END);
        let o = w.out();
        assert!(x.success(), "{x:?}:\n{o}");
        assert!(o.contains("x5desk: lost=again: would start"), "{o}");
        assert!(
            o.contains("x5desk: agents: the endpoint handed back in"),
            "{o}"
        );
        a.kind("headless", 20.0);
        println!(
            "  the alert's restart: a front hosts {} after the choice",
            secs(t1)
        );
        assert!(
            t1.elapsed() < Duration::from_secs(7 + 4),
            "{:?}",
            t1.elapsed()
        );
        let v = a.ok("job_status", json!({ "job": j }));
        assert_eq!(
            (&v["state"], &v["note"]),
            (&json!("cancelled"), &json!("x5desk's window closed")),
            "{v}"
        );
        assert!(until(5.0, || gone(wk)), "the render worker went with it");
        let mut w2 = t.window("lost2", &ep, &d, &d);
        let s = a.kind("window", 60.0);
        println!("  taken over again: {}", s["host"]["id"]);
        assert!(w2.close().success(), "{}", w2.out());
        a.kind("headless", 20.0);
        // the device lost: the loss after the export began (the window bound in a second or two)
        let p2 = t.t.join("p2").join("prefs");
        std::fs::create_dir_all(p2.parent().unwrap()).unwrap();
        let more = format!(",gpu-lose=15,prefs={}", p2.display());
        let mut w3 = t.window_with("lost3", &ep, &d, &d, &more);
        let s = a.kind("window", 60.0);
        println!("  lost3 hosts: {}", s["host"]["id"]);
        let j = exporting(&mut a, &src);
        let wk = worker(&d.join("mcp.log")).expect("the worker in the log");
        assert_eq!(ppid(wk), Some(w3.pid()));
        assert!(
            !w3.out().contains("x5desk: gpu-lose: Device::destroy"),
            "the export began only after the loss:\n{}",
            w3.out()
        );
        w3.said("x5desk: gpu-lose: Device::destroy", 60.0);
        let t1 = Instant::now();
        a.kind("headless", 20.0);
        println!(
            "  the device lost: a front hosts {} after the loss",
            secs(t1)
        );
        assert!(
            t1.elapsed() < Duration::from_secs(7 + 5),
            "{:?}",
            t1.elapsed()
        );
        let x = w3.wait(END);
        let o = w3.out();
        assert!(o.contains("panicked"), "{x:?}:\n{o}");
        println!("  ended by egui's renderer's panic on the lost device ({x:?})");
        let v = a.ok("job_status", json!({ "job": j }));
        assert_eq!(
            (&v["state"], &v["note"]),
            (&json!("cancelled"), &json!("x5desk's window closed")),
            "its hosting ended by the window's drop, not left: {v}"
        );
        assert!(until(5.0, || gone(wk)), "no render worker left");
        assert!(a.close().success(), "{}", a.stderr());
    }
}
