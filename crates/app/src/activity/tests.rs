//! Activity's logic: the MCP host's job files read (lines that don't parse left out), its reading and a dead host's
//! jobs merged in, the agents' rows, the groups and the filter, the header's counts, and a cancel reaching a host.

use super::{host::*, *};
use serde_json::{Value, json};
use std::{
    collections::HashMap,
    path::Path,
    time::{Duration, Instant, SystemTime, UNIX_EPOCH},
};

fn tmp(n: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("x5desk-act-{n}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

fn ms(t: SystemTime) -> u64 {
    t.duration_since(UNIX_EPOCH).unwrap().as_millis() as u64
}

/// A host's files in `d`: a download job of two files (one done, one waiting), an export done, a still unfinished,
/// and lines that don't parse in both job files (no JSON, no UTF-8, no job).
fn files(d: &Path) -> [SystemTime; 3] {
    // as kept: in ms
    let now = UNIX_EPOCH + Duration::from_millis(ms(SystemTime::now()));
    let t = [0, 1, 2].map(|s| now - Duration::from_secs(60 - s));
    let a = d.join("agent");
    let uri = |e: &str| format!("/DCIM/Camera01/VID_20260201_101010_00_700.{e}");
    let dst = |e: &str| a.join(format!("VID_20260201_101010_00_700.{e}"));
    let job = json!({
        "job": "h1.ab12-1", "keys": ["/DCIM/Camera01/VID_20260201_101010_700_"], "at_ms": ms(t[0]),
        "files": [
            { "uri": uri("insv"), "dst": dst("insv"), "size": 1000 },
            { "uri": uri("lrv"), "dst": dst("lrv") },
        ],
    });
    let mut j =
        format!("# x5desk mcp jobs: one JSON object a line\n{job}\nnot json\n").into_bytes();
    j.extend(b"\xff\xfe\n{\"job\": 7}\n");
    std::fs::write(d.join("mcp-jobs"), j).unwrap();
    let q = format!(
        "done\t{}\t\t{}\nqueued\t{}\t\t{}\n",
        uri("insv"),
        dst("insv").display(),
        uri("lrv"),
        dst("lrv").display()
    );
    std::fs::write(d.join("mcp-downloads"), q).unwrap();
    let export = json!({
        "job": "h1.ab12-2", "kind": "export", "at_ms": ms(t[1]), "src": ["/v/VID_20260116_152935_00_603.insv"],
        "dst": a.join("VID_20260116_152935_00_603_flat1080.mp4"), "lane": "export",
        "settings": { "preset": "flat1080", "output": "flat", "width": 1920, "height": 1080, "blur": ["faces"] },
        "frames": 1886, "bytes": 1, "end": { "state": "done", "frames": 1886, "secs": 72.4, "bytes": 154_000_000 },
    });
    let still = json!({
        "job": "h1.ab12-3", "kind": "still", "at_ms": ms(t[2]), "src": ["/v/VID_20260116_153856_00_604.insv"],
        "dst": a.join("VID_20260116_153856_00_604_0210.jpg"), "lane": "still",
        "settings": { "output": "360", "width": 5760, "height": 2880, "time_s": 130.0, "blur": [] },
        "frames": 1, "bytes": 1,
    });
    let r = format!(
        "# x5desk mcp renders: one JSON object a line\n{export}\n{{\"job\": \"x\"}}\n{still}\n"
    );
    std::fs::write(d.join("mcp-renders"), r).unwrap();
    t
}

/// The files as the window reads them: oldest first, a download job's state from the queue (a running one is kept as
/// queued), a render's from its end; what each makes; lines that don't parse counted and left out; no files, no jobs.
#[test]
fn read_files() {
    let d = tmp("read");
    let t = files(&d);
    let (v, bad) = read(&d).unwrap();
    assert_eq!(bad, 4);
    let s: Vec<(&str, &str, SystemTime)> = v.iter().map(|j| (j.h.as_str(), j.st, j.at)).collect();
    assert_eq!(
        s,
        [
            ("h1.ab12-1", "queued", t[0]),
            ("h1.ab12-2", "done", t[1]),
            ("h1.ab12-3", "queued", t[2])
        ]
    );
    assert_eq!((&v[0].what, v[0].bytes), (&What::Dl(2), 1000));
    assert_eq!(
        v[1].what,
        What::Export("Flat 1080p H.264 · faces blurred".into())
    );
    assert_eq!((v[1].secs, v[1].bytes), (72.4, 154_000_000));
    let still = What::Still(
        "VID_20260116_153856_00_604.insv".into(),
        130.0,
        [5760, 2880],
    );
    assert_eq!((&v[2].what, v[2].total), (&still, 1));
    // the queue was read, never written
    assert!(!d.join("mcp-downloads.new").exists());
    let none = tmp("read-none");
    assert_eq!(read(&none).unwrap(), (vec![], 0));
    let _ = std::fs::remove_dir_all(&d);
    let _ = std::fs::remove_dir_all(&none);
}

/// The host's `job_list` by handle: downloads in bytes, renders in frames, the note; a row without a handle, a kind or
/// a known state left out.
#[test]
fn live_rows() {
    let v = json!({ "jobs": [
        { "job": "a-1", "kind": "download", "state": "running", "done_bytes": 5, "total_bytes": 9,
          "note": "waits for the camera: call camera_connect" },
        { "job": "a-2", "kind": "export", "state": "queued", "frames_done": 0, "frames_total": 655 },
        { "job": "a-3", "kind": "still", "state": "sideways" },
        { "kind": "export", "state": "done" },
        { "job": "a-5", "state": "done" },
    ], "total": 5 });
    let m = live(&v);
    assert_eq!(m.len(), 2);
    let l = &m["a-1"];
    assert_eq!((l.st, l.done, l.total), ("running", 5, 9));
    assert!(l.note.as_deref().unwrap().contains("camera_connect"));
    assert_eq!((m["a-2"].st, m["a-2"].total), ("queued", 655));
    assert!(live(&json!({ "nothing": 1 })).is_empty());
}

/// An answer: a protocol error and a tool's error are why, a result its structured content.
#[test]
fn answers() {
    let e = json!({ "jsonrpc": "2.0", "id": 1, "error": { "code": -32602, "message": "unknown tool" } });
    assert_eq!(answer(&e), Err("unknown tool".into()));
    let r = json!({ "id": 2, "result": { "isError": true, "content": [{ "type": "text", "text": "not enabled" }] } });
    assert_eq!(answer(&r), Err("not enabled".into()));
    let ok =
        json!({ "id": 3, "result": { "isError": false, "structuredContent": { "jobs": [] } } });
    assert_eq!(answer(&ok), Ok(json!({ "jobs": [] })));
}

fn job(h: &str, what: What, st: &'static str) -> Job {
    Job {
        h: h.into(),
        what,
        dst: PathBuf::from(format!("/a/agent/{h}.mp4")),
        at: SystemTime::now(),
        st,
        done: 0,
        total: 0,
        err: String::new(),
        secs: 0.0,
        bytes: 0,
        note: None,
        rate: None,
    }
}

/// With the host's reading a job takes its state and progress, its rate from a second on; without a host an
/// unfinished render ends cancelled as the next host settles it, a download stopped; a host without a reading changes
/// nothing.
#[test]
fn merged() {
    let v = vec![
        job("a-1", What::Dl(2), "queued"),
        job("a-2", What::Export("x".into()), "queued"),
        job("a-3", What::Export("x".into()), "done"),
    ];
    let mut seen = HashMap::new();
    let t0 = Instant::now();
    let gone = merge(v.clone(), false, None, &mut seen, t0);
    let st: Vec<&str> = gone.iter().map(|j| j.st).collect();
    assert_eq!(st, ["stopped", "cancelled", "done"]);
    assert_eq!(gone[1].err, ::mcp::renders::GONE);
    assert_eq!(merge(v.clone(), true, None, &mut seen, t0), v);
    let l = |st, done, total| Live {
        st,
        done,
        total,
        note: None,
    };
    let mut m = HashMap::from([
        ("a-1".to_string(), l("running", 1000, 4000)),
        ("a-2".to_string(), l("running", 10, 100)),
    ]);
    let a = merge(v.clone(), true, Some(&m), &mut seen, t0);
    assert_eq!(
        (a[1].st, a[1].done, a[1].total, a[1].rate),
        ("running", 10, 100, None)
    );
    m.insert("a-2".into(), l("running", 50, 100));
    let b = merge(
        v.clone(),
        true,
        Some(&m),
        &mut seen,
        t0 + Duration::from_secs(2),
    );
    assert_eq!(b[1].rate, Some(20.0));
    assert_eq!(b[0].rate, None, "no progress since the first reading");
    m.insert("a-2".into(), l("done", 100, 100));
    merge(v, true, Some(&m), &mut seen, t0 + Duration::from_secs(3));
    assert_eq!(
        seen.keys().collect::<Vec<_>>(),
        ["a-1"],
        "a finished job's rate goes"
    );
}

/// An agent's rows as the design draws them: an export running with its frames, rate and time left, and Cancel; a
/// still done with its size; one waiting after the one before it in its lane, Cancel only while its host runs; a
/// failure in the danger colour.
#[test]
fn agent_rows() {
    let mut r = job("a-1", What::Export("Flat 1080p H.264".into()), "running");
    (r.done, r.total, r.rate) = (1240, 4376, Some(44.0));
    r.dst = "/a/agent/VID_20260116_155612_00_608_flat1080.mp4".into();
    let x = agent(&r, 0, None, true, None);
    assert_eq!(
        (x.kind, x.grp, x.name.as_str(), x.sub.as_str()),
        (
            Kind::Agent,
            0,
            "VID_20260116_155612_00_608_flat1080.mp4",
            "Export for an agent · Flat 1080p H.264 → agent folder"
        )
    );
    assert_eq!(
        (x.s1.as_str(), x.s2.as_str()),
        ("1240 of 4376 frames", "44.0 frames/s · 1:11 left")
    );
    assert!((x.bar.unwrap() - 1240.0 / 4376.0).abs() < 1e-6);
    assert_eq!(x.acts, [Act::Cancel]);
    let mut s = job(
        "a-2",
        What::Still(
            "VID_20260116_153856_00_604.insv".into(),
            130.0,
            [5760, 2880],
        ),
        "done",
    );
    s.secs = 4.2;
    let x = agent(&s, 1, None, true, None);
    assert_eq!(
        x.sub,
        "Still for an agent · VID …604 at 2:10.00 → agent folder"
    );
    assert_eq!(
        (x.grp, x.s1.as_str(), x.s2.as_str(), &x.acts[..]),
        (2, "Done in 0:04", "5760 × 2880 JPEG", &[Act::Show][..])
    );
    let w = job("a-3", What::Export("x".into()), "queued");
    let x = agent(&w, 2, Some(&r), true, None);
    assert_eq!(
        (x.grp, x.s1.as_str(), x.s2.as_str()),
        (1, "Queued", "after VID …flat1080")
    );
    assert_eq!(x.acts, [Act::Cancel]);
    assert!(agent(&w, 2, None, false, None).acts.is_empty());
    let mut d = job("a-4", What::Dl(2), "queued");
    d.note = Some("waits for the camera: call camera_connect".into());
    let x = agent(&d, 3, None, true, None);
    assert_eq!(
        (x.s2.as_str(), x.sub.as_str()),
        (
            "waiting for the camera",
            "Download for an agent · 2 files → agent folder"
        )
    );
    let mut f = job("a-5", What::Export("x".into()), "failed");
    f.err = "the GPU was lost".into();
    let x = agent(&f, 4, None, true, None);
    assert_eq!(
        (x.bad, x.s1.as_str(), x.s2.as_str()),
        (true, "Failed", "the GPU was lost")
    );
}

fn r(kind: Kind, grp: usize, name: &str) -> Row {
    Row {
        kind,
        i: 0,
        grp,
        icon: DOWNLOAD,
        name: name.into(),
        tip: String::new(),
        sub: String::new(),
        bar: None,
        s1: String::new(),
        s2: String::new(),
        why: None,
        bad: false,
        acts: vec![],
    }
}

/// The groups in order with only the kind shown, empty ones left out; the header counts every kind.
#[test]
fn groups_and_filter() {
    let rows = [
        r(Kind::Download, 3, "old"),
        r(Kind::Download, 0, "dl"),
        r(Kind::Export, 1, "ex"),
        r(Kind::Agent, 0, "ag"),
        r(Kind::Agent, 2, "done"),
    ];
    let names = |s| {
        groups(&rows, s)
            .into_iter()
            .map(|(g, v)| (g, v.iter().map(|r| r.name.as_str()).collect::<Vec<_>>()))
            .collect::<Vec<_>>()
    };
    assert_eq!(
        names(None),
        [
            (0, vec!["dl", "ag"]),
            (1, vec!["ex"]),
            (2, vec!["done"]),
            (3, vec!["old"])
        ]
    );
    assert_eq!(
        names(Some(Kind::Agent)),
        [(0, vec!["ag"]), (2, vec!["done"])]
    );
    assert_eq!(names(Some(Kind::Export)), [(1, vec!["ex"])]);
    assert_eq!(
        head(3, 2),
        "3 running · 2 waiting · downloads, exports and agents' jobs"
    );
    assert_eq!(
        head(0, 0),
        "Nothing running · downloads, exports and agents' jobs"
    );
    assert_eq!(
        head(0, 1),
        "1 waiting · downloads, exports and agents' jobs"
    );
    assert_eq!(
        ["downloads", "exports", "agents", "", "x"].map(Kind::parse),
        [
            Some(Kind::Download),
            Some(Kind::Export),
            Some(Kind::Agent),
            None,
            None
        ]
    );
    assert_eq!(short("VID_20260117_135110_00_631.insv"), "VID …631");
    assert_eq!(short("plain.mp4"), "plain");
    let t = UNIX_EPOCH + Duration::from_secs(86400 * 3 + 3600);
    assert_eq!((day(t, 0), day(t, -7200), day(t, 23 * 3600)), (3, 2, 4));
}

/// The agents' rows: the unfinished ones and those finished today, not older ones (the host keeps them) nor those
/// Clear finished took off.
#[test]
fn agents_today() {
    let ctx = egui::Context::default();
    let mut a = Agents::new(&ctx, None, Ok(None));
    let mut old = job("a-1", What::Export("x".into()), "done");
    old.at = SystemTime::now() - Duration::from_secs(3 * 86400);
    let v = vec![
        old,
        job("a-2", What::Export("x".into()), "done"),
        job("a-3", What::Export("x".into()), "running"),
    ];
    *a.snap.lock().unwrap() = Snap {
        jobs: v,
        read: true,
        host: true,
        ..Default::default()
    };
    let names = |a: &mut Agents| a.rows().into_iter().map(|r| r.name).collect::<Vec<_>>();
    assert_eq!(names(&mut a), ["a-2.mp4", "a-3.mp4"]);
    assert_eq!(a.busy(), 1);
    a.clear();
    assert_eq!(names(&mut a), ["a-3.mp4"]);
}

/// Waits up to `secs` for `f`.
fn until(secs: u64, mut f: impl FnMut() -> bool) -> bool {
    let end = Instant::now() + Duration::from_secs(secs);
    while Instant::now() < end {
        if f() {
            return true;
        }
        std::thread::sleep(Duration::from_millis(20));
    }
    false
}

/// A cancel reaches the host: nothing is asked of a host while Activity doesn't show its jobs; shown, its
/// `job_list` (MCP 2026-07-28, no handshake) gives the export's progress; Cancel sends `job_cancel` with its handle,
/// and the export ends as the host settles it. The host here is a socket of the test's answering as the host would.
#[cfg(unix)]
#[test]
fn cancel_reaches_the_host() {
    use std::io::{BufRead, BufReader, Write};
    let d = tmp("cancel");
    let rec = json!({
        "job": "t1.0000-1", "kind": "export", "at_ms": ms(SystemTime::now()), "src": ["/v/v627.insv"],
        "dst": d.join("agent/v627_flat1080.mp4"), "lane": "export", "settings": { "preset": "flat1080" },
        "frames": 100, "bytes": 1,
    });
    std::fs::write(d.join("mcp-renders"), format!("{rec}\n")).unwrap();
    // the lock a host holds while it runs
    let lock = std::fs::File::create(d.join("mcp-downloads.lock")).unwrap();
    lock.lock().unwrap();
    let ep = d.join("mcp.sock");
    let l = std::os::unix::net::UnixListener::bind(&ep).unwrap();
    let (tx, rx) = std::sync::mpsc::channel::<(String, Value, Value)>();
    std::thread::spawn(move || {
        let (s, _) = l.accept().unwrap();
        let mut w = s.try_clone().unwrap();
        let mut cancelled = false;
        for line in BufReader::new(s).lines() {
            let Ok(line) = line else { return };
            let v: Value = serde_json::from_str(&line).unwrap();
            let p = &v["params"];
            let name = p["name"].as_str().unwrap_or("").to_string();
            cancelled |= name == "job_cancel";
            let st = if cancelled { "cancelled" } else { "running" };
            let sc = match name.as_str() {
                "job_list" => json!({ "jobs": [{ "job": "t1.0000-1", "kind": "export", "state": st,
                                                 "frames_done": 40, "frames_total": 100 }], "total": 1 }),
                _ => json!({ "job": "t1.0000-1", "state": st }),
            };
            let a = json!({ "jsonrpc": "2.0", "id": v["id"], "result": { "isError": false, "structuredContent": sc,
                                                                         "content": [] } });
            writeln!(w, "{a}").unwrap();
            let _ = tx.send((name, p["arguments"].clone(), p["_meta"].clone()));
        }
    });
    let ctx = egui::Context::default();
    let mut a = Agents::new(&ctx, Some((d.clone(), Some(d.join("agent")))), Ok(Some(ep)));
    assert!(
        until(10, || a.snap.lock().unwrap().host),
        "the lock says a host runs"
    );
    assert!(
        rx.recv_timeout(Duration::from_millis(1500)).is_err(),
        "asked while not shown"
    );
    a.look.store(true, std::sync::atomic::Ordering::Relaxed);
    let s1 = |a: &mut Agents| a.rows().first().map(|r| r.s1.clone());
    assert!(
        until(10, || s1(&mut a).as_deref() == Some("40 of 100 frames")),
        "{:?}",
        s1(&mut a)
    );
    let (n, args, meta) = rx.recv().unwrap();
    assert_eq!((n.as_str(), &args), ("job_list", &json!({ "limit": 500 })));
    assert_eq!(
        meta["io.modelcontextprotocol/protocolVersion"],
        "2026-07-28"
    );
    let rows = a.rows();
    assert_eq!(rows[0].acts, [Act::Cancel]);
    assert_eq!(a.act(rows[0].i, Act::Cancel), Ok(None));
    assert!(
        until(10, || s1(&mut a).as_deref() == Some("Canceled")),
        "{:?}",
        s1(&mut a)
    );
    let got: Vec<(String, Value)> = rx.try_iter().map(|x| (x.0, x.1)).collect();
    assert!(
        got.contains(&("job_cancel".into(), json!({ "job": "t1.0000-1" }))),
        "{got:?}"
    );
    assert!(a.err().is_none());
    drop(a);
    let _ = std::fs::remove_dir_all(&d);
}
