//! x5desk's window hosts agents ([`Hosting`], unix): on a tokio runtime of its own it takes the endpoint over
//! ([`endpoint::take`]: nobody hosts, or a headless `x5desk mcp` host yields; one that is busy finishes its jobs first,
//! asked again with the same token so its wait lasts, and may lend the camera meanwhile), then runs a host over the
//! window's own workers ([`Host::attach`]) and serves the endpoint's connections on it; the window's own connection
//! ([`Hosting::local`]) is the privileged client `window`. While another hosts and stays (another window, an older
//! `x5desk mcp`, one that does not answer or drops the yield) it asks again every [`AGAIN`]; one that cannot host (the
//! endpoint, its bind, the host's start failed) asks again only when told to ([`Hosting::retry`],
//! [`Hosting::take_now`]), so no host is made to yield again and again for nothing. When a host lends the camera, or
//! once the window hosts unless its camera came on after a lend's connect, the window's own connect goes to its camera
//! worker (its clock set) if its auto-connect is on and the camera is plugged in for the app and not connected. Its end
//! hands the endpoint back within a bound: calls refused, the socket removed, the connections ended (the fronts elect
//! again; one hosts headless and waits for the kept files), the attached end, the runtime ended with
//! `shutdown_timeout` (on a thread of its own when the end is called on a runtime's thread).

use crate::{
    Host, Opts,
    endpoint::{self, ANSWER, Ask, Busy, POLL, Take},
    front,
    host::{Attach, Recording, Unfinished},
};
use cam::camera::{Cmd, Conn as Link, Info, Up};
use link::Plug;
use std::{
    os::unix::net,
    path::PathBuf,
    sync::{
        Arc, Mutex,
        atomic::{AtomicBool, Ordering::Relaxed},
        mpsc::{self, Sender},
    },
    time::{Duration, Instant, SystemTime},
};
use tokio::{runtime::Runtime, task::JoinHandle};
use tokio_util::sync::CancellationToken;

/// How often a window that another hosts (another window, an older `x5desk mcp`, one that did not answer) asks again.
#[cfg(not(test))]
pub const AGAIN: Duration = Duration::from_secs(30);
#[cfg(test)]
pub const AGAIN: Duration = Duration::from_secs(1);

/// A bound for [`Hosting::end_blocking`] that lets the attached end finish: its worst case without a render (a
/// recording's stop 3 s, the lane's ack 3 s; `host::WINDOW_STOPPING`, `host::LANE`) and the runtime's end. A shorter
/// one leaves what is unfinished to the next host (renders settled by identity, the queue as saved last).
pub const END: Duration = Duration::from_secs(7);

/// What the window says while an older `x5desk mcp` hosts.
pub const OLD: &str = "An older x5desk mcp hosts; restart the agent's session";

/// What the window says while the host closes the connection without answering its yield.
pub const DROPPED: &str = "the x5desk mcp that hosts closed the connection without answering";

/// Where the window's hosting is.
#[derive(Clone, Debug, PartialEq)]
pub enum HostSt {
    /// taking the endpoint over
    Starting,
    /// a headless host finishes its jobs first (renders, its recording, a delete), asked again every `busy.retry`;
    /// "Take over now" ([`Hosting::take_now`]) ends them
    Waiting { busy: Busy },
    /// the window hosts: so many agents' connections (not the window's own)
    Hosting { clients: usize },
    /// another hosts and stays (another window, an older `x5desk mcp`, one that did not answer, dropped the yield or
    /// said it yields but did not end): asked again later
    Client { why: String },
    /// the window cannot host (the endpoint, its bind, the host's start): tried again only when told to
    /// ([`Hosting::retry`], [`Hosting::take_now`])
    Failed(String),
    /// the window's end began: the endpoint handed back
    Ending,
}

/// What the runtime's tasks and the window share.
struct Me {
    st: Mutex<HostSt>,
    /// the window's host once it serves
    host: Mutex<Option<Arc<Host>>>,
    accept: Mutex<Option<JoinHandle<()>>>,
    driver: Mutex<Option<JoinHandle<()>>>,
    /// the end: the driver and the accept loop stop
    stop: CancellationToken,
    /// the end: a takeover under way gives up ([`Ask::stop`])
    halt: Arc<AtomicBool>,
    /// "Take over now": the next ask forces
    force: AtomicBool,
    wake: tokio::sync::Notify,
    /// the window's camera as its worker said last
    info: Mutex<Info>,
    /// the window paused agents (applied to its host once it serves; set under `host`)
    paused: AtomicBool,
    /// the end began; its done signal until waited for
    ending: AtomicBool,
    done: Mutex<Option<mpsc::Receiver<()>>>,
}

impl Me {
    /// Its state, unless the end began (its state stays).
    fn set(&self, st: HostSt) {
        let mut g = self.st.lock().unwrap();
        if !self.ending.load(Relaxed) {
            *g = st
        }
    }
}

/// x5desk's window's hosting (module doc).
pub struct Hosting {
    rt: Option<Runtime>,
    me: Arc<Me>,
}

impl Hosting {
    /// Starts hosting at endpoint `ep` with `o` (the window's tiers, folders, render backend) over the window's
    /// workers `a`: a 2-worker runtime (as `x5desk mcp`'s), the takeover on its blocking thread, then
    /// [`Host::attach`] and the accept loop. Fails only when the runtime cannot be made.
    pub fn start(o: Opts, a: Attach, ep: PathBuf) -> Result<Hosting, String> {
        let rt = tokio::runtime::Builder::new_multi_thread()
            .worker_threads(2)
            .thread_name("x5-mcp-window")
            .enable_all()
            .build()
            .map_err(|e| format!("x5desk's window's agents' host: {e}"))?;
        let me = Arc::new(Me {
            st: Mutex::new(HostSt::Starting),
            host: Mutex::default(),
            accept: Mutex::default(),
            driver: Mutex::default(),
            stop: CancellationToken::new(),
            halt: Arc::default(),
            force: AtomicBool::new(false),
            wake: tokio::sync::Notify::new(),
            info: Mutex::default(),
            paused: AtomicBool::new(false),
            ending: AtomicBool::new(false),
            done: Mutex::default(),
        });
        let d = rt.spawn(drive(me.clone(), o, a, ep));
        *me.driver.lock().unwrap() = Some(d);
        Ok(Hosting { rt: Some(rt), me })
    }

    /// Where it is.
    pub fn state(&self) -> HostSt {
        if !self.me.ending.load(Relaxed)
            && let Some(h) = self.host()
        {
            return match h.is_closed() {
                false => HostSt::Hosting {
                    clients: h.clients(),
                },
                // the window's camera worker ended
                true => HostSt::Failed("the window's host ended with its camera worker".into()),
            };
        }
        self.me.st.lock().unwrap().clone()
    }

    /// "Take over now": the busy host is asked again at once, with `force` (its renders cancelled, its recording
    /// stopped).
    pub fn take_now(&self) {
        self.me.force.store(true, Relaxed);
        self.me.wake.notify_one()
    }

    /// Asks again at once, without `force`: after the window could not host ([`HostSt::Failed`]), or while it waits
    /// or another hosts.
    pub fn retry(&self) {
        self.me.wake.notify_one()
    }

    pub(crate) fn host(&self) -> Option<Arc<Host>> {
        self.me.host.lock().unwrap().clone()
    }

    /// What a quit would end of agents' ([`Host::unfinished`]); nothing while the window does not host.
    pub fn unfinished(&self) -> Unfinished {
        self.host().map(|h| h.unfinished()).unwrap_or_default()
    }

    /// Pauses agents while the window is open ([`Host::pause`]), also before it hosts (under the host's lock, as the
    /// start of serving applies it: no press is lost meanwhile).
    pub fn pause(&self, on: bool) {
        let g = self.me.host.lock().unwrap();
        self.me.paused.store(on, Relaxed);
        if let Some(h) = &*g {
            h.pause(on)
        }
    }

    pub fn paused(&self) -> bool {
        self.me.paused.load(Relaxed)
    }

    /// Cancels every agents' job ([`Host::stop_jobs`]): how many.
    pub fn stop_jobs(&self) -> usize {
        self.host().map_or(0, |h| h.stop_jobs())
    }

    /// The newest tool calls ([`Host::calls`]).
    pub fn calls(&self) -> Vec<(SystemTime, String)> {
        self.host().map(|h| h.calls()).unwrap_or_default()
    }

    /// Why the kept files stay in memory ([`Host::memory`]).
    pub fn memory(&self) -> Option<String> {
        self.host().and_then(|h| h.memory().map(String::from))
    }

    /// The recording an agent started through the window's host ([`Host::recording`]).
    pub fn recording(&self) -> Option<Recording> {
        self.host().and_then(|h| h.recording())
    }

    /// Stops that recording ([`Host::stop_own`], blocking up to 5 s).
    pub fn stop_own(&self) -> Option<String> {
        self.host().and_then(|h| h.stop_own())
    }

    /// A connection to the window's host served as its own client `window` ([`Host::serve_window`]: its job tools
    /// whatever the tiers say): the window's end of a socket pair; none while it does not host.
    pub fn local(&self) -> Option<net::UnixStream> {
        let (h, rt) = (self.host()?, self.rt.as_ref()?);
        let (a, b) = net::UnixStream::pair().ok()?;
        b.set_nonblocking(true).ok()?;
        rt.spawn(async move {
            let s = match tokio::net::UnixStream::from_std(b) {
                Ok(s) => s,
                Err(e) => return h.log().line(&format!("window: {e}")),
            };
            let (r, w) = s.into_split();
            if let Err(e) = h.serve_window(r, w).await {
                h.log().line(&e)
            }
        });
        Some(a)
    }

    /// Begins the end without waiting for it (module doc).
    pub fn end_async(&self) {
        self.begin();
    }

    /// The end begun (once): calls refused, then the takeover given up, an attach under way dropped (it lets go of
    /// the lane and the kept files), the accept loop ended (its listener's drop removes the socket: the window holds
    /// no election's lock), the attached end ([`Host::shutdown`]: serving ends, the fronts elect again). Its done
    /// signal (kept for a wait after `end_async`).
    fn begin(&self) {
        if self.me.ending.swap(true, Relaxed) {
            return;
        }
        *self.me.st.lock().unwrap() = HostSt::Ending;
        {
            let h = self.me.host.lock().unwrap();
            if let Some(h) = &*h {
                h.sh.yielding.store(true, Relaxed)
            }
            self.me.halt.store(true, Relaxed);
            self.me.stop.cancel();
        }
        self.me.wake.notify_one();
        let Some(rt) = self.rt.as_ref() else { return };
        let (tx, rx) = mpsc::channel();
        *self.me.done.lock().unwrap() = Some(rx);
        let me = self.me.clone();
        rt.spawn(async move {
            let d = me.driver.lock().unwrap().take();
            if let Some(mut d) = d
                && tokio::time::timeout(Duration::from_millis(200), &mut d)
                    .await
                    .is_err()
            {
                d.abort();
                let _ = d.await;
            }
            let a = me.accept.lock().unwrap().take();
            if let Some(a) = a {
                let _ = a.await;
            }
            let h = me.host.lock().unwrap().take();
            if let Some(h) = h {
                h.shutdown().await
            }
            let _ = tx.send(());
        });
    }

    /// Ends hosting ([`Hosting::end_async`]) and waits for it up to `bound` ([`END`] lets the attached end finish);
    /// then the runtime ends within what is left of it (`shutdown_timeout`, never a plain drop: a takeover's thread or
    /// a slow end does not hold the window's quit). Blocks; called on a runtime's thread (tokio ends no runtime there),
    /// the wait and the runtime's end run on a thread of their own. Whether the end came within the bound.
    pub fn end_blocking(mut self, bound: Duration) -> bool {
        self.finish(bound)
    }

    fn finish(&mut self, bound: Duration) -> bool {
        let t = Instant::now();
        self.begin();
        let rx = self.me.done.lock().unwrap().take();
        let rt = self.rt.take();
        let end = move || {
            let done = rx.is_some_and(|rx| rx.recv_timeout(bound).is_ok());
            if let Some(rt) = rt {
                rt.shutdown_timeout(
                    bound
                        .saturating_sub(t.elapsed())
                        .max(Duration::from_millis(50)),
                )
            }
            done
        };
        if tokio::runtime::Handle::try_current().is_err() {
            return end();
        }
        let (tx, rx) = mpsc::channel();
        std::thread::spawn(move || {
            let _ = tx.send(end());
        });
        let left = bound.saturating_sub(t.elapsed()) + Duration::from_millis(200);
        rx.recv_timeout(left).unwrap_or(false)
    }
}

impl Drop for Hosting {
    /// Ends as [`Hosting::end_blocking`] with [`END`] (blocking), unless ended already.
    fn drop(&mut self) {
        if self.rt.is_some() {
            self.finish(END);
        }
    }
}

/// The window's camera as its worker says now (blocking, up to a second): a copy of its reports asked for, whose first
/// is its current `Info`, then let go of (the worker drops it at its next report); the one read last if it does not
/// answer.
fn info(me: &Me, cam: &Sender<Cmd>) -> Info {
    let (tx, rx) = mpsc::channel();
    if cam.send(Cmd::Tee(tx)).is_ok()
        && let Ok(Up::Info(i)) = rx.recv_timeout(Duration::from_secs(1))
    {
        *me.info.lock().unwrap() = i
    }
    me.info.lock().unwrap().clone()
}

/// Whether the window wants the camera (blocking): its auto-connect on, the camera plugged in for the app.
fn want(me: &Me, a: &Attach) -> bool {
    a.auto.load(Relaxed) && info(me, &a.cam).plug == Some(Plug::App)
}

/// The window's own connect (its clock set, as at any start of the window), when it wants the camera and its worker
/// is not connected (blocking: on a blocking thread): after a host lent it the camera, and once the window hosts
/// unless its camera came on after a lend's connect (the claim another process refused is not retried by the worker;
/// once it came on, the window's Disconnect meanwhile stands).
fn connect(me: &Me, a: &Attach) {
    if a.auto.load(Relaxed) {
        let i = info(me, &a.cam);
        if i.plug == Some(Plug::App) && i.conn == Link::Off {
            let _ = a.cam.send(Cmd::Connect { clock: true });
        }
    }
}

/// [`connect`] on a blocking thread.
async fn connect_off(me: &Arc<Me>, a: &Attach) {
    let (me, a) = (me.clone(), a.clone());
    let _ = tokio::task::spawn_blocking(move || connect(&me, &a)).await;
}

/// The takeover and the start of serving (module doc): asked again while another hosts, every `retry` while a busy
/// host's wait lasts; after a failure only when told to.
async fn drive(me: Arc<Me>, o: Opts, a: Attach, ep: PathBuf) {
    let token = format!("{:016x}{:016x}", crate::job::random(), crate::job::random());
    // the window's own connect went when the host lent the camera; its camera came on after it
    let (mut lent, mut on) = (false, false);
    loop {
        if me.stop.is_cancelled() {
            return;
        }
        let (p, me2, a2) = (ep.clone(), me.clone(), a.clone());
        let (force, token2) = (me.force.swap(false, Relaxed), token.clone());
        let t = tokio::task::spawn_blocking(move || {
            let ask = Ask {
                force,
                want_camera: want(&me2, &a2),
                token: token2,
                stop: me2.halt.clone(),
            };
            endpoint::take(&p, &ask)
        })
        .await;
        // as read before this ask
        on |= lent && me.info.lock().unwrap().conn == Link::On;
        // none: until told to ask again
        let wait = match t {
            Ok(Take::Bound(l)) => {
                if me.stop.is_cancelled() {
                    return;
                }
                me.set(HostSt::Starting);
                match Host::attach(o.clone(), a.clone()).await {
                    // kept before anything awaits again: the end finds it, whenever it aborts this task
                    Ok(h) => {
                        {
                            let mut g = me.host.lock().unwrap();
                            // the end began meanwhile and found no host: it ends this one once this task is done
                            if me.stop.is_cancelled() {
                                h.sh.yielding.store(true, Relaxed);
                                *g = Some(h);
                                drop(l);
                                return;
                            }
                            *g = Some(h.clone());
                            // under the host's lock, as `Hosting::pause` sets it
                            if me.paused.load(Relaxed) {
                                h.pause(true)
                            }
                            let x = tokio::spawn(front::accept(h, l, me.stop.clone()));
                            *me.accept.lock().unwrap() = Some(x);
                        }
                        if !on {
                            connect_off(&me, &a).await
                        }
                        return;
                    }
                    // the listener dropped: its socket goes; the host that yielded is not asked again for nothing
                    Err(e) => {
                        me.set(HostSt::Failed(e));
                        None
                    }
                }
            }
            Ok(Take::Busy(b)) => {
                if b.lent && !lent {
                    lent = true;
                    connect_off(&me, &a).await
                }
                let r = b.retry;
                me.set(HostSt::Waiting { busy: b });
                Some(r)
            }
            Ok(t @ (Take::Refused { .. } | Take::Old | Take::Silent { .. } | Take::Dropped)) => {
                (lent, on) = (false, false);
                let why = match t {
                    Take::Refused { why } => why,
                    Take::Old => OLD.into(),
                    Take::Dropped => DROPPED.into(),
                    Take::Silent { yielded: true } => format!(
                        "the x5desk mcp that hosts said it yields but did not end within {} s",
                        POLL.as_secs()
                    ),
                    _ => format!(
                        "the x5desk mcp that hosts did not answer within {} s",
                        ANSWER.as_secs()
                    ),
                };
                me.set(HostSt::Client { why });
                Some(AGAIN)
            }
            Ok(Take::Failed(e)) => {
                if me.stop.is_cancelled() {
                    return;
                }
                me.set(HostSt::Failed(e.to_string()));
                None
            }
            Err(e) => {
                me.set(HostSt::Failed(e.to_string()));
                None
            }
        };
        let sleep = async {
            match wait {
                Some(w) => tokio::time::sleep(w).await,
                None => std::future::pending().await,
            }
        };
        tokio::select! {
            _ = sleep => {}
            _ = me.wake.notified() => {}
            _ = me.stop.cancelled() => return,
        }
    }
}

#[cfg(test)]
pub(crate) mod tests;
