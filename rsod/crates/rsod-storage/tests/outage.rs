//! Fault injection on a private loopback relay. Never stop the real server.
#![cfg(unix)]
use postgres::{config::Host, Config};
use rsod_core::ModelStorage;
use rsod_storage::Storage;
use std::io::{copy, Read, Write};
use std::net::{Shutdown, TcpListener, TcpStream};
use std::os::unix::net::UnixStream;
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::{Duration, Instant};

fn relay<W: Write + Send + 'static>(
    mut client: TcpStream,
    mut upstream: impl Read + Write + Send + 'static,
    mut writer: W,
    close: fn(&W, Shutdown) -> std::io::Result<()>,
) {
    let mut reader = client.try_clone().unwrap();
    thread::spawn(move || {
        let _ = copy(&mut reader, &mut writer);
        let _ = close(&writer, Shutdown::Both);
    });
    thread::spawn(move || {
        let _ = copy(&mut upstream, &mut client);
        let _ = client.shutdown(Shutdown::Both);
    });
}

#[derive(Default)]
struct Link {
    stalled: bool,
    reset: bool,
    sockets: Vec<TcpStream>,
}
impl Link {
    fn disconnect(&mut self) {
        for stream in self.sockets.drain(..) {
            let _ = stream.shutdown(Shutdown::Both);
        }
    }
}

#[test]
#[ignore = "requires a disposable PostgreSQL database"]
fn postgres_recovers_after_stalled_and_reset_connections() {
    let target: Config = std::env::var("RSOD_TEST_PG_A").unwrap().parse().unwrap();
    let listener = TcpListener::bind(("127.0.0.1", 0)).unwrap();
    let addr = listener.local_addr().unwrap();
    let mut local = Config::new();
    local.host("127.0.0.1").port(addr.port());
    if let Some(x) = target.get_user() {
        local.user(x);
    }
    if let Some(x) = target.get_password() {
        local.password(x);
    }
    if let Some(x) = target.get_dbname() {
        local.dbname(x);
    }
    let link = Arc::new(Mutex::new(Link::default()));
    let weak = Arc::downgrade(&link);
    let server = thread::spawn(move || {
        let port = target.get_ports().first().copied().unwrap_or(5432);
        for stream in listener.incoming() {
            let client = stream.unwrap();
            let Some(state) = weak.upgrade() else { break };
            let mut state = state.lock().unwrap();
            if state.reset {
                continue;
            }
            state.sockets.push(client.try_clone().unwrap());
            if state.stalled {
                continue;
            }
            match &target.get_hosts()[0] {
                Host::Tcp(host) => {
                    let db = TcpStream::connect((host.as_str(), port)).unwrap();
                    let writer = db.try_clone().unwrap();
                    relay(client, db, writer, TcpStream::shutdown);
                }
                Host::Unix(path) => {
                    let db = UnixStream::connect(path.join(format!(".s.PGSQL.{port}"))).unwrap();
                    let writer = db.try_clone().unwrap();
                    relay(client, db, writer, UnixStream::shutdown);
                }
            }
        }
    });
    let store = Storage::new(format!("outage-{}", std::process::id()), Some(local));
    store.save("key", b"before").unwrap();
    let start = Instant::now();
    {
        let mut state = link.lock().unwrap();
        state.stalled = true;
        state.disconnect();
    }
    // Two workers can both be waiting for the PostgreSQL startup response.
    thread::scope(|s| {
        for _ in 0..8 {
            s.spawn(|| {
                let t = Instant::now();
                assert!(store.check().is_err());
                assert!(t.elapsed() < Duration::from_secs(7));
            });
        }
    });
    assert!(start.elapsed() >= Duration::from_secs(4));
    {
        let mut state = link.lock().unwrap();
        assert!(!state.sockets.is_empty());
        state.disconnect();
        state.stalled = false;
        state.reset = true;
    }
    // Exercise several backoff intervals on the same pool.
    let mut failures = 0;
    while start.elapsed() < Duration::from_secs(30) {
        let t = Instant::now();
        assert!(store.save("key", b"lost").is_err());
        assert!(store.load("key").is_err());
        assert!(t.elapsed() < Duration::from_secs(3));
        failures += 1;
        thread::sleep(Duration::from_millis(500));
    }
    assert!(failures >= 10);
    link.lock().unwrap().reset = false;
    let recovery = Instant::now();
    while store.load("key").ok().flatten().as_deref() != Some(b"before") {
        assert!(recovery.elapsed() < Duration::from_secs(8));
        thread::sleep(Duration::from_millis(100));
    }
    // Health checks bypass backoff and allow either worker to reconnect.
    store.check().unwrap();
    store.check().unwrap();
    store.save("key", b"after").unwrap();
    assert_eq!(store.load("key").unwrap().unwrap(), b"after");
    store.delete("key").unwrap();
    drop(store);
    drop(link);
    drop(TcpStream::connect(addr).unwrap());
    server.join().unwrap();
}
