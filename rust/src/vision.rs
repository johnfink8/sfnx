//! Pictures: read, turned upright, converted where the encoder cannot read them, and encoded by `bin/sfnx-vision`.
//!
//! The encoder stays resident and answers `ENC <picture> <output>` lines. What it wrote is kept by the picture's hash,
//! so a conversation that sends the same picture again (every turn, with most clients) encodes it once.
use crate::contract::{Cancel, Encoded, ImageSource, Vision, still_here};
use crate::error::{Error, Result};
use crate::value::{py_space, py_strip};
use sha2::{Digest, Sha256};
use std::borrow::Cow;
use std::fs;
use std::io::{self, BufRead, BufReader, Read, Seek, SeekFrom, Write};
use std::os::unix::fs::DirBuilderExt;
use std::path::{Path, PathBuf};
use std::process::{Child, ChildStdin, Command, Stdio};
use std::sync::mpsc::{Receiver, RecvTimeoutError, channel};
use std::sync::{Arc, Mutex, MutexGuard};
use std::time::{Duration, Instant};

mod ifd;
mod picture;
mod tiff;

/// A picture at a URL is read up to this (the web app attaches pictures of up to 20 MB).
const IMAGE_URL_MAX: u64 = 32 << 20;
/// How long a picture the encoder stopped on is not tried again: the fault may have been the GPU's, and passed.
const REFUSED: Duration = Duration::from_secs(300);
const STOPPED: &str = "the image could not be read: the vision encoder stopped";
const IMAGE_FILE_MAX: u64 = 256 << 20;
/// The pictures whose embeddings are kept.
const KEPT: usize = 64;

pub struct Spawn {
    pub args: Vec<String>,
    /// The CPU reader to start instead when the GPU one does not.
    pub fallback: Option<Vec<String>>,
    pub env: Vec<(String, String)>,
    pub log: Option<PathBuf>,
}

/// `made`: gets it before it starts.
pub fn start(spawn: Spawn, made: impl FnOnce(Arc<dyn Vision>)) -> Result<Arc<dyn Vision>> {
    let encoder = Arc::new(Encoder::new(spawn, crate::process::spawn)?);
    made(encoder.clone());
    if let Err(e) = encoder.start() {
        encoder.shutdown();
        return Err(e);
    }
    Ok(encoder)
}

/// The picture as the encoder is given it: the bytes themselves when it reads the format, else an upright RGB PNG.
pub fn normalize(data: &[u8]) -> Result<Cow<'_, [u8]>> {
    picture::normalize(data).map_err(|e| Error::Invalid(format!("the image could not be read ({e})")))
}

struct Encoder {
    /// The encoder's working directory, which holds the pictures and their embeddings.
    dir: PathBuf,
    commands: Mutex<Commands>,
    env: Vec<(String, String)>,
    log: Option<PathBuf>,
    process: Mutex<Option<Arc<Process>>>,
    cache: Mutex<Vec<Kept>>,
    /// The pictures (the hash of what the client sent) the encoder ended or fell silent on: how often, and when last.
    ends: Mutex<Vec<([u8; 32], u32, Instant)>>,
    ready_s: Option<Duration>,
    encode_s: Option<Duration>,
    spawn: fn(&mut Command) -> io::Result<Child>,
}

struct Commands {
    args: Vec<String>,
    fallback: Option<Vec<String>>,
}

/// One encoded picture; the least recently used come first.
struct Kept {
    key: String,
    /// The hash of the bytes the client sent, when they were converted.
    sent: Option<[u8; 32]>,
    file: PathBuf,
    tokens: usize,
}

impl Encoder {
    fn new(s: Spawn, spawn: fn(&mut Command) -> io::Result<Child>) -> Result<Encoder> {
        Ok(Encoder {
            dir: work_dir(&temp_dirs())?,
            commands: Mutex::new(Commands { args: s.args, fallback: s.fallback }),
            env: s.env,
            log: s.log,
            process: Mutex::new(None),
            cache: Mutex::new(vec![]),
            ends: Mutex::new(vec![]),
            ready_s: seconds("STRATA_VISION_READY_S"),
            encode_s: seconds("STRATA_VISION_ENCODE_S"),
            spawn,
        })
    }

    /// A temp cleaner can remove the directory while the server runs: it is made again, without what was in it. True: it
    /// was, and an encoder that runs still has the removed one as its own.
    fn ensure_dir(&self, cache: &mut Vec<Kept>) -> io::Result<bool> {
        let gone = !self.dir.is_dir();
        if gone {
            fs::create_dir_all(&self.dir)?;
            cache.clear();
        }
        Ok(gone)
    }

    fn running(&self) -> Option<Arc<Process>> {
        lock(&self.process).clone()
    }

    /// Starts the encoder. When the GPU one does not start (its runtime does not load, the card is busy), the CPU one
    /// takes its place for good.
    fn start(&self) -> Result<()> {
        let mut commands = lock(&self.commands);
        let Err(e) = self.start_reader(&commands.args) else { return Ok(()) };
        let Some(cpu) = commands.fallback.take() else { return Err(e) };
        let why = e.to_string();
        let words: Vec<&str> = why.split(py_space).filter(|w| !w.is_empty()).collect();
        let why: String = words.join(" ").chars().take(240).collect();
        println!("[sfnx] the GPU picture reader did not start ({why}); pictures are read on the CPU");
        let _ = io::stdout().flush();
        commands.args = cpu;
        self.start_reader(&commands.args)
    }

    fn start_reader(&self, args: &[String]) -> Result<()> {
        let failed = |e: String| Error::EngineDied(e);
        self.ensure_dir(&mut lock(&self.cache)).map_err(|e| failed(format!("{}: {e}", self.dir.display())))?;
        let exe = args.first().ok_or_else(|| failed("the vision encoder has no command".into()))?;
        let log = match &self.log {
            Some(p) => {
                let file = fs::OpenOptions::new().append(true).create(true).open(p);
                file.map_err(|e| failed(format!("{}: {e}", p.display())))?.into()
            }
            None => Stdio::null(),
        };
        let mut cmd = Command::new(exe);
        // the ENC lines name the files relative to the working directory
        cmd.args(&args[1..]).envs(self.env.iter().map(|(k, v)| (k, v))).current_dir(&self.dir);
        cmd.stdin(Stdio::piped()).stdout(Stdio::piped()).stderr(log);
        let child = (self.spawn)(&mut cmd).map_err(|e| failed(format!("the vision encoder did not start: {exe}: {e}")))?;
        let process = Arc::new(Process::new(child));
        let line = process.line(self.ready_s, "the vision encoder did not start").map_err(failed)?;
        if !line.starts_with("READY") {
            process.kill();
            process.wait(Duration::from_secs(5));
            return Err(failed(start_error(&line, self.log.as_deref())));
        }
        *lock(&self.process) = Some(process);
        Ok(())
    }

    /// QUIT, then kill.
    fn close(&self) {
        let Some(p) = lock(&self.process).take() else { return };
        if p.send("QUIT\n").is_err() || !p.wait(Duration::from_secs(10)) {
            p.kill();
            p.wait(Duration::from_secs(10));
        }
    }

    /// An encoder that ends or falls silent is started again and gets the picture once more: only one it ends on twice is the picture's
    /// fault.
    fn encode_surely(&self, source: &ImageSource, keep: &[Encoded]) -> Result<Encoded> {
        match self.encode(source, keep) {
            Err(Error::EngineDied(why)) => println!("[sfnx] {why}; starting the vision encoder again"),
            r => return r,
        }
        let _ = io::stdout().flush();
        self.restart().map_err(|e| Error::EngineDied(format!("the vision encoder failed to start: {e}")))?;
        self.encode(source, keep).map_err(|e| if let Error::EngineDied(m) = e { Error::Invalid(m) } else { e })
    }

    /// `keep`: the pictures this request has already, whose files stay. EngineDied: the encoder has ended.
    fn encode(&self, source: &ImageSource, keep: &[Encoded]) -> Result<Encoded> {
        let sent = match source {
            ImageSource::Named(s) => Cow::Owned(load(s)?),
            ImageSource::Bytes(b) => Cow::Borrowed(b.as_slice()),
        };
        let hash: [u8; 32] = Sha256::digest(&sent).into();
        if let Some(e) = self.find(|k| k.sent == Some(hash))? {
            return Ok(e);
        }
        if lock(&self.ends).iter().any(|(h, n, last)| *h == hash && *n >= 2 && last.elapsed() < REFUSED) {
            return Err(Error::invalid("the image was not tried again: the vision encoder stopped on it twice in the last minutes"));
        }
        let data = normalize(&sent)?;
        let converted = matches!(data, Cow::Owned(_));
        let digest: [u8; 32] = if converted { Sha256::digest(&data).into() } else { hash };
        let key: String = digest[..16].iter().map(|b| format!("{b:02x}")).collect();
        if let Some(e) = self.find(|k| k.key == key)? {
            return Ok(e);
        }

        let mut cache = lock(&self.cache);
        let failed = |what: String| Error::Invalid(format!("the image could not be read: {what}"));
        let stopped = || Error::EngineDied(STOPPED.into());
        let ended = || {
            let mut ends = lock(&self.ends);
            let times = ends.iter().position(|(h, ..)| *h == hash).map_or(0, |i| ends.remove(i).1);
            ends.push((hash, times + 1, Instant::now()));
            let over = ends.len().saturating_sub(KEPT);
            ends.drain(..over);
        };
        let (img, out) = (format!("{key}.img"), format!("{key}.sve"));
        let picture = self.dir.join(&img);
        let line = fs::write(&picture, &data).map_err(|e| not_kept(&picture, &e)).and_then(|()| {
            let p = self.running().ok_or_else(stopped)?;
            p.send(&format!("ENC {img} {out}\n")).map_err(|_| stopped())?;
            p.line(self.encode_s, "the image could not be read").map_err(|e| {
                ended();
                Error::EngineDied(e)
            })
        });
        let _ = fs::remove_file(&picture);
        let line = line?;
        let line = py_strip(&line);
        let tokens = match line.strip_prefix("OK") {
            Some(rest) => {
                let count = rest.split_whitespace().next().and_then(|n| n.parse().ok());
                count.ok_or_else(|| failed(format!("the encoder answered {line:?}")))?
            }
            None if line.starts_with("ERR") => return Err(failed(line.chars().skip(4).collect())),
            None => {
                ended();
                return Err(stopped());
            }
        };
        lock(&self.ends).retain(|(h, ..)| *h != hash);
        let encoded = (self.dir.join(out), tokens);
        cache.push(Kept { key, sent: converted.then_some(hash), file: encoded.0.clone(), tokens });
        let mut over = cache.len().saturating_sub(KEPT);
        cache.retain(|k| {
            let stays = over == 0 || k.file == encoded.0 || keep.iter().any(|(f, _)| *f == k.file);
            if !stays {
                over -= 1;
                let _ = fs::remove_file(&k.file);
            }
            stays
        });
        Ok(encoded)
    }

    /// A kept picture, which becomes the most recently used. One whose file a temp cleaner took is none.
    fn find(&self, wanted: impl Fn(&Kept) -> bool) -> Result<Option<Encoded>> {
        let mut cache = lock(&self.cache);
        if self.ensure_dir(&mut cache).map_err(|e| not_kept(&self.dir, &e))? {
            return Err(Error::EngineDied(format!("the vision encoder's folder {} was deleted", self.dir.display())));
        }
        cache.retain(|k| !wanted(k) || k.file.is_file());
        Ok(cache.iter().position(wanted).map(|i| {
            let k = cache.remove(i);
            let encoded = (k.file.clone(), k.tokens);
            cache.push(k);
            encoded
        }))
    }
}

impl Vision for Encoder {
    fn alive(&self) -> bool {
        self.running().is_some_and(|p| p.alive())
    }

    /// The pictures encoded so far stay.
    fn restart(&self) -> Result<()> {
        if let Some(p) = lock(&self.process).take() {
            p.kill();
        }
        self.start()
    }

    fn unload(&self) {
        self.close();
    }

    fn shutdown(&self) {
        self.close();
        let _ = fs::remove_dir_all(&self.dir);
    }

    fn dir(&self) -> PathBuf {
        self.dir.clone()
    }

    fn encode_all(&self, sources: &[ImageSource], cancel: &Cancel) -> Result<Vec<Encoded>> {
        let mut out = vec![];
        for s in sources {
            still_here(cancel)?;
            out.push(self.encode_surely(s, &out)?);
        }
        Ok(out)
    }
}

/// A file of the server's own could not be written: no fault of the request.
fn not_kept(path: &Path, e: &io::Error) -> Error {
    Error::Busy(format!("the image could not be handed to the vision encoder: {}: {e}", path.display()), None)
}

/// The running encoder. Its lines are read on a thread of their own, so a wait for one can end.
struct Process {
    child: Arc<Mutex<Child>>,
    stdin: Mutex<Option<ChildStdin>>,
    lines: Mutex<Receiver<String>>,
}

impl Process {
    fn new(mut child: Child) -> Process {
        let stdin = child.stdin.take();
        let stdout = child.stdout.take().map(BufReader::new);
        let child = Arc::new(Mutex::new(child));
        let (tx, lines) = channel();
        let watched = child.clone();
        std::thread::spawn(move || {
            let mut line = vec![];
            if let Some(mut from) = stdout {
                while matches!(from.read_until(b'\n', &mut line), Ok(n) if n > 0) {
                    let _ = tx.send(String::from_utf8_lossy(&line).into_owned());
                    line.clear();
                }
            }
            drop(tx);
            // collected once it has ended, whoever ended it
            while !ended(&watched) {
                std::thread::sleep(Duration::from_millis(100));
            }
        });
        Process { child, stdin: Mutex::new(stdin), lines: Mutex::new(lines) }
    }

    fn alive(&self) -> bool {
        !ended(&self.child)
    }

    fn send(&self, line: &str) -> io::Result<()> {
        lock(&self.stdin).as_mut().ok_or(io::ErrorKind::BrokenPipe)?.write_all(line.as_bytes())
    }

    /// The next line, empty once the encoder has ended. One that says nothing for this long is killed.
    fn line(&self, limit: Option<Duration>, what: &str) -> std::result::Result<String, String> {
        let lines = lock(&self.lines);
        let Some(limit) = limit else { return Ok(lines.recv().unwrap_or_default()) };
        match lines.recv_timeout(limit) {
            Ok(line) => Ok(line),
            Err(RecvTimeoutError::Disconnected) => Ok(String::new()),
            Err(RecvTimeoutError::Timeout) => {
                self.kill();
                Err(format!("{what}: it said nothing for {:.0} s", limit.as_secs_f64()))
            }
        }
    }

    fn kill(&self) {
        let _ = lock(&self.child).kill();
    }

    fn wait(&self, limit: Duration) -> bool {
        let until = Instant::now() + limit;
        while !ended(&self.child) {
            if Instant::now() >= until {
                return false;
            }
            std::thread::sleep(Duration::from_millis(10));
        }
        true
    }
}

fn ended(child: &Mutex<Child>) -> bool {
    !matches!(lock(child).try_wait(), Ok(None))
}

/// A thread that panicked with the lock held left nothing half-done here.
fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}

/// A wait's limit from the environment, 300 s by default; None (0 or less): no limit.
fn seconds(name: &str) -> Option<Duration> {
    let given = std::env::var(name).ok().and_then(|v| py_strip(&v).parse::<f64>().ok()).filter(|v| !v.is_nan());
    let v = given.unwrap_or(300.0);
    if v <= 0.0 { None } else { Duration::try_from_secs_f64(v).ok() }
}

/// What the encoder answered instead of READY, with the usual cause named when the card refused it: its log's tail is
/// searched too, since CUDA's error is printed there.
fn start_error(line: &str, log: Option<&Path>) -> String {
    let text = py_strip(line);
    let tail = log.and_then(|p| {
        let mut f = fs::File::open(p).ok()?;
        let size = f.seek(SeekFrom::End(0)).ok()?;
        f.seek(SeekFrom::Start(size.saturating_sub(16384))).ok()?;
        let mut tail = vec![];
        f.take(16384).read_to_end(&mut tail).ok()?;
        Some(String::from_utf8_lossy(&tail).into_owned())
    });
    if format!("{text}{}", tail.unwrap_or_default()).to_lowercase().contains("busy or unavailable") {
        return format!(
            "the vision encoder did not start: the GPU refused a second CUDA context (\"CUDA-capable device(s) is/are busy or \
             unavailable\"). This is usually the compute mode Exclusive_Process: only one process may use the card, and the \
             engine already holds it. Check with: nvidia-smi --query-gpu=compute_mode --format=csv; set it back with: sudo \
             nvidia-smi -c DEFAULT (or run the encoder on another card). First line from the encoder: {}",
            if text.is_empty() { "(none)" } else { text }
        );
    }
    format!("the vision encoder did not start: {text}")
}

fn temp_dirs() -> Vec<PathBuf> {
    let named = ["TMPDIR", "TEMP", "TMP"].into_iter().filter_map(std::env::var_os).filter(|d| !d.is_empty()).map(PathBuf::from);
    named.chain(["/tmp", "/var/tmp", "/usr/tmp"].map(PathBuf::from)).chain(std::env::current_dir()).collect()
}

/// A new directory in the first of these that takes one. The engine and the encoder split their lines at spaces, so a
/// path with one is refused here rather than failing every picture later.
fn work_dir(bases: &[PathBuf]) -> Result<PathBuf> {
    let mut why = "there is no temp directory".to_owned();
    for base in bases {
        for _ in 0..100 {
            let base = std::path::absolute(base).unwrap_or_else(|_| base.clone());
            let d = base.join(format!("sfnx-vision-{}", random_name()));
            match fs::DirBuilder::new().mode(0o700).create(&d) {
                Ok(()) if d.to_string_lossy().contains(' ') => {
                    let _ = fs::remove_dir(&d);
                    return Err(Error::Invalid(format!(
                        "the picture encoder's work directory {} has a space in its path; the engine's GENI line cannot name a \
                         file there: set TMPDIR to a path without spaces",
                        d.display()
                    )));
                }
                Ok(()) => return Ok(d),
                Err(e) if e.kind() == io::ErrorKind::AlreadyExists => continue,
                Err(e) => why = format!("{}: {e}", base.display()),
            }
            break;
        }
    }
    Err(Error::Invalid(format!("the picture encoder's work directory could not be made: {why}")))
}

fn random_name() -> String {
    use std::hash::{BuildHasher, RandomState};
    format!("{:08x}", RandomState::new().hash_one(std::process::id()) as u32)
}

/// The bytes of a data: URL, an http(s) URL or a file on this computer.
pub fn load(source: &str) -> Result<Vec<u8>> {
    if source.starts_with("data:") {
        let bytes = source.split_once(',').ok_or("there is no comma").and_then(|(_, b)| from_base64(b));
        return bytes.map_err(|e| Error::Invalid(format!("the image's data: URL could not be read ({e})")));
    }
    if source.starts_with("http://") || source.starts_with("https://") {
        return download(source);
    }
    let path = match source.strip_prefix("file://") {
        // refused before anything looks at the path
        Some(p) if !matches!(p.split('/').next().unwrap_or("").to_lowercase().as_str(), "" | "localhost") => {
            return Err(Error::invalid("an image file must be on this computer: file://host/... is not read"));
        }
        Some(p) => p,
        None => source,
    };
    if !path.is_empty() && Path::new(path).is_file() {
        let bytes = fs::metadata(path).map_or(0, |m| m.len());
        if bytes > IMAGE_FILE_MAX {
            return Err(Error::Invalid(format!("the image could not be read from {path} (larger than {} MiB)", IMAGE_FILE_MAX >> 20)));
        }
        return fs::read(path).map_err(|e| Error::Invalid(format!("the image could not be read from {path} ({e})")));
    }
    Err(Error::invalid("an image must be a data: URL, an http(s) URL or a local file path"))
}

/// Python's base64.b64decode: what is not of the alphabet is skipped, and padding counts only at the end.
fn from_base64(text: &str) -> std::result::Result<Vec<u8>, &'static str> {
    use base64::Engine;
    if let Ok(bytes) = base64::engine::general_purpose::STANDARD.decode(text) {
        return Ok(bytes);
    }
    if !text.is_ascii() {
        return Err("string argument should contain only ASCII characters");
    }
    let mut out = Vec::with_capacity(text.len() / 4 * 3);
    let (mut quad, mut place, mut pads) = (0u32, 0, 0);
    for c in text.bytes() {
        let v = match c {
            b'A'..=b'Z' => c - b'A',
            b'a'..=b'z' => c - b'a' + 26,
            b'0'..=b'9' => c - b'0' + 52,
            b'+' => 62,
            b'/' => 63,
            b'=' => {
                pads += 1;
                continue;
            }
            _ => continue,
        };
        pads = 0;
        quad = quad << 6 | v as u32;
        if place > 0 {
            out.push((quad >> (6 - 2 * place)) as u8);
        }
        place = (place + 1) % 4;
    }
    match place {
        0 => Ok(out),
        2.. if place + pads >= 4 => Ok(out),
        1 => Err("the number of data characters cannot be 1 more than a multiple of 4"),
        _ => Err("Incorrect padding"),
    }
}

/// An http(s) picture, at most 32 MiB of it; Error::Invalid when it cannot be read.
pub fn download(url: &str) -> Result<Vec<u8>> {
    fetch(url, IMAGE_URL_MAX)
}

fn fetch(url: &str, max: u64) -> Result<Vec<u8>> {
    let wait = Some(Duration::from_secs(60));
    let failed = |e: String| Error::Invalid(format!("the image URL could not be read: {e}"));
    let too_big = || Error::Invalid(format!("the image URL's file is over {} MiB", max >> 20));
    let agent: ureq::Agent = ureq::Agent::config_builder()
        .user_agent("sfnx")
        .accept_encoding("identity")
        .max_idle_connections(0)
        .http_status_as_error(false)
        .timeout_resolve(wait)
        .timeout_connect(wait)
        .timeout_per_read(wait)
        .timeout_per_write(wait)
        .build()
        .into();
    let mut r = agent.get(url).call().map_err(|e| failed(e.to_string()))?;
    let status = r.status();
    if !status.is_success() {
        return Err(failed(format!("HTTP Error {}: {}", status.as_u16(), status.canonical_reason().unwrap_or(""))));
    }
    if r.headers().get("content-length").and_then(|v| v.to_str().ok()?.parse().ok()).is_some_and(|n: u64| n > max) {
        return Err(too_big());
    }
    let mut data = vec![];
    r.body_mut().as_reader().take(max + 1).read_to_end(&mut data).map_err(|e| failed(e.to_string()))?;
    if data.len() as u64 > max {
        return Err(too_big());
    }
    Ok(data)
}

#[cfg(test)]
mod tests;
