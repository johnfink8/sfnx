//! Uploaded pictures (/v1/files): a client sends one once and names it by its id from then on. They are on disk, so they
//! outlast a restart, until they are deleted, expire or have not been named for a while.
use crate::error::{Error, Result};
use crate::fields::refuse;
use crate::json;
use crate::monitor::{say, unix_now};
use crate::service::hex_id;
use crate::value::J;
use crate::vision::normalize;
use sha2::{Digest, Sha256};
use std::collections::HashMap;
use std::fs;
use std::io::{self, BufRead, BufReader, Read, Write};
use std::os::fd::AsRawFd;
use std::os::unix::fs::{DirBuilderExt, OpenOptionsExt};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};
use std::time::{SystemTime, UNIX_EPOCH};

const ID: &str = "file-";
const ID_DIGITS: usize = 24;
/// An upload that is still being written. One found at the start was cut short.
const NEW: &str = ".new-";
const LOCK: &str = ".lock";
/// A file starts with a line of JSON that describes it, never longer than this; the picture follows.
const HEAD_MAX: u64 = 8192;

/// Where uploads are kept, how much they may hold, and for how long.
#[derive(Clone, Debug, PartialEq)]
pub struct Settings {
    pub dir: PathBuf,
    pub max_bytes: u64,
    /// One that no prompt has named for so many seconds is deleted.
    pub idle_s: u64,
}

/// An uploaded picture.
#[derive(Debug)]
pub struct Stored {
    pub id: String,
    pub name: String,
    pub mime: String,
    pub purpose: String,
    pub bytes: u64,
    /// Milliseconds since 1970.
    pub created: u64,
    /// Seconds since 1970: the end its client gave it, however often it is named.
    ends: Option<u64>,
    /// Seconds since 1970: when a prompt last named it, or its upload. The file's own time of change says the same, for the
    /// next start.
    used: AtomicU64,
    idle_s: u64,
    /// The picture's hash.
    pub sha256: [u8; 32],
    path: PathBuf,
    /// Reading it showed that the picture is no longer there or no longer the one uploaded: its id names nothing now.
    lost: AtomicBool,
}

pub struct Files {
    settings: Settings,
    held: Mutex<HashMap<String, Arc<Stored>>>,
    /// Held while the server runs: two servers in one folder would each miss the other's files.
    _lock: fs::File,
}

fn is_id(s: &str) -> bool {
    s.strip_prefix(ID).is_some_and(|d| d.len() == ID_DIGITS && d.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f')))
}

/// What the picture is, by its first bytes: its type and the ending of its name.
fn kind(data: &[u8]) -> (&'static str, &'static str) {
    match data {
        [0xff, 0xd8, ..] => ("image/jpeg", "jpg"),
        [b'G', b'I', b'F', ..] => ("image/gif", "gif"),
        [b'B', b'M', ..] => ("image/bmp", "bmp"),
        [b'R', b'I', b'F', b'F', ..] => ("image/webp", "webp"),
        _ => ("image/png", "png"),
    }
}

/// The last part of the path a client gave.
fn name_of(given: &str, ending: &str) -> Result<String> {
    let name = given.rsplit(['/', '\\']).next().unwrap_or("").trim();
    if name.is_empty() {
        return Ok(format!("unnamed.{ending}"));
    }
    if name.chars().count() > 255 || name.chars().any(char::is_control) {
        return Err(refuse("file", "the file's name must be at most 255 characters, none of them a control character"));
    }
    Ok(name.to_owned())
}

impl Stored {
    fn head(&self) -> String {
        let sha: String = self.sha256.iter().map(|b| format!("{b:02x}")).collect();
        json::compact(&J::obj([
            ("name", self.name.as_str().into()),
            ("mime", self.mime.as_str().into()),
            ("purpose", self.purpose.as_str().into()),
            ("bytes", self.bytes.into()),
            ("created", self.created.into()),
            ("ends", self.ends.into()),
            ("sha256", sha.into()),
        ]))
    }

    fn open(path: PathBuf, id: &str, idle_s: u64) -> std::result::Result<Stored, String> {
        let file = fs::File::open(&path).map_err(|e| e.to_string())?;
        let meta = file.metadata().map_err(|e| e.to_string())?;
        let (size, used) = (meta.len(), meta.modified().map_err(|e| e.to_string())?);
        let mut line = String::new();
        BufReader::new(file.take(HEAD_MAX)).read_line(&mut line).map_err(|e| e.to_string())?;
        let head = json::loads(line.strip_suffix('\n').ok_or("its first line is cut short")?)?;
        let text = |k: &str| head.get(k).and_then(J::str).map(str::to_owned).ok_or_else(|| format!("its first line has no {k}"));
        let number = |k: &str| match head.get(k) {
            Some(J::Int(n)) => u64::try_from(*n).ok(),
            _ => None,
        };
        let sha = text("sha256")?;
        let digits = |i: usize| sha.get(2 * i..2 * i + 2).and_then(|d| u8::from_str_radix(d, 16).ok());
        let mut sha256 = [0; 32];
        for (i, b) in sha256.iter_mut().enumerate() {
            *b = digits(i).ok_or("its sha256 is damaged")?;
        }
        let bytes = number("bytes").ok_or("its first line has no bytes")?;
        if size != line.len() as u64 + bytes {
            return Err(format!("it holds {size} bytes, not {}", line.len() as u64 + bytes));
        }
        Ok(Stored {
            id: id.to_owned(),
            name: text("name")?,
            mime: text("mime")?,
            purpose: text("purpose")?,
            bytes,
            created: number("created").ok_or("its first line has no created")?,
            ends: match head.get("ends") {
                Some(J::Null) => None,
                _ => Some(number("ends").ok_or("its first line has no ends")?),
            },
            used: AtomicU64::new(used.duration_since(UNIX_EPOCH).map_err(|e| e.to_string())?.as_secs()),
            idle_s,
            sha256,
            path,
            lost: AtomicBool::new(false),
        })
    }

    /// Seconds since 1970: when it is deleted, unless a prompt names it before.
    pub fn expires(&self) -> u64 {
        let idle = self.used.load(Ordering::Relaxed).saturating_add(self.idle_s);
        self.ends.map_or(idle, |t| t.min(idle))
    }

    fn expired(&self) -> bool {
        self.expires() as f64 <= unix_now()
    }

    /// Whether its id still names a picture.
    fn here(&self) -> bool {
        !self.expired() && !self.lost.load(Ordering::Relaxed)
    }

    fn gone(&self, why: &str) -> Error {
        if !self.lost.swap(true, Ordering::Relaxed) {
            say(&format!("[sfnx] the uploaded file {} {why}: requests that name it are refused from now on", self.path.display()));
        }
        Error::NoFile { id: self.id.clone(), at: None }
    }

    fn missing(&self, e: &io::Error) -> Error {
        match e.kind() {
            io::ErrorKind::NotFound => self.gone("is no longer there"),
            _ => failed(&self.path, e),
        }
    }

    /// A prompt names it: its time starts again.
    fn named(&self) -> Result<()> {
        let now = SystemTime::now();
        fs::File::open(&self.path).and_then(|f| f.set_modified(now)).map_err(|e| self.missing(&e))?;
        self.used.store(unix_now() as u64, Ordering::Relaxed);
        Ok(())
    }

    /// The picture itself. NoFile: it was deleted since it was looked up, or damaged since it was uploaded.
    pub fn read(&self) -> Result<Vec<u8>> {
        let mut data = fs::read(&self.path).map_err(|e| self.missing(&e))?;
        data.drain(..data.iter().position(|b| *b == b'\n').map_or(0, |n| n + 1));
        if self.sha256 != <[u8; 32]>::from(Sha256::digest(&data)) {
            return Err(self.gone("was changed on disk"));
        }
        Ok(data)
    }
}

/// The disk's fault, not the request's: only who runs the server can mend it, so the journal has it too.
fn failed(path: &Path, e: &io::Error) -> Error {
    let why = format!("the uploaded files: {}: {e}", path.display());
    say(&format!("[sfnx] {why}"));
    Error::Busy(why, None)
}

fn lock(dir: &Path) -> std::result::Result<fs::File, String> {
    let path = dir.join(LOCK);
    let file = fs::OpenOptions::new().write(true).create(true).truncate(false).open(&path).map_err(|e| format!("{}: {e}", path.display()))?;
    // SAFETY: the descriptor is open for as long as the call takes.
    if unsafe { libc::flock(file.as_raw_fd(), libc::LOCK_EX | libc::LOCK_NB) } != 0 {
        let e = io::Error::last_os_error();
        return Err(match e.kind() {
            io::ErrorKind::WouldBlock => format!("another server keeps its files in {}: give this one its own \"dir\" of \"files\" in the config", dir.display()),
            _ => format!("{}: {e}", path.display()),
        });
    }
    Ok(file)
}

impl Files {
    /// The files kept so far. One of the wrong length is told and left where it is, and its id is not found; other damage
    /// shows when the picture is read.
    pub fn open(settings: Settings) -> std::result::Result<Files, String> {
        let dir = &settings.dir;
        let at = |e: io::Error| format!("the folder for uploaded files, {}: {e}", dir.display());
        fs::DirBuilder::new().recursive(true).mode(0o700).create(dir).map_err(at)?;
        let lock = lock(dir)?;
        let mut held = HashMap::new();
        for entry in fs::read_dir(dir).map_err(at)? {
            let entry = entry.map_err(at)?;
            let name = entry.file_name().to_string_lossy().into_owned();
            if name.strip_prefix(NEW).is_some_and(is_id) {
                fs::remove_file(entry.path()).map_err(at)?;
            } else if is_id(&name) {
                match Stored::open(entry.path(), &name, settings.idle_s) {
                    Ok(f) => drop(held.insert(name, Arc::new(f))),
                    Err(e) => say(&format!("[sfnx] the uploaded file {} cannot be read, and requests that name it are refused: {e}", entry.path().display())),
                }
            }
        }
        let files = Files { settings, held: Mutex::new(held), _lock: lock };
        files.tidy();
        Ok(files)
    }

    fn held(&self) -> MutexGuard<'_, HashMap<String, Arc<Stored>>> {
        self.held.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Deletes what has expired.
    pub fn tidy(&self) {
        self.sweep(&mut self.held());
    }

    fn sweep(&self, held: &mut HashMap<String, Arc<Stored>>) {
        let (now, before) = (unix_now() as u64, held.len());
        held.retain(|_, f| {
            // the clock was ahead when it was last named, and has been set since
            f.used.fetch_min(now, Ordering::Relaxed);
            // a request that named it in time may still be waiting to read it
            if f.here() || Arc::strong_count(f) > 1 {
                return true;
            }
            match fs::remove_file(&f.path) {
                Err(e) if e.kind() != io::ErrorKind::NotFound => {
                    say(&format!("[sfnx] the expired file {} still takes its room, as it could not be deleted: {e}", f.path.display()));
                    true
                }
                _ => false,
            }
        });
        if held.len() < before {
            say(&format!("[sfnx] {} uploaded file(s) deleted: expired, not named for {} s, or damaged", before - held.len(), self.settings.idle_s));
        }
    }

    /// How many there are, and the bytes they hold.
    pub fn size(&self) -> (usize, u64) {
        let held = self.held();
        (held.len(), held.values().map(|f| f.bytes).sum())
    }

    /// Keeps a picture, for `lasts` seconds at most. What is of no format the encoder reads is refused here; the
    /// encoder itself sees the picture when a prompt first names it.
    pub fn add(&self, name: &str, purpose: &str, data: &[u8], lasts: Option<u64>) -> Result<Arc<Stored>> {
        normalize(data).map_err(|e| refuse("file", format!("{e}: only pictures can be uploaded")))?;
        let (mime, ending) = kind(data);
        let id = format!("{ID}{}", hex_id(ID_DIGITS));
        let now = unix_now();
        let file = Stored {
            name: name_of(name, ending)?,
            mime: mime.to_owned(),
            purpose: purpose.to_owned(),
            bytes: data.len() as u64,
            created: (now * 1e3) as u64,
            ends: lasts.map(|s| now as u64 + s),
            used: AtomicU64::new(now as u64),
            idle_s: self.settings.idle_s,
            sha256: Sha256::digest(data).into(),
            path: self.settings.dir.join(&id),
            lost: AtomicBool::new(false),
            id,
        };
        let new = self.settings.dir.join(format!("{NEW}{}", file.id));
        let kept = self.write(&new, &file, data);
        if kept.is_err() {
            // nobody was told its id, and the next start removes what stays of a new one
            let _ = fs::remove_file(&new);
            let _ = fs::remove_file(&file.path);
        }
        kept
    }

    fn write(&self, new: &Path, file: &Stored, data: &[u8]) -> Result<Arc<Stored>> {
        let written = fs::OpenOptions::new().write(true).create_new(true).mode(0o600).open(new).and_then(|mut f| {
            f.write_all(format!("{}\n", file.head()).as_bytes())?;
            f.write_all(data)?;
            f.sync_all()
        });
        written.map_err(|e| failed(new, &e))?;
        // read back as the next start will read it
        let file = Stored { path: file.path.clone(), ..Stored::open(new.to_owned(), &file.id, file.idle_s).map_err(|e| failed(new, &io::Error::other(e)))? };
        let mut held = self.held();
        self.sweep(&mut held);
        let used: u64 = held.values().map(|f| f.bytes).sum();
        if used + file.bytes > self.settings.max_bytes {
            return Err(Error::Param {
                message: format!(
                    "the uploaded files hold {} of {} MiB, and this one needs {}: delete some (DELETE /v1/files/ID), or raise \"max_mib\" of \"files\" in the server's config",
                    used.div_ceil(1 << 20),
                    self.settings.max_bytes >> 20,
                    file.bytes.div_ceil(1 << 20)
                ),
                param: Some("file".into()),
                code: Some("storage_limit_exceeded".into()),
            });
        }
        fs::rename(new, &file.path).and_then(|()| fs::File::open(&self.settings.dir)?.sync_all()).map_err(|e| failed(&file.path, &e))?;
        let file = Arc::new(file);
        held.insert(file.id.clone(), file.clone());
        Ok(file)
    }

    pub fn get(&self, id: &str) -> Option<Arc<Stored>> {
        self.held().get(id).filter(|f| f.here()).cloned()
    }

    /// The picture a prompt names, which starts its time again. NoFile: the id names none.
    pub fn named(&self, id: &str) -> Result<Arc<Stored>> {
        // under the lock: it must not expire in between
        let held = self.held();
        let f = held.get(id).filter(|f| f.here()).ok_or_else(|| Error::NoFile { id: id.to_owned(), at: None })?;
        f.named().map(|()| f.clone())
    }

    /// The newest first.
    pub fn list(&self) -> Vec<Arc<Stored>> {
        let mut held = self.held();
        self.sweep(&mut held);
        let mut all: Vec<_> = held.values().filter(|f| f.here()).cloned().collect();
        all.sort_by(|a, b| (b.created, &b.id).cmp(&(a.created, &a.id)));
        all
    }

    /// False: there is none.
    pub fn delete(&self, id: &str) -> Result<bool> {
        let mut held = self.held();
        let Some(f) = held.get(id).filter(|f| !f.expired()) else { return Ok(false) };
        match fs::remove_file(&f.path) {
            Err(e) if e.kind() != io::ErrorKind::NotFound => return Err(failed(&f.path, &e)),
            _ => {}
        }
        held.remove(id);
        Ok(true)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const GIF: &[u8] = b"GIF89a, a picture";

    struct Folder(PathBuf);

    impl Folder {
        fn new() -> Folder {
            Folder(std::env::temp_dir().join(format!("sfnx-files-{}", hex_id(12))))
        }
        fn open(&self, max_bytes: u64) -> std::result::Result<Files, String> {
            Files::open(Settings { dir: self.0.join("deep/files"), max_bytes, idle_s: 3600 })
        }
        fn names(&self) -> Vec<String> {
            let mut all: Vec<String> = fs::read_dir(self.0.join("deep/files")).unwrap().map(|e| e.unwrap().file_name().into_string().unwrap()).collect();
            all.sort();
            all
        }
    }

    impl Drop for Folder {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    fn why(r: Result<Arc<Stored>>) -> String {
        r.unwrap_err().to_string()
    }

    #[test]
    fn a_picture_outlasts_the_server() {
        let d = Folder::new();
        let files = d.open(1 << 20).unwrap();
        let f = files.add("C:\\shots\\é one.gif", "vision", GIF, Some(3600)).unwrap();
        assert!(is_id(&f.id) && f.ends.unwrap() >= f.created / 1000 + 3600);
        assert_eq!((f.name.as_str(), f.mime.as_str(), f.bytes, f.read().unwrap()), ("é one.gif", "image/gif", GIF.len() as u64, GIF.to_vec()));
        assert_eq!(files.add("", "vision", GIF, None).unwrap().name, "unnamed.gif");
        drop(files);
        let files = d.open(1 << 20).unwrap();
        let again = files.get(&f.id).unwrap();
        assert_eq!((again.head(), again.read().unwrap(), files.size()), (f.head(), GIF.to_vec(), (2, 2 * GIF.len() as u64)));
        assert!(files.delete(&f.id).unwrap() && !files.delete(&f.id).unwrap() && files.get(&f.id).is_none());
        assert!(matches!(f.read(), Err(Error::NoFile { .. })));
        drop(files);
        assert_eq!(d.open(1).unwrap().list().len(), 1);
    }

    #[test]
    fn what_is_no_picture_or_has_no_room_is_refused_and_leaves_nothing() {
        let d = Folder::new();
        let files = d.open(GIF.len() as u64 + 1).unwrap();
        assert!(why(files.add("a.pdf", "vision", b"%PDF-1.7", None)).contains("only pictures can be uploaded"));
        assert!(why(files.add("a\nb", "vision", GIF, None)).contains("the file's name"));
        assert!(why(files.add(&"n".repeat(256), "vision", GIF, None)).contains("the file's name"));
        assert_eq!(files.add(&"n".repeat(255), "vision", GIF, None).unwrap().name.len(), 255);
        assert!(why(files.add("b.gif", "vision", GIF, None)).contains("\"max_mib\""));
        assert_eq!(d.names().len(), 2, "the lock and one picture: {:?}", d.names());
    }

    #[test]
    fn an_expired_file_is_gone_and_makes_room() {
        let d = Folder::new();
        let files = d.open(GIF.len() as u64).unwrap();
        let old = files.add("a.gif", "vision", GIF, Some(0)).unwrap();
        let id = old.id.clone();
        assert!(files.get(&id).is_none() && !files.delete(&id).unwrap());
        files.tidy();
        assert_eq!(old.read().unwrap(), GIF, "a request that named it in time still reads it");
        drop(old);
        files.add("b.gif", "vision", GIF, None).unwrap();
        assert!(!d.names().contains(&id) && files.list().len() == 1);
    }

    #[test]
    fn a_picture_goes_an_hour_after_it_was_last_named() {
        let d = Folder::new();
        let files = d.open(1 << 20).unwrap();
        let ago = |f: &Stored, s: u64| {
            f.used.store(unix_now() as u64 - s, Ordering::Relaxed);
            fs::File::open(&f.path).unwrap().set_modified(SystemTime::now() - std::time::Duration::from_secs(s)).unwrap();
        };
        let [named, idle, ended] = [None, None, Some(60)].map(|lasts| files.add("a.gif", "vision", GIF, lasts).unwrap());
        assert!(ended.expires() <= unix_now() as u64 + 60 && named.expires() > unix_now() as u64 + 3500);
        ago(&named, 3500);
        ago(&idle, 3500);
        files.named(&named.id).unwrap();
        files.get(&idle.id).unwrap();
        drop(files);
        // a start in between forgets neither
        let files = d.open(1 << 20).unwrap();
        let left = |id: &str| files.get(id).unwrap().expires() - unix_now() as u64;
        assert!(left(&named.id) > 3500 && left(&idle.id) <= 100);
        ago(&files.get(&idle.id).unwrap(), 3600);
        assert!(matches!(files.named(&idle.id), Err(Error::NoFile { .. })));
        files.tidy();
        assert!(!idle.path.exists() && named.path.exists());
        files.named(&ended.id).unwrap();
        assert!(files.get(&ended.id).unwrap().expires() <= unix_now() as u64 + 60, "naming it does not move the end its client gave it");
    }

    #[test]
    fn a_damaged_file_is_left_out_and_a_cut_upload_removed() {
        let d = Folder::new();
        let files = d.open(1 << 20).unwrap();
        let ids: Vec<String> = (0..4).map(|_| files.add("a.gif", "vision", GIF, None).unwrap().id.clone()).collect();
        let dir = files.settings.dir.clone();
        drop(files);
        let whole = fs::read(dir.join(&ids[0])).unwrap();
        fs::write(dir.join(&ids[1]), &whole[..whole.len() - 1]).unwrap();
        fs::write(dir.join(&ids[2]), "").unwrap();
        fs::write(dir.join(&ids[3]), "{}\n").unwrap();
        fs::write(dir.join(format!("{NEW}{}", ids[0])), "x").unwrap();
        fs::write(dir.join("notes.txt"), "someone else's").unwrap();
        let files = d.open(1 << 20).unwrap();
        assert_eq!(files.list().iter().map(|f| &f.id).collect::<Vec<_>>(), [&ids[0]]);
        assert_eq!(d.names().len(), 6, "{:?}", d.names());
    }

    #[test]
    fn a_picture_that_is_gone_or_changed_is_no_longer_named() {
        let d = Folder::new();
        let files = d.open(1 << 20).unwrap();
        let ids: Vec<String> = (0..2).map(|_| files.add("a.gif", "vision", GIF, None).unwrap().id.clone()).collect();
        let dir = files.settings.dir.clone();
        let mut changed = fs::read(dir.join(&ids[0])).unwrap();
        *changed.last_mut().unwrap() ^= 1;
        fs::write(dir.join(&ids[0]), changed).unwrap();
        fs::remove_file(dir.join(&ids[1])).unwrap();
        drop(files);
        let files = d.open(1 << 20).unwrap();
        assert_eq!(files.list().len(), 1);
        let f = files.get(&ids[0]).unwrap();
        assert!(matches!(f.read(), Err(Error::NoFile { id, .. }) if id == ids[0]));
        assert!(files.get(&ids[0]).is_none() && files.list().is_empty());
        drop(f);
        files.tidy();
        assert!(files.size().0 == 0 && !dir.join(&ids[0]).exists(), "it takes no room that nobody can see");
    }

    #[test]
    fn a_time_in_the_future_is_now() {
        let d = Folder::new();
        let files = d.open(1 << 20).unwrap();
        let f = files.add("a.gif", "vision", GIF, None).unwrap();
        let soon = || unix_now() as u64 + 3600;
        f.used.store(soon() + 86400, Ordering::Relaxed);
        files.tidy();
        assert!(f.expires() <= soon());
        fs::File::open(&f.path).unwrap().set_modified(SystemTime::now() + std::time::Duration::from_secs(86400)).unwrap();
        drop(files);
        assert!(d.open(1 << 20).unwrap().get(&f.id).unwrap().expires() <= soon());
    }

    #[test]
    fn a_disk_that_fails_is_no_fault_of_the_request() {
        let d = Folder::new();
        let files = d.open(1 << 20).unwrap();
        let f = files.add("a.gif", "vision", GIF, None).unwrap();
        fs::remove_file(&f.path).unwrap();
        fs::create_dir(&f.path).unwrap();
        assert!(matches!(f.read(), Err(Error::Busy(..))) && matches!(files.delete(&f.id), Err(Error::Busy(..))));
        assert!(files.get(&f.id).is_some());
        fs::remove_dir_all(&files.settings.dir).unwrap();
        assert!(matches!(files.add("a.gif", "vision", GIF, None), Err(Error::Busy(..))));
    }

    #[test]
    fn a_folder_has_one_server() {
        let d = Folder::new();
        let first = d.open(1).unwrap();
        assert!(d.open(1).err().unwrap().contains("another server keeps its files in"));
        drop(first);
        d.open(1).unwrap();
    }
}
