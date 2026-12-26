//! The hardware readings behind /metrics: the cards through NVML, the CPUs, RAM and disk from /proc and /sys.
//! What cannot be read is null; nothing here can stop the server.
use crate::monitor::round;
use crate::value::J;
use libc::{c_char, c_int, c_uint, c_ulonglong, c_void};
use std::collections::{HashMap, HashSet, VecDeque};
use std::ffi::CStr;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Condvar, Mutex, MutexGuard, PoisonError};
use std::time::{Duration, Instant};

const HISTORY: usize = 60;
const SERIES: [&str; 10] =
    ["gpu_util", "gpu_mem_used", "gpu_temp", "gpu_power", "gpu_pcie_rx_mb", "cpu", "ram_used", "disk_read_mb", "tok_s", "prefill_tok_s_mean"];

/// NVIDIA's management library, which comes with every driver.
struct Nvml(*mut c_void);

struct Card {
    index: u32,
    lib: Arc<Nvml>,
    device: *mut c_void,
    name: Option<String>,
}

// SAFETY: NVML may be called from any thread, and its handles belong to the process.
unsafe impl Send for Nvml {}
unsafe impl Sync for Nvml {}
unsafe impl Send for Card {}

impl Nvml {
    fn open() -> Option<Arc<Nvml>> {
        // SAFETY: loading a system library by name; nvmlInit takes no arguments.
        unsafe {
            let lib = [c"libnvidia-ml.so.1", c"libnvidia-ml.so"].iter().map(|n| libc::dlopen(n.as_ptr(), libc::RTLD_NOW)).find(|l| !l.is_null())?;
            let nvml = Arc::new(Nvml(lib));
            let init = nvml.symbol(c"nvmlInit_v2").or_else(|| nvml.symbol(c"nvmlInit"))?;
            let init: extern "C" fn() -> c_int = std::mem::transmute(init);
            (init() == 0).then_some(nvml)
        }
    }

    fn symbol(&self, name: &CStr) -> Option<*mut c_void> {
        // SAFETY: the library stays loaded for the life of the process.
        let f = unsafe { libc::dlsym(self.0, name.as_ptr()) };
        (!f.is_null()).then_some(f)
    }

    /// The card nvidia-smi gives this number.
    fn card(self: &Arc<Nvml>, index: u32) -> Option<Card> {
        let get = self.symbol(c"nvmlDeviceGetHandleByIndex_v2").or_else(|| self.symbol(c"nvmlDeviceGetHandleByIndex"))?;
        let mut device = std::ptr::null_mut();
        // SAFETY: the signature is nvml.h's.
        let get: extern "C" fn(c_uint, *mut *mut c_void) -> c_int = unsafe { std::mem::transmute(get) };
        if get(index, &mut device) != 0 {
            return None;
        }
        let mut card = Card { index, lib: self.clone(), device, name: None };
        card.name = card.read_name();
        Some(card)
    }
}

impl Card {
    fn read_name(&self) -> Option<String> {
        let f = self.lib.symbol(c"nvmlDeviceGetName")?;
        let mut buf = [0u8; 97];
        // SAFETY: nvml.h's signature; the last byte stays 0.
        let f: extern "C" fn(*mut c_void, *mut c_char, c_uint) -> c_int = unsafe { std::mem::transmute(f) };
        let ok = f(self.device, buf.as_mut_ptr().cast(), 96) == 0;
        ok.then(|| CStr::from_bytes_until_nul(&buf).map(|n| n.to_string_lossy().into_owned()).unwrap_or_default())
    }

    /// A reading that fills in `N` numbers of type T.
    fn fill<T: Copy + Default, const N: usize>(&self, name: &CStr) -> Option<[T; N]> {
        let f = self.lib.symbol(name)?;
        let mut out = [T::default(); N];
        // SAFETY: every function named here takes the device and a pointer to N values of T (nvml.h).
        let f: extern "C" fn(*mut c_void, *mut T) -> c_int = unsafe { std::mem::transmute(f) };
        (f(self.device, out.as_mut_ptr()) == 0).then_some(out)
    }

    fn uint(&self, name: &CStr) -> Option<u32> {
        self.fill::<c_uint, 1>(name).map(|v| v[0])
    }

    /// A reading that also takes which one.
    fn uint_of(&self, name: &CStr, which: c_uint) -> Option<u32> {
        let f = self.lib.symbol(name)?;
        let mut out = 0;
        // SAFETY: as in `fill`, with the enum before the pointer.
        let f: extern "C" fn(*mut c_void, c_uint, *mut c_uint) -> c_int = unsafe { std::mem::transmute(f) };
        (f(self.device, which, &mut out) == 0).then_some(out)
    }

    fn read(&self) -> J {
        let mut out = J::Map(vec![]);
        if let Some([gpu, _]) = self.fill::<c_uint, 2>(c"nvmlDeviceGetUtilizationRates") {
            out.set("util", gpu.into());
        }
        if let Some([total, _, used]) = self.fill::<c_ulonglong, 3>(c"nvmlDeviceGetMemoryInfo") {
            out.set("mem_used", used.into());
            out.set("mem_total", total.into());
        }
        let milli = |v: Option<u32>| J::from(v.map(|v| f64::from(v) / 1000.0));
        let mib = |v: Option<u32>| J::from(v.map(|v| f64::from(v) / 1024.0));
        out.set("temp", self.uint_of(c"nvmlDeviceGetTemperature", 0).into());
        out.set("power", milli(self.uint(c"nvmlDeviceGetPowerUsage")));
        out.set("power_limit", milli(self.uint(c"nvmlDeviceGetEnforcedPowerLimit")));
        out.set("pcie_gen", self.uint(c"nvmlDeviceGetCurrPcieLinkGeneration").into()); // drops at idle
        out.set("pcie_gen_max", self.uint(c"nvmlDeviceGetMaxPcieLinkGeneration").into());
        out.set("pcie_width", self.uint(c"nvmlDeviceGetCurrPcieLinkWidth").into());
        out.set("pcie_rx_mb", mib(self.uint_of(c"nvmlDeviceGetPcieThroughput", 1))); // KB/s
        out.set("pcie_tx_mb", mib(self.uint_of(c"nvmlDeviceGetPcieThroughput", 0)));
        out
    }
}

/// The cards' readings as one sample's fields: with several, their total (memory, power, PCIe), mean (load) or hottest,
/// and each card's own under "gpus".
fn card_fields(cards: &[(u32, Option<String>, J)]) -> J {
    let mut out = J::Map(vec![]);
    let Some((_, _, first)) = cards.first() else { return out };
    let mut all = first.clone();
    if cards.len() > 1 {
        let values = |k: &str| -> Vec<J> { cards.iter().filter_map(|c| c.2.get(k)).filter(|v| !v.is_null()).cloned().collect() };
        let sum = |v: &[J]| {
            v.iter().cloned().reduce(|a, b| match (&a, &b) {
                (J::Int(a), J::Int(b)) => J::Int(a + b),
                _ => J::Float(a.num().unwrap_or(0.0) + b.num().unwrap_or(0.0)),
            })
        };
        for k in ["mem_used", "mem_total", "power", "power_limit", "pcie_rx_mb", "pcie_tx_mb"] {
            all.set(k, sum(&values(k)).unwrap_or(J::Null));
        }
        let load = values("util");
        all.set("util", sum(&load).and_then(|s| s.num()).map(|s| s / load.len() as f64).into());
        let hot = values("temp").into_iter().max_by(|a, b| a.num().partial_cmp(&b.num()).unwrap_or(std::cmp::Ordering::Equal));
        all.set("temp", hot.unwrap_or(J::Null));
        let each = |(i, name, r): &(u32, Option<String>, J)| {
            let mut c = J::obj([("index", (*i).into()), ("name", name.clone().into())]);
            for k in ["util", "mem_used", "mem_total", "temp", "power"] {
                c.set(k, r.get(k).cloned().unwrap_or(J::Null));
            }
            c
        };
        out.set("gpus", J::List(cards.iter().map(each).collect()));
    }
    for (k, v) in all.map().unwrap_or_default() {
        out.set(&format!("gpu_{k}"), v.clone());
    }
    out
}

/// /proc/stat's first line: user, nice, system, idle, iowait, irq, softirq, steal, guest, guest_nice.
fn cpu_times(stat: &str) -> Option<Vec<f64>> {
    let line = stat.lines().next()?.strip_prefix("cpu ")?;
    line.split_whitespace().take(10).map(|x| x.parse().ok()).collect()
}

/// The share of time not idle between two readings, in percent.
fn cpu_percent(before: &[f64], after: &[f64]) -> f64 {
    let d: Vec<f64> = before.iter().zip(after).map(|(a, b)| (b - a).max(0.0)).collect();
    let at = |i: usize| d.get(i).copied().unwrap_or(0.0);
    // the guests' time is in user and nice already
    let total = d.iter().sum::<f64>() - at(8) - at(9);
    if total == 0.0 { 0.0 } else { round((total - at(3) - at(4)) / total * 100.0, 1) }
}

/// (total - available, total) in bytes, as `free` counts them.
fn memory(meminfo: &str, zoneinfo: impl Fn() -> Option<String>, page: i64) -> Option<(i64, i64)> {
    let get = |name: &str| -> Option<i64> {
        let line = meminfo.lines().find_map(|l| l.strip_prefix(name)?.strip_prefix(':'))?;
        Some(line.split_whitespace().next()?.parse::<i64>().ok()? * 1024)
    };
    let (total, free) = (get("MemTotal")?, get("MemFree")?);
    let estimate = || {
        // kernels without MemAvailable (or with a 0 there): the kernel's own rule
        let lists = (get("Active(file)"), get("Inactive(file)"), get("SReclaimable"), zoneinfo());
        let (Some(active), Some(inactive), Some(slab), Some(zones)) = lists else { return free + get("Cached").unwrap_or(0) };
        let low = zones.lines().filter_map(|l| l.trim().strip_prefix("low")?.split_whitespace().next()?.parse::<i64>().ok()).sum::<i64>() * page;
        let (cache, low, slab) = ((active + inactive) as f64, low as f64, slab as f64);
        ((free as f64 - low) + (cache - (cache / 2.0).min(low)) + (slab - (slab / 2.0).min(low))) as i64
    };
    let available = match get("MemAvailable").filter(|a| *a != 0).unwrap_or_else(estimate) {
        a if a < 0 => 0,
        a if a > total => free, // inside a container whose /proc is the host's
        a => a,
    };
    Some((total - available, total))
}

/// Each disk's bytes read and written (/proc/diskstats); None when a line does not read. `disk`: a whole disk, no partition.
fn disks(diskstats: &str, disk: impl Fn(&str) -> bool) -> Option<HashMap<String, [u64; 2]>> {
    let mut out = HashMap::new();
    for line in diskstats.lines() {
        let f: Vec<&str> = line.split_whitespace().collect();
        let (name, read, written) = match f.len() {
            15 => (3, 6, 10),
            14 | 18.. => (2, 5, 9),
            7 => (2, 4, 6),
            _ => return None,
        };
        if disk(f[name]) {
            out.insert(f[name].to_owned(), [f[read].parse::<u64>().ok()? * 512, f[written].parse::<u64>().ok()? * 512]);
        }
    }
    Some(out)
}

/// Disk counters that only grow: one that starts again from 0 goes on from its last value.
#[derive(Default)]
struct Grown {
    last: HashMap<String, [u64; 2]>,
    lost: HashMap<String, [u64; 2]>,
}

impl Grown {
    fn total(&mut self, now: HashMap<String, [u64; 2]>) -> [u64; 2] {
        self.lost.retain(|k, _| now.contains_key(k));
        let mut sum = [0; 2];
        for (name, v) in &now {
            let lost = self.lost.entry(name.clone()).or_default();
            for i in 0..2 {
                if let Some(old) = self.last.get(name).filter(|old| v[i] < old[i]) {
                    lost[i] += old[i];
                }
                sum[i] += v[i] + lost[i];
            }
        }
        self.last = now;
        sum
    }
}

/// Reads /proc and /sys under `root`.
struct Host {
    root: PathBuf,
    cpu: Option<Vec<f64>>,
    grown: Grown,
    disk: Option<(Instant, [u64; 2])>,
}

impl Host {
    fn new(root: &Path) -> Host {
        let mut h = Host { root: root.to_owned(), cpu: None, grown: Grown::default(), disk: None };
        h.cpu = h.text("proc/stat").as_deref().and_then(cpu_times);
        h
    }

    fn text(&self, path: &str) -> Option<String> {
        std::fs::read(self.root.join(path)).ok().map(|b| String::from_utf8_lossy(&b).into_owned())
    }

    /// The entries of a /sys folder named `prefix` and a number.
    fn numbered(&self, folder: &str, prefix: &str) -> Vec<String> {
        let digit = |n: &str| n.strip_prefix(prefix).is_some_and(|r| r.starts_with(|c: char| c.is_ascii_digit()));
        let Ok(dir) = std::fs::read_dir(self.root.join(folder)) else { return vec![] };
        dir.flatten().filter_map(|e| e.file_name().into_string().ok()).filter(|n| digit(n)).collect()
    }

    /// How many values differ among the CPUs' topology files of this name.
    fn distinct(&self, file: &str) -> Option<usize> {
        let cpus = self.numbered("sys/devices/system/cpu", "cpu");
        let all: HashSet<String> =
            cpus.iter().filter_map(|c| self.text(&format!("sys/devices/system/cpu/{c}/topology/{file}"))).map(|s| s.trim().to_owned()).collect();
        (!all.is_empty()).then_some(all.len())
    }

    fn cores(&self) -> Option<usize> {
        self.distinct("core_cpus_list").or_else(|| self.distinct("thread_siblings_list")).or_else(|| cpuinfo_cores(&self.text("proc/cpuinfo")?))
    }

    fn cpu_name(&self) -> Option<String> {
        let info = self.text("proc/cpuinfo")?;
        info.lines().filter(|l| l.starts_with("model name")).find_map(|l| Some(l.split_once(':')?.1.trim().to_owned()))
    }

    fn sample(&mut self, out: &mut J) {
        let times = self.text("proc/stat").as_deref().and_then(cpu_times);
        if let Some(now) = &times {
            out.set("cpu", cpu_percent(self.cpu.as_ref().unwrap_or(now), now).into());
        }
        self.cpu = times.or(self.cpu.take());
        // SAFETY: sysconf only reads.
        let page = unsafe { libc::sysconf(libc::_SC_PAGESIZE) };
        if let Some((used, total)) = self.text("proc/meminfo").and_then(|m| memory(&m, || self.text("proc/zoneinfo"), page)) {
            out.set("ram_used", used.into());
            out.set("ram_total", total.into());
        }
        let rates = self.disk_rates(Instant::now());
        out.set("disk_read_mb", rates.map(|r| r[0]).into());
        out.set("disk_write_mb", rates.map(|r| r[1]).into());
    }

    /// MiB/s read and written since the last call.
    fn disk_rates(&mut self, now: Instant) -> Option<[f64; 2]> {
        let whole = |name: &str| self.root.join("sys/block").join(name.replace('/', "!")).exists();
        let counters = disks(&self.text("proc/diskstats")?, whole).filter(|d| !d.is_empty())?;
        let total = self.grown.total(counters);
        let (then, before) = self.disk.replace((now, total))?;
        let s = now.checked_duration_since(then)?.as_secs_f64();
        (s > 0.0).then(|| [0, 1].map(|i| (total[i] as f64 - before[i] as f64) / s / (1u64 << 20) as f64))
    }
}

fn cpuinfo_cores(cpuinfo: &str) -> Option<usize> {
    let mut packages: HashMap<usize, usize> = HashMap::new();
    for section in cpuinfo.split("\n\n") {
        let get = |name: &str| section.lines().find_map(|l| l.strip_prefix(name)?.trim_start().strip_prefix(':')?.trim().parse::<usize>().ok());
        if let (Some(id), Some(cores)) = (get("physical id"), get("cpu cores")) {
            packages.insert(id, cores);
        }
    }
    Some(packages.values().sum()).filter(|n| *n > 0)
}

#[derive(Default)]
struct Readings {
    now: J,
    history: Vec<(&'static str, VecDeque<J>)>,
    closed: bool,
}

struct Shared {
    readings: Mutex<Readings>,
    wake: Condvar,
}

impl Shared {
    fn lock(&self) -> MutexGuard<'_, Readings> {
        self.readings.lock().unwrap_or_else(PoisonError::into_inner)
    }

    fn keep(&self, s: J) {
        let mut r = self.lock();
        if r.history.is_empty() {
            r.history = SERIES.map(|k| (k, VecDeque::with_capacity(HISTORY + 1))).into();
        }
        for (k, h) in &mut r.history {
            h.push_back(match s.get(k) {
                Some(J::Float(f)) => J::Float(round(*f, 2)),
                v => v.cloned().unwrap_or(J::Null),
            });
            if h.len() > HISTORY {
                h.pop_front();
            }
        }
        r.now = s;
    }
}

pub struct Telemetry {
    shared: Arc<Shared>,
    facts: J,
}

impl Telemetry {
    /// Samples on a thread of its own until dropped; `extra` adds the server's own rates to each sample (a J::Map).
    pub fn start(gpus: Vec<u32>, extra: Box<dyn Fn() -> J + Send + Sync>) -> Arc<Telemetry> {
        Telemetry::over(Path::new("/"), gpus, extra)
    }

    fn over(root: &Path, gpus: Vec<u32>, extra: Box<dyn Fn() -> J + Send + Sync>) -> Arc<Telemetry> {
        let gpus = if gpus.is_empty() { vec![0] } else { gpus };
        let nvml = Nvml::open();
        let cards: Vec<Card> = gpus.iter().filter_map(|i| nvml.as_ref()?.card(*i)).collect();
        let mut host = Host::new(root);
        let names: Vec<&str> = cards.iter().map(|c| c.name.as_deref().unwrap_or("?")).collect();
        // SAFETY: sysconf only reads.
        let threads = unsafe { libc::sysconf(libc::_SC_NPROCESSORS_ONLN) };
        let facts = J::obj([
            ("gpu_name", (!names.is_empty()).then(|| names.join(" + ")).into()),
            ("gpu_count", cards.len().max(1).into()),
            ("cpu_name", host.cpu_name().into()),
            ("cores", host.cores().into()),
            ("threads", (threads > 0).then_some(threads).into()),
            ("sockets", host.distinct("physical_package_id").into()),
            ("numa_nodes", Some(host.numbered("sys/devices/system/node", "node").len()).filter(|n| *n > 0).into()),
        ]);
        let shared = Arc::new(Shared { readings: Mutex::new(Readings { now: J::Map(vec![]), ..Readings::default() }), wake: Condvar::new() });
        let mine = shared.clone();
        let run = move || {
            while !mine.lock().closed {
                let reads: Vec<_> = cards.iter().map(|c| (c.index, c.name.clone(), c.read())).collect();
                let mut s = card_fields(&reads);
                host.sample(&mut s);
                for (k, v) in extra().map().unwrap_or_default() {
                    s.set(k, v.clone());
                }
                mine.keep(s);
                let r = mine.lock();
                let _ = mine.wake.wait_timeout_while(r, Duration::from_secs(1), |r| !r.closed);
            }
        };
        if let Err(e) = std::thread::Builder::new().name("telemetry".into()).spawn(run) {
            crate::monitor::say(&format!("[sfnx] no hardware readings: {e}"));
        }
        Arc::new(Telemetry { shared, facts })
    }

    /// {"now", "history", "static"}
    pub fn snapshot(&self) -> J {
        let r = self.shared.lock();
        let history = r.history.iter().map(|(k, h)| ((*k).to_owned(), J::List(h.iter().cloned().collect()))).collect();
        J::obj([("now", r.now.clone()), ("history", J::Map(history)), ("static", self.facts.clone())])
    }

    pub fn gpu_busy(&self) -> bool {
        self.shared.lock().now.get("gpu_util").and_then(J::num).is_some_and(|u| u >= 10.0)
    }
}

impl Drop for Telemetry {
    fn drop(&mut self) {
        self.shared.lock().closed = true;
        self.shared.wake.notify_all();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn folder(name: &str, files: &[(&str, &str)]) -> PathBuf {
        let root = std::env::temp_dir().join(format!("sfnx-telemetry-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        for (p, text) in files {
            let p = root.join(p);
            std::fs::create_dir_all(p.parent().unwrap()).unwrap();
            std::fs::write(p, text).unwrap();
        }
        root
    }

    #[test]
    fn cpu_share() {
        let a = cpu_times("cpu  100 10 50 800 40 0 0 0 30 0\ncpu0 1 2 3 4\n").unwrap();
        let b = cpu_times("cpu  180 10 70 880 60 0 0 0 60 0\n").unwrap();
        // user +80 (30 of it a guest's), system +20, idle +80, iowait +20
        assert_eq!(cpu_percent(&a, &b), 50.0);
        assert_eq!(cpu_percent(&b, &a), 0.0); // counters that went back
        assert_eq!(cpu_percent(&a, &a), 0.0);
        assert!(cpu_times("intr 5").is_none());
    }

    #[test]
    fn ram_in_use() {
        let m = "MemTotal:       1000 kB\nMemFree:         100 kB\nMemAvailable:    600 kB\nCached:          300 kB\n";
        assert_eq!(memory(m, || None, 4096), Some((400 * 1024, 1000 * 1024)));
        assert_eq!(memory(&m.replace("600", "2000"), || None, 4096), Some((900 * 1024, 1000 * 1024)));
        assert_eq!(memory(&m.replace("600", "0"), || None, 4096), Some((600 * 1024, 1000 * 1024)));
        let old = "MemTotal: 1000 kB\nMemFree: 100 kB\nCached: 300 kB\nActive(file): 100 kB\nInactive(file): 100 kB\nSReclaimable: 40 kB\n";
        let zones = || Some("Node 0, zone DMA\n  pages free 5\n        low      10\n        high 3\n".to_owned());
        // 100 - 40 + (200 - 40) + (40 - 20) = 240 kB free for use
        assert_eq!(memory(old, zones, 4096), Some((760 * 1024, 1000 * 1024)));
        assert_eq!(memory("nothing", || None, 4096), None);
    }

    #[test]
    fn disk_counters() {
        let text = "   8       0 sda 10 0 2048 5 20 0 4096 5 0 9 9\n   8       1 sda1 10 0 2048 5 20 0 4096 5 0 9 9\n 259 0 nvme0n1 1 0 2 0 1 0 4 0 0 0 0 0 0 0 0 0 0\n 7 0 loop0 1 8 1 8\n";
        let got = disks(text, |n| !n.ends_with("sda1")).unwrap();
        assert_eq!(got["sda"], [2048 * 512, 4096 * 512]);
        assert_eq!(got["nvme0n1"], [1024, 2048]);
        assert_eq!(got["loop0"], [8 * 512, 8 * 512]);
        assert_eq!(got.len(), 3);
        assert!(disks("8 0 sda 1 2\n", |_| true).is_none());
        let mut g = Grown::default();
        let of = |r, w| HashMap::from([("sda".to_owned(), [r, w])]);
        assert_eq!(g.total(of(100, 50)), [100, 50]);
        assert_eq!(g.total(of(20, 60)), [120, 60]); // the reads wrapped
        assert_eq!(g.total(of(30, 60)), [130, 60]);
    }

    #[test]
    fn disk_rate_is_mebibytes_a_second() {
        let line = |r: u64, w: u64| format!("8 0 sda 1 0 {r} 0 1 0 {w} 0 0 0 0\n");
        let root = folder("disk", &[("proc/diskstats", &line(0, 0)), ("sys/block/sda/stat", "")]);
        let mut h = Host::new(&root);
        let t = Instant::now();
        assert_eq!(h.disk_rates(t), None);
        std::fs::write(root.join("proc/diskstats"), line(8192, 2048)).unwrap();
        assert_eq!(h.disk_rates(t + Duration::from_secs(2)), Some([2.0, 0.5]));
        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn several_cards_are_summed_and_listed() {
        let card = |util: i32, used: u64, temp: i32, power: J| {
            J::obj([("util", util.into()), ("mem_used", used.into()), ("mem_total", 100.into()), ("temp", temp.into()), ("power", power), ("pcie_gen", 3.into())])
        };
        let one = card_fields(&[(2, Some("V100".into()), card(10, 5, 40, 50.5.into()))]);
        assert_eq!((one.get("gpu_util"), one.get("gpus")), (Some(&J::Int(10)), None));
        let three = card_fields(&[
            (0, Some("A".into()), card(10, 5, 40, 50.5.into())),
            (1, None, card(21, 6, 60, J::Null)),
            (2, Some("C".into()), card(30, 7, 50, 1.0.into())),
        ]);
        let get = |k: &str| three.get(k).cloned().unwrap();
        assert_eq!([get("gpu_mem_used"), get("gpu_mem_total"), get("gpu_temp"), get("gpu_pcie_gen")], [18, 300, 60, 3].map(J::from));
        assert_eq!([get("gpu_power"), get("gpu_util"), get("gpu_power_limit")], [51.5.into(), (61.0 / 3.0).into(), J::Null]);
        let gpus = get("gpus");
        assert_eq!(gpus.list().unwrap().len(), 3);
        assert_eq!(gpus.list().unwrap()[1].get("name"), Some(&J::Null));
        assert_eq!(card_fields(&[]), J::Map(vec![]));
    }

    #[test]
    fn cores_and_sockets() {
        let mut files = vec![];
        for c in 0..8 {
            files.push((format!("sys/devices/system/cpu/cpu{c}/topology/physical_package_id"), format!("{}\n", c / 4)));
            files.push((format!("sys/devices/system/cpu/cpu{c}/topology/core_cpus_list"), format!("{}\n", c / 2)));
        }
        files.push(("sys/devices/system/cpu/cpufreq/x".into(), String::new()));
        files.push(("sys/devices/system/node/node0/x".into(), String::new()));
        files.push(("proc/cpuinfo".into(), "processor : 0\nmodel name\t: Xeon: fast\nphysical id\t: 0\ncpu cores\t: 6\n\nphysical id\t: 1\ncpu cores\t: 6\n\nphysical id\t: 1\ncpu cores\t: 6\n".into()));
        let files: Vec<(&str, &str)> = files.iter().map(|(a, b)| (a.as_str(), b.as_str())).collect();
        let root = folder("cores", &files);
        let h = Host::new(&root);
        assert_eq!((h.cores(), h.distinct("physical_package_id"), h.cpu_name().as_deref()), (Some(4), Some(2), Some("Xeon: fast")));
        assert_eq!(h.numbered("sys/devices/system/node", "node").len(), 1);
        assert_eq!(cpuinfo_cores(&h.text("proc/cpuinfo").unwrap()), Some(12));
        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn samples_without_disks_and_keeps_a_minute() {
        let root = folder(
            "none",
            &[("proc/stat", "cpu 1 1 1 1 1 1 1\n"), ("proc/meminfo", "MemTotal: 64 kB\nMemFree: 1 kB\nMemAvailable: 40 kB\n"), ("proc/diskstats", "")],
        );
        let t = Telemetry::over(&root, vec![], Box::new(|| J::obj([("tok_s", 1.234.into())])));
        let end = Instant::now() + Duration::from_secs(5);
        while t.snapshot().get("now").and_then(|n| n.get("tok_s")).is_none() && Instant::now() < end {
            std::thread::sleep(Duration::from_millis(10));
        }
        let s = t.snapshot();
        let now = s.get("now").unwrap();
        assert_eq!(now.get("ram_used"), Some(&J::Int(24 * 1024)));
        assert_eq!((now.get("disk_read_mb"), now.get("disk_write_mb")), (Some(&J::Null), Some(&J::Null)));
        assert_eq!(now.get("cpu"), Some(&J::Float(0.0)));
        assert_eq!(s.get("history").unwrap().get("tok_s").unwrap().list().unwrap()[0], J::Float(1.23));
        assert!(!t.gpu_busy());
        for _ in 0..70 {
            t.shared.keep(J::obj([("gpu_util", 10.into())]));
        }
        assert!(t.gpu_busy());
        assert_eq!(t.snapshot().get("history").unwrap().get("cpu").unwrap().list().unwrap().len(), 60);
        std::fs::remove_dir_all(root).unwrap();
    }
}
