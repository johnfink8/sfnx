//! The command line and the run config: read, checked and refused before anything loads.
use crate::value::J;
use std::path::PathBuf;

/// Everything `main` needs, checked.
pub struct Config {
    pub mock: Option<crate::mock::Script>,
    pub host: String,
    pub port: u16,
    pub tokenizer: PathBuf,
    pub model_name: String,
    pub exe: String,
    pub engine_args: Vec<String>,
    pub cwd: PathBuf,
    pub log: Option<PathBuf>,
    pub engine_env: Vec<(String, String)>,
    pub silence_s: f64,
    pub vision: Option<crate::vision::Spawn>,
    pub gpus: Vec<u32>,
    pub requested_slots: usize,
    pub keys: Vec<String>,
    pub allowed_hosts: Vec<String>,
    pub settings: crate::service::Settings,
    pub api_monitor: bool,
    /// The Chat settings shared with other apps, kept next to the config.
    pub shared_path: Option<PathBuf>,
}

/// `Err`: the exit status and what to print.
pub fn from_args(_args: Vec<String>) -> Result<Config, (i32, String)> {
    todo!()
}

/// `--check-config PATH`: what `make install` runs; what the server would refuse at start, without starting.
pub fn check(_path: &std::path::Path) -> Result<(), String> {
    todo!()
}

/// POST /settings' defaults: known keys only, each checked (a J::Map).
pub fn clean_shared(_defaults: &J) -> Result<J, String> {
    todo!()
}
