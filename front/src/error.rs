//! What can end a request, by what the client is told about it.
use crate::value::J;
use std::fmt;

#[derive(Clone, Debug)]
pub enum Error {
    /// The request is wrong: 400.
    Invalid(String),
    /// The same, of the field `param`.
    Param { message: String, param: Option<String>, code: Option<String> },
    /// No uploaded file has this id (any more); `at`: the field that names it. A client can upload it again.
    NoFile { id: String, at: Option<String> },
    /// No model of that name is served here: 404.
    NoModel(String),
    /// Another model's server did not answer: 502, or 503 when it could not be reached.
    Upstream(u16, String),
    /// A body that cannot be read (malformed, too large): its status.
    Body(u16, String),
    /// The engine process ended, or was ended, during the request: 503, and the next request starts it again.
    EngineDied(String),
    /// The engine reported an error (its ERR line) and is still running.
    EngineRefused(String),
    /// The engine gave this request's slot to another one: 500.
    SlotLost(String),
    /// The engine is not ready yet: 503.
    EngineStarting(String),
    /// Every slot stayed refused: 503 with Retry-After seconds.
    Busy(String, Option<u32>),
    /// The engine process would not end: 503.
    EngineStuck(String),
    /// The reply is not the JSON the request asked for: 502.
    Structured(String),
    /// The client hung up: nothing is left to answer.
    ClientGone,
}

pub type Result<T> = std::result::Result<T, Error>;

impl Error {
    pub fn invalid(m: impl Into<String>) -> Error {
        Error::Invalid(m.into())
    }

    /// Its words with the field in them, for where nothing else names it.
    pub fn named(&self) -> String {
        match self {
            Error::Param { message, param: Some(at), .. } if !message.contains(at.as_str()) => format!("{at}: {message}"),
            e => e.to_string(),
        }
    }
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Error::Invalid(m) | Error::NoModel(m) | Error::Upstream(_, m) | Error::Body(_, m) | Error::EngineDied(m) | Error::EngineRefused(m) | Error::SlotLost(m) => f.write_str(m),
            Error::EngineStarting(m) | Error::Busy(m, _) | Error::EngineStuck(m) | Error::Structured(m) => f.write_str(m),
            Error::Param { message, .. } => f.write_str(message),
            Error::NoFile { id, .. } => write!(f, "no uploaded file {id:?} on this server: it was deleted, has expired or was never uploaded here"),
            Error::ClientGone => f.write_str("the client disconnected"),
        }
    }
}

impl std::error::Error for Error {}

/// `{"error": {"type": .., "message": ..}}`
pub fn error_body(kind: &str, message: &str) -> J {
    J::obj([("error", J::obj([("type", J::from(kind)), ("message", J::from(message))]))])
}
