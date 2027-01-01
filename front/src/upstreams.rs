//! Other model servers behind this one's address. A request that names one of their models is theirs, unread and
//! unchanged; once there is one, every request must name its model, as OpenAI's own API has it.
use crate::error::{Error, Result};
use crate::fields::kind_of;
use crate::json::dumps;
use crate::value::J;
use hyper::Uri;
use hyper::header::HeaderValue;

const KEYS: [&str; 2] = ["url", "api_key"];

#[derive(Debug)]
pub struct Upstream {
    /// What requests call it, and what it is listed as.
    pub model: String,
    pub host: String,
    pub port: u16,
    /// Sent with each request; this server's own key never is.
    pub bearer: Option<HeaderValue>,
}

impl Upstream {
    /// "host:port", as a URL has it.
    pub fn address(&self) -> String {
        if self.host.contains(':') { format!("[{}]:{}", self.host, self.port) } else { format!("{}:{}", self.host, self.port) }
    }
}

/// The models served at this address: the engine's own and the others.
#[derive(Debug, Default)]
pub struct Models {
    pub own: String,
    pub others: Vec<Upstream>,
}

impl Models {
    /// The server of the model a request names; None: this one.
    pub fn of(&self, named: Option<&J>) -> Result<Option<&Upstream>> {
        if self.others.is_empty() {
            return Ok(None);
        }
        let at = |message: String| Error::Param { message, param: Some("model".into()), code: None };
        let name = match named {
            None | Some(J::Null) => "",
            Some(J::Str(s)) => s,
            Some(v) => return Err(at(format!("model must be a string, not {}", kind_of(v)))),
        };
        if name.is_empty() {
            return Err(at(format!("you must provide a model: this server has {}", self.names())));
        }
        if name == self.own {
            return Ok(None);
        }
        let found = self.others.iter().find(|u| u.model == name);
        found.map(Some).ok_or_else(|| Error::NoModel(format!("the model {name:?} does not exist: this server has {}", self.names())))
    }

    fn names(&self) -> String {
        let others = self.others.iter().map(|u| u.model.as_str());
        std::iter::once(self.own.as_str()).chain(others).map(|n| format!("{n:?}")).collect::<Vec<_>>().join(", ")
    }
}

/// `{"model name": {"url": "http://127.0.0.1:8097", "api_key": ".."}}`
pub fn read(section: &J) -> std::result::Result<Vec<Upstream>, String> {
    match section {
        J::Null => Ok(vec![]),
        J::Map(m) => m.iter().map(|(name, v)| one(name, v).map_err(|e| format!("upstreams: {name:?}: {e}"))).collect(),
        v => Err(format!("\"upstreams\" must be an object (model names and their servers), not {}", kind_of(v))),
    }
}

/// Two servers of one name: which one a request means could not be told.
pub fn check_names(own: &str, others: &[Upstream]) -> std::result::Result<(), String> {
    for (i, u) in others.iter().enumerate() {
        if u.model == own {
            return Err(format!("upstreams: {own:?} is this server's own model (\"model_name\")"));
        }
        if others[..i].iter().any(|o| o.model == u.model) {
            return Err(format!("upstreams: {:?} is there twice", u.model));
        }
    }
    Ok(())
}

fn one(name: &str, v: &J) -> std::result::Result<Upstream, String> {
    if name.is_empty() {
        return Err("a model needs a name".into());
    }
    let fields = v.map().ok_or_else(|| format!("expected {{\"url\": \"http://host:port\"}}, not {}", dumps(v)))?;
    if let Some((k, _)) = fields.iter().find(|(k, _)| !KEYS.contains(&k.as_str())) {
        return Err(format!("unknown key {k:?}; it takes {}", KEYS.join(", ")));
    }
    let url = v.get("url").and_then(J::str).ok_or("\"url\" must be the server's address, like \"http://127.0.0.1:8097\"")?;
    let bad = |why: &str| format!("url {url:?}: {why}");
    let uri: Uri = url.parse().map_err(|e| bad(&format!("{e}")))?;
    if uri.scheme_str() != Some("http") {
        return Err(bad("it must start with http:// (TLS is not supported)"));
    }
    if !matches!(uri.path(), "" | "/") || uri.query().is_some() {
        return Err(bad("leave out the path: a request's own (/v1/...) is used"));
    }
    if uri.authority().is_some_and(|a| a.as_str().contains('@')) {
        return Err(bad("it cannot carry a user name; \"api_key\" is sent as a bearer token"));
    }
    let host = uri.host().unwrap_or("").trim_matches(['[', ']']).to_owned();
    let port = match uri.authority().and_then(|a| a.as_str().strip_prefix(uri.host().unwrap_or(""))) {
        Some("") => 80,
        _ => uri.port_u16().filter(|p| *p > 0).ok_or_else(|| bad("its port is not a number 1..65535"))?,
    };
    if host.is_empty() {
        return Err(bad("it names no host"));
    }
    let bearer = match v.get("api_key") {
        None | Some(J::Null) => None,
        Some(J::Str(k)) if !k.trim().is_empty() => {
            let mut h = HeaderValue::from_str(&format!("Bearer {}", k.trim())).map_err(|_| "\"api_key\" holds characters a header cannot carry")?;
            h.set_sensitive(true);
            Some(h)
        }
        Some(_) => return Err("\"api_key\" must be a string that is not empty; leave it out for none".into()),
    };
    Ok(Upstream { model: name.to_owned(), host, port, bearer })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::json;

    fn from(s: &str) -> std::result::Result<Vec<Upstream>, String> {
        read(&json::loads(s).unwrap())
    }

    #[test]
    fn addresses_and_keys() {
        let l = from(r#"{"a": {"url": "http://127.0.0.1:8097"}, "b": {"url": "http://box/", "api_key": " k "}, "c": {"url": "http://[::1]:9", "api_key": null}}"#).unwrap();
        assert_eq!(l.iter().map(Upstream::address).collect::<Vec<_>>(), ["127.0.0.1:8097", "box:80", "[::1]:9"]);
        assert_eq!(l.iter().map(|u| u.bearer.as_ref().map(|b| b.to_str().unwrap())).collect::<Vec<_>>(), [None, Some("Bearer k"), None]);
        assert!(from("null").unwrap().is_empty() && from("{}").unwrap().is_empty());
    }

    #[test]
    fn mistakes_stop_the_start() {
        for (given, why) in [
            ("[]", "must be an object"),
            (r#"{"": {"url": "http://h:1"}}"#, "needs a name"),
            (r#"{"a": "http://h:1"}"#, "expected"),
            (r#"{"a": {}}"#, "\"url\" must be"),
            (r#"{"a": {"url": 5}}"#, "\"url\" must be"),
            (r#"{"a": {"url": "http://h:1", "model": "b"}}"#, "unknown key \"model\""),
            (r#"{"a": {"url": "https://h"}}"#, "http://"),
            (r#"{"a": {"url": "h:1"}}"#, "http://"),
            (r#"{"a": {"url": "http://h:1/v1"}}"#, "leave out the path"),
            (r#"{"a": {"url": "http://h:1?x=1"}}"#, "leave out the path"),
            (r#"{"a": {"url": "http://u:p@h:1"}}"#, "user name"),
            (r#"{"a": {"url": "http://h:99999"}}"#, "port"),
            (r#"{"a": {"url": "http://h:0"}}"#, "port"),
            (r#"{"a": {"url": "http://h:1", "api_key": ""}}"#, "api_key"),
            (r#"{"a": {"url": "http://h:1", "api_key": "a\nb"}}"#, "api_key"),
        ] {
            let e = from(given).unwrap_err();
            assert!(e.contains(why), "{given}: {e}");
        }
        let two = || from(r#"{"a": {"url": "http://h:1"}}"#).unwrap().into_iter().chain(from(r#"{"a": {"url": "http://h:2"}}"#).unwrap()).collect::<Vec<_>>();
        assert!(check_names("own", &two()).unwrap_err().contains("twice"));
        assert!(check_names("a", &two()).unwrap_err().contains("own model"));
        assert!(check_names("own", &two()[..1]).is_ok());
    }

    #[test]
    fn names_matter_once_there_are_others() {
        let s = |t: &str| Some(J::from(t));
        let alone = Models { own: "own".into(), others: vec![] };
        for named in [None, s("x"), s("own"), Some(J::Int(5))] {
            assert!(alone.of(named.as_ref()).unwrap().is_none());
        }
        let m = Models { own: "own".into(), others: from(r#"{"a": {"url": "http://h:1"}}"#).unwrap() };
        assert!(m.of(s("own").as_ref()).unwrap().is_none());
        assert_eq!(m.of(s("a").as_ref()).unwrap().unwrap().model, "a");
        for named in [None, Some(J::Null), s(""), Some(J::Int(5))] {
            assert!(matches!(m.of(named.as_ref()), Err(Error::Param { .. })), "{named:?}");
        }
        let e = m.of(s("A").as_ref()).unwrap_err();
        assert!(matches!(e, Error::NoModel(_)) && e.to_string().contains("\"own\", \"a\""), "{e}");
    }
}
