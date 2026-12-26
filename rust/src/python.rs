//! The front end's prompt path as a Python module: the literal tags, the chat template, the tokenizer and the ids'
//! text for the engine.  Same ids as Service.encode_prompt (check.py); the work runs without Python's global lock.
use crate::value::J;
use crate::{json, literals, template, tokenizer};
use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyBool, PyBytes, PyDict, PyFloat, PyInt, PyList, PyString};
use std::path::PathBuf;
use std::time::Instant;

/// What a request spent, in ms: reading the Python objects, the tags, the template, the tags again, the tokenizer.
type Times = (f64, f64, f64, f64, f64);

#[pyclass(frozen)]
struct PromptPath {
    tok: tokenizer::Tokenizer,
    template: template::Template,
    literals: literals::Literals,
    kept: tokenizer::Kept,
    keep_empty: bool,
}

fn from_py(o: &Bound<'_, PyAny>) -> PyResult<J> {
    if o.is_none() {
        return Ok(J::Null);
    }
    if let Ok(s) = o.cast::<PyString>() {
        return Ok(J::Str(s.to_str()?.to_owned()));
    }
    if let Ok(d) = o.cast::<PyDict>() {
        let mut out = Vec::with_capacity(d.len());
        for (k, v) in d.iter() {
            let k = k.cast::<PyString>().map_err(|_| PyTypeError::new_err("an object's key is not a string"))?;
            out.push((k.to_str()?.to_owned(), from_py(&v)?));
        }
        return Ok(J::Map(out));
    }
    if let Ok(l) = o.cast::<PyList>() {
        return l.iter().map(|x| from_py(&x)).collect::<PyResult<_>>().map(J::List);
    }
    if let Ok(b) = o.cast::<PyBool>() {
        return Ok(J::Bool(b.is_true()));
    }
    if o.cast::<PyInt>().is_ok() {
        return o.extract::<i128>().map(J::Int).map_err(|_| PyValueError::new_err("an integer is wider than 128 bits"));
    }
    if let Ok(f) = o.cast::<PyFloat>() {
        return Ok(J::Float(f.value()));
    }
    Err(PyTypeError::new_err(format!("{} is not a JSON value", o.get_type().name()?)))
}

struct Request {
    messages: Vec<J>,
    tools: J,
    kwargs: Vec<(String, J)>,
}

fn read(messages: &Bound<'_, PyList>, tools: &Bound<'_, PyAny>, kwargs: &Bound<'_, PyDict>) -> PyResult<Request> {
    let J::List(messages) = from_py(messages)? else { unreachable!("a list reads as a list") };
    let J::Map(kwargs) = from_py(kwargs)? else { unreachable!("a dict reads as a map") };
    Ok(Request { messages, tools: from_py(tools)?, kwargs })
}

fn ms(t: &mut Instant) -> f64 {
    let d = t.elapsed().as_secs_f64() * 1e3;
    *t = Instant::now();
    d
}

impl PromptPath {
    fn prompt(&self, r: Request, times: &mut Times) -> Result<(String, Vec<(usize, usize)>), String> {
        let mut t = Instant::now();
        let Request { mut messages, mut tools, kwargs } = r;
        let changed = self.literals.mark(&mut messages, &mut tools);
        times.1 = ms(&mut t);
        let prompt = self.template.render(messages, tools, kwargs, self.keep_empty)?;
        times.2 = ms(&mut t);
        let out = if changed { self.literals.restore(&prompt) } else { (prompt, vec![]) };
        times.3 = ms(&mut t);
        Ok(out)
    }

    fn ids(&self, py: Python<'_>, r: Request, store: bool, times: &mut Times) -> PyResult<Vec<u32>> {
        py.detach(|| {
            let (text, plain) = self.prompt(r, times)?;
            let mut t = Instant::now();
            let ids = self.kept.encode(&self.tok, text, plain, store);
            times.4 = ms(&mut t);
            Ok(ids)
        })
        .map_err(|e: String| PyValueError::new_err(e))
    }
}

#[pymethods]
impl PromptPath {
    /// `pack`: a tokenizer pack's folder (data/tokenizer*).  `tool_response_wrap`: the template profile's.
    #[new]
    fn new(pack: PathBuf, tool_response_wrap: bool) -> PyResult<Self> {
        let load = || -> Result<Self, String> {
            let tok = tokenizer::Tokenizer::load(&pack)?;
            let source = std::fs::read_to_string(pack.join("chat_template.jinja")).map_err(|e| format!("chat_template.jinja: {e}"))?;
            Ok(PromptPath {
                literals: literals::Literals::new(&tok.controls, tool_response_wrap)?,
                template: template::Template::new(&source)?,
                tok,
                kept: Default::default(),
                keep_empty: std::env::var("STRATA_KEEP_EMPTY_TURNS").is_ok_and(|v| v == "1"),
            })
        };
        load().map_err(PyValueError::new_err)
    }

    /// The prompt's ids, and the time each step took.  `tools` and `kwargs` as the template takes them.
    #[pyo3(signature = (messages, tools, kwargs, store = true))]
    fn encode_prompt<'py>(&self, py: Python<'py>, messages: &Bound<'py, PyList>, tools: &Bound<'py, PyAny>, kwargs: &Bound<'py, PyDict>, store: bool) -> PyResult<(Bound<'py, PyList>, Times)> {
        let (mut t, mut times) = (Instant::now(), Times::default());
        let r = read(messages, tools, kwargs)?;
        times.0 = ms(&mut t);
        let ids = self.ids(py, r, store, &mut times)?;
        Ok((PyList::new(py, ids)?, times))
    }

    /// The same as the engine's request line spells it: how many ids, and `1,2,3`.
    #[pyo3(signature = (messages, tools, kwargs, store = true))]
    fn encode_line<'py>(&self, py: Python<'py>, messages: &Bound<'py, PyList>, tools: &Bound<'py, PyAny>, kwargs: &Bound<'py, PyDict>, store: bool) -> PyResult<(usize, Bound<'py, PyBytes>)> {
        let r = read(messages, tools, kwargs)?;
        let ids = self.ids(py, r, store, &mut Times::default())?;
        let line = py.detach(|| {
            let mut out = Vec::with_capacity(ids.len() * 7);
            for (i, id) in ids.iter().enumerate() {
                if i > 0 {
                    out.push(b',');
                }
                let (mut b, mut at, mut x) = ([0u8; 10], 10, *id);
                loop {
                    at -= 1;
                    b[at] = b'0' + (x % 10) as u8;
                    x /= 10;
                    if x == 0 {
                        break;
                    }
                }
                out.extend_from_slice(&b[at..]);
            }
            out
        });
        Ok((ids.len(), PyBytes::new(py, &line)))
    }

    /// The rendered prompt before it is tokenized (check.py).
    fn render(&self, py: Python<'_>, messages: &Bound<'_, PyList>, tools: &Bound<'_, PyAny>, kwargs: &Bound<'_, PyDict>) -> PyResult<String> {
        let r = read(messages, tools, kwargs)?;
        py.detach(|| self.prompt(r, &mut Times::default())).map(|p| p.0).map_err(PyValueError::new_err)
    }

    /// Text alone, special tokens parsed, nothing kept (check.py).
    fn encode_text(&self, text: &str) -> Vec<u32> {
        let mut ids = vec![];
        self.tok.encode(text, &[], &mut ids, &mut vec![]);
        ids
    }

    /// A character's class bits: 1 letter, 2 number, 4 mark, 8 white space, 16 Lu/Lt, 32 Ll, 64 Lm/Lo/mark (check.py).
    fn classes<'py>(&self, py: Python<'py>) -> Bound<'py, PyBytes> {
        PyBytes::new(py, &(0..0x110000).map(|c| self.tok.class(c)).collect::<Vec<_>>())
    }

    fn forget_all(&self) {
        self.kept.clear();
    }

    #[getter]
    fn n_vocab(&self) -> usize {
        self.tok.n_vocab
    }
}

/// json.dumps(json.loads(s)), plain and with indent=2 (check_json.py).
#[pyfunction]
fn json_round(s: &str) -> PyResult<(String, String)> {
    let v = json::loads(s).map_err(PyValueError::new_err)?;
    Ok((json::dumps(&v), json::dumps_indent(&v, 2)))
}

#[pymodule]
fn sfnx_front(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(json_round, m)?)?;
    m.add_class::<PromptPath>()
}
