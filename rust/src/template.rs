//! The pack's own chat_template.jinja, run by minijinja with the settings transformers gives Jinja.
use crate::json;
use crate::value::{J, py_strip};
use minijinja::syntax::SyntaxConfig;
use minijinja::{AutoEscape, Environment, Error, ErrorKind, Value};

pub struct Template {
    env: Environment<'static>,
    source: String,
}

impl Template {
    pub fn new(source: &str) -> Result<Template, String> {
        let given = source.to_owned();
        // transformers' {% generation %} only records spans: the body renders as it is
        let source = source.replace(" generation ", " if true ").replace(" endgeneration ", " endif ");
        let mut env = Environment::new();
        env.set_syntax(SyntaxConfig::builder().trim_blocks(true).lstrip_blocks(true).build().map_err(|e| e.to_string())?);
        env.set_auto_escape_callback(|_| AutoEscape::None);
        env.set_unknown_method_callback(minijinja_contrib::pycompat::unknown_method_callback);
        env.add_function("raise_exception", |m: String| -> Result<Value, Error> { Err(Error::new(ErrorKind::InvalidOperation, m)) });
        env.add_filter("tojson", |v: Value| -> Result<String, Error> {
            let bad = |m: String| Error::new(ErrorKind::InvalidOperation, m);
            if v.is_undefined() {
                return Err(bad("tojson of a value that is not there".into()));
            }
            json::dumps_value(&v).map_err(|e| bad(e.to_string()))
        });
        env.add_filter("trim", |v: Value| match v.as_str() {
            Some(s) => Value::from(py_strip(s)),
            None => Value::from(py_strip(&v.to_string())),
        });
        env.add_template_owned("chat", source).map_err(|e| format!("{e:#}"))?;
        Ok(Template { env, source: given })
    }

    /// The template's text as the pack has it.
    pub fn source(&self) -> &str {
        &self.source
    }

    /// ChatTemplate.render(messages, tools, **kwargs), after dropping the assistant turns that say nothing.
    pub fn render(&self, mut messages: Vec<J>, tools: J, kwargs: Vec<(String, J)>, keep_empty: bool) -> Result<String, String> {
        let n = messages.len();
        let mut i = 0;
        messages.retain(|m| {
            i += 1;
            i == n || keep_empty || !empty_reply(m)
        });
        let mut ctx = vec![
            ("messages".to_owned(), J::List(messages)),
            ("tools".to_owned(), tools),
            ("add_generation_prompt".to_owned(), J::Bool(true)),
        ];
        ctx.extend(kwargs);
        let t = self.env.get_template("chat").map_err(|e| e.to_string())?;
        t.render(J::Map(ctx).into_value()).map_err(|e| e.detail().map_or_else(|| e.to_string(), str::to_owned))
    }
}

fn empty_reply(m: &J) -> bool {
    let is = |p: &J, kinds: &[&str]| p.get("type").and_then(J::str).is_some_and(|t| kinds.contains(&t));
    let blank = match m.get("content") {
        None | Some(J::Null) => true,
        Some(J::Str(s)) => py_strip(s).is_empty(),
        Some(J::List(parts)) => {
            !parts.iter().any(|p| is(p, &["image_url", "input_image", "image"]))
                && parts.iter().filter(|p| is(p, &["text", "input_text"]) || matches!(p.get("type"), None | Some(J::Null))).all(|p| p.get("text").and_then(J::str).is_none_or(|t| py_strip(t).is_empty()))
        }
        _ => false,
    };
    m.get("role").and_then(J::str) == Some("assistant") && blank && !m.get("tool_calls").is_some_and(J::truthy)
}
