//! The pack's own chat_template.jinja, run by minijinja with the settings transformers gives Jinja.
use crate::json;
use crate::value::{J, jinja_trim};
use minijinja::syntax::SyntaxConfig;
use minijinja::value::ValueKind;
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
            Ok(json::dumps(&plain(&v)?))
        });
        env.add_filter("trim", |v: Value| match v.as_str() {
            Some(s) => Value::from(jinja_trim(s)),
            None => Value::from(jinja_trim(&v.to_string())),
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

/// A template's value as the JSON it stands for. What JSON has no word for must not reach the prompt as a null.
fn plain(v: &Value) -> Result<J, Error> {
    let bad = |m: String| Error::new(ErrorKind::InvalidOperation, m);
    Ok(match v.kind() {
        ValueKind::None => J::Null,
        ValueKind::Bool => J::Bool(v.is_true()),
        ValueKind::Number if v.is_integer() => J::Int(i128::try_from(v.clone())?),
        ValueKind::Number => match f64::try_from(v.clone())? {
            f if f.is_finite() => J::Float(f),
            f => return Err(bad(format!("tojson of the number {f}"))),
        },
        ValueKind::String => J::Str(v.as_str().ok_or_else(|| bad("tojson of a string that is not text".into()))?.to_owned()),
        ValueKind::Seq | ValueKind::Iterable => J::List(v.try_iter()?.map(|x| plain(&x)).collect::<Result<_, _>>()?),
        ValueKind::Map => {
            let entry = |k: Value| Ok((k.as_str().ok_or_else(|| bad("tojson of an object with a key that is not a string".into()))?.to_owned(), plain(&v.get_item(&k)?)?));
            J::Map(v.try_iter()?.map(entry).collect::<Result<_, Error>>()?)
        }
        k => return Err(bad(format!("tojson of a value that is {k}"))),
    })
}

fn empty_reply(m: &J) -> bool {
    let is = |p: &J, kinds: &[&str]| p.get("type").and_then(J::str).is_some_and(|t| kinds.contains(&t));
    let blank = match m.get("content") {
        None | Some(J::Null) => true,
        Some(J::Str(s)) => jinja_trim(s).is_empty(),
        Some(J::List(parts)) => {
            !parts.iter().any(|p| is(p, &["image_url", "input_image", "image"]))
                && parts.iter().filter(|p| is(p, &["text", "input_text"]) || matches!(p.get("type"), None | Some(J::Null))).all(|p| p.get("text").and_then(J::str).is_none_or(|t| jinja_trim(t).is_empty()))
        }
        _ => false,
    };
    let more = ["tool_calls", "reasoning_content"].iter().any(|k| m.get(k).is_some_and(J::truthy));
    m.get("role").and_then(J::str) == Some("assistant") && blank && !more
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tojson_writes_the_trained_json_and_no_null_for_what_is_missing() {
        let show = |expr: &str| {
            let t = Template::new(&format!("{{{{ {expr} }}}}")).unwrap();
            t.render(vec![crate::json::loads(r#"{"role": "user", "content": {"z": [1, 2.0, null, "é"], "a": 1e-7}}"#).unwrap()], J::Null, vec![], true)
        };
        assert_eq!(show("messages[0].content | tojson").unwrap(), r#"{"z": [1, 2.0, null, "é"], "a": 1e-07}"#);
        for bad in ["nope", "{'a': nope}", "[messages[0].nope]", "{1: 2}", "1e308 * 10", "[[{'a': [nope]}]]", "messages[0].items"] {
            assert!(show(&format!("({bad}) | tojson")).is_err(), "{bad}: {:?}", show(&format!("({bad}) | tojson")));
        }
    }
}
