//! The server's tokenizer for tools/tokenizer_check.py: a JSON [text, control tokens parsed] a line on stdin, the ids as
//! a JSON list a line on stdout. The other special tokens (<think>) are parsed either way, as llama.cpp does.
//!   tokenize PACK_DIR
use sfnx_front::tokenizer::Tokenizer;
use std::io::BufRead;
use std::path::PathBuf;

fn main() {
    let dir = PathBuf::from(std::env::args_os().nth(1).expect("tokenize PACK_DIR"));
    let tok = Tokenizer::load(&dir).unwrap_or_else(|e| panic!("{}: {e}", dir.display()));
    for line in std::io::stdin().lock().lines() {
        let (text, special): (String, bool) = serde_json::from_str(&line.unwrap()).unwrap();
        let mut plain: Vec<_> = if special { vec![] } else { tok.controls.iter().flat_map(|c| text.match_indices(c.as_str())).map(|(i, c)| (i, i + c.len())).collect() };
        plain.sort_unstable();
        let mut ids = vec![];
        tok.encode(&text, &plain, &mut ids, &mut vec![]);
        println!("{ids:?}");
    }
}
