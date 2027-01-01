# front: sFNX's server and its web app

The page the server shows (Chat, Monitor, About): `web/` is compiled into `bin/sfnx-front`, the server in `src/`, so a
change to either needs a `make`. `web_sampling.test.mjs` runs the page's own functions in node.

The server is sFNX's HTTP side: OpenAI chat completions and responses, Anthropic messages, tools and strict tools, JSON
formats, pictures (through `bin/sfnx-vision`; uploaded once and named by id with `/v1/files`) and the conversation cache's keep points.
Requests that name another server's model are passed on to it (`upstreams` in the config). It turns requests into token ids
for `bin/sfnx` over its line protocol and streams the text back.

```bash
make bin/sfnx-front                                                # needs Rust 1.88 or later
bin/sfnx-front --engine sfnx --config serve/sfnx.json              # what serve/run.sh and sfnx.service run
cargo test --manifest-path front/Cargo.toml -- --include-ignored    # no GPU
python3 front/fake/stress.py /tmp/stress --pack data/tokenizer-nano -- bin/sfnx-front    # against a scripted engine
python3 front/fake/uploads.py /tmp/uploads --pack data/tokenizer-nano -- bin/sfnx-front  # uploaded pictures, the same way
```

The config's keys and the server's `STRATA_*` environment variables are listed in [docs/config.md](../docs/config.md).

## Where it came from

The server is a port of a Python one, which was copied from Strata's `serve/` (github.com/Niko1221/Strata, MIT, `LICENSE`
here) at `f487003a`; the web app is Strata's with sFNX's name, logo and colours.

The data the config names (`data/`): `data/tokenizer` (vocab, merges, token types and the chat template, exported from
the GGUF; `data/tokenizer-35b` and `data/tokenizer-nano` are those models', from `tools/tokenizer_pack.py`),
`data/draft_vocab_en.bin` (the draft layer's vocabulary) and, not in git, `data/mtp-rt` (the draft layer's weights in the
engine's format: Strata's `mtp_rt.py` files, plus `experts-q4_0.bin`, its routed experts as Q4_0 made by
`tools/mtp_experts.py q4_0` from the BF16 checkpoint tensors that Strata's `mtp_fetch.py` saves; the engine reads it by
default, `FNX_MTP_EXPERTS=q2_0` reads Strata's Q2_0 instead).
