"""The scripted replies of fake/engine.py, by name: a request whose prompt holds @@NAME@@ gets that one (the last marker
counts). A reply is a list of segments, one per pass of the request: when the server goes on after its own text (a
wrap-up, a forced call), the next segment follows. STOP is the model's end token. Options: see engine.py."""

STOP = "\0"


def replies(mistral: bool) -> dict:
    def think(t, answer=""):
        return f"[THINK]{t}[/THINK]{answer}" if mistral else f"{t}\n</think>\n\n{answer}"

    def call(name, **args):
        import json
        if mistral:
            return f"[TOOL_CALLS]{name}[ARGS]{json.dumps(args, ensure_ascii=False)}"
        text = "".join(f"<parameter={k}>\n{v if isinstance(v, str) else json.dumps(v, ensure_ascii=False)}\n</parameter>\n" for k, v in args.items())
        return f"<tool_call>\n<function={name}>\n{text}</function>\n</tool_call>"

    ls = call("run_command", command="ls -la")
    opened = "[THINK]" if mistral else ""
    broken = '[TOOL_CALLS]run_command[ARGS]{"command": "ls", }' if mistral else "<tool_call>\n<function=run_command>\n<parameter=command>\nls\n</function>"
    cut = '[TOOL_CALLS]run_command[ARGS]{"command": "ls -' if mistral else "<tool_call>\n<function=run_command>\n<parameter=command>\nls -"
    one = {
        "plain": think("Three colours are asked for.", "Red, yellow and blue."),
        "unicode": think("Émojis: 👩‍👩‍👧 and 日本語.", "Voilà: 👩‍👩‍👧 naïve 日本語 – “quotes” \u200b\u00a0e\u0301 𝔘𝔫𝔦."),
        "call": think("The tool does it.", ls),
        "text-call": think("The tool does it.", "I will look.\n\n" + ls),
        "two-calls": think("Twice.", ls + ("" if mistral else "\n") + call("run_command", command="pwd", timeout=5)),
        "call-text": think("Then more.", ls + "\n\nThat is all."),
        "call-hard": think("Hard arguments.", call("run_command", command="echo \"a\\b\" 'c'\n\techo 日本語 </think> <b>&amp;", timeout=5)),
        "call-types": think("Wrong types.", call("run_command", command=5, timeout="soon", extra={"a": [1, None, True, 1.5]})),
        "call-unknown": think("A tool nobody has.", call("fly_away", where="south")),
        "call-empty": think("No arguments.", call("run_command")),
        "call-broken": think("Broken.", broken + STOP),
        "call-cut": think("Cut.", cut),
        "call-in-thinking": opened + "I just do it. " + ls,
        "call-quoted": think("I could write `" + ls + "` here, but no.", "No call."),
        "no-thinking": "Straight to it.",
        "empty": "",
        "empty-answer": think("Nothing to say."),
        "blank-lines": think("Spaces.", "\n\n  indented\n\n\nend  \n"),
        "count": think("Count.", ", ".join(str(i) for i in range(1, 30))),
        "stop-split": think("The word is seven.", "five six sev en seven eight"),
        "stop-held": think("Nearly.", "five six sev"),
        "json": think("An object.", '{"a": 1, "b": [true, null, "x"]}'),
        "json-fenced": think("Fenced.", 'Here:\n```json\n{"a": 1}\n```\n'),
        "json-bad": think("Bad.", '{"a": 1,'),
        "json-wrong": think("Wrong type.", '{"a": "one"}'),
        "markup": think("Tags: <b> </b> `</think`", "a < b > c </ think> <tool_cal [TOOL_ [/THIN <|im_"),
        "code": think("Code.", "```python\nprint('<tool_call>')\n```\nDone."),
        "long-thinking": think("One two three four five six seven eight nine ten. " * 40, "Done."),
    }
    out = {name: {"segments": [text + STOP]} for name, text in one.items()}
    out |= {
        "budget": {"segments": [opened + "One two three four five six seven eight nine ten. " * 60, "The short answer." + STOP]},
        "unclosed": {"segments": [opened + "I think and then stop." + STOP, "Now the answer." + STOP]},
        "literal-stop": {"segments": [think("Quote it.", "The end token is `" + STOP), "` as you see." + STOP]},
        "literal-stop-thinking": {"segments": [opened + "The end token is `" + STOP, think("`, quoted.", "Yes.").removeprefix("[THINK]") + STOP]},
        # an odd backtick in a call's arguments opens no code span: the stop after the call ends the reply
        "stop-after-call": {"segments": [think("Save it.", "Saving it." + call("run_command", command="a ` b")) + STOP, '"}' + STOP]},
        "stop-after-call-fence": {"segments": [think("Save it.", "Saving it." + call("run_command", command="```json")) + STOP, '"}' + STOP]},
        "forced": {"segments": [think("They force me."), '{"command": "ls"}' + STOP if mistral else
                                "<parameter=command>\nls\n</parameter>\n</function>\n</tool_call>" + STOP]},
        "repeat": {"segments": [think("Loop.", "Go: ") + "la" * 3000]},
        "error": {"segments": ["x"], "err": "GEN: temperature must be at most 5"},
        "die": {"segments": [think("I will crash.", "one two three four five six seven")], "die_after": 9},
        "die-reading": {"segments": ["x"], "read_s": 0.3, "die_reading": True},
        "hang": {"segments": ["x"], "hang": True},
        "slow": {"segments": [think("Slowly.", "word next " * 199 + "word next") + STOP], "token_s": 0.02},
        "slow-read": {"segments": [think("Read.", "It was long.") + STOP], "read_s": 3.0},
        "refused-slot": {"segments": [think("Late.", "I got a slot.") + STOP], "refuse": 2},
    }
    return out
