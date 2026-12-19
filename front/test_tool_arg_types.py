import json

from front.frontend import parse_tool_call, typed_value

SCHEMA = {"parameters": {"properties": {"flag": {"type": "boolean"}, "n": {"type": "integer"}, "tags": {"type": "array"},
                                        "opts": {"type": "object"}, "note": {"type": "string"}}}}


def call(params: str):
    return parse_tool_call(f"<function=f>\n{params}</function>", SCHEMA).arguments


def test_python_booleans_become_booleans():
    assert call("<parameter=flag>\nTrue\n</parameter>\n") == {"flag": True}
    assert call("<parameter=flag>\nfalse\n</parameter>\n") == {"flag": False}


def test_python_literals():
    assert call("<parameter=tags>\n['a', 'b']\n</parameter>\n") == {"tags": ["a", "b"]}
    assert call("<parameter=opts>\n{'k': 1, 'on': True}\n</parameter>\n") == {"opts": {"k": 1, "on": True}}
    assert call("<parameter=n>\nNone\n</parameter>\n") == {"n": None}


def test_strings_stay_strings():
    assert call("<parameter=note>\nTrue\n</parameter>\n") == {"note": "True"}
    assert call("<parameter=note>\n[not a list\n</parameter>\n") == {"note": "[not a list"}
    assert typed_value("hello", None) == "hello"


def test_json_unchanged():
    assert call("<parameter=n>\n42\n</parameter>\n") == {"n": 42}
    assert call("<parameter=tags>\n[\"x\"]\n</parameter>\n") == {"tags": ["x"]}


def streamed(params: str):
    """The arguments a streaming client assembles from tool_args pieces (the server's stream_tools path)."""
    from front.frontend import OutputParser
    p = OutputParser(thinking=False, tools=[{"name": "f", **SCHEMA}], stream_tools=True)
    text = f"<tool_call>\n<function=f>\n{params}</function>\n</tool_call>"
    evs = [e for i in range(0, len(text), 7) for e in p.feed(text[i:i + 7])]
    evs += p.finish() if hasattr(p, "finish") else []
    return json.loads("".join(e.text for e in evs if e.kind == "tool_args"))


def test_streamed_python_values_become_typed():
    assert streamed("<parameter=flag>\nTrue\n</parameter>\n<parameter=note>\nFalse\n</parameter>\n") == {"flag": True, "note": "False"}
    assert streamed("<parameter=tags>\n['a', 'b']\n</parameter>\n<parameter=n>\n3\n</parameter>\n") == {"tags": ["a", "b"], "n": 3}
