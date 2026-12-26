"""The server's JSON against Python's: the same values, spelling and error messages on random and broken texts.

  python rust/check_json.py [texts] [seed]      # with sfnx_front (--features python) importable
"""
import json
import random
import sys

import sfnx_front

PIECES = ['"', "\\", "\\u", "d83d", "\\ude00", "0", "-", "1.5", "e", "E+", "[", "]", "{", "}", ",", ":", " ", "\n", "\t", "\x01",
          "null", "true", "NaN", "Infinity", "-Infinity", "é", "漢", "😀", "\u2028", "a", "01", "1e400", ".", "/", "\x7f"]


def value(r, depth=0):
    k = r.randrange(9 if depth < 5 else 6)
    if k == 0:
        return r.choice([None, True, False])
    if k == 1:
        return r.choice([0, -1, r.randrange(-10**6, 10**6), r.randrange(-10**30, 10**30)])
    if k == 2:
        return r.choice([0.0, -0.0, 1e16, 1e15, 1e-5, 1e-4, 1e22, 5e-324, 1.7976931348623157e308, float("inf"), r.uniform(-1, 1),
                         r.uniform(-1e20, 1e20), 10 ** r.uniform(-300, 300)])
    if k < 6:
        return "".join(chr(r.choice([r.randrange(32), r.randrange(32, 127), r.randrange(0xA0, 0xD800), r.randrange(0x10000, 0x110000)]))
                       for _ in range(r.randrange(12)))
    if k < 8:
        return [value(r, depth + 1) for _ in range(r.randrange(5))]
    return {str(value(r, 9))[:r.randrange(1, 8)]: value(r, depth + 1) for _ in range(r.randrange(30 if r.random() < .1 else 5))}


def main(n, seed):
    r, bad, refused, known = random.Random(seed), 0, 0, 0
    for i in range(n):
        text = json.dumps(value(r), ensure_ascii=r.random() < .5, indent=r.choice([None, None, 1]))
        if i % 2:
            for _ in range(r.randrange(1, 4)):
                at = r.randrange(len(text) + 1)
                text = text[:at] + r.choice(PIECES) + text[at + r.randrange(3):]
        if i % 7 == 0:
            text = '{"k": 1, "z": 2, "k": ' + text + "}"
        try:
            v = json.loads(text)
            want = (json.dumps(v, ensure_ascii=False), json.dumps(v, ensure_ascii=False, indent=2))
        except ValueError as e:
            want = str(e)
        try:
            got = sfnx_front.json_round(text)
        except ValueError as e:
            got = str(e)
        refused += isinstance(want, str)
        if got == want:
            continue
        if isinstance(got, str) and ("surrogate" in got or "128 bits" in got):   # Python fails later, or keeps any width
            known += 1
            continue
        bad += 1
        if bad <= 5:
            print(f"DIFFERS on {text!r}\n  python {want!r}\n  rust   {got!r}")
    print(f"{n} texts, {refused} refused by Python, {known} half surrogates or too-wide numbers refused here, {bad} differ")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main(int(sys.argv[1]) if len(sys.argv) > 1 else 200_000, int(sys.argv[2]) if len(sys.argv) > 2 else 0))
