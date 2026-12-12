"""A request's `priority` (vLLM's, lower first) with --batch: the control lines, giving way and free slots.

The same fake engine and helpers as front/test_parallel.py (FakeEngineCase): a prompt is read at 32 tokens a chunk,
10 ms a chunk, so "long " * 600 (3,000 tokens) takes about a second; a reply is one token a 20 ms window."""
import json
import threading
import time
import unittest
import urllib.error
import urllib.request
from front import test_parallel as tp


class ParallelServicePriority(tp.FakeEngineCase):

    def pchat(self, text, priority=None, max_tokens=64):
        body = {"messages": [{"role": "user", "content": text}], "max_tokens": max_tokens, "reasoning_effort": "none"}
        if priority is not None:
            body["priority"] = priority
        req = urllib.request.Request(self.base + "/v1/chat/completions", data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=60) as r:
            return json.loads(r.read().decode())

    def staggered(self, reqs, max_tokens=64):
        """[(delay since the first, text, priority)] sent from their own threads -> {text: (reply, finished at)}"""
        res, errors, threads = {}, [], []
        t0 = time.time()

        def go(text, prio):
            try:
                r = self.pchat(text, prio, max_tokens)
                res[text] = (r["choices"][0]["message"]["content"], time.time() - t0)
            except Exception as e:      # noqa: BLE001 - reported below
                errors.append((text[:8], repr(e)))
        for delay, text, prio in reqs:
            time.sleep(max(0.0, t0 + delay - time.time()))
            th = threading.Thread(target=go, args=(text, prio))
            th.start()
            threads.append(th)
        for th in threads:
            th.join(45)
        self.assertFalse(any(th.is_alive() for th in threads), "a request never finished")
        self.assertEqual(errors, [])
        return res

    def yields(self):
        return [x for x in self.log.read_text().splitlines() if x.startswith("YIELD ")]

    def test_a_read_gives_way_to_a_lower_priority_of_the_same_length(self):
        """No shorter-prompt reason (#656): the read gives way only because the waiting request has a lower
        priority; that one is answered first, the first one goes on and is answered too."""
        self.start(2)
        low, high = "long " * 600, "lung " * 600
        res = self.staggered([(0.0, low, None), (0.15, high, -10)])
        self.assertEqual(res[low][0], "ok, done.")
        self.assertEqual(res[high][0], "ok, done.")
        self.assertLess(res[high][1], res[low][1], res)
        self.assertTrue(self.yields(), self.log.read_text())
        self.assertFalse(any(self.engine.slot_busy))
        self.assertEqual(self.engine.slot_waiters, [])

    def test_giving_way_to_a_lower_priority_is_not_bounded_by_yields_max(self):
        """YIELDS_MAX bounds how often a read gives way to shorter prompts; to a lower priority it always does."""
        self.start(2)
        self.engine.YIELDS_MAX = 0
        low, high = "long " * 600, "lung " * 600
        res = self.staggered([(0.0, low, 5), (0.15, high, 0)])
        self.assertLess(res[high][1], res[low][1], res)
        self.assertTrue(self.yields(), self.log.read_text())

    def test_a_read_does_not_give_way_to_a_shorter_one_with_a_higher_priority(self):
        """#656's shorter-prompt rule only for priorities no higher than the read's own: the important long read
        is not held up by a short request that matters less."""
        self.start(2)
        high, low = "long " * 600, "short"
        res = self.staggered([(0.0, high, -10), (0.15, low, None)])
        self.assertEqual(res[high][0], "ok, done.")
        self.assertEqual(res[low][0], "ok, done.")
        self.assertEqual(self.yields(), [])

    def test_equal_priorities_give_way_to_a_shorter_prompt_as_before(self):
        self.start(2)
        a, b = "long " * 600, "short"
        res = self.staggered([(0.0, a, 3), (0.15, b, 3)])
        self.assertLess(res[b][1], res[a][1] - 0.5, res)
        self.assertTrue(self.yields(), self.log.read_text())

    def test_the_control_lines_go_to_the_lower_priority_first(self):
        """Two requests wait for the lines while a long read holds them (an important one: neither is worth giving
        way to); the one that came later with the lower priority reads first."""
        self.start(3)
        first, late_low, later_high = "long " * 600, "mid " * 300, "mud " * 300
        res = self.staggered([(0.0, first, -100), (0.1, late_low, 5), (0.3, later_high, -5)])
        self.assertEqual(sorted(r[0] for r in res.values()), ["ok, done."] * 3)
        self.assertLess(res[later_high][1], res[late_low][1], res)
        self.assertEqual(self.yields(), [])

    def test_a_free_slot_goes_to_the_lower_priority_first(self):
        """Every slot decodes; two requests wait for a free one.  The first slot to free goes to the request with
        the lower priority, although it came later; the other waits for the next one."""
        self.start(2)
        short_reply, long_reply = "LONGREPLY a", "TAG=b"     # ~1 s and ~3 s of decoding
        low, high = "short low", "short high"
        res = self.staggered([(0.0, short_reply, None), (0.05, long_reply, None), (0.4, low, 5), (0.6, high, -5)],
                            max_tokens=200)
        self.assertLess(res[high][1], res[low][1], res)    # the slot high frees goes to low next
        self.assertEqual(res[low][0], "ok, done.")
        self.assertEqual(self.engine.slot_waiters, [])
        self.assertEqual(self.engine.admitting, 0)

    def test_a_bad_priority_is_a_400(self):
        self.start(2)
        for bad in ["high", "1.5", 1.5, True, 2 ** 40, [1]]:
            with self.assertRaises(urllib.error.HTTPError) as cm:
                self.pchat("hi", bad)
            self.assertEqual(cm.exception.code, 400, bad)
            self.assertIn("priority", cm.exception.read().decode(), bad)
        for good in [-10, 0, 7, 2 ** 31 - 1, -2 ** 31, "5", -3.0]:
            self.assertEqual(self.pchat("hi", good)["choices"][0]["message"]["content"], "ok, done.", good)


if __name__ == "__main__":
    unittest.main()
