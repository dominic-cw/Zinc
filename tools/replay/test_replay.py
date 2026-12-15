"""Tests for replay.py parsing on fake SSE responses (run: python3 -I tools/replay/test_replay.py)."""
import json, os, sys, tempfile, threading, time, unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import replay

def sse(obj):
    return "data: " + (obj if isinstance(obj, str) else json.dumps(obj)) + "\n\n"

def chunk(delta=None, finish=None, **kw):
    d = {"choices": [{"delta": delta or {}, "finish_reason": finish}]}
    d.update(kw)
    return d

class Stub(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass
    def _mode(self):
        try:
            n = int(self.headers.get("Content-Length", 0))
            body = json.loads(self.rfile.read(n) or b"{}")
            c = body["messages"][0]["content"]
            return c[5:] if isinstance(c, str) and c.startswith("mode:") else "normal"
        except Exception:
            return "normal"
    def _head(self):
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Connection", "close")
        self.end_headers()
    def do_POST(self):
        try:
            self._serve()
        except (BrokenPipeError, ConnectionResetError):
            pass
    def _serve(self):
        mode = self._mode()
        if mode == "err500":
            body = b"failure SECRETXYZ detail"
            self.send_response(500)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        self._head()
        w = lambda s: (self.wfile.write(s.encode()), self.wfile.flush())
        if mode == "ttft":
            w(sse(chunk({"role": "assistant", "content": ""})))
            time.sleep(0.25)
            w(sse(chunk({"content": "hi"})))
            w(sse(chunk(finish="stop")))
            w(sse({"choices": [], "timings": {"prompt_n": 120, "cache_n": 880,
                "prompt_ms": 100.0, "predicted_n": 4, "predicted_ms": 40.0,
                "ttft_ms": 250.0, "draft_accepted": 4, "draft_proposed": 5}}))
            w(sse({"choices": [], "usage": {"prompt_tokens": 1000, "completion_tokens": 4}}))
        elif mode == "cache0":
            w(sse(chunk({"content": "ok"})))
            w(sse(chunk(finish="stop")))
            w(sse({"choices": [], "timings": {"prompt_n": 0, "cache_n": 500,
                "prompt_ms": 10.0, "predicted_n": 2, "predicted_ms": 20.0}}))
            w(sse({"choices": [], "usage": {"prompt_tokens": 500, "completion_tokens": 2}}))
        elif mode == "hang":
            end = time.monotonic() + 4.0
            while time.monotonic() < end:
                w(": keep-alive\n\n")
                time.sleep(0.05)
        elif mode == "junk":
            w(sse("42"))
            w(sse("[1,2]"))
            w(sse(chunk({"content": "ok"})))
            w(sse(chunk(finish="stop")))
        else:
            w(sse(chunk({"content": "ok"})))
            w(sse(chunk(finish="stop")))
        w(sse("[DONE]"))

def lines(*payloads):
    out = []
    for i, p in enumerate(payloads):
        out.append((i * 0.05, "data: " + (p if isinstance(p, str) else json.dumps(p))))
    return out

class T(unittest.TestCase):
    def test_merge_streamed_tool_call(self):
        st = {"content": "", "reasoning_content": "", "reasoning": "", "calls": [],
              "finish_reason": None, "tool_names": {"read"}}
        chunks = [
            {"choices": [{"delta": {"role": "assistant", "content": ""}, "finish_reason": None}]},
            {"choices": [{"delta": {"tool_calls": [{"index": 0, "id": "c1", "function": {"name": "re", "arguments": ""}}]}, "finish_reason": None}]},
            {"choices": [{"delta": {"tool_calls": [{"index": 0, "function": {"name": "ad", "arguments": "{\"path\":"}}]}, "finish_reason": None}]},
            {"choices": [{"delta": {"tool_calls": [{"index": 0, "function": {"arguments": "\"x\"}"}}]}, "finish_reason": None}]},
            {"choices": [{"delta": {}, "finish_reason": "tool_calls"}]},
            {"choices": [], "usage": {"prompt_tokens": 10, "completion_tokens": 4}},
            {"choices": [], "timings": {"prompt_n": 10, "prompt_ms": 100.0, "predicted_n": 4, "predicted_ms": 40.0, "draft_accepted": 3, "draft_proposed": 4}},
        ]
        got = []
        for _t, ev in replay.parse_sse(lines(*chunks, "[DONE]")):
            got.append(ev)
            for ch in ev.get("choices") or []:
                replay.merge_choice(st, ch)
        calls = replay.summarise(st)
        self.assertEqual(st["finish_reason"], "tool_calls")
        self.assertEqual(calls[0]["name"], "read")
        self.assertTrue(calls[0]["known_tool"] and calls[0]["args_valid_json"])
        self.assertEqual(replay.spec_of(got[-1]["timings"])["_rate"], 0.75)

    def test_bad_name_and_bad_args(self):
        st = {"content": "", "reasoning_content": "", "reasoning": "", "calls": [],
              "finish_reason": None, "tool_names": {"read"}}
        replay.merge_choice(st, {"delta": {"tool_calls": [
            {"index": 0, "function": {"name": "nope", "arguments": "{}"}},
            {"index": 1, "function": {"name": "read", "arguments": "{oops"}},
        ]}, "finish_reason": "tool_calls"})
        calls = replay.summarise(st)
        self.assertFalse(calls[0]["known_tool"])
        self.assertFalse(calls[1]["args_valid_json"])
        agg = replay.aggregate([{"finish_reason": "tool_calls", "tool_calls": calls,
                                 "ttft_s": 0.1, "prefill_tok_s": None, "decode_tok_s": None,
                                 "spec_accept": None, "error": None}])
        self.assertEqual((agg["tool_ok"], agg["tool_bad_name"], agg["tool_bad_args"]), (0, 1, 1))

    def test_parse_sse_skips_done_and_junk(self):
        got = list(replay.parse_sse([(0.0, ": ping"), (0.1, "data: [DONE]"),
                                     (0.2, "data: not-json"), (0.3, 'data: {"a":1}')]))
        self.assertEqual(got, [(0.3, {"a": 1})])
        self.assertIsNone(replay.spec_of({"prompt_n": 3}))
        self.assertEqual(replay.spec_of({"accepted": 1, "proposed": 2})["_rate"], 0.5)

    def test_merge_negative_index_guard(self):
        st = {"content": "", "reasoning_content": "", "reasoning": "", "calls": [],
              "finish_reason": None, "tool_names": {"read"}}
        replay.merge_choice(st, {"delta": {"tool_calls": [
            {"index": -1, "function": {"name": "x", "arguments": "{}"}}]}, "finish_reason": None})
        self.assertEqual(st["calls"], [])

    def test_summarise_empty_args_and_bare_name(self):
        def one(args, name):
            st = {"content": "", "reasoning_content": "", "reasoning": "",
                  "calls": [{"name": name, "arguments": args, "id": None}],
                  "finish_reason": None, "tool_names": {"read"}}
            return replay.summarise(st)[0]
        c = one("", "read")
        self.assertFalse(c["args_valid_json"]); self.assertFalse(c["args_is_object"])
        c = one("{}", "")
        self.assertFalse(c["known_tool"])

    def test_spec_accept_rate_key(self):
        self.assertEqual(replay.spec_of({"accept_rate": 0.9, "draft_accepted": 1})["_rate"], 0.9)
        self.assertEqual(replay.spec_of({"accepted": 1, "proposed": 2, "drafted": 9})["_rate"], 0.5)
        self.assertIsNone(replay.spec_of({"accept_rate": 0.9}))  # rate alone, no counts

class RunCaseT(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.srv = ThreadingHTTPServer(("127.0.0.1", 0), Stub)
        cls.th = threading.Thread(target=cls.srv.serve_forever, daemon=True)
        cls.th.start()
        cls.url = f"http://127.0.0.1:{cls.srv.server_address[1]}"
    @classmethod
    def tearDownClass(cls):
        cls.srv.shutdown(); cls.srv.server_close()
    def run_mode(self, mode, timeout=30.0):
        case = {"id": "c1", "messages": [{"role": "user", "content": "mode:" + mode}], "tools": []}
        return replay.run_case(self.url, case, 16, timeout)
    def test_per_case_tokens_and_ttft(self):
        r = self.run_mode("ttft")
        self.assertIsNone(r["error"])
        self.assertEqual(r["prompt_n"], 120)
        self.assertEqual(r["cache_n"], 880)
        self.assertEqual(r["prompt_tokens"], 1000)
        self.assertEqual(r["ttft_ms"], 250.0)
        self.assertGreaterEqual(r["ttft_s"], 0.25)
        self.assertEqual(r["prefill_tok_s"], 1200.0)
        self.assertEqual(r["spec_accept"]["_rate"], 0.8)
    def test_cache_and_prompt_n_zero_not_falsy(self):
        r = self.run_mode("cache0")
        self.assertEqual(r["prompt_n"], 0)
        self.assertEqual(r["cache_n"], 500)
        self.assertFalse(r["args_complete"])
    def test_timeout_hung_server(self):
        t0 = time.monotonic()
        r = self.run_mode("hang", timeout=0.6)
        dt = time.monotonic() - t0
        self.assertIsNotNone(r["error"])
        self.assertLess(dt, 3.0)
    def test_http_error_body_not_leaked(self):
        r = self.run_mode("err500")
        self.assertIsNotNone(r["error"])
        self.assertNotIn("SECRETXYZ", json.dumps(r))
    def test_non_dict_sse_event_isolated(self):
        r = self.run_mode("junk")
        self.assertIsNone(r["error"])
        self.assertEqual(r["finish_reason"], "stop")
        self.assertEqual(r["content_chars"], 2)
    def test_main_malformed_line_and_error_case(self):
        with tempfile.TemporaryDirectory() as d:
            bad = os.path.join(d, "bad.jsonl"); out = os.path.join(d, "r.json")
            with open(bad, "w") as f:
                f.write("{not json}\n")
                f.write(json.dumps({"id": "x", "messages": [{"role": "user", "content": "mode:err500"}]}) + "\n")
                f.write(json.dumps({"id": "nomsgs"}) + "\n")
            rc = replay.main(["--url", self.url, "--cases", bad, "--out", out])
            self.assertEqual(rc, 0)
            with open(out) as fh:
                rep = json.load(fh)
            self.assertEqual(len(rep["results"]), 3)
            self.assertEqual([r["error"] is not None for r in rep["results"]], [True, True, True])

if __name__ == "__main__":
    unittest.main()
