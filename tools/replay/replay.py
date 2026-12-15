#!/usr/bin/env python3 -I
"""Replay redacted agent cases against `zn serve` (OpenAI /v1/chat/completions).

Stdlib only. Streams SSE, measures TTFT, and assembles content + tool_calls
by index. Reports per case: finish_reason, tool calls (name known? args valid
JSON object?), TTFT from the first chunk, server timings when present
(prompt_n/prompt_ms, predicted_n/predicted_ms -> prefill/decode tok/s),
usage token counts, total wall time, and speculative acceptance when the
server reports it (draft_* / accept* timing fields; null when absent).

Usage: python3 -I tools/replay/replay.py --url http://127.0.0.1:8080 \
  --cases cases.jsonl --limit 20 --out report.json [--max-tokens 512]
Cases are JSONL: {"id","messages","tools","meta"?} (see README.md).
"""
import argparse, json, sys, time, urllib.request

def parse_sse(lines):
    """Yield (arrival_s_offset, event_dict) for each JSON data: line."""
    for t, line in lines:
        s = line.strip()
        if not s.startswith("data:"):
            continue
        payload = s[5:].strip()
        if payload == "[DONE]":
            continue
        try:
            yield t, json.loads(payload)
        except ValueError:
            continue

def new_call():
    return {"name": "", "arguments": "", "id": None}

def _has_output(delta):
    if not isinstance(delta, dict):
        return False
    return bool(delta.get("content") or delta.get("tool_calls")
                or delta.get("reasoning_content") or delta.get("reasoning"))

def merge_choice(state, choice):
    if not choice:
        return
    if choice.get("finish_reason"):
        state["finish_reason"] = choice["finish_reason"]
    msg = choice.get("message") or choice.get("delta") or {}
    if isinstance(msg.get("content"), str):
        state["content"] += msg["content"]
    for field in ("reasoning_content", "reasoning"):
        if isinstance(msg.get(field), str):
            state[field] += msg[field]
    for tc in msg.get("tool_calls") or []:
        if not isinstance(tc, dict):
            continue
        idx = tc.get("index", 0)
        if not isinstance(idx, int) or isinstance(idx, bool) or idx < 0 or idx >= 10000:
            continue
        while len(state["calls"]) <= idx:
            state["calls"].append(new_call())
        c = state["calls"][idx]
        fn = tc.get("function") or {}
        if isinstance(fn.get("name"), str):
            c["name"] += fn["name"]
        if isinstance(fn.get("arguments"), str):
            c["arguments"] += fn["arguments"]
        if tc.get("id"):
            c["id"] = tc["id"]

SPEC_KEYS = ("draft_accepted", "draft_proposed", "drafted", "proposed",
             "accepted", "accept_rate", "spec_accepted", "spec_proposed")

def spec_of(mapping):
    """Speculative-acceptance figures from a timings/usage dict, else null."""
    if not isinstance(mapping, dict):
        return None
    found = {k: mapping[k] for k in SPEC_KEYS if isinstance(mapping.get(k), (int, float))}
    if not found:
        return None
    acc = found.get("draft_accepted", found.get("spec_accepted", found.get("accepted")))
    prop = found.get("draft_proposed", found.get("spec_proposed",
                               found.get("proposed", found.get("drafted"))))
    if acc is None and prop is None:
        return None
    if isinstance(found.get("accept_rate"), (int, float)):
        found["_rate"] = found["accept_rate"]
    elif acc is not None and prop:
        found["_rate"] = acc / prop
    return found

def summarise(state):
    tools_known = state["tool_names"]
    calls = []
    for c in state["calls"]:
        args_ok = False
        if c["arguments"]:
            try:
                args_ok = isinstance(json.loads(c["arguments"]), dict)
            except ValueError:
                args_ok = False
        calls.append({"name": c["name"],
                      "known_tool": bool(c["name"]) and c["name"] in tools_known,
                      "args_valid_json": args_ok, "args_is_object": args_ok,
                      "id": c["id"]})
    return calls

def run_case(url, case, max_tokens, timeout):
    known = {t["function"]["name"] for t in case.get("tools") or []
             if isinstance(t, dict) and isinstance(t.get("function"), dict)}
    body = {
        "model": "zn",
        "messages": case["messages"],
        "tools": case.get("tools") or [],
        "stream": True,
        "stream_options": {"include_usage": True},
        "max_tokens": max_tokens,
    }
    req = urllib.request.Request(url + "/v1/chat/completions",
                                 data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    state = {"content": "", "reasoning_content": "", "reasoning": "",
             "calls": [], "finish_reason": None, "tool_names": known}
    usage, timings = None, None
    t0 = time.monotonic()
    ttft = None
    err = None
    deadline = t0 + timeout
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            def timed_lines():
                for raw in resp:
                    if time.monotonic() > deadline:
                        raise TimeoutError("case deadline")
                    yield time.monotonic() - t0, raw.decode("utf8", "replace")
            for t, ev in parse_sse(timed_lines()):
                if not isinstance(ev, dict):
                    continue
                if time.monotonic() > deadline:
                    raise TimeoutError("case deadline")
                if ttft is None:
                    for ch in ev.get("choices") or []:
                        if _has_output(ch.get("delta") or ch.get("message") or {}):
                            ttft = t
                            break
                if isinstance(ev.get("usage"), dict):
                    usage = ev["usage"]
                if isinstance(ev.get("timings"), dict):
                    timings = ev["timings"]
                spec = spec_of(ev.get("timings")) or spec_of(ev.get("usage"))
                if spec is not None:
                    state["spec"] = spec
                for ch in ev.get("choices") or []:
                    merge_choice(state, ch)
    except Exception as e:  # HTTPError prints no body (may carry secrets)
        err = type(e).__name__
    total = time.monotonic() - t0
    calls = summarise(state)
    # tok/s: prefer server timings, else usage over wall clock
    prefill_tps = decode_tps = None
    pn = (timings or {}).get("prompt_n")
    pms = (timings or {}).get("prompt_ms")
    dn = (timings or {}).get("predicted_n", (usage or {}).get("completion_tokens"))
    dms = (timings or {}).get("predicted_ms")
    cache_n = (timings or {}).get("cache_n")
    if cache_n is None:
        det = (usage or {}).get("prompt_tokens_details")
        cache_n = det.get("cached_tokens") if isinstance(det, dict) else None
    if isinstance(pn, (int, float)) and isinstance(pms, (int, float)) and pms:
        prefill_tps = pn / (pms / 1000.0)
    if dn and dms:
        decode_tps = dn / (dms / 1000.0)
    elif dn and total > 0 and ttft is not None and total > ttft:
        decode_tps = dn / (total - ttft)
    server_ttft_ms = (timings or {}).get("ttft_ms")
    args_complete = all(c["args_valid_json"] for c in calls) if calls else False
    r = {
        "id": case.get("id"),
        "finish_reason": state["finish_reason"],
        "content_chars": len(state["content"]),
        "tool_calls": calls,
        "n_tool_ok": sum(1 for c in calls if c["known_tool"] and c["args_valid_json"]),
        "n_tool_bad": sum(1 for c in calls if not (c["known_tool"] and c["args_valid_json"])),
        "ttft_s": ttft,
        "ttft_ms": server_ttft_ms,
        "args_complete": args_complete,
        "total_s": round(total, 4),
        "prompt_n": pn,
        "cache_n": cache_n,
        "prompt_tokens": (usage or {}).get("prompt_tokens", pn),
        "completion_tokens": (usage or {}).get("completion_tokens", dn),
        "cache_tokens": cache_n,
        "prefill_tok_s": prefill_tps, "decode_tok_s": decode_tps,
        "timings": timings,
        "spec_accept": state.get("spec"),
        "error": err,
    }
    if case.get("meta"):
        r["expected_finish"] = case["meta"].get("expected_finish")
        r["expected_tools"] = case["meta"].get("expected_tools")
    return r

def aggregate(results):
    def avg(key):
        xs = [r[key] for r in results if isinstance(r.get(key), (int, float))]
        return round(sum(xs) / len(xs), 3) if xs else None
    fin = {}
    for r in results:
        fin[str(r["finish_reason"])] = fin.get(str(r["finish_reason"]), 0) + 1
    calls = [c for r in results for c in r["tool_calls"]]
    spec = [r["spec_accept"] for r in results if r.get("spec_accept")]
    rate = None
    if spec and all(isinstance(s.get("_rate"), (int, float)) for s in spec):
        rate = round(sum(s["_rate"] for s in spec) / len(spec), 4)
    return {
        "cases": len(results), "errors": sum(1 for r in results if r["error"]),
        "finish_reasons": fin,
        "tool_calls": len(calls),
        "tool_ok": sum(1 for c in calls if c["known_tool"] and c["args_valid_json"]),
        "tool_bad_name": sum(1 for c in calls if not c["known_tool"]),
        "tool_bad_args": sum(1 for c in calls if c["known_tool"] and not c["args_valid_json"]),
        "ttft_s_avg": avg("ttft_s"), "prefill_tok_s_avg": avg("prefill_tok_s"),
        "decode_tok_s_avg": avg("decode_tok_s"),
        "spec_cases": len(spec), "spec_accept_rate_avg": rate,
    }

def err_result(cid, err):
    return {"id": cid, "finish_reason": None, "content_chars": 0, "tool_calls": [],
            "n_tool_ok": 0, "n_tool_bad": 0, "ttft_s": None, "ttft_ms": None,
            "args_complete": False, "total_s": 0, "prompt_n": None, "cache_n": None,
            "prompt_tokens": None, "completion_tokens": None, "cache_tokens": None,
            "prefill_tok_s": None, "decode_tok_s": None, "timings": None,
            "spec_accept": None, "error": err}

def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--url", default="http://127.0.0.1:8080")
    ap.add_argument("--cases", required=True)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-tokens", type=int, default=512)
    ap.add_argument("--timeout", type=float, default=600.0)
    a = ap.parse_args(argv)
    cases = []
    with open(a.cases, encoding="utf8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                cases.append(json.loads(line))
            except ValueError:
                cases.append({"_load_error": "InvalidCase"})
            if a.limit and len(cases) >= a.limit:
                break
    results = []
    for c in cases:
        if isinstance(c, dict) and c.get("_load_error"):
            results.append(err_result(None, "InvalidCase"))
        elif not isinstance(c, dict) or "messages" not in c:
            results.append(err_result(c.get("id") if isinstance(c, dict) else None,
                                      "InvalidCase"))
        else:
            try:
                results.append(run_case(a.url.rstrip("/"), c, a.max_tokens, a.timeout))
            except Exception as e:
                results.append(err_result(c.get("id"), type(e).__name__))
    report = {"url": a.url, "n_cases": len(cases), "results": results,
              "aggregate": aggregate(results)}
    with open(a.out, "w", encoding="utf8") as f:
        json.dump(report, f, indent=1, sort_keys=True)
    print(json.dumps(report["aggregate"], sort_keys=True))
    return 0

if __name__ == "__main__":
    sys.exit(main())
