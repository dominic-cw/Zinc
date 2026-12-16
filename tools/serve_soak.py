#!/usr/bin/env python3
"""Serve soak: long coding-agent session against `zn serve` (tiny model).

Two concurrent growing histories (tool-result bulk, periodic compaction-style
rewrites, mid-stream disconnects, short-lived subagents, mixed APIs) while
sampling RSS/fds/threads, /health counters and cache-dir files. Fits a line
over the last half of each metric; a slope > 0 over more than the last sample
is reported as unbounded growth (exit 1 with --check).

Usage: serve_soak.py --zn BIN --model DIR --home DIR [--turns 1000] [--ctx 4096]
       [--seed 1] [--sample-every 25] [--json OUT] [--check]
Opt-in long run: --turns 1000. The Zig test (src/server/soak_test.zig) is the
short (~100 turn) version kept in test ERRORS.
"""
import argparse, json, os, re, signal, socket, subprocess, sys, threading, time, urllib.request

def post(port, path, obj, timeout=120, raw=False, disconnect=False):
    import http.client
    body = json.dumps(obj).encode()
    if disconnect:
        s = socket.create_connection(("127.0.0.1", port), timeout=timeout)
        s.sendall(b"POST " + path.encode() + b" HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: "
                  + str(len(body)).encode() + b"\r\n\r\n" + body)
        s.settimeout(10)
        try: s.recv(2048)
        except OSError: pass
        s.close(); return None
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=timeout)
    c.request("POST", path, body, {"Content-Type": "application/json"})
    r = c.getresponse()
    n = 0
    while True:
        line = r.readline()
        if not line: break
        n += len(line)
    st = r.status; c.close()
    if st >= 400: raise RuntimeError(f"{path} -> {st}")
    return n

def get_health(port):
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=10) as r:
            return json.loads(r.read())
    except Exception: return {}

def proc_metrics(pid):
    m = {}
    try:
        for line in open(f"/proc/{pid}/status").read().splitlines():
            if line.startswith("VmRSS:"): m["rss_bytes"] = int(line.split()[1]) * 1024
            if line.startswith("Threads:"): m["threads"] = int(line.split()[1])
        m["fds"] = len(os.listdir(f"/proc/{pid}/fd"))
    except OSError: pass
    return m

def dir_metrics(home):
    m = {"cache_files": 0, "cache_bytes": 0, "conv_files": 0, "conv_bytes": 0, "convs_bytes": 0, "tmp_files": 0}
    for root, _, files in os.walk(home):
        for f in files:
            p = os.path.join(root, f)
            try: sz = os.path.getsize(p)
            except OSError: continue
            if ".tmp" in f or f.endswith(".new"): m["tmp_files"] += 1
            if f.endswith(".state"): m["cache_files"] += 1; m["cache_bytes"] += sz
            elif f.endswith(".conv"): m["conv_files"] += 1; m["conv_bytes"] += sz
            elif "conversations" in root and f.endswith(".jsonl"): m["convs_bytes"] += sz
    return m

def flatten_health(h):
    out = {}
    def walk(x, pre):
        if isinstance(x, dict):
            for k, v in x.items(): walk(v, f"{pre}.{k}" if pre else k)
        elif isinstance(x, (int, float)) and not isinstance(x, bool): out[pre] = x
    walk(h, ""); return out

def slope(xs, ys):
    n = len(xs)
    if n < 2: return 0.0
    mx, my = sum(xs)/n, sum(ys)/n
    den = sum((x-mx)**2 for x in xs)
    return sum((x-mx)*(y-my) for x, y in zip(xs, ys))/den if den else 0.0

def chat(port, msgs, max_tokens=16, api="chat", disconnect=False):
    if api == "chat":
        return post(port, "/v1/chat/completions", {"stream": True, "temperature": 0, "max_tokens": max_tokens,
            "chat_template_kwargs": {"enable_thinking": False}, "messages": msgs}, disconnect=disconnect)
    if api == "responses":
        return post(port, "/v1/responses", {"stream": True, "max_output_tokens": max_tokens,
            "input": "\n".join(f"{m['role']}: {m['content'][:200] if isinstance(m.get('content'), str) else ''}" for m in msgs),
            "instructions": "Be brief."}, disconnect=disconnect)
    # anthropic messages: system + alternating (tool results flattened to text)
    sys_txt = next((m["content"] for m in msgs if m["role"] == "system" and isinstance(m.get("content"), str)), "")
    am = [{"role": m["role"], "content": [{"type": "text", "text": m["content"][:4000]}]} for m in msgs
          if m["role"] in ("user", "assistant") and isinstance(m.get("content"), str)]
    return post(port, "/v1/messages", {"stream": True, "temperature": 0, "max_tokens": max_tokens, "system": sys_txt,
        "messages": am or [{"role": "user", "content": [{"type": "text", "text": "hi"}]}]}, disconnect=disconnect)

def drain_stream(resp):
    # urllib returns full body for non-disconnect; just count bytes
    return len(resp) if isinstance(resp, (bytes, bytearray)) else len(str(resp or ""))

progress = {"turns": 0}
plock = threading.Lock()

def session_run(idx, port, turns, errors):
    tag = f"s{idx}"
    msgs = [{"role": "system", "content": "You are a coding agent. Use tools. Be brief."}]
    for turn in range(1, turns + 1):
        try:
            big = ""
            if turn % 30 == 0: big = "x" * 30000
            elif turn % 7 == 0: big = "x" * 2000
            if turn % 100 == 0 and len(msgs) > 6:
                msgs = msgs[:2] + [{"role": "user", "content": f"[compacted {turn}: summary of earlier turns]"}] + msgs[-4:]
            msgs.append({"role": "user", "content": f"{tag} turn {turn}: fix src/f{turn}.zig " + big})
            api = "chat"
            if turn % 97 == 0: api = "responses"
            elif turn % 89 == 0: api = "messages"
            disconnect = (turn % 50 == 0)
            if turn % 100 == 0:
                # a >100 KB tool result: past the small ctx it is refused; the
                # client then compacts (history rewrite above) and retries short
                try: chat(port, msgs + [{"role": "user", "content": "z"*120000}], max_tokens=8)
                except RuntimeError: pass
            chat(port, msgs, max_tokens=24 if not disconnect else 60, api=api, disconnect=disconnect)
            if not disconnect:
                msgs.append({"role": "assistant", "content": f"{tag} done {turn} " + ("y"*200 if turn % 5 == 0 else "")})
            if turn % 20 == 0:
                sub = [{"role": "system", "content": "Subagent. Be brief."},
                       {"role": "user", "content": f"sub {tag}-{turn} read src/a.zig"}]
                chat(port, sub, max_tokens=8, api="chat")
                chat(port, sub, max_tokens=8, api="messages" if turn % 40 == 0 else "responses")
        except Exception as e:
            errors.append(f"{tag} turn {turn}: {e!r}")
            # client-side compaction after a refusal: drop bulk too, keep the tail short
            msgs = msgs[:1] + [m for m in msgs[1:] if len(str(m.get("content", ""))) < 500][-4:]
            time.sleep(0.2)
        with plock: progress["turns"] += 1

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--zn", required=True); ap.add_argument("--model", required=True); ap.add_argument("--home", required=True)
    ap.add_argument("--turns", type=int, default=1000); ap.add_argument("--ctx", type=int, default=4096)
    ap.add_argument("--port", type=int, default=18131); ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--sample-every", type=int, default=25); ap.add_argument("--json", default="")
    ap.add_argument("--check", action="store_true"); ap.add_argument("--timeout", type=int, default=1800)
    a = ap.parse_args()
    os.makedirs(a.home, exist_ok=True); os.makedirs(f"{a.home}/.zinc", exist_ok=True)
    env = dict(os.environ); env["HOME"] = a.home; env["CUDA_VISIBLE_DEVICES"] = ""
    env["VK_DRIVER_FILES"] = "/nonexistent"; env["VK_ICD_FILENAMES"] = "/nonexistent"
    env["ZINC_PREFIX_EVERY"] = "256"  # force periodic prefix entries so eviction runs
    log = open(f"{a.home}/serve-soak.log", "wb")
    proc = subprocess.Popen([a.zn, "serve", "--model", a.model, "--port", str(a.port), "--gpu", "off",
        "--threads", "1", "--sessions", "3", "--ctx", str(a.ctx), "--conv-budget", "1", "--conv-idle", "1"],
        env=env, stdout=log, stderr=subprocess.STDOUT, preexec_fn=os.setsid)
    try:
        for _ in range(600):
            if get_health(a.port): break
            if proc.poll() is not None: raise SystemExit(f"serve exited early rc={proc.returncode}; see {a.home}/serve-soak.log")
            time.sleep(0.1)
        else: raise SystemExit("serve did not come up")
        samples = []; errors = []
        progress["turns"] = 0
        threads = [threading.Thread(target=session_run, args=(i, a.port, a.turns, errors), daemon=True) for i in range(2)]
        for t in threads: t.start()
        t0 = time.time(); last_sampled = 0
        samples.append({"turn": 0, "t": 0.0, **proc_metrics(proc.pid), **{f"h.{k}": v for k, v in flatten_health(get_health(a.port)).items()}, **dir_metrics(a.home)})
        while any(t.is_alive() for t in threads):
            if time.time() - t0 > a.timeout: errors.append("timeout"); break
            with plock: done_turns = progress["turns"]
            if done_turns - last_sampled >= a.sample_every:
                last_sampled = done_turns
                samples.append({"turn": done_turns, "t": time.time() - t0, **proc_metrics(proc.pid), **{f"h.{k}": v for k, v in flatten_health(get_health(a.port)).items()}, **dir_metrics(a.home)})
            time.sleep(0.25)
        for t in threads: t.join(timeout=30)
    finally:
        try: os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
        except OSError: proc.kill()
        try: proc.wait(timeout=20)
        except Exception: proc.kill()
        log.close()
    # growth table: last-half slope per sample index (turns unknown exactly; report per sample and per approx turn via tokens)
    keys = sorted({k for s in samples for k in s if k not in ("t", "turn")})
    half = samples[len(samples)//2:] if len(samples) >= 4 else samples
    report = {"turns": a.turns, "samples": samples, "errors": errors[:20], "growth": {}}
    for k in keys:
        pts = [(s["turn"], s[k]) for s in half if k in s]
        if len(pts) < 2: continue
        report["growth"][k] = {"start": samples[0].get(k), "end": samples[-1].get(k), "slope_per_turn_last_half": slope([p[0] for p in pts], [p[1] for p in pts])}
    print(f"turns={a.turns} samples={len(samples)} errors={len(errors)}")
    for k in ("rss_bytes", "fds", "threads", "cache_files", "cache_bytes", "conv_files", "conv_bytes", "convs_bytes", "tmp_files",
              "h.session_bytes", "h.session_evictions", "h.prefix_cache.entries", "h.prefix_cache.bytes", "h.prefix_cache.evictions"):
        g = report["growth"].get(k)
        if g: print(f"{k}: start={g['start']} end={g['end']} slope/turn={g['slope_per_turn_last_half']:.4g}")
    for e in errors[:10]: print(f"ERR {e}")
    if a.json: open(a.json, "w").write(json.dumps(report))
    if a.check:
        bad = []
        for k, g in report["growth"].items():
            s = g["slope_per_turn_last_half"] or 0
            if k in ("fds", "threads", "cache_files", "cache_bytes", "conv_files", "conv_bytes", "convs_bytes", "tmp_files",
                     "h.session_bytes", "h.prefix_cache.entries", "h.prefix_cache.bytes") and s > 0 and (g["end"] or 0) > (g["start"] or 0):
                bad.append((k, s, g["start"], g["end"]))
            if k == "rss_bytes" and s > 200_000: bad.append((k, s, g["start"], g["end"]))  # >200KB/turn steady
        if bad:
            print("UNBOUNDED:", bad); return 1
    return 0

if __name__ == "__main__": sys.exit(main())
