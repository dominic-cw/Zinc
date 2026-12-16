#!/usr/bin/env bash
# Runs one coding job headless with `pi`, in its own worktree on branch agent/<job>.
#
#   tools/agents/run.sh <lane> [--fg] <job> <brief.md>
#     zinc   Zinc itself: a local `zn serve` (memory-capped, holding the GPU lock for the whole job)
#     ember  Meta Muse Ember 1.1 (free) on OpenRouter, with the key from the owner's pi setup
#
# pi gets a config dir of its own per lane, so ~/.pi is never changed. The agent writes its commit message to
# <logs>/<job>.commit; this script commits the worktree as the owner, signed off, once pi exits, so no model is
# named. Every session, brief and log is kept in $ZINC_TRACES/<lane>/<job>. A hold file stops new jobs.
set -euo pipefail
root=$(git -C "$(dirname "$0")/../.." rev-parse --show-toplevel)
scratch=${ZINC_SCRATCH:-$HOME/data/zinc-scratch}
port=${ZINC_AGENT_PORT:-8090}
zn=${ZN:-$scratch/agent-zn/bin/zn}
pi=$(command -v pi || echo "$HOME/.local/bin/pi")

lane=${1:?lane: zinc or ember}; shift
fg=0
if [ "${1:-}" = "--fg" ]; then fg=1; shift; fi
job=${1:?job name}
brief=${2:?brief file}
logs=$scratch/agent-lanes/$lane
traces=${ZINC_TRACES:-$HOME/data/zinc-traces}/$lane/$job
cfg=$scratch/agent-lanes/pi-$lane
mkdir -p "$logs" "$traces" "$cfg"
[ -r "$brief" ] || { echo "no brief at $brief" >&2; exit 1; }
[ -x "$pi" ] || { echo "pi is not installed" >&2; exit 1; }
[ -e "$scratch/agent-lanes/hold" ] && { echo "hold: $scratch/agent-lanes/hold is there" >&2; exit 1; }
# at most ZINC_LANE_CAP (default 8) ember AGENTS run at once (owner, 2026-12-09); later jobs wait their turn.
# Count running agents (their timeout wrappers), not run.sh shells: counting the shells also counted the
# waiters, so with 8 waiting none could ever start (found by the 2026-12-09 audit).
if [ "$fg" = 1 ] && [ "$lane" = ember ]; then
    while :; do
        n=0
        # pi renames its own process title to "pi", so count the `timeout ... pi --agent-dir pi-ember*`
        # wrapper that runs each agent (one per running job)
        for p in $(pgrep -f -- "pi --print --agent-dir [^ ]*/agent-lanes/pi-ember" || true); do
            c=$(ps -o comm= -p "$p" 2>/dev/null || true)
            if [ "$c" = timeout ]; then n=$((n + 1)); fi
        done
        if [ "$n" -lt "${ZINC_LANE_CAP:-8}" ]; then rm -f "$traces/queued"; break; fi
        echo "$(date +%H:%M) waiting: $n ember agents running (cap ${ZINC_LANE_CAP:-8})" > "$traces/queued"
        sleep $((60 + RANDOM % 60))
    done
fi

case $lane in
zinc)
    [ -x "$zn" ] || { echo "no zn at $zn (zig build --release=fast -Dcpu=native -p $scratch/agent-zn)" >&2; exit 1; }
    model=zinc/qwen4-35b-a3b
    cat >"$cfg/models.json" <<EOF
{"providers":{"zinc":{"baseUrl":"http://127.0.0.1:$port/v1","api":"openai-completions","apiKey":"local",
 "models":[{"id":"qwen4-35b-a3b","name":"Qwen4-35B-A3B (Zinc)","contextWindow":131072,"maxTokens":32768,"reasoning":true}]}}}
EOF
    ;;
ember)
    # Meta's own API first: muse-ember-1.1 is free there until 23:59 PT 15 Dec 2026
    # (dev.meta.ai/docs/pricing-rate-limits). Stop an hour early; only that model id; no web_search tool.
    key_file=$HOME/.config/zinc-lanes/muse.key code=
    if [ -r "$key_file" ] && [ "$(date -u +%s)" -lt "$(date -u -d 2026-12-16T07:00:00Z +%s)" ]; then
        code=$(curl -s -m 30 -o /dev/null -w '%{http_code}' -H "Authorization: Bearer $(cat "$key_file")" \
            -H 'Content-Type: application/json' https://api.meta.ai/v1/chat/completions \
            -d '{"model":"muse-ember-1.1","messages":[{"role":"user","content":"ok"}],"max_tokens":1}')
    fi
    if [ "$code" = 200 ]; then
        cfg=$cfg-meta; mkdir -p "$cfg"; model=meta/muse-ember-1.1
        (umask 077; printf '{"providers":{"meta":{"baseUrl":"https://api.meta.ai/v1","api":"openai-completions","apiKey":"%s",
 "models":[{"id":"muse-ember-1.1","name":"Muse Ember 1.1 (Meta)","contextWindow":1048576,"maxTokens":65536,"reasoning":true,
 "input":["text","image"],"cost":{"input":0,"output":0,"cacheRead":0,"cacheWrite":0}}]}}}\n' "$(cat "$key_file")" >"$cfg/models.json")
        echo "lane: Meta direct (free until 15 Dec)"
    else
        echo "lane: OpenRouter free tier${code:+ (Meta direct answered $code)}"
        model=openrouter/meta/muse-ember-1.1:free
        cat >"$cfg/models.json" <<'EOF'
{"providers":{"openrouter":{"models":[{"id":"meta/muse-ember-1.1:free","name":"Muse Ember 1.1 (free)","contextWindow":1048576,
 "maxTokens":65536,"reasoning":true,"input":["text","image"],"cost":{"input":0,"output":0,"cacheRead":0,"cacheWrite":0},
 "compat":{"thinkingFormat":"openrouter"}}]}}}
EOF
    fi
    ;;
*) echo "unknown lane $lane (zinc or ember)" >&2; exit 1 ;;
esac

wt="$root/.claude/worktrees/$lane-$job"
[ -d "$wt" ] || git -C "$root" worktree add -q -b "agent/$job" "$wt" origin/main
{
    printf 'HEADLESS RUN: you end the moment you end your turn. Never end your turn to wait for anything. Run every build and test in the foreground with a long timeout, and end only with your final report.\n\n'
    printf 'RULES (no guard runs here, so you hold them yourself): read %s/AGENT_RULES.txt first. Never git push, never change git config, never add a Co-Authored-By or any trailer. Change files with your edit and write tools only, never sed -i, heredocs or scripts that rewrite files. Every build and test goes through %s/bin/zbuild, one at a time. Never start zn, a model or other agents. Never read or print anything under ~/.pi, ~/.ssh or any key file. Stay inside this worktree. Do not run git commit: when your work is done, write the commit message (one subject line, then an optional body) to %s; the wrapper commits every change in the worktree with it after you exit. Leave nothing in the worktree you do not want committed. Keep files and comments short.\n\n' "$scratch" "$scratch" "$logs/$job.commit"
    cat "$brief"
} >"$traces/brief.md"
rm -f "$logs/$job.commit"

health() { curl -sf "http://127.0.0.1:$port/health" >/dev/null 2>&1; }
serve() {                                       # zinc lane: the GPU is ours until the job ends
    exec 8>"$scratch/merge.lock"; flock 8
    unit=zinc-model-agent-$job
    systemd-run --user --scope -q --unit="$unit" -p MemoryMax=22G -p MemorySwapMax=0 \
        choom -n 1000 -- "$zn" serve --port "$port" >"$traces/serve.log" 2>&1 &
    for _ in $(seq 180); do health && return 0; sleep 2; done
    echo "zn serve did not come up (see $traces/serve.log)"; systemctl --user stop "$unit" 2>/dev/null; return 1
}
# processes still inside the job's worktree, by exact PID (cwd), never by a name pattern
inwt() {
    r=$(realpath "$wt")                         # -cont jobs reach their worktree through a symlink
    for p in /proc/[0-9]*; do
        p=${p#/proc/}
        case "$(readlink "/proc/$p/cwd" 2>/dev/null)" in "$r" | "$r"/*) echo "$p" ;; esac
    done
}
# processes whose cwd is the job's lane home (rule 23 scratch, e.g. a baseline checkout), by exact PID (12-14:
# rev-h89 was stopped as stalled while its zbuild ran in a baseline tree there)
inhome() {
    h="$scratch/agent-lanes/homes/$job"
    for p in /proc/[0-9]*; do
        p=${p#/proc/}
        case "$(readlink "/proc/$p/cwd" 2>/dev/null)" in "$h" | "$h"/*) echo "$p" ;; esac
    done
}
# a hung command once held a job idle for 4 h (2026-12-09): stop pi when its session has not grown for
# AGENT_STALL seconds and no young zbuild (which waits for a slot, then has its own timeout) is running.
# On a stall, log the last tool name (names only) and the newest zbuild's age, split queue/build via
# zbuild's queue ticket (zbuild itself logs no such split).
stall_watch() {
    hz=$(getconf CLK_TCK 2>/dev/null || echo 100)
    while kill -0 "$1" 2>/dev/null; do
        sleep 60
        line=$(find "$traces" -maxdepth 1 -name '*.jsonl' -printf '%T@\t%p\n' | sort -n | tail -1)
        [ -n "$line" ] || continue
        now=$(date +%s)
        [ $(( now - ${line%%.*} )) -gt "${AGENT_STALL:-3000}" ] || continue
        zb_pid= zb_age=                       # newest (youngest) zbuild under the worktree
        for p in $(inwt) $(inhome); do   # a zbuild in the lane home counts too (rule 23 scratch trees)
            iszb=0; [ "$(cat "/proc/$p/comm" 2>/dev/null)" = zbuild ] && iszb=1
            # subshell+||true: a pid that exits mid-scan must not kill the watchdog (set -e, bg subshell)
            [ "$({ while IFS= read -r -d '' a; do case "$a" in */zbuild | zbuild) echo 1; break ;; esac; done 2>/dev/null <"/proc/$p/cmdline"; } 2>/dev/null || true)" = 1 ] && iszb=1
            [ "$iszb" = 1 ] || continue
            st=$(awk '{print $22}' "/proc/$p/stat" 2>/dev/null) || continue
            age=$(( $(awk '{print int($1)}' /proc/uptime) - st / hz ))
            # a zbuild waiting for the GPU lock (its `flock` child) is waiting its turn, not stuck: an overnight
            # model run holds the GPU for hours (12-14), so count it as fresh
            # age from the youngest child: a zbuild that waited long for the GPU or a slot is old by the time its
            # build starts, and the build itself has zbuild's own timeout (12-15: vram-ledger stopped a minute
            # into a build after a 59 min GPU wait); a child `flock` is still waiting its turn: fresh
            for c in $(cat "/proc/$p/task/$p/children" 2>/dev/null); do
                [ "$(cat "/proc/$c/comm" 2>/dev/null)" = flock ] && { age=0; break; }
                cst=$(awk '{print $22}' "/proc/$c/stat" 2>/dev/null) || continue
                cage=$(( $(awk '{print int($1)}' /proc/uptime) - cst / hz ))
                [ "$cage" -lt "$age" ] && age=$cage
            done
            { [ -z "$zb_age" ] || [ "$age" -lt "$zb_age" ]; } && { zb_age=$age; zb_pid=$p; }
        done
        [ -n "$zb_age" ] && [ "$zb_age" -le "${AGENT_STALL:-3000}" ] && continue
        sess=${line#*$'\t'}
        tool=$(tail -n 2000 "$sess" 2>/dev/null | grep -oE '"type":"toolCall","id":"[^"]*","name":"[^"]+"' | tail -1 | sed 's/.*"name":"//;s/"$//' || true)
        [ -n "$tool" ] || tool=$(tail -n 2000 "$sess" 2>/dev/null | tr -d ' \n' | grep -oE '"type":"toolCall","id":"[^"]*","name":"[^"]+"' | tail -1 | sed 's/.*"name":"//;s/"$//' || true)
        [ -n "$tool" ] || tool=$(tail -n 2000 "$sess" 2>/dev/null | grep -oE '"toolName":"[^"]+"' | tail -1 | sed 's/.*"toolName":"//;s/"$//' || true)
        zb=none
        if [ -n "$zb_age" ]; then             # ticket present = still queued, gone = building
            q=
            for t in "$scratch"/locks/queue/*.$zb_pid; do
                [ -e "$t" ] || continue
                e=$(basename "$t" | cut -d. -f2); q=$(( now - ${e:0:10} ))
            done
            if [ -n "$q" ]; then zb="queued ${q}s, building 0s (pid $zb_pid)"; else zb="queued 0s, building ${zb_age}s (pid $zb_pid)"; fi
        fi
        echo "STALLED: no agent activity for $(( ${AGENT_STALL:-3000} / 60 )) min; stopping pi ($1); last tool: ${tool:-unknown}; newest zbuild age: $zb"
        kill -TERM "$1" 2>/dev/null
        return
    done
}
# after pi is gone, nothing of the job may keep running (servers, captures it left behind)
reap() {
    left=$(inwt)
    [ -n "$left" ] || return 0
    for p in $left; do echo "leftover: $p $(tr '\0' ' ' <"/proc/$p/cmdline" 2>/dev/null | cut -c1-100)"; done
    kill -TERM $left 2>/dev/null; sleep 10
    left=$(inwt); [ -n "$left" ] && kill -KILL $left 2>/dev/null
    return 0
}
run() {
    unit=
    if [ "$lane" = zinc ]; then serve || return 1; fi
    key=
    [ "$lane" = ember ] && key=$(jq -r '.openrouter.key' "$HOME/.pi/agent/auth.json")
    start=$(date +%s)
    # env -C, not a subshell, so $! is timeout itself and the stall check can stop it by exact PID
    env -C "$wt" PATH="$scratch/agent-lanes/bin-guard:$PATH" OPENROUTER_API_KEY=$key timeout --kill-after=60 "${AGENT_TIMEOUT:-4h}" "$pi" --print --agent-dir "$cfg" --session-dir "$traces" \
        --model "$model" "$(cat "$traces/brief.md")" &
    jp=$!
    stall_watch "$jp" &
    sw=$!
    wait "$jp" || { rc=$?; echo "pi exited with $rc"; }
    kill "$sw" 2>/dev/null || true
    echo "job time: $(( $(date +%s) - start )) s"
    reap
    # timed out with a dirty tree: keep the evidence next to run.log for a continuation job
    if [ "${rc:-}" = 124 ] && [ -n "$(git -C "$wt" status --porcelain 2>/dev/null)" ]; then
        git -C "$wt" status --porcelain >"$traces/timeout-git-status.txt" 2>/dev/null || true
        git -C "$wt" diff --stat HEAD >"$traces/timeout-git-diffstat.txt" 2>/dev/null || true
        : >"$traces/TIMEOUT_DIRTY"
        echo "timeout: worktree kept for a continuation (TIMEOUT_DIRTY in $traces)"
    fi
    # free-tier quota (1,000 requests a day): say so plainly, so the job can move to another lane
    [ -n "${rc:-}" ] && tail -n 40 "$traces/run.log" 2>/dev/null | grep -qiE "\b429\b|rate.?limit|too many requests|quota exceeded" && echo "EMBER_QUOTA_HIT"
    [ -n "$unit" ] && systemctl --user stop "$unit" 2>/dev/null || true
    if [ -s "$logs/$job.commit" ] && [ -n "$(git -C "$wt" status --porcelain)" ]; then
        sed -i '1{n;/^[[:space:]]*$/!{x;p;x}}' "$logs/$job.commit"   # a blank line after the subject
        cp "$logs/$job.commit" "$traces/commit.txt"
        # never commit unresolved conflicts (a job once popped another job's stash into its tree)
        if [ -n "$(git -C "$wt" ls-files -u)" ] || git -C "$wt" grep -qE '^(<<<<<<<|>>>>>>>) ' -- . 2>/dev/null; then
            echo "NOT COMMITTED: unresolved merge conflicts in the worktree (see git status)"; exit 0
        fi
        git -C "$wt" add -A
        git -C "$wt" -c user.name=bybrooklyn -c user.email="$(git -C "$root" config user.email)" \
            commit -q -s -F "$logs/$job.commit" && echo "committed: $(git -C "$wt" log --oneline -1)"
    else
        n=$(git -C "$wt" rev-list --count origin/main..HEAD 2>/dev/null || echo 0)
        if [ "${n:-0}" -gt 0 ]; then
            echo "AGENT_COMMITTED: $n commits already on agent/$job"
        else
            echo "nothing committed (no message at $logs/$job.commit, or no change)"
        fi
    fi
    git -C "$wt" diff origin/main...HEAD --stat >"$traces/diffstat.txt" 2>/dev/null || true
    # the build cache is 2-5 GB a job and /home filled twice (12-11, 12-12): drop it once the job is done
    rm -rf "${wt:?}/.zig-cache" "${wt:?}/zig-out"
}
if [ "$fg" = 1 ]; then
    run 2>&1 | tee "$traces/run.log"
else                                            # detached, so it outlives the shell that started it
    setsid nohup "$0" "$lane" --fg "$job" "$brief" >/dev/null 2>&1 </dev/null &
    echo "$traces/run.log"
fi
