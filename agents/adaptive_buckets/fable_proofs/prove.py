#!/usr/bin/env python3
"""Send a proof task to Claude Fable 5.2 and save the answer, the cost and the full conversation.

  python prove.py run tasks/T00_smoke.md            # one task (a new conversation)
  python prove.py run tasks/T01_prop1_review.md --dry-run   # show the request size and the cost bound, send nothing
  python prove.py followup results/T01_prop1_review/20261129-101500 --message "3단계를 더 자세히"
  python prove.py status [--watch 60]               # spend so far and the latest runs
  python prove.py list                              # tasks and their settings

The API key comes from the ANTHROPIC_API_KEY environment variable (the SDK reads it). Nothing here writes the key.
"""
import argparse
import csv
import datetime as dt
import json
import os
import re
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]          # agents/adaptive_buckets/fable_proofs -> repository root
RESULTS = HERE / "results"
LEDGER = HERE / "ledger.csv"

MODEL = "claude-fable-5-2"
# $ per million tokens (Claude API, 2026-11). Cache writes: 1.25x input (5 min), 2x input (1 h).
PRICE = {"input": 8.0, "output": 40.0, "cache_write_5m": 10.0, "cache_write_1h": 16.0, "cache_read": 0.20}
BETAS = ["server-side-fallback-2026-07-01"]      # fallbacks="default": a declined request is re-run on another model
DEFAULT_BUDGET = 90.0                            # $ (my default; the user's credit is $100)
DEFAULT_MAX_TOKENS = {"low": 16000, "medium": 32000, "high": 64000, "xhigh": 128000, "max": 128000}
MAX_CONTINUATIONS = 5                            # pause_turn resumes with code execution

SYSTEM = """당신은 이 연구 프로젝트의 증명 담당자다. 프로젝트는 2인 제로섬 불완전 정보 게임에서 CFR(반사실적 후회 최소화)이 쓰는 정보 추상화를 학습 중에 나누는 방법(ASWISS)을 다룬다. 첨부 문서가 있으면 그것이 기호와 지금까지의 결과다. 문서 없이 묻는 작업도 있다.

# 할 일
작업 설명에 적힌 명제를 증명하거나, 주어진 증명을 검토하거나, 반례를 찾는다.
- 명제가 틀렸으면 그렇다고 분명히 말하고, 가장 작은 반례를 준다.
- 가정을 더하거나 고쳐야 참이 되면, 고친 진술과 고친 이유를 따로 적는다. 원래 명제를 말없이 약하게 바꾸지 않는다.
- 첨부 문서의 증명에서 틀린 곳이나 빈 곳을 찾으면 위치(문서, 절, 번호)와 이유를 적는다.

# 엄밀성
- 주장마다 상태를 붙인다: [증명] 끝까지 증명함, [스케치] 뼈대만, [반례] 반례로 부정함, [미해결] 하지 못함.
- 새로 둔 가정은 모두 "가정"으로 따로 적는다.
- 문헌 결과는 확실한 것만 인용한다. 서지를 기억으로만 적었으면 "[서지 미확인]"을 붙인다. 없는 문헌을 만들지 않는다.
- 작은 예, 부등호의 방향, 상수처럼 계산으로 확인할 수 있는 것은 직접 계산해 확인한다.

# 답의 형식
한국어로 쓴다. 수식은 LaTeX($...$)로 쓰고 첨부 문서의 기호를 따른다. 다음 순서로 쓴다.
1. 결론: 두세 문장.
2. 정확한 진술: 가정을 모두 포함한다.
3. 증명 또는 반례: 단계마다 번호를 붙인다.
4. 빈틈과 확인하지 못한 것.
5. 다음에 해 볼 것(있으면).

# 읽는 사람
읽는 사람은 당신의 생각 과정과 계산을 보지 못한다. 핵심을 앞 몇 문장에 둔다. 짧은 문장, 능동태로 쓰고, 같은 것은 같은 낱말로 부른다. 작업 중에 지어낸 용어를 쓰지 말고, 무엇인지 풀어 쓴다."""

SYSTEM_CODE = "\n\n# 계산 도구\nPython을 돌릴 수 있다. 작은 예, 반례 후보, 수치 확인에 쓴다. 계산 결과를 답에 적을 때는 무엇을 계산했는지 한 줄로 밝힌다."


# ---------------------------------------------------------------- task files

def parse_task(path):
    """Front matter between '---' lines: 'key: value' or 'key:' followed by '  - item' lines. The rest is the task."""
    text = Path(path).read_text(encoding="utf-8")
    m = re.match(r"^---\s*\n(.*?)\n---\s*\n(.*)$", text, re.S)
    meta = {"context": []}
    body = text
    if m:
        key = None
        for line in m.group(1).splitlines():
            s = line.strip()
            if not s or s.startswith("#"):
                continue
            if s.startswith("- "):
                if key is None:
                    raise SystemExit(f"{path}: list item before a key: {line}")
                meta.setdefault(key, [])
                meta[key].append(s[2:].strip())
                continue
            key, _, val = s.partition(":")
            key, val = key.strip(), val.strip()
            meta[key] = [] if val == "" else val
        body = m.group(2)
    meta.setdefault("id", Path(path).stem)
    return meta, body.strip()


def as_bool(v):
    return str(v).strip().lower() in ("1", "true", "yes", "on")


def context_blocks(paths):
    blocks = []
    for rel in paths:
        p = (REPO / rel).resolve()
        if REPO not in p.parents and p != REPO:
            raise SystemExit(f"context file outside the repository: {rel}")
        if not p.is_file():
            raise SystemExit(f"context file not found: {rel}")
        blocks.append({"type": "text", "text": f'<document path="{rel}">\n{p.read_text(encoding="utf-8")}\n</document>'})
    return blocks


# ---------------------------------------------------------------- cost and ledger

def usage_cost(u):
    """Upper bound in $ at Fable 5.2 prices (a fallback model, if one ran, costs the same or less)."""
    cc = u.get("cache_creation") or {}
    w5 = cc.get("ephemeral_5m_input_tokens")
    w1 = cc.get("ephemeral_1h_input_tokens")
    w5, w1 = w5 or 0, w1 or 0
    # With server tools the total can exceed the per-TTL breakdown (seen on T01: 93,735 vs 62,397);
    # charge the rest at the 5-minute rate, the only TTL this runner asks for.
    w5 += max(0, (u.get("cache_creation_input_tokens") or 0) - w5 - w1)
    return ((u.get("input_tokens") or 0) * PRICE["input"] + w5 * PRICE["cache_write_5m"] + w1 * PRICE["cache_write_1h"]
            + (u.get("cache_read_input_tokens") or 0) * PRICE["cache_read"] + (u.get("output_tokens") or 0) * PRICE["output"]) / 1e6


def ledger_total():
    if not LEDGER.exists():
        return 0.0
    with LEDGER.open(encoding="utf-8", newline="") as f:
        return sum(float(r["cost_usd"]) for r in csv.DictReader(f))


def ledger_add(row):
    new = not LEDGER.exists()
    with LEDGER.open("a", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(row))
        if new:
            w.writeheader()
        w.writerow(row)


def estimate_input_tokens(client, params):
    try:
        extra = {"tools": params["tools"]} if params.get("tools") else {}
        r = client.beta.messages.count_tokens(model=params["model"], system=params["system"], messages=params["messages"],
                                              betas=BETAS, **extra)
        return r.input_tokens, "count_tokens"
    except Exception as e:  # no key in a dry run, or the endpoint refused: fall back to a rough count
        nbytes = len(json.dumps([params["system"], params["messages"]], ensure_ascii=False).encode("utf-8"))
        return nbytes // 2, f"rough (bytes/2; count_tokens failed: {type(e).__name__})"


# ---------------------------------------------------------------- one conversation turn

def run_turn(client, params, run_dir, budget, dry_run):
    """Stream one user turn to the end (resuming pause_turn), save everything, return the final stop reason."""
    run_dir.mkdir(parents=True, exist_ok=True)
    with (run_dir / "log.txt").open("a", encoding="utf-8") as log:
        try:
            return _run_turn(client, params, run_dir, budget, dry_run, log)
        except BaseException as e:
            log.write(f"FAILED: {type(e).__name__}: {e}\n")
            st = run_dir / "state.json"
            state = json.loads(st.read_text(encoding="utf-8")) if st.exists() else {}
            state.update(state="failed", error=f"{type(e).__name__}: {e}"[:500])
            st.write_text(json.dumps(state, ensure_ascii=False, indent=1), encoding="utf-8")
            raise


def _run_turn(client, params, run_dir, budget, dry_run, log):

    def say(msg):
        line = f"[{dt.datetime.now().strftime('%H:%M:%S')}] {msg}"
        print(line, flush=True)
        log.write(line + "\n")
        log.flush()

    state = {"state": "running", "started": dt.datetime.now().isoformat(timespec="seconds"), "calls": 0, "cost_usd": 0.0}

    def save_state(**kw):
        state.update(kw)
        (run_dir / "state.json").write_text(json.dumps(state, ensure_ascii=False, indent=1), encoding="utf-8")

    save_state()
    texts, stop = [], None
    for cont in range(MAX_CONTINUATIONS + 1):
        n_in, how = estimate_input_tokens(client, params)
        bound = n_in * PRICE["cache_write_5m"] / 1e6 + params["max_tokens"] * PRICE["output"] / 1e6
        spent = ledger_total()
        say(f"call {cont + 1}: input ~{n_in:,} tokens ({how}), max_tokens {params['max_tokens']:,}, "
            f"cost bound ${bound:.2f}; spent so far ${spent:.2f} of budget ${budget:.2f}")
        if dry_run:
            save_state(state="dry-run", input_tokens=n_in, cost_bound=round(bound, 3))
            return "dry-run"
        if spent + bound > budget:
            say("STOP: this call could pass the budget. Raise --budget or lower max_tokens/effort.")
            save_state(state="stopped-budget")
            return "stopped-budget"

        partial = (run_dir / "answer.partial.md").open("a", encoding="utf-8")
        thinking = (run_dir / "thinking_summary.md").open("a", encoding="utf-8")
        t0 = time.time()
        with client.beta.messages.stream(**params) as stream:
            for ev in stream:
                if ev.type == "content_block_start":
                    kind = ev.content_block.type
                    if kind not in ("text", "thinking"):
                        say(f"block: {kind}")
                    if kind == "thinking":
                        thinking.write("\n\n---\n")
                elif ev.type == "content_block_delta":
                    if ev.delta.type == "thinking_delta":
                        thinking.write(ev.delta.thinking)
                        thinking.flush()
                    elif ev.delta.type == "text_delta":
                        partial.write(ev.delta.text)
                        partial.flush()
            msg = stream.get_final_message()
        partial.close()
        thinking.close()

        content = [b.to_dict() for b in msg.content]
        params["messages"].append({"role": "assistant", "content": content})
        u = msg.usage.to_dict()
        cost = usage_cost(u)
        with (run_dir / "usage.jsonl").open("a", encoding="utf-8") as uf:   # raw usage, to re-check the ledger later
            uf.write(json.dumps(u, ensure_ascii=False) + "\n")
        fallback = any(b.get("type") == "fallback" for b in content) or any(
            (it or {}).get("type") == "fallback_message" for it in (u.get("iterations") or []))
        stop = msg.stop_reason
        texts += [b["text"] for b in content if b.get("type") == "text"]
        ledger_add({"time": dt.datetime.now().isoformat(timespec="seconds"), "run": str(run_dir.relative_to(HERE)),
                    "call": cont + 1, "model": msg.model, "effort": params["output_config"]["effort"],
                    "input": u.get("input_tokens") or 0, "cache_write": u.get("cache_creation_input_tokens") or 0,
                    "cache_read": u.get("cache_read_input_tokens") or 0, "output": u.get("output_tokens") or 0,
                    "stop": stop, "fallback": int(fallback), "seconds": round(time.time() - t0), "cost_usd": f"{cost:.4f}"})
        state["calls"] += 1
        state["cost_usd"] = round(state["cost_usd"] + cost, 4)
        say(f"done: stop={stop}, model={msg.model}, output {u.get('output_tokens'):,} tokens, "
            f"{time.time() - t0:.0f} s, cost ${cost:.2f} (upper bound at Fable prices){' [fallback ran]' if fallback else ''}")
        (run_dir / "messages.json").write_text(json.dumps(params["messages"], ensure_ascii=False, indent=1), encoding="utf-8")
        if stop == "refusal":
            say(f"refusal: {msg.stop_details.to_dict() if msg.stop_details else 'no details'}")
        if stop != "pause_turn":
            break
        say("pause_turn: resuming the server-side tool loop")

    (run_dir / "answer.md").write_text("\n\n".join(texts).strip() + "\n", encoding="utf-8")
    if stop == "max_tokens":
        say("WARNING: the answer hit max_tokens and may be cut off. Re-run with a larger --max-tokens.")
    save_state(state="done", stop=stop, finished=dt.datetime.now().isoformat(timespec="seconds"))
    return stop


def make_client():
    import anthropic
    if not os.environ.get("ANTHROPIC_API_KEY") and not os.environ.get("ANTHROPIC_AUTH_TOKEN"):
        print("note: ANTHROPIC_API_KEY is not set; the SDK will try other credentials", file=sys.stderr)
    return anthropic.Anthropic(max_retries=4, timeout=3600)


# ---------------------------------------------------------------- commands

def cmd_run(a):
    meta, body = parse_task(a.task)
    effort = a.effort or meta.get("effort", "high")
    if effort not in DEFAULT_MAX_TOKENS:
        raise SystemExit(f"effort must be one of {list(DEFAULT_MAX_TOKENS)}")
    max_tokens = int(a.max_tokens or meta.get("max_tokens") or DEFAULT_MAX_TOKENS[effort])
    code = as_bool(meta.get("code_execution", "false")) if a.code is None else a.code
    system = SYSTEM + (SYSTEM_CODE if code else "")
    user = context_blocks(meta.get("context", [])) + [{"type": "text", "text": f"# 작업\n\n{body}"}]
    params = {"model": MODEL, "max_tokens": max_tokens, "system": system,
              "messages": [{"role": "user", "content": user}],
              "thinking": {"type": "adaptive", "display": "summarized"},
              "output_config": {"effort": effort}, "betas": BETAS, "fallbacks": "default",
              "cache_control": {"type": "ephemeral"}}
    if code:
        params["tools"] = [{"type": "code_execution_20260521", "name": "code_execution"}]
    stamp = dt.datetime.now().strftime("%Y%m%d-%H%M%S")
    run_dir = RESULTS / meta["id"] / (stamp + ("-dry" if a.dry_run else ""))
    run_dir.mkdir(parents=True, exist_ok=True)
    request = {k: v for k, v in params.items() if k != "messages"}
    request.update({"task_file": str(Path(a.task).resolve().relative_to(REPO)), "context": meta.get("context", [])})
    (run_dir / "request.json").write_text(json.dumps(request, ensure_ascii=False, indent=1), encoding="utf-8")
    client = make_client()
    stop = run_turn(client, params, run_dir, a.budget, a.dry_run)
    print(f"results: {run_dir}")
    return 0 if stop in ("end_turn", "dry-run") else 1


def cmd_followup(a):
    src = Path(a.run_dir).resolve()
    request = json.loads((src / "request.json").read_text(encoding="utf-8"))
    messages = json.loads((src / "messages.json").read_text(encoding="utf-8"))
    text = a.message if a.message else Path(a.message_file).read_text(encoding="utf-8")
    messages.append({"role": "user", "content": [{"type": "text", "text": text}]})
    params = {k: request[k] for k in ("model", "max_tokens", "system", "thinking", "output_config", "betas",
                                      "fallbacks", "cache_control") if k in request}
    if "tools" in request:
        params["tools"] = request["tools"]   # tools must not change inside a conversation (thinking blocks stay valid)
    params["messages"] = messages
    run_dir = src.parent / (dt.datetime.now().strftime("%Y%m%d-%H%M%S") + "-followup")
    run_dir.mkdir(parents=True, exist_ok=True)
    request["parent_run"] = str(src.relative_to(HERE))
    request["followup_message"] = text
    (run_dir / "request.json").write_text(json.dumps(request, ensure_ascii=False, indent=1), encoding="utf-8")
    stop = run_turn(make_client(), params, run_dir, a.budget, a.dry_run)
    print(f"results: {run_dir}")
    return 0 if stop in ("end_turn", "dry-run") else 1


def cmd_status(a):
    while True:
        print(f"== {dt.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}  spent ${ledger_total():.2f} "
              f"(upper bound at Fable prices; the Console shows the real charge)")
        runs = sorted(RESULTS.glob("*/*/state.json"), key=lambda p: p.stat().st_mtime)[-a.last:]
        for s in runs:
            st = json.loads(s.read_text(encoding="utf-8"))
            d = s.parent
            size = sum((d / f).stat().st_size for f in ("answer.partial.md", "thinking_summary.md") if (d / f).exists())
            print(f"  {d.relative_to(RESULTS)}  {st.get('state')}  stop={st.get('stop', '-')}  calls={st.get('calls')}  "
                  f"${st.get('cost_usd', 0):.2f}  streamed {size / 1024:.0f} KB")
        if not a.watch:
            return 0
        time.sleep(a.watch)


def cmd_list(a):
    for p in sorted((HERE / "tasks").glob("*.md")):
        meta, body = parse_task(p)
        print(f"{p.relative_to(HERE)}  effort={meta.get('effort', 'high')}  code={meta.get('code_execution', 'false')}  "
              f"context={len(meta.get('context', []))} files")
    return 0


def main():
    for f in (sys.stdout, sys.stderr):   # Korean Windows consoles default to cp949
        try:
            f.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("task")
    r.add_argument("--effort", choices=list(DEFAULT_MAX_TOKENS))
    r.add_argument("--max-tokens", type=int)
    r.add_argument("--code", dest="code", action="store_true", default=None, help="allow Python (server-side code execution)")
    r.add_argument("--no-code", dest="code", action="store_false")
    r.add_argument("--budget", type=float, default=DEFAULT_BUDGET)
    r.add_argument("--dry-run", action="store_true")
    f = sub.add_parser("followup")
    f.add_argument("run_dir")
    g = f.add_mutually_exclusive_group(required=True)
    g.add_argument("--message")
    g.add_argument("--message-file")
    f.add_argument("--budget", type=float, default=DEFAULT_BUDGET)
    f.add_argument("--dry-run", action="store_true")
    s = sub.add_parser("status")
    s.add_argument("--watch", type=int, default=0)
    s.add_argument("--last", type=int, default=8)
    sub.add_parser("list")
    a = ap.parse_args()
    return {"run": cmd_run, "followup": cmd_followup, "status": cmd_status, "list": cmd_list}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
