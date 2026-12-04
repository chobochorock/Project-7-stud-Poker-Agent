"""Generalisation to information sets left out of learning (mini-stud small; user, 2026-12-04).

A fraction of the information sets is left out of learning: no regrets, averages or samples are taken there (their
bucket's strategy is played), and the exact exploitability of the whole game is measured, with the share that comes
from the held-out information sets (eval.py HOLDOUT). See README_KO.md, section "정보집합 일부를 학습에서 뺀 일반화 실험".

  python agents/adaptive_buckets/aswiss/holdout_pilot.py OUT --start [--seeds 1 2 3 4 5] [--fracs 0 0.1 0.25 0.5]
         [--arms pure_a kmeans_a cfr_ira] [--seconds 900] [--workers 4] [--keep-policies] [--gxx PATH]
         (a later --start without these options continues the saved plan OUT/plan.json; given ones replace it)
  python .../holdout_pilot.py OUT --status [--watch 60]   # every run: waiting / running / complete / failed
  python .../holdout_pilot.py OUT --table                 # summary table OUT/holdout_table.md and figure OUT/holdout.png
  python .../holdout_pilot.py OUT --stop                  # end the scheduler and its runs (--start again resumes)

--start returns at once: a background scheduler (no window, OUT/scheduler.log) runs at most --workers jobs at a time.
A job trains one run for --seconds of CPU, evaluates every row with eval.py (with the run's holdout mask), keeps the
last row's policy files (all of them with --keep-policies) and writes COMPLETE. Starting again skips complete runs;
pp_aswiss runs resume from their checkpoint, CFR+IRA runs (no checkpoint) start over.

Run IDs (folders OUT/runs/<ID>): ho_<arm>_f<percent>_s<seed>, e.g. ho_pure_a_f25_s3.
  pure_a    pure ASWISS, rule (a) labels (pp_aswiss --mode pure --outlier label; external-sampling MCCFR)
  kmeans_a  k-means fixed abstraction on the same learner; per time-step group K = the final bucket count of the same
            seed's pure_a run at 0 % (kmeans.py), so one map per seed for every fraction
  cfr_ira   CFR+IRA B10H90 (compare/refine.cpp --init ira --refine ira --kb 10 --kh 90; full-traversal CFR+)
Holdout masks (OUT/masks/held_f<percent>_s<seed>.bin, one byte per information set): one random permutation per seed,
the first round(f N) information sets held out, so the sets are nested (10 % inside 25 % inside 50 %) and every arm
of a seed holds out the same set.
"""
import argparse, csv, json, os, shutil, statistics, subprocess, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
WIN = os.name == "nt"
ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("out")
# plan options: None = the saved plan's value (OUT/plan.json), else the default below
DEFAULTS = {"seeds": [1, 2, 3, 4, 5], "fracs": [0.0, 0.1, 0.25, 0.5], "arms": ["pure_a", "kmeans_a", "cfr_ira"],
            "seconds": 900.0, "workers": 4, "keep_policies": False}
ap.add_argument("--seeds", nargs="+", type=int)
ap.add_argument("--fracs", nargs="+", type=float)
ap.add_argument("--arms", nargs="+")
ap.add_argument("--seconds", type=float)
ap.add_argument("--workers", type=int)
ap.add_argument("--keep-policies", action="store_true", default=None)
ap.add_argument("--gxx", default="")
ap.add_argument("--watch", type=int, default=0)
mode = ap.add_mutually_exclusive_group(required=True)
for m in ("start", "status", "table", "stop", "serve"):
    mode.add_argument("--" + m, action="store_true")
mode.add_argument("--job", default="")
a = ap.parse_args()

OUT = os.path.abspath(a.out)
TREE, RUNS, MASKS = (os.path.join(OUT, x) for x in ("tree", "runs", "masks"))
EXE_PP = os.path.join(OUT, "pp_aswiss.exe" if WIN else "pp_aswiss")
EXE_RF = os.path.join(OUT, "refine.exe" if WIN else "refine")
PLAN = os.path.join(OUT, "plan.json")
ESD = os.path.join(HERE, "esd_table.csv")
ARMS = ("pure_a", "kmeans_a", "cfr_ira")
BG = ({"creationflags": subprocess.CREATE_NO_WINDOW | subprocess.CREATE_NEW_PROCESS_GROUP} if WIN
      else {"start_new_session": True})


def pct(f): return int(round(f * 100))
def run_id(arm, f, s): return f"ho_{arm}_f{pct(f)}_s{s}"
def mask_path(f, s): return os.path.join(MASKS, f"held_f{pct(f)}_s{s}.bin")


def parse_id(i):
    body, s = i.rsplit("_s", 1)
    body, f = body.rsplit("_f", 1)
    return body[len("ho_"):], int(f) / 100.0, int(s)


def alive(pid):
    if WIN:
        import ctypes
        h = ctypes.windll.kernel32.OpenProcess(0x1000, False, pid)
        if not h: return False
        code = ctypes.c_ulong()
        ctypes.windll.kernel32.GetExitCodeProcess(h, ctypes.byref(code))
        ctypes.windll.kernel32.CloseHandle(h)
        return code.value == 259  # STILL_ACTIVE
    try:
        os.kill(pid, 0); return True
    except OSError:
        return False


def read_pid(path):
    try: return int(open(path).read().strip())
    except (OSError, ValueError): return None


def find_gxx():
    if a.gxx: return a.gxx
    p = shutil.which("g++")
    if p: return p
    for c in (r"C:\ProgramData\mingw64\mingw64\bin\g++.exe", r"C:\msys64\ucrt64\bin\g++.exe", r"C:\msys64\mingw64\bin\g++.exe",
              r"C:\mingw64\bin\g++.exe"):
        if os.path.exists(c): return c
    sys.exit("g++ not found: pass --gxx PATH_TO_G++")


def build(src, exe):
    if os.path.exists(exe) and os.path.getmtime(exe) >= os.path.getmtime(src): return
    gxx = find_gxx()
    print(f"building {exe} with {gxx}", flush=True)
    env = dict(os.environ); env["PATH"] = os.path.dirname(gxx) + os.pathsep + env.get("PATH", "")
    subprocess.run([gxx, "-O3", "-std=c++17", "-pthread"] + (["-static"] if WIN else []) + [src, "-o", exe], check=True, env=env)


def prepare(plan):
    import numpy as np
    os.makedirs(RUNS, exist_ok=True); os.makedirs(MASKS, exist_ok=True)
    if not os.path.exists(os.path.join(TREE, "obs.bin")):
        print("exporting the mini-stud small tree (once)", flush=True)
        subprocess.run([sys.executable, os.path.join(HERE, "export.py"), "small", TREE], check=True, stdout=subprocess.DEVNULL)
        subprocess.run([sys.executable, os.path.join(HERE, "export_obs.py"), "small", TREE], check=True, stdout=subprocess.DEVNULL)
    n = len(np.fromfile(os.path.join(TREE, "counts.bin"), np.int32))
    for s in plan["seeds"]:
        order = np.random.default_rng(20261204 + s).permutation(n)
        for f in plan["fracs"]:
            p = mask_path(f, s)
            if os.path.exists(p): continue
            m = np.zeros(n, np.uint8); m[order[:int(round(f * n))]] = 1; m.tofile(p)
    build(os.path.join(HERE, "pp_aswiss.cpp"), EXE_PP)
    build(os.path.join(HERE, "compare", "refine.cpp"), EXE_RF)


def jobs(plan):
    return [run_id(arm, f, s) for s in plan["seeds"] for f in plan["fracs"] for arm in plan["arms"]]


def state(i):
    d = os.path.join(RUNS, i)
    if os.path.exists(os.path.join(d, "COMPLETE")): return "complete"
    if os.path.exists(os.path.join(d, "FAILED")): return "failed"
    pid = read_pid(os.path.join(d, "job.pid"))
    if pid and alive(pid): return "running"
    return "waiting"


def ready(i, plan):  # kmeans_a needs the same seed's pure_a run at 0 % (its final bucket counts)
    arm, f, s = parse_id(i)
    if arm != "kmeans_a": return True
    return state(run_id("pure_a", 0.0, s)) == "complete"


# ---------------------------------------------------------------- one job: train, evaluate, prune

def do_job(i):
    plan = json.load(open(PLAN))
    arm, f, s = parse_id(i)
    d = os.path.join(RUNS, i); os.makedirs(d, exist_ok=True)
    for x in ("FAILED", "COMPLETE"):
        if os.path.exists(os.path.join(d, x)): os.remove(os.path.join(d, x))
    open(os.path.join(d, "job.pid"), "w").write(str(os.getpid()))
    mask = mask_path(f, s)
    hold = ["--holdout", mask] if f > 0 else []
    sec = str(plan["seconds"])
    try:
        if arm == "pure_a":
            cmd = [EXE_PP, "--tree", TREE, "--out", d, "--seconds", sec, "--seed", str(s), "--mode", "pure", "--outlier", "label",
                   "--esd-table", ESD, "--measure", "1"] + hold
            done = os.path.join(d, "DONE")
        elif arm == "kmeans_a":
            km = os.path.join(RUNS, f"kmeans_map_s{s}.bin")
            if not os.path.exists(km):  # two jobs of a seed may build it at once: same map, written then renamed
                src = os.path.join(RUNS, run_id("pure_a", 0.0, s), "final_bucket_map.bin")
                tmp = km + f".{i}.tmp"
                subprocess.run([sys.executable, os.path.join(HERE, "kmeans.py"), TREE, src, tmp, str(s)], check=True,
                               stdout=open(os.path.join(RUNS, f"kmeans_map_s{s}.{i}.log"), "w"))
                os.replace(tmp, km)
            cmd = [EXE_PP, "--tree", TREE, "--out", d, "--seconds", sec, "--seed", str(s), "--mode", "pure", "--p0", km,
                   "--split", "0"] + hold
            done = os.path.join(d, "DONE")
        elif arm == "cfr_ira":
            cmd = [EXE_RF, "--tree", TREE, "--out", d, "--iters", "1000000000000", "--seconds", sec, "--epoch0", "10",
                   "--init", "ira", "--refine", "ira", "--kb", "10", "--kh", "90", "--seed", str(s)] + hold
            done = os.path.join(d, "final_bucket_map.bin")
            if os.path.exists(done): os.remove(done)  # no checkpoint: an unfinished run starts over
        else:
            raise RuntimeError(f"unknown arm {arm}")
        with open(os.path.join(d, "train.log"), "a") as lg:
            r = subprocess.run(cmd, stdout=lg, stderr=lg)
        if r.returncode != 0 or not os.path.exists(done):
            raise RuntimeError(f"training ended with code {r.returncode} (see {d}/train.log)")
        with open(os.path.join(d, "eval.log"), "w") as lg:
            r = subprocess.run([sys.executable, os.path.join(HERE, "eval.py"), TREE, d, mask], stdout=lg, stderr=lg)
        if r.returncode != 0: raise RuntimeError(f"eval.py ended with code {r.returncode} (see {d}/eval.log)")
        if not plan.get("keep_policies"):
            rows = list(csv.DictReader(open(os.path.join(d, "log.csv"))))
            last = len(rows) - 1
            for name in os.listdir(d):
                if name.startswith("policy_") and name.endswith(".bin") and not name.endswith(f"_{last}.bin"):
                    os.remove(os.path.join(d, name))
            if os.path.exists(os.path.join(d, "state.bin")): os.remove(os.path.join(d, "state.bin"))
        open(os.path.join(d, "COMPLETE"), "w").write(time.strftime("%Y-%m-%d %H:%M:%S\n"))
    except Exception as e:
        open(os.path.join(d, "FAILED"), "w").write(f"{type(e).__name__}: {e}\n")
        raise


# ---------------------------------------------------------------- the scheduler

def serve():
    plan = json.load(open(PLAN))
    open(os.path.join(OUT, "scheduler.pid"), "w").write(str(os.getpid()))
    log = open(os.path.join(OUT, "scheduler.log"), "a")
    def say(m): log.write(time.strftime("%Y-%m-%d %H:%M:%S ") + m + "\n"); log.flush()
    say(f"scheduler started: {len(jobs(plan))} runs, {plan['workers']} at a time, {plan['seconds']} CPU s each")
    running = {}
    while True:
        for i, p in list(running.items()):
            if p.poll() is not None:
                say(f"{i}: {state(i)} (exit {p.returncode})"); del running[i]
        todo = [i for i in jobs(plan) if i not in running and state(i) == "waiting"]
        if not todo and not running: break
        for i in todo:
            if len(running) >= plan["workers"]: break
            if not ready(i, plan): continue
            jl = open(os.path.join(RUNS, f"{i}.job.log"), "a") if os.path.isdir(RUNS) else subprocess.DEVNULL
            running[i] = subprocess.Popen([sys.executable, os.path.abspath(__file__), OUT, "--job", i],
                                          stdin=subprocess.DEVNULL, stdout=jl, stderr=jl, **BG)
            say(f"{i}: started (pid {running[i].pid})")
        if not running and todo and not any(ready(i, plan) for i in todo):
            say("waiting runs depend on failed ones; stopping"); break
        time.sleep(5)
    say("scheduler finished")


def start():
    pid = read_pid(os.path.join(OUT, "scheduler.pid"))
    if pid and alive(pid): sys.exit(f"a scheduler is already running (pid {pid}); --status to watch it, --stop to end it")
    os.makedirs(OUT, exist_ok=True)
    plan = dict(DEFAULTS)
    if os.path.exists(PLAN): plan.update(json.load(open(PLAN)))  # a second --start continues the saved plan
    given = {k: getattr(a, k) for k in DEFAULTS if getattr(a, k) is not None}
    plan.update(given)
    for arm in plan["arms"]:
        if arm not in ARMS: sys.exit(f"unknown arm {arm}; arms: {' '.join(ARMS)}")
    if "kmeans_a" in plan["arms"] and 0.0 not in plan["fracs"]: sys.exit("kmeans_a needs fraction 0 (pure_a at 0 % sets its K)")
    if "kmeans_a" in plan["arms"] and "pure_a" not in plan["arms"]: sys.exit("kmeans_a needs pure_a (its K comes from pure_a at 0 %)")
    json.dump(plan, open(PLAN, "w"), indent=1)
    for i in jobs(plan):  # no scheduler runs, so no job does: clear failures and stale pid files
        for x in ("FAILED", "job.pid"):
            f = os.path.join(RUNS, i, x)
            if os.path.exists(f): os.remove(f)
    prepare(plan)
    p = subprocess.Popen([sys.executable, os.path.abspath(__file__), OUT, "--serve"], stdin=subprocess.DEVNULL,
                         stdout=open(os.path.join(OUT, "scheduler.out"), "a"), stderr=subprocess.STDOUT, **BG)
    n = len(jobs(plan))
    print(f"plan: arms {' '.join(plan['arms'])}; held out {', '.join(f'{pct(f)}%' for f in plan['fracs'])}; "
          f"seeds {' '.join(map(str, plan['seeds']))}" + (" (changed: " + ", ".join(given) + ")" if given else ""))
    print(f"scheduler started (pid {p.pid}): {n} runs, {plan['workers']} at a time, {plan['seconds']:g} CPU s each "
          f"(about {n * plan['seconds'] / plan['workers'] / 3600:.1f} h of wall time plus evaluation)")
    here = f"python {os.path.relpath(os.path.abspath(__file__))} {a.out}"
    print(f"watch:  {here} --status --watch 60\ntable:  {here} --table\nstop:   {here} --stop")


def stop():
    pid = read_pid(os.path.join(OUT, "scheduler.pid"))
    pids = [pid] if pid else []
    if os.path.isdir(RUNS):
        for i in os.listdir(RUNS):
            p = read_pid(os.path.join(RUNS, i, "job.pid"))
            if p and state(i) == "running": pids.append(p)
    for p in pids:
        if not alive(p): continue
        if WIN: subprocess.run(["taskkill", "/PID", str(p), "/T", "/F"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        else:
            import signal
            try: os.killpg(os.getpgid(p), signal.SIGTERM)
            except OSError: pass
    for _ in range(60):  # wait until they are gone, so that a --start right after finds no scheduler
        if not any(alive(p) for p in pids): break
        time.sleep(0.5)
    left = [p for p in pids if alive(p)]
    print(f"stopped {len(pids) - len(left)} processes" + (f"; still ending: {left}" if left else "") +
          "; --start again resumes (complete runs are kept)")


def last_row(d):
    p = os.path.join(d, "log.csv")
    if not os.path.exists(p): return None
    rows = list(csv.DictReader(open(p)))
    return rows[-1] if rows else None


def status():
    if not os.path.exists(PLAN): sys.exit("no plan in OUT: --start first")
    while True:
        plan = json.load(open(PLAN))
        pid = read_pid(os.path.join(OUT, "scheduler.pid"))
        count = {}
        lines = []
        for i in jobs(plan):
            st = state(i); count[st] = count.get(st, 0) + 1
            if st in ("running", "failed"):
                r = last_row(os.path.join(RUNS, i)); extra = ""
                if r:
                    secs = r.get("train_seconds") or r.get("seconds") or "0"
                    extra = f" {int(r['iters']):,} iterations, {int(float(r['buckets_after'])):,} buckets, {float(secs):.0f} s"
                if st == "failed": extra += " | " + open(os.path.join(RUNS, i, "FAILED")).read().strip()
                lines.append(f"  {i}: {st}{extra}")
        sched = "running" if pid and alive(pid) else "not running"
        print(f"== {time.strftime('%Y-%m-%d %H:%M:%S')}  scheduler {sched}  " +
              ", ".join(f"{k} {v}" for k, v in sorted(count.items())) + f"  (of {len(jobs(plan))})")
        print("\n".join(lines) if lines else "  (no run is running)", flush=True)
        if a.watch <= 0: return
        time.sleep(a.watch)


# ---------------------------------------------------------------- summary

def table():
    plan = json.load(open(PLAN))
    res = {}
    for i in jobs(plan):
        if state(i) != "complete": continue
        arm, f, s = parse_id(i)
        rows = list(csv.DictReader(open(os.path.join(RUNS, i, "exploitability.csv"))))
        r = rows[-1]
        res[(arm, f, s)] = {k: float(r[k]) for k in ("expl_bucket_avg", "expl_current", "expl_bucket_held", "expl_current_held",
                                                      "iters", "buckets_after")}
        res[(arm, f, s)]["rows"] = {int(float(x["iters"])): x for x in rows}
    def stat(xs):
        xs = [x for x in xs if x == x]
        if not xs: return "–"
        m = statistics.mean(xs); sd = statistics.stdev(xs) if len(xs) > 1 else 0.0
        return f"{m:.4f} ± {sd:.4f} (n={len(xs)})"
    def ratio(arm, f, key, ref):
        xs = []
        for s in plan["seeds"]:
            x, y = res.get((arm, f, s)), res.get(ref(s))
            if x and y and y[key] > 0: xs.append(x[key] / y[key])
        return stat(xs)
    def same_iter(arm, f, key):  # ratio to the same arm at 0 % at the largest iteration both runs evaluated
        xs, its = [], []
        for s in plan["seeds"]:
            x, y = res.get((arm, f, s)), res.get((arm, 0.0, s))
            if not x or not y: continue
            common = set(x["rows"]) & set(y["rows"])
            if not common: continue
            it = max(common); v, w = float(x["rows"][it][key]), float(y["rows"][it][key])
            if w > 0: xs.append(v / w); its.append(it)
        return f"{stat(xs)} @ {statistics.median(its):,.0f}" if xs else "–"
    out = ["# 정보집합 일부를 학습에서 뺀 일반화 실험 (mini-stud small)", "",
           f"CPU {plan['seconds']:g}초, seed {', '.join(map(str, plan['seeds']))}. 값은 seed 평균 ± 표준편차. "
           "exploitability는 NashConv/2(ante)이고 원 게임 전체에서 잰다. "
           "'빠진 몫'은 그 exploitability 가운데 빠진 정보집합에서 나온 몫(성능 차이 분해)이다. "
           "'0% 대비'는 같은 seed의 같은 비교군 0% 실행에 대한 비율(CPU 예산 끝끼리), '같은 반복의 0% 대비'는 두 실행이 함께 평가한 "
           "가장 큰 반복에서의 비율(@ 뒤는 그 반복의 중앙값)이다. 빠진 정보집합에서는 행동 하나만 따라 내려가 반복이 싸지므로, "
           "같은 CPU에서는 빼는 실행이 반복을 더 한다. 'k-means 대비'는 같은 seed와 비율의 kmeans_a에 대한 비율이다(같은 학습기끼리만).", ""]
    for key, name in (("expl_bucket_avg", "평균 정책"), ("expl_current", "현재 정책")):
        held = "expl_bucket_held" if key == "expl_bucket_avg" else "expl_current_held"
        out += [f"## {name}", "", "| 비교군 | 뺀 비율 | exploitability | 빠진 몫 | 0% 대비 | 같은 반복의 0% 대비 | k-means 대비 | 반복 | bucket |",
                "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
        for arm in plan["arms"]:
            for f in plan["fracs"]:
                xs = [res[(arm, f, s)] for s in plan["seeds"] if (arm, f, s) in res]
                if not xs: out.append(f"| {arm} | {pct(f)}% | – | | | | | | |"); continue
                r0 = ratio(arm, f, key, lambda s: (arm, 0.0, s)) if f > 0 else "1"
                ri = same_iter(arm, f, key) if f > 0 else "1"
                rk = "1" if arm == "kmeans_a" else "– (학습기 다름)" if arm == "cfr_ira" else ratio(arm, f, key, lambda s: ("kmeans_a", f, s))
                it = statistics.mean(x["iters"] for x in xs); bk = statistics.mean(x["buckets_after"] for x in xs)
                out.append(f"| {arm} | {pct(f)}% | {stat([x[key] for x in xs])} | {stat([x[held] for x in xs])} | {r0} | {ri} | {rk} | "
                           f"{it:,.0f} | {bk:,.0f} |")
        out.append("")
    out += ["pure_a와 kmeans_a는 같은 학습기(외부 샘플링 MCCFR)이고, cfr_ira는 전체 순회 CFR+다. 그래서 cfr_ira는 자기 0% 대비 비율로 본다.", ""]
    md = os.path.join(OUT, "holdout_table.md"); open(md, "w", encoding="utf-8").write("\n".join(out))
    print("\n".join(out))
    try:
        import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not installed: no figure"); return
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.2))
    panels = (("expl_bucket_avg", "average policy exploitability"), ("expl_current", "current policy exploitability"),
              ("share", "held-out share of average-policy exploitability"))
    for k, (key, title) in enumerate(panels):
        for arm in plan["arms"]:
            xs, ms, sds = [], [], []
            for f in plan["fracs"]:
                v = [res[(arm, f, s)] for s in plan["seeds"] if (arm, f, s) in res]
                if not v: continue
                vals = [x["expl_bucket_held"] / x["expl_bucket_avg"] if key == "share" else x[key] for x in v]
                xs.append(pct(f)); ms.append(statistics.mean(vals)); sds.append(statistics.stdev(vals) if len(vals) > 1 else 0)
            if xs: ax[k].errorbar(xs, ms, yerr=sds, marker="o", capsize=3, label=arm)
        ax[k].set_xlabel("information sets held out (%)"); ax[k].set_title(title, fontsize=10)
        if key != "share": ax[k].set_yscale("log")
        ax[k].grid(alpha=0.3)
    ax[0].set_ylabel("NashConv / 2 (antes)"); ax[0].legend()
    fig.suptitle(f"mini-stud small, CPU {plan['seconds']:g} s, seeds {plan['seeds']} (mean ± sd)", fontsize=11)
    fig.tight_layout(); png = os.path.join(OUT, "holdout.png"); fig.savefig(png, dpi=130)
    print(f"\ntable {md}\nfigure {png}")


if a.serve: serve()
elif a.job: do_job(a.job)
elif a.start: start()
elif a.status: status()
elif a.stop: stop()
elif a.table: table()
