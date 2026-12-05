#!/usr/bin/env python
"""Oracle labelling (Algorithm 3.1) over a corpus member — parallelised (B3), multi-member (B1).

For each IL fragment x and each per-fragment strategy ω ∈ {no-op, opaque, strenc, meta}: apply ω scoped
to x, enforce the two-level semantic gate (real CLR static load + real xUnit suite via `dotnet vstest`),
and on pass measure the fragment-precise components {R, S, P, Δs}. Q (formula 2.27) and Ω*(x) = { ω :
Q(x,ω) ≥ Q*(x) − δ_o } (formula 3.1) are assembled at aggregation. Label = multi-hot 1_{Ω*(x)} (no
min(s) collapse). Every signal is MEASURED.

Corpus (B1): the subject library + its xUnit test project come from `corpus/corpus.json` (per-member
recipe, pinned TFM → one lib DLL + one test DLL). Real IL can make a transform THROW, so `eval_pair`
isolates crashes: a non-{0,1} obfuscate exit (or a measurement crash) becomes a gate-fail sentinel with a
REASON, caching as Q=−∞ (Alg 3.1 step 2.2.1.3 — no valid x′ means the strategy is inapplicable) instead
of aborting the sweep (a cached poison pill would deadlock the resume). Reasons are tallied and reported.

Parallelisation (B3): the (fragment, strategy) sweep runs on a thread pool; each worker runs the dynamic
gate in its own copy of the test bin. The measured components (or gate-fail sentinel) are cached keyed by
(sha1(a0), address, strategy); Q/Ω*/labels are pure post-aggregation arithmetic (δ_o/weights re-aggregate
for free). Output records are fragment-ordered → byte-stable.

Usage: PYTHONUTF8=1 py src/eval/oracle.py [--member samplelib] [--delta-o 0.05] [--workers N] [--limit N] [--no-cache]
"""
import argparse, hashlib, json, os, pathlib, queue, random, shutil, statistics, subprocess, sys, threading, time
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import corpus

ROOT = pathlib.Path(__file__).resolve().parent          # src/eval
SRC = ROOT.parent
CFG = "Release"
OBF = SRC / "Obfuscator" / "bin" / CFG / "net10.0" / "Obfuscator.dll"
OBF_PROJ = SRC / "Obfuscator" / "Obfuscator.csproj"
WORK = ROOT / "_work" / "oracle"
RESULTS = ROOT / "results"
CACHE_PATH = WORK / "qcache.jsonl"

STRATEGIES = ["no-op", "opaque", "strenc", "meta"]      # Ω, multi-hot label order (indices 0..3)
APPLIED = STRATEGIES[1:]                                # strategies that need a measured pair
ALPHA, BETA, GAMMA, LAMBDA = 0.35, 0.25, 0.25, 0.15     # formula 2.27 weights
DELTA_S = 0.30                                          # S_max (overhead bound)
SOFT_K = 3.0                                            # soft-sat half-point — PROVISIONAL default (mine);
                                                        # the soft-sat FORM is candidate-approved, k is not
NEG_INF = float("-inf")

_cache_lock = threading.Lock()


def run(*a): return subprocess.run([str(x) for x in a], capture_output=True, text=True)


def obf(*a):
    r = run("dotnet", OBF, *a)
    if r.returncode not in (0, 1):
        raise RuntimeError(f"obfuscator failed: {' '.join(map(str, a))}\n{r.stderr}")
    return r.stdout.strip(), r.returncode




def load_cache():
    """Load the append-only JSONL cache into a dict (last write wins per key). A torn final line — the
    only damage a crash mid-append can cause — is skipped, so the cache is resumable, never wholesale-
    corrupt. (The former full-dict rewrite-per-pair was both O(n²) as the corpus scaled AND vulnerable to
    whole-file zeroing when a temp+replace hit un-flushed data on teardown.)"""
    cache = {}
    if CACHE_PATH.exists():
        with open(CACHE_PATH, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError:
                    continue                            # torn/partial tail line — skip
                cache[rec["k"]] = rec["v"]
    return cache


def append_cache(key, comp):
    """Append one measured pair as a JSONL record — O(1), and appending never rewrites the whole file, so
    a crash can lose at most the last partial line (skipped on load), not the whole cache. Callers hold
    _cache_lock, so appends are serialised."""
    with open(CACHE_PATH, "a", encoding="utf-8") as f:
        f.write(json.dumps({"k": key, "v": comp}, ensure_ascii=False) + "\n")


def measure_components(a0, cand, addr):
    """The cacheable measurement for one gate-passing candidate. Stores the Q components {R,S,P,delta_s}
    AND the raw V(G) diagnostics (fragment + method, orig + obf) so fragment-P can be RE-normalised at
    aggregation for free (the P-normalization scan), the same way δ_o/weights already re-aggregate."""
    s_out, _ = obf("size", "--orig", a0, "--obf", cand, "--json")
    r_out, _ = obf("resilience", "--orig", a0, "--obf", cand, "--fragment", addr, "--json")
    m = json.loads(r_out)
    d = m["diagnostics"]
    return {"R": m["R"], "S": m["S"], "P": m["P"], "delta_s": json.loads(s_out)["delta_s"],
            "vg_frag_orig": d["vg_frag_orig"], "vg_frag_obf": d["vg_frag_obf"],
            "vg_method_orig": d["vg_method_orig"], "vg_method_obf": d["vg_method_obf"]}


def fragment_p(comp):
    """Canonical fragment-P: soft-saturation FORM P = ΔV/(ΔV+k) is candidate-approved (2026-07-13); k=3
    is my PROVISIONAL default (p_norm_scan --soft-k shows opaque-share flat across k∈[2,5]). Over the
    fragment's cyclomatic gain, ΔV = V_frag_obf − V_frag_orig, k=SOFT_K. Bounded [0,1), fragment-precise,
    and never hard-clips — unlike the assembly-calibrated rel-fragment clip of formula 2.30, which pins
    P≈1.0 on small-V fragments (one predicate on V=1..2 saturates). Chosen from the p_norm_scan sensitivity
    analysis: it removes the P-clip artifact (opaque-P saturation 0.55-0.64 → 0.00) with the labels barely
    moving. Computed HERE from the cached raw V(G), so the normalization is a free re-aggregation, not a
    re-measurement (comp["P"] from the C# meter is the rel-fragment diagnostic, retained for the scan).
    NB: formula 2.30 (assembly-level P) is unchanged; this is the fragment-scope normalization policy."""
    dv = max(comp["vg_frag_obf"] - comp["vg_frag_orig"], 0)
    return dv / (dv + SOFT_K)


def q_from_components(comp, delta_s_bound=DELTA_S):
    """Q(x,ω) from measured components (pure arithmetic — δ_o/weights/P-norm apply after). Gate-fail → −∞."""
    if comp.get("gate_fail"):
        return NEG_INF
    ds = max(comp["delta_s"], 0.0)                       # clamp negatives
    o = (ds / delta_s_bound) / 3.0                       # (1/3)(Δs/δ_s), Δt=Δm=0 (pilot)
    return ALPHA * comp["R"] + BETA * comp["S"] + GAMMA * fragment_p(comp) - LAMBDA * o


def dynamic_gate(member, sandbox, cand):
    """Real test-equivalence in an isolated sandbox: swap the candidate lib DLL in, run the test DLL."""
    shutil.copy(cand, sandbox / member["lib_dll"])
    return run("dotnet", "vstest", sandbox / member["test_dll"]).returncode == 0


def eval_pair(member, sandbox, a0, i, addr, strategy):
    """Measure one (fragment, strategy). CRASH-ISOLATED: any obfuscator/measurement failure becomes a
    gate-fail sentinel with a reason (never raises out), so one poison-pill fragment cannot abort the
    sweep. Reasons: obf-crash | static | dynamic | measure-crash. All → Q=−∞ (strategy inapplicable)."""
    cand = WORK / f"cand_{member['name']}_{i}_{strategy}.dll"
    try:
        r = run("dotnet", OBF, "obfuscate", "--transform", strategy, "--fragment", addr,
                "--in", a0, "--out", cand)
        if r.returncode not in (0, 1) or not cand.exists():
            return {"gate_fail": True, "reason": "obf-crash"}
        if run("dotnet", OBF, "staticgate", "--in", cand).returncode != 0:
            return {"gate_fail": True, "reason": "static"}
        if not dynamic_gate(member, sandbox, cand):
            return {"gate_fail": True, "reason": "dynamic"}
        try:
            return measure_components(a0, cand, addr)
        except RuntimeError:
            return {"gate_fail": True, "reason": "measure-crash"}
    finally:
        cand.unlink(missing_ok=True)


def make_sandboxes(member, w):
    pool = queue.Queue()
    for j in range(w):
        sb = WORK / f"sb_{member['name']}_{j}"
        if sb.exists():
            shutil.rmtree(sb)
        shutil.copytree(member["test_bin_abs"], sb)
        pool.put(sb)
    return pool


def fragments(member, a0):
    """Fragments of a0 + a REBUILD-STABLE content hash. The hash is sha1 of the fragmentize JSON (IL
    structure: methods/blocks/features/tokens), which is MVID-independent — so it stays the same across
    rebuilds of identical source, and changes when the source/IL changes. (Hashing the DLL bytes instead
    over-invalidated the cache: .NET randomises the module MVID every build, so the hash — and every cache
    key — changed on each relink, forcing needless re-measurement.)"""
    out = WORK / f"frags_{member['name']}.json"
    obf("fragmentize", "--in", a0, "--out", out)
    text = out.read_text(encoding="utf-8")
    d = json.loads(text)
    frags = [f for mth in d["methods"] for f in mth["fragments"]]
    return frags, hashlib.sha1(text.encode("utf-8")).hexdigest()


def is_generated(addr):
    """fragment sits in a compiler-generated method (iterator/async/lambda) — name-based heuristic."""
    return "<" in addr.split("#b")[0] or ">" in addr.split("#b")[0]


def build(member):
    if run("dotnet", "build", OBF_PROJ, "-c", CFG).returncode != 0:
        raise SystemExit("obfuscator build failed")
    if run("dotnet", "build", member["test_proj_abs"], "-c", CFG, "-f", member["tfm"]).returncode != 0:
        raise SystemExit(f"member '{member['name']}' build failed")


def omega_star(q, delta_o):
    """Effective-fragment gate (R1). q maps every strategy in STRATEGIES to its Q (float; use
    float('-inf') for a gate-fail). If the best strategy clears the measurement-noise floor
    (Q* > delta_o), Ω* is the δ_o-neighborhood of the max (formula 3.1); otherwise the fragment is
    null and Ω* = {no-op}. On the effective branch no-op (Q=0) is never included, and no do-nothing
    strategy (Q=0) can enter — its inclusion would require 0 >= Q*-delta_o, i.e. the null branch. This
    keeps the multi-hot target non-empty (no-op = null class) and removes the null-tie contamination."""
    q_star = max(q.values())
    if q_star > delta_o:
        return [s for s in STRATEGIES if q[s] >= q_star - delta_o]
    return ["no-op"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--member", default="samplelib")
    ap.add_argument("--delta-o", type=float, default=0.05)   # provisional (chapter-3.1: δ_o=c·s̄_Q, Ch.4)
    ap.add_argument("--workers", type=int, default=min(os.cpu_count() or 4, 10))
    ap.add_argument("--limit", type=int, default=0)          # 0 = all fragments (first-N, order-biased — dev/smoke only)
    ap.add_argument("--sample", type=int, default=0)         # 0 = all; else a SEEDED uniform subsample (corpus)
    ap.add_argument("--seed", type=int, default=1337)        # sampling seed — record in meta for reproducibility
    ap.add_argument("--no-cache", action="store_true")
    args = ap.parse_args()

    m = corpus.member(args.member)
    WORK.mkdir(parents=True, exist_ok=True)
    RESULTS.mkdir(exist_ok=True)

    print(f"[{m['name']}] building obfuscator + member ({m['tfm']}) ...")
    build(m)

    test_bin = pathlib.Path(m["test_bin_abs"])
    a0 = WORK / f"a0_{m['name']}.dll"
    shutil.copy(test_bin / m["lib_dll"], a0)

    w = max(1, args.workers)
    sandboxes = make_sandboxes(m, w)

    # baseline: the original must be green in an isolated sandbox before any sweep
    base_sb = sandboxes.get()
    if not dynamic_gate(m, base_sb, a0):
        raise SystemExit(f"[{m['name']}] baseline tests are not green")
    sandboxes.put(base_sb)

    frags, a0_hash = fragments(m, a0)                     # a0_hash = rebuild-stable fragmentize hash
    total_n = len(frags)
    if args.limit:
        frags = frags[:args.limit]
    sampled = args.sample and args.sample < len(frags)
    if sampled:
        # SEEDED uniform subsample. Sort by address first (safety belt vs any fragmentize order
        # nondeterminism), sample with a fixed seed, then re-sort — so a resumed run picks the SAME
        # addresses and the per-address cache is reused (near-100% hits) instead of drifting the corpus.
        ordered = sorted(frags, key=lambda f: f["address"])
        frags = sorted(random.Random(args.seed).sample(ordered, args.sample),
                       key=lambda f: f["address"])

    cache = {} if args.no_cache else load_cache()
    tasks = [(i, f["address"], s) for i, f in enumerate(frags) for s in APPLIED]
    hits = sum(1 for i, addr, s in tasks if f"{a0_hash}:{addr}:{s}" in cache)
    print(f"[{m['name']}] {len(frags)} fragments × {len(APPLIED)} strategies = {len(tasks)} pairs "
          f"({w} workers, {hits} cache hits, δ_o={args.delta_o})")

    def work(task):
        i, addr, strategy = task
        key = f"{a0_hash}:{addr}:{strategy}"
        with _cache_lock:
            if cache.get(key) is not None:
                return
        sb = sandboxes.get()
        try:
            comp = eval_pair(m, sb, a0, i, addr, strategy)
        finally:
            sandboxes.put(sb)
        with _cache_lock:
            cache[key] = comp
            append_cache(key, comp)

    t0 = time.perf_counter()
    with ThreadPoolExecutor(max_workers=w) as ex:
        list(ex.map(work, tasks))
    wall = time.perf_counter() - t0

    # aggregation — deterministic, fragment-ordered (completion order ≠ fragment order)
    records = []
    gate_reasons = {}
    opaque_p = []
    gen_frag = 0
    for i, f in enumerate(frags):
        addr = f["address"]
        if is_generated(addr):
            gen_frag += 1
        q = {"no-op": 0.0}                                # no-op: x'=x → Q=0 (the floor)
        for s in APPLIED:
            comp = cache[f"{a0_hash}:{addr}:{s}"]
            if comp.get("gate_fail"):
                gate_reasons[comp["reason"]] = gate_reasons.get(comp["reason"], 0) + 1
            elif s == "opaque":
                opaque_p.append(fragment_p(comp))         # canonical soft-sat P (not the rel-frag comp["P"])
            q[s] = q_from_components(comp)
        q_star = max(q.values())
        om = omega_star(q, args.delta_o)
        label = [1 if s in om else 0 for s in STRATEGIES]
        records.append({
            "address": addr, "template": f["template"], "features": f["features"],
            "Q": {s: (None if q[s] == NEG_INF else round(q[s], 4)) for s in STRATEGIES},
            "Q_star": round(q_star, 4), "omega_star": om, "label": label,
        })

    shutil.copy(a0, test_bin / m["lib_dll"])             # restore original into the member's test bin

    freq = {s: sum(r["label"][j] for r in records) for j, s in enumerate(STRATEGIES)}
    e_card = sum(len(r["omega_star"]) for r in records) / max(len(records), 1)
    p_dist = None
    if opaque_p:
        sat = sum(1 for p in opaque_p if p >= 0.9999)
        p_dist = {"n": len(opaque_p), "saturated_frac": round(sat / len(opaque_p), 3),
                  "min": round(min(opaque_p), 4), "median": round(statistics.median(opaque_p), 4),
                  "max": round(max(opaque_p), 4)}

    out = {
        "meta": {
            "corpus_member": m["name"], "tfm": m["tfm"], "license": m["license"],
            "upstream": m["upstream"], "commit": m["commit"],
            "n_fragments": len(records),
            "sampling": ({"mode": "seeded-uniform-subsample", "sampled_n": len(frags),
                          "total_n": total_n, "seed": args.seed,
                          "note": "per-address cache → subsample-now/extend-later is free; Table 3.1 "
                                  "frequencies are honest subsample estimates of the full member"}
                         if sampled else {"mode": "full", "total_n": total_n}),
            "weights": {"alpha": ALPHA, "beta": BETA, "gamma": GAMMA, "lambda": LAMBDA},
            "delta_o": args.delta_o, "delta_o_note": "provisional; chapter-3.1 δ_o=c·s̄_Q calibrated Ch.4",
            "label_policy": "multi-hot 1_{Ω*(x)}, no min(s) collapse (chapter-3.1, 2026-06-14)",
            "effective_fragment_gate": ("R1: Ω*={no-op} when Q*<=δ_o (null fragment); else δ_o-"
                                        "neighborhood of max. Removes null-tie contamination in "
                                        "rare-class labels (spec 2026-07-19-null-tie-relabel)."),
            "pilot_approximations": "R=fragment string-recovery (faithful 2.28); REFLECT diagnostic-only; "
                                    "S=raw opcode-cosine (IDF deferred); O=(Δs/δ_s)/3 with Δt=Δm=0",
            "strategy_order": STRATEGIES,
            "presence_frequency": freq, "E_card_omega_star": round(e_card, 3),
            "gate_reasons": gate_reasons,                 # obf-crash | static | dynamic | measure-crash
            "generated_method_fragments": gen_frag,
            "p_distribution_opaque": p_dist,              # de-saturation check vs SampleLib (all-P=1.0)
            "parallelism": {"workers": w, "n_tasks": len(tasks), "cache_hits": hits,
                            "wall_seconds": round(wall, 1)},
            "caveats": [
                "FRAGMENT-P = soft-saturation ΔV/(ΔV+k). The soft-sat FORM is candidate-approved "
                "(2026-07-13); k=3 is a provisional default (p_norm_scan --soft-k shows opaque-share flat "
                "across k∈[2,5]). This replaces the rel-fragment clip of formula 2.30 AT FRAGMENT SCOPE only (2.30 stays "
                "assembly-level), chosen from p_norm_scan: it removes the P-clip artifact (opaque-P "
                "saturation 0.55-0.64 → 0.00) with labels barely moving. NB the p_norm_scan showed opaque's "
                "Ω*-dominance (~85-97%) is STRUCTURAL — opaque is universally applicable while strenc needs "
                "literals (~17% of frags) and meta needs user-calls (~12%) — so it PERSISTS under every "
                "P-normalization and is not fixable by reweighting; it is a genuine finding, not an artifact.",
                "GENERATED-METHOD FRAGMENTS (see generated_method_fragments): fragments inside compiler-"
                "generated iterator/async/lambda methods are labelled too — consistent with what "
                "fragmentize emits; flagged as a scope decision for the candidate.",
                "GATE REASONS (see gate_reasons): a distinct obf-crash tally separates an obfuscator bug "
                "to fix from genuine strategy inapplicability; both cache as Q=−∞ per Alg 3.1.",
            ],
        },
        "records": records,
    }
    name = "oracle_labels.json" if m["name"] == "samplelib" else f"oracle_labels.{m['name']}.json"
    path = RESULTS / name
    path.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[{m['name']}] wrote {path.name}  (wall={wall:.1f}s, {hits} hits)")
    print(f"[{m['name']}] freq={freq} E|Ω*|={e_card:.3f} gate_reasons={gate_reasons} "
          f"generated={gen_frag} p_opaque={p_dist}")


if __name__ == "__main__":
    sys.exit(main())
