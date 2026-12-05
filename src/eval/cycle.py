"""Алгоритм 2.3 — контрольований inline-цикл застосування обфускаційних перетворень.

Жадібний accept/reject із накопиченням (T = t_k∘…∘t_1) над реальною .NET-збіркою: для кожного
фрагмента x перебирає Ω_x (з плану π_θ) у порядку σ, застосовує перетворення на ПОТОЧНУ збірку,
гейтить ф.2.32 (семантика) → ф.2.33 (витрати), приймає або логує у R. Реюзає примітиви oracle.py.
"""
import argparse, json, pathlib, shutil, sys
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import oracle
import corpus

SIGMA = ["meta", "strenc", "opaque"]     # σ = редукція 2.10 Варіанту А (ω₄→ω₃→ω₂) на {opaque,strenc,meta}


def order_omega(omega_set):
    """Ω_x у порядку політики σ."""
    s = set(omega_set)
    return [w for w in SIGMA if w in s]


def select_budget(frags, plan, budget):
    """Детермінований stride-спред ~budget АКТИВНИХ фрагментів (непорожній Ω_x у плані), за адресою.
    budget=0 або budget≥к-сть активних → усі активні. Бюджет визначено на ВХОДІ (активні), не на
    прийнятих — повністю детерміновано; фактична к-сть прийнятих варіює за членом (показник)."""
    active = sorted((f for f in frags if plan.get(f["address"])), key=lambda r: r["address"])
    if not budget or budget >= len(active):
        return active
    stride = max(1, len(active) // budget)
    return active[::stride][:budget]


def accept(delta_s, eps_s=0.30):
    """ф.2.33 Accept(a') = [Δs ≤ ε_S] (ε_T=ε_M=+∞ у F1 → не ріжуть; Δt/Δm профілюються у F2)."""
    return delta_s <= eps_s


def run_cycle(frags, plan, ops, eps_s=0.30):
    """Алгоритм 2.3 (§2.5.4). Фрагменти обробляються у детермінованому порядку адрес; всередині
    фрагмента Ω_x — у порядку σ. Прийняте перетворення стекається (ops.promote); reject лишає
    поточну збірку (ops.discard) і логується у R з причиною."""
    out_frags = []
    n_active = n_candidates = n_accepted = 0
    for f in sorted(frags, key=lambda r: r["address"]):
        addr = f["address"]
        omega_x = order_omega(plan.get(addr, []))
        entry = {"address": addr, "Omega_x": omega_x, "accepted": [], "rejected": []}
        if omega_x:
            n_active += 1
        for omega in omega_x:
            n_candidates += 1
            ops.apply(omega, addr)
            if not ops.verify():                       # ф.2.32
                rej = {"omega": omega, "reason": "семантика"}
                detail = getattr(ops, "last_detail", None)   # additive sub-reason; gate logic unchanged
                if detail:
                    rej["detail"] = detail
                entry["rejected"].append(rej)
                ops.discard(); continue
            if not accept(ops.delta_s(), eps_s):       # ф.2.33
                entry["rejected"].append({"omega": omega, "reason": "Δ"})
                ops.discard(); continue
            q = ops.measure_q(addr)
            entry["accepted"].append({"omega": omega, "Q": q})
            ops.promote(); n_accepted += 1
        out_frags.append(entry)
    pass_rate = round(n_accepted / n_candidates, 4) if n_candidates else 0.0
    return {"fragments": out_frags,
            "coverage": {"n_fragments": len(frags), "n_active": n_active,
                         "n_candidates": n_candidates, "n_accepted": n_accepted,
                         "candidate_pass_rate": pass_rate}}


class RealOps:
    """ops-контракт (Task 3) на реальній збірці. Тримає поточну прийняту збірку `self.a`
    (накопичення) та кандидата `self.cand`. Гейт ф.2.32 = staticgate + dynamic_gate."""
    def __init__(self, member, a0, sandbox, workdir):
        self.member, self.a0, self.sandbox, self.work = member, a0, sandbox, workdir
        self.a = a0                                    # поточна прийнята (стартує з оригіналу)
        self.cand = None
        self._n = 0
        self.last_detail = None                        # additive diagnostic: obf-crash | static | dynamic

    def apply(self, omega, addr):
        self._n += 1
        self.cand = self.work / f"cand_{self.member['name']}_{self._n}.dll"
        self.cand.unlink(missing_ok=True)              # no stale file if obf crashes without writing
        self.last_detail = None                        # reset before this attempt; set below on obf-crash
        try:
            oracle.obf("obfuscate", "--transform", omega, "--fragment", addr,
                       "--in", self.a, "--out", self.cand)
        except RuntimeError:
            self.last_detail = "obf-crash"
            pass    # obf-crash (rc∉{0,1}) → cand absent → verify()=False → reject "семантика"
                    # (mirrors oracle.eval_pair crash-isolation; one bad fragment can't abort the run)

    def verify(self):
        if not self.cand.exists():
            return False                                # last_detail already "obf-crash" from apply()
        if oracle.run("dotnet", oracle.OBF, "staticgate", "--in", self.cand).returncode != 0:
            self.last_detail = "static"
            return False
        if not oracle.dynamic_gate(self.member, self.sandbox, self.cand):
            self.last_detail = "dynamic"
            return False
        self.last_detail = None
        return True

    def delta_s(self):
        # ф.2.33 gate: cumulative Δs (size(a0, cand) — original vs. current candidate). NOT the marginal
        # per-step cost used for the Q diagnostic (see measure_q). Crash-isolated: a size-measure crash
        # (rc∉{0,1}) must not abort the whole run — treat it as a sentinel cost-REJECT (inf > any ε_S).
        try:
            s_out, _ = oracle.obf("size", "--orig", self.a0, "--obf", self.cand, "--json")
        except RuntimeError:
            return float("inf")
        return json.loads(s_out)["delta_s"]

    def measure_q(self, addr):
        try:
            comp = oracle.measure_components(self.a0, self.cand, addr)
        except RuntimeError:
            return None
        try:
            # override cumulative delta_s (vs a0) with the MARGINAL delta (vs pre-promote self.a) —
            # order-deconfounded per-step cost for the logged Q diagnostic only; does not affect the gate.
            s_out, _ = oracle.obf("size", "--orig", self.a, "--obf", self.cand, "--json")
            comp = dict(comp, delta_s=json.loads(s_out)["delta_s"])
        except RuntimeError:
            pass    # marginal size measure failed — fall back to measure_components' cumulative delta_s
        return round(oracle.q_from_components(comp), 4)

    def promote(self):
        # кандидат стає поточною прийнятою: перенести на стабільний шлях, звільнити старі
        promoted = self.work / f"accepted_{self.member['name']}_{self._n}.dll"
        shutil.copy(self.cand, promoted)
        self.a = promoted
        self.cand.unlink(missing_ok=True); self.cand = None

    def discard(self):
        if self.cand:
            self.cand.unlink(missing_ok=True)
        self.cand = None


class DeployOps:
    """ops-контракт для ДОВІЛЬНОЇ збірки: verify = лише статичний гейт (CLR-load). Без corpus.member
    і без dynamic_gate — тестів клієнтської збірки нема. Накопичення T як у RealOps."""
    def __init__(self, name, a0, workdir):
        self.name, self.a0, self.work = name, a0, workdir
        self.a = a0
        self.cand = None
        self._n = 0
        self.last_detail = None

    def apply(self, omega, addr):
        self._n += 1
        self.cand = self.work / f"cand_{self.name}_{self._n}.dll"
        self.cand.unlink(missing_ok=True)
        self.last_detail = None
        try:
            oracle.obf("obfuscate", "--transform", omega, "--fragment", addr,
                       "--in", self.a, "--out", self.cand)
        except RuntimeError:
            self.last_detail = "obf-crash"

    def verify(self):
        if not self.cand.exists():
            return False                                 # last_detail == "obf-crash"
        if oracle.run("dotnet", oracle.OBF, "staticgate", "--in", self.cand).returncode != 0:
            self.last_detail = "static"
            return False
        self.last_detail = None
        return True

    def delta_s(self):
        try:
            s_out, _ = oracle.obf("size", "--orig", self.a0, "--obf", self.cand, "--json")
        except RuntimeError:
            return float("inf")
        return json.loads(s_out)["delta_s"]

    def measure_q(self, addr):
        try:
            comp = oracle.measure_components(self.a0, self.cand, addr)
        except RuntimeError:
            return None
        try:
            s_out, _ = oracle.obf("size", "--orig", self.a, "--obf", self.cand, "--json")
            comp = dict(comp, delta_s=json.loads(s_out)["delta_s"])
        except RuntimeError:
            pass
        return round(oracle.q_from_components(comp), 4)

    def promote(self):
        promoted = self.work / f"accepted_{self.name}_{self._n}.dll"
        shutil.copy(self.cand, promoted)
        self.a = promoted
        self.cand.unlink(missing_ok=True); self.cand = None

    def discard(self):
        if self.cand:
            self.cand.unlink(missing_ok=True)
        self.cand = None


def run_member(member_name, plan_path, min_pass_rate=0.0, limit=0, budget=0, tag=None):
    m = corpus.member(member_name)
    oracle.WORK.mkdir(parents=True, exist_ok=True)
    oracle.RESULTS.mkdir(exist_ok=True)
    oracle.build(m)
    test_bin = pathlib.Path(m["test_bin_abs"])
    a0 = oracle.WORK / f"a0_cycle_{m['name']}.dll"
    shutil.copy(test_bin / m["lib_dll"], a0)
    sandboxes = oracle.make_sandboxes(m, 1)
    sb = sandboxes.get()
    if not oracle.dynamic_gate(m, sb, a0):
        raise SystemExit(f"[{m['name']}] baseline tests not green")
    plan_doc = json.loads(pathlib.Path(plan_path).read_text(encoding="utf-8"))
    plan = plan_doc["fragments"]
    frags, a0_hash = oracle.fragments(m, a0)
    total_n = len(frags)
    n_active_all = sum(1 for f in frags if plan.get(f["address"]))   # активні ДО вибірки
    stride_used = None
    if budget:                                          # matched-budget: stride-спред активних (F4)
        frags = select_budget(frags, plan, budget)
        stride_used = max(1, n_active_all // budget) if budget < n_active_all else 1
    elif limit:                                         # bounded acceptance subset (F1/F2) — first-N
        frags = sorted(frags, key=lambda r: r["address"])[:limit]
    ops = RealOps(m, a0, sb, oracle.WORK)
    rep = run_cycle(frags, plan, ops)
    rep["meta"] = {"member": m["name"], "zeta": plan_doc["zeta"], "sigma_order": SIGMA,
                   "epsilon": {"S": 0.30, "T": "inf", "M": "inf"},
                   "a0_hash": a0_hash, "plan_source": plan_path,
                   "n_fragments_total": total_n, "limit": (limit or None),
                   "budget": (budget or None), "stride": stride_used, "n_selected": len(frags),
                   "delta_o_note": "provisional 0.05 (apples-to-apples C/D/E); real δ_o → F2/B4"}
    # final a* = last accepted assembly
    astar = oracle.RESULTS / f"a_star_{tag or m['name']}.dll"
    shutil.copy(ops.a, astar)
    shutil.copy(a0, test_bin / m["lib_dll"])            # restore original into member's test bin
    path = oracle.RESULTS / f"cycle_report_{tag or m['name']}.json"
    path.write_text(json.dumps(rep, indent=2, ensure_ascii=False), encoding="utf-8")
    cov = rep["coverage"]
    print(f"[{m['name']}] a*={astar.name} pass_rate={cov['candidate_pass_rate']} "
          f"accepted={cov['n_accepted']}/{cov['n_candidates']}")
    if cov["n_candidates"] > 0 and cov["candidate_pass_rate"] <= min_pass_rate:
        raise SystemExit(f"[{m['name']}] fail-loud: pass_rate {cov['candidate_pass_rate']} "
                         f"<= min {min_pass_rate} (all/nearly-all rejected — check transforms)")
    return rep


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--member", required=True)
    ap.add_argument("--plan", required=True)
    ap.add_argument("--min-pass-rate", type=float, default=0.0)
    ap.add_argument("--limit", type=int, default=0)     # 0 = all fragments; else bounded subset (by address)
    ap.add_argument("--budget", type=int, default=0)    # 0 = off; else ~K active frags, stride-spread (F4)
    ap.add_argument("--tag", default=None)              # output naming: a_star_<tag>.dll / cycle_report_<tag>.json
    a = ap.parse_args()
    run_member(a.member, a.plan, a.min_pass_rate, a.limit, a.budget, a.tag)


if __name__ == "__main__":
    main()
