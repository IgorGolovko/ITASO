"""Single-entry adaptive obfuscator for an ARBITRARY .NET assembly: fragmentize → live infer_plan →
Q-gated cycle (Алг.2.3, static gate) → out.dll + report.json. Python-core deployment path (Feature G)."""
import argparse, json, pathlib, shutil, sys
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))            # src/eval
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent / "models")) # models
import oracle, cycle
import infer_plan


def obfuscate(in_dll, out_dll, zeta=None, work=None):
    in_dll = pathlib.Path(in_dll); out_dll = pathlib.Path(out_dll)
    work = pathlib.Path(work) if work else oracle.WORK
    work.mkdir(parents=True, exist_ok=True)
    a0 = work / f"a0_deploy_{in_dll.stem}.dll"; shutil.copy(in_dll, a0)
    # baseline must load
    if oracle.run("dotnet", oracle.OBF, "staticgate", "--in", a0).returncode != 0:
        raise SystemExit(f"input assembly {in_dll.name} does not load (static gate)")
    plan_doc = infer_plan.infer(a0, zeta=zeta)
    plan = plan_doc["fragments"]
    frags = infer_plan.fragmentize(a0)
    ops = cycle.DeployOps(in_dll.stem, a0, work)
    rep = cycle.run_cycle(frags, plan, ops)
    shutil.copy(ops.a, out_dll)
    warnings = ["static-only gate: runtime-semantic regressions are NOT verified; re-run with a test "
                "suite or validate the output before shipping."]
    if plan_doc["oov"]["template_oov_frac"] > 0.2 or plan_doc["oov"]["unk_token_frac"] > 0.3:
        warnings.append(f"high OOV vs training corpus (oov={plan_doc['oov']}): model is extrapolating; "
                        f"plan quality may be degraded.")
    rep["meta"] = {"input": in_dll.name, "output": out_dll.name, "gate": "static-only",
                   "zeta": plan_doc["zeta"], "oov": plan_doc["oov"], "warnings": warnings,
                   "corpus_hash": plan_doc["corpus_hash"]}
    (out_dll.parent / f"report_{out_dll.stem}.json").write_text(
        json.dumps(rep, indent=2, ensure_ascii=False), encoding="utf-8")
    cov = rep["coverage"]
    print(f"[obfuscate] {in_dll.name} → {out_dll.name} "
          f"accepted={cov['n_accepted']}/{cov['n_candidates']} pass_rate={cov['candidate_pass_rate']}")
    for w in warnings:
        print(f"[warn] {w}")
    return rep


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="in_dll", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--zeta", type=float, default=None)
    a = ap.parse_args()
    obfuscate(a.in_dll, a.out, zeta=a.zeta)


if __name__ == "__main__":
    main()
