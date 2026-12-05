"""Emit the Алг.2.3 plan Π_a from held-out π_θ (GB meta-selector, Phase E).

For a target corpus member, refit GB on the LOMO fold that holds it out, predict per-fragment
strategy probabilities over LABEL_ORDER, threshold at ζ → Ω_x. NEVER uses oracle Ω* labels
(circularity). Writes results/plan_<member>.json consumed by src/eval/cycle.py.
"""
import argparse, json, pathlib, sys
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import meta_dataset as md
import meta_learners as ml
import cv
from dataset import LABEL_ORDER, TEST_MEMBERS

RESULTS = pathlib.Path(__file__).resolve().parent.parent / "results"


def omega_from_proba(proba_row, label_order, zeta):
    """Ω_x = { ω : π_θ(x,ω) ≥ ζ }, excluding the null class 'no-op'. Output ordered by label_order."""
    return [s for i, s in enumerate(label_order)
            if s != "no-op" and proba_row[i] >= zeta]


def emit_plan(member, stack="trio", learner="gb", zeta=0.15, seed=0, out_path=None):
    mb = md.assemble(stack)
    frag_omega = None
    for held, tr, te in cv.lomo_folds(mb.groups):
        if held != member:
            continue
        model = ml.LEARNERS[learner](seed).fit(mb.Z[tr], mb.Y[tr])
        proba = model.predict_proba(mb.Z[te])          # n_te × |LABEL_ORDER|
        addrs = [mb.addrs[i] for i in te]
        frag_omega = {addrs[r]: omega_from_proba(proba[r], LABEL_ORDER, zeta)
                      for r in range(len(addrs))}
        break
    if frag_omega is None:
        raise SystemExit(f"member '{member}' is not a held-out TEST_MEMBER {TEST_MEMBERS}")
    out = {"member": member, "stack": stack, "learner": learner, "zeta": zeta,
           "seed": seed, "label_order": LABEL_ORDER, "fragments": frag_omega}
    RESULTS.mkdir(exist_ok=True)
    # --out keeps an ablation plan from overwriting the canonical plan_<member>.json artifact
    dest = pathlib.Path(out_path) if out_path else RESULTS / f"plan_{member}.json"
    dest.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    n_active = sum(1 for v in frag_omega.values() if v)
    n_planned = sum(len(v) for v in frag_omega.values())
    print(f"[plan] {member}: {len(frag_omega)} fragments, {n_active} active, "
          f"{n_planned} planned transformations (learner={learner}, ζ={zeta}) → {dest.name}")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--member", required=True)
    ap.add_argument("--stack", default="trio")
    ap.add_argument("--learner", default="gb")
    ap.add_argument("--zeta", type=float, default=0.15)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    emit_plan(a.member, a.stack, a.learner, a.zeta, a.seed, a.out)


if __name__ == "__main__":
    main()
