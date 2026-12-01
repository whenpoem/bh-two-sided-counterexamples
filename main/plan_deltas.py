"""Choose per-segment steps for cert_arb.py from a coarse calibration pair (lower and mid runs with the same step and
chunk size).  The lower-bound loss of segment s is modelled as l_s * delta_s; minimising the number of cells
sum L_s/delta_s subject to sum l_s delta_s = T gives delta_s proportional to sqrt(L_s / l_s).  The choice of steps
affects only the size of the bound, never its validity.
usage: python plan_deltas.py lower.chk mid.chk K m1 q mu b Ymax delta_coarse target_loss_over_q cap out.json"""
import json
import math
import sys
from fractions import Fraction

from cert_arb import Setup


def per_segment(path):
    out = {}
    with open(path, encoding="utf-8") as f:
        lines = f.read().splitlines()
    for ln in lines[1:]:
        try:
            r = json.loads(ln)
        except Exception:
            continue
        out.setdefault(r["s"], []).append(float.fromhex(r["v"]))
    return {s: math.fsum(v) for s, v in out.items()}


def main():
    lo_path, mid_path = sys.argv[1], sys.argv[2]
    K, m1, q, mu, b, Ymax, dc, tgt, cap, outp = (int(sys.argv[3]), int(sys.argv[4]), sys.argv[5], sys.argv[6], sys.argv[7],
                                                 float(sys.argv[8]), float(sys.argv[9]), float(sys.argv[10]),
                                                 float(sys.argv[11]), sys.argv[12])
    P = dict(K=K, m1=m1, q=q, mu=mu, b=b, delta=dc, Ymax=Ymax, mode="lower", prec=80, chunk=8)
    if len(sys.argv) > 13:  # optional: the --split value used in the calibration runs
        P["split"] = float(sys.argv[13])
    S = Setup(P)
    lo, mi = per_segment(lo_path), per_segment(mid_path)
    nseg = len(S.segments)
    assert set(lo) == set(range(nseg)) and set(mi) == set(range(nseg)), "calibration logs incomplete"
    L = [hi - lo_ for lo_, hi, _ in S.segments]
    ell = [max(mi[s] - lo[s], 0.0) / dc for s in range(nseg)]
    T = tgt * float(Fraction(q))
    tot = sum(math.sqrt(Ls * ls) for Ls, ls in zip(L, ell))
    lam = T / tot
    d = []
    for Ls, ls in zip(L, ell):
        ds = cap if ls == 0.0 else lam * math.sqrt(Ls / ls)
        d.append(min(ds, cap, Ls))
    cells = sum(math.ceil(Ls / ds) for Ls, ds in zip(L, d))
    loss = sum(ls * ds for ls, ds in zip(ell, d))
    uni = sum(L) * sum(ell) / T
    print(f"segments={nseg}  coarse loss/q={sum(ell) * dc / float(Fraction(q)):.4e}  predicted loss/q={loss / float(Fraction(q)):.4e}"
          f"  cells={cells}  (uniform step would need {uni:.3e} cells)  min step={min(d):.3e}", flush=True)
    with open(outp, "w", encoding="utf-8") as f:
        json.dump(d, f)


if __name__ == "__main__":
    main()
