#!/usr/bin/env python3
"""Compare per-step logit dumps produced by `llm generate --dump-logits`.

Each line is: <token_id> <vocab logits, %.7e>.  The reference is argv[1].
Reports, per file: relative L2 error over all steps, max |absolute| error,
first step where the argmax differs, and — for that step and every step — the
top-2 gap in the reference, which is what decides whether an argmax flip is a
near-tie or a real disagreement.
"""
import sys
import numpy as np

def load(path):
    ids, rows = [], []
    with open(path) as f:
        for line in f:
            parts = line.split()
            if not parts:
                continue
            ids.append(int(parts[0]))
            rows.append(np.array(parts[1:], dtype=np.float64))
    return np.array(ids), np.stack(rows)

ref_path = sys.argv[1]
rid, R = load(ref_path)
print(f"reference {ref_path}: {R.shape[0]} steps x {R.shape[1]} logits")
# reference top-2 gap per step
srt = np.sort(R, axis=1)
gap = srt[:, -1] - srt[:, -2]
gscale = np.abs(R).max(axis=1)
print(f"  reference top-2 gap: min {gap.min():.4f}  median {np.median(gap):.4f}  "
      f"max {gap.max():.4f}   (as frac of |logit|max: min {(gap/gscale).min():.3e})")
print()
for path in sys.argv[2:]:
    cid, C = load(path)
    # Only the prefix over which the two runs saw the SAME context is
    # comparable: once the sampled token differs, step k+1 onward is a different
    # forward pass on a different prefix, and its logit difference measures the
    # divergence, not the kernel.  So compare steps 0 .. first flip inclusive.
    nfull = min(R.shape[0], C.shape[0])
    ra_all, ca_all = R[:nfull].argmax(axis=1), C[:nfull].argmax(axis=1)
    flips = np.nonzero(ra_all != ca_all)[0]
    n = (int(flips[0]) + 1) if len(flips) else nfull
    r, c = R[:n], C[:n]
    num = np.sqrt(((c - r) ** 2).sum())
    den = np.sqrt((r ** 2).sum())
    maxabs = np.abs(c - r).max()
    # per-step relative L2
    per = np.sqrt(((c - r) ** 2).sum(axis=1)) / np.sqrt((r ** 2).sum(axis=1))
    ra, ca = ra_all[:n], ca_all[:n]
    diff = np.nonzero(ra != ca)[0]
    first = int(diff[0]) if len(diff) else None
    print(f"  full-run argmax     : {nfull - len(flips)}/{nfull} (contaminated after the first flip)")
    print(f"{path}")
    print(f"  comparable steps    : {n} of {nfull}  (same-context prefix)")
    print(f"  rel L2 (all steps)  : {num/den:.4e}")
    print(f"  rel L2 per step     : min {per.min():.3e}  median {np.median(per):.3e}  max {per.max():.3e}")
    print(f"  max abs logit error : {maxabs:.4e}   (|logit|max {np.abs(r).max():.3f})")
    print(f"  argmax agreement    : {n - len(diff)}/{n} steps")
    if first is not None:
        g = gap[first]
        e = np.abs(c[first] - r[first]).max()
        print(f"  first argmax flip   : step {first}: ref {ra[first]} -> got {ca[first]}")
        print(f"    ref top-2 gap at that step : {g:.5f}")
        print(f"    our max logit error there  : {e:.5f}")
        print(f"    gap / error                : {g/e:.3f}   "
              f"({'NEAR-TIE: error exceeds the gap' if g < e else 'gap exceeds error'})")
        top = np.argsort(r[first])[::-1][:4]
        print(f"    ref top-4 logits : " + ", ".join(f"{int(t)}:{r[first][t]:.4f}" for t in top))
        print(f"    ours at those    : " + ", ".join(f"{int(t)}:{c[first][t]:.4f}" for t in top))
    print()
