"""Tail-targeted oversampling for the rot0 ablation train split (attempt 4).

Hypothesis test: the strongest-|k| keystone quartile mean-regresses because it is
DATA-STARVED (~13% of the set). This script oversamples strong-keystone training
samples with NO loss change: every sample with |k| >= 0.05 gets 2 extra copies
appended (3x weight).

k = 2*(top_w - bot_w) / (top_w + bot_w), with top_w = |TL-TR|, bot_w = |BL-BR|
(Euclidean, on the kp-1 x/y percent coordinates in physical [TL,TR,BL,BR] order).

Writes:
  data/splits/letterbox_rot0over_train.json  (oversampled train)
  data/splits/letterbox_rot0over_val.json    (exact copy of letterbox_rot0_val.json,
                                              unweighted so model selection stays
                                              on the natural distribution)

Val/test of the original split are left untouched.
"""
import copy
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SPLITS = ROOT / "data" / "splits"
TRAIN_IN = SPLITS / "letterbox_rot0_train.json"
VAL_IN = SPLITS / "letterbox_rot0_val.json"
TRAIN_OUT = SPLITS / "letterbox_rot0over_train.json"
VAL_OUT = SPLITS / "letterbox_rot0over_val.json"

THRESH = 0.05   # |k| threshold for 3x oversampling
EXTRA = 2       # extra copies per duplicated sample

# |k| histogram bins (before/after)
BINS = [0.0, 0.02, 0.05, 0.10, 0.20, 0.40, float("inf")]
BIN_LABELS = ["0-0.02", "0.02-0.05", "0.05-0.10", "0.10-0.20", "0.20-0.40", ">=0.40"]


def keystone(sample):
    kp = sample["kp-1"]
    tl, tr, bl, br = kp[0], kp[1], kp[2], kp[3]
    top_w = math.hypot(tr["x"] - tl["x"], tr["y"] - tl["y"])
    bot_w = math.hypot(br["x"] - bl["x"], br["y"] - bl["y"])
    return 2.0 * (top_w - bot_w) / (top_w + bot_w)


def hist(ks):
    counts = [0] * len(BIN_LABELS)
    for k in ks:
        ak = abs(k)
        for i in range(len(BIN_LABELS)):
            if BINS[i] <= ak < BINS[i + 1]:
                counts[i] += 1
                break
    return counts


def main():
    with open(TRAIN_IN, encoding="utf-8") as f:
        train = json.load(f)
    with open(VAL_IN, encoding="utf-8") as f:
        val = json.load(f)

    ks = [keystone(s) for s in train]
    n0 = len(train)

    out = []
    n_dup = 0
    for s, k in zip(train, ks):
        out.append(s)
        if abs(k) >= THRESH:
            for _ in range(EXTRA):
                out.append(copy.deepcopy(s))
            n_dup += 1

    ks_after = [keystone(s) for s in out]

    print(f"original count      : {n0}")
    print(f"duplicated count    : {n_dup} samples with |k| >= {THRESH} (x{1 + EXTRA})")
    print(f"new total           : {len(out)}")
    print(f"mean |k| before/after: {sum(abs(k) for k in ks)/n0:.4f} -> "
          f"{sum(abs(k) for k in ks_after)/len(ks_after):.4f}")
    print(f"|k| distribution (bin: before -> after):")
    hb, ha = hist(ks), hist(ks_after)
    for label, b, a in zip(BIN_LABELS, hb, ha):
        pb = 100.0 * b / n0
        pa = 100.0 * a / len(ks_after)
        print(f"  {label:>10}: {b:4d} ({pb:5.1f}%) -> {a:4d} ({pa:5.1f}%)")

    with open(TRAIN_OUT, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False)
    with open(VAL_OUT, "w", encoding="utf-8") as f:
        json.dump(val, f, ensure_ascii=False)

    print(f"wrote {TRAIN_OUT.relative_to(ROOT)} ({len(out)} samples)")
    print(f"wrote {VAL_OUT.relative_to(ROOT)} (copy of {VAL_IN.name}, {len(val)} samples)")


if __name__ == "__main__":
    main()
