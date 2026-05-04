#!/usr/bin/env python3
# SPDX-License-Identifier: CC-BY-NC-4.0
"""Extract rhythm bouts from mitdb .atr aux_note rhythm-change markers.

mitdb annotations include rhythm-change events ("(AFIB", "(N", "(B", etc.)
embedded in the same .atr file as the per-beat labels. We parse the
aux_note field at each annotation, map to the LTAF rhythm taxonomy, and
write `data/mitdb/training/<rid>_rhythms.parquet`.

Mapping (mitdb → LTAF taxonomy):
  (N    → NSR    (normal sinus)
  (B    → B      (ventricular bigeminy)
  (AB   → AB     (atrial bigeminy)
  (AFIB → AFIB
  (SVTA → SVTA   (supraventricular tachyarrhythmia)
  (J    → SVTA   (nodal/junctional)
  Others (P, PREX, AFL, T, VT, IVR, NOD, BII, ...) → dropped (not in
  our LTAF 6-class taxonomy).

Usage:
    .venv/bin/python scripts/extract_mitdb_rhythms.py
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import wfdb


RAW = Path("data/mitdb/raw")
TRAIN = Path("data/mitdb/training")
SOURCE_HZ = 360
TARGET_HZ = 128

RHYTHM_MAP = {
    "(N": "NSR",
    "(B": "B",
    "(AB": "AB",
    "(AFIB": "AFIB",
    "(SVTA": "SVTA",
    "(J": "SVTA",  # nodal/junctional → maps to SVTA in LTAF taxonomy
}


def extract(rid: str) -> tuple[bool, dict]:
    out = TRAIN / f"{rid}_rhythms.parquet"
    try:
        # Need total samples to bound the last bout.
        rec = wfdb.rdheader(str(RAW / rid))
        n_total_native = int(rec.sig_len)
        ann = wfdb.rdann(str(RAW / rid), "atr")
    except Exception as e:
        return False, {"error": str(e)}

    # Convert annotation samples to TARGET_HZ index.
    samp_native = np.array(ann.sample, dtype=np.int64)
    samp = (samp_native * TARGET_HZ // SOURCE_HZ).astype(np.int64)
    aux = ann.aux_note
    n_total = int(n_total_native * TARGET_HZ // SOURCE_HZ)

    bouts = []
    cur_label = None
    cur_start = 0
    for s, a in zip(samp, aux):
        a = (a or "").strip().rstrip("\x00")
        if not a or not a.startswith("("):
            continue
        mapped = RHYTHM_MAP.get(a)
        # Close the current bout (mapped or unknown).
        if cur_label is not None:
            bouts.append((cur_start, int(s), cur_label))
        cur_label = mapped
        cur_start = int(s)
    if cur_label is not None:
        bouts.append((cur_start, n_total, cur_label))
    # Drop unknown/dropped rhythms.
    bouts = [b for b in bouts if b[2] is not None]

    if not bouts:
        return False, {"n_bouts": 0}

    df = pd.DataFrame({
        "participant_id": [rid] * len(bouts),
        "record_id": [rid] * len(bouts),
        "source_hz": [TARGET_HZ] * len(bouts),
        "start_sample": [b[0] for b in bouts],
        "end_sample": [b[1] for b in bouts],
        "activity": [b[2] for b in bouts],
        "duration_samples": [b[1] - b[0] for b in bouts],
    })
    df.to_parquet(out)
    counts = df["activity"].value_counts().to_dict()
    return True, counts


def main():
    TRAIN.mkdir(parents=True, exist_ok=True)
    rids = sorted([p.stem for p in RAW.glob("*.hea")])
    print(f"mitdb: {len(rids)} records")
    totals = {}
    for rid in rids:
        ok, info = extract(rid)
        if not ok:
            print(f"  {rid}: skip ({info})")
            continue
        for k, v in info.items():
            totals[k] = totals.get(k, 0) + v
    print(f"\nTotal bouts by class: {totals}")


if __name__ == "__main__":
    main()
