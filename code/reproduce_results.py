"""Reproduce all recorded trials with transparent timing-policy sensitivity.
No robot connection or movement. Run from any working directory.
"""
import argparse
import copy
import csv
import json
import subprocess
import sys
from pathlib import Path
import numpy as np
from process import replay, summarize, write_csv, load_events


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out', default='reproduced')
    args = p.parse_args()
    root = Path(__file__).resolve().parents[1]
    dest = Path(args.out).resolve()
    dest.mkdir(parents=True, exist_ok=False)
    cfg = json.loads((root/'config_gap_tolerant.json').read_text())
    with (root/'ground_truth.csv').open(newline='') as f:
        truths = list(csv.DictReader(f))
    strict_truths = []
    audit = []
    for truth in truths:
        name = truth['trial']
        raw = root/'raw'/(name+'.csv')
        rows = load_events(raw)
        times = {k:sorted(float(r['t']) for r in rows if r['kind']==k)
                 for k in ['pos','yaw','bearing']}
        long_gaps = [(a,b) for k in ['pos','yaw']
                     for a,b in zip(times[k],times[k][1:]) if b-a > .25]
        if any(a <= max(times['bearing']) for a,b in long_gaps):
            raise ValueError('Review gap during camera observations: '+name)
        trajectory, _ = replay(raw, cfg, dest/'all_eight'/name)
        passed = not long_gaps
        if passed:
            strict = copy.deepcopy(cfg)
            strict['max_odom_gap_s'] = .25
            strict_trajectory, _ = replay(raw, strict, dest/'strict_subset'/name)
            # Assert changing only the acceptance bound cannot change admitted runs.
            for key in trajectory[-1]:
                np.testing.assert_allclose(trajectory[-1][key], strict_trajectory[-1][key], atol=1e-12,rtol=1e-12)
            strict_truths.append(truth)
        audit.append(dict(trial=name,passes_original_025s=int(passed),
                          gap_count=len(long_gaps),
                          all_long_gaps_after_last_bearing=all(a>max(times['bearing']) for a,b in long_gaps)))
    write_csv(dest/'strict_ground_truth.csv', strict_truths)
    write_csv(dest/'timing_audit.csv', audit)
    summarize(dest/'all_eight', root/'ground_truth.csv', dest/'summary_all_eight')
    summarize(dest/'strict_subset', dest/'strict_ground_truth.csv', dest/'summary_strict_subset')
    subprocess.run([sys.executable,str(root/'code/process.py'),'compare',
                    str(root/'raw/trial_01.csv'),'--config',
                    str(root/'config_gap_tolerant.json'),'--out',
                    str(dest/'optional_comparison')],check=True)


if __name__ == '__main__':
    main()
