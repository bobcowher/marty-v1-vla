"""Summarize a log_rollouts.py trace: is the arm stalled, oscillating, or moving at the end of failed rollouts?"""
import sys

import numpy as np

d = np.load(sys.argv[1])
window = 100
for label, want in (("success", True), ("fail", False)):
    idx = [i for i, s in enumerate(d["success"]) if bool(s) == want]
    print(f"\n{label}: {len(idx)} rollouts, steps {[len(d[f'actions_{i}']) for i in idx]}")
    for i in idx:
        arm = d[f"actions_{i}"][:, :7]
        q = d[f"joints_{i}"][:, :7]
        a, dq = arm[-window:], np.abs(np.diff(q[-window:], axis=0))
        net = np.abs(q[-1] - q[-min(window, len(q))]).max()
        print(f"  {i:2} last{window}: mean|a|={np.abs(a).mean():.3f} max|a|={np.abs(a).max():.3f} "
              f"still(all|a|<.05)={np.all(np.abs(a) < .05, axis=1).mean():.2f} "
              f"|mean a|={np.abs(a.mean(axis=0)).mean():.3f} joint_step={dq.mean():.5f} net_move={net:.3f} "
              f"grip={d[f'actions_{i}'][-window:, 7:].mean():+.2f}")
