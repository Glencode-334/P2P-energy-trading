"""
Bootstrap confidence intervals and significance testing for the three
learned-weight results (consumer, prosumer, trade-reliability). Answers the
question raised but left open in README.md's "Findings" section: is
wc1=1.0 (etc.) a robust result, or a small-sample artifact?

Method: resample the pooled records with replacement (n_boot times), rerun
the *entire* weight-learning pipeline on each resample (including
recomputing any data-derived thresholds, e.g. ip_safe, from that resample --
not reusing the original dataset's threshold, so the resampling properly
propagates into every downstream quantity), and look at the distribution of
learned weights plus how often the learned weights beat the 0.5/0.5 (or
equal-weight) baseline on that same resample.

This is deliberately a simple percentile bootstrap, not a BCa or
studentized bootstrap -- appropriate given how small these sample sizes
already are (adding a more sophisticated bootstrap variant wouldn't make a
14-record sample more informative).
"""

from __future__ import annotations

from typing import Callable

import numpy as np


def bootstrap_pipeline(records: list[dict], pipeline_fn: Callable[[list[dict]], dict],
                        n_boot: int = 1000, seed: int = 0) -> dict:
    """
    records: the full pooled real dataset.
    pipeline_fn: records -> result dict containing the learned weight(s) plus
                 'loss' and 'baseline_loss' (same contract as the
                 optimize_*_weights functions, run end-to-end on the
                 resampled records so any data-derived threshold is also
                 recomputed per-resample).
    Returns per-key bootstrap distributions, percentile CIs, and the
    fraction of resamples where the learned weights beat the baseline
    (a bootstrap-based one-sided significance measure: win_rate close to 1.0
    means the improvement is robust across resamples, not a fluke of the
    original sample).
    """
    rng = np.random.default_rng(seed)
    n = len(records)

    point_estimate = pipeline_fn(records)
    weight_keys = [k for k in point_estimate if k not in ("loss", "baseline_loss", "w_grid", "losses")]

    samples = {k: [] for k in weight_keys}
    wins = 0
    successes = 0
    for b in range(n_boot):
        idx = rng.integers(0, n, size=n)
        resample = [records[i] for i in idx]
        try:
            res = pipeline_fn(resample)
        except Exception:
            continue  # a degenerate resample (e.g. zero variance) -- skip, don't crash the whole run
        successes += 1
        for k in weight_keys:
            samples[k].append(res[k])
        if res["baseline_loss"] > 0 and res["loss"] < res["baseline_loss"]:
            wins += 1

    summary = {"point_estimate": point_estimate, "n_records": n, "n_boot_successful": successes,
               "win_rate": wins / successes if successes else float("nan")}
    for k in weight_keys:
        arr = np.array(samples[k])
        summary[k] = {
            "point": point_estimate[k],
            "boot_mean": float(arr.mean()) if len(arr) else float("nan"),
            "ci_5": float(np.percentile(arr, 5)) if len(arr) else float("nan"),
            "ci_95": float(np.percentile(arr, 95)) if len(arr) else float("nan"),
            "samples": arr,
        }
    return summary
