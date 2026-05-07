"""Diagnostics for monitoring and debugging divergences.

Two entry points:
- summarize_run(trace, ...) returns a structured dict of divergence /
  convergence / energy metrics for a single sampling run.
- append_run_log(...) appends one line of run metadata to a JSONL file so
  divergence rates can be tracked across reparameterizations over time.
"""
from __future__ import annotations

import json
import subprocess
from datetime import datetime
from pathlib import Path

import numpy as np
import arviz as az


# Hierarchical sigmas in the malaria model. The funnel-score check assumes
# these are scalar (or low-dim) — extend if the model adds new ones.
HIERARCHICAL_SIGMAS = ["sigma_rw", "sigma_seasonal", "sigma_st", "tau_spatial"]


def summarize_run(trace, run_config: dict | None = None) -> dict:
    """Compute divergence / convergence / energy diagnostics for a trace.

    Returns a JSON-serializable dict. Sections that fail to compute are
    recorded with an "error" key rather than raising — the goal is to never
    let a diagnostic failure mask a sampling run.
    """
    summary: dict = {"timestamp": datetime.now().isoformat()}
    if run_config:
        summary["config"] = dict(run_config)

    diverging = np.asarray(trace.sample_stats.diverging.values)
    summary["divergences"] = {
        "total": int(diverging.sum()),
        "total_draws": int(diverging.size),
        "fraction": float(diverging.sum() / diverging.size),
        "per_chain": [int(x) for x in diverging.sum(axis=1)],
    }

    try:
        bfmi = np.asarray(az.bfmi(trace))
        summary["bfmi"] = {
            "per_chain": [float(x) for x in bfmi],
            "min": float(bfmi.min()),
        }
    except Exception as e:
        summary["bfmi"] = {"error": str(e)}

    try:
        sm = az.summary(trace, kind="diagnostics")
        conv: dict = {}
        if "r_hat" in sm.columns:
            conv["max_rhat"] = float(sm["r_hat"].max())
            conv["max_rhat_param"] = str(sm["r_hat"].idxmax())
        if "ess_bulk" in sm.columns:
            conv["min_ess_bulk"] = float(sm["ess_bulk"].min())
            conv["min_ess_bulk_param"] = str(sm["ess_bulk"].idxmin())
        if "ess_tail" in sm.columns:
            conv["min_ess_tail"] = float(sm["ess_tail"].min())
            conv["min_ess_tail_param"] = str(sm["ess_tail"].idxmin())
        summary["convergence"] = conv
    except Exception as e:
        summary["convergence"] = {"error": str(e)}

    if "tree_depth" in trace.sample_stats:
        td = np.asarray(trace.sample_stats["tree_depth"].values)
        max_td = int(td.max())
        # The sampler's max_treedepth is not stored in stats; treat any draw
        # at the per-run max as a saturation candidate, but only flag if the
        # max is high enough to actually be a saturation (>=10 by convention).
        saturation = float((td >= max_td).mean()) if max_td >= 10 else 0.0
        summary["tree_depth"] = {
            "max": max_td,
            "mean": float(td.mean()),
            "saturation_fraction": saturation,
        }

    # Acceptance rate field name varies by sampler (numpyro vs pymc default).
    for k in ("acceptance_rate", "mean_tree_accept", "accept_prob"):
        if k in trace.sample_stats:
            ar = np.asarray(trace.sample_stats[k].values)
            summary["acceptance"] = {
                "field": k,
                "mean_per_chain": [float(x) for x in ar.mean(axis=1)],
                "min_per_chain": [float(x) for x in ar.min(axis=1)],
            }
            break

    summary["funnel_scores"] = _funnel_scores(trace, diverging)
    return summary


def _funnel_scores(trace, diverging: np.ndarray) -> dict:
    """For each hierarchical sigma, what fraction of divergences land in the
    lowest decile of that sigma's posterior?

    A funnel is the canonical centred-parameterization pathology: as sigma
    shrinks toward 0, the conditional posterior of its children tightens
    sharply, the sampler can't navigate the bottleneck, and divergences
    concentrate there. Under the null (sigma unrelated to divergences)
    you'd expect ~10% of divergences in any decile. Substantially more
    than 10% in the lowest decile is a funnel signature.
    """
    div_flat = diverging.flatten().astype(bool)
    n_div = int(div_flat.sum())
    out: dict = {}
    for p in HIERARCHICAL_SIGMAS:
        if p not in trace.posterior:
            continue
        vals = np.asarray(trace.posterior[p].values)
        if vals.ndim != 2:  # only scalar params handled here
            continue
        flat = vals.flatten()
        threshold = float(np.quantile(flat, 0.1))
        in_low = flat <= threshold
        if n_div == 0:
            div_low = 0
            frac = 0.0
        else:
            div_low = int((div_flat & in_low).sum())
            frac = div_low / n_div
        out[p] = {
            "posterior_mean": float(flat.mean()),
            "p10": threshold,
            "div_in_low_decile": div_low,
            "div_in_low_decile_fraction": frac,
            "expected_under_uniform": 0.1,
        }
    return out


def format_summary(summary: dict) -> str:
    """Render summarize_run() output as human-readable text."""
    lines: list[str] = []
    sep = "=" * 60
    lines.append(sep)
    lines.append("Sampling Diagnostics")
    lines.append(sep)
    if "config" in summary:
        lines.append(f"Config: {summary['config']}")

    d = summary.get("divergences", {})
    lines.append(
        f"\nDivergences: {d.get('total')}/{d.get('total_draws')} "
        f"({100 * d.get('fraction', 0):.2f}%)"
    )
    lines.append(f"  per-chain: {d.get('per_chain')}")

    bfmi = summary.get("bfmi", {})
    if "min" in bfmi:
        per = ", ".join(f"{x:.3f}" for x in bfmi["per_chain"])
        lines.append(f"\nBFMI: min={bfmi['min']:.3f}, per-chain=[{per}]")
        if bfmi["min"] < 0.3:
            lines.append("  WARNING: BFMI < 0.3 indicates pathological energy distribution.")

    conv = summary.get("convergence", {})
    if conv.get("max_rhat") is not None:
        lines.append("\nConvergence:")
        lines.append(f"  max r_hat   = {conv['max_rhat']:.4f} ({conv.get('max_rhat_param')})")
        lines.append(f"  min ess_bulk = {conv['min_ess_bulk']:.0f} ({conv.get('min_ess_bulk_param')})")
        lines.append(f"  min ess_tail = {conv['min_ess_tail']:.0f} ({conv.get('min_ess_tail_param')})")
        if conv["max_rhat"] > 1.01:
            lines.append("  WARNING: r_hat > 1.01 indicates lack of convergence.")

    if "tree_depth" in summary:
        td = summary["tree_depth"]
        lines.append(
            f"\nTree depth: max={td['max']}, mean={td['mean']:.2f}, "
            f"saturation={100 * td['saturation_fraction']:.1f}%"
        )
        if td["saturation_fraction"] > 0.5:
            lines.append(
                "  WARNING: tree depth saturated > 50% of draws. The sampler "
                "is hitting its trajectory budget before U-turning, which "
                "produces poor mixing without triggering divergences. "
                "Consider raising max_treedepth or reparameterizing — "
                "0 divergences here does NOT mean the posterior is healthy."
            )

    if "acceptance" in summary:
        ac = summary["acceptance"]
        per = ", ".join(f"{x:.3f}" for x in ac["mean_per_chain"])
        lines.append(f"\nAcceptance ({ac['field']}): mean per-chain=[{per}]")

    funnels = summary.get("funnel_scores", {})
    if funnels:
        lines.append("\nFunnel scores (% of divergences in lowest decile of sigma; ~10% = unrelated):")
        for p, f in funnels.items():
            marker = "!! " if f["div_in_low_decile_fraction"] > 0.3 else "   "
            lines.append(
                f"  {marker}{p}: {100 * f['div_in_low_decile_fraction']:5.1f}%  "
                f"(posterior mean={f['posterior_mean']:.4f})"
            )

    lines.append(sep)
    return "\n".join(lines)


def get_git_sha() -> str | None:
    try:
        return (
            subprocess.check_output(["git", "rev-parse", "HEAD"], stderr=subprocess.DEVNULL)
            .decode()
            .strip()
        )
    except Exception:
        return None


def append_run_log(
    run_log_path: str | Path,
    summary: dict,
    trace_file: str | Path,
    extra_config: dict | None = None,
) -> dict:
    """Append one line of run metadata to a JSONL file. Returns the record."""
    d = summary.get("divergences", {})
    bfmi = summary.get("bfmi", {})
    conv = summary.get("convergence", {})
    config = dict(summary.get("config", {}))
    if extra_config:
        config.update(extra_config)

    record = {
        "timestamp": summary.get("timestamp"),
        "git_sha": get_git_sha(),
        "trace_file": str(trace_file),
        "draws": config.get("draws"),
        "tune": config.get("tune"),
        "chains": config.get("chains"),
        "target_accept": config.get("target_accept"),
        "n_divergences": d.get("total"),
        "div_fraction": d.get("fraction"),
        "max_rhat": conv.get("max_rhat"),
        "min_ess_bulk": conv.get("min_ess_bulk"),
        "bfmi_min": bfmi.get("min"),
    }
    path = Path(run_log_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as f:
        f.write(json.dumps(record) + "\n")
    return record
