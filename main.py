"""
CHAP model: malaria-chap-project

A bayesian model implementation
"""

import json
import pathlib
from datetime import datetime
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from cyclopts import App
import arviz as az
from utils import BayesianModelUtils
from utils.diagnostics import append_run_log, format_summary, summarize_run

DRAWS = 2000
TUNE = 2000
CHAINS = 4
TARGET_ACCEPT = 0.95
MAX_TREE_DEPTH = 10
RUN_LOG = "runs.jsonl"

COVARIATES = [
    "smc_number",
    "rainfall",
    "mean_temperature",
    "rel_humidity",
    "population",
    "area",
    "median_elevation",
]

app = App()


@app.command()
def train(train_data: str, model: str):
    """Train the model on the provided data.

    Parameters
    ----------
    train_data
        Path to the training data CSV file.
    model
        Path where the trained model will be saved.
    """
    print("No training implemented")


@app.command()
def predict(model: str, historic_data: str, future_data: str, out_file: str):
    """Generate predictions using the trained model.

    Parameters
    ----------
    model
        Path to the trained model file.
    historic_data
        Path to historic data CSV file (unused in this simple model).
    future_data
        Path to future climate data CSV file.
    out_file
        Path where predictions will be saved.
    """
    df = pd.read_csv(historic_data)
    data_dict = BayesianModelUtils.load_and_preprocess_training_data(df, 'constants/districts.geojson', COVARIATES)

    meta = {
        'gdf': data_dict['gdf'],
        'location_to_idx': data_dict['location_to_idx'],
        'covariates': data_dict['covariates'],
        'scaler': data_dict['scaler'],
        'n_locations': data_dict['n_locations'],
    }
    training_meta = {
        'training_date_to_idx': data_dict['training_date_to_idx'],
        'training_n_times': data_dict['training_n_times'],
        'n_training_obs': data_dict['n_training_obs'],
    }
    training_df = data_dict['df']
    # Compute adjancency matrix
    adjency_matrix, deg_matrix, gdf_reordered = BayesianModelUtils.compute_adjacency_matrix(meta['gdf'], meta['location_to_idx'])
    # Build and train the model
    max_test_times = 30
    py_mc_model = BayesianModelUtils.build_malaria_model(training_df, meta['covariates'], meta['n_locations'], training_meta['training_n_times'] + max_test_times, adjency_matrix)
    trace = BayesianModelUtils.train_model(
        py_mc_model, draws=DRAWS, tune=TUNE, chains=CHAINS,
        target_accept=TARGET_ACCEPT, max_tree_depth=MAX_TREE_DEPTH,
    )

    # --- Diagnostics + persistence ---------------------------------------
    timestamp = datetime.now().strftime('%Y%m%d-%H%M%S')
    trace_file = f"trace-{timestamp}.nc"
    az.to_netcdf(trace, trace_file)
    print(f"Trace saved to {trace_file}")

    run_config = {
        "draws": DRAWS,
        "tune": TUNE,
        "chains": CHAINS,
        "target_accept": TARGET_ACCEPT,
        "max_tree_depth": MAX_TREE_DEPTH,
    }
    summary = summarize_run(trace, run_config=run_config)
    print(format_summary(summary))

    diag_file = f"trace-{timestamp}.diagnostics.json"
    with open(diag_file, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"Diagnostics written to {diag_file}")

    record = append_run_log(RUN_LOG, summary, trace_file)
    print(f"Run log entry appended to {RUN_LOG} (sha={record['git_sha']})")
    # ----------------------------------------------------------------------

    future_df = pd.read_csv(future_data)
    future_df_prepared = BayesianModelUtils.prepare_prediction_data(future_df, meta['scaler'], meta['location_to_idx'], training_meta['training_date_to_idx'], meta['covariates'])

    future_ppc, future_prediction = BayesianModelUtils.predict_malaria(py_mc_model, meta['covariates'], trace, future_df_prepared)
    future_distribution_matrix = az.extract(future_ppc, group="predictions", var_names=["likelihood"]).values

    output_df = future_df_prepared[['location', 'time_period']]
    output_df['time_period'] = output_df['time_period'].dt.strftime('%Y-%m')
    for s in range(future_distribution_matrix.shape[1]):
        output_df[f'sample_{s}'] = future_distribution_matrix[:, s]

    output_df.to_csv(out_file, index=False)
    print(f"Predictions saved to {out_file}")


def _pair_plot_safe(trace, sigma, level, level_idx, out_path):
    """Plot a sigma-vs-level[idx] pair plot with divergence highlighting.

    The canonical funnel diagnostic: a centred hierarchical parameterization
    pinches into a narrow neck as sigma -> 0; divergences cluster there.
    A log-scale x axis is applied to the sigma marginal so the neck is visible.
    """
    if sigma not in trace.posterior or level not in trace.posterior:
        print(f"  skipped ({sigma}, {level}): not in posterior")
        return

    da = trace.posterior[level]
    extra_dims = [d for d in da.dims if d not in ("chain", "draw")]
    if isinstance(level_idx, int):
        level_idx = (level_idx,)
    if len(level_idx) != len(extra_dims):
        print(f"  skipped ({sigma}, {level}): expected {len(extra_dims)} indices, got {len(level_idx)}")
        return
    coords = {dim: [i] for dim, i in zip(extra_dims, level_idx)}

    try:
        az.plot_pair(
            trace,
            var_names=[sigma, level],
            coords=coords,
            divergences=True,
            kind="scatter",
            marginals=True,
            scatter_kwargs={"alpha": 0.3, "s": 8},
            divergences_kwargs={"color": "red", "marker": "x", "markersize": 6},
        )
        plt.savefig(out_path, dpi=110, bbox_inches="tight")
        plt.close("all")
        print(f"  wrote {out_path}")
    except Exception as e:
        plt.close("all")
        print(f"  pair plot failed for ({sigma}, {level}): {e}")


@app.command()
def diagnose(trace_file: str, out_dir: str = ""):
    """Produce a diagnostic report and plots from a saved trace.

    Parameters
    ----------
    trace_file
        Path to a netCDF trace produced by `predict` (e.g. trace-20260507-...nc).
    out_dir
        Directory for diagnostics output. Defaults to diagnostics/<trace-stem>/.
    """
    trace_path = pathlib.Path(trace_file)
    if not out_dir:
        out_dir = f"diagnostics/{trace_path.stem}"
    out = pathlib.Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    print(f"Loading trace from {trace_file}...")
    trace = az.from_netcdf(trace_file)

    summary = summarize_run(trace)
    text = format_summary(summary)
    print(text)
    (out / "summary.txt").write_text(text)
    (out / "summary.json").write_text(json.dumps(summary, indent=2))

    # --- Pair plots: sigma vs. one representative child level (funnel check)
    print("Pair plots:")
    pair_specs = [
        ("sigma_rw", "temporal_rw", 0),
        ("sigma_seasonal", "seasonal_effect", 0),
        ("sigma_st", "spatiotemporal_effect", (0, 0)),
        ("tau_spatial", "spatial_effect", 0),
    ]
    for sigma, level, idx in pair_specs:
        _pair_plot_safe(trace, sigma, level, idx, out / f"pair_{sigma}.png")

    scalar_params = ["alpha", "tau_spatial", "rho", "sigma_rw", "sigma_seasonal", "sigma_st"]
    existing = [p for p in scalar_params if p in trace.posterior]

    for plot_name, plot_fn in [
        ("trace.png", lambda: az.plot_trace(trace, var_names=existing, divergences="bottom")),
        ("energy.png", lambda: az.plot_energy(trace)),
        ("rank.png", lambda: az.plot_rank(trace, var_names=existing)),
        ("parallel.png", lambda: az.plot_parallel(trace, var_names=existing)),
    ]:
        try:
            plot_fn()
            plt.savefig(out / plot_name, dpi=110, bbox_inches="tight")
            plt.close("all")
            print(f"  wrote {out / plot_name}")
        except Exception as e:
            plt.close("all")
            print(f"  {plot_name} failed: {e}")

    # --- Per-divergence values of all scalar params, for inspection ---
    diverging = np.asarray(trace.sample_stats.diverging.values)
    n_chains, n_draws = diverging.shape
    rows = []
    for c in range(n_chains):
        for d in range(n_draws):
            if diverging[c, d]:
                row = {"chain": int(c), "draw": int(d)}
                for p in existing:
                    row[p] = float(np.asarray(trace.posterior[p].values)[c, d])
                rows.append(row)
    if rows:
        df = pd.DataFrame(rows)
        df.to_csv(out / "divergence_locations.csv", index=False)
        print(f"  wrote {out / 'divergence_locations.csv'} ({len(rows)} divergences)")
    else:
        print("  no divergences in this trace — skipping divergence_locations.csv")

    print(f"\nAll outputs in {out}/")


@app.command()
def diagnose_compare(traces: list[str]):
    """Compare diagnostic metrics across multiple traces, side by side.

    Parameters
    ----------
    traces
        Two or more trace netCDF paths to compare.
    """
    if len(traces) < 2:
        print("Need at least two traces to compare.")
        return

    rows = []
    for tf in traces:
        try:
            t = az.from_netcdf(tf)
        except Exception as e:
            print(f"Failed to load {tf}: {e}")
            continue
        s = summarize_run(t)
        d = s.get("divergences", {})
        bfmi = s.get("bfmi", {})
        conv = s.get("convergence", {})
        funnels = s.get("funnel_scores", {})
        worst_funnel_param = ""
        worst_funnel_pct = 0.0
        for p, fs in funnels.items():
            if fs["div_in_low_decile_fraction"] > worst_funnel_pct:
                worst_funnel_pct = fs["div_in_low_decile_fraction"]
                worst_funnel_param = p
        rows.append({
            "trace": pathlib.Path(tf).name,
            "div%": f"{100 * d.get('fraction', 0):.2f}",
            "div_n": d.get("total"),
            "max_rhat": f"{conv.get('max_rhat'):.4f}" if conv.get("max_rhat") is not None else "n/a",
            "min_ess": f"{conv.get('min_ess_bulk'):.0f}" if conv.get("min_ess_bulk") is not None else "n/a",
            "bfmi_min": f"{bfmi.get('min'):.3f}" if bfmi.get("min") is not None else "n/a",
            "worst_funnel": f"{worst_funnel_param} {100 * worst_funnel_pct:.0f}%" if worst_funnel_param else "n/a",
        })

    if rows:
        df = pd.DataFrame(rows)
        print(df.to_string(index=False))


if __name__ == "__main__":
    app()
