# Sampler diagnostics

Tools for monitoring divergences, tree-depth saturation, energy pathology and
convergence across runs, and drilling into where in the posterior they happen.

> Despite the filename, this is a general sampler-health toolkit. Divergences
> are one signal; tree-depth saturation, low BFMI, and high r_hat / low ESS
> are equally important and are all surfaced by the same commands.

## What gets produced when you run `predict`

For each run, `predict` writes three files alongside the trace:

| File | Purpose |
| --- | --- |
| `trace-<ts>.nc` | Full ArviZ `InferenceData` — re-loadable for any later analysis. |
| `trace-<ts>.diagnostics.json` | Structured summary (divergences, BFMI, r_hat, ESS, funnel scores). |
| `runs.jsonl` (appended) | One line per run with config + key metrics + git SHA. |

The terminal output includes a formatted summary block; the same content lives
in the diagnostics JSON.

### Reading the summary

- **Divergences** — anything > 0% means biased posterior estimates. > 1% is
  serious. Check whether they cluster in one chain — uniform across chains
  usually means a model-geometry issue rather than a stuck chain.
- **Tree depth saturation** — the % of post-warmup draws that hit
  `max_tree_depth`. > 50% gets a WARNING. **Crucially, 0 divergences with
  high tree-depth saturation is *not* healthy** — it means NUTS hit its
  trajectory budget before U-turning, so chains move slowly and ESS / r_hat
  collapse instead. See "Tree depth vs. divergences" below.
- **BFMI** — values below ~0.3 mean the energy distribution is pathological;
  expect divergences to follow.
- **r_hat / ESS** — convergence and effective sample size. r_hat > 1.01 or
  ESS < a few hundred is a problem regardless of divergences.
- **Funnel scores** — for each hierarchical sigma, the % of divergences that
  landed in the lowest 10% of that sigma's posterior. ~10% is the null
  expectation. > 30% is a strong signal that the parameter sits in a funnel
  and is a candidate for non-centered reparameterization.

## Drilling in: `diagnose`

```bash
python main.py diagnose trace-20260507-120000.nc
```

Writes plots and CSVs to `diagnostics/<trace-stem>/`:

- `pair_<sigma>.png` — sigma vs. one child level, with divergences as red
  crosses. The canonical funnel view; a triangle pinching toward small sigma
  with crosses concentrated in the neck is the textbook signature.
- `parallel.png` — divergent draws traced across all scalar parameters; look
  for parameter combinations that consistently appear together.
- `trace.png` — chain mixing per parameter, with a divergence rug.
- `energy.png` — marginal vs. transition energy distributions; mismatch ⇒ low BFMI.
- `rank.png` — chain agreement; non-uniform ⇒ mixing problems.
- `divergence_locations.csv` — every divergent draw with all scalar parameter
  values; sort and filter to spot pathological regions.

## Tracking progress: `diagnose-compare`

```bash
python main.py diagnose-compare trace-A.nc trace-B.nc trace-C.nc
```

Side-by-side table of divergence %, max r_hat, min ESS, BFMI min, and the
worst funnel score per trace. Use this after each reparameterization attempt
to confirm the change actually helped before iterating further.

`runs.jsonl` is the same data over time and is `jq`-friendly:

```bash
jq -r '[.timestamp, .git_sha[0:7], .n_divergences, .max_rhat] | @tsv' runs.jsonl
```

## Typical workflow

1. Run `predict`. Read the printed summary block.
2. **If divergences > 0** → run `diagnose <trace>`, open `pair_<worst>.png`,
   and apply a fix (non-centered reparameterization for the flagged sigma,
   tighter prior, or `target_accept` bump).
3. **If divergences = 0 but tree depth saturated** → see next section.
4. Re-run `predict`; `diagnose-compare` the new trace against the previous
   one to confirm the change actually helped before iterating further.

## Tree depth vs. divergences

When the summary shows `Divergences: 0/N` *and* `Tree depth: saturation
≈ 100%`, do **not** read that as a healthy run. The two failures are dual:

- **Divergences** = step size too large for the local curvature; sampler
  blows up.
- **Tree depth saturation** = trajectory needs more leapfrog steps than
  `2^max_tree_depth` to U-turn; sampler gives up before the trajectory
  curls back. Step size is fine, but the trajectory is too long.

Either one means biased / poorly-mixed chains. The funnel score and pair
plots only diagnose the first; for the second you usually need to either
shorten the trajectory by reparameterising (the geometry has flat
directions — long ridges of equal posterior density), or briefly raise
`max_tree_depth` to test whether the problem is geometry or budget.

### Budget-vs-geometry test

If saturation goes away when you raise `max_tree_depth`, the geometry is
fine and you just needed budget. If it stays at 100% at the new ceiling,
the geometry has unbounded flat directions — no finite budget will help
and you must reparameterize. Bump `MAX_TREE_DEPTH` in `main.py` to e.g. 12
and re-run.

Common geometric culprits in this model:

- Centered hierarchical scale on `temporal_rw` and `spatiotemporal_effect`
  (canonical funnel — fix with manual non-centered cumsum-of-normals).
- Lack of identification: `alpha + spatial + temporal + seasonal +
  spatiotemporal` has flat ridges since each component can absorb a
  constant. Add sum-to-zero / `ZeroSumNormal` constraints.
- Poisson likelihood on overdispersed counts forces random effects to
  extremes; switch to NegativeBinomial.

## Examples

### Example 1 — a healthy-ish run (synthetic)

```
Divergences: 12/2000 (0.60%)
  per-chain: [3, 4, 3, 2]

BFMI: min=0.81, per-chain=[0.83, 0.81, 0.85, 0.82]

Convergence:
  max r_hat   = 1.0102 (sigma_st)
  min ess_bulk = 412 (spatiotemporal_effect[5, 38])

Tree depth: max=9, mean=7.31, saturation=0.0%

Funnel scores (% of divergences in lowest decile of sigma; ~10% = unrelated):
     sigma_rw:  16.7%  (posterior mean=0.211)
     sigma_seasonal:  8.3%  (posterior mean=0.286)
  !! sigma_st:  58.3%  (posterior mean=0.041)
     tau_spatial: 25.0%  (posterior mean=1.842)
```

Reading: low divergence rate, BFMI fine, r_hat near 1, no depth issue. The
`!!` next to `sigma_st` says: ~6× more divergences than chance landed in
the bottom decile of `sigma_st` — classic funnel. Open
`diagnostics/<trace>/pair_sigma_st.png` to confirm and reparameterize that
random walk.

### Example 2 — the 4-run depth investigation on this repo's malaria model

A real session diagnosing what looked like "divergence problems":

```
$ python main.py diagnose-compare \
    trace-A.nc trace-B.nc trace-C.nc trace-D.nc

                trace  div%  div_n  max_rhat  min_ess  bfmi_min  worst_funnel
           trace-A.nc  0.00      0    2.4500        3     0.566           n/a
           trace-B.nc  0.00      0    2.4900        2     0.594           n/a
           trace-C.nc  0.00      0    2.4900        2     0.547           n/a
           trace-D.nc  0.00      0    2.4200        2     0.468           n/a
```

| trace | tune | draws | target_accept | max_tree_depth |
|---|---|---|---|---|
| A | 300 | 300 | 0.9 | 10 |
| B | 300 | 300 | 0.6 | 10 |
| C | 1000 | 500 | 0.9 | 10 |
| D | 1000 | 500 | 0.9 | **12** |

All four runs report 0 divergences — but the per-trace `summary.txt` shows
tree-depth saturation = 100% in every one. Bumping `max_tree_depth` from
10 to 12 (a 4× trajectory budget) didn't change anything: depth still
saturated at 12, ESS still 2, r_hat still ~2.4. That is the
budget-vs-geometry test, and it returned a verdict: **geometry, not
budget**. The model's posterior has flat ridges that no finite trajectory
can traverse.

Without the tree-depth diagnostic, all four runs would look "fine" (no
divergences printed). The tooling caught what divergence-only monitoring
would have missed.

## Tuning knobs in `main.py`

```python
DRAWS = 2000
TUNE = 2000
CHAINS = 4
TARGET_ACCEPT = 0.95
MAX_TREE_DEPTH = 10   # raise to 12 for the budget-vs-geometry test
```

`MAX_TREE_DEPTH` is passed through to numpyro NUTS via
`nuts_sampler_kwargs={"nuts_kwargs": {"max_tree_depth": ...}}`. Each +1
roughly doubles per-draw runtime when saturation is high, so use sparingly.
