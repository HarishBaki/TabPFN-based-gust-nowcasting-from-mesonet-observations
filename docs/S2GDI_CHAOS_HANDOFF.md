# S2G-DI Integration on Chaos

Run the actual Hybrid case on Chaos, where its saved predictions and GPUs live.
No transfer to DGX, TabPFN refit, or S2G-DI training is needed. Keep forecast/SHAP
code, existing results, and both Python environments unchanged.

## Checkout

The documented Chaos checkout is:

```bash
REPO=/media/harish/Samsung_2TB/ResearchOS/Projects/Active/Wind-gust-nowcasting-from-station-observations-and-TabPFN/git_repos/TabPFN-based-gust-nowcasting-from-mesonet-observations
cd "$REPO"
git status --short --branch
```

If tracked work is dirty or switching would overwrite files, stop and report it;
never reset or discard work. Otherwise:

```bash
git fetch origin
git switch --track origin/s2gdi-integration
git submodule update --init --recursive
git -C external/S2G-DI rev-parse HEAD
```

If the integration branch already exists locally, switch to it and inspect its
divergence before updating; do not blindly replace it. The public submodule must
resolve to `1bf903030a4ab9c30f00dc16dffe2fe721d99f89` (v3.0.0).
The consumer branch also contains the pre-existing absolute temporal SHAP figure
commit; integration itself does not alter the SHAP implementation.

## Separate S2G-DI Environment and Weights

First inspect existing environments. Use an existing compatible Python 3.10
S2G-DI environment if available. Do not install into `gustnow-next` or update a
shared research environment just to run this integration. If a new environment
is necessary, follow the public Linux NVIDIA setup:

```bash
cd "$REPO/external/S2G-DI"
conda env create -f environment.yml
conda env update -n s2gdi -f environment-linux-gpu.yml
conda activate s2gdi
export S2GDI_PYTHON="$(python -c 'import sys; print(sys.executable)')"
python -c 'import torch; print(torch.__version__, torch.cuda.is_available())'
```

Set `S2GDI_PYTHON` to the interpreter's absolute path if using an existing env.
Choose a local cache with adequate disk space (do not assume Nextcloud syncs
large checkpoints). From the public submodule, using that interpreter:

```bash
export HF_HUB_CACHE="$(dirname "$(dirname "$REPO")")/.cache/s2gdi/huggingface"
"$S2GDI_PYTHON" tools/download_checkpoints_from_hf.py \
  --revision 95d473b59247e392ee0447073fbcc8c6ca2c88ad
```

This downloads the full public manifest. Do not pass `--variable i10fg`: the
v3 downloader filter skips the nested URMA model. No Hugging Face upload is
needed. The immutable weights are already public in
`HarishBaki/S2G-DI-checkpoints`. Stats, orography, and the corrected buffered
v2 mask are bundled in the public repository; raw URMA and station catalogs
are not required for this coordinate-based integration.

## Audit Saved Case

From the consumer repo, using `gustnow-next`, inspect these existing files:

```text
results/hybrid__case_20230326_0000/predictions.npz
results/hybrid__case_20230326_0000/run.json
data/derived/datasets/case_20230326_0000.npz
```

Record SHA256 hashes. Verify Hybrid identity, mean [123,72], 123 unique stations,
all 72 zero-based steps, saved coordinate alignment, one initialization, and saved
case configuration. Exporter checks shuffled row alignment and recovers absolute
coordinates from static offsets; do not use those offsets as absolute lat/lon.
Initialization is saved lookback start plus lookback length times five minutes;
valid times are 2023-03-26 00:05 through 06:00 UTC. Use the saved run configuration,
not the current experiment YAML. If the archive is absent or inconsistent,
report it instead of automatically refitting.

## Run and Validate

Use one available GPU. If the machine exposes several, select one currently
available device using CUDA_VISIBLE_DEVICES; do not interrupt another job.
No new scheduler submission is required on a directly accessible Chaos GPU.

```bash
cd "$REPO"
conda activate gustnow-next
python -m pytest -q
python scripts/12_grid_nowcast.py --case hybrid --test case_20230326_0000 \
  --s2gdi-python "$S2GDI_PYTHON" --leads 60 180 360 \
  --output-dir results/gridded/hybrid__case_20230326_0000/smoke
python scripts/12_grid_nowcast.py --case hybrid --test case_20230326_0000 \
  --s2gdi-python "$S2GDI_PYTHON" \
  --output-dir results/gridded/hybrid__case_20230326_0000/20230326T000000
```

Do not reuse existing destinations: the runner refuses overwrites. A successful
run contains stations.nc, gridded_gust.nc, station_report.json, inference.log,
and run.json. Failed runs retain a .pending-* directory with failure.json.
The runner checks public commit, checkpoint/config/static hashes, exact times,
[72,256,288] grid, URMA coordinates, finite nonnegative fields and exterior mask
zeros. It fixes batch size 2 and records input/source/artifact hashes and station
retention. Check 25,492 mask cells and investigate dropped/missing stations.
Repeat the smoke in a new directory and require bit-identical output at matching
batching. Do not compare batch-2 smoke to differently aligned batch groups.

For the observed reference, use a SEPARATE directory:

```bash
python scripts/12_grid_nowcast.py --observed-reference \
  --s2gdi-python "$S2GDI_PYTHON" \
  --output-dir results/gridded/observed_reference__case_20230326_0000/20230326T000000
```

This grids observations, not Hybrid forecasts. Create the planned paired Jupytext
comparison at T+60/180/360 only after actual Hybrid acceptance. Use matched
stations/times/mask/color scales; observed gridding is a reference visualization,
not independent gridded truth. Save figures outside Git in the project directory
`visualizations/s2gdi_integration/` and inspect them.

## Report Back

Update the common project's NEXT_STEPS.md and S2GDI_INTEGRATION_PLAN.md with
archive hashes, consumer/submodule commits, test results, actual Hybrid acceptance,
station counts, repeat check, issues, figure paths and remaining work. Coordinate
edits if Nextcloud state is shared; do not assume a synced Git directory updates
branch pointers safely. Code travels through Git; runtime artifacts stay ignored.
Complete a separate recursive clean-clone test before recommending merge.
Do not merge, tag, release, change upstream selectors, or push artifacts as a side
effect of running the case.

DGX evidence: observed-reference 72-frame runs passed and repeated bit-identically,
all 123 stations retained, corrected mask verified; 47 tests passed/9 skipped.
Actual Hybrid inference and comparison were not run on DGX because its saved
prediction archive was missing. A focused NetCDF test emitted a NumPy extension
compatibility warning despite successful round-trip; investigate separately
without silently modifying research environments.
