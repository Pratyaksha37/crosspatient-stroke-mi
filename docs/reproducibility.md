# Reproducibility

1. Use Python 3.11 and the frozen requirements.lock.txt. Install the project editable with `python -m pip install --no-deps -e .`.
2. Validate YAML, then run tests and Ruff. Keep full logs in experiments/logs.
3. Run synthetic QUICK to verify software independently of network access.
4. Inspect `python -m src.data.loader --metadata-only`, then download and validate actual QUICK recordings.
5. Run the predeclared FULL suite without changing settings based on outer-test performance. Preserve exact source, requirements, configuration and dataset provenance.
6. Inspect completion.json. Every expected subject must have exactly one outer fold and each trial one prediction per method. A partial run is not a complete research result.
7. Repeat the same command with --resume only when data, code, mode, versions and settings match. Code/data hashes form the run identity. Changing a parameter creates a new run rather than silently overwriting.
8. Launch Streamlit with `python -m streamlit run app/streamlit_app.py`. Choose a saved run and model; only the excluded patient can be replayed.

Fixed seeds control synthetic data, mutual information, classifiers and randomized candidate selection. Numeric results can still differ slightly with BLAS/platform changes. Training uses one BLAS thread to reduce oversubscription; `n_jobs` controls search concurrency. Results store timings as measurements, so wall times are not expected to be identical.

The default data path is local ignored data/. Epoch caching avoids repeated parsing. In-memory float32 caches reuse fixed per-trial band filtering during one experiment run; they are derived solely from each individual trial, never from labels, groups or population statistics. Caches contain aligned X/y/groups and provenance. Local EDF SHA256 values detect exact duplicates across included subjects. Model loading checks exact scientific package versions and the runtime Python version. Inference rejects shape, sampling rate and channel-order mismatches. Load only trusted joblib artifacts.

Notebook files are optional guided entry points and deliberately have no saved experimental outputs. Execute from an installed editable environment. They use source modules and cannot be used to bypass group-aware final evaluation.
