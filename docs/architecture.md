# Architecture

The root is the requested repository; an extra nested `stroke-rehab-bci/` directory would add no benefit. `src` is an importable Python package matching the requested module commands. `app` is a separate package. Authoritative logic is never in notebooks.

`EEGData` owns X, y, groups, rate, ordered channels, a trial DataFrame and provenance. All arrays align along the first dimension. X is always volts. y=0 means left and y=1 means right. Validation rejects flat/nonfinite signals, duplicate trial IDs and mismatched patient metadata.

Data flows into reusable scikit-learn transformers. Fixed, label-free per-trial filtering and resampling are cached by band to avoid repeating them in every outer fold. CSP/FBCSP/tangent-space transformers, StandardScaler, FeatureSelector and the classifier remain inside each cloned training pipeline. A `RawInferenceModel` attaches the identical fixed preprocessing to every saved fold model. Model factories handle compatible solvers and regularization.

`evaluate` owns one outer loop and writes atomic JSON per successful fold. Models are written only after fit and successful prediction. `run_all` owns deterministic run identity, data caching, logging, command arguments and reports. All comparison commands call this common runner. The all-method suite uses the same data and split function throughout.

Results live in isolated run directories rather than overwriting global CSVs. A completed fold checkpoint is the resume unit; incomplete inner searches restart. Run IDs include source hashes and versions to prevent reusing a model after an implementation change. Changing docs alone does not change the scientific identity. Resuming assumes locally trusted artifacts and a single writer.

Plotting is read-only analysis of actual arrays and out-of-fold outputs. Saved models can generate held-out feature distributions without refitting. Streamlit loads artifacts through cached readers and never calls model.fit. Its simulated SVG fingers close for the predicted side, with reduced-motion support.
