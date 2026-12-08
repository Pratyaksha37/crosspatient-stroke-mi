from sklearn.model_selection import GridSearchCV, ParameterGrid, RandomizedSearchCV

from src.evaluation.nested_validation import inner_splits


def parameter_grid(spec, config, mode, n_channels):
    if not spec.get("tuned", True):
        return [{}]
    e = config["experiments"]
    grid = {}
    if spec["classifier"] == "lda":
        grid["classifier__shrinkage"] = ["auto", 0.1]
    else:
        grid["classifier__C"] = e["quick_c" if mode == "quick" else "full_c"]
    if mode == "full":
        if spec["features"] in {"csp", "fbcsp"}:
            grid["features__n_components"] = sorted({min(v, n_channels) for v in [4, 6]})
            grid["features__reg"] = ["oas", "ledoit_wolf"]
        else:
            grid["features__covariance__estimator"] = ["oas", "lwf"]
        if spec["selection"] != "none":
            grid["select__k"] = e["selection_k"]
        if spec["classifier"] == "rbf_svm":
            grid["classifier__gamma"] = ["scale", 0.01]
        if spec["classifier"] == "logistic":
            grid["classifier__penalty"] = ["l1", "l2"]
    return [grid]


def tune(pipeline, X, y, groups, spec, config, mode):
    cv = inner_splits(y, groups, config["experiments"]["inner_splits"])
    grids = parameter_grid(spec, config, mode, X.shape[1])
    common = dict(
        scoring="balanced_accuracy",
        cv=cv,
        n_jobs=config["experiments"]["n_jobs"],
        pre_dispatch="n_jobs",
        error_score="raise",
        refit=True,
        return_train_score=False,
    )
    if mode == "full":
        search = RandomizedSearchCV(
            pipeline,
            grids,
            n_iter=min(config["experiments"]["full_candidates"], len(ParameterGrid(grids))),
            random_state=config["experiments"]["seed"],
            **common,
        )
    else:
        search = GridSearchCV(pipeline, grids, **common)
    search.fit(X, y)
    return search
