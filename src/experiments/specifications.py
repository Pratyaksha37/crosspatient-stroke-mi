def specifications(which="all") -> list[dict]:
    specs = []

    def add(
        experiment,
        name,
        features="csp",
        classifier="lda",
        band="combined",
        selection="none",
        tuned=False,
    ):
        specs.append(
            dict(
                experiment=experiment,
                name=name,
                features=features,
                classifier=classifier,
                band=band,
                selection=selection,
                tuned=tuned,
                k=4,
            )
        )

    for classifier in ["lda", "logistic", "linear_svm", "rbf_svm"]:
        add("baseline", f"csp_{classifier}", classifier=classifier)
    for band in ["mu", "beta", "combined"]:
        add("frequency", f"band_{band}", band=band)
    for family in ["csp", "fbcsp", "riemannian"]:
        add("feature", f"features_{family}", features=family, classifier="logistic")
    for selector in ["none", "anova", "mi", "l1", "model"]:
        add(
            "selection",
            f"selection_{selector}",
            features="fbcsp",
            classifier="logistic",
            selection=selector,
        )
    for tuned in [False, True]:
        add(
            "tuning",
            f"tuning_{'nested' if tuned else 'default'}",
            classifier="logistic",
            tuned=tuned,
        )
    return specs if which == "all" else [s for s in specs if s["experiment"] == which]
