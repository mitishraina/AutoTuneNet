"""Display names and orderings shared by every report artefact."""

METHOD_LABELS = {
    "autotunenet": "AutoTuneNet",
    # v1.2 ablation variants (ablation.yaml)
    "autotunenet_progress": "AutoTuneNet · progress score",
    "autotunenet_window": "AutoTuneNet · last 4 trials",
    "autotunenet_spike": "AutoTuneNet · divergence guard",
    "autotunenet_best": "AutoTuneNet · best weights",
    "autotunenet_inferred": "AutoTuneNet · inferred range",
    "autotunenet_no_warmup": "AutoTuneNet · no warmup",
    "cosine": "Cosine schedule",
    "plateau": "ReduceLROnPlateau",
    "optuna_tpe": "Optuna TPE",
    "asha": "ASHA",
    "hyperband": "Hyperband",
    "pbt": "PBT",
    "fixed_lr": "Fixed LR",
}
TASK_LABELS = {"mnist": "MNIST", "cifar10": "CIFAR-10", "toy": "Toy"}
SCENARIO_LABELS = {
    "stationary": "stationary",
    "label_noise": "label noise",
    "gradient_noise": "gradient noise",
    "bad_initial_lr": "bad initial LR",
    "lr_x3": "LR 3× too high",
    "lr_x10": "LR 10× too high",
}
METHOD_ORDER = list(METHOD_LABELS)          # fixed_lr last: it is the baseline row
SCENARIO_ORDER = list(SCENARIO_LABELS)
BASELINE = "fixed_lr"


def label(mapping, key):
    return mapping.get(key, key)


def ordered(keys, order):
    """Known keys in the preferred order, unknown ones after them alphabetically."""
    known = [k for k in order if k in keys]
    return known + sorted(k for k in keys if k not in order)
