import optuna
def clean(x): return x
PENALTIES = ("gamma", "reg_alpha", "reg_lambda")

WIDE_SPACE = {
    "n_estimators": [50, 2000], "max_depth": [1, 10],
    "learning_rate": [0.001, 0.3], "min_child_weight": [0.001, 30.0],
    "gamma": [0.0, 10.0], "reg_alpha": [0.0, 30.0],
    "reg_lambda": [0.0, 50.0], "subsample": [0.4, 1.0],
    "colsample_bytree": [0.33, 1.0], "max_bin": [64, 128, 256],
}

def canonical(params):
    p = dict(n_estimators=100,max_depth=6,learning_rate=.3,min_child_weight=1.,gamma=0.,reg_alpha=0.,reg_lambda=1.,subsample=1.,colsample_bytree=1.,max_bin=256) | dict(params)
    p.setdefault("max_bin", 256)
    return clean(p)

def wide_anchors(INITIAL_PARAMS, GRID_PARAMS):
    p = canonical(INITIAL_PARAMS)
    return [
        ("inherited51", p),
        ("default", canonical(dict(n_estimators=100,max_depth=6,learning_rate=.3,min_child_weight=1.,gamma=0.,reg_alpha=0.,reg_lambda=1.,subsample=1.,colsample_bytree=1.))),
        ("historical_grid", canonical(GRID_PARAMS)),
        ("shallow_regularized", {**p, "n_estimators": 600, "max_depth": 2,
          "learning_rate": 0.025, "min_child_weight": 5.0, "gamma": 0.0,
          "reg_alpha": 0.5, "reg_lambda": 5.0}),
        ("stump_additive", {**p, "n_estimators": 1000, "max_depth": 1,
          "learning_rate": 0.02, "min_child_weight": 1.0, "gamma": 0.0,
          "reg_alpha": 0.0, "reg_lambda": 1.0, "subsample": 1.0,
          "colsample_bytree": 1.0}),
        ("depth3_unbagged", {**p, "n_estimators": 400, "max_depth": 3,
          "learning_rate": 0.03, "min_child_weight": 1.0, "gamma": 0.0,
          "reg_alpha": 0.0, "reg_lambda": 1.0, "subsample": 1.0,
          "colsample_bytree": 1.0}),
        ("slow_regularized", {**p, "n_estimators": 1500, "max_depth": 3,
          "learning_rate": 0.008, "min_child_weight": 10.0, "gamma": 0.1,
          "reg_lambda": 5.0}),
        ("inherited_without_gamma", {**p, "gamma": 0.0}),
    ]

def suggest(trial, space):
    p = {
        "n_estimators": trial.suggest_int("n_estimators", *space["n_estimators"], log=True),
        "max_depth": trial.suggest_int("max_depth", *space["max_depth"]),
        "learning_rate": trial.suggest_float("learning_rate", *space["learning_rate"], log=True),
        "min_child_weight": trial.suggest_float("min_child_weight", *space["min_child_weight"], log=True),
        "subsample": trial.suggest_float("subsample", *space["subsample"]),
        "colsample_bytree": trial.suggest_float("colsample_bytree", *space["colsample_bytree"]),
        "max_bin": trial.suggest_categorical("max_bin", space["max_bin"]),
    }
    for key in PENALTIES:
        zero = trial.suggest_categorical(key + "_zero", [False, True])
        value = trial.suggest_float(key + "_positive", 1e-8, space[key][1], log=True)
        p[key] = 0.0 if zero else value
    return canonical(p)

def frozen_trial(row, space):
    """Represent an exact evaluated anchor without clipping its parameters.

    A refinement anchor may be outside the local TPE bounds. Its own numerical
    distribution is expanded to contain its exact value. Subsequent TPE trials
    still sample only the fixed local bounds in the stage protocol. Float/int
    distribution bounds can differ between Optuna trials; categorical supports
    and logarithmic flags remain fixed.
    """
    p = row["params"]
    params = {}
    distributions = {}
    for name in ("n_estimators", "max_depth", "learning_rate", "min_child_weight",
                 "subsample", "colsample_bytree"):
        v = p[name]
        low, high = space[name]
        low, high = min(low, v), max(high, v)
        params[name] = v
        if name in ("n_estimators", "max_depth"):
            distributions[name] = optuna.distributions.IntDistribution(
                int(low), int(high), log=name == "n_estimators")
        else:
            distributions[name] = optuna.distributions.FloatDistribution(
                float(low), float(high), log=name in ("learning_rate", "min_child_weight"))
    params["max_bin"] = p["max_bin"]
    distributions["max_bin"] = optuna.distributions.CategoricalDistribution(space["max_bin"])
    for name in PENALTIES:
        z = p[name] == 0.0
        value = 1e-8 if z else p[name]
        params[name + "_zero"] = z
        params[name + "_positive"] = value
        distributions[name + "_zero"] = optuna.distributions.CategoricalDistribution([False, True])
        distributions[name + "_positive"] = optuna.distributions.FloatDistribution(
            min(1e-8, value), max(space[name][1], value), log=True)
    return optuna.trial.create_trial(
        params=params, distributions=distributions, value=row["mean_cv_auc"],
        state=optuna.trial.TrialState.COMPLETE,
        user_attrs={"candidate": row["candidate"], "entry_kind": "anchor",
                    "model_params": row["params"]})
