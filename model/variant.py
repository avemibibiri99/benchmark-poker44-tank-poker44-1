"""rocket-r1 "rank" — this miner's identity and tuned hyper-parameters.

Everything that separates this miner from its siblings (r3 consensus-fusion,
r4 trimmed-fusion, r5 power-fusion) lives in this file and in rocket_ensemble.py.
The feature views, the data loader and the promotion guards are shared — the
*model* is not.

r1 in one line: the dragon-0 four components, fused in RANK space — every component
gets an equal vote in the ordering, no matter how confident it is — with the blend
weights fitted by walk-forward.

Why fuse ranks rather than log-odds:
  Rank fusion deliberately discards magnitude. It asks each component only for an
  ordering and then averages those orderings (a weighted Borda count). That throws
  away a confident component's certainty on purpose, and in exchange it stops being
  hostage to any single component's calibration. The reward's 0.75*AP term reads the
  whole ordering, and a component that is well-ranked but poorly-scaled (the
  subspace-averaged DRSE is exactly this — systematically under-confident) contributes
  its full ordering value here instead of being shrunk toward 0.5 the way logit fusion
  shrinks it. That is why r1 carries DRSE at 0.24, the *highest* of the family: rank
  fusion is where its distinct v2-only feature space pays off without its miscalibration
  hurting.

  The cost is real and worth stating: rank fusion saturates at the very top. The top
  few chunks in a batch all sit at rank ~1.0, so the 0.25*recall@fpr<=0.05 term — settled
  entirely at the top of the ranking — gets less separation than logit fusion would give
  it. This is the deliberate opposite bet to r2/r5: if calibration is shaky on the live
  validator distribution, r1 is the safe portfolio leg; if calibration holds, the
  confidence-preserving siblings win the top.

This prior is a hypothesis, not a result. train_rocket.py walk-forward-scores every
candidate in W_GRID on held-out dates and only moves off the prior when the data
pays for it by more than W_SELECT_MARGIN.
"""

# --- published identity (mirrored into the manifest) ------------------------ #
SLUG = "r1"
FAMILY = "rank-fusion"
VERSION = "5.1"
FRAMEWORK = "sklearn-stack+monotone-xgb+pca-mlp+drse/weighted-rank-fusion"
SUMMARY = (
    "Weighted mean of per-chunk percentile ranks over four decorrelated components "
    "across three feature views (phasberg / union / v2). Rank fusion ignores component "
    "calibration and reads only the ordering. Blend weights selected by walk-forward."
)

# --- blend weights --------------------------------------------------------- #
# Prior = where this variant believes the optimum sits. W_GRID[0] MUST be the prior
# (train_rocket.py falls back to it when nothing beats it convincingly). Rank fusion
# frees DRSE from the under-confidence penalty it pays under logit fusion, so it carries
# the family's highest DRSE weight here.
W_PRIOR = {"stack": 0.28, "mono": 0.22, "mlp": 0.26, "drse": 0.24}
W_GRID = [
    W_PRIOR,
    {"stack": 0.30, "mono": 0.22, "mlp": 0.26, "drse": 0.22},
    {"stack": 0.26, "mono": 0.24, "mlp": 0.26, "drse": 0.24},
    {"stack": 0.30, "mono": 0.20, "mlp": 0.28, "drse": 0.22},
    {"stack": 0.24, "mono": 0.22, "mlp": 0.28, "drse": 0.26},
    {"stack": 0.28, "mono": 0.24, "mlp": 0.24, "drse": 0.24},
    {"stack": 0.32, "mono": 0.20, "mlp": 0.26, "drse": 0.22},
]
# Reward gain required before abandoning the prior. The walk-forward pool is only a
# few dates deep, so a hair's-breadth win is noise, not evidence.
W_SELECT_MARGIN = 0.002

# --- component hyper-parameters -------------------------------------------- #
# Rank fusion reads only the ordering, so it can afford slightly higher-capacity,
# more-decorrelated components: a diverse ordering is worth more than a calibrated
# probability here. Capacity is up a notch from r2 (deeper trees, larger MLP), and the
# meta-learner is a touch less regularised (meta_c 0.7) because there is no calibration
# to protect downstream.
SEED = 11

STACK = dict(
    lgb_n=700, lgb_lr=0.020, lgb_leaves=100,
    xgb_n=600, xgb_lr=0.035, xgb_depth=6,
    cat_n=700, cat_lr=0.030, cat_depth=7,
    et_n=650, et_depth=18,
    rf_n=550, rf_depth=18,
    meta_c=0.7, cv=5,
)
MONO = dict(k=3, n=550, lr=0.028, depth=5, min_child_weight=3,
            subsample=0.85, colsample=0.75, reg_lambda=2.0, gamma=0.25)
MLP = dict(k=3, pca=64, hidden=(112,), alpha=0.8, max_iter=800)
DRSE = dict(n=12, ff=0.72, seed=21)

# --- monotone-constraint mining -------------------------------------------- #
# Looser than the logit siblings': rank fusion is already robust to a single component's
# off-distribution behaviour, so r1 accepts slightly weaker per-column evidence and
# constrains more of the phasberg columns.
MONO_MIN_DATES = 4
MONO_MIN_AGREE = 0.68
MONO_MIN_RHO = 0.035
