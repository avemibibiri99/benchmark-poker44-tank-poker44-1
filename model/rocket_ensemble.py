"""rocket-r1 — weighted RANK fusion of four decorrelated components.

    rank_c = percentile-rank of component c's P(bot) within the batch   (in [0, 1])
    r1     = (w_stack*rank_stack + w_mono*rank_mono
              + w_mlp*rank_mlp + w_drse*rank_drse) / sum(w)

Components (unchanged from the dragon-0 recipe — this is a fine-tune, not a rewrite):
  stack  StackingClassifier(LGBM+XGB+CatBoost+ET+RF -> LR meta) on the phasberg view
  mono   sign-constrained XGBoost vote on the phasberg view (drift-stable)
  mlp    PCA -> MLP vote on the v2+phasberg UNION (a non-tree family; decorrelated)
  drse   drift-robust subspace ensemble on the v2 view (a feature space no other
         component sees)

Why ranks instead of log-odds (r2/r5 take the other side of this bet):
  Rank fusion is a weighted Borda count. It converts each component's scores to their
  in-batch percentile ranks and averages those, so every component gets an equal say in
  the ordering no matter how confident it is. That deliberately discards magnitude, and
  in exchange it is immune to any single component's calibration: the under-confident
  DRSE, which logit fusion has to shrink toward 0.5, contributes its full ordering here.
  The reward's 0.75*AP term reads the whole ordering, which is where this pays off.

  The trade is the top of the ranking. Ranks saturate — the top few chunks all sit at
  ~1.0 — so the 0.25*recall@fpr<=0.05 term gets less separation than a confidence-keeping
  fusion would give it. r1 is the portfolio's calibration-agnostic leg by design.

Unlike logit fusion, rank fusion is BATCH-RELATIVE: a chunk's rank depends on the other
chunks in the same request. That is exactly what the reward wants — AP and recall@fpr are
both computed within each validator batch, on the ordering — so the fusion is scored on
precisely the quantity it optimises. The one degenerate case is a single-chunk request,
where a rank is undefined; blend() falls back to the weighted mean of the raw
probabilities there so the served score stays sane.

blend() is the ONE definition of the aggregation. train_rocket.py's walk-forward calls
this exact function to score candidate weights, and RocketEnsemble.score() calls it to
serve. A drift between a trainer copy and a serving copy silently invalidates the whole
walk-forward, so there is exactly one.

Picklable. stack/mono take phasberg; mlp takes hstack([v2, phasberg]); drse takes v2.
"""

import numpy as np

from variant import W_PRIOR

PARTS = ("stack", "mono", "mlp", "drse")


def _avg_rank01(p):
    """Average (tie-corrected) percentile ranks of p, normalised to [0, 1].

    Ties share their mean ordinal rank — two components returning identical
    probabilities for a chunk must not have the tie broken arbitrarily, or the fused
    ordering would depend on argsort's internal order rather than the data.
    """
    p = np.asarray(p, dtype=float)
    n = p.size
    if n <= 1:
        return np.zeros(n, dtype=float)
    uniq, inv, counts = np.unique(p, return_inverse=True, return_counts=True)
    starts = np.cumsum(counts) - counts          # first ordinal position of each group
    avg_group_rank = starts + (counts - 1) / 2.0  # mean ordinal rank within the group
    return avg_group_rank[inv] / (n - 1.0)


def blend(parts, weights=None):
    """Weighted mean of per-component in-batch percentile ranks.

    parts: {component name -> P(bot) array}, all the same length.

    For a single-chunk batch a rank is undefined, so we fall back to the weighted mean
    of the raw probabilities — the reward reads only order and a one-element order is
    trivial, but `predictions` (score >= 0.5) still needs a meaningful magnitude.
    """
    w = dict(weights or W_PRIOR)
    total = float(sum(w[k] for k in PARTS))
    if total <= 0:
        raise ValueError(f"blend weights must sum > 0, got {w}")

    n = np.asarray(parts[PARTS[0]], dtype=float).size
    if n <= 1:
        z = np.zeros(n, dtype=float)
        for name in PARTS:
            z = z + w[name] * np.clip(np.asarray(parts[name], dtype=float), 0.0, 1.0)
        return np.clip(z / total, 0.0, 1.0)

    agg = np.zeros(n, dtype=float)
    for name in PARTS:
        agg += w[name] * _avg_rank01(parts[name])
    return agg / total


class RocketEnsemble:
    """The served rocket-r1 model. Holds its four fitted components + column order."""

    variant = "r1"
    fusion = "weighted-rank"

    def __init__(self, stack, mono, mlp, drse, cols_ph, cols_v2, weights=None):
        self.stack = stack
        self.mono = mono
        self.mlp = mlp
        self.drse = drse
        self.cols_ph = cols_ph
        self.cols_v2 = cols_v2
        self.weights = dict(weights) if weights else dict(W_PRIOR)

    def components(self, Xph, Xv2):
        """Per-component P(bot). Kept separate from blend() so the trainer can fit
        once per walk-forward date and then score every candidate weighting off the
        same predictions."""
        Xph = np.asarray(Xph, dtype=float)
        Xv2 = np.asarray(Xv2, dtype=float)
        Xun = np.hstack([Xv2, Xph])
        return {
            "stack": self.stack.predict_proba(Xph)[:, 1],
            "mono": self.mono.predict_proba(Xph)[:, 1],
            "mlp": self.mlp.predict_proba(Xun)[:, 1],
            "drse": self.drse.predict_proba(Xv2)[:, 1],
        }

    def score(self, Xph, Xv2):
        """Xph: phasberg matrix in cols_ph order; Xv2: v2 matrix in cols_v2 order."""
        return blend(self.components(Xph, Xv2), self.weights)
