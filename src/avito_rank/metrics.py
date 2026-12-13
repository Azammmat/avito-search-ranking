import numpy as np


def ranking_metrics(target, score, groups):
    """Rows within each search must already be in lexical item_id order."""
    target, score, groups = map(np.asarray, (target, score, groups))
    if groups.sum() != len(target) or len(target) != len(score) or (groups <= 0).any():
        raise ValueError("Invalid group boundaries")
    if not np.isfinite(score).all() or not np.isin(target, [0, 1, 3]).all():
        raise ValueError("Invalid labels or scores")
    starts = np.cumsum(groups) - groups
    query = np.repeat(np.arange(len(groups)), groups)
    position = np.arange(len(target)) - np.repeat(starts, groups)
    weights = np.where(position < 10, 1 / np.log2(2 + position), 0)
    # lexsort preserves the input order for ties.
    actual = target[np.lexsort((-score.astype(float), query))]
    ideal = target[np.lexsort((-target.astype(float), query))]
    dcg = np.add.reduceat(actual * weights, starts)
    idcg = np.add.reduceat(ideal * weights, starts)
    active = idcg > 0
    contacts = (target == 3).sum()
    return dict(ndcg10=float((dcg[active] / idcg[active]).mean()) if active.any() else np.nan,
                searches=int(active.sum()), contacts=int(contacts),
                contact_recall10=float(((actual == 3) & (position < 10)).sum() / contacts)
                if contacts else np.nan)
