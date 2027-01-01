"""Which dog barked? A small k-nearest-neighbour model trained on barks you label in the dashboard.

Labels are per bark (labelling an episode labels all its barks). The special class NOT_BARK (0)
lets you teach it about recurring false positives (a squeaky gate, the neighbour's door).
"""
from __future__ import annotations

import logging
import threading

import numpy as np

from . import learn
from .storage import NOT_BARK, Store

log = logging.getLogger(__name__)

METHODS = ("knn", "strict")     # "identify.method"
FOLDS = 10                      # strict: parts the clips are split into to set each dog's line


class DogIdentifier:
    def __init__(self, k: int = 7, min_labels: int = 3, min_conf: float = 0.55, min_conf_not_bark: float | None = None,
                 method: str = "knn"):
        self.k, self.min_labels, self.min_conf = k, min_labels, min_conf
        self.method = method
        self.strict: dict | None = None
        self.min_conf_nb = min_conf if min_conf_not_bark is None else min_conf_not_bark
        self._lock = threading.Lock()
        self.X: np.ndarray | None = None
        self.y: np.ndarray | None = None
        self.mu = self.sd = None
        self.radius = np.inf
        self.classes: dict[int, int] = {}

    @property
    def ready(self) -> bool:
        return self.X is not None and len(self.classes) >= 1

    def fit(self, X: np.ndarray, y: np.ndarray, groups: np.ndarray | None = None) -> dict:
        """`groups` (the clip of each row) only matters for the strict method."""
        with self._lock:
            self.strict = None
            if len(X) == 0:
                self.X = self.y = None
                self.classes = {}
                return {"trained": False, "reason": "no labels yet"}
            counts = {int(c): int((y == c).sum()) for c in np.unique(y)}
            keep = np.array([counts[int(c)] >= self.min_labels for c in y])
            if keep.sum() == 0:
                self.X = self.y = None
                self.classes = {}
                return {"trained": False, "reason": f"need {self.min_labels}+ labelled barks per dog",
                        "counts": counts}
            X, y = X[keep], y[keep]
            if self.method == "strict":
                g = np.arange(len(y)) if groups is None else np.asarray(groups)[keep]
                self.strict = _fit_strict(X, y, g)
            self.mu = X.mean(axis=0)
            self.sd = X.std(axis=0) + 1e-3
            self.X = (X - self.mu) / self.sd
            self.y = y
            self.classes = {int(c): int((y == c).sum()) for c in np.unique(y)}
            # "too far from anything we've seen" radius: 95th pct of within-class NN distance x 1.6
            if len(self.X) > 1:
                # judged on a sample: comparing every pair of thousands of labels needs GBs on a Pi
                S = np.random.default_rng(0).choice(len(self.X), 2000, replace=False) if len(self.X) > 2000 else np.arange(len(self.X))
                Xs, ys = self.X[S], y[S]
                d = self._dist(Xs, Xs)
                np.fill_diagonal(d, np.inf)
                same = (ys[:, None] == ys[None, :])
                d_same = np.where(same, d, np.inf).min(axis=1)
                finite = d_same[np.isfinite(d_same)]
                self.radius = float(np.percentile(finite, 95) * 1.6) if len(finite) else np.inf
            else:
                self.radius = np.inf
            log.info("Dog identifier trained on %d barks, classes=%s", len(y), self.classes)
            return {"trained": True, "counts": self.classes}

    @staticmethod
    def _dist(A: np.ndarray, B: np.ndarray) -> np.ndarray:
        aa = (A * A).sum(1)[:, None]
        bb = (B * B).sum(1)[None, :]
        return np.sqrt(np.maximum(aa + bb - 2 * A @ B.T, 0))

    def predict(self, feats: np.ndarray, priors: list[dict | None] | None = None,
                chunk: int = 1000) -> list[tuple[int | None, float]]:
        """Matched in chunks, so memory stays small however many barks are logged."""
        if len(feats) > chunk:
            out: list[tuple[int | None, float]] = []
            for i in range(0, len(feats), chunk):
                out += self._predict(feats[i:i + chunk], priors[i:i + chunk] if priors is not None else None)
            return out
        return self._predict(feats, priors)

    def _predict(self, feats: np.ndarray, priors: list[dict | None] | None = None) -> list[tuple[int | None, float]]:
        """Returns (dog_id or None if unsure, confidence) per row. `priors` (one per row, or None)
        weighs each dog's vote, e.g. by how well the bark's direction fits where that dog barks."""
        with self._lock:
            if self.X is None or len(feats) == 0:
                return [(None, 0.0)] * len(feats)
            Q = (np.atleast_2d(feats) - self.mu) / self.sd
            d = self._dist(Q, self.X)
            k = min(self.k, len(self.X))
            nn = np.argpartition(d, k - 1, axis=1)[:, :k] if k < d.shape[1] else np.argsort(d, axis=1)[:, :k]
            nn = np.take_along_axis(nn, np.argsort(np.take_along_axis(d, nn, axis=1), axis=1), axis=1)
            out = []
            for i in range(len(Q)):
                idx = nn[i]
                w = 1.0 / (d[i, idx] + 1e-3)
                votes: dict[int, float] = {}
                for j, wj in zip(idx, w):
                    votes[int(self.y[j])] = votes.get(int(self.y[j]), 0.0) + float(wj)
                pr = priors[i] if priors is not None else None
                if pr:
                    votes = {d: v * pr.get(d, pr.get("other", 1.0)) for d, v in votes.items()}
                    if not sum(votes.values()):
                        out.append((None, 0.0))
                        continue
                best = max(votes, key=votes.get)
                conf = votes[best] / sum(votes.values())
                if d[i, idx[0]] > self.radius:
                    conf *= 0.5  # unlike anything labelled so far
                need = self.min_conf_nb if best == NOT_BARK else self.min_conf
                out.append((best if conf >= need else None, round(float(conf), 3)))
            if self.strict:                  # "Not a bark" stays as matched; which dog is decided here
                dogs = _strict_dogs(self.strict, np.atleast_2d(feats))
                out = [o if o[0] == NOT_BARK else d for o, d in zip(out, dogs)]
            return out

    def leave_one_out(self, limit: int = 2000) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
        """How the matcher does on barks it was trained on, each judged without itself: (true label,
        best guess, confidence) per sample (a random `limit` of them). An honest accuracy check, as the
        stored guesses of labelled barks come from older training states. None when not trained."""
        with self._lock:
            if self.X is None or len(self.X) < 3:
                return None
            n = len(self.X)
            S = np.random.default_rng(0).choice(n, limit, replace=False) if n > limit else np.arange(n)
            d = self._dist(self.X[S], self.X)
            d[np.arange(len(S)), S] = np.inf                      # not itself
            k = min(self.k, n - 1)
            nn = np.argsort(d, axis=1)[:, :k]
            truth, best, conf = self.y[S].copy(), np.zeros(len(S), np.int64), np.zeros(len(S))
            for i in range(len(S)):
                dd = d[i, nn[i]]
                votes: dict[int, float] = {}
                for j, dj in zip(nn[i], dd):
                    votes[int(self.y[j])] = votes.get(int(self.y[j]), 0.0) + 1.0 / (float(dj) + 1e-3)
                b = max(votes, key=votes.get)
                best[i], conf[i] = b, votes[b] / sum(votes.values()) * (0.5 if dd[0] > self.radius else 1.0)
            if self.strict:
                self._strict_left_out(S, truth, best, conf)
            return truth, best, conf

    def _strict_left_out(self, S: np.ndarray, truth: np.ndarray, best: np.ndarray, conf: np.ndarray) -> None:
        """For the strict method: each dog bark judged by what didn't learn from its clip. It never stays
        unidentified, so its confidence is given as 1."""
        st = self.strict
        raw = self.X * self.sd + self.mu
        row = {int(i): n for n, i in enumerate(st["rows"])}          # row of X -> row among the dog barks
        for i, s in enumerate(S):
            if best[i] == NOT_BARK and conf[i] >= self.min_conf_nb:
                continue
            n = row.get(int(s))
            if n is None:                                            # a "Not a bark" example
                best[i], conf[i] = _strict_dogs(st, raw[s:s + 1])[0][0], 1.0
                continue
            f, dog, top = st["fold"][n], st["main"], 0.0
            for d, m in st["dogs"].items():
                others = m["inner"][(st["y"] != d) & (st["fold"] != f)]
                margin = m["inner"][n] - np.nanmax(others) if np.isfinite(others).any() else np.nan
                if margin > top:
                    dog, top = d, margin
            best[i], conf[i] = dog, 1.0

    def predict_one(self, feat: np.ndarray) -> tuple[int | None, float]:
        return self.predict(feat[None, :])[0]


def _fit_strict(X: np.ndarray, y: np.ndarray, groups: np.ndarray) -> dict | None:
    """"Strict": a bark goes to the dog with the most labels, unless another dog's own regression scores it
    higher than it scored any other dog's bark, each judged without its clip. None with fewer than two dogs."""
    rows = np.flatnonzero(y > 0)
    X, y, groups = X[rows].astype(np.float64), y[rows], groups[rows]
    ids, n = np.unique(y, return_counts=True)
    if len(ids) < 2:
        return None
    main = int(ids[np.argmax(n)])
    of = {g: i % FOLDS for i, g in enumerate(sorted(set(groups.tolist())))}
    fold = np.array([of[g] for g in groups.tolist()])
    dogs = {}
    for d in (int(i) for i in ids if i != main):
        t = (y == d).astype(int)
        inner = learn.held_out(X, t, fold.tolist())
        others = inner[t == 0]
        if np.isfinite(others).any():
            dogs[d] = {**learn.fit(X, t), "line": float(np.nanmax(others)), "inner": inner}
    return {"main": main, "dogs": dogs, "rows": rows, "y": y, "fold": fold}


def _strict_dogs(st: dict, feats: np.ndarray) -> list[tuple[int, float]]:
    """(dog, confidence) per row; the confidence is how far the bark is from the deciding line."""
    x = feats.astype(np.float64)
    ids = list(st["dogs"])
    if not ids:
        return [(st["main"], 1.0)] * len(x)
    margin = np.stack([learn.decide(st["dogs"][d], x) - st["dogs"][d]["line"] for d in ids], axis=1)
    out = []
    for m in margin:
        best = int(m.argmax())
        dog = ids[best] if m[best] > 0 else st["main"]
        out.append((dog, round(float(1 / (1 + np.exp(-min(30.0, abs(m[best]))))), 3)))
    return out


MIN_DIR_BARKS = 5          # confirmed barks with a clear direction before a dog's direction counts
DIR_FLOOR = 0.15           # weight left for a dog when a bark comes from far outside its usual direction
DIR_UNKNOWN = 0.5          # weight for dogs whose direction isn't known yet


def direction_priors(store: Store, ids: list[int]) -> list[dict | None] | None:
    """For each bark: how well its direction fits where each dog usually barks from (learned only
    from barks you labelled, so a wrong guess can't teach itself). None when there's nothing to go on."""
    try:
        prof = store.q(
            "SELECT b.label_dog_id d, bd.bearing FROM barks b JOIN bark_dirs bd"
            " ON bd.ts BETWEEN b.ts - 0.3 AND b.ts + 0.3 WHERE bd.valid=1 AND b.label_dog_id > 0")
    except Exception:  # noqa: BLE001   no direction table yet
        return None
    by: dict[int, list[float]] = {}
    for r in prof:
        by.setdefault(int(r["d"]), []).append(r["bearing"])
    model = {}
    for d, v in by.items():
        if len(v) >= MIN_DIR_BARKS:
            a = np.array(v)
            med = float(np.median(a))
            spread = float(np.percentile(np.abs(a - med), 75))
            model[d] = (med, max(8.0, 1.5 * spread))
    if not model or not ids:
        return None
    # every unlabelled bark that has a direction, in one pass (no giant IN list)
    rows = store.q("SELECT b.id, bd.bearing FROM barks b JOIN bark_dirs bd ON bd.ts BETWEEN b.ts - 0.3 AND b.ts + 0.3"
                   " WHERE bd.valid=1 AND b.label_dog_id IS NULL")
    bearing = {r["id"]: r["bearing"] for r in rows}
    out: list[dict | None] = []
    for i in ids:
        b = bearing.get(i)
        if b is None:
            out.append(None)
            continue
        pr: dict = {d: DIR_FLOOR + (1 - DIR_FLOOR) * float(np.exp(-0.5 * ((b - m) / sg) ** 2)) for d, (m, sg) in model.items()}
        pr["other"] = DIR_UNKNOWN                       # dogs whose direction isn't known yet
        out.append(pr)
    return out


def retrain_and_repredict(store: Store, ident: DogIdentifier, use_direction: bool = False) -> dict:
    X, y = store.training_set()
    info = ident.fit(X, y, store.training_groups())
    ids, F = store.unlabeled_features()
    if ids:
        priors = direction_priors(store, ids) if use_direction else None
        preds = ident.predict(F, priors)
        store.set_predictions([(p, c if p is not None else None, i) for i, (p, c) in zip(ids, preds)])
        learn.keep_verdicts(store)              # what the learned stage set aside stays set aside
        # episodes whose barks all became not-a-bark get flagged (and vice versa)
        eps = {r["episode_id"] for r in store.q(
            "SELECT DISTINCT episode_id FROM barks WHERE label_dog_id IS NULL")}
        for e in eps:
            store.refresh_episode_flags(e)
    info["repredicted"] = len(ids)
    info["not_bark_examples"] = int((y == NOT_BARK).sum()) if len(y) else 0
    return info
