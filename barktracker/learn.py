"""Learning from your labels: a second check behind the live model that sets aside false alarms.

For every logged bark, fmn10 is run over the sound again and the numbers it computes just before its last
layer are kept. A logistic regression learns from the barks you labelled (a dog: bark, "Not a bark": not).
Applying it can only mark a logged bark "Not a bark", never add one, because it has only ever seen sounds
the live model already took for barking. It runs when you choose (a button, once a day, after each clip,
in a quiet spell) and only on clips you haven't checked. Your labels always win.

How good it is gets measured on days it didn't learn from. It may only be applied when that test is
good enough (see `problem`).
"""
from __future__ import annotations

import datetime
import json
import logging
import time
from pathlib import Path

import numpy as np

from . import features as F
from .audio import read_wav
from .classifier import FrameClassifier, window_of
from .i18n import t
from .onnxtap import add_output
from .storage import NOT_BARK, Store

log = logging.getLogger(__name__)

META = "stage"
FORMAT = 2
MODEL = "fmn10"                     # the model that takes the second look
BASE = "fmn10-emb"                  # what its features are stored under
TENSOR = "/m/Transpose_output_0"    # the input of fmn10's last layer
CLASSES = 447
SIZE = 2 * 960                      # highest and average of that layer over the frames of a sound
L2 = 100.0                          # how strongly the regression is held back
STRICT = (2, 5, 10)                 # "lose at most this many of 100 real barks"
MIN_EACH = 30                       # barks and non-barks needed before it may be applied...
MIN_DAYS = 5                        # ...from at least this many days...
MIN_REMOVED = 0.25                  # ...and it has to catch this share of the false alarms in the test


# ---- features --------------------------------------------------------------------------------------

def log_odds(p):
    p = np.clip(p, 1e-4, 1 - 1e-4)
    return np.log(p / (1 - p))


def features(clf, get, onset: int) -> tuple[float, np.ndarray]:
    """A model's score exactly as clf.judge gives it, and the log-odds of its classes on the same frames.
    Not what the stage uses; scripts/evaluate.py compares it."""
    p = clf.frames(get(onset - clf.CONTEXT, onset + clf.post))
    a, b = (int(round((clf.CONTEXT / F.SR + s) * F.SR / clf.STEP)) for s in (clf.FROM, clf.TO))
    part = p[a:b + 1]
    x = log_odds(part)
    return float(clf._summary(part)[0]), np.concatenate([x.max(axis=0), x.mean(axis=0)])


class Embedder:
    """fmn10, asked for its inner layer instead of its class scores."""
    id = BASE
    CONTEXT, post, STEP = FrameClassifier.CONTEXT, FrameClassifier.post, FrameClassifier.STEP
    FROM, TO = FrameClassifier.FROM, FrameClassifier.TO

    def __init__(self, path: str | Path):
        import onnxruntime as ort
        opt = ort.SessionOptions()
        opt.intra_op_num_threads = 2
        opt.add_session_config_entry("session.intra_op.allow_spinning", "0")   # as in FrameClassifier
        self.sess = ort.InferenceSession(add_output(Path(path).read_bytes(), TENSOR), opt,
                                         providers=["CPUExecutionProvider"])

    def values(self, get, onset: int) -> np.ndarray:
        x = np.clip(np.asarray(get(onset - self.CONTEXT, onset + self.post), np.float32), -1.0, 1.0)
        h = self.sess.run([TENSOR], {"power": FrameClassifier._power(x)})[0][0]
        a, b = (int(round((self.CONTEXT / F.SR + s) * F.SR / self.STEP)) for s in (self.FROM, self.TO))
        part = h[a:b + 1]
        return np.concatenate([part.max(axis=0), part.mean(axis=0)])


def collect(store: Store, clf, lock, refine: bool = True, stop=None, episode: int | None = None) -> int:
    """Compute and keep the features of logged barks that don't have them yet, while their audio exists."""
    rows = store.q(
        "SELECT b.id, b.ts, e.id episode, e.clip_path, COALESCE(e.clip_start_ts, e.start_ts) t0 FROM barks b"
        " JOIN episodes e ON e.id=b.episode_id WHERE e.clip_path IS NOT NULL AND e.clip_seconds IS NOT NULL"
        + (" AND e.refined=1" if refine else "") +          # the second pass still moves barks before that
        (f" AND e.id={int(episode)}" if episode is not None else "") +
        " AND NOT EXISTS (SELECT 1 FROM stage_barks s WHERE s.bark_id=b.id AND s.model=?) ORDER BY e.id", (clf.id,))
    clips: dict[tuple, list[dict]] = {}
    for r in rows:
        clips.setdefault((r["episode"], r["clip_path"]), []).append(r)
    done = 0
    for (eid, path), barks in clips.items():
        if stop is not None and stop.is_set():
            break
        if not Path(path).exists():
            continue
        try:
            x, sr = read_wav(path)
            get = window_of(F.resample(x, sr))
            found = []
            with lock:
                for b in barks:
                    v = clf.values(get, int((b["ts"] - b["t0"]) * F.SR))
                    found.append((b["id"], clf.id, v.astype(np.float16).tobytes()))
            with store.tx() as c:
                c.executemany("INSERT OR IGNORE INTO stage_barks(bark_id, model, feats) VALUES (?,?,?)", found)
            done += len(found)
        except Exception:  # noqa: BLE001 - one unreadable clip mustn't stop the rest
            log.exception("Features of clip %d failed", eid)
    return done


def _matrix(rows: list[dict]) -> np.ndarray:
    return np.stack([np.frombuffer(r["feats"], np.float16) for r in rows]).astype(np.float64)


def labelled(store: Store, model: str = BASE) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """(features, 1 = bark / 0 = not, day) of every bark you labelled."""
    rows = store.q("SELECT s.feats, b.label_dog_id l, b.ts FROM barks b JOIN stage_barks s ON s.bark_id=b.id"
                   " WHERE s.model=? AND b.label_dog_id IS NOT NULL", (model,))
    if not rows:
        return np.zeros((0, SIZE)), np.zeros(0, int), []
    return (_matrix(rows), np.array([int(r["l"] != NOT_BARK) for r in rows]),
            [datetime.date.fromtimestamp(r["ts"]).isoformat() for r in rows])


# ---- the regression --------------------------------------------------------------------------------

def fit(x: np.ndarray, y: np.ndarray, l2: float = L2) -> dict:
    """Logistic regression, barks and non-barks weighing the same. Returns {mean, sd, w}."""
    mean, sd = x.mean(axis=0), x.std(axis=0) + 1e-3
    a = np.column_stack([(x - mean) / sd, np.ones(len(x))])
    weight = np.where(y == 1, 0.5 / (y == 1).sum(), 0.5 / (y == 0).sum()) * len(y)
    pen = np.full(a.shape[1], float(l2))
    pen[-1] = 1e-6                                          # the offset isn't held back
    w = np.zeros(a.shape[1])

    def loss(w):
        z = a @ w
        return float((weight * (np.logaddexp(0, z) - y * z)).sum() + 0.5 * (pen * w * w).sum())

    for _ in range(50):                                     # Newton steps, shortened if they overshoot
        p = 1 / (1 + np.exp(-np.clip(a @ w, -30, 30)))
        grad = a.T @ (weight * (p - y)) + pen * w
        hess = (a * (weight * p * (1 - p))[:, None]).T @ a + np.diag(pen)
        step, size = np.linalg.solve(hess, grad), 1.0
        while loss(w - size * step) > loss(w) and size > 1e-4:
            size /= 2
        w -= size * step
        if np.abs(size * step).max() < 1e-6:
            break
    return {"mean": mean, "sd": sd, "w": w}


def decide(stage: dict, x: np.ndarray) -> np.ndarray:
    """The stage's log-odds that each row is a bark."""
    q = (x - np.asarray(stage["mean"])) / np.asarray(stage["sd"])
    w = np.asarray(stage["w"])
    return q @ w[:-1] + w[-1]


def held_out(x: np.ndarray, y: np.ndarray, groups: list, l2: float = L2) -> np.ndarray:
    """Log-odds for every row, each from a stage that never saw the row's group (NaN if impossible)."""
    out = np.full(len(y), np.nan)
    for g in sorted(set(groups)):
        test = np.array([v == g for v in groups])
        if len(set(y[~test])) == 2:
            out[test] = decide(fit(x[~test], y[~test], l2), x[test])
    return out


def _chance(z: np.ndarray) -> np.ndarray:
    return 1 / (1 + np.exp(-np.clip(z, -30, 30)))


def results(p: np.ndarray, y: np.ndarray) -> dict:
    """For each strictness: the line below which a sound is set aside, and what that does to your labels."""
    use = np.isfinite(p)
    pos, neg = np.sort(p[use & (y == 1)]), p[use & (y == 0)]
    if not len(pos) or not len(neg):
        return {}
    out = {}
    for s in STRICT:
        line = float(pos[int(len(pos) * s / 100)])          # at most s% of real barks lie below it
        out[str(s)] = {"line": line, "lost": round(float((pos < line).mean()), 3),
                       "removed": round(float((neg < line).mean()), 3)}
    return out


def counts(y: np.ndarray, days: list[str]) -> dict:
    return {"barks": int((y == 1).sum()), "non_barks": int((y == 0).sum()), "days": len(set(days))}


# ---- the stored stage ------------------------------------------------------------------------------

def load(store: Store) -> dict | None:
    stage = store.get_meta(META)
    return stage if stage and stage.get("format") == FORMAT else None      # older ones: learn again


def save(store: Store, stage: dict | None) -> None:
    store.set_meta(META, stage)


def train(store: Store) -> dict:
    """Learn from the labelled barks, test on days left out, and keep the result."""
    x, y, days = labelled(store)
    n = counts(y, days)
    if n["barks"] < 10 or n["non_barks"] < 10 or n["days"] < 2:
        raise ValueError(t("Not enough to learn from yet: at least 10 barks and 10 “Not a bark” from 2 days"))
    tested = results(_chance(held_out(x, y, days)), y)
    if not tested:
        raise ValueError(t("Barks and “Not a bark” from more days are needed to test it"))
    stage = {k: [float(v) for v in a] for k, a in fit(x, y).items()}
    stage.update(format=FORMAT, base=BASE, created=time.time(), counts=n, results=tested, source="learned")
    save(store, stage)
    return stage


def upload(store: Store, data: dict) -> dict:
    """Take a downloaded stage. Its own test result isn't believed: it is judged on your labels."""
    bad = ValueError(t("That isn't a file downloaded from “Learn from my labels”"))
    try:
        if data["format"] != FORMAT or data["base"] != BASE:
            raise bad
        arrays = {k: np.array(data[k], dtype=np.float64) for k in ("mean", "sd", "w")}
    except (KeyError, TypeError, ValueError):
        raise bad from None
    shapes = {"mean": (SIZE,), "sd": (SIZE,), "w": (SIZE + 1,)}
    if any(a.shape != shapes[k] or not np.isfinite(a).all() for k, a in arrays.items()) or (arrays["sd"] <= 0).any():
        raise bad
    stage = {k: a.tolist() for k, a in arrays.items()}
    stage.update(format=FORMAT, base=data["base"], created=time.time(), source="upload")
    save(store, judge_here(store, stage))
    return stage


def judge_here(store: Store, stage: dict) -> dict:
    """(Re)measure an uploaded stage on the labels of this BarkTracker."""
    x, y, days = labelled(store, stage["base"])
    stage["counts"] = counts(y, days)
    stage["results"] = results(_chance(decide(stage, x)), y) if len(y) else {}
    return stage


def problem(stage: dict | None, max_lost: int) -> str | None:
    """Why the stage may not be applied, in words for the dashboard; None when it may."""
    if not stage:
        return t("Nothing learned yet")
    n, r = stage.get("counts") or {}, (stage.get("results") or {}).get(str(max_lost))
    if not r or min(n.get("barks", 0), n.get("non_barks", 0)) < MIN_EACH or n.get("days", 0) < MIN_DAYS:
        return t("It needs {each} barks and {each} “Not a bark”, from {days} days or more",
                 each=MIN_EACH, days=MIN_DAYS)
    if r["removed"] < MIN_REMOVED:
        return t("The test wasn't good enough: it catches too few false alarms")
    return None


# ---- applying --------------------------------------------------------------------------------------

# barks of clips nobody has checked, which the stage hasn't judged yet
_OPEN = ("SELECT b.id, b.episode_id, s.feats FROM barks b JOIN episodes e ON e.id=b.episode_id"
         " JOIN stage_barks s ON s.bark_id=b.id AND s.model=?"
         " WHERE s.verdict IS NULL AND e.reviewed=0 AND b.label_dog_id IS NULL"
         " AND COALESCE(b.pred_dog_id, -1) != 0"
         " AND NOT EXISTS (SELECT 1 FROM barks o WHERE o.episode_id=e.id AND o.label_dog_id IS NOT NULL)")


def apply(store: Store, stage: dict, max_lost: int, episode: int | None = None) -> dict:
    """Judge every unchecked bark once (or only one clip's). What was judged stays so, whatever is
    learned later."""
    why = problem(stage, max_lost)
    if why:
        raise ValueError(why)
    line = stage["results"][str(max_lost)]["line"]
    rows = store.q(_OPEN + (f" AND e.id={int(episode)}" if episode is not None else ""), (stage["base"],))
    aside = 0
    if rows:
        p = _chance(decide(stage, _matrix(rows)))
        with store.tx() as c:
            for r, v in zip(rows, p):
                no = int(v < line)
                aside += no
                c.execute("UPDATE stage_barks SET p=?, verdict=? WHERE bark_id=? AND model=?",
                          (float(v), no, r["id"], stage["base"]))
        keep_verdicts(store)
        for e in {r["episode_id"] for r in rows}:
            store.refresh_episode_flags(e)
    return {"judged": len(rows), "set_aside": aside}


def keep_verdicts(store: Store) -> None:
    """Put "Not a bark" on the barks the stage set aside (matching the dogs again would overwrite it)."""
    with store.tx() as c:
        c.execute("UPDATE barks SET pred_dog_id=0, pred_conf=(SELECT 1 - p FROM stage_barks s WHERE s.bark_id=barks.id"
                  " AND s.verdict=1) WHERE label_dog_id IS NULL AND id IN (SELECT bark_id FROM stage_barks WHERE verdict=1)")


def set_aside(store: Store) -> set[int]:
    return {r["bark_id"] for r in store.q("SELECT s.bark_id FROM stage_barks s JOIN barks b ON b.id=s.bark_id"
                                          " WHERE s.verdict=1 AND b.label_dog_id IS NULL")}


def release(store: Store, bark_ids: list[int]) -> None:
    """You had your say on these barks: the stage's verdict on them is off for good."""
    ids = [int(i) for i in bark_ids]
    if not ids:
        return
    marks = ",".join("?" * len(ids))
    with store.tx() as c:
        c.execute(f"UPDATE barks SET pred_dog_id=NULL, pred_conf=NULL WHERE id IN ({marks}) AND id IN"
                  " (SELECT bark_id FROM stage_barks WHERE verdict=1)", ids)
        c.execute(f"UPDATE stage_barks SET verdict=0 WHERE bark_id IN ({marks}) AND verdict=1", ids)


def take_back(store: Store) -> int:
    """Undo everything the stage set aside (what you labelled yourself stays)."""
    ids = set_aside(store)
    episodes = {r["episode_id"] for r in store.q("SELECT b.episode_id FROM barks b JOIN stage_barks s ON s.bark_id=b.id"
                                                 " WHERE s.verdict=1")}
    with store.tx() as c:
        c.execute("UPDATE barks SET pred_dog_id=NULL, pred_conf=NULL WHERE label_dog_id IS NULL AND id IN"
                  " (SELECT bark_id FROM stage_barks WHERE verdict=1)")
        c.execute("UPDATE stage_barks SET verdict=NULL, p=NULL")
    for e in episodes:
        store.refresh_episode_flags(e)
    return len(ids)


def public(stage: dict | None) -> dict | None:
    """A stored stage without its weights."""
    return {k: v for k, v in stage.items() if k not in ("mean", "sd", "w")} if stage else None


def file_bytes(stage: dict) -> bytes:
    return json.dumps(stage).encode()
