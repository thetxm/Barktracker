"""How accurate is the listening? Worked out from the barks you have labelled.

- Bark score and loudness: of the barks you confirmed and of the sounds you marked "Not a bark", how many
  would a given threshold keep? (Only sounds that were logged can be judged, so missed barks don't show here.)
- Telling dogs apart: each labelled bark is matched without itself (leave-one-out), which says how often the
  match is right at each confidence, which dogs get mixed up, and how many it would leave unidentified.
"""
from __future__ import annotations

import numpy as np

from .storage import NOT_BARK, UNKNOWN, Store

PROB_STEPS = [round(0.05 * i, 2) for i in range(1, 17)]            # 0.05 ... 0.80
DB_STEPS = list(range(-56, -33, 2))                                  # -56 ... -34 dBFS
CONF_BINS = [0.0, 0.55, 0.65, 0.75, 0.85, 0.95, 1.01]


def _share(values: list[float], keep) -> float | None:
    return round(sum(1 for v in values if keep(v)) / len(values), 3) if values else None


def sweeps(store: Store, model_id: str, since: float | None) -> dict:
    rows = store.q(
        "SELECT b.prob, b.peak_db, b.label_dog_id l FROM barks b JOIN episodes e ON e.id=b.episode_id"
        " WHERE b.label_dog_id IS NOT NULL AND COALESCE(e.model,'yamnet')=? AND b.ts>=?",
        (model_id, since or 0))
    real = [r for r in rows if r["l"] != NOT_BARK]
    fake = [r for r in rows if r["l"] == NOT_BARK]
    out = {"barks": len(real), "false_alarms": len(fake)}
    for key, steps, field in (("score", PROB_STEPS, "prob"), ("loudness", DB_STEPS, "peak_db")):
        a = [r[field] for r in real if r[field] is not None]
        b = [r[field] for r in fake if r[field] is not None]
        out[key] = [{"at": s, "barks": _share(a, lambda v, s=s: v >= s), "false_alarms": _share(b, lambda v, s=s: v >= s)}
                    for s in steps]
    return out


def matching(store: Store, identifier, min_conf: float, min_conf_nb: float) -> dict:
    if identifier is None or not identifier.ready:
        counts = store.q("SELECT label_dog_id d, COUNT(*) n FROM barks WHERE label_dog_id>=0 GROUP BY label_dog_id")
        return {"ready": False, "labelled": {int(c["d"]): c["n"] for c in counts},
                "need": getattr(identifier, "min_labels", None)}
    res = identifier.leave_one_out()
    if res is None:
        return {"ready": False, "labelled": {}, "need": identifier.min_labels}
    truth, best, conf = res
    need = np.where(best == NOT_BARK, min_conf_nb, min_conf)
    answered = conf >= need
    pred = np.where(answered, best, -99)                            # -99: left unidentified
    classes = sorted(int(c) for c in np.unique(truth))
    names = {d["id"]: d["name"] for d in store.dogs()}
    per = []
    for c in classes:
        t, p = truth == c, pred == c
        per.append({"id": c, "name": names.get(c), "samples": int(t.sum()),
                    "found": round(float((p & t).sum() / t.sum()), 3),
                    "right_when_named": round(float((p & t).sum() / p.sum()), 3) if p.sum() else None,
                    "unidentified": round(float((t & ~answered).sum() / t.sum()), 3)})
    matrix = [[int(((truth == t) & (pred == p)).sum()) for p in classes] + [int(((truth == t) & ~answered).sum())]
              for t in classes]
    bins = []
    for lo, hi in zip(CONF_BINS, CONF_BINS[1:]):
        m = (conf >= lo) & (conf < hi)
        bins.append({"from": lo, "to": min(hi, 1.0), "n": int(m.sum()),
                     "right": round(float((best[m] == truth[m]).sum() / m.sum()), 3) if m.sum() else None})
    return {"ready": True, "samples": int(len(truth)), "classes": classes, "per_class": per, "matrix": matrix,
            "bins": bins, "min_conf": min_conf, "min_conf_not_bark": min_conf_nb,
            "answered": round(float(answered.mean()), 3),
            "right_when_answered": round(float((best[answered] == truth[answered]).mean()), 3) if answered.any() else None}


LOUD_EDGES = [-60, -50, -46, -42, -38, -30, 0]                       # dBFS bins for found / missed barks


def missed(store: Store) -> dict:
    """How many barks the Pi missed in the clips you checked completely (a clip counts as checked when you
    press "Nothing missed" or add a bark to it): found / (found + missed), and what the missed ones look like."""
    checked = store.checked_clips()
    log = [m for m in store.get_meta("missed_log", []) if m["ep"] in checked]
    alive = {r["id"] for r in store.q(f"SELECT id FROM barks WHERE id IN ({','.join('?' * len(log))})", [m["bark"] for m in log])} if log else set()
    log = [m for m in log if m["bark"] in alive]
    added = {m["bark"] for m in log}
    found_peaks = []
    for e in checked:
        for b in store.barks_for(e):
            if b["id"] not in added and b["dog_id"] != NOT_BARK and b["peak_db"] is not None:
                found_peaks.append(b["peak_db"])
    n_found, n_missed = len(found_peaks), len(log)
    bins = []
    for lo, hi in zip(LOUD_EDGES, LOUD_EDGES[1:]):
        f = sum(1 for v in found_peaks if lo <= v < hi)
        m = sum(1 for x in log if lo <= x["peak"] < hi)
        if f or m:
            bins.append({"from": lo, "to": hi, "found": f, "missed": m, "missed_share": round(m / (f + m), 3)})
    have_audio = store.q("SELECT id FROM episodes WHERE false_positive=0 AND clip_seconds IS NOT NULL AND clip_path IS NOT NULL")
    return {"checked_clips": len(checked), "found": n_found, "missed": n_missed,
            "found_share": round(n_found / (n_found + n_missed), 3) if n_found + n_missed else None,
            "outside_share": round(sum(1 for x in log if x["outside"]) / n_missed, 3) if n_missed else None,
            "by_loudness": bins, "to_check": sum(1 for r in have_audio if r["id"] not in checked)}


def build(store: Store, identifier, cfg, model_id: str, since: float | None = None) -> dict:
    ic = cfg.identify
    return {"model": model_id, "since": since,
            "threshold": cfg.detection.threshold_for(model_id), "min_level_dbfs": cfg.detection.min_level_dbfs,
            "clips": store.q1("SELECT COUNT(*) n, SUM(false_positive) nb FROM episodes")["n"],
            "labelled": store.q1("SELECT COUNT(*) n FROM barks WHERE label_dog_id IS NOT NULL")["n"],
            "unknown_dog": store.q1("SELECT COUNT(*) n FROM barks WHERE label_dog_id=?", (UNKNOWN,))["n"],
            "sweeps": sweeps(store, model_id, since), "missed": missed(store),
            "matching": matching(store, identifier, ic.min_confidence, ic.min_confidence_not_bark)}
