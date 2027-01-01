#!/usr/bin/env python3
"""Judge the sound models against the clips you checked yourself, on a PC.

    python scripts/evaluate.py download https://your-barktracker --user NAME
    python scripts/evaluate.py score

`download` copies a running BarkTracker's clips, captures and database into data/eval/ (only reads;
run it again to fetch what's new). It asks for the dashboard password; nothing stores it.

`score` has each model listen to every bark you judged and counts how many of your barks it keeps and
how many of your "Not a bark" sounds it lets through, alone and as a second opinion on another model.
Only clips you checked count: "Auto" and "Unreviewed" clips are left out.

Needs numpy and onnxruntime (`pip install numpy onnxruntime`); YAMNet also needs a TFLite runtime and
is skipped without one. Missing fmn models are downloaded into models/.

It then tries a learned stage: a small logistic regression on the 447 sound classes an fmn model
reports, trained on your labels. It is always judged on days (and, for comparison, clips) that were left
out of its training. Nothing it learns is saved or used by BarkTracker.

What the numbers can't show: only sounds that were logged can be judged. A bark that never made it
into the log doesn't count against any model, and the false alarms are those that fooled the detector.
"""
from __future__ import annotations

import argparse
import base64
import csv
import datetime
import getpass
import hashlib
import json
import os
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

MODEL_BASE = "https://raw.githubusercontent.com/thetxm/Barktracker/model-files"
SHA = {"fmn04": "36b2da81881b38331eb9b4a76215f5f6449ab1cf2d1a6f283f9dccaad13b8cd8",
       "fmn06": "1b5868e734d752182625a51558b86f845366945946093a42f94cae75f73fe2ae",
       "fmn10": "ff31d1f786ea81b2a1fdc9451e527d67998ba9dd498bb410051bcc4a9b1469b5"}
NOT_BARK = 0


# ---- download --------------------------------------------------------------------------------------

class Server:
    def __init__(self, url: str, user: str | None, password: str | None):
        self.url = url.rstrip("/")
        self.auth = "Basic " + base64.b64encode(f"{user}:{password}".encode()).decode() if user else None

    def get(self, path: str) -> bytes:
        req = urllib.request.Request(self.url + path, headers={"User-Agent": "barktracker-evaluate"})
        if self.auth:
            req.add_unredirected_header("Authorization", self.auth)     # never follows to another host
        with urllib.request.urlopen(req, timeout=120) as r:
            return r.read()

    def json(self, path: str):
        return json.loads(self.get(path))


def save(path: Path, data: bytes) -> None:
    tmp = path.with_name(path.name + ".tmp")            # a broken download never looks finished
    tmp.write_bytes(data)
    tmp.replace(path)


def fetch_audio(server: Server, url: str, path: Path) -> int:
    if path.exists():
        return 0
    try:
        data = server.get(url)
    except urllib.error.HTTPError as e:
        if e.code == 404:                               # removed by the storage rules meanwhile
            return 0
        raise
    save(path, data)
    return len(data)


def download(a) -> None:
    password = None
    if a.user:
        password = os.environ.get("BARKTRACKER_PASSWORD") or getpass.getpass(f"Password for {a.user}: ")
    server = Server(a.url, a.user, password)
    out = a.data
    (out / "clips").mkdir(parents=True, exist_ok=True)
    (out / "captures").mkdir(exist_ok=True)

    rows, offset = [], 0
    while True:
        page = server.json(f"/api/episodes?include_fp=true&limit=500&offset={offset}")
        rows += page["items"]
        offset += len(page["items"])
        if not page["items"] or offset >= page["total"]:
            break
    print(f"{len(rows)} clips in the log")
    episodes, got = [], 0
    for i, row in enumerate(rows, 1):
        ep = server.json(f"/api/episodes/{row['id']}?all_kinds=true")
        episodes.append(ep)
        if ep.get("has_clip"):
            got += fetch_audio(server, f"/api/episodes/{ep['id']}/audio", out / "clips" / f"{ep['id']}.wav")
        if i % 25 == 0 or i == len(rows):
            print(f"  {i}/{len(rows)}, {got / 1e6:.0f} MB new audio")
    save(out / "episodes.json", json.dumps(episodes).encode())
    save(out / "dogs.json", server.get("/api/dogs"))

    captures = [server.json(f"/api/missed/{m['id']}") for m in server.json("/api/missed")["items"]]
    for c in captures:
        fetch_audio(server, f"/api/missed/{c['id']}/audio", out / "captures" / f"{c['id']}.wav")
    save(out / "captures.json", json.dumps(captures).encode())
    save(out / "barktracker.db", server.get("/api/backup/database.db"))
    print(f"{len(captures)} captures and the database saved to {out}")


# ---- score -----------------------------------------------------------------------------------------

def judged_barks(episodes: list[dict]) -> list[dict]:
    """The barks of clips you checked. `truth`: True a bark, False not one; `how`: "labelled" by you,
    or "reviewed" (you looked at the clip and left the bark as it was)."""
    out = []
    for e in episodes:
        labelled = any(b["label_dog_id"] is not None for b in e["barks"])
        reviewed = e.get("reviewed") and not e.get("false_positive")
        if not (labelled or reviewed):
            continue
        for b in e["barks"]:
            if b["label_dog_id"] is not None:
                truth, how = b["label_dog_id"] != NOT_BARK, "labelled"
            elif reviewed and b["dog_id"] != NOT_BARK:
                truth, how = True, "reviewed"
            else:
                continue                                # an automatic "Not a bark": nobody checked it
            out.append({"clip": e["id"], "bark": b["id"], "offset": b["offset"], "truth": truth, "how": how})
    return out


def model_file(name: str, folder: Path) -> None:
    p = folder / f"{name}.onnx"
    if p.exists():
        return
    print(f"Downloading {name} from {MODEL_BASE} ...")
    data = Server(MODEL_BASE, None, None).get(f"/{name}.onnx")
    if hashlib.sha256(data).hexdigest() != SHA[name]:
        raise RuntimeError(f"{name}: checksum doesn't match")
    folder.mkdir(parents=True, exist_ok=True)
    save(p, data)


def run_models(a, barks: list[dict]) -> dict[str, float]:
    """Adds barks[i]["scores"][model]; returns milliseconds per sound for each model that ran."""
    from barktracker import features as F
    from barktracker import learn
    from barktracker.audio import read_wav
    from barktracker.classifier import make_classifier, window_of

    clips: dict[int, list[dict]] = {}
    for b in barks:
        b["scores"] = {}
        clips.setdefault(b["clip"], []).append(b)
    ms = {}
    for name in a.models:
        try:
            if name in SHA:
                model_file(name, a.model_dir)
            clf = make_classifier(name, str(a.model_dir / "yamnet.tflite"))
        except Exception as e:  # noqa: BLE001
            print(f"{name} skipped: {e}")
            continue
        frame_wise = getattr(clf, "frame_wise", False)
        spent = 0.0
        for cid, group in clips.items():
            x, sr = read_wav(str(a.data / "clips" / f"{cid}.wav"))
            get = window_of(F.resample(x, sr))
            t0 = time.perf_counter()
            for b in group:
                onset = int(b["offset"] * F.SR)
                if frame_wise:
                    b["scores"][name], b.setdefault("features", {})[name] = learn.features(clf, get, onset)
                else:
                    b["scores"][name] = float(clf.judge(get, onset)[0])
            spent += time.perf_counter() - t0
        ms[name] = 1000 * spent / len(barks)
        print(f"{name}: {len(barks)} sounds, {ms[name]:.0f} ms each on this computer")
    return ms


def kept_at(pos: list[float], neg: list[float], rate: float) -> float:
    """The share of barks kept with the threshold that lets through at most `rate` of the non-barks."""
    ranked = sorted(neg, reverse=True)
    allowed = int(rate * len(ranked) + 1e-9)
    bar = ranked[allowed] if allowed < len(ranked) else -float("inf")
    return sum(p > bar for p in pos) / len(pos)


RATES = (0.05, 0.1, 0.2, 0.3)


def learned_stage(barks: list[dict], models: list[str], episodes: list[dict], l2: float) -> None:
    import numpy as np
    from barktracker import learn
    chosen = [b for b in barks if b["how"] == "labelled"]
    y = np.array([int(b["truth"]) for b in chosen])
    print(f"\n{'=' * 78}\nLEARNED STAGE (labelled barks only, always judged on sounds left out of training)")
    if min((y == 1).sum(), (y == 0).sum()) < 20:
        print('Needs at least 20 barks and 20 "Not a bark" sounds.')
        return
    start = {e["id"]: e["start_ts"] for e in episodes}
    days = [datetime.date.fromtimestamp(start[b["clip"]]).isoformat() for b in chosen]
    print("  day          barks  non-barks")
    for d in sorted(set(days)):
        here = y[np.array([v == d for v in days])]
        print(f"  {d}  {(here == 1).sum():6} {(here == 0).sum():10}")
    ways = (("Whole days left out (the honest test)", days),
            ("Single clips left out (too kind: same day, same noises)", [b["clip"] for b in chosen]))
    frame = [m for m in models if "features" in chosen[0] and m in chosen[0]["features"]]
    for title, groups in ways:
        systems = {m: np.array([b["scores"][m] for b in chosen]) for m in models}
        for m in frame:
            stage = learn.held_out(np.stack([b["features"][m] for b in chosen]), y, groups, l2)
            systems[f"{m} stage only"] = stage
            systems[f"{m} + half stage"] = learn.log_odds(systems[m]) + 0.5 * stage
        use = np.all([np.isfinite(v) for v in systems.values()], axis=0)
        print(f"\n{title}: {(y[use] == 1).sum()} barks, {(y[use] == 0).sum()} non-barks")
        print("  barks kept at this share of false alarms:" + "".join(f"{r:>8.0%}" for r in RATES) + "     AUC")
        for name, v in systems.items():
            pos, neg = list(v[use & (y == 1)]), list(v[use & (y == 0)])
            print(f"  {name:<41}" + "".join(f"{kept_at(pos, neg, r):8.1%}" for r in RATES) + f"   {auc(pos, neg):.3f}")


def auc(pos: list[float], neg: list[float]) -> float:
    """The chance that a bark scores higher than a non-bark (1 = perfectly apart, 0.5 = coin toss)."""
    return sum((p > n) + 0.5 * (p == n) for p in pos for n in neg) / (len(pos) * len(neg))


def share(values: list, threshold: float) -> str:
    return f"{100 * sum(v >= threshold for v in values) / len(values):5.1f}%" if values else "    -"


STEPS = (0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.6, 0.8)


def report(barks: list[dict], models: list[str], first: str, first_at: float) -> None:
    pos = [b for b in barks if b["truth"]]
    neg = [b for b in barks if not b["truth"]]
    print(f"{len(pos)} barks and {len(neg)} non-barks in {len({b['clip'] for b in barks})} clips")
    if not pos or not neg:
        print('Both are needed to compare models: label some clips as dogs and some as "Not a bark".')
        return
    if min(len(pos), len(neg)) < 30:
        print("Fewer than 30 of one kind: read the percentages as a hint, not a measurement.")

    def table(title: str, pick) -> None:
        print(f"\n{title}\n  needed " + "".join(f"{t:>8.2f}" for t in STEPS))
        for m in models:
            kept, passed = pick(m)
            print(f"  {m}")
            for label, group, total in (("barks kept", kept, len(pos)), ("false alarms", passed, len(neg))):
                cells = "".join(f"{100 * sum(v >= t for v in group) / total:7.1f}%" for t in STEPS)
                print(f"    {label:<12}{cells}")

    print("\nHow well each model separates your barks from your non-barks (1.0 = perfectly):")
    for m in models:
        print(f"  {m:<8}{auc([b['scores'][m] for b in pos], [b['scores'][m] for b in neg]):.3f}")
    table("Each model alone:", lambda m: ([b["scores"][m] for b in pos], [b["scores"][m] for b in neg]))
    if first in models and len(models) > 1:
        others = [m for m in models if m != first]
        print(f"\nSecond opinion: {first} at {first_at:.2f} AND the other model at the value needed.")
        print(f"  {first} alone: barks kept {share([b['scores'][first] for b in pos], first_at)},"
              f" false alarms {share([b['scores'][first] for b in neg], first_at)}")
        saved, models = models, others
        table("", lambda m: tuple([b["scores"][m] for b in g if b["scores"][first] >= first_at]
                                  for g in (pos, neg)))
        models = saved


def score(a) -> None:
    source = a.data / "episodes.json"
    if not source.exists():
        sys.exit(f"{source} is missing: run the download step first")
    barks = judged_barks(json.loads(source.read_bytes()))
    have = [b for b in barks if (a.data / "clips" / f"{b['clip']}.wav").exists()]
    if len(have) < len(barks):
        print(f"{len(barks) - len(have)} judged sounds left out: their audio is gone")
    if not have:
        sys.exit("No checked clips with audio")
    ms = run_models(a, have)
    if not ms:
        sys.exit("No model could run")
    with open(a.data / "scores.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["clip", "bark", "offset_s", "is_bark", "how", *ms])
        for b in have:
            w.writerow([b["clip"], b["bark"], b["offset"], int(b["truth"]), b["how"],
                        *[round(b["scores"][m], 3) for m in ms]])
    for title, chosen in (("ONLY BARKS YOU LABELLED", [b for b in have if b["how"] == "labelled"]),
                          ("ALSO BARKS IN REVIEWED CLIPS YOU LEFT AS THEY WERE", have)):
        print(f"\n{'=' * 78}\n{title}")
        if chosen:
            report(chosen, list(ms), a.first, a.first_at)
        else:
            print("none")
    learned_stage(have, list(ms), json.loads(source.read_bytes()), a.l2)
    print(f"\nEvery sound's scores: {a.data / 'scores.csv'}")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", type=Path, default=ROOT / "data" / "eval", help="where downloads go (not in git)")
    sub = p.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("download")
    d.add_argument("url")
    d.add_argument("--user", help="dashboard user name, if it asks for one")
    d.set_defaults(run=download)
    s = sub.add_parser("score")
    s.add_argument("--models", nargs="+", default=["fmn06", "fmn10", "fmn04", "yamnet"])
    s.add_argument("--model-dir", type=Path, default=ROOT / "models")
    s.add_argument("--first", default="fmn06", help="the model that counts on your device")
    s.add_argument("--first-at", type=float, default=0.2, help="its bark confidence needed")
    s.add_argument("--l2", type=float, default=100.0, help="how strongly the learned stage is held back")
    s.set_defaults(run=score)
    a = p.parse_args()
    try:
        a.run(a)
    except urllib.error.HTTPError as e:
        sys.exit("Wrong user name or password" if e.code == 401 else f"Server answered {e.code} for {e.url}")
    except urllib.error.URLError as e:
        sys.exit(f"Can't reach the server: {e.reason}")


if __name__ == "__main__":
    main()
