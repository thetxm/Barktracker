"""Learning from your labels (learn.py), with made-up features instead of a real model's."""
import json
import time

import numpy as np
from fastapi.testclient import TestClient

from barktracker import learn
from barktracker.app import BarkApp
from barktracker.classifier import window_of
from barktracker.config import Config
from barktracker.web import create_app

DAY = 86400
NOW = time.time()
MODEL = "fmn06"


def make(tmp_path, days=6, per_day=12):
    """`days` days of labelled barks and non-barks, plus one unchecked clip with one of each."""
    app = BarkApp(Config(data_dir=str(tmp_path)), None, start_detector=False)
    store, rng = app.store, np.random.default_rng(0)
    dog = store.add_dog("Rex")["id"]

    def clip(ts, kinds, label):
        eid = store.create_episode(ts, None, ts - 2)
        ids = []
        for k, bark in enumerate(kinds):
            b = store.add_bark(eid, ts + k, 0.3, 0.9, -20, None)
            v = rng.normal(0, 1, learn.SIZE)
            v[:20] += 1.5 if bark else -1.5             # what tells them apart
            with store.tx() as c:
                c.execute("INSERT INTO stage_barks(bark_id, model, feats) VALUES (?,?,?)",
                          (b, MODEL, v.astype(np.float16).tobytes()))
            if label:
                store.label_barks([b], dog if bark else 0)
            ids.append(b)
        store.finish_episode(eid, ts + len(kinds), len(kinds), -20, 0.9, 8.0)
        return eid, ids

    for d in range(days):
        clip(NOW - (d + 1) * DAY, [True, False] * (per_day // 2), True)
    open_clip = clip(NOW - 100, [True, False], False)
    return app, TestClient(create_app(app)), open_clip


def marks(c, eid):
    return [(b["dog_id"], b["stage"]) for b in c.get(f"/api/episodes/{eid}?all_kinds=true").json()["barks"]]


def test_learn_apply_and_take_back(tmp_path):
    app, c, (eid, ids) = make(tmp_path)
    stage = learn.train(app.store, MODEL)
    assert stage["counts"] == {"barks": 36, "non_barks": 36, "days": 6}
    assert stage["results"]["5"]["removed"] > 0.8 and stage["results"]["5"]["lost"] <= 0.05
    assert learn.problem(stage, 5) is None

    assert learn.apply(app.store, stage, 5) == {"judged": 2, "set_aside": 1}
    assert marks(c, eid) == [(None, False), (0, True)]
    app.retrain()                                           # matching the dogs again keeps it
    assert marks(c, eid) == [(None, False), (0, True)]
    assert learn.apply(app.store, stage, 5)["judged"] == 0  # each bark is judged once

    assert c.post("/api/learn/undo").json() == {"restored": 1}
    assert marks(c, eid)[1][1] is False and marks(c, eid)[1][0] != 0
    app.shutdown()


def test_your_label_beats_the_stage(tmp_path):
    app, c, (eid, ids) = make(tmp_path)
    learn.apply(app.store, learn.train(app.store, MODEL), 5)
    c.post("/api/barks/label", json={"bark_ids": [ids[1]], "dog_id": None})      # "it was barking"
    app.retrain()
    assert marks(c, eid)[1][1] is False and marks(c, eid)[1][0] != 0
    app.shutdown()


def test_checked_clips_are_left_alone(tmp_path):
    app, c, (eid, ids) = make(tmp_path)
    app.store.set_episode(eid, reviewed=1)
    assert learn.apply(app.store, learn.train(app.store, MODEL), 5)["judged"] == 0
    app.shutdown()


def test_too_little_to_apply(tmp_path):
    app, c, (eid, ids) = make(tmp_path, days=3)
    stage = learn.train(app.store, MODEL)
    assert learn.problem(stage, 5)
    assert c.post("/api/learn/apply").status_code == 409
    app.shutdown()


def test_download_upload_and_delete(tmp_path):
    app, c, _ = make(tmp_path)
    assert c.get("/api/learn/file").status_code == 404
    learn.train(app.store, MODEL)
    data = c.get("/api/learn/file").json()
    assert c.delete("/api/learn/file").json()["stage"] is None
    got = c.put("/api/learn/file", json=data).json()
    assert got["stage"]["source"] == "upload" and got["problem"] is None
    for broken in ({}, {**data, "base": "yamnet"}, {**data, "w": data["w"][:3]}, {**data, "sd": [0] * learn.SIZE}):
        assert c.put("/api/learn/file", json=broken).status_code == 400
    app.shutdown()


def test_daily_applies_once_a_day(tmp_path):
    app, c, (eid, ids) = make(tmp_path)
    learn.train(app.store, MODEL)
    app.apply_daily()
    assert not learn.set_aside(app.store)                   # "manual" is the default
    assert c.put("/api/settings", json={"values": {"learn.apply": "daily"}}).status_code == 200
    app.apply_daily()
    assert learn.set_aside(app.store) == {ids[1]}
    learn.take_back(app.store)
    app.apply_daily()
    assert not learn.set_aside(app.store)                   # already done today
    app.shutdown()


class Frames:
    id, CONTEXT, post, STEP, FROM, TO = MODEL, 16000, 16000, 640, -0.1, 0.6

    def frames(self, x):
        return np.full((50, learn.CLASSES), 0.2)

    def _summary(self, p):
        return float(p.max()), {}


def test_features_have_the_expected_size():
    score, x = learn.features(Frames(), window_of(np.zeros(48000, np.float32)), 16000)
    assert score == 0.2 and x.shape == (learn.SIZE,)
