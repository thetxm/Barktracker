"""The Accuracy page: thresholds and dog matching judged by the barks you labelled."""
import numpy as np
from fastapi.testclient import TestClient

from barktracker import features as F
from barktracker.app import BarkApp
from barktracker.config import Config
from barktracker.web import create_app


def _app(tmp_path):
    app = BarkApp(Config(data_dir=str(tmp_path), timezone="Europe/Berlin"), None, start_detector=False)
    return app, TestClient(create_app(app))


def test_accuracy_without_labels(tmp_path):
    app, c = _app(tmp_path)
    r = c.get("/api/accuracy").json()
    assert r["labelled"] == 0 and r["matching"]["ready"] is False
    assert r["sweeps"]["barks"] == 0 and r["sweeps"]["score"][0]["barks"] is None
    app.shutdown()


def test_accuracy_with_labels(tmp_path):
    app, c = _app(tmp_path)
    rng = np.random.default_rng(3)
    dim = 2 * F.N_MELS + 8
    a = c.post("/api/dogs", json={"name": "Rex"}).json()["id"]
    b = c.post("/api/dogs", json={"name": "Fido"}).json()["id"]
    eid = app.store.create_episode(1000.0, None, 1000.0, app.model_id())
    for i in range(30):
        who, centre = (a, 0.0) if i % 2 == 0 else (b, 4.0)
        bid = app.store.add_bark(eid, 1000.0 + i, 0.2, 0.3 + 0.01 * i, -40.0 - i * 0.1,
                                 (rng.normal(centre, 0.3, dim)).astype(np.float32))
        app.store.label_barks([bid], who)
    for i in range(6):                                    # false alarms: quieter, lower score
        bid = app.store.add_bark(eid, 1100.0 + i, 0.2, 0.12, -47.0, rng.normal(-4.0, 0.3, dim).astype(np.float32))
        app.store.label_barks([bid], 0)
    app.store.finish_episode(eid, 1130.0, 36, -40.0, 0.6, 140.0)
    app.retrain()
    r = c.get("/api/accuracy").json()
    s, m = r["sweeps"], r["matching"]
    assert s["barks"] == 30 and s["false_alarms"] == 6
    low, high = s["score"][0], s["score"][-1]               # a bark score of 5% keeps everything, 80% almost nothing
    assert low["barks"] == 1.0 and low["false_alarms"] == 1.0 and high["barks"] == 0.0
    assert m["ready"] and m["samples"] == 36 and m["right_when_answered"] >= 0.95
    assert [p["name"] for p in m["per_class"] if p["id"] == a] == ["Rex"]
    assert sum(map(sum, m["matrix"])) == 36
    assert c.get("/api/accuracy?days=7").status_code == 200
    app.shutdown()
