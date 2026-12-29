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


def test_missed_barks_are_counted_in_checked_clips(tmp_path):
    import wave
    app, c = _app(tmp_path)
    sr = 16000
    x = np.random.default_rng(1).normal(0, 0.002, sr * 6).astype(np.float32)
    for t0 in (1.0, 4.0):
        n = int(0.15 * sr)
        x[int(t0 * sr):int(t0 * sr) + n] += 0.4 * np.sin(2 * np.pi * 600 * np.arange(n) / sr)
    path = tmp_path / "c.wav"
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(sr); w.writeframes((x * 32767).astype("<i2").tobytes())
    eid = app.store.create_episode(1001.0, str(path), 1000.0, app.model_id())
    app.store.add_bark(eid, 1001.0, 0.15, 0.6, -20.0, None)
    app.store.finish_episode(eid, 1001.15, 1, -20.0, 0.6, 6.0)
    other = app.store.create_episode(2001.0, str(path), 2000.0, app.model_id())
    app.store.add_bark(other, 2001.0, 0.15, 0.6, -20.0, None)
    app.store.finish_episode(other, 2001.15, 1, -20.0, 0.6, 6.0)

    m = c.get("/api/accuracy").json()["missed"]
    assert m["checked_clips"] == 0 and m["found_share"] is None and m["to_check"] == 2
    assert c.get("/api/accuracy/next-clip").json()["id"] in (eid, other)
    assert c.get(f"/api/episodes/{eid}?all_kinds=true").json()["checked"] is False

    c.post(f"/api/episodes/{other}/checked", json={"checked": True})          # "nothing missed": 1 found
    c.post(f"/api/episodes/{eid}/barks", json={"offset": 4.0})                # one found, one missed
    m = c.get("/api/accuracy").json()["missed"]
    assert (m["checked_clips"], m["found"], m["missed"], m["found_share"]) == (2, 2, 1, 0.667)
    assert m["outside_share"] == 1.0 and m["to_check"] == 0                   # 4.0 s lies after the logged span
    assert c.get("/api/accuracy/next-clip").json()["id"] is None
    assert c.get(f"/api/episodes/{eid}?all_kinds=true").json()["checked"] is True
    # undoing the add takes the missed bark out of the count again
    undo = c.post(f"/api/episodes/{eid}/barks", json={"offset": 2.5}).json()["undo"]    # a second add, then undo it
    c.post("/api/labels/restore", json=undo)
    m = c.get("/api/accuracy").json()["missed"]
    assert m["missed"] == 1
    assert c.post(f"/api/episodes/{eid}/barks", json={"offset": 1.05}).status_code == 400      # a bark is already there
    c.post(f"/api/episodes/{other}/checked", json={"checked": False})
    assert c.get("/api/accuracy").json()["missed"]["checked_clips"] == 1
    app.shutdown()
