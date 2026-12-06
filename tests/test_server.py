import string

import numpy as np
import torch
from fastapi.testclient import TestClient

from fingercoach.data import preprocess
from fingercoach.models import build_model
from fingercoach.scoring import Scorer
from server.app import create_app

TOKENS = ["<blank>", " "] + list(string.ascii_lowercase)


def hand_track(n, rng):
    """A plausible right hand in pixels: fixed shape plus small motion."""
    base = rng.normal(size=(21, 2)) * 40 + [640, 360]
    base[0] = [640, 460]  # wrist below the fingers
    return [(base + rng.normal(size=(21, 2)) * 3).tolist() for _ in range(n)]


def client(samples=()):
    torch.manual_seed(0)
    model = build_model("conv", preprocess.NUM_FEATURES, len(TOKENS), dim=32, depth=3).eval()
    return TestClient(create_app(Scorer(model, TOKENS), samples, dict(model="conv")))


def test_score_attempt_from_browser_frames():
    rng = np.random.default_rng(0)
    track = hand_track(60, rng)
    frames = [dict(t=i / 30, landmarks=None if i in (10, 11) else track[i], handedness="Right") for i in range(60)]
    res = client().post("/api/score", json=dict(target="  Hello ", frames=frames))
    assert res.status_code == 200
    out = res.json()
    assert out["ok"] and out["target"] == "hello" and len(out["letters"]) == 5
    assert out["hand_frames"] == 58 and out["fps"] == 30.0
    assert len(out["replay"]["landmarks"]) == len(out["replay"]["times"]) == 58  # the two missing frames stay gaps
    assert all(x["t_end"] > x["t_start"] for x in out["letters"])


def test_quality_gate_and_validation():
    c = client()
    no_hand = c.post("/api/score", json=dict(target="cat", frames=[dict(t=i / 30) for i in range(30)])).json()
    assert no_hand["ok"] is False and no_hand["reason"] == "no_hand"
    track = hand_track(4, np.random.default_rng(1))
    short = c.post("/api/score", json=dict(target="alphabet", frames=[dict(t=i / 30, landmarks=p) for i, p in enumerate(track)]))
    assert short.json()["reason"] == "too_short"
    assert c.post("/api/score", json=dict(target="c4t", frames=[])).status_code == 400
    assert c.post("/api/score", json=dict(target="cat", frames=[dict(t=0, landmarks=[[1, 2]] * 5)])).status_code == 400


def test_recorded_samples_and_static_page():
    rng = np.random.default_rng(2)
    sample = dict(label="ab", landmarks=rng.normal(size=(40, 21, 2)).astype(np.float32), times=np.arange(40) / 30)
    c = client([sample])
    assert c.get("/api/samples").json() == [dict(id=0, label="ab")]
    assert len(c.get("/api/samples/0").json()["replay"]["times"]) == 40
    out = c.post("/api/samples/0/score", json=dict(target="ba")).json()
    assert out["ok"] and out["signed"] == "ab" and out["target"] == "ba"
    assert c.get("/api/samples/3").status_code == 404
    assert "FingerCoach" in c.get("/").text and c.get("/static/app.js").status_code == 200
    assert c.get("/api/info").json()["samples"] == 1


def test_record_dir_and_webcam_check(tmp_path, monkeypatch):
    import json
    import sys

    from scripts import webcam_check

    record_dir = tmp_path / "webcam"
    torch.manual_seed(0)
    model = build_model("conv", preprocess.NUM_FEATURES, len(TOKENS), dim=32, depth=3).eval()
    c = TestClient(create_app(Scorer(model, TOKENS), (), dict(model="conv"), record_dir=str(record_dir)))
    track = hand_track(60, np.random.default_rng(3))
    for target in ("hello", "cat"):
        frames = [dict(t=i / 30, landmarks=p, handedness="Right") for i, p in enumerate(track)]
        assert c.post("/api/score", json=dict(target=target, frames=frames)).json()["ok"]
    files = sorted(record_dir.glob("*.json"))
    assert len(files) == 2
    rec = json.loads(files[0].read_text())
    assert rec["target"] in ("hello", "cat") and len(rec["frames"]) == 60 and rec["result"]["ok"]
    rec["signed"] = "hallo" if rec["target"] == "hello" else "cut"  # a deliberate one-letter mistake
    files[0].write_text(json.dumps(rec))

    ckpt = tmp_path / "model.pt"
    torch.save(dict(model=model.state_dict(), tokens=TOKENS, num_features=preprocess.NUM_FEATURES,
                    config=dict(model="conv", model_args=dict(dim=32, depth=3))), ckpt)
    out = tmp_path / "check.json"
    monkeypatch.setattr(sys, "argv", ["webcam_check", "--dir", str(record_dir), "--run", f"x={ckpt}", "--out", str(out)])
    webcam_check.main()
    report = json.loads(out.read_text())["models"]["x"]
    assert report["scored"] == 2 and report["deliberate_substitutions"]["n"] == 1
    assert webcam_check.substitution("hello", "hallo") == (1, "a") and webcam_check.substitution("ab", "abc") is None


def test_samples_file_round_trip(tmp_path):
    from server.app import read_samples, save_samples

    rng = np.random.default_rng(4)
    samples = [dict(label=l, landmarks=rng.normal(size=(n, 21, 2)).astype(np.float32), times=np.arange(n) / 30)
               for l, n in (("maria", 50), ("cat", 31))]
    save_samples(samples, tmp_path / "samples.npz")
    back = read_samples(tmp_path / "samples.npz")
    assert [s["label"] for s in back] == ["maria", "cat"]
    np.testing.assert_allclose(back[1]["landmarks"], samples[1]["landmarks"], atol=2e-3)
    np.testing.assert_allclose(back[0]["times"], samples[0]["times"], atol=1e-6)


def test_live_preview():
    torch.manual_seed(1)
    stream = build_model("bigru", preprocess.NUM_FEATURES, len(TOKENS), dim=32, hidden=24, layers=2,
                         conv_kernel=5, bidirectional=False).eval()
    model = build_model("conv", preprocess.NUM_FEATURES, len(TOKENS), dim=32, depth=3).eval()
    c = TestClient(create_app(Scorer(model, TOKENS), (), dict(model="conv"), preview=Scorer(stream, TOKENS)))
    assert c.get("/api/info").json()["preview"] is True
    track = hand_track(20, np.random.default_rng(5))
    out = c.post("/api/preview", json=dict(frames=[dict(t=i / 30, landmarks=p) for i, p in enumerate(track)])).json()
    assert isinstance(out["text"], str) and out["hand_frames"] == 20
    assert c.post("/api/preview", json=dict(frames=[dict(t=0.0)])).json() == dict(text="", hand_frames=0)
    assert client().post("/api/preview", json=dict(frames=[])).status_code == 404
    assert client().get("/api/info").json()["preview"] is False
