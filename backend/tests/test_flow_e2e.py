"""End-to-end run of the whole pipeline against procedurally generated media.

Everything here is offline: no camera, no external identity service, no ASR.
"""
import random
import time

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

import synthetic
from app.main import app

client = TestClient(app)


def _face(seed: int):
    """Deterministic media: the same bytes on every run, so a failure is a real one."""
    rng = random.Random(seed)
    np.random.seed(seed)
    return synthetic.render_face(320, yaw=0, mouth=0.1, rng=rng), rng


@pytest.fixture(scope="module")
def media(tmp_path_factory):
    d = tmp_path_factory.mktemp("media")
    selfie = d / "selfie.jpg"
    img, _ = _face(3)
    cv2.imwrite(str(selfie), img)
    spoof = d / "spoof.jpg"
    img2, rng = _face(4)
    cv2.imwrite(str(spoof), synthetic.spoof_transform(img2, "screen", rng))
    return {"dir": d, "selfie": selfie, "spoof": spoof}


def start():
    r = client.post("/api/v1/sessions", json={"client": "pytest"})
    assert r.status_code == 200
    return r.json()


def submit(sid, step, files=None, payload=None):
    if files:
        return client.post(f"/api/v1/sessions/{sid}/steps/{step}", files=files)
    return client.post(f"/api/v1/sessions/{sid}/steps/{step}", json=payload or {})


def test_health_reports_models():
    body = client.get("/api/v1/health").json()
    assert body["status"] == "ok"
    assert body["models"]["antispoof"]["loaded"]
    assert body["models"]["avsync"]["loaded"]


def test_pipeline_is_described_for_the_ui():
    steps = client.get("/api/v1/pipeline").json()["steps"]
    assert [s["type"] for s in steps] == [
        "face_capture", "head_turn", "identity_form", "speech_challenge", "completion"]


def test_full_happy_path(media):
    state = start()
    sid = state["session"]["id"]
    assert state["current_step"]["id"] == "selfie"

    with open(media["selfie"], "rb") as f:
        state = submit(sid, "selfie", files={"image": ("s.jpg", f, "image/jpeg")}).json()
    assert state["session"]["records"]["selfie"]["passed"], \
        state["session"]["records"]["selfie"]["reasons"]

    sequence = state["current_step"]["params"]["sequence"]
    turn = synthetic.make_head_turn_clip(media["dir"] / "turn.mp4", sequence, 5.0, 256, seed=3)
    with open(turn, "rb") as f:
        state = submit(sid, "head_liveness", files={"video": ("t.mp4", f, "video/mp4")}).json()
    rec = state["session"]["records"]["head_liveness"]
    assert rec["passed"], rec["reasons"]

    state = submit(sid, "identity", payload={
        "national_id": "0499370899", "first_name": "علی",
        "last_name": "رضایی", "birth_date": "1370/05/12"}).json()
    assert state["session"]["records"]["identity"]["passed"]

    assert state["current_step"]["params"]["sentence"]
    # a real user cannot hand back a clip longer than the challenge has existed
    talk = synthetic.make_talking_clip(media["dir"] / "talk.mp4", 3.0, 256, seed=11)
    time.sleep(1.5)
    with open(talk, "rb") as f:
        state = submit(sid, "spoken_challenge",
                       files={"video": ("v.mp4", f, "video/mp4")}).json()
    rec = state["session"]["records"]["spoken_challenge"]
    assert rec["passed"], rec["reasons"]

    assert state["session"]["status"] == "passed"
    result = client.get(f"/api/v1/sessions/{sid}/result").json()
    assert result["status"] == "passed" and result["reference"]


def test_spoofed_selfie_is_rejected(media):
    sid = start()["session"]["id"]
    with open(media["spoof"], "rb") as f:
        state = submit(sid, "selfie", files={"image": ("s.jpg", f, "image/jpeg")}).json()
    rec = state["session"]["records"]["selfie"]
    assert not rec["passed"]
    assert "presentation_attack_suspected" in rec["reasons"]


def test_wrong_head_sequence_is_rejected(media):
    state = start()
    sid = state["session"]["id"]
    with open(media["selfie"], "rb") as f:
        state = submit(sid, "selfie", files={"image": ("s.jpg", f, "image/jpeg")}).json()
    wanted = state["current_step"]["params"]["sequence"]
    wrong = list(reversed(wanted))
    clip = synthetic.make_head_turn_clip(media["dir"] / "wrong.mp4", wrong, 5.0, 256, seed=4)
    with open(clip, "rb") as f:
        state = submit(sid, "head_liveness", files={"video": ("t.mp4", f, "video/mp4")}).json()
    rec = state["session"]["records"]["head_liveness"]
    assert not rec["passed"]
    assert "head_movement_not_matching_challenge" in rec["reasons"]


def test_desynced_answer_is_rejected(media):
    """A re-dubbed clip: lips and audio no longer line up."""
    state = start()
    sid = state["session"]["id"]
    with open(media["selfie"], "rb") as f:
        state = submit(sid, "selfie", files={"image": ("s.jpg", f, "image/jpeg")}).json()
    seq = state["current_step"]["params"]["sequence"]
    turn = synthetic.make_head_turn_clip(media["dir"] / "turn2.mp4", seq, 5.0, 256, seed=5)
    with open(turn, "rb") as f:
        submit(sid, "head_liveness", files={"video": ("t.mp4", f, "video/mp4")})
    submit(sid, "identity", payload={"national_id": "0499370899", "first_name": "علی",
                                     "last_name": "رضایی", "birth_date": "1370/05/12"})
    bad = synthetic.make_talking_clip(media["dir"] / "dub.mp4", 3.0, 256,
                                      audio_shift_s=0.6, seed=12)
    time.sleep(1.5)
    with open(bad, "rb") as f:
        state = submit(sid, "spoken_challenge",
                       files={"video": ("v.mp4", f, "video/mp4")}).json()
    rec = state["session"]["records"]["spoken_challenge"]
    assert not rec["passed"]
    assert "audio_video_out_of_sync" in rec["reasons"]


def test_identity_rejects_bad_national_id():
    sid = start()["session"]["id"]
    r = submit(sid, "identity", payload={"national_id": "1234567890",
                                         "first_name": "a", "last_name": "b",
                                         "birth_date": "x"})
    assert r.status_code == 409     # steps must be completed in order
