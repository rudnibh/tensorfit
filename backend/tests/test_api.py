"""API integration tests for TensorFit FastAPI backend."""

from __future__ import annotations

from fastapi.testclient import TestClient

from backend.app.main import app


def test_health_and_hardware_endpoints():
    with TestClient(app) as client:
        r = client.get("/health")
        assert r.status_code == 200
        assert r.json()["status"] == "ok"

        hw = client.get("/api/hardware")
        assert hw.status_code == 200
        assert "cpu" in hw.json()
        assert "software" in hw.json()

        sys_r = client.get("/api/system")
        assert sys_r.status_code == 200
        assert "stats" in sys_r.json()


def test_models_analyze_and_reject_pickle_upload():
    with TestClient(app) as client:
        m = client.get("/api/models")
        assert m.status_code == 200
        names = [x["name"] for x in m.json()["builtin"]]
        assert "mlp" in names and "resnet18" in names

        an = client.post("/api/models/analyze", json={"model_name": "mlp", "batch_size": 2, "config": {"hidden_dim": 64, "input_dim": 32}})
        assert an.status_code == 200
        assert an.json()["total_params"] > 0

        # Reject non-.onnx uploads (never deserialize untrusted pickle!)
        bad = client.post(
            "/api/models/analyze-onnx",
            files={"file": ("evil.pt", b"picklebytes", "application/octet-stream")},
        )
        assert bad.status_code == 400


def test_experiments_and_notes_lifecycle():
    with TestClient(app) as client:
        created = client.post(
            "/api/experiments",
            json={"name": "API Smoke Experiment", "hypothesis": "H1 test", "config": {"dim": 64}},
        )
        assert created.status_code == 201
        exp_id = created.json()["id"]

        note = client.post(
            "/api/research/notes",
            json={"experiment_id": exp_id, "title": "Observation", "content": "Recorded cleanly."},
        )
        assert note.status_code == 201

        exp_detail = client.get(f"/api/experiments/{exp_id}")
        assert exp_detail.status_code == 200
        assert len(exp_detail.json()["notes"]) >= 1

        exp_md = client.get(f"/api/experiments/{exp_id}/export?format=md")
        assert exp_md.status_code == 200
        assert "API Smoke Experiment" in exp_md.text
