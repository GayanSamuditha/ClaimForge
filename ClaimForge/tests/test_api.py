from fastapi.testclient import TestClient

from noteforge.app.main import app

client = TestClient(app)


def test_health_status_ok():
    r = client.get("/health")
    assert r.status_code == 200


def test_health_body():
    r = client.get("/health")
    assert r.json() == {"status": "ok", "service": "noteforge"}


def test_health_content_type_json():
    r = client.get("/health")
    assert "application/json" in r.headers["content-type"]


def test_unknown_route_returns_404():
    r = client.get("/nonexistent")
    assert r.status_code == 404


def test_health_post_not_allowed():
    r = client.post("/health")
    assert r.status_code == 405
