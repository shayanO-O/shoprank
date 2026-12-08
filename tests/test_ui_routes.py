from pathlib import Path
import httpx
from fastapi.testclient import TestClient

from src.serving.router import RouterConfig, TrafficRouter, create_router_app


def _make_client():
    def mock_handler(request: httpx.Request):
        url = str(request.url)
        if url.endswith("/recommend"):
            return httpx.Response(
                200,
                json={
                    "user_id": 108,
                    "recommendations": [{"item_id": 296, "score": 0.91, "rank": 1}],
                    "model_version": "champion",
                    "latency_ms": 3.4,
                },
            )
        if url.endswith("/feedback"):
            return httpx.Response(200, json={"status": "recorded"})
        return httpx.Response(404)

    router = TrafficRouter(config=RouterConfig(canary_weight=0, shadow_enabled=False))
    router.http_client = httpx.AsyncClient(transport=httpx.MockTransport(mock_handler))
    app = create_router_app(router=router)
    return TestClient(app)


def test_ui_pages_and_static_assets_return_200():
    client = _make_client()

    res_index = client.get("/")
    assert res_index.status_code == 200
    assert "text/html" in res_index.headers["content-type"]
    assert "FilmsCart" in res_index.text

    res_login = client.get("/login")
    assert res_login.status_code == 200
    assert "Choose a shopper account" in res_login.text

    res_about = client.get("/about")
    assert res_about.status_code == 200
    assert "ABOUT FILMSCART &amp; SHOPRANK" in res_about.text

    res_logo = client.get("/static/assets/logo.svg")
    assert res_logo.status_code == 200
    assert "svg" in res_logo.headers["content-type"]

    res_theme = client.get("/static/css/theme.css")
    assert res_theme.status_code == 200
    assert "#E50914" in res_theme.text

    res_catalog = client.get("/ui/catalog")
    assert res_catalog.status_code == 200
    catalog = res_catalog.json()
    assert isinstance(catalog, dict)
    assert len(catalog) >= 1500
    sample = catalog.get("296")
    assert sample is not None
    assert sample["title"] == "Pulp Fiction"
    assert sample["poster_url"] is None or sample["poster_url"].startswith("https://image.tmdb.org/")


def test_existing_api_routes_preserved_with_ui_mounted():
    client = _make_client()

    assert client.get("/docs").status_code == 200
    assert client.get("/healthz").status_code == 200
    assert client.get("/routing/status").status_code == 200

    res_rec = client.post("/recommend", json={"user_id": 108, "top_k": 1})
    assert res_rec.status_code == 200
    assert res_rec.json()["recommendations"][0]["item_id"] == 296

    res_fb = client.post("/feedback", json={"user_id": 108, "item_id": 296})
    assert res_fb.status_code == 200
    assert res_fb.json()["status"] == "forwarded"


def test_team_avatars_share_identical_skin_tone():
    avatars_dir = Path("src/serving/static/assets/avatars")
    for name in ("musab.svg", "shayan.svg", "abubakar.svg"):
        svg = (avatars_dir / name).read_text(encoding="utf-8")
        assert "#F1D2B8" in svg, f"Missing primary skin tone in {name}"
        assert "#DFB99B" in svg, f"Missing shadow skin tone in {name}"
