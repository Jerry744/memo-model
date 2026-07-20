"""
Tests for Memo Model v2 ML Backend API.

Run: pip install -r requirements-test.txt && pytest test_api.py -v
"""

import json
import pytest
from model import MemoModelV2Backend


@pytest.fixture
def client():
    from label_studio_ml.api import init_app
    app = init_app(model_class=MemoModelV2Backend)
    app.config["TESTING"] = True
    with app.test_client() as c:
        yield c


def test_health(client):
    """Verify backend is up."""
    resp = client.get("/")
    assert resp.status_code == 200
    data = json.loads(resp.data)
    assert data.get("status") == "UP"


def test_predict_with_image(client):
    """Test predict returns PolygonLabels + Choices format."""
    request = {
        "tasks": [{
            "id": 1,
            "data": {
                "image": "/data/upload/1/sample.jpg",
            },
        }],
        "label_config": """
<View>
  <Choices name="clarity" toName="image" required="true" choice="single-radio" showInline="true">
    <Choice value="ready-to-capture" alias="清晰，可按快门"/>
    <Choice value="blurry-image" alias="模糊，不可按快门"/>
    <Choice value="no-memo-in-sight" alias="产品不在图片内，不可按快门"/>
    <Choice value="partial-memo" alias="产品不完整，不可按快门"/>
  </Choices>
  <Image name="image" value="$image" zoom="true" rotateControl="true"/>
  <PolygonLabels name="whiteboard" toName="image" strokeWidth="3" pointSize="small" opacity="0.7" fillOpacity="0.2">
    <Label value="whiteboard" background="pink"/>
  </PolygonLabels>
</View>
        """,
    }

    resp = client.post(
        "/predict",
        data=json.dumps(request),
        content_type="application/json",
    )
    assert resp.status_code == 200
    data = json.loads(resp.data)

    assert "results" in data
    results = data["results"]
    assert len(results) == 1
    pred = results[0]
    assert "model_version" in pred
    assert "result" in pred

    result_list = pred["result"]
    if result_list:
        types = {r["type"] for r in result_list}
        # Should always have choices; polygon depends on clarity classification
        assert "choices" in types
        for r in result_list:
            if r["type"] == "polygonlabels":
                # 5 points (4 corners + closing point)
                assert len(r["value"]["points"]) == 5
                assert r["value"]["points"][0] == r["value"]["points"][4]
            elif r["type"] == "choices":
                assert "choices" in r["value"]
                assert len(r["value"]["choices"]) == 1
