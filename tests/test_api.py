"""End-to-end tests through the HTTP layer."""


def test_home_page_lists_symptoms(client):
    r = client.get("/")
    assert r.status_code == 200
    assert "What symptoms are you experiencing?" in r.text
    assert '<option value="fever">' in r.text


def test_security_headers_present(client):
    r = client.get("/")
    assert "default-src 'self'" in r.headers["content-security-policy"]
    assert r.headers["x-frame-options"] == "DENY"


def test_health_reports_model(client):
    assert client.get("/health").json()["status"] == "ok"


# ----- form validation -----
def test_empty_form_shows_validation_error(client):
    r = client.post("/predict", data={"other": ""})
    assert r.status_code == 422
    assert "Please enter at least one symptom" in r.text


def test_invalid_input_is_rejected_and_escaped(client):
    r = client.post("/predict", data={"other": "<script>alert(1)</script>"})
    assert r.status_code == 422
    assert "<script>alert(1)</script>" not in r.text
    assert "&lt;script&gt;" in r.text


def test_form_keeps_selected_symptoms_after_error(client):
    r = client.post("/predict", data={"symptoms": ["fever"], "other": "bad<>"})
    assert r.status_code == 422
    assert 'value="fever"' in r.text


# ----- results -----
def test_valid_form_shows_results_with_confidence(client):
    r = client.post("/predict", data={"symptoms": ["high fever", "chills", "body aches"], "other": "cough"})
    assert r.status_code == 200
    assert "Influenza (Flu)" in r.text
    assert 'role="progressbar"' in r.text
    assert "Save results" in r.text


def test_unrecognised_symptoms_handled_gracefully(client):
    r = client.post("/predict", data={"other": "glowing ears"})
    assert r.status_code == 200
    assert "no prediction can be made" in r.text
    assert "Save results" not in r.text


def test_low_confidence_warning(client):
    r = client.post("/predict", data={"symptoms": ["fatigue"]})
    assert r.status_code == 200
    assert "alert-warn" in r.text


# ----- save flow -----
def test_save_list_view_download_delete(client):
    r = client.post("/save", data={"symptoms": ["sneezing", "itchy eyes"], "label": "Hay fever?"},
                    follow_redirects=False)
    assert r.status_code == 303
    location = r.headers["location"]
    assert location.startswith("/saved/")
    rid = int(location.split("/")[2].split("?")[0])

    detail = client.get(location)
    assert "Result saved." in detail.text and "Seasonal Allergies" in detail.text

    assert "Hay fever?" in client.get("/saved").text

    dl = client.get(f"/saved/{rid}/download")
    assert dl.headers["content-disposition"].startswith("attachment")
    assert dl.json()["result"]["predictions"][0]["condition"] == "Seasonal Allergies"

    assert client.post(f"/saved/{rid}/delete", follow_redirects=False).status_code == 303
    assert client.get(f"/saved/{rid}").status_code == 404


def test_save_recomputes_prediction_server_side(client):
    # Extra form fields (e.g. a forged condition/score) are ignored.
    r = client.post("/save", data={"symptoms": ["sneezing"], "condition": "Fake", "confidence": "1.0"})
    assert "Fake" not in r.text


def test_save_rejects_empty(client):
    assert client.post("/save", data={}).status_code == 422


def test_missing_saved_result_404(client):
    assert client.get("/saved/9999").status_code == 404
    assert client.get("/saved/9999/download").status_code == 404


def test_empty_saved_list(client):
    assert "No saved results yet" in client.get("/saved").text


# ----- JSON API -----
def test_api_predict(client):
    r = client.post("/api/predict", json={"symptoms": ["burning urination", "frequent urination"]})
    body = r.json()
    assert r.status_code == 200
    assert body["status"] == "ok"
    assert body["predictions"][0]["condition"] == "Urinary Tract Infection"


def test_api_predict_validation(client):
    assert client.post("/api/predict", json={"symptoms": []}).status_code == 422
    assert client.post("/api/predict", json={}).status_code == 422


def test_api_symptoms(client):
    assert "fever" in client.get("/api/symptoms").json()["symptoms"]


# ----- error handling when model is unavailable -----
def test_model_unavailable_degrades_gracefully(client_without_model):
    c = client_without_model
    assert c.get("/").status_code == 200
    assert c.get("/health").json()["status"] == "degraded"
    r = c.post("/predict", data={"other": "fever"})
    assert r.status_code == 503
    assert "Prediction service unavailable" in r.text
    assert c.post("/api/predict", json={"symptoms": ["fever"]}).status_code == 503


def test_prediction_exception_shows_error_page(client, monkeypatch):
    def boom(_):
        raise RuntimeError("boom")
    monkeypatch.setattr(client.app.state.predictor._bundle.model, "predict_proba", boom)
    r = client.post("/predict", data={"other": "fever"})
    assert r.status_code == 500
    assert "Something went wrong" in r.text
    assert client.post("/api/predict", json={"symptoms": ["fever"]}).status_code == 500


def test_timestamp_filter():
    from app.main import _format_timestamp
    assert _format_timestamp("2026-12-02T05:53:15+00:00") == "02 Dec 2026, 05:53 UTC"
    assert _format_timestamp("garbage") == "garbage"
