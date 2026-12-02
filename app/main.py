"""FastAPI application: HTML pages + a small JSON API.

Routes are intentionally thin - validation lives in ``schemas``, ML logic in
``predictor`` and persistence in ``storage``.
"""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager
from datetime import datetime
from pathlib import Path

from fastapi import FastAPI, Form, Request
from fastapi.responses import HTMLResponse, JSONResponse, RedirectResponse, Response
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from pydantic import ValidationError

from app.config import Settings
from app.predictor import ModelUnavailableError, PredictionError, SymptomPredictor
from app.schemas import PredictionResult, SymptomInput
from app.storage import ResultStore

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
logger = logging.getLogger("healthtrack")

BASE_DIR = Path(__file__).resolve().parent
templates = Jinja2Templates(directory=BASE_DIR / "templates")


def _format_timestamp(value: str) -> str:
    """'2026-12-02T05:53:15+00:00' -> '02 Dec 2026, 05:53 UTC' (falls back to raw)."""
    try:
        return datetime.fromisoformat(value).strftime("%d %b %Y, %H:%M UTC")
    except (TypeError, ValueError):
        return value


templates.env.filters["timestamp"] = _format_timestamp

SECURITY_HEADERS = {
    "Content-Security-Policy": "default-src 'self'; img-src 'self' data:; object-src 'none'; frame-ancestors 'none'",
    "X-Content-Type-Options": "nosniff",
    "X-Frame-Options": "DENY",
    "Referrer-Policy": "no-referrer",
}


def _validation_messages(exc: ValidationError) -> list[str]:
    return [err["msg"].removeprefix("Value error, ") for err in exc.errors()]


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or Settings.from_env()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.store = ResultStore(settings.db_path)
        try:
            app.state.predictor = SymptomPredictor.load(settings)
        except ModelUnavailableError:
            # Keep serving pages; prediction routes will return a friendly 503.
            logger.exception("Model unavailable - predictions disabled")
            app.state.predictor = None
        yield

    app = FastAPI(title="HealthTrack AI - Symptom Checker", version="1.0.0", lifespan=lifespan)
    app.mount("/static", StaticFiles(directory=BASE_DIR / "static"), name="static")

    @app.middleware("http")
    async def add_security_headers(request: Request, call_next):
        response = await call_next(request)
        response.headers.update(SECURITY_HEADERS)
        return response

    # ---------------- helpers ----------------
    def predictor_or_none(request: Request) -> SymptomPredictor | None:
        return getattr(request.app.state, "predictor", None)

    def known_symptoms(request: Request) -> list[str]:
        p = predictor_or_none(request)
        return p.symptoms if p else []

    def render_error(request: Request, status: int, title: str, detail: str) -> HTMLResponse:
        return templates.TemplateResponse(
            request, "error.html", {"title": title, "detail": detail}, status_code=status
        )

    def run_prediction(request: Request, data: SymptomInput) -> PredictionResult | HTMLResponse:
        predictor = predictor_or_none(request)
        if predictor is None:
            return render_error(request, 503, "Prediction service unavailable",
                                "The model could not be loaded. Please try again later.")
        try:
            return predictor.predict(data.symptoms)
        except PredictionError:
            return render_error(request, 500, "Something went wrong",
                                "We couldn't process your symptoms right now. Please try again.")

    # ---------------- HTML pages ----------------
    @app.get("/", response_class=HTMLResponse)
    async def index(request: Request):
        return templates.TemplateResponse(
            request, "index.html",
            {"symptoms": known_symptoms(request), "errors": [], "selected": [], "other": ""},
        )

    @app.post("/predict", response_class=HTMLResponse)
    async def predict_form(
        request: Request,
        symptoms: list[str] = Form(default_factory=list),
        other: str = Form(default="", max_length=600),
    ):
        try:
            data = SymptomInput(symptoms=[*symptoms, other])
        except ValidationError as exc:
            return templates.TemplateResponse(
                request, "index.html",
                {"symptoms": known_symptoms(request), "errors": _validation_messages(exc),
                 "selected": [s for s in symptoms if s][:20], "other": other},
                status_code=422,
            )
        result = run_prediction(request, data)
        if isinstance(result, HTMLResponse):
            return result
        return templates.TemplateResponse(request, "results.html", {"result": result, "saved": None})

    @app.post("/save")
    async def save_result(
        request: Request,
        symptoms: list[str] = Form(default_factory=list),
        label: str = Form(default="", max_length=200),
    ):
        # Re-run the prediction server-side rather than trusting client-sent
        # conditions/scores, so saved results can't be tampered with.
        try:
            data = SymptomInput(symptoms=symptoms)
        except ValidationError as exc:
            return render_error(request, 422, "Could not save result", "; ".join(_validation_messages(exc)))
        result = run_prediction(request, data)
        if isinstance(result, HTMLResponse):
            return result
        result_id = request.app.state.store.save(result, label)
        return RedirectResponse(url=f"/saved/{result_id}?saved=1", status_code=303)

    @app.get("/saved", response_class=HTMLResponse)
    async def saved_list(request: Request):
        return templates.TemplateResponse(request, "saved_list.html", {"items": request.app.state.store.list()})

    @app.get("/saved/{result_id}", response_class=HTMLResponse)
    async def saved_detail(request: Request, result_id: int, saved: int = 0):
        item = request.app.state.store.get(result_id)
        if item is None:
            return render_error(request, 404, "Result not found", "That saved result doesn't exist.")
        return templates.TemplateResponse(
            request, "results.html", {"result": item.result, "saved": item, "just_saved": bool(saved)}
        )

    @app.get("/saved/{result_id}/download")
    async def saved_download(request: Request, result_id: int):
        item = request.app.state.store.get(result_id)
        if item is None:
            return JSONResponse({"detail": "Result not found"}, status_code=404)
        return Response(
            content=item.model_dump_json(indent=2),
            media_type="application/json",
            headers={"Content-Disposition": f'attachment; filename="healthtrack-result-{result_id}.json"'},
        )

    @app.post("/saved/{result_id}/delete")
    async def saved_delete(request: Request, result_id: int):
        request.app.state.store.delete(result_id)
        return RedirectResponse(url="/saved", status_code=303)

    # ---------------- JSON API ----------------
    @app.get("/api/symptoms")
    async def api_symptoms(request: Request) -> dict[str, list[str]]:
        return {"symptoms": known_symptoms(request)}

    @app.post("/api/predict", response_model=PredictionResult)
    async def api_predict(request: Request, data: SymptomInput):
        predictor = predictor_or_none(request)
        if predictor is None:
            return JSONResponse({"detail": "Model unavailable"}, status_code=503)
        try:
            return predictor.predict(data.symptoms)
        except PredictionError:
            return JSONResponse({"detail": "Prediction failed"}, status_code=500)

    @app.get("/health")
    async def health(request: Request) -> dict[str, object]:
        p = predictor_or_none(request)
        return {"status": "ok" if p else "degraded", "model": p.version if p else None}

    return app


app = create_app()
