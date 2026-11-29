from __future__ import annotations

import asyncio
import hmac
from dataclasses import asdict
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from starlette.concurrency import run_in_threadpool

from .ai import AIResult, check_ai
from .auth import AuthStore, COOKIE_NAME
from .config import Settings
from .rules import RULES, check_text, resolve_overlaps

STATIC = Path(__file__).parent / "static"


class Credentials(BaseModel):
    username: str = Field(min_length=1, max_length=100)
    password: str = Field(min_length=1, max_length=1024)


class CheckInput(BaseModel):
    text: str = Field(min_length=1, max_length=100_000)


def create_app(settings: Settings | None = None) -> FastAPI:
    config = settings or Settings.load()
    prefix = config.base_path
    cookie_path = prefix or "/"
    app = FastAPI(title="Корпоративный корректор", docs_url=None, redoc_url=None, openapi_url=None)
    auth = AuthStore(config)
    app.state.settings = config
    app.state.auth = auth
    app.state.ai_checker = check_ai
    app.state.python_checker = check_text
    lock = asyncio.Lock()

    @app.middleware("http")
    async def guard(request: Request, call_next):
        if request.method in {"POST", "PUT", "PATCH", "DELETE"}:
            expected_origin = f"{request.url.scheme}://{request.url.netloc}"
            if request.headers.get("origin") and request.headers["origin"] != expected_origin:
                return JSONResponse({"detail": "Недопустимый источник запроса."}, status_code=403)
            cap = 8192 if request.url.path == prefix + "/api/login" else config.max_text_length * 6 + 16384
            parts = []
            length = 0
            async for part in request.stream():
                length += len(part)
                if length > cap:
                    return JSONResponse({"detail": "Текст слишком большой."}, status_code=413)
                parts.append(part)
            request._body = b"".join(parts)
        response = await call_next(request)
        response.headers.update({
            "Cache-Control": "no-store",
            "X-Content-Type-Options": "nosniff",
            "X-Frame-Options": "DENY",
            "Referrer-Policy": "same-origin",
            "Content-Security-Policy": "default-src 'self'; script-src 'self'; style-src 'self'; img-src 'self' data:; connect-src 'self'; base-uri 'none'; frame-ancestors 'none'; form-action 'self'",
        })
        if config.cookie_secure:
            response.headers["Strict-Transport-Security"] = "max-age=31536000"
        return response

    def session(request: Request, require_csrf: bool = False) -> str:
        csrf = auth.session(request.cookies.get(COOKIE_NAME, ""))
        if not csrf:
            raise HTTPException(401, "Войдите в личный кабинет.")
        supplied = request.headers.get("x-csrf-token", "")
        if require_csrf and not hmac.compare_digest(csrf.encode(), supplied.encode()):
            raise HTTPException(403, "Обновите страницу и повторите действие.")
        return csrf

    @app.exception_handler(RequestValidationError)
    async def invalid_input(request: Request, exc):
        # FastAPI's default validation response can echo passwords or text.
        return JSONResponse({"detail": "Проверьте введенные данные."}, status_code=422)

    @app.get("/health")
    async def health():
        return {"status": "ok"}

    if prefix:
        app.add_api_route(prefix + "/health", health, methods=["GET"])

    @app.get(prefix + "/")
    async def index():
        response = FileResponse(STATIC / "index.html")
        if prefix:
            # Remove the old root-scoped cookie before the new login flow.
            # Cookies with the same name but different paths can conflict.
            response.delete_cookie(COOKIE_NAME, path="/", secure=config.cookie_secure, httponly=True, samesite="strict")
        return response

    @app.get(prefix + "/rules.css")
    async def rule_styles():
        return Response("\n".join(f"mark.rule-{key} {{ background: {rule.color}; }}" for key, rule in RULES.items()), media_type="text/css")

    @app.get(prefix + "/api/session")
    async def current_session(request: Request):
        return {"csrf": session(request), "max_text_length": config.max_text_length}

    @app.post(prefix + "/api/login")
    async def login(credentials: Credentials, request: Request, response: Response):
        if not auth.is_configured():
            raise HTTPException(503, "Сначала задайте логин и хеш пароля в локальном файле .env.")
        client = request.client.host if request.client else "unknown"
        try:
            result = await run_in_threadpool(auth.login, credentials.username, credentials.password, client)
        except PermissionError as exc:
            raise HTTPException(429, str(exc)) from None
        if not result:
            raise HTTPException(401, "Неверный логин или пароль.")
        token, csrf = result
        if prefix:
            response.delete_cookie(COOKIE_NAME, path="/", secure=config.cookie_secure, httponly=True, samesite="strict")
        response.set_cookie(COOKIE_NAME, token, httponly=True, secure=config.cookie_secure, samesite="strict", max_age=config.session_hours * 3600, path=cookie_path)
        return {"csrf": csrf, "max_text_length": config.max_text_length}

    @app.post(prefix + "/api/logout")
    async def logout(request: Request, response: Response):
        session(request, True)
        auth.logout(request.cookies[COOKIE_NAME])
        response.delete_cookie(COOKIE_NAME, path=cookie_path, secure=config.cookie_secure, httponly=True, samesite="strict")
        return {"status": "ok"}

    @app.post(prefix + "/api/check")
    async def check(payload: CheckInput, request: Request):
        session(request, True)
        if len(payload.text) > config.max_text_length:
            raise HTTPException(413, f"Максимум {config.max_text_length:,} символов.")
        if not payload.text.strip():
            raise HTTPException(422, "Введите текст для проверки.")
        if lock.locked():
            raise HTTPException(429, "Предыдущая проверка еще выполняется. Подождите ее завершения.")
        async with lock:
            try:
                python_findings = await run_in_threadpool(app.state.python_checker, payload.text)
            except RuntimeError:
                raise HTTPException(503, "Языковая модель недоступна. Требуется завершить установку приложения.") from None
            if config.openai_key and not auth.claim_ai_request():
                ai = AIResult([], "unavailable", "Проверки на Python выполнены. Дневной лимит проверок OpenAI достигнут.")
            else:
                ai = await app.state.ai_checker(payload.text, config)
            findings = python_findings + ai.highlights
            resolved = resolve_overlaps(findings)
            return {
                "text": payload.text,
                "highlights": [{**asdict(item), "color": RULES[item.rule_id].color} for item in resolved],
                "ai_status": ai.status,
                "notice": ai.notice,
            }

    app.mount(prefix + "/static", StaticFiles(directory=STATIC), name="static")
    return app
