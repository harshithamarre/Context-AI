"""AI provider abstraction, implementations (Gemini, HTTP backend, Local), and factory.

Every network or local call to an AI service lives in this module. To add another
provider (OpenAI, Anthropic, local model, or remote FastAPI backend),
subclass ``AIProvider`` and register it in ``create_ai_provider()``.
"""

from __future__ import annotations

import base64
import json
import logging
import time
import urllib.error
import urllib.request
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Callable, Optional, Sequence

from app.logging_setup import redact
from core.conversation import Message
from core.prompts import SYSTEM_PROMPT, build_user_prompt
from core.screen_capture import ImagePayload

log = logging.getLogger(__name__)


class AIEngineError(RuntimeError):
    """An AI call failed. ``str(error)`` is safe and helpful to show to the user."""

    def __init__(self, message: str, *, kind: str = "unknown", retryable: bool = False) -> None:
        super().__init__(message)
        self.kind = kind
        self.retryable = retryable


@dataclass
class AIRequest:
    user_text: str
    image: Optional[ImagePayload] = None
    history: Sequence[Message] = field(default_factory=tuple)

    def to_dict(self) -> dict[str, Any]:
        """Convert the request to a dictionary serializable to JSON."""
        data: dict[str, Any] = {
            "question": self.user_text,
            "user_text": self.user_text,
            "history": [{"role": m.role, "text": m.text} for m in self.history],
        }
        if self.image is not None:
            data["image"] = {
                "data_base64": base64.b64encode(self.image.data).decode("ascii"),
                "mime_type": self.image.mime_type,
                "width": self.image.width,
                "height": self.image.height,
            }
        else:
            data["image"] = None
        return data

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "AIRequest":
        """Reconstruct an AIRequest from dictionary representation."""
        user_text = data.get("user_text") or data.get("question") or ""
        history_raw = data.get("history") or []
        history = tuple(
            Message(role=m.get("role", "user"), text=m.get("text", ""))
            for m in history_raw
        )
        image_data = data.get("image")
        image: Optional[ImagePayload] = None
        if image_data and isinstance(image_data, dict):
            raw_bytes = base64.b64decode(image_data.get("data_base64", ""))
            mime_type = image_data.get("mime_type", "image/png")
            width = int(image_data.get("width", 0))
            height = int(image_data.get("height", 0))
            image = ImagePayload(data=raw_bytes, mime_type=mime_type, width=width, height=height)
        return cls(user_text=user_text, image=image, history=history)


@dataclass
class AIResponse:
    text: str
    model: str
    latency_seconds: float

    def to_dict(self) -> dict[str, Any]:
        """Convert the response to a dictionary serializable to JSON."""
        return {
            "text": self.text,
            "model": self.model,
            "latency_seconds": self.latency_seconds,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "AIResponse":
        """Reconstruct an AIResponse from dictionary representation."""
        text = data.get("text") or data.get("answer") or data.get("response") or data.get("content") or ""
        model = data.get("model") or "unknown"
        latency = float(data.get("latency_seconds") or 0.0)
        return cls(text=text, model=model, latency_seconds=latency)


class AIProvider(ABC):
    """Interface the rest of the app depends on."""

    model: str

    @abstractmethod
    def generate(self, request: AIRequest) -> AIResponse:
        """Blocking call - run it from a worker thread."""

    def check_connection(self) -> str:
        """Lightweight connection / health probe."""
        response = self.generate(AIRequest(user_text="Reply with exactly the word: OK"))
        return response.text


def classify_error(exc: BaseException, model: str) -> AIEngineError:
    """Translate an SDK/network exception into an ``AIEngineError``."""
    if isinstance(exc, AIEngineError):
        return exc
    code = getattr(exc, "code", None)
    if code is None:
        code = getattr(exc, "status_code", None)
    if code is None and hasattr(exc, "response") and hasattr(exc.response, "status_code"):
        code = getattr(exc.response, "status_code", None)

    raw = redact(str(exc))
    lowered = raw.lower()
    name = type(exc).__name__.lower()

    if code in (401, 403) or "api key not valid" in lowered or "api_key_invalid" in lowered:
        return AIEngineError(
            "Gemini rejected the API key. Check GEMINI_API_KEY in your .env file "
            "(and that the Gemini API is enabled for it).",
            kind="auth",
        )
    if code == 404 or "is not found" in lowered or "not supported for generatecontent" in lowered:
        return AIEngineError(
            f"The model '{model}' was not found or cannot be used with images. "
            "Set GEMINI_MODEL in .env (or the model in Settings) to a current Gemini "
            "model that supports image input.",
            kind="model",
        )
    if code == 429 or "resource_exhausted" in lowered or "quota" in lowered or "rate limit" in lowered:
        return AIEngineError(
            "Gemini rate limit or quota reached. Wait a moment and try again, or check your "
            "plan and quota in Google AI Studio.",
            kind="rate_limit",
            retryable=True,
        )
    if (
        (isinstance(code, int) and code >= 500)
        or "503" in lowered
        or "service unavailable" in lowered
        or "unavailable" in lowered
        or "server error" in lowered
    ):
        return AIEngineError(
            "Gemini is temporarily unavailable (503 Service Unavailable). Please try again in a moment.",
            kind="server",
            retryable=True,
        )
    if code == 400:
        return AIEngineError(f"Gemini could not process the request: {raw}", kind="bad_request")
    network_hints = ("connect", "timeout", "timed out", "name resolution", "network", "dns", "ssl", "unreachable")
    if any(h in name for h in network_hints) or any(h in lowered for h in network_hints):
        return AIEngineError(
            "Could not reach Gemini. Check your internet connection (and any proxy/VPN).",
            kind="network",
            retryable=True,
        )
    return AIEngineError(f"Unexpected AI error: {raw or type(exc).__name__}", kind="unknown")


def extract_text(response: Any) -> str:
    """Pull the text out of a Gemini response, explaining blocked/empty replies."""
    text = getattr(response, "text", None)
    if isinstance(text, str) and text.strip():
        return text.strip()

    feedback = getattr(response, "prompt_feedback", None)
    block_reason = getattr(feedback, "block_reason", None)
    if block_reason:
        raise AIEngineError(
            f"Gemini declined to answer this request ({block_reason}). "
            "Try rephrasing or capturing a different area.",
            kind="blocked",
        )
    candidates = getattr(response, "candidates", None) or []
    if candidates:
        finish = getattr(candidates[0], "finish_reason", None)
        if finish is not None and "STOP" not in str(finish):
            raise AIEngineError(
                f"Gemini returned no answer (finish reason: {finish}).", kind="blocked"
            )
    raise AIEngineError("Gemini returned an empty answer. Please try again.", kind="empty", retryable=True)


class GeminiEngine(AIProvider):
    """Multimodal Gemini client (``google-genai`` SDK).

    ``client`` can be injected for tests; otherwise one is created from the key.
    """

    def __init__(
        self,
        api_key: str,
        model: str,
        system_prompt: str = SYSTEM_PROMPT,
        temperature: float = 0.4,
        max_retries: int = 3,
        timeout: float = 30.0,
        base_delay: float = 1.5,
        client: Any = None,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        if client is None and not api_key:
            raise AIEngineError("GEMINI_API_KEY is not set.", kind="auth")
        self.model = model
        self.system_prompt = system_prompt
        self.temperature = temperature
        self.max_retries = max_retries
        self.timeout = timeout
        self.base_delay = base_delay
        self._sleep = sleep
        self._client = client
        self._api_key = api_key

    # -- internals --------------------------------------------------------
    def _get_client(self):
        if self._client is None:
            try:
                from google import genai
                from google.genai import types
            except ImportError as exc:
                raise AIEngineError(
                    "The Google GenAI SDK is not installed. Run: pip install google-genai",
                    kind="dependency",
                ) from exc
            http_options = None
            if hasattr(types, "HttpOptions") and self.timeout > 0:
                http_options = types.HttpOptions(timeout=int(self.timeout * 1000))
            if http_options is not None:
                self._client = genai.Client(api_key=self._api_key, http_options=http_options)
            else:
                self._client = genai.Client(api_key=self._api_key)
        return self._client

    def build_contents(self, request: AIRequest) -> list[Any]:
        """History (text) + the current turn (screenshot + question)."""
        try:
            from google.genai import types
        except ImportError as exc:
            raise AIEngineError(
                "The Google GenAI SDK is not installed. Run: pip install google-genai",
                kind="dependency",
            ) from exc

        contents: list[Any] = []
        for message in request.history:
            role = "user" if message.role == "user" else "model"
            contents.append(types.Content(role=role, parts=[types.Part.from_text(text=message.text)]))

        parts: list[Any] = []
        if request.image is not None:
            parts.append(types.Part.from_bytes(data=request.image.data, mime_type=request.image.mime_type))
        parts.append(types.Part.from_text(text=build_user_prompt(request.user_text, request.image is not None)))
        contents.append(types.Content(role="user", parts=parts))
        return contents

    # -- public API -------------------------------------------------------
    def generate(self, request: AIRequest) -> AIResponse:
        if not request.user_text.strip():
            raise AIEngineError("The question is empty.", kind="bad_request")
        try:
            from google.genai import types
        except ImportError as exc:
            raise AIEngineError(
                "The Google GenAI SDK is not installed. Run: pip install google-genai",
                kind="dependency",
            ) from exc

        contents = self.build_contents(request)
        config_kwargs: dict[str, Any] = {
            "system_instruction": self.system_prompt,
            "temperature": self.temperature,
        }
        if hasattr(types, "HttpOptions") and self.timeout > 0:
            config_kwargs["http_options"] = types.HttpOptions(timeout=int(self.timeout * 1000))
        config = types.GenerateContentConfig(**config_kwargs)

        client = self._get_client()
        started = time.monotonic()
        attempt = 0
        while True:
            try:
                response = client.models.generate_content(model=self.model, contents=contents, config=config)
                text = extract_text(response)
                latency = time.monotonic() - started
                log.info("Gemini answered in %.1fs (%d chars, model=%s)", latency, len(text), self.model)
                return AIResponse(text=text, model=self.model, latency_seconds=latency)
            except Exception as exc:  # noqa: BLE001 - classified below
                error = classify_error(exc, self.model)
                if error.retryable and attempt < self.max_retries:
                    delay = self.base_delay * (2 ** attempt)
                    log.warning(
                        "Gemini call failed (%s); retry %d/%d in %.1fs",
                        error.kind,
                        attempt + 1,
                        self.max_retries,
                        delay,
                    )
                    attempt += 1
                    self._sleep(delay)
                    continue

                if error.retryable and attempt >= self.max_retries:
                    if error.kind == "server":
                        msg = (
                            f"Gemini is temporarily unavailable (HTTP 503) after {attempt} retries. "
                            "Google's servers are experiencing high load. Please try again in a moment."
                        )
                    elif error.kind == "rate_limit":
                        msg = (
                            f"Gemini rate limit or quota exceeded after {attempt} retries. "
                            "Please wait a moment before sending another request."
                        )
                    elif error.kind == "network":
                        msg = (
                            f"Network connection to Gemini timed out or failed after {attempt} retries. "
                            "Please check your internet connection."
                        )
                    else:
                        msg = f"Gemini request failed after {attempt} retries: {error}"
                    final_error = AIEngineError(msg, kind=error.kind, retryable=False)
                    log.error("Gemini call failed after %d retries: %s", attempt, redact(str(exc)))
                    raise final_error from exc

                if error is not exc:
                    log.error("Gemini call failed (%s): %s", error.kind, redact(str(exc)))
                raise error from exc

    def check_connection(self) -> str:
        """Tiny text-only request used by ``python main.py --check-api``."""
        response = self.generate(AIRequest(user_text="Reply with exactly the word: OK"))
        return response.text


class LocalEngine(AIProvider):
    """Local offline AI provider for development and testing without credentials.

    Generates structured offline responses describing the question, screenshot details,
    and conversation history, or formatted custom templates for test verification.
    """

    def __init__(
        self,
        model: str = "local-dev",
        response_template: Optional[str] = None,
        latency_seconds: float = 0.05,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self.model = model
        self.response_template = response_template
        self.latency_seconds = latency_seconds
        self._sleep = sleep

    def generate(self, request: AIRequest) -> AIResponse:
        if not request.user_text.strip():
            raise AIEngineError("The question is empty.", kind="bad_request")
        if self.latency_seconds > 0:
            self._sleep(self.latency_seconds)

        if self.response_template is not None:
            text = self.response_template.format(question=request.user_text)
        else:
            image_info = (
                f"[Screen captured: {request.image.width}x{request.image.height} {request.image.mime_type}]"
                if request.image is not None
                else "[No screen image attached]"
            )
            turns = len(request.history) // 2 + 1 if request.history else 1
            text = (
                f"Local AI Provider Response (Exchange #{turns}):\n\n"
                f"Question: {request.user_text}\n"
                f"Visual context: {image_info}\n\n"
                f"This answer was generated locally for offline development and testing."
            )
        return AIResponse(text=text, model=self.model, latency_seconds=self.latency_seconds)

    def check_connection(self) -> str:
        return "Local AI provider is ready (offline development mode)."


class HttpBackendEngine(AIProvider):
    """Remote AI provider connecting to a future FastAPI or HTTP backend service.

    Serializes AIRequest (user text, image payload encoded as base64, and history)
    to a standard JSON payload. Implements exponential backoff retries for transient
    HTTP errors (502/503/504, 429) and network timeouts.
    """

    # Sentinel value meaning "let the backend choose its configured model".
    _NO_MODEL_OVERRIDE: str = ""

    def __init__(
        self,
        backend_url: str,
        api_key: str = "",
        model: str = "",
        timeout: float = 90.0,
        max_retries: int = 3,
        base_delay: float = 1.5,
        opener: Any = None,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        url = (backend_url or "").strip()
        if not url:
            raise AIEngineError(
                "BACKEND_URL is not set. Specify your backend URL in .env or Settings.",
                kind="config",
            )
        self.backend_url = url
        self.api_key = api_key
        self.model = model
        self.timeout = timeout
        self.max_retries = max_retries
        self.base_delay = base_delay
        self._opener = opener
        self._sleep = sleep

    def _make_request(self, payload: bytes) -> tuple[int, bytes]:
        headers = {
            "Content-Type": "application/json",
            "Accept": "application/json",
            "User-Agent": "ContextAI-Desktop/1.0",
        }
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"

        req = urllib.request.Request(self.backend_url, data=payload, headers=headers, method="POST")
        try:
            opener = self._opener or urllib.request.build_opener()
            with opener.open(req, timeout=self.timeout) as resp:
                status = resp.status if hasattr(resp, "status") else resp.getcode()
                return status, resp.read()
        except urllib.error.HTTPError as err:
            err_body = err.read() if hasattr(err, "read") else b""
            return err.code, err_body

    def generate(self, request: AIRequest) -> AIResponse:
        if not request.user_text.strip():
            raise AIEngineError("The question is empty.", kind="bad_request")

        payload_dict = request.to_dict()
        # Only send an explicit model override when the caller provided a meaningful value.
        # An empty string or the legacy sentinel "remote-backend" means "let the backend
        # use its own configured default model" — in that case we omit the field entirely.
        effective_model = (self.model or "").strip()
        if effective_model and effective_model != "remote-backend":
            payload_dict["model"] = effective_model
        else:
            payload_dict.pop("model", None)
        payload_bytes = json.dumps(payload_dict).encode("utf-8")

        started = time.monotonic()
        attempt = 0

        while True:
            try:
                status, body = self._make_request(payload_bytes)
                latency = time.monotonic() - started

                if status == 200:
                    try:
                        resp_json = json.loads(body.decode("utf-8"))
                        response = AIResponse.from_dict(resp_json)
                        if not response.text:
                            raise AIEngineError(
                                "Remote backend returned an empty response.",
                                kind="empty",
                                retryable=True,
                            )
                        if response.latency_seconds <= 0:
                            response.latency_seconds = latency
                        if not response.model or response.model == "unknown":
                            response.model = self.model
                        log.info(
                            "Backend answered in %.1fs (%d chars, model=%s)",
                            latency,
                            len(response.text),
                            response.model,
                        )
                        return response
                    except json.JSONDecodeError as exc:
                        raise AIEngineError(
                            f"Backend returned invalid JSON: {body[:200]!r}",
                            kind="bad_response",
                        ) from exc

                retryable = status in (429, 502, 503, 504)
                if status in (401, 403):
                    raise AIEngineError(
                        "Backend rejected authentication credentials (401/403). Check BACKEND_API_KEY in .env.",
                        kind="auth",
                    )
                if status == 404:
                    raise AIEngineError(
                        f"Backend endpoint not found (404) at {self.backend_url}.",
                        kind="not_found",
                    )
                if status == 429:
                    err = AIEngineError(
                        "Backend rate limit exceeded (HTTP 429). Please wait a moment.",
                        kind="rate_limit",
                        retryable=True,
                    )
                elif status >= 500:
                    err = AIEngineError(
                        f"Backend server error (HTTP {status}). The remote service is temporarily unavailable.",
                        kind="server",
                        retryable=True,
                    )
                else:
                    err = AIEngineError(
                        f"Backend request failed with HTTP {status}: {body[:200]!r}",
                        kind="http_error",
                    )

                if retryable and attempt < self.max_retries:
                    delay = self.base_delay * (2 ** attempt)
                    log.warning(
                        "Backend HTTP %d (%s); retry %d/%d in %.1fs",
                        status,
                        err.kind,
                        attempt + 1,
                        self.max_retries,
                        delay,
                    )
                    attempt += 1
                    self._sleep(delay)
                    continue

                if retryable and attempt >= self.max_retries:
                    raise AIEngineError(
                        f"Backend request failed after {attempt} retries: {err}",
                        kind=err.kind,
                        retryable=False,
                    )
                raise err

            except (urllib.error.URLError, TimeoutError, OSError) as exc:
                is_timeout = isinstance(exc, (TimeoutError, urllib.error.URLError)) and (
                    "timed out" in str(exc).lower() or isinstance(getattr(exc, "reason", None), TimeoutError)
                )
                kind = "timeout" if is_timeout else "network"
                if attempt < self.max_retries:
                    delay = self.base_delay * (2 ** attempt)
                    log.warning(
                        "Backend %s error (%s); retry %d/%d in %.1fs",
                        kind,
                        exc,
                        attempt + 1,
                        self.max_retries,
                        delay,
                    )
                    attempt += 1
                    self._sleep(delay)
                    continue

                raise AIEngineError(
                    f"Could not connect to backend at {self.backend_url} after {attempt} retries ({exc}).",
                    kind=kind,
                    retryable=False,
                ) from exc

    def check_connection(self) -> str:
        resp = self.generate(AIRequest(user_text="Reply with OK"))
        return f"Connected to backend ({self.backend_url}): {resp.text[:60]}"


def create_ai_provider(
    provider: str,
    *,
    model: str = "",
    api_key: str = "",
    backend_url: str = "",
    backend_api_key: str = "",
    timeout: float = 30.0,
    **kwargs: Any,
) -> AIProvider:
    """Create an AIProvider instance according to provider name and configuration.

    Supported providers:
      * "gemini": Direct Google Gemini API using google-genai SDK.
      * "http_backend" / "fastapi" / "remote": Remote HTTP server endpoint.
      * "local" / "mock" / "offline": Local provider for testing/development.
    """
    prov = (provider or "gemini").strip().lower()
    if prov in ("local", "mock", "offline"):
        return LocalEngine(model=model or "local-dev", **kwargs)

    if prov in ("http_backend", "fastapi", "remote", "http"):
        return HttpBackendEngine(
            backend_url=backend_url,
            api_key=backend_api_key,
            model=model or "remote-backend",
            timeout=timeout,
            **kwargs,
        )

    if prov == "gemini":
        from core.prompts import SYSTEM_PROMPT

        return GeminiEngine(
            api_key=api_key,
            model=model or "gemini-2.5-flash",
            system_prompt=kwargs.get("system_prompt", SYSTEM_PROMPT),
            timeout=timeout,
            **{k: v for k, v in kwargs.items() if k != "system_prompt"},
        )

    raise AIEngineError(
        f"Unknown AI provider '{provider}'. Supported providers are: 'gemini', 'http_backend', 'local'.",
        kind="config",
    )
