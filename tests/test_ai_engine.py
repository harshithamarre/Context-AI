from types import SimpleNamespace
import json
import urllib.error
import pytest

from core.ai_engine import (
    AIEngineError,
    AIProvider,
    AIRequest,
    AIResponse,
    GeminiEngine,
    HttpBackendEngine,
    LocalEngine,
    classify_error,
    create_ai_provider,
    extract_text,
)
from core.conversation import Message
from core.screen_capture import ImagePayload

PNG = ImagePayload(b"\x89PNG-fake-bytes", "image/png", 10, 10)


class FakeModels:
    def __init__(self, behaviours):
        self.behaviours = list(behaviours)
        self.calls = []

    def generate_content(self, model, contents, config):
        self.calls.append(SimpleNamespace(model=model, contents=contents, config=config))
        behaviour = self.behaviours.pop(0)
        if isinstance(behaviour, Exception):
            raise behaviour
        return behaviour


def make_engine(*behaviours, **kwargs):
    models = FakeModels(behaviours)
    engine = GeminiEngine("key", "test-model", client=SimpleNamespace(models=models), sleep=lambda s: None, **kwargs)
    return engine, models


def ok(text="The answer"):
    return SimpleNamespace(text=text, prompt_feedback=None, candidates=[])


class ApiError(Exception):
    def __init__(self, code, message=""):
        super().__init__(message or f"{code} error")
        self.code = code


def test_request_contains_screenshot_question_and_history():
    engine, models = make_engine(ok())
    history = [Message("user", "first q"), Message("assistant", "first a")]
    response = engine.generate(AIRequest("explain step by step", PNG, history))
    assert response.text == "The answer"
    call = models.calls[0]
    assert call.model == "test-model"
    roles = [c.role for c in call.contents]
    assert roles == ["user", "model", "user"]
    last_parts = call.contents[-1].parts
    assert last_parts[0].inline_data.data == PNG.data            # screenshot sent first
    assert last_parts[0].inline_data.mime_type == "image/png"
    assert "explain step by step" in last_parts[1].text          # voice transcript sent
    assert call.contents[0].parts[0].text == "first q"           # history preserved
    assert "ContextAI" in call.config.system_instruction


def test_text_only_request_has_no_image_part():
    engine, models = make_engine(ok())
    engine.generate(AIRequest("hello"))
    parts = models.calls[0].contents[-1].parts
    assert len(parts) == 1 and parts[0].inline_data is None


def test_empty_question_rejected():
    engine, _ = make_engine()
    with pytest.raises(AIEngineError):
        engine.generate(AIRequest("   "))


def test_retries_transient_errors_then_succeeds():
    engine, models = make_engine(ApiError(503), ApiError(429), ok("finally"))
    assert engine.generate(AIRequest("q")).text == "finally"
    assert len(models.calls) == 3


def test_default_max_retries_is_three_with_exponential_backoff():
    delays = []
    models = FakeModels([ApiError(503), ApiError(503), ApiError(503), ok("success on retry 3")])
    engine = GeminiEngine(
        "key", "test-model", client=SimpleNamespace(models=models), sleep=delays.append
    )
    res = engine.generate(AIRequest("test question"))
    assert res.text == "success on retry 3"
    assert len(models.calls) == 4  # 1 initial + 3 retries
    assert delays == [1.5, 3.0, 6.0]


def test_gives_up_after_max_retries():
    engine, models = make_engine(ApiError(503), ApiError(503), ApiError(503), max_retries=2)
    with pytest.raises(AIEngineError) as info:
        engine.generate(AIRequest("q"))
    assert info.value.kind == "server" and len(models.calls) == 3
    assert "retries" in str(info.value) and "503" in str(info.value)


def test_timeout_configured_on_request():
    engine, models = make_engine(ok("done"), timeout=45.0)
    engine.generate(AIRequest("q"))
    assert models.calls[0].config.http_options.timeout == 45000


def test_auth_error_is_not_retried_and_is_friendly():
    engine, models = make_engine(ApiError(403, "API key not valid"))
    with pytest.raises(AIEngineError, match="GEMINI_API_KEY") as info:
        engine.generate(AIRequest("q"))
    assert info.value.kind == "auth" and len(models.calls) == 1


def test_classification():
    assert classify_error(ApiError(404), "m-x").kind == "model"
    assert "m-x" in str(classify_error(ApiError(404), "m-x"))
    assert classify_error(ApiError(429), "m").kind == "rate_limit"
    assert classify_error(ConnectionError("Connection refused"), "m").kind == "network"
    assert classify_error(RuntimeError("weird"), "m").kind == "unknown"


def test_error_messages_never_contain_the_api_key():
    err = classify_error(RuntimeError("bad url ...?key=AIzaSyABCDEFGHIJKLMNOPQRSTUVWXYZ012345"), "m")
    assert "AIza" not in str(err)


def test_extract_text_handles_blocked_and_empty():
    assert extract_text(ok(" hi ")) == "hi"
    blocked = SimpleNamespace(text=None, prompt_feedback=SimpleNamespace(block_reason="SAFETY"), candidates=[])
    with pytest.raises(AIEngineError, match="declined"):
        extract_text(blocked)
    with pytest.raises(AIEngineError, match="empty"):
        extract_text(SimpleNamespace(text="", prompt_feedback=None, candidates=[]))


def test_missing_key_raises_clear_error():
    with pytest.raises(AIEngineError, match="GEMINI_API_KEY"):
        GeminiEngine("", "m")


# ---------------------------------------------------------------------------
# AIRequest & AIResponse clean serialization tests
# ---------------------------------------------------------------------------

def test_ai_request_roundtrip_with_image_and_history():
    history = [Message("user", "prev q"), Message("assistant", "prev a")]
    req = AIRequest("Explain this chart", PNG, history)
    d = req.to_dict()

    assert d["question"] == "Explain this chart"
    assert d["image"]["mime_type"] == "image/png"
    assert d["image"]["width"] == 10
    assert d["image"]["height"] == 10
    assert len(d["history"]) == 2

    # Reconstruct from dict
    restored = AIRequest.from_dict(d)
    assert restored.user_text == "Explain this chart"
    assert restored.image is not None
    assert restored.image.data == PNG.data
    assert restored.image.mime_type == "image/png"
    assert len(restored.history) == 2
    assert restored.history[0].text == "prev q"


def test_ai_request_roundtrip_text_only():
    req = AIRequest("Just a text question")
    d = req.to_dict()
    assert d["image"] is None
    restored = AIRequest.from_dict(d)
    assert restored.user_text == "Just a text question"
    assert restored.image is None
    assert restored.history == ()


def test_ai_response_serialization():
    resp = AIResponse(text="Answer from AI", model="custom-model", latency_seconds=1.23)
    d = resp.to_dict()
    assert d["text"] == "Answer from AI"
    assert d["model"] == "custom-model"
    assert d["latency_seconds"] == 1.23

    restored = AIResponse.from_dict(d)
    assert restored.text == "Answer from AI"
    assert restored.model == "custom-model"
    assert restored.latency_seconds == 1.23


# ---------------------------------------------------------------------------
# LocalEngine tests
# ---------------------------------------------------------------------------

def test_local_engine_text_and_image():
    engine = LocalEngine(model="local-test", latency_seconds=0.0)
    resp = engine.generate(AIRequest("What is this?", PNG))
    assert "What is this?" in resp.text
    assert "10x10" in resp.text
    assert resp.model == "local-test"

    # Empty question raises
    with pytest.raises(AIEngineError):
        engine.generate(AIRequest("   "))


def test_local_engine_custom_template_and_connection_check():
    engine = LocalEngine(response_template="Echo: {question}", latency_seconds=0.0)
    resp = engine.generate(AIRequest("How are you?"))
    assert resp.text == "Echo: How are you?"
    assert "Local AI provider is ready" in engine.check_connection()


# ---------------------------------------------------------------------------
# HttpBackendEngine tests
# ---------------------------------------------------------------------------

class FakeOpener:
    def __init__(self, responses):
        self.responses = list(responses)
        self.requests = []

    def open(self, req, timeout=None):
        self.requests.append(SimpleNamespace(url=req.full_url, data=req.data, headers=req.headers, timeout=timeout))
        resp = self.responses.pop(0)
        if isinstance(resp, Exception):
            raise resp
        return resp


class FakeHttpResponse:
    def __init__(self, status=200, body=b"{}"):
        self.status = status
        self._body = body

    def getcode(self):
        return self.status

    def read(self):
        return self._body

    def __enter__(self):
        return self

    def __exit__(self, *a):
        pass


def test_http_backend_multimodal_request_and_response():
    resp_payload = json.dumps({"text": "Answer from backend", "model": "fastapi-model"}).encode("utf-8")
    opener = FakeOpener([FakeHttpResponse(200, resp_payload)])

    engine = HttpBackendEngine(
        backend_url="http://localhost:8000/api/ask",
        api_key="backend-secret",
        model="backend-v1",
        opener=opener,
        sleep=lambda s: None,
    )

    history = [Message("user", "hi"), Message("assistant", "hello")]
    res = engine.generate(AIRequest("describe this", PNG, history))

    assert res.text == "Answer from backend"
    assert res.model == "fastapi-model"
    assert len(opener.requests) == 1

    req_sent = opener.requests[0]
    assert req_sent.url == "http://localhost:8000/api/ask"
    assert req_sent.headers["Authorization"] == "Bearer backend-secret"
    body_data = json.loads(req_sent.data.decode("utf-8"))
    assert body_data["question"] == "describe this"
    assert body_data["image"]["mime_type"] == "image/png"
    assert len(body_data["history"]) == 2


def test_http_backend_retries_transient_503_and_429():
    delays = []
    resp_503 = urllib.error.HTTPError("url", 503, "Unavailable", {}, None)
    resp_429 = urllib.error.HTTPError("url", 429, "Too Many Requests", {}, None)
    ok_payload = json.dumps({"text": "Recovered!"}).encode("utf-8")

    opener = FakeOpener([resp_503, resp_429, FakeHttpResponse(200, ok_payload)])
    engine = HttpBackendEngine(
        backend_url="http://localhost:8000/api/ask",
        opener=opener,
        sleep=delays.append,
    )

    res = engine.generate(AIRequest("test retry"))
    assert res.text == "Recovered!"
    assert len(opener.requests) == 3
    assert delays == [1.5, 3.0]


def test_http_backend_gives_up_after_max_retries():
    resp_503 = urllib.error.HTTPError("url", 503, "Unavailable", {}, None)
    opener = FakeOpener([resp_503, resp_503, resp_503, resp_503])
    engine = HttpBackendEngine(
        backend_url="http://localhost:8000/api/ask",
        max_retries=2,
        opener=opener,
        sleep=lambda s: None,
    )

    with pytest.raises(AIEngineError) as exc_info:
        engine.generate(AIRequest("will fail"))

    assert exc_info.value.kind == "server"
    assert "retries" in str(exc_info.value)
    assert len(opener.requests) == 3


def test_http_backend_auth_error_not_retried():
    resp_401 = urllib.error.HTTPError("url", 401, "Unauthorized", {}, None)
    opener = FakeOpener([resp_401])
    engine = HttpBackendEngine(
        backend_url="http://localhost:8000/api/ask",
        opener=opener,
    )

    with pytest.raises(AIEngineError) as exc_info:
        engine.generate(AIRequest("bad auth"))

    assert exc_info.value.kind == "auth"
    assert len(opener.requests) == 1


def test_http_backend_requires_url():
    with pytest.raises(AIEngineError, match="BACKEND_URL"):
        HttpBackendEngine(backend_url="")


# ---------------------------------------------------------------------------
# create_ai_provider factory tests
# ---------------------------------------------------------------------------

def test_create_ai_provider_factory():
    local_p = create_ai_provider("local")
    assert isinstance(local_p, LocalEngine)

    http_p = create_ai_provider("http_backend", backend_url="http://localhost:8000")
    assert isinstance(http_p, HttpBackendEngine)

    fastapi_p = create_ai_provider("fastapi", backend_url="http://localhost:8000")
    assert isinstance(fastapi_p, HttpBackendEngine)

    gemini_p = create_ai_provider("gemini", api_key="test-key")
    assert isinstance(gemini_p, GeminiEngine)

    with pytest.raises(AIEngineError, match="Unknown AI provider"):
        create_ai_provider("quantum_ai")
