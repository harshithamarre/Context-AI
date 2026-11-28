# ContextAI Backend Service

A high-performance FastAPI backend service for the ContextAI cross-platform ecosystem. It serves the existing ContextAI desktop application (via `HttpBackendEngine`) and future mobile/web clients with a unified multimodal AI API.

---

## Architecture & Features

- **Decoupled Provider Architecture**: Supports both official Google Gemini API (`google-genai` SDK) and any OpenAI-compatible inference backend (e.g. self-hosted **vLLM**, LiteLLM, or OpenAI).
- **Client Compatibility**: Adheres 100% to the desktop application's `AIRequest.to_dict()` and `AIResponse.from_dict()` contract.
- **Multimodal Support**: Seamlessly processes text prompts, high-resolution screenshots (encoded in base64), and full multi-turn conversation histories.
- **Zero-Storage Privacy**: Screenshots, audio recordings, and prompts are processed strictly in-memory and never written to disk or databases.
- **Robust Security**: Enforces Bearer token authentication via `BACKEND_API_KEY` using constant-time string comparison. Rejects unauthenticated requests and redacts secrets in logs.
- **Reliable Error Mapping**: Automatically maps upstream rate limits (429), model unavailability (503), timeouts (504), and malformed payloads (400) without crashing.

---

## Directory Layout

```
backend/
├── main.py                  # FastAPI application entrypoint and routes
├── config.py                # Pydantic BaseSettings environment configuration
├── schemas.py               # Pydantic models for request/response serialization
├── auth.py                  # Bearer token authentication dependency
├── providers/
│   ├── __init__.py          # Provider factory (get_provider)
│   ├── base.py              # BaseAIProvider abstract class & system prompts
│   ├── gemini.py            # Google GenAI SDK multimodal integration
│   └── openai_compatible.py # OpenAI-compatible / vLLM multimodal integration
├── requirements.txt         # Python dependencies
├── .env.example             # Template for backend environment variables
├── README.md                # Documentation and running instructions
└── tests/                   # Comprehensive unit & integration tests
    ├── conftest.py          # Pytest fixtures and test clients
    ├── test_api.py          # Endpoint and auth test suite
    └── test_providers.py    # Provider unit tests and error handling
```

---

## Setup & Running

### 1. Install Dependencies

In your Python environment:

```powershell
pip install -r backend/requirements.txt
```

### 2. Configure Environment

Copy `.env.example` to `.env` or `backend/.env`:

```powershell
Copy-Item backend/.env.example backend/.env
```

Set your secret token and provider credentials:

```env
BACKEND_API_KEY=my_secure_secret_token
AI_BACKEND_PROVIDER=gemini
GEMINI_API_KEY=AIzaSy...
GEMINI_MODEL=gemini-2.5-flash
```

Or for a self-hosted **vLLM** vision instance:

```env
BACKEND_API_KEY=my_secure_secret_token
AI_BACKEND_PROVIDER=openai_compatible
OPENAI_BASE_URL=http://localhost:8000/v1
OPENAI_API_KEY=EMPTY
OPENAI_MODEL=Qwen/Qwen2.5-VL-7B-Instruct
```

### 3. Start the Server

Start using `uvicorn`:

```powershell
python -m uvicorn backend.main:app --host 0.0.0.0 --port 8000 --reload
```

---

## API Endpoints

### 1. `GET /health`
Returns backend service health and active AI provider.

**Response:**
```json
{
  "status": "ok",
  "provider": "gemini",
  "model": "gemini-2.5-flash"
}
```

### 2. `POST /api/ask`
Processes user question with optional screenshot and history.

**Headers:**
```
Authorization: Bearer <BACKEND_API_KEY>
Content-Type: application/json
```

**Request Body (`AIRequest.to_dict()` format):**
```json
{
  "question": "What does this error message mean?",
  "user_text": "What does this error message mean?",
  "history": [
    {"role": "user", "text": "Can you help me debug?"},
    {"role": "assistant", "text": "Sure, show me the error."}
  ],
  "image": {
    "data_base64": "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNk+M9QDwADhgGAWjR9awAAAABJRU5ErkJggg==",
    "mime_type": "image/png",
    "width": 1920,
    "height": 1080
  },
  "model": "gemini-2.5-flash"
}
```

**Response Body (`AIResponse.from_dict()` format):**
```json
{
  "text": "The error indicates a null pointer dereference on line 42...",
  "model": "gemini-2.5-flash",
  "latency_seconds": 1.45
}
```

---

## Connecting Desktop Application to the Backend

In the desktop app `.env` file, set:

```env
AI_PROVIDER=http_backend
BACKEND_URL=http://localhost:8000/api/ask
BACKEND_API_KEY=my_secure_secret_token
```

When you launch `python main.py`, the desktop application will send all requests directly to this backend over HTTP with automatic exponential backoff retries.

---

## Running Automated Tests

Run backend tests:

```powershell
python -m pytest backend/tests/ -v
```
