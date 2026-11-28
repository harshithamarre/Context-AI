# SVARA AI – Context-Aware Voice Assistant

**SVARA AI** is a voice-first Windows desktop assistant designed to help users interact with information on their screen using natural voice commands. It runs in the background through the system tray and allows users to ask questions about their current screen without switching between applications.

Press a global keyboard shortcut (`Ctrl + Shift + Space` by default), let SVARA capture the relevant screen context, ask a question through your microphone, and receive an AI-generated response in a floating window.

> **Example:** Imagine you are reading a PDF containing a complex aptitude problem. Instead of switching applications or manually typing the question, press the shortcut and ask SVARA to explain the problem step by step. The assistant uses the screen context and your voice input to generate a relevant response.

**Project Status:** Work in Progress 🚧

---

## Features

### 1. Voice-Based Interaction
- Global keyboard shortcut to activate the assistant.
- Voice input using Faster-Whisper speech recognition.
- Automatic silence detection.
- Editable speech transcripts.
- Option to stop or cancel recording.

### 2. Screen Context Awareness
- Captures the active monitor, multiple monitors, or a selected screen region.
- Uses screenshots as contextual input for AI responses.
- Screen capture happens only when explicitly activated.
- Excludes the assistant's own window from screenshots.

### 3. AI-Powered Responses
- Multimodal AI processing using Google Gemini.
- Understands both text prompts and screen captures.
- Supports multi-turn conversations and contextual follow-up questions.
- Configurable AI model selection.
- Backend architecture supports Gemini and OpenAI-compatible inference providers.

### 4. Floating Assistant Interface
- Always-on-top, resizable floating window.
- Dark-themed interface.
- Listening indicator and activity meter.
- Copy responses and enter questions through text.
- Conversation controls and response management.

### 5. Text-to-Speech
- Optional spoken AI responses using pyttsx3.
- Mute and stop-speaking controls.
- Supports offline speech synthesis.

### 6. Settings and Privacy
- Configurable global keyboard shortcut.
- Microphone and speech model settings.
- AI model configuration.
- Screen capture and privacy controls.
- API credentials stored through environment variables.
- Sensitive credentials are redacted from application logs.

### 7. Dedicated AI Backend
SVARA includes a FastAPI backend that separates AI processing from the desktop application.

- Supports Google Gemini and OpenAI-compatible providers.
- Handles multimodal requests containing text, screenshots, and conversation history.
- Bearer-token authentication.
- Error handling for rate limits, timeouts, and unavailable models.
- Processes prompts and screenshots in memory without storing them in a database.

---

## Technology Stack

| Component | Technologies |
|---|---|
| Programming Language | Python |
| Desktop UI | PySide6 |
| Backend | FastAPI |
| AI Integration | Google Gemini, OpenAI-compatible APIs |
| Speech Recognition | Faster-Whisper |
| Text-to-Speech | pyttsx3 |
| Screen Capture | MSS |
| Audio Processing | sounddevice |
| Image Processing | Pillow |
| Configuration | python-dotenv |
| Testing | pytest |
| Packaging | PyInstaller |

---

## Project Architecture

SVARA is organized into separate modules to keep the desktop application, AI processing, backend, and user interface maintainable.

```text
SVARA/
│
├── app/                  # Application controller, tray, hotkeys,
│                         # settings and background workers
│
├── backend/              # FastAPI backend and AI providers
│   ├── providers/        # Gemini and OpenAI-compatible providers
│   └── tests/            # Backend tests
│
├── core/                 # Core functionality
│   ├── ai_engine.py
│   ├── audio_recorder.py
│   ├── speech_recognition.py
│   ├── screen_capture.py
│   ├── conversation.py
│   └── text_to_speech.py
│
├── ui/                   # Floating window and UI components
│
├── assets/               # Application icons and resources
│
├── docs/                 # Architecture documentation
│
├── tests/                # Application test suite
│
├── tools/                # Utility scripts
│
├── main.py               # Application entry point
├── requirements.txt      # Runtime dependencies
├── requirements-dev.txt  # Development dependencies
├── pyproject.toml        # Project configuration
├── .env.example          # Desktop environment template
└── .gitignore
```

---

## Installation and Setup

### Prerequisites

- Windows 10 (version 2004 or later) or Windows 11.
- Python 3.11, 3.12, or 3.13.
- Google Gemini API key.
- Internet connection for initial speech model download.

### 1. Clone the Repository

```bash
git clone https://github.com/harshithamarre/SVARA.git
cd SVARA
```

### 2. Create a Virtual Environment

```bash
python -m venv .venv
```

Activate it:

```powershell
.\.venv\Scripts\Activate.ps1
```

If PowerShell blocks activation:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
```

### 3. Install Dependencies

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

For development and testing:

```bash
pip install -r requirements-dev.txt
```

### 4. Configure Environment Variables

Create the desktop application's environment file:

```powershell
Copy-Item .env.example .env
```

Open `.env` and configure the required values.

The desktop application uses the HTTP backend configuration by default:

```env
AI_PROVIDER=http_backend
BACKEND_URL=http://127.0.0.1:8000/api/ask
BACKEND_API_KEY=your_backend_api_key
```

### 5. Configure the Backend

Install backend dependencies:

```bash
pip install -r backend/requirements.txt
```

Create the backend environment file:

```powershell
Copy-Item backend/.env.example backend/.env
```

Configure your backend credentials:

```env
BACKEND_API_KEY=your_backend_api_key
AI_BACKEND_PROVIDER=gemini
GEMINI_API_KEY=your_gemini_api_key
GEMINI_MODEL=your_supported_gemini_model
```

Use the same backend API key in the desktop and backend environment configurations.

### 6. Start the Backend

From the project root:

```bash
python -m uvicorn backend.main:app --host 127.0.0.1 --port 8000 --reload
```

### 7. Start SVARA AI

Open another terminal, activate the virtual environment, and run:

```bash
python main.py
```

The application should start with its system tray interface.

**Important:** Never upload your actual `.env` files or API credentials to GitHub. Only the `.env.example` templates should be committed.

---

## Running Tests

SVARA includes automated tests for its application modules and backend.

Run the complete test suite:

```bash
python -m pytest
```

Run backend tests:

```bash
python -m pytest backend/tests/ -v
```

Run individual test modules:

```bash
python -m pytest tests/test_ai_engine.py -v
python -m pytest tests/test_audio.py
python -m pytest tests/test_screen_capture.py
python -m pytest tests/test_pipeline.py
```

Some features require manual verification on Windows with actual hardware, microphone access, and API credentials.

---

## Privacy and Security

SVARA is designed with user-controlled screen capture and microphone access.

- Screen capture is initiated explicitly by the user.
- Microphone recording is activated during an assistant session.
- Screenshots and audio are processed in memory rather than automatically saved.
- AI requests containing screenshots and prompts are sent to the configured AI backend.
- Backend authentication uses bearer tokens.
- API keys are loaded through environment variables.
- Sensitive credentials are not intended to be exposed in application logs.

Users should avoid sending confidential screen content to external AI providers.

---

## Development Status

SVARA AI is currently under active development.

The repository includes the desktop application, AI backend, voice processing, screen capture, floating interface, and automated tests.

However, not every feature has been verified on real Windows hardware.

Areas requiring further testing and improvement include:

- Real-world microphone recording and speech recognition.
- End-to-end Gemini API integration.
- Windows global keyboard shortcut and system tray behaviour.
- Screen capture exclusion and privacy behaviour.
- Text-to-speech output on Windows.
- Windows executable packaging and distribution.

Features and implementation details may change as development progresses.

---

## 🚧 Development Status

SVARA AI is currently under active development. The core desktop assistant functionality has been implemented, and further improvements are being made to enhance reliability, performance, and usability.

### ✅ Implemented Features

- Voice-based interaction using Faster-Whisper.
- Global keyboard shortcut to activate the assistant.
- Screen capture with support for active monitor, all monitors, and selected regions.
- Context-aware question answering using screenshots and voice transcripts.
- Gemini API integration through a modular backend.
- FastAPI backend with API-key authentication.
- Floating assistant window with text input and response display.
- System tray integration.
- Conversation history support.
- Optional text-to-speech output.
- Privacy controls and configurable settings.

### 🔄 Currently Under Development

- Improving speech recognition accuracy and reliability.
- Enhancing context-aware response quality.
- Improving error handling and backend stability.
- Testing the complete application workflow on Windows.
- Refining the user interface and overall user experience.

### 🔮 Future Improvements

Planned development areas include:

- Improving speech recognition accuracy and responsiveness.
- Expanding multilingual voice interaction.
- Improving contextual understanding and conversation handling.
- Enhancing the floating assistant interface.
- Improving backend scalability and provider flexibility.
- Completing Windows executable packaging.
- Expanding automated and real-world testing.

**Note:** Some features are implemented but still require further testing. The project is not yet considered a stable production release.

---

## Contributing

SVARA AI is an ongoing development project.

Suggestions, bug reports, and contributions are welcome. If you find an issue or have an improvement idea, feel free to open a GitHub issue.

---

## License

A license has not yet been selected for this project.

---