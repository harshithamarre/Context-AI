# Build a Windows executable with PyInstaller. Run from the project folder with the venv active:
#   .\build_exe.ps1
$ErrorActionPreference = "Stop"
python -m pip install pyinstaller
python tools/generate_icons.py

python -m PyInstaller --noconfirm --clean --windowed --name ContextAI `
    --icon assets/icons/contextai.ico `
    --add-data "assets;assets" `
    --collect-all faster_whisper `
    --collect-all ctranslate2 `
    --collect-all onnxruntime `
    --collect-all av `
    --collect-all pyttsx3 `
    --collect-submodules google.genai `
    --hidden-import comtypes.client `
    main.py

Write-Host ""
Write-Host "Built: dist\ContextAI\ContextAI.exe"
Write-Host "Put your .env file (GEMINI_API_KEY=...) next to ContextAI.exe, or in %APPDATA%\ContextAI\.env"
