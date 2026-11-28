"""OCR (Optical Character Recognition) fallback for document awareness.

Provides fallback text extraction from captured screen regions when PDFs or
documents are scaled, blurry, or difficult to read purely through vision.
Supports:
1. pytesseract (if installed and configured)
2. Windows Native OCR (Windows.Media.Ocr.OcrEngine via WinRT / PowerShell)
3. Graceful fallback returning empty string if OCR is unavailable.
"""

from __future__ import annotations

import io
import logging
import os
import subprocess
import sys
import tempfile
from typing import Optional

from PIL import Image

log = logging.getLogger(__name__)

_WIN_OCR_PS_SCRIPT = r"""
param([string]$ImagePath)
try {
    Add-Type -AssemblyName System.Runtime.WindowsRuntime
    $asTaskGeneric = ([System.WindowsRuntimeSystemExtensions].GetMethods() | Where-Object {
        $_.Name -eq 'AsTask' -and $_.GetParameters().Count -eq 1 -and $_.GetParameters()[0].ParameterType.Name -eq 'IAsyncOperation`1'
    })[0]

    Function Await($WinRtTask, $ResultType) {
        $asTask = $asTaskGeneric.MakeGenericMethod($ResultType)
        $netTask = $asTask.Invoke($null, @($WinRtTask))
        $netTask.Wait(-1) | Out-Null
        $netTask.Result
    }

    [Windows.Storage.StorageFile, Windows.Storage, ContentType = WindowsRuntime] | Out-Null
    [Windows.Graphics.Imaging.BitmapDecoder, Windows.Graphics.Imaging, ContentType = WindowsRuntime] | Out-Null
    [Windows.Media.Ocr.OcrEngine, Windows.Media.Ocr, ContentType = WindowsRuntime] | Out-Null

    $fileTask = [Windows.Storage.StorageFile]::GetFileFromPathAsync($ImagePath)
    $file = Await $fileTask ([Windows.Storage.StorageFile])

    $streamTask = $file.OpenAsync([Windows.Storage.FileAccessMode]::Read)
    $stream = Await $streamTask ([Windows.Storage.Streams.IRandomAccessStream])

    $decoderTask = [Windows.Graphics.Imaging.BitmapDecoder]::CreateAsync($stream)
    $decoder = Await $decoderTask ([Windows.Graphics.Imaging.BitmapDecoder])

    $bitmapTask = $decoder.GetSoftwareBitmapAsync()
    $bitmap = Await $bitmapTask ([Windows.Graphics.Imaging.SoftwareBitmap])

    $engine = [Windows.Media.Ocr.OcrEngine]::TryCreateFromUserProfileLanguages()
    if (-not $engine) {
        $engine = [Windows.Media.Ocr.OcrEngine]::TryCreateFromLanguage([Windows.Globalization.Language]::new('en-US'))
    }

    $ocrTask = $engine.RecognizeAsync($bitmap)
    $result = Await $ocrTask ([Windows.Media.Ocr.OcrResult])

    [Console]::OutputEncoding = [System.Text.Encoding]::UTF8
    Write-Output $result.Text
} catch {
    Write-Error $_
}
"""


def _run_windows_native_ocr(image: Image.Image) -> str:
    """Run Windows 10/11 native OCR via Windows.Media.Ocr."""
    if sys.platform != "win32":
        return ""
    tmp_path = None
    try:
        with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tmp:
            tmp_path = tmp.name
            image.convert("RGB").save(tmp, format="PNG")

        cmd = [
            "powershell",
            "-NoProfile",
            "-NonInteractive",
            "-ExecutionPolicy",
            "Bypass",
            "-Command",
            _WIN_OCR_PS_SCRIPT,
            "-ImagePath",
            tmp_path,
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=10, encoding="utf-8")
        if proc.returncode == 0 and proc.stdout:
            return proc.stdout.strip()
        if proc.stderr:
            log.debug("Windows OCR stderr: %s", proc.stderr)
        return ""
    except Exception as exc:
        log.debug("Windows native OCR execution failed: %s", exc)
        return ""
    finally:
        if tmp_path and os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except OSError:
                pass


def _run_pytesseract(image: Image.Image) -> str:
    """Run pytesseract if installed."""
    try:
        import pytesseract
        return pytesseract.image_to_string(image).strip()
    except Exception:
        return ""


def extract_text_from_image(image: Optional[Image.Image]) -> str:
    """Extract visible text from image using available OCR engines."""
    if image is None:
        return ""

    # 1. Try pytesseract if available
    text = _run_pytesseract(image)
    if text:
        return text

    # 2. Try Windows native OCR
    if sys.platform == "win32":
        text = _run_windows_native_ocr(image)
        if text:
            return text

    return ""
