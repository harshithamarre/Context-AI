"""Dark theme (Qt style sheet) and colour tokens for ContextAI.

Palette
  ink      #10131A  window card
  surface  #171C26  inputs, panels
  raised   #1F2633  buttons, hover
  line     #2A3243  borders
  text     #E7EAF1  primary text      muted #8A94A8  secondary text
  accent   #7C9CFF  primary action    rec #FF5D73  microphone live
  amber    #F5B94A  thinking          ok  #5FD0A0  screen captured
"""

from __future__ import annotations

INK = "#10131A"
SURFACE = "#171C26"
RAISED = "#1F2633"
LINE = "#2A3243"
TEXT = "#E7EAF1"
MUTED = "#8A94A8"
ACCENT = "#7C9CFF"
ACCENT_HOVER = "#97B0FF"
REC = "#FF5D73"
AMBER = "#F5B94A"
OK = "#5FD0A0"
ERROR = "#FF8A94"

FONT_STACK = '"Segoe UI Variable Text", "Segoe UI", "Inter", "Helvetica Neue", sans-serif'
MONO_STACK = '"Cascadia Mono", "Consolas", "Menlo", monospace'

STATE_COLORS = {
    "idle": ACCENT,
    "capturing": OK,
    "listening": REC,
    "transcribing": AMBER,
    "confirming": ACCENT,
    "thinking": AMBER,
    "speaking": OK,
}

APP_STYLESHEET = f"""
* {{
    font-family: {FONT_STACK};
    font-size: 10pt;
    color: {TEXT};
}}
QWidget#floatingRoot {{ background: transparent; }}
QFrame#card {{
    background: {INK};
    border: 1px solid {LINE};
    border-radius: 16px;
}}
QLabel#title {{ font-size: 11pt; font-weight: 600; }}
QLabel#status {{ color: {MUTED}; font-size: 9pt; }}
QLabel#muted, QLabel#hint {{ color: {MUTED}; font-size: 8.5pt; }}
QLabel#caption {{ font-size: 9pt; }}
QLabel#thumb {{
    background: {SURFACE};
    border: 1px solid {LINE};
    border-radius: 6px;
}}
QLabel#errorLabel {{
    color: {ERROR};
    background: rgba(255, 138, 148, 0.10);
    border: 1px solid rgba(255, 138, 148, 0.35);
    border-radius: 8px;
    padding: 7px 9px;
}}
QFrame#contextRow, QFrame#listenRow {{
    background: {SURFACE};
    border: 1px solid {LINE};
    border-radius: 10px;
}}
QFrame#listenRow {{ border-color: rgba(255, 93, 115, 0.55); }}

QTextBrowser#response {{
    background: {SURFACE};
    border: 1px solid {LINE};
    border-radius: 10px;
    padding: 8px;
    selection-background-color: {ACCENT};
    selection-color: {INK};
}}
QLineEdit, QSpinBox, QDoubleSpinBox, QComboBox {{
    background: {SURFACE};
    border: 1px solid {LINE};
    border-radius: 9px;
    padding: 7px 10px;
    selection-background-color: {ACCENT};
    selection-color: {INK};
}}
QLineEdit:focus, QSpinBox:focus, QDoubleSpinBox:focus, QComboBox:focus {{ border-color: {ACCENT}; }}
QComboBox QAbstractItemView {{
    background: {SURFACE};
    border: 1px solid {LINE};
    selection-background-color: {RAISED};
    selection-color: {TEXT};
}}
QPushButton, QToolButton {{
    background: {RAISED};
    border: 1px solid {LINE};
    border-radius: 9px;
    padding: 6px 12px;
}}
QPushButton:hover, QToolButton:hover {{ border-color: {ACCENT}; }}
QPushButton:pressed, QToolButton:pressed {{ background: {SURFACE}; }}
QPushButton:disabled, QToolButton:disabled {{ color: {MUTED}; border-color: {LINE}; }}
QPushButton#primary {{
    background: {ACCENT};
    border-color: {ACCENT};
    color: {INK};
    font-weight: 600;
}}
QPushButton#primary:hover {{ background: {ACCENT_HOVER}; }}
QPushButton#danger {{ border-color: rgba(255, 93, 115, 0.6); color: {REC}; }}
QToolButton#iconButton {{
    background: transparent;
    border: 1px solid transparent;
    border-radius: 8px;
    padding: 4px 7px;
    font-size: 11pt;
}}
QToolButton#iconButton:hover {{ background: {RAISED}; border-color: {LINE}; }}
QToolButton#iconButton:checked {{ color: {ACCENT}; }}
QPushButton#micButton {{
    background: {ACCENT};
    border: none;
    border-radius: 20px;
    min-width: 40px; max-width: 40px; min-height: 40px; max-height: 40px;
    padding: 0px;
    font-size: 13pt;
    color: {INK};
}}
QPushButton#micButton:hover {{ background: {ACCENT_HOVER}; }}
QPushButton#micButton[listening="true"] {{ background: {REC}; color: white; }}
QPushButton#micButton:disabled {{ background: {RAISED}; color: {MUTED}; }}
QProgressBar#busyBar {{
    background: {SURFACE};
    border: none;
    border-radius: 1px;
    max-height: 3px;
}}
QProgressBar#busyBar::chunk {{ background: {AMBER}; border-radius: 1px; }}
QCheckBox {{ spacing: 7px; }}
QCheckBox::indicator {{
    width: 15px; height: 15px;
    border: 1px solid {LINE}; border-radius: 4px; background: {SURFACE};
}}
QCheckBox::indicator:checked {{ background: {ACCENT}; border-color: {ACCENT}; }}
QGroupBox {{
    border: 1px solid {LINE};
    border-radius: 10px;
    margin-top: 12px;
    padding: 12px 10px 8px 10px;
}}
QGroupBox::title {{ subcontrol-origin: margin; left: 12px; padding: 0 4px; color: {MUTED}; }}
QDialog {{ background: {INK}; }}
QScrollBar:vertical {{ background: transparent; width: 9px; margin: 2px; }}
QScrollBar::handle:vertical {{ background: {LINE}; border-radius: 4px; min-height: 24px; }}
QScrollBar::handle:vertical:hover {{ background: {MUTED}; }}
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {{ height: 0; }}
QToolTip {{ background: {SURFACE}; color: {TEXT}; border: 1px solid {LINE}; padding: 4px 6px; }}
"""

# Applied to the Markdown document inside the response browser.
RESPONSE_DOCUMENT_CSS = f"""
body {{ color: {TEXT}; }}
p, li {{ line-height: 135%; }}
a {{ color: {ACCENT}; }}
code {{ font-family: {MONO_STACK}; background-color: {RAISED}; }}
pre {{ font-family: {MONO_STACK}; background-color: #0C0F14; }}
blockquote {{ color: {MUTED}; }}
h1, h2, h3 {{ color: {TEXT}; }}
"""
