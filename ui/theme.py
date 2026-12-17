"""Light and dark colour themes and font sizes for the web app.

The look is defined once in static/css/style.css, written against CSS custom
properties (``var(--surface)``, ``var(--text)`` ...). This module supplies the
values of those properties for the chosen theme and font size, so switching
theme or font size only swaps a small block of variables.
"""

from functools import lru_cache

from utils.config import PROJECT_ROOT

STYLESHEET_PATH = PROJECT_ROOT / "static" / "css" / "style.css"

DEFAULT_THEME = "Light"
DEFAULT_FONT_SIZE = "Medium"

# Base font size in pixels; every size in the stylesheet is in rem, so the whole
# interface scales with it.
FONT_SIZES = {"Small": 15, "Medium": 16, "Large": 18}

# The species colours are the first three slots of a colour-blind-safe palette,
# checked separately against the light and the dark card surface.
THEMES = {
    "Light": {
        "scheme": "light",
        "bg": "#f5f7fb",
        "glow-1": "rgba(99, 102, 241, 0.12)",
        "glow-2": "rgba(20, 184, 166, 0.10)",
        "surface": "#ffffff",
        "surface-2": "#f4f6fb",
        "surface-3": "#eceff6",
        "input-bg": "#fbfcfe",
        "border": "#e4e8f0",
        "border-strong": "#d0d6e2",
        "text": "#101828",
        "text-2": "#475467",
        "text-3": "#667085",
        "primary": "#4f46e5",
        "primary-text": "#4338ca",
        "primary-soft": "rgba(79, 70, 229, 0.08)",
        "ring": "rgba(79, 70, 229, 0.22)",
        "button-from": "#4f46e5",
        "button-to": "#7c3aed",
        "button-shadow": "0 10px 24px -10px rgba(79, 70, 229, 0.65)",
        "title-gradient": "linear-gradient(115deg, #312e81 0%, #4f46e5 50%, #0f766e 100%)",
        "header-bg": "rgba(245, 247, 251, 0.78)",
        "header-border": "rgba(16, 24, 40, 0.06)",
        "panel-bg": "#ffffff",
        "shadow-sm": "0 1px 2px rgba(16, 24, 40, 0.06)",
        "shadow": "0 1px 3px rgba(16, 24, 40, 0.05), 0 12px 32px -14px rgba(16, 24, 40, 0.14)",
        "shadow-lg": "0 2px 6px rgba(16, 24, 40, 0.06), 0 24px 48px -18px rgba(16, 24, 40, 0.24)",
        "error-bg": "#fef3f2",
        "error-border": "#fecdca",
        "error-text": "#b42318",
        "warning-bg": "#fffaeb",
        "warning-border": "#fedf89",
        "warning-text": "#93370d",
        "setosa": "#257de0",
        "versicolor": "#f47230",
        "virginica": "#00b894",
    },
    "Dark": {
        "scheme": "dark",
        "bg": "#0a0f1e",
        "glow-1": "rgba(99, 102, 241, 0.20)",
        "glow-2": "rgba(20, 184, 166, 0.11)",
        "surface": "#10172a",
        "surface-2": "#0c1222",
        "surface-3": "#1a2238",
        "input-bg": "#0c1222",
        "border": "#1f2940",
        "border-strong": "#2e3a5a",
        "text": "#eef1f8",
        "text-2": "#b6bfd3",
        "text-3": "#8d97ae",
        "primary": "#818cf8",
        "primary-text": "#a5b4fc",
        "primary-soft": "rgba(129, 140, 248, 0.14)",
        "ring": "rgba(129, 140, 248, 0.35)",
        "button-from": "#4f46e5",
        "button-to": "#7c3aed",
        "button-shadow": "0 10px 26px -10px rgba(99, 102, 241, 0.85)",
        "title-gradient": "linear-gradient(115deg, #e0e7ff 0%, #a5b4fc 50%, #5eead4 100%)",
        "header-bg": "rgba(10, 15, 30, 0.72)",
        "header-border": "rgba(255, 255, 255, 0.06)",
        "panel-bg": "#0d1326",
        "shadow-sm": "0 1px 2px rgba(0, 0, 0, 0.40)",
        "shadow": "0 1px 2px rgba(0, 0, 0, 0.35), 0 14px 34px -14px rgba(0, 0, 0, 0.65)",
        "shadow-lg": "0 2px 6px rgba(0, 0, 0, 0.40), 0 26px 50px -18px rgba(0, 0, 0, 0.75)",
        "error-bg": "rgba(240, 68, 56, 0.12)",
        "error-border": "rgba(240, 68, 56, 0.38)",
        "error-text": "#fda29b",
        "warning-bg": "rgba(247, 144, 9, 0.12)",
        "warning-border": "rgba(247, 144, 9, 0.38)",
        "warning-text": "#fec84b",
        "setosa": "#338ced",
        "versicolor": "#e76624",
        "virginica": "#00a888",
    },
}


@lru_cache(maxsize=4)
def _read_stylesheet(modified: float) -> str:
    return STYLESHEET_PATH.read_text(encoding="utf-8")


def _stylesheet() -> str:
    """The static stylesheet (re-read only when the file changes)."""
    return _read_stylesheet(STYLESHEET_PATH.stat().st_mtime)


def theme_variables(theme: str, font_size: str) -> str:
    """CSS custom properties for one theme and font size (unknown names fall back
    to the defaults)."""
    palette = THEMES.get(theme, THEMES[DEFAULT_THEME])
    pixels = FONT_SIZES.get(font_size, FONT_SIZES[DEFAULT_FONT_SIZE])
    lines = [f"  --{name}: {value};" for name, value in palette.items()]
    lines.append(f"  --font-size: {pixels}px;")
    return ":root {\n" + "\n".join(lines) + "\n}"


def build_css(theme: str, font_size: str) -> str:
    """The complete <style> block for the page."""
    theme = theme if theme in THEMES else DEFAULT_THEME
    font_size = font_size if font_size in FONT_SIZES else DEFAULT_FONT_SIZE
    return (f"<style>\n/* iris-theme: {theme}; font-size: {font_size} */\n"
            f"{theme_variables(theme, font_size)}\n{_stylesheet()}\n</style>")
