"""Every text colour of the shared look has a contrast ratio of at least 4.5:1 against its own background (WCAG AA).

Client review of 30 Nov 2026: notes and subtexts such as "Low reliability" and "Why this reliability" were hard to
read. Run from the repo root: python -m pytest 03-shared/tests -q
"""
import re
import sys
import tomllib
from pathlib import Path

import pytest

DASH = Path(__file__).resolve().parents[1] / "dashboard"
sys.path.insert(0, str(DASH))
pytest.importorskip("streamlit")
import rec_ui  # noqa: E402
import ui_theme  # noqa: E402

AA = 4.5


def _rgb(colour: str) -> tuple:
    c = colour.lstrip("#")
    return tuple(int(c[i:i + 2], 16) for i in (0, 2, 4))


def _luminance(rgb: tuple) -> float:
    def channel(v):
        v /= 255
        return v / 12.92 if v <= 0.04045 else ((v + 0.055) / 1.055) ** 2.4
    r, g, b = (channel(v) for v in rgb)
    return 0.2126 * r + 0.7152 * g + 0.0722 * b


def ratio(text: str, background: str) -> float:
    """WCAG contrast ratio of two colours written as #rrggbb."""
    a, b = sorted((_luminance(_rgb(text)), _luminance(_rgb(background))), reverse=True)
    return (a + 0.05) / (b + 0.05)


def over(colour: str, alpha: float, under: str) -> str:
    """A see-through colour painted over an opaque one."""
    return "#" + "".join(f"{round(c * alpha + u * (1 - alpha)):02x}" for c, u in zip(_rgb(colour), _rgb(under)))


VAR = dict(re.findall(r"--([\w-]+):\s*(#[0-9a-fA-F]{6})", ui_theme.CSS))
PRIMARY = tomllib.loads((DASH / ".streamlit" / "config.toml").read_text(encoding="utf-8"))["theme"]["primaryColor"]
WHITE, SOFT = "#ffffff", "#eef1ea"                 # SOFT: tags, and the track of the sidebar's role control
PANEL = ("#f6f8f3", "#e9eee3")                     # the two ends of the gradient of the main panel and the sidebar
CARD = over(WHITE, 0.62, PANEL[1])                 # a frosted card (--glass) on the darker end of the panel
SIDE_CARD = over(WHITE, 0.5, PANEL[1])             # a card of team settings in the sidebar
BACKGROUNDS = (WHITE, *PANEL, CARD, SIDE_CARD, SOFT)


@pytest.mark.parametrize("name", ["ink", "muted", "navy", "lime"])
def test_text_colours_are_readable_on_every_light_background(name):
    for bg in BACKGROUNDS:
        assert ratio(VAR[name], bg) >= AA, (name, bg, round(ratio(VAR[name], bg), 2))
    assert ratio(VAR["muted"], SOFT) >= AA                     # crop profile tags and the sidebar's tags


def test_white_text_on_the_filled_buttons_and_chips():
    for fill in (VAR["ink"], VAR["lime"], PRIMARY):            # pills, chips, primary buttons, multiselect tags
        assert ratio(WHITE, fill) >= AA, fill


def test_streamlit_primary_colour_is_readable_as_text():
    """Streamlit writes some text in the theme's primary colour (the active tab, a slider value)."""
    for bg in BACKGROUNDS:
        assert ratio(PRIMARY, bg) >= AA, bg


def test_result_badges():
    badges = re.findall(r"\.result-badge\.(\w+) \{ background: (#[0-9a-f]{6}); color: ([^;]+);", rec_ui.CSS)
    assert {b[0] for b in badges} == {"ok", "alert", "unsure", "retake"}
    for name, bg, fg in badges:
        fg = VAR["navy"] if fg.startswith("var(--navy") else fg
        assert ratio(fg, bg) >= AA, name


def test_white_text_on_the_sidebar_banner():
    """The banner on top of the sidebar repeats the crop rows of the page background under a dark shade (10% where
    it is lightest); white text stays readable on its lightest stripe, and on the green circle of the name."""
    banner = re.search(r"\.side-hero \{(.*?)\}", ui_theme.CSS, re.S).group(1)
    lightest = max(re.findall(r"#[0-9a-f]{6}", banner), key=lambda c: _luminance(_rgb(c)))
    assert "rgba(8,28,10,.1)" in banner
    assert ratio(WHITE, over("#081c0a", 0.1, lightest)) >= AA
    assert ratio(WHITE, "#2f4d06") >= AA                        # the darker end of the circle (the other is --lime)


def test_inline_code_is_dark_text():
    """Streamlit 1.66 draws inline code in a light green (4.1:1 on the panel); the theme writes it in --ink."""
    assert ('.stApp [data-testid="stMarkdownContainer"] code, .stApp [data-testid="stCaptionContainer"] code '
            '{ color: var(--ink); }') in ui_theme.CSS


def test_captions_and_disabled_buttons_are_not_faded():
    """Streamlit draws captions at 60% opacity (3.9:1 here); the theme sets them to full opacity in --muted."""
    assert '[data-testid="stCaptionContainer"] { opacity: 1; color: var(--muted); }' in ui_theme.CSS
    assert ratio(VAR["muted"], "#dfe4da") >= AA                # a disabled primary button
