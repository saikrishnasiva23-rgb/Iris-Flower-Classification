"""Tests of the presentation layer: themes, stylesheet, local photographs and the
HTML cards. None of this touches the model."""

import base64
import re

import pytest

from ui import components
from ui.flowers import FLOWERS, FLOWERS_DIR, image_data_uri
from ui.theme import DEFAULT_FONT_SIZE, DEFAULT_THEME, FONT_SIZES, STYLESHEET_PATH, THEMES, build_css
from utils.config import SPECIES
from utils.prediction import PredictionResult


# --------------------------------------------------------------------------- #
# Themes and stylesheet
# --------------------------------------------------------------------------- #
def test_both_themes_define_every_colour_the_stylesheet_uses():
    used = set(re.findall(r"var\(--([a-z0-9-]+)", STYLESHEET_PATH.read_text(encoding="utf-8")))
    used.discard("c")                     # per-card species colour, set inline by components
    for name, palette in THEMES.items():
        missing = used - set(palette) - {"font-size"}
        assert not missing, f"{name} theme lacks {sorted(missing)}"
    assert set(THEMES["Light"]) == set(THEMES["Dark"])


@pytest.mark.parametrize("theme", list(THEMES))
@pytest.mark.parametrize("font_size", list(FONT_SIZES))
def test_build_css_contains_the_chosen_values(theme, font_size):
    css = build_css(theme, font_size)
    assert css.startswith("<style>") and css.endswith("</style>")
    assert f"iris-theme: {theme}; font-size: {font_size}" in css
    assert f"--bg: {THEMES[theme]['bg']};" in css
    assert f"--font-size: {FONT_SIZES[font_size]}px;" in css
    assert ".result-card" in css                                   # the stylesheet itself


def test_unknown_settings_fall_back_to_the_defaults():
    css = build_css("Purple", "Huge")
    assert f"iris-theme: {DEFAULT_THEME}; font-size: {DEFAULT_FONT_SIZE}" in css


def test_light_and_dark_mode_really_differ():
    light, dark = THEMES["Light"], THEMES["Dark"]
    assert (light["scheme"], dark["scheme"]) == ("light", "dark")
    for key in ("bg", "surface", "text", "border"):
        assert light[key] != dark[key]


# --------------------------------------------------------------------------- #
# Local photographs
# --------------------------------------------------------------------------- #
def test_one_local_photograph_per_species():
    assert set(FLOWERS) == set(SPECIES)
    for species, info in FLOWERS.items():
        data = info.image_path.read_bytes()
        assert info.image_path.parent == FLOWERS_DIR
        assert data[:3] == b"\xff\xd8\xff", f"{info.image_file} is not a JPEG"
        assert 20_000 < len(data) < 300_000
        uri = image_data_uri(species)
        assert uri.startswith("data:image/jpeg;base64,")
        assert base64.b64decode(uri.split(",", 1)[1]) == data      # exactly the stored file


def test_photographs_are_credited():
    attribution = (FLOWERS_DIR / "ATTRIBUTION.md").read_text(encoding="utf-8")
    for info in FLOWERS.values():
        assert info.image_file in attribution
        assert info.photographer in attribution and info.licence in attribution
        assert info.source_url.startswith("https://commons.wikimedia.org/wiki/File:")


def test_unknown_species_has_no_photo():
    assert image_data_uri("Iris-unknown") is None


# --------------------------------------------------------------------------- #
# HTML cards
# --------------------------------------------------------------------------- #
VALUES = {"SepalLengthCm": 6.7, "SepalWidthCm": 3.3, "PetalLengthCm": 5.7, "PetalWidthCm": 2.5}


def test_result_card_shows_only_the_predicted_species_photo():
    result = PredictionResult("Iris-virginica", "Iris Virginica", 0.974,
                              {"Iris-setosa": 0.013, "Iris-versicolor": 0.013, "Iris-virginica": 0.974})
    card = components.result_card(result, VALUES)
    assert card.count("<img") == 1 and image_data_uri("Iris-virginica") in card
    assert '<span class="confidence-value">97.4%</span>' in card
    assert card.count('class="prob-row') == 3
    assert "sepal 6.7 &times; 3.3 cm, petal 5.7 &times; 2.5 cm" in card


def test_result_card_without_probabilities_shows_no_confidence():
    """A model without predict_proba: species only, no invented confidence."""
    result = PredictionResult("Iris-setosa", "Iris Setosa", None, None)
    card = components.result_card(result, VALUES)
    assert "Iris Setosa" in card and image_data_uri("Iris-setosa") in card
    assert "confidence" not in card.lower() and "prob-row" not in card


def test_title_block_holds_only_the_title_and_subtitle():
    hero = components.hero("Iris Flower Classifier", "Predict the species.")
    assert hero == ('<header class="hero"><h1 class="hero-title">Iris Flower Classifier</h1>'
                    '<p class="hero-subtitle">Predict the species.</p></header>')


def test_html_is_compact_so_streamlit_renders_it_as_one_block():
    result = PredictionResult("Iris-setosa", "Iris Setosa", 0.98,
                              {"Iris-setosa": 0.98, "Iris-versicolor": 0.01, "Iris-virginica": 0.01})
    for html in (components.hero("T", "S"), components.settings_title(),
                 components.result_card(result, VALUES)):
        assert "\n" not in html
