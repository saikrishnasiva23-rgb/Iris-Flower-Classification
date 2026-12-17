"""Headless tests of the Streamlit app using Streamlit's built-in AppTest.

They run the real app.py without opening a browser:
four numerical inputs -> existing SVM model -> Iris species prediction,
plus the Settings panel (theme, font size, reset) and the result card.
"""

import re

import pandas as pd
import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

import utils.model_utils as model_utils
from ui.flowers import image_data_uri
from utils.config import FEATURE_COLUMNS, PROJECT_ROOT, SPECIES, SPECIES_DISPLAY_NAMES
from utils.prediction import predict_species

APP_FILE = str(PROJECT_ROOT / "app.py")
LABELS = ["Sepal Length (cm)", "Sepal Width (cm)", "Petal Length (cm)", "Petal Width (cm)"]

# One real flower of each species from data/Iris.csv (rows 1, 100 and 145).
FLOWERS_FROM_DATASET = {
    "Iris-setosa": [5.1, 3.5, 1.4, 0.2],
    "Iris-versicolor": [5.7, 2.8, 4.1, 1.3],
    "Iris-virginica": [6.7, 3.3, 5.7, 2.5],
}


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def run_app() -> AppTest:
    return AppTest.from_file(APP_FILE, default_timeout=60).run()


def predict_button(app: AppTest):
    return next(button for button in app.button if button.label == "Predict Species")


def enter_and_predict(app: AppTest, values) -> AppTest:
    for feature, value in zip(FEATURE_COLUMNS, values):
        app.number_input(key=f"input_{feature}").set_value(value)
    predict_button(app).click()
    return app.run()


def html_blocks(app: AppTest) -> list[str]:
    """Bodies of every st.html block (page CSS, title, result card ...)."""
    return [element.proto.body for element in app.get("html")]


def visible_blocks(app: AppTest) -> list[str]:
    """Every st.html block except the page stylesheet."""
    return [block for block in html_blocks(app) if not block.startswith("<style>")]


def photos_on_page(app: AppTest) -> int:
    return sum(block.count("<img") for block in html_blocks(app))


def open_settings(app: AppTest) -> AppTest:
    return app.button(key="settings_toggle").click().run()


def page_css(app: AppTest) -> str:
    return next(block for block in html_blocks(app) if block.startswith("<style>"))


def result_cards(app: AppTest) -> list[str]:
    return [block for block in html_blocks(app) if '<article class="result-card"' in block]


# --------------------------------------------------------------------------- #
# Layout
# --------------------------------------------------------------------------- #
def test_first_page_shows_only_title_subtitle_inputs_and_button(saved_model):
    app = run_app()
    assert not app.exception
    # the only visible HTML is the title and subtitle: no introduction, statistics,
    # placeholder card, gallery, model details or footer
    assert visible_blocks(app) == ['<header class="hero"><h1 class="hero-title">Iris Flower Classifier</h1>'
                                   '<p class="hero-subtitle">Predict the species of an Iris flower using '
                                   'machine learning.</p></header>']
    assert [n.label for n in app.main.number_input] == LABELS        # four inputs, in order
    assert [n.key for n in app.number_input] == [f"input_{f}" for f in FEATURE_COLUMNS]
    assert all(n.value is None for n in app.number_input)          # start empty
    assert [b.label for b in app.main.button] == ["Predict Species", "Settings"]
    assert photos_on_page(app) == 0                                # no flower photographs yet
    assert not result_cards(app) and not app.error and not app.warning
    assert not app.markdown and not app.caption and not app.metric
    assert len(app.radio) == 0                                     # settings are hidden
    assert len(app.sidebar.radio) == 0 and len(app.sidebar.button) == 0


def test_no_photo_upload_or_other_pages(saved_model):
    app = run_app()
    assert len(app.tabs) == 0
    assert len(app.get("file_uploader")) == 0
    assert len(app.get("camera_input")) == 0


# --------------------------------------------------------------------------- #
# Settings: theme, font size, reset
# --------------------------------------------------------------------------- #
def test_settings_button_opens_and_closes_the_settings_panel(saved_model):
    app = run_app()
    assert app.button(key="settings_toggle").label == "Settings"
    assert len(app.radio) == 0 and not any(b.key == "reset_settings" for b in app.button)

    open_settings(app)
    theme, font_size = app.radio
    assert (theme.label, theme.options, theme.value) == (
        "Theme", [":material/light_mode: Light", ":material/dark_mode: Dark"], "Light")
    assert (font_size.label, font_size.options, font_size.value) == (
        "Font size", ["Small", "Medium", "Large"], "Medium")
    assert app.button(key="reset_settings").label == "Reset settings"
    assert any('<p class="settings-title">' in block for block in html_blocks(app))

    app.button(key="settings_close").click().run()                # the close (X) button
    assert len(app.radio) == 0 and not any(b.key == "reset_settings" for b in app.button)
    assert not any('<p class="settings-title">' in block for block in html_blocks(app))

    open_settings(app)                                             # the Settings button
    assert len(app.radio) == 2                                     # also closes the panel
    open_settings(app)
    assert len(app.radio) == 0


def test_theme_selection_changes_the_page_colours(saved_model):
    app = open_settings(run_app())
    assert "iris-theme: Light" in page_css(app)
    assert "--bg: #f5f7fb;" in page_css(app)
    app.radio(key="theme").set_value("Dark").run()
    assert "iris-theme: Dark" in page_css(app)
    assert "--bg: #0a0f1e;" in page_css(app) and "--scheme: dark;" in page_css(app)


@pytest.mark.parametrize("size, pixels", [("Small", 15), ("Medium", 16), ("Large", 18)])
def test_font_size_selection_changes_the_base_size(saved_model, size, pixels):
    app = open_settings(run_app())
    app.radio(key="font_size").set_value(size).run()
    assert f"--font-size: {pixels}px;" in page_css(app)


def test_settings_are_kept_after_the_panel_is_closed(saved_model):
    app = open_settings(run_app())
    app.radio(key="theme").set_value("Dark").run()
    app.radio(key="font_size").set_value("Large").run()
    app.button(key="settings_close").click().run()
    assert "iris-theme: Dark; font-size: Large" in page_css(app)
    open_settings(app)                                             # and shown when reopened
    assert (app.radio(key="theme").value, app.radio(key="font_size").value) == ("Dark", "Large")


def test_reset_settings_restores_the_defaults(saved_model):
    app = open_settings(run_app())
    app.radio(key="theme").set_value("Dark").run()
    app.radio(key="font_size").set_value("Large").run()
    app.button(key="reset_settings").click().run()
    assert app.radio(key="theme").value == "Light"
    assert app.radio(key="font_size").value == "Medium"
    assert "iris-theme: Light; font-size: Medium" in page_css(app)


def test_result_stays_visible_when_settings_change(saved_model):
    app = open_settings(enter_and_predict(run_app(), FLOWERS_FROM_DATASET["Iris-versicolor"]))
    app.radio(key="theme").set_value("Dark").run()
    app.radio(key="font_size").set_value("Large").run()
    app.button(key="settings_close").click().run()
    cards = result_cards(app)
    assert len(cards) == 1 and "Iris Versicolor" in cards[0]


# --------------------------------------------------------------------------- #
# Predictions with the existing SVM
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("species", SPECIES)
def test_each_species_is_predicted_with_only_its_own_photo(saved_model, species):
    app = enter_and_predict(run_app(), FLOWERS_FROM_DATASET[species])
    assert not app.exception and not app.error
    (card,) = result_cards(app)
    assert f'<h2 class="result-name">{SPECIES_DISPLAY_NAMES[species]}</h2>' in card
    assert re.search(r'<span class="confidence-value">\d+\.\d%</span>', card)
    # exactly one photograph on the whole page: the predicted species' own
    assert card.count("<img") == 1 and photos_on_page(app) == 1
    assert f'data-species="{species}"' in card and image_data_uri(species) in card
    page = "".join(html_blocks(app))
    for other in SPECIES:
        if other != species:
            assert image_data_uri(other) not in page
    assert [n.value for n in app.number_input] == FLOWERS_FROM_DATASET[species]   # inputs kept


def test_app_result_and_confidence_equal_the_model_output(saved_model):
    model, _ = saved_model
    values = [6.3, 2.7, 4.9, 1.8]                      # a borderline flower
    app = enter_and_predict(run_app(), values)
    ordered = pd.DataFrame([values], columns=FEATURE_COLUMNS)
    expected_species = model.predict(ordered)[0]       # values in dataset column order
    probabilities = dict(zip(model.classes_, model.predict_proba(ordered)[0]))
    (card,) = result_cards(app)
    assert f'<h2 class="result-name">{SPECIES_DISPLAY_NAMES[expected_species]}</h2>' in card
    assert f'<span class="confidence-value">{probabilities[expected_species]:.1%}</span>' in card
    for species in SPECIES:
        assert (f'{SPECIES_DISPLAY_NAMES[species]}</span><span class="prob-value">'
                f'{probabilities[species]:.1%}</span>') in card


def test_inputs_are_passed_in_the_correct_feature_order(saved_model):
    """Each field must reach the model as its own feature: the virginica flower gives
    virginica, and the same numbers with sepal width and petal length swapped give setosa."""
    model, _ = saved_model
    app = enter_and_predict(run_app(), FLOWERS_FROM_DATASET["Iris-virginica"])
    assert '<h2 class="result-name">Iris Virginica</h2>' in result_cards(app)[0]
    swapped = [6.7, 5.7, 3.3, 2.5]
    app = enter_and_predict(run_app(), swapped)
    expected = predict_species(model, dict(zip(FEATURE_COLUMNS, swapped)))
    assert expected.species == "Iris-setosa"
    assert '<h2 class="result-name">Iris Setosa</h2>' in result_cards(app)[0]


# --------------------------------------------------------------------------- #
# Input validation and friendly errors
# --------------------------------------------------------------------------- #
def test_empty_inputs_give_a_friendly_error(saved_model):
    app = run_app()
    predict_button(app).click()
    app.run()
    assert not app.exception and not result_cards(app)
    assert "Please enter all four measurements" in app.error[0].value
    for label in LABELS:
        assert label in app.error[0].value


def test_partly_empty_inputs_name_the_missing_fields(saved_model):
    app = run_app()
    app.number_input(key="input_SepalLengthCm").set_value(5.1)
    app.number_input(key="input_PetalLengthCm").set_value(1.4)
    predict_button(app).click()
    app.run()
    assert not result_cards(app)
    message = app.error[0].value
    assert "Sepal Width (cm)" in message and "Petal Width (cm)" in message
    assert "Sepal Length (cm)" not in message


@pytest.mark.parametrize("bad_value", [0.0, -2.0, 25.0])
def test_out_of_range_values_are_rejected(saved_model, bad_value):
    app = enter_and_predict(run_app(), [5.1, 3.5, bad_value, 0.2])
    assert not app.exception and not result_cards(app)
    assert any("Petal length must be between 0.1 and 10.0 cm" in e.value for e in app.error)


def test_an_error_replaces_the_previous_result(saved_model):
    app = enter_and_predict(run_app(), FLOWERS_FROM_DATASET["Iris-setosa"])
    assert result_cards(app)
    app = enter_and_predict(app, [5.1, 3.5, 25.0, 0.2])
    assert not result_cards(app) and app.error and photos_on_page(app) == 0


def test_unusual_but_valid_values_predict_with_a_warning(saved_model):
    app = enter_and_predict(run_app(), [9.5, 3.0, 5.0, 1.8])
    assert result_cards(app)                           # still predicted
    assert any("outside the range seen during training" in w.value for w in app.warning)


def test_missing_model_gives_a_friendly_error(monkeypatch):
    def missing(*args, **kwargs):
        raise model_utils.ModelNotFoundError("No trained model found.")

    st.cache_resource.clear()
    monkeypatch.setattr(model_utils, "load_model", missing)
    app = run_app()
    st.cache_resource.clear()                          # do not keep the failure cached
    assert not app.exception
    assert "trained model could not be loaded" in app.error[0].value
    assert len(app.number_input) == 0                  # no inputs without a model
    assert photos_on_page(app) == 0
