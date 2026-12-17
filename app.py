"""Iris Flower Classifier - Streamlit web application.

Run from the project folder:

    py -m streamlit run app.py

FOUR NUMERICAL INPUTS -> EXISTING SVM MODEL -> IRIS SPECIES PREDICTION.

The app only LOADS the trained model (models/iris_model.joblib). It never
retrains, replaces or changes it, and it never changes data/Iris.csv.
Validation and prediction are done by utils/prediction.py; the ui/ package
only decides how things look (themes, font sizes, cards, photographs).
"""

import sklearn
import streamlit as st

from ui import components
from ui.theme import DEFAULT_FONT_SIZE, DEFAULT_THEME, FONT_SIZES, THEMES, build_css
from utils.config import FEATURE_COLUMNS, METADATA_PATH, MODEL_PATH
from utils.model_utils import ModelLoadError, ModelNotFoundError, load_metadata, load_model
from utils.prediction import predict_species, validate_measurements

st.set_page_config(page_title="Iris Flower Classifier", page_icon=":material/local_florist:",
                   layout="wide")

TITLE = "Iris Flower Classifier"
SUBTITLE = "Predict the species of an Iris flower using machine learning."

# The four inputs, in the exact order the model was trained with.
INPUT_LABELS = {
    "SepalLengthCm": "Sepal Length (cm)",
    "SepalWidthCm": "Sepal Width (cm)",
    "PetalLengthCm": "Petal Length (cm)",
    "PetalWidthCm": "Petal Width (cm)",
}
PLACEHOLDERS = {"SepalLengthCm": "e.g. 5.1", "SepalWidthCm": "e.g. 3.5",
                "PetalLengthCm": "e.g. 1.4", "PetalWidthCm": "e.g. 0.2"}
THEME_LABELS = {"Light": ":material/light_mode: Light", "Dark": ":material/dark_mode: Dark"}


# --------------------------------------------------------------------------- #
# Loading (read-only)
# --------------------------------------------------------------------------- #
@st.cache_resource(show_spinner=False)
def get_model():
    """Load the existing trained SVM pipeline once (read-only)."""
    return load_model(MODEL_PATH)


@st.cache_data(show_spinner=False)
def get_metadata() -> dict | None:
    """Training summary (value ranges, library versions); optional."""
    try:
        return load_metadata(METADATA_PATH)
    except (ModelNotFoundError, ModelLoadError):
        return None


# --------------------------------------------------------------------------- #
# Settings (a panel that opens from the Settings button)
# --------------------------------------------------------------------------- #
def init_settings() -> None:
    """Default settings. Streamlit forgets the value of a widget that is not drawn,
    so each choice is written back to the session on every run: the theme and font
    size are kept while the settings panel is closed."""
    st.session_state.setdefault("settings_open", False)
    st.session_state["theme"] = st.session_state.get("theme", DEFAULT_THEME)
    st.session_state["font_size"] = st.session_state.get("font_size", DEFAULT_FONT_SIZE)


def toggle_settings() -> None:
    st.session_state["settings_open"] = not st.session_state["settings_open"]


def close_settings() -> None:
    st.session_state["settings_open"] = False


def reset_settings() -> None:
    """Callback of the Reset settings button (runs before the page is redrawn)."""
    st.session_state["theme"] = DEFAULT_THEME
    st.session_state["font_size"] = DEFAULT_FONT_SIZE


def render_settings() -> None:
    """The gear Settings button (top right) and, only while it is open, the panel."""
    st.button("Settings", key="settings_toggle", icon=":material/settings:",
              on_click=toggle_settings)
    if not st.session_state["settings_open"]:
        return
    with st.container(key="settings_panel"):
        with st.container(horizontal=True, horizontal_alignment="distribute",
                          vertical_alignment="center", key="settings_head"):
            st.html(components.settings_title())
            st.button("Close settings", key="settings_close", icon=":material/close:",
                      on_click=close_settings)
        st.radio("Theme", list(THEMES), key="theme", horizontal=True, format_func=THEME_LABELS.get)
        st.radio("Font size", list(FONT_SIZES), key="font_size", horizontal=True)
        st.button("Reset settings", key="reset_settings", on_click=reset_settings,
                  icon=":material/restart_alt:", width="stretch")


# --------------------------------------------------------------------------- #
# Prediction
# --------------------------------------------------------------------------- #
def run_prediction(model, metadata: dict | None) -> dict:
    """Validate the four values and, if they are valid, ask the existing SVM."""
    measurements = {feature: st.session_state.get(f"input_{feature}") for feature in FEATURE_COLUMNS}
    validation = validate_measurements(measurements, (metadata or {}).get("feature_ranges"))
    if not validation.is_valid:
        errors = []
        missing = [INPUT_LABELS[f] for f in FEATURE_COLUMNS if measurements[f] is None]
        if missing:
            errors.append("Please enter all four measurements. Missing: " + ", ".join(missing) + ".")
        errors += [message for message in validation.errors if "is required" not in message]
        return {"errors": errors}
    return {"result": predict_species(model, validation.values),
            "values": validation.values, "warnings": validation.warnings}


def on_predict(model, metadata: dict | None) -> None:
    """Callback of the Predict Species button. It runs before the page is redrawn,
    so the page already knows whether to show a result. The outcome is kept in the
    session so it stays visible when a setting is changed."""
    st.session_state["outcome"] = run_prediction(model, metadata)


def render_form(model, metadata: dict | None) -> None:
    """The four measurement inputs (two columns) and the Predict Species button."""
    with st.form("prediction_form"):
        for row in (FEATURE_COLUMNS[:2], FEATURE_COLUMNS[2:]):      # sepal row, petal row
            for column, feature in zip(st.columns(2, gap="medium"), row):
                column.number_input(INPUT_LABELS[feature], value=None, step=0.1, format="%.1f",
                                    placeholder=PLACEHOLDERS[feature], key=f"input_{feature}")
        st.form_submit_button("Predict Species", type="primary", width="stretch",
                              icon=":material/auto_awesome:", on_click=on_predict,
                              args=(model, metadata))


def render_predictor() -> None:
    """Before a prediction: only the input card. After one: the input card and the
    result card side by side (stacked on a phone)."""
    metadata = get_metadata()
    try:
        model = get_model()
    except (ModelNotFoundError, ModelLoadError) as error:
        st.error("The trained model could not be loaded, so no prediction is possible. "
                 "Please restore the original file `models/iris_model.joblib`.", icon=":material/block:")
        st.caption(f"Details: {error}")
        return

    trained_with = (metadata or {}).get("library_versions", {}).get("scikit-learn")
    if trained_with and trained_with != sklearn.__version__:
        st.warning(f"The model was trained with scikit-learn {trained_with}, but "
                   f"{sklearn.__version__} is installed. Install scikit-learn {trained_with} "
                   "(see requirements.txt) for reliable predictions.", icon=":material/warning:")

    outcome = st.session_state.get("outcome") or {}
    if "result" not in outcome:
        with st.container(key="form_area"):
            render_form(model, metadata)
            for message in outcome.get("errors", []):
                st.error(message, icon=":material/error:")
        return

    form_column, result_column = st.columns([1, 1.12], gap="large")
    with form_column:
        render_form(model, metadata)
    with result_column:
        st.html(components.result_card(outcome["result"], outcome["values"]))
        for message in outcome["warnings"]:
            st.warning(message, icon=":material/info:")


# --------------------------------------------------------------------------- #
# Page
# --------------------------------------------------------------------------- #
def main() -> None:
    init_settings()
    st.html(build_css(st.session_state["theme"], st.session_state["font_size"]))
    st.html(components.hero(TITLE, SUBTITLE))
    render_predictor()
    render_settings()


main()
