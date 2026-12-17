"""Small HTML builders for the web app.

Each function returns one HTML string for ``st.html``. They only format values
they are given: no prediction or validation happens here. All styling is in
static/css/style.css.
"""

from html import escape

from ui.flowers import FLOWERS, FlowerInfo, image_data_uri
from utils.config import FEATURE_COLUMNS, SPECIES

# Colour of each species, as a CSS variable set by ui/theme.py.
SPECIES_COLOUR = {
    "Iris-setosa": "var(--setosa)",
    "Iris-versicolor": "var(--versicolor)",
    "Iris-virginica": "var(--virginica)",
}

# Icons from the Material Symbols font that ships with Streamlit (works offline;
# st.html does not allow inline SVG).
_ICON = '<span class="icon" aria-hidden="true" translate="no">{}</span>'
ICONS = {
    "check": _ICON.format("check_circle"),
    "settings": _ICON.format("settings"),
}


def _percent(value: float) -> str:
    return f"{value:.1%}"


def _cm(value: float) -> str:
    return f"{value:g}"


def _photo(info: FlowerInfo, css_class: str) -> str:
    uri = image_data_uri(info.species)
    if uri is None:
        return f'<div class="photo-missing">{escape(info.display_name)}</div>'
    return (f'<img class="{css_class}" src="{uri}" data-species="{info.species}" '
            f'alt="Photograph of {escape(info.scientific_name)} ({escape(info.common_name)})" '
            'loading="lazy" decoding="async">')


def _credit(info: FlowerInfo) -> str:
    link = 'target="_blank" rel="noopener noreferrer"'
    return (f'<p class="credit">Photo: <a href="{info.source_url}" {link}>{escape(info.photographer)}</a>, '
            f'<a href="{info.licence_url}" {link}>{escape(info.licence)}</a></p>')


# --------------------------------------------------------------------------- #
# Page header
# --------------------------------------------------------------------------- #
def hero(title: str, subtitle: str) -> str:
    """The page title and subtitle."""
    return ('<header class="hero">'
            f'<h1 class="hero-title">{escape(title)}</h1>'
            f'<p class="hero-subtitle">{escape(subtitle)}</p>'
            '</header>')


# --------------------------------------------------------------------------- #
# Result
# --------------------------------------------------------------------------- #
def result_card(result, values: dict) -> str:
    """The predicted species with ONLY its own photograph, the model confidence
    and the probability of each species (when the model provides them)."""
    info = FLOWERS[result.species]
    confidence = probabilities = ""
    if result.probabilities is not None:
        rows = []
        for species in SPECIES:                       # fixed order: colour follows the species
            probability = float(result.probabilities.get(species, 0.0))
            name = FLOWERS[species].display_name
            top = " is-top" if species == result.species else ""
            rows.append(
                f'<div class="prob-row{top}" style="--c: {SPECIES_COLOUR[species]}" '
                f'title="{name}: {_percent(probability)}" role="listitem">'
                f'<div class="prob-head"><span class="prob-name"><i class="dot"></i>{name}</span>'
                f'<span class="prob-value">{_percent(probability)}</span></div>'
                f'<div class="prob-track"><div class="prob-fill" '
                f'style="width: {min(max(probability, 0.0), 1.0) * 100:.2f}%"></div></div></div>')
        confidence = ('<div class="confidence">'
                      f'<span class="confidence-value">{_percent(result.confidence)}</span>'
                      '<span class="confidence-label">Model confidence</span></div>')
        probabilities = ('<p class="probs-title">Probability for each species</p>'
                         '<div class="probs" role="list" aria-label="Probability for each species">'
                         + "".join(rows) + '</div>')
    sepal_l, sepal_w, petal_l, petal_w = (values[f] for f in FEATURE_COLUMNS)
    return (f'<article class="result-card" data-species="{result.species}" '
            f'style="--c: {SPECIES_COLOUR[result.species]}" role="status" aria-live="polite">'
            f'<div class="result-media">{_photo(info, "result-photo")}'
            f'<span class="result-tag">{ICONS["check"]}Prediction</span></div>'
            '<div class="result-body">'
            '<div class="result-top"><div>'
            '<p class="eyebrow">Predicted species</p>'
            f'<h2 class="result-name">{escape(result.display_name)}</h2>'
            f'<p class="result-latin"><em>{escape(info.scientific_name)}</em> &middot; '
            f'{escape(info.common_name)}</p></div>'
            f'{confidence}</div>'
            f'{probabilities}'
            f'<p class="result-meta">Your measurements: sepal {_cm(sepal_l)} &times; {_cm(sepal_w)} cm, '
            f'petal {_cm(petal_l)} &times; {_cm(petal_w)} cm (length &times; width)</p>'
            f'{_credit(info)}</div></article>')


# --------------------------------------------------------------------------- #
# Settings panel
# --------------------------------------------------------------------------- #
def settings_title() -> str:
    return f'<p class="settings-title">{ICONS["settings"]}Settings</p>'
