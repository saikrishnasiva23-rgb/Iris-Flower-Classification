"""Reference information and local photographs of the three Iris species.

The photographs are stored in static/flowers/ (see ATTRIBUTION.md there) and
embedded into the page as data URIs, so they work offline and do not depend
on the folder the app is started from.
"""

import base64
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from utils.config import PROJECT_ROOT

FLOWERS_DIR = PROJECT_ROOT / "static" / "flowers"


@dataclass(frozen=True)
class FlowerInfo:
    species: str           # label used by the model, e.g. "Iris-setosa"
    display_name: str      # "Iris Setosa"
    scientific_name: str   # "Iris setosa"
    common_name: str
    description: str
    image_file: str
    photographer: str
    licence: str
    licence_url: str
    source_url: str

    @property
    def image_path(self) -> Path:
        return FLOWERS_DIR / self.image_file

    @property
    def credit(self) -> str:
        return f"Photo: {self.photographer}, {self.licence}"


FLOWERS = {
    "Iris-setosa": FlowerInfo(
        species="Iris-setosa",
        display_name="Iris Setosa",
        scientific_name="Iris setosa",
        common_name="Bristle-pointed iris",
        description="The easiest species to recognise: very short, narrow petals "
                    "and comparatively wide sepals.",
        image_file="iris-setosa.jpg",
        photographer="Radomil",
        licence="CC BY-SA 3.0",
        licence_url="https://creativecommons.org/licenses/by-sa/3.0/",
        source_url="https://commons.wikimedia.org/wiki/File:Kosaciec_szczecinkowaty_Iris_setosa.jpg",
    ),
    "Iris-versicolor": FlowerInfo(
        species="Iris-versicolor",
        display_name="Iris Versicolor",
        scientific_name="Iris versicolor",
        common_name="Northern blue flag",
        description="Medium-sized petals and sepals. It sits between the other two "
                    "species and overlaps slightly with Iris virginica.",
        image_file="iris-versicolor.jpg",
        photographer="Danielle Langlois",
        licence="CC BY-SA 3.0",
        licence_url="https://creativecommons.org/licenses/by-sa/3.0/",
        source_url="https://commons.wikimedia.org/wiki/File:Iris_versicolor_3.jpg",
    ),
    "Iris-virginica": FlowerInfo(
        species="Iris-virginica",
        display_name="Iris Virginica",
        scientific_name="Iris virginica",
        common_name="Virginia iris",
        description="The largest flowers of the three, with long, broad petals and "
                    "long sepals.",
        image_file="iris-virginica.jpg",
        photographer="Frank Mayfield",
        licence="CC BY-SA 2.0",
        licence_url="https://creativecommons.org/licenses/by-sa/2.0/",
        source_url="https://commons.wikimedia.org/wiki/File:Iris_virginica.jpg",
    ),
}


@lru_cache(maxsize=None)
def image_data_uri(species: str) -> str | None:
    """The species' photograph as a data URI, or None if the file is missing."""
    info = FLOWERS.get(species)
    if info is None or not info.image_path.is_file():
        return None
    encoded = base64.b64encode(info.image_path.read_bytes()).decode("ascii")
    return f"data:image/jpeg;base64,{encoded}"
