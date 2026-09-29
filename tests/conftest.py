from pathlib import Path

import pytest

from light_travel.catalog import PlaceCatalog


@pytest.fixture
def place_catalog() -> PlaceCatalog:
    data_path = Path(__file__).resolve().parents[1] / "data" / "chengdu_places.json"
    return PlaceCatalog.from_json(data_path)
