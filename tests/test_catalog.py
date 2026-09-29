import json

import pytest

from light_travel.catalog import PlaceCatalog
from light_travel.models import Place

REQUIRED_NAMES = {
    "熊猫基地", "成都博物馆", "四川博物院", "武侯祠", "锦里", "杜甫草堂",
    "人民公园", "宽窄巷子", "文殊院", "青羊宫", "金沙遗址博物馆",
    "东郊记忆", "春熙路", "太古里", "望江楼公园", "九眼桥",
    "天府艺术公园", "自然博物馆", "建设路美食街", "奎星楼街",
}
SOURCE = "课程示例数据，开放时间与费用需出行前复核"


def test_catalog_contains_required_complete_unique_places(place_catalog):
    places = place_catalog.all()
    assert len(places) >= 20
    assert len({place.id for place in places}) == len(places)
    assert REQUIRED_NAMES <= {place.name for place in places}
    assert all(isinstance(place, Place) and place.source == SOURCE for place in places)


def test_search_respects_indoor_and_intensity(place_catalog):
    results = place_catalog.search(
        tags={"文化"}, indoor=True, max_intensity="low", excluded_ids=set()
    )
    assert results
    assert all(place.indoor and place.intensity == "low" and "文化" in place.tags for place in results)


def test_search_respects_exclusions_and_unfiltered_options(place_catalog):
    all_places = place_catalog.all()
    excluded_id = all_places[0].id
    results = place_catalog.search(
        tags=set(), indoor=None, max_intensity="high", excluded_ids={excluded_id}
    )
    assert len(results) == len(all_places) - 1
    assert excluded_id not in {place.id for place in results}


def test_get_returns_place_and_unknown_id_raises(place_catalog):
    first = place_catalog.all()[0]
    assert place_catalog.get(first.id) == first
    with pytest.raises(KeyError):
        place_catalog.get("missing-place")


def test_duplicate_ids_are_rejected(place_catalog):
    first = place_catalog.all()[0]
    with pytest.raises(ValueError, match="duplicate place id"):
        PlaceCatalog([first, first])


def test_from_json_rejects_incomplete_record(tmp_path, place_catalog):
    record = place_catalog.all()[0].model_dump()
    del record["name"]
    path = tmp_path / "incomplete.json"
    path.write_text(json.dumps([record]), encoding="utf-8")
    with pytest.raises(ValueError):
        PlaceCatalog.from_json(path)
