from light_travel.destinations import (
    SUPPORTED_DESTINATIONS,
    canonical_destination,
    destination_profile,
)


def test_supported_destinations_have_profiles_and_places(destination_catalog):
    assert len(SUPPORTED_DESTINATIONS) == 12
    for city in SUPPORTED_DESTINATIONS:
        assert destination_profile(city).name == city
        assert len(destination_catalog.for_destination(city).all()) >= 5


def test_destination_aliases_are_canonicalized():
    assert canonical_destination("北京市") == "北京"
    assert canonical_destination("不存在的城市") is None


def test_old_chengdu_places_keep_default_destination(place_catalog):
    assert all(place.destination == "成都" for place in place_catalog.all())
