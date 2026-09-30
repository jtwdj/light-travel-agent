import json
from pathlib import Path

from light_travel.models import Place

INTENSITY_ORDER = {"low": 0, "medium": 1, "high": 2}


class PlaceCatalog:
    def __init__(self, places: list[Place]):
        if len({place.id for place in places}) != len(places):
            raise ValueError("duplicate place id")
        self._places = list(places)
        self._by_id = {place.id: place for place in places}

    @classmethod
    def from_json(cls, path: Path) -> "PlaceCatalog":
        payload = json.loads(path.read_text(encoding="utf-8"))
        return cls([Place.model_validate(item) for item in payload])

    @classmethod
    def from_destination_json(cls, path: Path) -> "PlaceCatalog":
        payload = json.loads(path.read_text(encoding="utf-8"))
        places = []
        for destination, records in payload.items():
            for record in records:
                item = {"destination": destination, **record}
                places.append(Place.model_validate(item))
        return cls(places)

    def all(self) -> list[Place]:
        return list(self._places)

    def for_destination(self, destination: str) -> "PlaceCatalog":
        return type(self)([place for place in self._places if place.destination == destination])

    def get(self, place_id: str) -> Place:
        return self._by_id[place_id]

    def search(
        self,
        tags: set[str],
        indoor: bool | None,
        max_intensity: str,
        excluded_ids: set[str],
    ) -> list[Place]:
        return [
            place
            for place in self._places
            if place.id not in excluded_ids
            and (indoor is None or place.indoor is indoor)
            and INTENSITY_ORDER[place.intensity] <= INTENSITY_ORDER[max_intensity]
            and (not tags or tags.intersection(place.tags))
        ]
