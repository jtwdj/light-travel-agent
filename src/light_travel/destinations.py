"""Supported destination metadata and user-facing city normalization."""

import json
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

DESTINATION_DATA_PATH = Path(__file__).resolve().parents[2] / "data" / "destinations.json"


@dataclass(frozen=True)
class DestinationProfile:
    name: str
    latitude: float
    longitude: float


@lru_cache(maxsize=1)
def _profiles() -> dict[str, DestinationProfile]:
    payload = json.loads(DESTINATION_DATA_PATH.read_text(encoding="utf-8"))
    return {
        name: DestinationProfile(
            name=name,
            latitude=float(values["latitude"]),
            longitude=float(values["longitude"]),
        )
        for name, values in payload.items()
    }


SUPPORTED_DESTINATIONS: tuple[str, ...] = tuple(_profiles())


def canonical_destination(value: str | None) -> str | None:
    if not value:
        return None
    normalized = value.strip().casefold()
    aliases = {
        "beijing": "北京",
        "shanghai": "上海",
        "guangzhou": "广州",
        "shenzhen": "深圳",
        "chengdu": "成都",
        "chongqing": "重庆",
        "xian": "西安",
        "xi'an": "西安",
        "hangzhou": "杭州",
        "nanjing": "南京",
        "xiamen": "厦门",
        "kunming": "昆明",
        "sanya": "三亚",
    }
    if normalized in aliases:
        return aliases[normalized]
    profiles = _profiles()
    for name in profiles:
        if normalized in {name.casefold(), f"{name}市".casefold()}:
            return name
    return None


def destination_profile(value: str) -> DestinationProfile:
    canonical = canonical_destination(value)
    if canonical is None:
        raise KeyError(value)
    return _profiles()[canonical]
