"""Weather clients for live Open-Meteo data and explicit demo fallback data."""

import json
from datetime import date
from pathlib import Path

import httpx

from light_travel.destinations import destination_profile
from light_travel.models import WeatherDay

OPEN_METEO_URL = "https://api.open-meteo.com/v1/forecast"
REQUEST_TIMEOUT_SECONDS = 5.0
DEFAULT_FALLBACK_PATH = Path(__file__).resolve().parents[3] / "data" / "fallback_weather.json"


class WeatherUnavailable(RuntimeError):
    """Raised when a live weather lookup cannot return a usable response."""


class OpenMeteoWeatherClient:
    """Retrieve daily forecasts for a supported destination from Open-Meteo."""

    def __init__(self, client: httpx.Client | None = None):
        self._client = client or httpx.Client()

    def lookup(self, city: str, start: date, end: date) -> list[WeatherDay]:
        _validate_date_range(start, end)
        try:
            profile = destination_profile(city)
            response = self._client.get(
                OPEN_METEO_URL,
                params={
                    "latitude": profile.latitude,
                    "longitude": profile.longitude,
                    "daily": (
                        "temperature_2m_max,temperature_2m_min,"
                        "precipitation_probability_max,weather_code"
                    ),
                    "timezone": "Asia/Shanghai",
                    "start_date": start.isoformat(),
                    "end_date": end.isoformat(),
                },
                timeout=REQUEST_TIMEOUT_SECONDS,
            )
            response.raise_for_status()
            return _parse_open_meteo_daily(response.json())
        except (httpx.HTTPError, KeyError, TypeError, ValueError) as exc:
            raise WeatherUnavailable(f"weather lookup unavailable for {city}") from exc


class FallbackWeatherClient:
    """Read the bundled weather scenario after a caller catches WeatherUnavailable."""

    def __init__(self, path: Path = DEFAULT_FALLBACK_PATH):
        self._path = path

    def lookup(self, city: str, start: date, end: date) -> list[WeatherDay]:
        _validate_date_range(start, end)
        payload = json.loads(self._path.read_text(encoding="utf-8"))
        days = [WeatherDay.model_validate(record) for record in payload]
        return [day for day in days if start <= day.date <= end]


def _parse_open_meteo_daily(payload: dict[str, object]) -> list[WeatherDay]:
    daily = payload["daily"]
    if not isinstance(daily, dict):
        raise TypeError("Open-Meteo daily response is invalid")

    columns = (
        daily["time"],
        daily["temperature_2m_max"],
        daily["temperature_2m_min"],
        daily["precipitation_probability_max"],
        daily["weather_code"],
    )
    if not all(isinstance(column, list) for column in columns):
        raise ValueError("Open-Meteo daily response columns are invalid")
    if len({len(column) for column in columns}) != 1:
        raise ValueError("Open-Meteo daily response columns have different lengths")

    return [
        WeatherDay(
            date=day_date,
            max_temperature_c=max_temperature,
            min_temperature_c=min_temperature,
            rain_probability=rain_probability,
            weather_code=weather_code,
            source="open-meteo",
        )
        for day_date, max_temperature, min_temperature, rain_probability, weather_code in zip(
            *columns, strict=True
        )
    ]


def _validate_date_range(start: date, end: date) -> None:
    if end < start:
        raise ValueError("end date must not precede start date")
