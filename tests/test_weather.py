from datetime import date

import httpx
import pytest

from light_travel.models import WeatherDay
from light_travel.tools.weather import (
    FallbackWeatherClient,
    OpenMeteoWeatherClient,
    WeatherUnavailable,
)


def test_weather_client_maps_daily_response(httpx_mock):
    httpx_mock.add_response(
        json={
            "daily": {
                "time": ["2026-10-02"],
                "temperature_2m_max": [25.0],
                "temperature_2m_min": [17.0],
                "precipitation_probability_max": [80],
                "weather_code": [61],
            }
        }
    )

    result = OpenMeteoWeatherClient(client=httpx.Client()).lookup(
        "Chengdu", date(2026, 10, 2), date(2026, 10, 2)
    )

    assert result == [
        WeatherDay(
            date=date(2026, 10, 2),
            max_temperature_c=25.0,
            min_temperature_c=17.0,
            rain_probability=80,
            weather_code=61,
            source="open-meteo",
        )
    ]
    request = httpx_mock.get_request()
    assert request.url.params["latitude"] == "30.5728"
    assert request.url.params["longitude"] == "104.0668"
    assert request.url.params["timezone"] == "Asia/Shanghai"


def test_weather_client_uses_destination_coordinates(httpx_mock):
    httpx_mock.add_response(
        json={
            "daily": {
                "time": ["2026-10-02"],
                "temperature_2m_max": [25.0],
                "temperature_2m_min": [17.0],
                "precipitation_probability_max": [0],
                "weather_code": [0],
            }
        }
    )

    OpenMeteoWeatherClient(client=httpx.Client()).lookup(
        "西安", date(2026, 10, 2), date(2026, 10, 2)
    )

    request = httpx_mock.get_request()
    assert request.url.params["latitude"] == "34.3416"
    assert request.url.params["longitude"] == "108.9398"


@pytest.mark.parametrize("status_code", [400, 500])
def test_weather_client_translates_non_success_responses(status_code, httpx_mock):
    httpx_mock.add_response(status_code=status_code)

    with pytest.raises(WeatherUnavailable):
        OpenMeteoWeatherClient(client=httpx.Client()).lookup(
            "Chengdu", date(2026, 10, 2), date(2026, 10, 2)
        )


def test_weather_client_translates_transport_failures(httpx_mock):
    httpx_mock.add_exception(httpx.ConnectError("offline"))

    with pytest.raises(WeatherUnavailable):
        OpenMeteoWeatherClient(client=httpx.Client()).lookup(
            "Chengdu", date(2026, 10, 2), date(2026, 10, 2)
        )


def test_fallback_client_filters_requested_dates():
    result = FallbackWeatherClient().lookup(
        "Chengdu", date(2026, 10, 2), date(2026, 10, 3)
    )

    assert [day.date for day in result] == [date(2026, 10, 2), date(2026, 10, 3)]
    assert {day.source for day in result} == {"fallback"}
