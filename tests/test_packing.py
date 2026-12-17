from light_travel.models import WeatherDay
from light_travel.packing import packing_list


def weather(plan, source="open-meteo", low=20, high=26, rain=5):
    return [
        WeatherDay(
            date=d.date,
            min_temperature_c=low,
            max_temperature_c=high,
            rain_probability=rain,
            weather_code=0,
            source=source,
        )
        for d in plan.days
    ]


def test_packing_depends_on_outdoor_stops_and_forecast(sample_itinerary, place_catalog):
    plan = sample_itinerary
    places = {p.id: p for p in place_catalog.all()}

    def keys(forecasts):
        return {item.key for item in packing_list(plan, places, forecasts)}

    assert {"sun", "clothes", "charger", "id"} <= keys(weather(plan))
    assert not {"rain", "water", "coat"} & keys(weather(plan))
    assert {"rain", "water", "coat"} <= keys(weather(plan, low=10, high=33, rain=80))
    for place in places.values():
        place.indoor = True
    assert "sun" not in keys(weather(plan))


def test_no_synthetic_values_used_as_forecast(sample_itinerary):
    for forecasts in ([], weather(sample_itinerary, source="fallback", low=1, high=38, rain=90)):
        items = packing_list(sample_itinerary, {}, forecasts)
        assert not {"coat", "water"} & {i.key for i in items}
        assert "暂无实时预报" in next(i.reason for i in items if i.key == "rain")
        assert len({i.key for i in items}) == len(items)
