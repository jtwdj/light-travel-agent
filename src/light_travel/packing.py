"""Packing suggestions derived exclusively from the confirmed itinerary and forecasts."""

from dataclasses import dataclass

from light_travel.models import Itinerary, Place, WeatherDay


@dataclass(frozen=True)
class PackingItem:
    key: str
    title: str
    reason: str


def packing_list(
    plan: Itinerary, places: dict[str, Place], weather: list[WeatherDay]
) -> list[PackingItem]:
    dates = {day.date for day in plan.days}
    forecasts = [w for w in weather if w.date in dates and w.source == "open-meteo"]
    visits = [
        (day.day_number, places[a.place_id])
        for day in plan.days
        for a in day.activities
        if a.place_id in places
    ]
    items = [
        PackingItem("id", "身份证件", "乘车、住宿和实名预约时可能需要"),
        PackingItem("charger", "充电器和数据线", "导航和出示电子票都要用手机"),
        PackingItem(
            "clothes",
            "换洗衣物",
            f"行程共 {len(dates)} 天，按每人 {max(1, len(dates) - 1)} 套换洗衣物准备",
        ),
    ]
    outdoor = next(((n, p) for n, p in visits if not p.indoor), None)
    if outdoor:
        n, place = outdoor
        items.append(PackingItem("sun", "遮阳帽或防晒用品", f"第 {n} 天的{place.name}有户外活动"))
    if visits:
        n, place = max(visits, key=lambda visit: visit[1].duration_minutes)
        if place.duration_minutes >= 120 or any(d.intensity_score >= 6 for d in plan.days):
            items.append(
                PackingItem(
                    "shoes",
                    "舒适的平底鞋",
                    f"第 {n} 天在{place.name}预计停留 {place.duration_minutes} 分钟",
                )
            )
    if forecasts:
        wet = max(forecasts, key=lambda w: w.rain_probability)
        if wet.rain_probability >= 40:
            items.append(
                PackingItem(
                    "rain",
                    "折叠伞",
                    f"{wet.date.month} 月 {wet.date.day} 日降水概率为 {wet.rain_probability}%",
                )
            )
        low = min(w.min_temperature_c for w in forecasts)
        high = max(w.max_temperature_c for w in forecasts)
        if low <= 15:
            items.append(PackingItem("coat", "保暖外套", f"已有预报中最低温约 {low:.0f} ℃"))
        if high >= 30:
            items.append(PackingItem("water", "随身水杯", f"已有预报中最高温约 {high:.0f} ℃"))
    if dates - {w.date for w in forecasts} and not any(i.key == "rain" for i in items):
        items.append(PackingItem("rain", "折叠伞", "部分日期暂无实时预报，可带伞备用"))
    return items
