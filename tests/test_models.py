from datetime import date

import pytest
from pydantic import ValidationError

from light_travel.models import Place, TravelRequest


def test_request_rejects_days_outside_supported_range():
    with pytest.raises(ValidationError):
        TravelRequest(destination="成都", start_date=date(2026, 10, 2), days=6)


def test_place_rejects_negative_cost():
    with pytest.raises(ValidationError):
        Place(
            id="bad",
            name="错误地点",
            district="锦江区",
            latitude=30.65,
            longitude=104.06,
            indoor=False,
            tags=["经典"],
            open_weekdays=[1, 2, 3],
            open_time="09:00",
            close_time="17:00",
            cost_cny=-1,
            duration_minutes=120,
            intensity="low",
            source="课程示例数据",
        )
