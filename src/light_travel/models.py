from datetime import date, time
from typing import Literal

from pydantic import BaseModel, Field

Pace = Literal["relaxed", "balanced", "intensive"]


class TravelRequest(BaseModel):
    origin: str | None = None
    destination: str = "成都"
    start_date: date | None = None
    days: int | None = Field(default=None, ge=2, le=5)
    travelers: int | None = Field(default=None, ge=1, le=8)
    budget_cny: float | None = Field(default=None, gt=0)
    interests: list[str] = Field(default_factory=list)
    pace: Pace = "balanced"
    companions: list[str] = Field(default_factory=list)
    dietary_preferences: list[str] = Field(default_factory=list)
    must_visit: list[str] = Field(default_factory=list)
    excluded_places: list[str] = Field(default_factory=list)
    locked_place_ids: set[str] = Field(default_factory=set)
    return_time: time | None = None


class Place(BaseModel):
    id: str
    name: str
    district: str
    latitude: float
    longitude: float
    indoor: bool
    tags: list[str]
    open_weekdays: list[int]
    open_time: str
    close_time: str
    cost_cny: float = Field(ge=0)
    duration_minutes: int = Field(gt=0)
    intensity: Literal["low", "medium", "high"]
    source: str
    destination: str = "成都"


class WeatherDay(BaseModel):
    date: date
    max_temperature_c: float
    min_temperature_c: float
    rain_probability: int = Field(ge=0, le=100)
    weather_code: int
    source: str


class RouteEstimate(BaseModel):
    origin_id: str
    destination_id: str
    mode: Literal["transit", "walking"]
    distance_km: float = Field(ge=0)
    duration_minutes: int = Field(ge=0)
    cross_district: bool


class Activity(BaseModel):
    id: str
    place_id: str
    start_time: time
    end_time: time
    cost_cny: float = Field(ge=0)
    route_from_previous: RouteEstimate | None = None
    reason: str
    source: str
    locked: bool = False


class DayPlan(BaseModel):
    day_number: int = Field(ge=1, le=5)
    date: date
    activities: list[Activity]
    intensity_score: int = Field(ge=0, le=10)


class BudgetBreakdown(BaseModel):
    categories: dict[str, float]
    total_cny: float = Field(ge=0)
    remaining_cny: float
    over_budget: bool


class ItineraryDiff(BaseModel):
    added_activity_ids: list[str] = Field(default_factory=list)
    removed_activity_ids: list[str] = Field(default_factory=list)
    moved_activity_ids: list[str] = Field(default_factory=list)
    changed_days: list[int] = Field(default_factory=list)
    budget_delta_cny: float = 0


class Itinerary(BaseModel):
    id: str
    variant: Literal["relaxed", "rich"]
    days: list[DayPlan]
    budget: BudgetBreakdown | None = None
    warnings: list[str] = Field(default_factory=list)
    diff: ItineraryDiff | None = None

    def activity_by_id(self, activity_id: str) -> Activity:
        return next(
            activity
            for day in self.days
            for activity in day.activities
            if activity.id == activity_id
        )


class PlanIssue(BaseModel):
    code: str
    severity: Literal["error", "warning"]
    message: str
    day_number: int | None = None
    place_ids: list[str] = Field(default_factory=list)


class ReplanRequest(BaseModel):
    reason: str
    affected_days: list[int]
    budget_delta_cny: float = 0
    require_indoor: bool = False
    locked_activity_ids: set[str] = Field(default_factory=set)
