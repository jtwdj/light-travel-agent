"""Small SQLite backed preference and itinerary version store."""

import sqlite3
from datetime import UTC, datetime
from pathlib import Path

from light_travel.models import Itinerary, TravelRequest


class MemoryStore:
    """Persist structured travel preferences and immutable itinerary versions."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = Path(db_path)
        if self.db_path != Path(":memory:"):
            self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._initialize()

    def _connect(self) -> sqlite3.Connection:
        return sqlite3.connect(self.db_path)

    def _initialize(self) -> None:
        with self._connect() as connection:
            connection.executescript(
                """
                CREATE TABLE IF NOT EXISTS profiles (
                    profile_id TEXT PRIMARY KEY,
                    request_json TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS itineraries (
                    version_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    profile_id TEXT NOT NULL,
                    itinerary_json TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );
                """
            )

    def load_preferences(self, profile_id: str) -> TravelRequest | None:
        with self._connect() as connection:
            row = connection.execute(
                "SELECT request_json FROM profiles WHERE profile_id = ?",
                (profile_id,),
            ).fetchone()
        return TravelRequest.model_validate_json(row[0]) if row else None

    def save_preferences(self, profile_id: str, request: TravelRequest) -> None:
        request_json = request.model_dump_json()
        with self._connect() as connection:
            connection.execute(
                """
                INSERT INTO profiles(profile_id, request_json)
                VALUES (?, ?)
                ON CONFLICT(profile_id) DO UPDATE SET request_json = excluded.request_json
                """,
                (profile_id, request_json),
            )

    def save_itinerary(self, profile_id: str, itinerary: Itinerary) -> int:
        itinerary_json = itinerary.model_dump_json()
        created_at = datetime.now(UTC).isoformat()
        with self._connect() as connection:
            cursor = connection.execute(
                """
                INSERT INTO itineraries(profile_id, itinerary_json, created_at)
                VALUES (?, ?, ?)
                """,
                (profile_id, itinerary_json, created_at),
            )
            return int(cursor.lastrowid)

    def load_itinerary(self, version_id: int) -> Itinerary:
        with self._connect() as connection:
            row = connection.execute(
                "SELECT itinerary_json FROM itineraries WHERE version_id = ?",
                (version_id,),
            ).fetchone()
        if row is None:
            raise KeyError(f"Unknown itinerary version: {version_id}")
        return Itinerary.model_validate_json(row[0])
