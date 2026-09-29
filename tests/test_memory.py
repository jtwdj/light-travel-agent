from light_travel.memory import MemoryStore


def test_preferences_round_trip(tmp_path, complete_request):
    store = MemoryStore(tmp_path / "memory.db")
    store.save_preferences("demo", complete_request)
    assert store.load_preferences("demo") == complete_request


def test_itinerary_versions_round_trip(tmp_path, sample_itinerary):
    store = MemoryStore(tmp_path / "memory.db")
    version_id = store.save_itinerary("demo", sample_itinerary)
    assert version_id > 0
    assert store.load_itinerary(version_id) == sample_itinerary
