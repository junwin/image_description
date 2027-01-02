"""12-hour platform-specific engagement caching regressions."""
from datetime import datetime, timedelta, timezone

from image_description.cli import ratings_cli
from image_description.sidecar import Sidecar


def test_cache_is_fresh_for_just_under_twelve_hours(monkeypatch):
    now = datetime(2027, 1, 1, 18, 0, tzinfo=timezone.utc)
    monkeypatch.setattr(ratings_cli, "_now", lambda: now)
    for age in (timedelta(0), timedelta(hours=11, minutes=59)):
        assert ratings_cli.engagement_is_fresh({
            "scanned_at": (now - age).isoformat(),
            "score": 1,
        })
    for age in (timedelta(hours=12), timedelta(hours=13)):
        assert not ratings_cli.engagement_is_fresh({
            "scanned_at": (now - age).isoformat(), "score": 1,
        })


def test_cache_rejects_missing_malformed_and_future_timestamp(monkeypatch):
    now = datetime(2027, 1, 1, 18, 0, tzinfo=timezone.utc)
    monkeypatch.setattr(ratings_cli, "_now", lambda: now)
    for data in (None, {}, {"scanned_at": "not a date"},
                 {"scanned_at": (now + timedelta(minutes=1)).isoformat()}):
        assert not ratings_cli.engagement_is_fresh(data)


def test_scan_refreshes_only_stale_platform_and_reuses_recent_one(
    tmp_path, monkeypatch
):
    now = datetime(2027, 1, 1, 18, 0, tzinfo=timezone.utc)
    monkeypatch.setattr(ratings_cli, "_now", lambda: now)
    image_sidecar = tmp_path / "photo.json"
    sidecar = Sidecar(image_filename="photo.jpg")
    for platform, age in (("mastodon", timedelta(hours=3)),
                          ("bluesky", timedelta(hours=13))):
        sidecar.add_publish_event(platform, platform + "-123")
        sidecar.publish_history[-1]["engagement"] = {
            "likes": 5, "reposts": 0, "comments": 0, "score": 5,
            "scanned_at": (now - age).isoformat(),
        }
    sidecar.save(str(image_sidecar))
    called = []
    def fake_fetch(platform, post_id):
        called.append((platform, post_id))
        return {"likes": 10, "reposts": 0, "comments": 0,
                "score": 10, "scanned_at": now.isoformat()}, 10
    monkeypatch.setattr(ratings_cli, "_fetch_with_retries", fake_fetch)
    monkeypatch.setattr(ratings_cli.time, "sleep", lambda _: None)
    summary = ratings_cli.scan_sidecar(
        str(image_sidecar), older_post_probability=1.0,
    )
    assert called == [("bluesky", "bluesky-123")]
    assert summary["live_fetches"] == 1
    cached = Sidecar.load(str(image_sidecar)).publish_history
    assert cached[0]["engagement"]["likes"] == 5
    assert cached[1]["engagement"]["likes"] == 10


def test_repeat_scan_within_twelve_hours_makes_no_api_calls(tmp_path, monkeypatch):
    now = datetime(2027, 1, 1, 18, 0, tzinfo=timezone.utc)
    monkeypatch.setattr(ratings_cli, "_now", lambda: now)
    path = tmp_path / "photo.json"
    sidecar = Sidecar()
    sidecar.add_publish_event("mastodon", "post-1")
    sidecar.publish_history[-1]["engagement"] = {
        "likes": 1, "reposts": 0, "comments": 0, "score": 1,
        "scanned_at": (now - timedelta(hours=6)).isoformat(),
    }
    sidecar.save(str(path))
    def fail_fetch(*args):
        raise AssertionError("recent per-platform engagement must not be refetched")
    monkeypatch.setattr(ratings_cli, "_fetch_with_retries", fail_fetch)
    result = ratings_cli.scan_sidecar(str(path))
    assert result["live_fetches"] == 0
    assert result["platforms"][0]["cached"] is True
