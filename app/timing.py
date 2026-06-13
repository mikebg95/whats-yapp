"""Human-like delay calculation and natural conversation death logic."""
import random
from datetime import datetime, timedelta

from app.models import ContactProfile

from config import SLEEP_START_HOUR, SLEEP_END_HOUR


# How many minutes to add when the reply would fall in sleeping hours
_SLEEP_BUFFER_MIN = 20


def _is_sleeping(dt: datetime) -> bool:
    h = dt.hour
    if SLEEP_START_HOUR > SLEEP_END_HOUR:  # crosses midnight (e.g. 23–8)
        return h >= SLEEP_START_HOUR or h < SLEEP_END_HOUR
    return SLEEP_START_HOUR <= h < SLEEP_END_HOUR


def _next_morning(dt: datetime) -> datetime:
    """Return the next wake-up time (SLEEP_END_HOUR on the same or next day)."""
    candidate = dt.replace(hour=SLEEP_END_HOUR, minute=0, second=0, microsecond=0)
    if candidate <= dt:
        candidate += timedelta(days=1)
    return candidate


_RELATIONSHIP_MULTIPLIER = {
    "romantic": 0.4,
    "casual_romantic": 0.6,
    "friendship": 1.0,
    "family": 0.8,
    "colleague": 1.3,
    "acquaintance": 1.5,
    "other": 1.2,
}


TEST_MODE = True  # set to False to restore real delays

def calculate_send_time(profile: ContactProfile, now: datetime | None = None) -> datetime:
    """Return the datetime at which the agent should send its reply."""
    now = now or datetime.utcnow()

    if TEST_MODE:
        return now

    base = profile.user_avg_response_delay_min
    multiplier = _RELATIONSHIP_MULTIPLIER.get(profile.relationship_type, 1.0)

    # Jitter ±50 % around the base so timing isn't mechanical
    jitter = random.uniform(0.5, 1.5)
    delay_min = max(2.0, base * multiplier * jitter)

    send_at = now + timedelta(minutes=delay_min)

    # If the computed send time lands in sleeping hours, push to morning
    if _is_sleeping(send_at):
        send_at = _next_morning(send_at) + timedelta(minutes=random.randint(_SLEEP_BUFFER_MIN, 60))

    return send_at


def typing_duration_ms(text: str) -> int:
    """Estimate realistic typing duration in milliseconds for a given text."""
    words = len(text.split())
    # Average human types ~40 wpm; add some randomness
    wpm = random.uniform(30, 55)
    ms = int((words / wpm) * 60 * 1000)
    return max(1500, min(ms, 8000))  # clamp 1.5s – 8s


# ── Natural death engine ─────────────────────────────────────────────────────

def conversation_momentum(weekly_counts: list[int]) -> float:
    """
    Returns a score between 0 and 1 representing conversation health.
    1.0 = active, 0.0 = dead. Uses ratio of recent to earlier message volume.
    """
    if len(weekly_counts) < 2:
        return 1.0
    recent = sum(weekly_counts[len(weekly_counts) // 2 :])
    earlier = sum(weekly_counts[: len(weekly_counts) // 2])
    if earlier == 0:
        return 1.0 if recent > 0 else 0.0
    return min(1.0, recent / earlier)


def should_initiate(momentum: float) -> bool:
    """True if the agent should proactively start a new topic."""
    if momentum < 0.25:
        return False  # conversation naturally dying, don't push it
    # Higher momentum → higher chance of initiating
    return random.random() < (momentum * 0.12)
