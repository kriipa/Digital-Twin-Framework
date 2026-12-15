"""Hourly ERA5 weather for Karnali greenhouse sites, fetched from the Open-Meteo archive API."""

import logging
import time
from dataclasses import dataclass
from pathlib import Path

import pandas as pd
import requests

from greenhouse_twin.paths import RAW_DATA_DIR

log = logging.getLogger(__name__)

ARCHIVE_URL = "https://archive-api.open-meteo.com/v1/archive"
HOURLY_VARIABLES: tuple[str, ...] = (
    "temperature_2m",
    "dew_point_2m",
    "relative_humidity_2m",
    "shortwave_radiation",
    "wind_speed_10m",
    "cloud_cover",
    "surface_pressure",
)
COLUMN_NAMES: dict[str, str] = {
    "temperature_2m": "t_out",
    "dew_point_2m": "dewpoint_out",
    "relative_humidity_2m": "rh_out",
    "shortwave_radiation": "solar",
    "wind_speed_10m": "wind",
    "cloud_cover": "cloud",
    "surface_pressure": "pressure_hpa",
}


@dataclass(frozen=True)
class Site:
    name: str
    latitude: float
    longitude: float
    elevation_m: float
    utc_offset_hours: float


SIMIKOT = Site("simikot", 29.9686, 81.8189, 2950.0, 5.75)
JUMLA = Site("jumla", 29.2742, 82.1838, 2370.0, 5.75)
SITES: dict[str, Site] = {s.name: s for s in (SIMIKOT, JUMLA)}


class WeatherFetchError(RuntimeError):
    pass


def _request_archive(params: dict[str, str], attempts: int = 4) -> dict[str, object]:
    last_error: Exception | None = None
    for attempt in range(1, attempts + 1):
        try:
            response = requests.get(ARCHIVE_URL, params=params, timeout=120)
            if response.status_code == 200:
                payload: dict[str, object] = response.json()
                return payload
            last_error = WeatherFetchError(
                f"Open-Meteo returned status {response.status_code} for params={params}: {response.text[:500]}"
            )
        except requests.RequestException as exc:
            last_error = exc
        log.warning("open-meteo request failed", extra={"attempt": attempt, "params": params, "error": str(last_error)})
        time.sleep(2.0 * attempt)
    assert last_error is not None
    raise last_error


def fetch_era5(site: Site, start: str, end: str, model: str = "era5") -> pd.DataFrame:
    """Download hourly ERA5 weather in local solar-ish time (Nepal standard time, UTC+5:45).

    Open-Meteo lapse-rate corrects temperature to the requested elevation, which matters
    because a 0.25 degree ERA5 cell averages over valleys and ridges thousands of metres apart.
    """
    params = {
        "latitude": str(site.latitude),
        "longitude": str(site.longitude),
        "elevation": str(site.elevation_m),
        "start_date": start,
        "end_date": end,
        "hourly": ",".join(HOURLY_VARIABLES),
        "models": model,
        "wind_speed_unit": "ms",
        "timezone": "Asia/Kathmandu",
    }
    payload = _request_archive(params)
    hourly = payload.get("hourly")
    if not isinstance(hourly, dict):
        raise WeatherFetchError(f"Open-Meteo response has no hourly block for params={params}: {str(payload)[:500]}")
    frame = pd.DataFrame(hourly)
    frame["time"] = pd.to_datetime(frame["time"])
    frame = frame.set_index("time").rename(columns=COLUMN_NAMES)
    empty_columns = [c for c in frame.columns if bool(frame[c].isna().all())]
    if empty_columns:
        raise WeatherFetchError(f"model={model} returned no data for {empty_columns} at site={site.name}")
    frame = frame.astype("float64")
    missing = frame.isna().sum()
    if int(missing.sum()) > 0:
        log.warning("weather has gaps, interpolating", extra={"site": site.name, "missing": missing.to_dict()})
        frame = frame.interpolate(limit_direction="both")
    return frame


def weather_cache_path(site: Site, model: str = "era5") -> Path:
    return RAW_DATA_DIR / f"weather_{site.name}_{model}_2019_2024.parquet"


def load_weather(site: Site, model: str = "era5") -> pd.DataFrame:
    """Hourly weather for 2019-2024, downloaded once and cached as parquet."""
    path = weather_cache_path(site, model)
    if path.exists():
        return pd.read_parquet(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    frame = fetch_era5(site, "2019-01-01", "2024-12-31", model)
    frame.to_parquet(path)
    return frame


def main() -> None:
    logging.basicConfig(level=logging.INFO)
    for site in SITES.values():
        frame = load_weather(site)
        log.info("weather ready", extra={"site": site.name, "rows": len(frame)})


if __name__ == "__main__":
    main()
