# timezone_utils.py
"""
Convert Spotify streaming-history timestamps (UTC) to the listener's local time,
using each play's IP address (IPv4 or IPv6) and connection country.

Lookup order for every row:
  1. IP address -> GeoIP City database (offline .mmdb file)   [most precise]
  2. Country    -> its time zone, if the country has exactly one
  3. Neighbouring plays from the same country (you can't teleport between
     plays, so a failed lookup inherits the nearest known zone)
  4. A default zone chosen by the user (e.g. their home zone), else UTC

Everything runs locally; no IP address is ever sent to a web service.

Dependencies:
    pip install geoip2 pytz
  - geoip2 : reads the GeoLite2-City.mmdb database (which includes each
             location's time zone)
  - pytz   : country -> time zone list (falls back to the OS zone.tab file)

Note: this needs a database with a time-zone field, such as GeoLite2-City. A
database that only has coordinates (e.g. DB-IP "City Lite") would need an extra
coordinates-to-time-zone step, which is not included.
"""
from __future__ import annotations

import gzip
import http.client
import ipaddress
import os
import shutil
import tempfile
import threading
import time
import urllib.error
import urllib.request
import zlib
from functools import lru_cache
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

import numpy as np
import pandas as pd

IP_COLUMN_CANDIDATES = ("ip_addr", "ip_addr_decrypted")  # newer vs. older exports


# ---------------------------------------------------------------------------
# Country -> time zones
# ---------------------------------------------------------------------------
@lru_cache(maxsize=1)
def _country_zone_table() -> dict[str, list[str]]:
    try:
        import pytz
        return {cc.upper(): list(zones) for cc, zones in pytz.country_timezones.items()}
    except ImportError:
        pass

    # Fallback: parse the OS tz database (Linux/macOS).
    table: dict[str, list[str]] = {}
    for path in ("/usr/share/zoneinfo/zone.tab", "/usr/share/zoneinfo/zone1970.tab"):
        if not os.path.exists(path):
            continue
        with open(path, encoding="utf-8") as fh:
            for line in fh:
                if line.startswith("#") or not line.strip():
                    continue
                parts = line.rstrip("\n").split("\t")
                if len(parts) >= 3:
                    for cc in parts[0].split(","):
                        table.setdefault(cc.upper(), [])
                        if parts[2] not in table[cc.upper()]:
                            table[cc.upper()].append(parts[2])
        if table:
            break
    return table


def zones_for_country(country_code: str | None) -> list[str]:
    if not isinstance(country_code, str):
        return []
    return _country_zone_table().get(country_code.strip().upper(), [])


# ---------------------------------------------------------------------------
# Getting the GeoIP database onto disk (for hosts like Streamlit Community Cloud,
# where there is no local copy and the disk is wiped when the app restarts)
# ---------------------------------------------------------------------------
GEOIP_DOWNLOAD_URL = "https://cdn.jsdelivr.net/npm/geolite2-city/GeoLite2-City.mmdb.gz"
_MMDB_MARKER = b"\xab\xcd\xefMaxMind.com"   # every .mmdb file has this before its metadata
_FAILURE_COOLDOWN_SECONDS = 300
_last_failure: dict[str, float] = {}         # url -> time of last failed download
_download_lock = threading.Lock()            # app sessions run as threads in one process


def _candidate_paths(path: str) -> list[str]:
    """The requested path first, then the OS temp dir (always writable)."""
    return [path, os.path.join(tempfile.gettempdir(), os.path.basename(path))]


def find_geoip_db(path: str | None) -> str | None:
    """Return the path of an existing database file, or None."""
    if not path:
        return None
    return next((p for p in _candidate_paths(path) if os.path.isfile(p)), None)


def download_geoip_db(path: str, url: str = GEOIP_DOWNLOAD_URL, timeout: int = 120) -> str | None:
    """
    Download and unpack the gzipped database, streaming (never holds it all in
    memory). Writes to a temporary file first, validates it, then renames it, so
    a failed or partial download never leaves a broken file behind. After a
    failure it won't retry for a few minutes, so reruns don't hang the app.
    Returns the saved path, or None if it couldn't be downloaded.
    """
    with _download_lock:   # simultaneous visitors on a cold start: first downloads, the rest reuse it
        existing = find_geoip_db(path)
        if existing:
            return existing

        last = _last_failure.get(url)
        if last is not None and time.monotonic() - last < _FAILURE_COOLDOWN_SECONDS:
            return None

        for target in _candidate_paths(path):
            tmp = target + ".part"
            try:
                with urllib.request.urlopen(url, timeout=timeout) as resp, \
                        gzip.GzipFile(fileobj=resp) as unzipped, open(tmp, "wb") as out:
                    shutil.copyfileobj(unzipped, out)

                with open(tmp, "rb") as fh:       # sanity check: is it really an .mmdb?
                    fh.seek(0, os.SEEK_END)
                    fh.seek(max(0, fh.tell() - 131072))
                    if _MMDB_MARKER not in fh.read():
                        raise ValueError("downloaded file is not a MaxMind database")

                os.replace(tmp, target)
                _last_failure.pop(url, None)
                return target
            except (OSError, EOFError, ValueError, zlib.error, http.client.HTTPException):
                # network, gzip, disk and validation errors
                try:
                    os.remove(tmp)
                except OSError:
                    pass

        _last_failure[url] = time.monotonic()
        return None


def ensure_geoip_db(path: str | None, url: str = GEOIP_DOWNLOAD_URL) -> str | None:
    """Existing file if there is one, otherwise download it. None if both fail."""
    return find_geoip_db(path) or (download_geoip_db(path, url) if path else None)


# ---------------------------------------------------------------------------
# IP -> time zone
# ---------------------------------------------------------------------------
def open_geoip_reader(mmdb_path: str | None):
    """Return a geoip2 Reader, or None if the file/library isn't available."""
    if not mmdb_path or not os.path.exists(mmdb_path):
        return None
    try:
        import geoip2.database
        return geoip2.database.Reader(mmdb_path)
    except ImportError:
        return None


def _valid_public_ip(raw) -> str | None:
    """Normalise an IPv4/IPv6 string; reject junk and non-routable addresses."""
    if not isinstance(raw, str):
        return None
    try:
        ip = ipaddress.ip_address(raw.strip())
    except ValueError:
        return None
    if ip.is_private or ip.is_loopback or ip.is_link_local or ip.is_multicast or ip.is_reserved:
        return None
    return str(ip)  # canonical form (compresses IPv6, so equal addresses dedupe)


def _lookup_ip_zone(reader, ip: str) -> str | None:
    try:
        rec = reader.city(ip)
    except Exception:  # AddressNotFoundError, corrupt DB, etc.
        return None
    return _validate_zone(getattr(rec.location, "time_zone", None))


def _validate_zone(name: str | None) -> str | None:
    if not name:
        return None
    try:
        ZoneInfo(name)
        return name
    except (ZoneInfoNotFoundError, ValueError):
        return None


# ---------------------------------------------------------------------------
# Main entry points
# ---------------------------------------------------------------------------
def resolve_row_timezones(
    df: pd.DataFrame,
    reader=None,
    default_tz: str = "UTC",
    return_source: bool = False,
):
    """
    Return a Series (same index as df) of IANA zone names, one per row.
    `df` needs 'ts' (any order) and ideally 'conn_country' and an IP column.
    With return_source=True, returns (zones, sources) where sources says which
    step decided each row ("IP address", "country (single zone)", ...).
    """
    default_tz = _validate_zone(default_tz) or "UTC"
    zone = pd.Series(np.nan, index=df.index, dtype="object")
    source = pd.Series(None, index=df.index, dtype="object")

    # 1) IP lookup, done once per *unique* address (IPs repeat heavily).
    ip_col = next((c for c in IP_COLUMN_CANDIDATES if c in df.columns), None)
    if ip_col is not None and reader is not None:
        clean_ips = df[ip_col].map(_valid_public_ip)
        ip_to_zone = {
            ip: _lookup_ip_zone(reader, ip) for ip in clean_ips.dropna().unique()
        }
        zone = clean_ips.map(ip_to_zone)
        source[zone.notna()] = "IP address"

    # 2) Country with a single time zone.
    if "conn_country" in df.columns:
        country_zone = df["conn_country"].map(
            lambda cc: (z := zones_for_country(cc)) and len(z) == 1 and z[0] or None
        )
        newly = zone.isna() & country_zone.notna()
        zone = zone.fillna(country_zone)
        source[newly] = "country (only one time zone)"

    # 3) Inherit from the nearest known play in the same country (time order).
    if "conn_country" in df.columns and zone.isna().any() and zone.notna().any():
        order = df["ts"].sort_values(kind="stable").index
        by_time = zone.loc[order]
        country = df["conn_country"].loc[order].fillna("??")
        filled = by_time.groupby(country, sort=False).transform(lambda s: s.ffill().bfill())
        filled = filled.reindex(df.index)
        newly = zone.isna() & filled.notna()
        zone = zone.fillna(filled)
        source[newly] = "nearest play in same country"

    # 4) Last resort.
    source[zone.isna()] = "fallback zone"
    zone = zone.fillna(default_tz)
    return (zone, source) if return_source else zone


def to_local_naive(ts_utc: pd.Series, zones: pd.Series) -> pd.Series:
    """
    Convert tz-aware UTC timestamps to naive local wall-clock time, using a
    (possibly different) zone per row. DST is handled by the zone database.
    """
    out = pd.Series(pd.NaT, index=ts_utc.index, dtype="datetime64[ns]")
    for tz_name, idx in zones.groupby(zones).groups.items():
        local = ts_utc.loc[idx].dt.tz_convert(tz_name).dt.tz_localize(None)
        out.loc[idx] = local.astype("datetime64[ns]")
    return out


def localize_streaming_df(
    df: pd.DataFrame,
    mode: str = "auto",           # "utc" | "auto" | "fixed"
    reader=None,
    default_tz: str = "UTC",
) -> pd.DataFrame:
    """
    Replace df['ts'] (tz-aware UTC) with naive local time and add 'tz_name'.
    Does NOT keep IP addresses in the returned frame.
    """
    df = df.copy()
    ts_utc = pd.to_datetime(df["ts"], utc=True)
    df["ts_utc"] = ts_utc.dt.tz_localize(None)

    if mode == "utc":
        zones = pd.Series("UTC", index=df.index)
        sources = pd.Series("UTC mode (no conversion)", index=df.index)
    elif mode == "fixed":
        zones = pd.Series(_validate_zone(default_tz) or "UTC", index=df.index)
        sources = pd.Series("fixed zone chosen by you", index=df.index)
    else:
        tmp = df.assign(ts=ts_utc)
        zones, sources = resolve_row_timezones(
            tmp, reader=reader, default_tz=default_tz, return_source=True
        )

    df["tz_name"] = zones
    df["tz_source"] = sources
    df["ts"] = to_local_naive(ts_utc, zones)

    # Drop raw IPs now that we no longer need them.
    return df.drop(columns=[c for c in IP_COLUMN_CANDIDATES if c in df.columns])
