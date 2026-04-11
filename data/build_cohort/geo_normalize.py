"""Normalize Census GEOIDs for joins (block group, tract)."""

from __future__ import annotations


def digits_only(s: str | None) -> str:
    if s is None:
        return ""
    return "".join(ch for ch in str(s).strip() if ch.isdigit())


def normalize_block_group_geoid12(raw: str | None) -> str | None:
    """
    Patient `CensusBlockGroupFipsCode` → 12-digit block-group GEOID used by tigercensuscodes.
    Full 15-digit census block codes use the first 12 digits (block group prefix).
    """
    d = digits_only(raw)
    if not d:
        return None
    if len(d) >= 15:
        d = d[:12]
    elif len(d) > 12:
        d = d[:12]
    elif len(d) < 12:
        d = d.zfill(12)
    return d if len(d) == 12 else None


def block_group_to_tract_geoid11(geoid12: str | None) -> str | None:
    if geoid12 is None or len(geoid12) != 12:
        return None
    return geoid12[:11]


def normalize_tract_geoid11(raw: str | None) -> str | None:
    """Departments `CensusTract` → 11-digit tract GEOID (state+county+tract)."""
    d = digits_only(raw)
    if not d:
        return None
    if len(d) > 11:
        d = d[:11]
    elif len(d) < 11:
        d = d.zfill(11)
    return d if len(d) == 11 else None


def county_fips5_from_tract11(tract11: str | None) -> str | None:
    if tract11 is None or len(tract11) != 11:
        return None
    return tract11[:5]


def county_fips5_from_bg12(geoid12: str | None) -> str | None:
    if geoid12 is None or len(geoid12) != 12:
        return None
    return geoid12[:5]
