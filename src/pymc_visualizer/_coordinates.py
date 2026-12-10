"""Keep coordinate identity separate from presentation in the report."""

import re
from collections import Counter, defaultdict
from datetime import UTC, date, datetime, timedelta
from decimal import Decimal
from fractions import Fraction
from itertools import pairwise
from numbers import Integral

import numpy as np

_ATTOSECONDS = 10**18
_DURATION_UNITS = {
    "W": 7 * 86400 * _ATTOSECONDS,
    "D": 86400 * _ATTOSECONDS,
    "h": 3600 * _ATTOSECONDS,
    "m": 60 * _ATTOSECONDS,
    "s": _ATTOSECONDS,
    "ms": 10**15,
    "us": 10**12,
    "ns": 10**9,
    "ps": 10**6,
    "fs": 10**3,
    "as": 1,
}
_EPOCH = datetime(1970, 1, 1)
_ISO_DATE = re.compile(
    r"(\d{4}-\d{2}-\d{2})(?:[T ](\d{2}:\d{2})(?::(\d{2})(?:\.(\d{1,18}))?)?"
    r"(Z|[+-]\d{2}:?\d{2})?)?"
)


def _date_key(value):
    if isinstance(value, np.datetime64):
        return None if np.isnat(value) else "date:" + np.datetime_as_string(value, unit="auto")
    # pandas NaT has no valid calendar date.
    if value != value:
        return None
    aware = isinstance(value, datetime) and value.utcoffset() is not None
    if aware:
        value = value.astimezone(UTC).replace(tzinfo=None)
    # Normalize the time separately from the fraction to keep nanoseconds
    # without narrowing the date range to datetime64[ns].
    whole, _, fraction = value.isoformat().partition(".")
    fraction = fraction.rstrip("0")
    stamp = np.datetime_as_string(np.datetime64(whole), unit="auto")
    if fraction:
        stamp = whole + "." + fraction.ljust((len(fraction) + 2) // 3 * 3, "0")
    return ("utc:" if aware else "date:") + stamp


def _duration_key(value):
    if isinstance(value, np.timedelta64):
        if np.isnat(value):
            return None
        unit, step = np.datetime_data(value.dtype)
        amount = int(value.astype(np.int64)) * step
        if unit == "generic":
            return f"duration:generic:{amount}"
        if unit in {"M", "Y"}:
            return f"months:{amount * (12 if unit == 'Y' else 1)}"
        count = amount * _DURATION_UNITS[unit]
    else:
        count = (value.days * 86400 + value.seconds) * _ATTOSECONDS
        count += value.microseconds * 10**12 + getattr(value, "nanoseconds", 0) * 10**9
    return f"duration:{count}"


def coordinate_identity(value):
    """Return a hashable coordinate key, or None when identity is unavailable."""
    if isinstance(value, str):
        return "label:" + value
    if isinstance(value, (np.datetime64, date)):
        return _date_key(value)
    if isinstance(value, (np.timedelta64, timedelta)):
        return _duration_key(value)
    if isinstance(value, (bool, np.bool_)):
        return "bool:true" if value else "bool:false"
    if isinstance(value, Integral):
        return f"number:{int(value)}/1"
    if isinstance(value, (float, np.floating, Decimal, Fraction)):
        try:
            numerator, denominator = value.as_integer_ratio()
        except OverflowError:
            return "number:-inf" if value < 0 else "number:inf"
        except ValueError:
            return None
        return f"number:{numerator}/{denominator}"
    if isinstance(value, bytes):
        return "bytes:" + value.hex()
    if isinstance(value, tuple):
        parts = tuple(map(coordinate_identity, value))
        return (tuple, parts) if None not in parts else None
    # Exact equality for other index values, including Interval and UUID.
    # Keep types separate and leave missing or unhashable values unmatched.
    try:
        if value is not None and bool(value == value):
            hash(value)
            return (type(value), value)
    except (TypeError, ValueError):
        pass
    return None


def axis_coordinates(array, dim, *, allow_positions=True):
    """Read a dimension's typed coordinates, optionally falling back to storage positions."""
    if dim not in array.coords or array.coords[dim].dims != (dim,):
        return range(array.sizes[dim]) if allow_positions else None
    index = array.xindexes.get(dim)
    if index is not None:
        try:
            return index.to_pandas_index()
        except TypeError:
            pass
    return array.coords[dim].values


def describe_coordinates(values, object_keys=None):
    values = list(values)
    labels = list(map(str, values))
    if all(isinstance(value, str) for value in values):
        return {"labels": labels}
    if object_keys is None:
        object_keys = {}
    # Allocate the same opaque key wherever an object label occurs in a report.
    keys = [
        f"object:{object_keys.setdefault(identity, len(object_keys))}"
        if isinstance(identity, tuple)
        else identity
        for identity in map(coordinate_identity, values)
    ]
    if len(set(labels)) != len(labels):
        identities = defaultdict(set)
        for label, key in zip(labels, keys, strict=True):
            identities[label].add(key)
        labels = [
            f"{label} ({type(value).__name__})" if len(identities[label]) > 1 else label
            for label, value in zip(labels, values, strict=True)
        ]
    return {"labels": labels, "keys": keys}


def coordinate_keys(axis):
    return axis["keys"] if "keys" in axis else ["label:" + label for label in axis["labels"]]


def describe_model_coordinates(values, object_keys=None):
    """Keep repeated model labels selectable without identifying a saved row by occurrence."""
    axis = describe_coordinates(values, object_keys)
    keys = coordinate_keys(axis)
    counts = Counter(keys)
    if len(counts) != len(keys):
        axis["keys"] = [key if counts[key] == 1 else None for key in keys]
    return axis


def _time_coordinate(key):
    if not isinstance(key, str):
        return None
    kind, _, text = key.partition(":")
    match = _ISO_DATE.fullmatch(text) if kind in {"label", "date", "utc"} else None
    if not match:
        return None
    day, time, seconds, fraction, offset = match.groups()
    whole = f"{day}T{time}:{seconds or '00'}{offset or ''}" if time else day
    try:
        instant = datetime.fromisoformat(whole)
    except ValueError:
        return None
    origin = _EPOCH.replace(tzinfo=UTC) if offset else _EPOCH
    delta = instant - origin
    ticks = (delta.days * 86400 + delta.seconds) * _ATTOSECONDS
    ticks += int((fraction or "").ljust(18, "0"))
    return ticks, kind == "utc" or offset is not None


def describe_calendar_axis(values):
    """Sort calendar instants at full precision before converting them for Plotly."""
    parsed = [_time_coordinate(coordinate_identity(value)) for value in values]
    if len(parsed) < 2 or None in parsed:
        return None
    order = sorted(range(len(parsed)), key=parsed.__getitem__)
    instants, awareness = zip(*(parsed[index] for index in order), strict=True)
    if len(set(instants)) != len(instants) or len(set(awareness)) != 1:
        return None
    millisecond = _DURATION_UNITS["ms"]
    if all(instant % millisecond == 0 for instant in instants):
        return {
            "x": [instant // millisecond for instant in instants],
            "scale": "date",
            "utc": awareness[0],
            "rows": order,
        }
    # Subtract the origin at full precision before converting to browser numbers.
    elapsed = [(instant - instants[0]) / _ATTOSECONDS for instant in instants]
    if all(first < second for first, second in pairwise(elapsed)):
        return {"x": elapsed, "scale": "elapsed", "rows": order}
    # A long span with tiny gaps can exceed the precision of a linear axis.
    return {"x": list(range(len(instants))), "scale": "order", "rows": order}


def coordinates_match(left, right):
    left = list(map(coordinate_identity, left))
    right = list(map(coordinate_identity, right))
    # Equal canonical sequences cannot prove alignment if a key names multiple rows.
    return left == right and None not in left and len(set(left)) == len(left)


def coordinate_positions(source, target):
    source = list(map(coordinate_identity, source))
    target = list(map(coordinate_identity, target))
    if None in source or None in target or len(set(source)) != len(source):
        return None
    positions = {key: index for index, key in enumerate(source)}
    if any(key not in positions for key in target) or len(set(target)) != len(target):
        return None
    return [positions[key] for key in target]


def model_positions(source, labels=None):
    """Return saved row positions in model order for a complete, unambiguous axis."""
    if labels is not None:
        return coordinate_positions(source, labels) if len(source) == len(labels) else None
    # Without model labels only a complete zero- or one-based permutation identifies rows.
    size = len(source)
    positions = coordinate_positions(source, range(size))
    return positions if positions is not None else coordinate_positions(source, range(1, size + 1))
