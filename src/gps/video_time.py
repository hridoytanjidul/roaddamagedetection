"""
When was a video recorded? Read the creation time stored inside an MP4 / MOV file.

MP4 and QuickTime files keep a 'mvhd' (movie header) box inside the 'moov' box. Its
creation_time field counts seconds since 1904-01-01 00:00 UTC. Phones normally fill it
in; many dashcams write 0 or a clock that was never set. Some Android phones store the
time the recording STOPPED rather than started. For that reason the web form lets the
user type the start time and a clock offset instead.

    mp4_creation_time("drive.mp4")   # datetime in UTC, or None
"""
from __future__ import annotations

import struct
from datetime import datetime, timedelta, timezone
from pathlib import Path

_EPOCH_1904 = datetime(1904, 1, 1, tzinfo=timezone.utc)
_CONTAINERS = {b"moov", b"trak", b"mdia", b"udta"}


def _boxes(f, start: int, end: int):
    pos = start
    while pos + 8 <= end:
        f.seek(pos)
        head = f.read(8)
        if len(head) < 8:
            return
        size, kind = struct.unpack(">I4s", head)
        header = 8
        if size == 1:                                   # 64-bit size follows
            size = struct.unpack(">Q", f.read(8))[0]
            header = 16
        elif size == 0:                                 # box runs to the end of the file
            size = end - pos
        if size < header:
            return
        yield kind, pos + header, pos + size
        pos += size


def _find_mvhd(f, start: int, end: int):
    for kind, body, box_end in _boxes(f, start, end):
        if kind == b"mvhd":
            return body
        if kind in _CONTAINERS:
            found = _find_mvhd(f, body, box_end)
            if found is not None:
                return found
    return None


def mp4_creation_time(path: str | Path) -> datetime | None:
    path = Path(path)
    try:
        with open(path, "rb") as f:
            body = _find_mvhd(f, 0, path.stat().st_size)
            if body is None:
                return None
            f.seek(body)
            version = f.read(1)[0]
            f.read(3)                                   # flags
            secs = struct.unpack(">Q", f.read(8))[0] if version == 1 else struct.unpack(">I", f.read(4))[0]
    except (OSError, struct.error, IndexError):
        return None
    if secs == 0:
        return None
    t = _EPOCH_1904 + timedelta(seconds=secs)
    # reject clocks that were obviously never set (before 2005 or in the future)
    if t.year < 2005 or t > datetime.now(timezone.utc) + timedelta(days=1):
        return None
    return t
