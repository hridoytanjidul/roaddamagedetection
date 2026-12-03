"""
Distance on the Earth's surface, and merging detections that are the same damage.

The same pothole is often detected more than once: in several photos, on two drives
down the same road, or in a live session and a video. On the map these pile up as
separate dots. `merge_nearby` groups detections of the SAME class whose positions are
within `radius_m` metres of each other into one damage site.

Choosing the radius: phone GPS is typically accurate to about 3–15 m outdoors, so two
sightings of one pothole can be several metres apart. 10 m is a reasonable default;
too large a radius merges genuinely different potholes on the same stretch of road.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

EARTH_RADIUS_M = 6_371_008.8      # mean Earth radius (IUGG)


def haversine_m(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Great-circle distance in metres between two latitude/longitude points."""
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp, dl = p2 - p1, math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * EARTH_RADIUS_M * math.asin(min(1.0, math.sqrt(a)))


@dataclass
class Site:
    class_code: str
    lat: float
    lon: float
    members: list = field(default_factory=list)       # the merged items, highest confidence first

    def add(self, item, lat: float, lon: float) -> None:
        n = len(self.members)
        self.lat = (self.lat * n + lat) / (n + 1)       # running mean = centre of the site
        self.lon = (self.lon * n + lon) / (n + 1)
        self.members.append(item)


def merge_nearby(items, radius_m: float = 10.0, key=lambda d: (d.class_code, d.lat, d.lon, d.confidence)) -> list[Site]:
    """Greedy grouping: strongest detections first; each joins the nearest existing site of
    the same class within radius_m of the site's centre, otherwise starts a new site."""
    rows = sorted(items, key=lambda d: -key(d)[3])
    sites: list[Site] = []
    by_class: dict[str, list[Site]] = {}
    for d in rows:
        code, lat, lon, _ = key(d)
        if lat is None or lon is None:
            continue
        best, best_dist = None, radius_m
        for s in by_class.get(code, []):
            dist = haversine_m(lat, lon, s.lat, s.lon)
            if dist <= best_dist:
                best, best_dist = s, dist
        if best is None:
            best = Site(code, lat, lon)
            sites.append(best)
            by_class.setdefault(code, []).append(best)
            best.members.append(d)
        else:
            best.add(d, lat, lon)
    return sites
