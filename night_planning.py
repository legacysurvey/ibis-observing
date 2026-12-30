"""Night bounds, sky geometry, design LSTs and tile scheduling for IBIS on the Blanco.

The method is that of dstrategy_ibis.pro in the "observing" repository; see
docs/night-planning.md. Angles are in degrees and times are UTC Julian dates.
Sun, Moon and planet positions come from Astropy's built-in ephemeris, and UT1 is
taken equal to UTC (they differ by less than 1 second), so nothing is downloaded.
Requires numpy and astropy.
"""

import datetime
import re

import erfa
import numpy as np
from astropy.coordinates import get_body, get_sun
from astropy.table import Table
from astropy.time import Time

LATITUDE, LONGITUDE = -30.169661, -70.806525   # Blanco telescope (east longitude), as in obsbot
EARTH_RADIUS_KM = 6378.14
UTC_TO_TDB = 69.184 / 86400                    # days; the same since the leap second of 2017
PLANETS = ('venus', 'mars', 'jupiter', 'saturn', 'uranus')
FIELD_SIZE = (2.1, 1.9)                        # DECam field (RA on the sky, DEC), as in obstatus/footprint.py
DARK_SUN_ALT = -16.0                           # dark time: Sun below this and Moon below the horizon
MOON_DOWN_ALT = -5.0                           # with the Moon lower than this, its distance does not matter


def wrap180(angle):
    """The angle between -180 and +180 degrees."""
    return (np.asarray(angle) + 180.0) % 360.0 - 180.0


def unit_vector(ra, dec):
    """Cartesian unit vectors; the last axis has length 3."""
    ra, dec = np.broadcast_arrays(np.radians(ra), np.radians(dec))
    return np.stack([np.cos(dec) * np.cos(ra), np.cos(dec) * np.sin(ra), np.sin(dec)], axis=-1)


def local_sidereal_time(jd):
    """Local mean sidereal time at the Blanco."""
    return (np.degrees(erfa.gmst06(jd, 0.0, jd + UTC_TO_TDB, 0.0)) + LONGITUDE) % 360.0


def ut_datetime(jd):
    """The Julian date as a datetime.datetime."""
    return datetime.datetime(2000, 1, 1, 12) + datetime.timedelta(days=float(jd) - 2451545.0)


def parse_night(name):
    """(date, half) of a night written as YYYY-MM-DD, with A, B, C or D added for part of it."""
    match = re.fullmatch(r'(\d{4}-\d{2}-\d{2})([ABCD]?)', name)
    if not match:
        raise ValueError(f'{name} is not a night; write YYYY-MM-DD, with A, B, C or D added for part of it')
    return datetime.date.fromisoformat(match.group(1)), match.group(2)


class Night:
    """One night, with the Sun and Moon sampled every ``step`` minutes.

    ``name`` is the local calendar date of the evening, YYYY-MM-DD, for the whole
    night while the Sun is at least ``twilight`` degrees below the horizon. A letter
    may follow: A for the first half of the night, B for the second half, C for the
    second half starting an hour early, D for the first half ending an hour late.
    """

    def __init__(self, name, twilight=15.0, step=1.0):
        date, half = parse_night(name)
        self.name = name
        # 20 UT is before sunset at CTIO all year, so the next 24 hours hold one whole night.
        first = date.toordinal() + 1721424.5 + 20.0 / 24.0
        self.jd = first + np.arange(0.0, 1440.0 + step, step) / 1440.0
        # Rotation from J2000 to the mean equator and equinox of date, which the sidereal time refers to
        self.precession = erfa.pmat06(first + 0.5, 0.0)

        time = Time(self.jd + UTC_TO_TDB, format='jd', scale='tdb')
        zenith = self.zenith(self.jd)
        sun = get_sun(time)
        sun = self.of_date(sun.ra.deg, sun.dec.deg)
        self.sun_alt = np.degrees(np.arcsin(np.sum(sun * zenith, axis=1)))
        moon = get_body('moon', time)
        # Seen from the telescope instead of the center of the Earth (up to 1 degree different)
        moon = (self.of_date(moon.ra.deg, moon.dec.deg) * moon.distance.to_value('km')[:, None]
                - EARTH_RADIUS_KM * zenith)
        self.moon_vector = moon / np.linalg.norm(moon, axis=1)[:, None]
        self.moon_alt = np.degrees(np.arcsin(np.sum(self.moon_vector * zenith, axis=1)))

        dark = np.flatnonzero(self.sun_alt < -twilight)
        if not len(dark):
            raise ValueError(f'The Sun does not get {twilight:g} degrees below the horizon on {date}')
        i, j = dark[0], dark[-1]
        evening = np.interp(twilight, -self.sun_alt[i - 1:i + 1], self.jd[i - 1:i + 1])
        morning = np.interp(-twilight, self.sun_alt[j:j + 2], self.jd[j:j + 2])
        middle, hour = (evening + morning) / 2.0, 1.0 / 24.0
        self.start = {'B': middle, 'C': middle - hour}.get(half, evening)
        self.end = {'A': middle, 'D': middle + hour}.get(half, morning)
        self.middle = (self.start + self.end) / 2.0
        k = np.searchsorted(self.jd, self.middle)
        self.moon_illumination = float((1.0 - sun[k] @ self.moon_vector[k]) / 2.0)

    def of_date(self, ra, dec):
        """Unit vectors in the frame of date for J2000 coordinates."""
        return unit_vector(ra, dec) @ self.precession.T

    def zenith(self, jd):
        return unit_vector(local_sidereal_time(jd), LATITUDE)

    def moon(self, jd):
        """(unit vector toward the Moon in the frame of date, altitude of the Moon)"""
        vector = np.array([np.interp(jd, self.jd, self.moon_vector[:, i]) for i in range(3)])
        vector /= np.linalg.norm(vector)
        return vector, float(np.degrees(np.arcsin(vector @ self.zenith(jd))))

    def planets(self):
        """{planet: (RA, DEC)}, J2000, in the middle of the night."""
        time = Time(self.middle + UTC_TO_TDB, format='jd', scale='tdb')
        bodies = {name: get_body(name, time) for name in PLANETS}
        return {name: (float(body.ra.deg), float(body.dec.deg)) for name, body in bodies.items()}

    def dark_lst(self):
        """LST at each sample of the night in dark time."""
        dark = ((self.jd >= self.start) & (self.jd <= self.end)
                & (self.sun_alt < DARK_SUN_ALT) & (self.moon_alt < 0.0))
        return local_sidereal_time(self.jd[dark])


def pseudo_airmass(cosz):
    """sec(z) up to airmass 2.5, then a steep penalty that keeps growing below the horizon."""
    cosz = np.asarray(cosz, dtype=float)
    return np.where(cosz > 0.4, 1.0 / np.maximum(cosz, 0.4), 14.0 - 20.0 * cosz)


def design_lst(ra, dec, lst_supply, trades=1000, seed=1234):
    """Give every tile an LST to aim for, so that together the tiles use up the dark time still to come.

    ``lst_supply`` has the LSTs of that dark time at regular intervals. They are cut
    into as many equal slots as there are tiles, and each tile gets one slot. The tiles
    start in RA order, at the rotation with the lowest total airmass. Then pairs of
    tiles trade slots wherever that lowers the total airmass.
    """
    ra, dec, lst_supply = (np.asarray(values, dtype=float) for values in (ra, dec, lst_supply))
    n = len(ra)
    if not len(lst_supply):
        raise ValueError('The nights still to come have no dark time')
    slot = np.sort(lst_supply)[((np.arange(n) + 0.5) * len(lst_supply) / n).astype(int)]
    a = np.sin(np.radians(dec)) * np.sin(np.radians(LATITUDE))
    b = np.cos(np.radians(dec)) * np.cos(np.radians(LATITUDE))

    def airmass(tile, lst):
        return pseudo_airmass(a[tile] + b[tile] * np.cos(np.radians(lst - ra[tile])))

    in_order = np.argsort(ra, kind='stable')
    rotations = range(0, n, max(1, n // 360))
    tile = np.roll(in_order, min(rotations, key=lambda shift: airmass(np.roll(in_order, shift), slot).sum()))
    current = airmass(tile, slot)
    rng = np.random.RandomState(seed)
    for _ in range(trades if n > 1 else 0):
        # Offer trades between many separate pairs at once, all with their slots ``apart`` places apart.
        apart = int(np.exp(rng.uniform(0.0, np.log(n // 2 + 1))))
        first = np.arange(n - apart)
        first = first[(first // apart) % 2 == 0]
        start = rng.randint(n)
        i, j = (first + start) % n, (first + apart + start) % n
        new_i, new_j = airmass(tile[j], slot[i]), airmass(tile[i], slot[j])
        better = new_i + new_j < current[i] + current[j] - 1e-12
        i, j = i[better], j[better]
        tile[i], tile[j] = tile[j], tile[i]
        current[i], current[j] = new_i[better], new_j[better]
    result = np.empty(n)
    result[tile] = slot
    return result


def fields_overlap(ra, dec, ra0, dec0):
    """True where a DECam field centered on (ra, dec) overlaps the one centered on (ra0, dec0)."""
    ra, dec = np.asarray(ra), np.asarray(dec)
    width = FIELD_SIZE[0] / np.cos(np.radians((dec + dec0) / 2.0))
    return (np.abs(dec - dec0) < FIELD_SIZE[1]) & (np.abs(wrap180(ra - ra0)) < width)


def schedule_night(tiles, night, lst_window=10.0, max_airmass=2.1, moon_sep=40.0, overhead=35.0,
                   non_overlapping=False):
    """Choose tiles from the start to the end of the night; return (exposures, gaps).

    ``tiles`` is a table with RA, DEC, FILTER, PRIORITY, LST_DESIGN, DURATION (time
    to allow for the exposure, in seconds) and FIRST_CHOICE (False for tiles that
    may only fill time when no first choice is suitable).

    A tile can be observed if its airmass is at most ``max_airmass`` and it is at
    least ``moon_sep`` from the Moon, if that is up. Of the tiles whose design LST is
    within ``lst_window`` of the LST, the one with the highest PRIORITY is taken, or
    the one at the lowest airmass if several have it. If there is none, any design
    LST will do. If no tile can be observed at all, the time is left as a gap.

    ``exposures`` has, for the start of each exposure, the row in ``tiles`` (INDEX),
    JD, LST_APPROX, HA, AIRMASS and MOON_SEP. ``gaps`` lists (first JD, last JD).
    """
    vectors = night.of_date(tiles['RA'], tiles['DEC'])
    ra_of_date = np.degrees(np.arctan2(vectors[:, 1], vectors[:, 0]))
    ra, dec, band = (np.asarray(tiles[name]) for name in ('RA', 'DEC', 'FILTER'))
    design, priority, duration = (np.asarray(tiles[name], dtype=float)
                                  for name in ('LST_DESIGN', 'PRIORITY', 'DURATION'))
    first_choice = np.asarray(tiles['FIRST_CHOICE'], dtype=bool)
    available = np.ones(len(tiles), dtype=bool)
    rows, gaps, jd = [], [], night.start

    while jd < night.end:
        lst = float(local_sidereal_time(jd))
        cosz = vectors @ night.zenith(jd)
        moon, moon_alt = night.moon(jd)
        moon_distance = np.degrees(np.arccos(np.clip(vectors @ moon, -1.0, 1.0)))
        observable = available & (cosz >= 1.0 / max_airmass)
        if moon_alt > MOON_DOWN_ALT:
            observable &= moon_distance >= moon_sep
        on_time = np.abs(wrap180(design - lst)) <= lst_window
        pick = None
        for group in (on_time & first_choice, on_time & ~first_choice, first_choice, ~first_choice):
            candidates = np.flatnonzero(observable & group)
            if len(candidates):
                pick = candidates[np.lexsort((-cosz[candidates], -priority[candidates]))[0]]
                break
        if pick is None:
            later = min(jd + 1.0 / 1440.0, night.end)      # look again a minute later
            if gaps and gaps[-1][1] == jd:
                gaps[-1] = (gaps[-1][0], later)
            else:
                gaps.append((jd, later))
            jd = later
            continue
        rows.append((pick, jd, lst, float(wrap180(lst - ra_of_date[pick])), 1.0 / cosz[pick], moon_distance[pick]))
        available[pick] = False
        if non_overlapping:
            available &= ~(fields_overlap(ra, dec, ra[pick], dec[pick]) & (band == band[pick]))
        jd += (duration[pick] + overhead) / 86400.0

    exposures = Table(rows=rows or None, names=('INDEX', 'JD', 'LST_APPROX', 'HA', 'AIRMASS', 'MOON_SEP'),
                      dtype=('i8', 'f8', 'f8', 'f8', 'f8', 'f8'))
    return exposures, gaps
