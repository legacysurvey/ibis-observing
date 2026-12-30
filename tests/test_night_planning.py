"""Night bounds, positions on the sky, design LSTs and the choice of tiles."""

import itertools
import unittest

import numpy as np
from astropy import units as u
from astropy.table import Table
from astropy.time import Time

from night_planning import (LATITUDE, LONGITUDE, Night, design_lst, fields_overlap, local_sidereal_time,
                            parse_night, pseudo_airmass, schedule_night, wrap180)

HOUR = 1.0 / 24.0


class NightTests(unittest.TestCase):
    def test_start_times_agree_with_the_idl_plans(self):
        # JD of the first exposure in json/2026-12-13-M464.fits and json/2026-12-15B-M490.fits, by dstrategy_ibis.pro
        for name, jd in [('2026-12-13', 2461388.5403009), ('2026-12-15B', 2461390.6935417)]:
            self.assertLess(abs(Night(name).start - jd) * 86400, 5)

    def test_parts_of_the_night(self):
        whole, first, second, early, late = (Night('2026-12-15' + part) for part in ('', 'A', 'B', 'C', 'D'))
        middle = (whole.start + whole.end) / 2
        for night, start, end in [(first, whole.start, middle), (second, middle, whole.end),
                                  (early, middle - HOUR, whole.end), (late, whole.start, middle + HOUR)]:
            self.assertAlmostEqual(night.start, start, places=6)
            self.assertAlmostEqual(night.end, end, places=6)

    def test_sun_is_at_the_twilight_limit_at_both_ends(self):
        for twilight in (12.0, 15.0, 18.0):
            night = Night('2027-06-21', twilight)
            for jd in (night.start, night.end):
                self.assertAlmostEqual(np.interp(jd, night.jd, night.sun_alt), -twilight, places=3)

    def test_bad_names(self):
        for name in ('2026-12-15E', '2026/12/15', '2026-02-30', 'tonight'):
            with self.assertRaises(ValueError):
                parse_night(name)

    def test_sidereal_time_agrees_with_astropy(self):
        jd = 2461390.7
        time = Time(jd, format='jd', scale='utc')
        time.delta_ut1_utc = 0.0
        expected = time.sidereal_time('mean', longitude=LONGITUDE * u.deg).deg
        self.assertAlmostEqual(float(local_sidereal_time(jd)), expected, places=5)

    def test_moon(self):
        # Full Moon 2026-12-24 01:28 UT, new Moon 2027-01-07 20:24 UT
        self.assertGreater(Night('2026-12-23').moon_illumination, 0.995)
        self.assertLess(Night('2027-01-07').moon_illumination, 0.005)
        # With a full Moon there is no dark time; with a new Moon it is most of the night.
        self.assertEqual(len(Night('2026-12-23').dark_lst()), 0)
        self.assertGreater(len(Night('2027-01-07').dark_lst()), 60 * 5)


class DesignTests(unittest.TestCase):
    def total(self, ra, dec, lst):
        ra, dec, lst, latitude = (np.radians(x) for x in (ra, dec, lst, LATITUDE))
        return pseudo_airmass(np.sin(dec) * np.sin(latitude) + np.cos(dec) * np.cos(latitude) * np.cos(lst - ra)).sum()

    def test_uses_every_slot_once(self):
        rng = np.random.RandomState(1)
        ra, dec, supply = rng.uniform(0, 60, 200), rng.uniform(-20, 15, 200), rng.uniform(330, 450, 200) % 360
        np.testing.assert_allclose(np.sort(design_lst(ra, dec, supply)), np.sort(supply))

    def test_finds_the_lowest_total_airmass(self):
        rng = np.random.RandomState(2)
        for _ in range(5):
            ra, dec, supply = rng.uniform(300, 420, 7) % 360, rng.uniform(-20, 15, 7), rng.uniform(270, 450, 7) % 360
            best = min(self.total(ra, dec, np.array(order)) for order in itertools.permutations(supply))
            self.assertAlmostEqual(self.total(ra, dec, design_lst(ra, dec, supply)), best, places=2)

    def test_needs_dark_time(self):
        with self.assertRaises(ValueError):
            design_lst([10.0], [0.0], [])


class ScheduleTests(unittest.TestCase):
    """Small tables of tiles on 2027-01-07A, near new Moon; the LST runs from 3.6 to 7.3 hours."""

    @classmethod
    def setUpClass(cls):
        cls.night = Night('2027-01-07A')
        cls.lst = float(local_sidereal_time(cls.night.start))

    def tiles(self, *rows, duration=4000.0):
        """Rows of (hour angle at the start of the night, DEC, changes to the other columns)"""
        table = []
        for hour_angle, dec, changes in rows:
            row = dict(RA=(self.lst - hour_angle) % 360, DEC=dec, FILTER='M464', PRIORITY=1.0, LST_DESIGN=self.lst,
                       DURATION=duration, FIRST_CHOICE=True)
            table.append({**row, **changes})
        return Table(rows=table)

    def first(self, tiles, **limits):
        return schedule_night(tiles, self.night, **limits)[0]['INDEX'][0]

    def test_lowest_airmass_then_priority(self):
        tiles = self.tiles((30, -10, {}), (5, -10, {}), (-20, -10, {}))
        self.assertEqual(self.first(tiles), 1)
        tiles['PRIORITY'][2] = 2.0
        self.assertEqual(self.first(tiles), 2)

    def test_design_window_comes_first_then_any_lst(self):
        tiles = self.tiles((0, -10, dict(LST_DESIGN=self.lst + 11)), (30, -10, dict(LST_DESIGN=self.lst - 9)))
        self.assertEqual(self.first(tiles), 1)
        self.assertEqual(self.first(tiles, lst_window=12), 0)
        exposures, _ = schedule_night(tiles, self.night)
        self.assertEqual(list(exposures['INDEX']), [1, 0])       # the other one follows, outside its window

    def test_first_choice_fill_and_window(self):
        far = dict(LST_DESIGN=self.lst + 60)
        fill = dict(FIRST_CHOICE=False, PRIORITY=5.0)
        tiles = self.tiles((0, -10, {**far, **fill}), (0, -10, far), (0, -10, fill), (0, -10, {}), duration=1500.0)
        exposures, _ = schedule_night(tiles, self.night)
        self.assertEqual(list(exposures['INDEX']), [3, 2, 1, 0])

    def test_airmass_limit_and_gap(self):
        tiles = self.tiles((-50, -10, {}))
        exposures, gaps = schedule_night(tiles, self.night, max_airmass=1.3)
        self.assertEqual(len(exposures), 1)
        self.assertLessEqual(exposures['AIRMASS'][0], 1.3)
        self.assertEqual(len(gaps), 2)                            # before it has risen enough, and after it is done
        self.assertEqual(gaps[0][0], self.night.start)
        self.assertAlmostEqual(gaps[0][1], exposures['JD'][0])
        self.assertAlmostEqual(gaps[1][1], self.night.end)

    def test_times_and_no_repeats(self):
        tiles = self.tiles(*[(hour_angle, -10, {}) for hour_angle in range(-60, 0)], duration=300.0)
        exposures, gaps = schedule_night(tiles, self.night, overhead=35.0)
        self.assertEqual(len(set(exposures['INDEX'])), len(exposures))
        np.testing.assert_allclose(np.diff(exposures['JD']) * 86400, 335.0, atol=0.01)
        self.assertEqual(gaps, [])
        self.assertLess(exposures['JD'][-1], self.night.end)
        self.assertGreater(exposures['JD'][-1] + 335 / 86400, self.night.end)

    def test_airmass_and_hour_angle(self):
        exposures, _ = schedule_night(self.tiles((15, 0, {})), self.night)
        # The equinox of date is 0.35 deg from that of J2000.
        self.assertAlmostEqual(exposures['HA'][0], 15.0, delta=0.4)
        expected = 1 / (np.cos(np.radians(LATITUDE)) * np.cos(np.radians(15)))
        self.assertAlmostEqual(exposures['AIRMASS'][0], expected, delta=0.005)

    def test_non_overlapping_in_the_same_filter(self):
        tiles = self.tiles((0, -10, {}), (1, -10.5, {}), (1, -10.5, dict(FILTER='M490')), (0, -14, {}), duration=1000.0)
        exposures, _ = schedule_night(tiles, self.night, non_overlapping=True)
        self.assertEqual(len(exposures), 3)
        self.assertEqual(len({0, 1} & set(exposures['INDEX'])), 1)
        self.assertEqual(len(schedule_night(tiles, self.night)[0]), 4)

    def test_fields_overlap(self):
        self.assertTrue(fields_overlap(359.5, 0.0, 0.5, 0.0))
        self.assertFalse(fields_overlap(359.0, 0.0, 1.2, 0.0))
        self.assertFalse(fields_overlap(0.0, 0.0, 0.0, 1.9))
        self.assertTrue(fields_overlap(0.0, 60.0, 4.1, 60.0))      # 2.05 degrees on the sky

    def test_moon_matters_only_while_it_is_up(self):
        night = Night('2027-01-13')                               # sets in the course of the night
        vector, altitude = night.moon(night.start)
        self.assertGreater(altitude, 0)
        vector = vector @ night.precession
        moon_ra, moon_dec = np.degrees(np.arctan2(vector[1], vector[0])), np.degrees(np.arcsin(vector[2]))
        tiles = Table(rows=[dict(RA=(moon_ra + 35) % 360, DEC=moon_dec, FILTER='M464', PRIORITY=1.0, LST_DESIGN=0.0,
                                 DURATION=300.0, FIRST_CHOICE=True)])
        exposures, _ = schedule_night(tiles, night, moon_sep=30, max_airmass=5)
        self.assertEqual(exposures['JD'][0], night.start)
        self.assertAlmostEqual(exposures['MOON_SEP'][0], 35, delta=1.5)
        exposures, _ = schedule_night(tiles, night, moon_sep=90, max_airmass=5)
        if len(exposures):
            self.assertLess(night.moon(exposures['JD'][0])[1], -4.5)

    def test_wrap180(self):
        np.testing.assert_allclose(wrap180([190, -190, 359, 0]), [-170, 170, -1, 0])


if __name__ == '__main__':
    unittest.main()
