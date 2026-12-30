"""Selection of tiles by stripe, position, completion and priority, and the files that are written."""

import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
from astropy.table import Table

import make_ibis_plan
from make_ibis_plan import expand_stripes, home_stripe, in_ra_range, parse_args, prioritized, read_stripes, stripe_members
from night_outputs import LABEL_SIZE, label_center
from night_planning import unit_vector

STRIPES = read_stripes()


class StripeTests(unittest.TestCase):
    def names(self, ra, dec):
        return [str(name) for name in STRIPES['STRIPE'][stripe_members([ra], [dec], STRIPES)[0]]]

    def test_members_by_tabulated_limits(self):
        self.assertEqual(self.names(150.0, -6.32), ['NGC-8'])
        self.assertEqual(self.names(150.0, -5.0), ['NGC-7', 'NGC-8'])       # the tabulated DEC ranges overlap
        self.assertEqual(self.names(0.0, -10.71), ['SGC-6'])                # RA range through 0
        self.assertEqual(self.names(307.84, -10.71), ['SGC-6'])             # limits included
        self.assertEqual(self.names(307.80, -10.71), [])
        self.assertEqual(self.names(150.0, -30.0), [])

    def test_names_and_years(self):
        self.assertEqual(expand_stripes(['sgc-7', 'NGC-8', 'SGC-7'], STRIPES), ['SGC-7', 'NGC-8'])
        self.assertEqual(expand_stripes(['Y1'], STRIPES), ['NGC-7', 'NGC-8', 'SGC-6', 'SGC-7'])
        for bad in ('SGC-1', 'NGC-10', 'Y9'):                               # SGC-1 is imaged by HSC and VST only
            with self.assertRaises(SystemExit):
                expand_stripes([bad], STRIPES)

    def test_home_stripe(self):
        def home(ra, dec, rank=0):
            return STRIPES['STRIPE'][home_stripe([ra], [dec], STRIPES, stripe_members([ra], [dec], STRIPES), rank)[0]]
        self.assertEqual(home(150.0, -7.9), 'NGC-9')                        # also in NGC-8, but nearer NGC-9
        self.assertEqual(home(150.0, -7.9, rank=STRIPES['STRIPE'] != 'NGC-8'), 'NGC-8')
        self.assertEqual(home(132.0, -11.8), 'NGC-9')                       # in none: nearest in DEC, same cap
        self.assertEqual(home(10.0, -21.5), 'SGC-9')

    def test_ra_range(self):
        np.testing.assert_array_equal(in_ra_range([350, 0, 10, 11, 180], 350, 10), [1, 1, 1, 0, 0])
        np.testing.assert_array_equal(in_ra_range([350, 0, 10, 11, 180], 10, 350), [1, 0, 1, 1, 1])
        self.assertTrue(np.all(in_ra_range([0, 100, 359.9], 0, 360)))


class PriorityTests(unittest.TestCase):
    def test_year_replaces_the_file_priority_but_not_zero(self):
        tiles = Table(rows=[('IBIS_wide_M464_1', 'M464', 0.0, 0.0, 1.0, 0.0), ('IBIS_wide_M464_2', 'M464', 0.0, 0.0, 0.1, 0.0),
                            ('IBIS_wide_M464_3', 'M464', 0.0, 0.0, 0.0, 0.0)],
                      names=['OBJECT', 'FILTER', 'RA', 'DEC', 'PRIORITY', 'EFFTIME_TOT'])
        np.testing.assert_allclose(prioritized(tiles, ['year'], np.array([1, 5, 1])), [10, 6, 0])
        np.testing.assert_allclose(prioritized(tiles, [], np.array([1, 5, 1])), [1, 0.1, 0])

    def test_filters(self):
        tiles = Table({'OBJECT': ['IBIS_wide_%s_1' % f for f in make_ibis_plan.BLUE_TO_RED], 'FILTER': make_ibis_plan.BLUE_TO_RED,
                       'RA': [0.0] * 5, 'DEC': [0.0] * 5, 'PRIORITY': [1.0] * 5, 'EFFTIME_TOT': [0.0] * 5})
        np.testing.assert_allclose(prioritized(tiles, ['redder'], np.ones(5)), [1.1, 1.2, 1.3, 1.4, 1.5])
        np.testing.assert_allclose(prioritized(tiles, ['bluer'], np.ones(5)), [1.5, 1.4, 1.3, 1.2, 1.1])

    def test_deep_fields(self):
        tiles = Table({'OBJECT': ['IBIS_deep_xmm_M464_1', 'IBIS_deep_xmm_M464_2', 'IBIS_deep_cosmos_M464_1', 'IBIS_deep_xmm_M490_1'],
                       'FILTER': ['M464', 'M464', 'M464', 'M490'], 'RA': [35.0, 35.0, 150.0, 35.0], 'DEC': [-4.0] * 4,
                       'PRIORITY': [3.0] * 4, 'EFFTIME_TOT': [200.0, 0.0, 0.0, 100.0]})
        by_number = prioritized(tiles, ['tilenum'], np.ones(4))
        self.assertGreater(by_number[0], by_number[1])
        by_time = prioritized(tiles, ['efftime'], np.ones(4))
        self.assertGreater(by_time[1], by_time[3])
        self.assertGreater(by_time[3], by_time[0])


class OptionTests(unittest.TestCase):
    def fails(self, *words):
        with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
            parse_args(list(words))

    def test_defaults(self):
        args = parse_args(['--night', '2026-12-15b', '--filter', 'm490'])
        self.assertEqual((args.night, args.filter, args.prefix), (['2026-12-15B'], ['M490'], ['2026-12-15B-M490']))
        self.assertEqual((args.lmst_window, args.min_frac, args.exptime), (10.0, 0.75, 800.0))
        args = parse_args(['--night', '2026-12-15', '--filter', 'M464', 'M490', '--survey', 'deep', '--min-time', '100'])
        self.assertEqual((args.lmst_window, args.min_frac, args.prefix), (75.0, None, ['2026-12-15-deep-M464-M490']))

    def test_bad_combinations(self):
        self.fails('--night', '2026-12-15')                                                    # no filter
        self.fails('--night', '2026-12-15X', '--filter', 'M464')
        self.fails('--night', '2026-12-16', '2026-12-15', '--filter', 'M464')                  # not in order
        self.fails('--night', '2026-12-15', '2026-12-16', '--filter', 'M464', '--prefix', 'one')
        self.fails('--filter', 'M464', '--fill')
        self.fails('--filter', 'M464', '--prioritize', 'tilenum')
        self.fails('--filter', 'M464', '--min-frac', '0.5', '--min-time', '100')


class PlanTests(unittest.TestCase):
    """Whole runs on a small tile file: a grid over SGC-6 to SGC-8 in two filters."""

    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)
        (self.folder / 'dates.txt').write_text('# three nights near new Moon\n2027-06-04\n2027-10-29\n2028-01-26\n')
        rows, number = [], 100
        for band in ('M464', 'M490'):
            for dec in np.arange(-18.0, -8.9, 0.75):
                for ra in np.arange(0.0, 60.0, 1.5):
                    rows.append((f'IBIS_wide_{band}_{number}', number, ra, dec, band, 1.0, 0, 1, 0.03, 0.0, 0, 300.0, 0))
                    number += 1
        names = 'OBJECT TILEID RA DEC FILTER PRIORITY PASS IN_IBIS EBV_MED EFFTIME_TOT DONE EFFTIME_GOAL IN_HSC'.split()
        self.tiles = Table(rows=rows, names=names)

    def run_plan(self, *words, night='2026-12-13A', name=None):
        """Run the program; return (the plan table, what it printed)"""
        self.tiles.write(self.folder / 'tiles.ecsv', format='ascii.ecsv', overwrite=True)
        printed = io.StringIO()
        with contextlib.redirect_stdout(printed):
            make_ibis_plan.main(['--night', *night.split(), '--filter', 'M464', '--tiles', str(self.folder / 'tiles.ecsv'),
                                 '--dates', str(self.folder / 'dates.txt'), '--outdir', str(self.folder), *words])
        name = name or f'{night.split()[0]}-M464'
        return self.read(f'{name}.ecsv'), printed.getvalue()

    def read(self, name):
        return Table.read((self.folder / name).read_text().splitlines(), format='ascii.ecsv')

    def test_files(self):
        self.tiles['EFFTIME_TOT'][:300] = 250.0                              # not DONE: 50 s are missing, 110 are requested
        plan, printed = self.run_plan()
        entries = json.loads((self.folder / '2026-12-13A-M464.json').read_text())
        self.assertEqual(len(entries), len(plan))
        self.assertGreater(len(plan), 40)
        # These are the keys of the IDL plans.
        self.assertEqual(list(entries[0]), ['seqid', 'seqnum', 'seqtot', 'expType', 'propid', 'object', 'expTime', 'efftime',
                                            'filter', 'approx_datetime', 'approx_airmass', 'RA', 'dec'])
        for number, (entry, row) in enumerate(zip(entries, plan)):
            self.assertEqual((entry['seqnum'], entry['seqtot'], entry['object']), (number, len(plan), row['OBJECT']))
            self.assertEqual((entry['expTime'], entry['filter'], entry['propid']), (800, 'M464', '2025B-479281'))
            self.assertRegex(entry['approx_datetime'], r'^2026/12/14 \d\d:\d\d:\d\d\.\d\d$')
            self.assertEqual(entry['efftime'], 110.0 if row['EFFTIME_TOT'] else 300.0)
        self.assertEqual(plan['RA'].unit, 'deg')
        fits = Table.read(self.folder / '2026-12-13A-M464.fits')
        self.assertEqual(fits.colnames, plan.colnames)
        self.assertEqual(fits.meta['NIGHT'], '2026-12-13A')
        self.assertGreater((self.folder / '2026-12-13A-M464.pdf').stat().st_size, 10000)
        pointing = json.loads((self.folder / '2026-12-13A-M464-pointing.json').read_text())
        self.assertEqual(len(pointing), 1)
        self.assertEqual((pointing[0]['object'], pointing[0]['expTime'], pointing[0]['efftime']), ('pointing test', 35, 35))
        self.assertEqual((pointing[0]['RA'], pointing[0]['dec']), (entries[0]['RA'], entries[0]['dec']))
        with self.assertRaisesRegex(SystemExit, '--overwrite'):
            self.run_plan()
        self.run_plan('--overwrite')

    def test_only_tiles_to_observe(self):
        self.tiles['IN_HSC'][::7] = 1
        self.tiles['IN_IBIS'][1::7] = 0
        self.tiles['PRIORITY'][2::7] = 0
        self.tiles['DONE'][3::7] = 1
        self.tiles['EFFTIME_TOT'][3::7] = 290.0
        self.tiles['DONE'][4::7] = 1                                         # DONE, but with too little effective time
        self.tiles['EFFTIME_TOT'][4::7] = 150.0
        plan, _ = self.run_plan()
        kinds = {(number - 100) % 7 for number in plan['TILEID']}
        self.assertEqual(kinds & {0, 1, 2, 3}, set())
        self.assertIn(4, kinds)
        plan, _ = self.run_plan('--min-frac', '0.4', '--overwrite')
        self.assertNotIn(4, {(number - 100) % 7 for number in plan['TILEID']})
        plan, _ = self.run_plan('--min-time', '295', '--overwrite')
        self.assertIn(3, {(number - 100) % 7 for number in plan['TILEID']})

    def test_stripes(self):
        plan, printed = self.run_plan('--stripes', 'SGC-6')
        self.assertTrue(np.all((plan['DEC'] >= -12.375) & (plan['DEC'] <= -8.875)))
        self.assertEqual(set(plan['STRIPE']), {'SGC-6'})
        self.assertIn('stripes SGC-6', printed)

    def test_fill_completes_the_night(self):
        words = ['--stripes', 'SGC-6', '--ra', '20', '30', '--overwrite']
        plan, printed = self.run_plan(*words)
        self.assertIn('NOTHING TO OBSERVE', printed)
        filled, printed = self.run_plan(*words, '--fill')
        self.assertNotIn('NOTHING TO OBSERVE', printed)
        self.assertGreater(len(filled), len(plan))
        first = np.asarray(filled['FIRST_CHOICE']).astype(str) == 'True'
        inside = (filled['DEC'] >= -12.375) & (filled['DEC'] <= -8.875) & (np.abs(filled['RA'] - 25) <= 5)
        np.testing.assert_array_equal(first, inside)
        self.assertTrue(first.any() and not first.all())

    def test_names(self):
        wanted = [str(name) for name in self.tiles['OBJECT'][200:230]]
        (self.folder / 'names.txt').write_text('# some tiles\n' + '\n'.join(f'{name} 1.0 2.0' for name in wanted) + '\n')
        plan, _ = self.run_plan('--names', str(self.folder / 'names.txt'))
        self.assertLessEqual(set(plan['OBJECT']), set(wanted))

    def test_year_order(self):
        # SGC-6 and SGC-7 are year 1, SGC-8 is year 4.
        plan, _ = self.run_plan('--prioritize', 'year')
        self.assertEqual(set(plan['STRIPE']), {'SGC-6', 'SGC-7'})
        self.assertEqual(set(plan['PRIORITY']), {10.0})
        plan, _ = self.run_plan('--overwrite')
        self.assertIn('SGC-8', plan['STRIPE'])

    def test_nights_share_no_tiles(self):
        first, _ = self.run_plan(night='2026-12-13A 2026-12-14A')
        second = self.read('2026-12-14A-M464.ecsv')
        self.assertEqual(set(first['OBJECT']) & set(second['OBJECT']), set())

    def test_avoid_done(self):
        done = (self.tiles['FILTER'] == 'M464') & (self.tiles['RA'] == 30.0)
        self.tiles['DONE'][done] = 1
        self.tiles['EFFTIME_TOT'][done] = 300.0
        plan, _ = self.run_plan('--avoid-done')
        self.assertTrue(np.all(np.abs(plan['RA'] - 30.0) * np.cos(np.radians(plan['DEC'])) > 2.0))
        for i in range(len(plan)):
            for j in range(i):
                self.assertFalse(make_ibis_plan.fields_overlap(plan['RA'][i], plan['DEC'][i], plan['RA'][j], plan['DEC'][j]))

    def test_stays_away_from_jupiter(self):
        jupiter = unit_vector(148.29, 13.85)                                 # on this night, in stripe NGC-1
        self.tiles['RA'] += 130.0
        self.tiles['DEC'] += 27.0
        words = ['--ra', '145', '152', '--dec', '12', '16', '--overwrite']
        for more, near in ([], False), (['--planet-avoid', '0'], True):
            plan, printed = self.run_plan(*words, *more, night='2027-01-05B')
            closest = np.degrees(np.arccos(np.max(unit_vector(plan['RA'], plan['DEC']) @ jupiter)))
            self.assertEqual(closest < 1.2, near)
            self.assertEqual('tiles skipped near Jupiter' in printed, not near)

    def test_nothing_to_observe(self):
        with self.assertRaisesRegex(SystemExit, 'nothing left to observe there'):
            self.run_plan('--stripes', 'NGC-1')
        with self.assertRaisesRegex(SystemExit, 'no nights'):
            self.run_plan(night='2029-01-01')
        self.tiles['DONE'], self.tiles['EFFTIME_TOT'] = 1, 300.0
        with self.assertRaisesRegex(SystemExit, 'nothing left to observe'):
            self.run_plan()


class LabelTests(unittest.TestCase):
    """Place of the labels of the first and the last tile on the maps."""

    def center(self, x, y, side, *points):
        return label_center(x, y, side, (0.0, 150.0), (-10.0, 20.0), [(x, y), *points])

    def test_beside_the_tile_unless_others_are_there(self):
        x, y = self.center(75.0, 5.0, 1)
        self.assertTrue(x > 75.0 and y == 5.0)
        x, y = self.center(75.0, 5.0, -1)
        self.assertTrue(x < 75.0 and y == 5.0)
        x, y = self.center(75.0, 5.0, 1, (90.0, 5.0))
        self.assertTrue(x == 75.0 and y > 5.0)

    def test_inside_the_panel(self):
        width, height = LABEL_SIZE
        for x in (0.0, 75.0, 150.0):
            for y in (-10.0, 5.0, 20.0):
                for side in (-1, 1):
                    center = self.center(x, y, side)
                    self.assertTrue(width / 2 <= center[0] <= 150.0 - width / 2)
                    self.assertTrue(-10.0 + height / 2 <= center[1] <= 20.0 - height / 2)


if __name__ == '__main__':
    unittest.main()
