#!/usr/bin/env python3
"""Make IBIS plan files for one or more nights with DECam on the Blanco.

This is the Python version of dstrategy_ibis.pro. For each night it writes to json/:
  DATE-FILTER.json            the plan for decbot
  DATE-FILTER-pointing.json   one short exposure at the first tile, to check the pointing
  DATE-FILTER.ecsv and .fits  the plan as a table
  DATE-FILTER.pdf             sky maps, and airmass against time

Examples:
  python planning/make_ibis_plan.py --night 2026-12-15B --filter M490
  python planning/make_ibis_plan.py --night 2027-01-05 --filter M517 --stripes SGC-6 SGC-7
  python planning/make_ibis_plan.py --night 2027-01-05 --filter M517 --stripes Y1 --fill
  python planning/make_ibis_plan.py --night 2027-01-05 2027-01-06A --filter M464 --prioritize year
  python planning/make_ibis_plan.py --night 2027-01-05 --survey deep --filter M464 M490 --prioritize tilenum --max-airmass 1.6

See docs/night-planning.md. Requires numpy, astropy and matplotlib.
"""

import argparse
import datetime
import sys
from pathlib import Path

import numpy as np
from astropy.table import Table

from night_outputs import plan_table, plot_night, write_json, write_tables
from night_planning import (Night, design_lst, fields_overlap, local_sidereal_time, parse_night, schedule_night,
                            unit_vector, ut_datetime, wrap180)

ROOT = Path(__file__).resolve().parents[1]
PROPID = '2025B-479281'
BLUE_TO_RED = ['M411', 'M438', 'M464', 'M490', 'M517']


def night_name(text):
    try:
        parse_night(text.upper())
    except ValueError as error:
        raise argparse.ArgumentTypeError(error)
    return text.upper()


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--night', nargs='+', type=night_name, metavar='YYYY-MM-DD[ABCD]',
                        default=[datetime.date.today().isoformat()],
                        help='local date of the evening (default: today). A: first half of the night; B: second half; '
                             'C: second half, starting an hour early; D: first half, ending an hour late. '
                             'Several nights share no tiles.')
    parser.add_argument('--filter', nargs='+', required=True, help='one or more of ' + ' '.join(BLUE_TO_RED))
    parser.add_argument('--survey', choices=['wide', 'deep'], default='wide', help='(default: wide)')

    group = parser.add_argument_group('which tiles')
    group.add_argument('--stripes', nargs='+', metavar='STRIPE',
                       help='only tiles centered in these DESI Run 2 stripes (obstatus/desi2-stripes.ecsv), '
                            'e.g. SGC-6 NGC-7. Y1 means every stripe of year 1, and so on.')
    group.add_argument('--ra', nargs=2, type=float, metavar=('MIN', 'MAX'), help='RA range in deg; MIN > MAX goes through 0')
    group.add_argument('--dec', nargs=2, type=float, metavar=('MIN', 'MAX'), help='DEC range in deg')
    group.add_argument('--names', type=Path, metavar='FILE', help='only tiles whose OBJECT is in this file, one per line')
    group.add_argument('--fill', action='store_true',
                       help='use other program tiles whenever no tile of --stripes, --ra, --dec or --names is within '
                            '--lmst-window of its design LST')
    group.add_argument('--prioritize', nargs='+', default=[], metavar='SCHEME',
                       choices=['year', 'bluer', 'redder', 'rubinsv', 'tilenum', 'efftime'],
                       help='year: stripes in the order of their DESI Run 2 year; bluer, redder: by filter; '
                            'rubinsv: Rubin SV region first; tilenum, efftime: within each deep field, '
                            'by tile number or lowest EFFTIME_TOT first')
    group.add_argument('--non-overlapping', action='store_true', help='tiles of one night do not overlap in the same filter')
    group.add_argument('--avoid-done', action='store_true',
                       help='the same, and they do not overlap finished tiles in that filter either')
    done = group.add_mutually_exclusive_group()
    done.add_argument('--min-frac', type=float, metavar='FRACTION',
                      help='repeat DONE tiles below this fraction of EFFTIME_GOAL (default: 0.75)')
    done.add_argument('--min-time', type=float, metavar='SEC', help='repeat DONE tiles below this effective time instead')

    group = parser.add_argument_group('exposures')
    group.add_argument('--exptime', type=float, default=800.0, metavar='SEC', help='longest exposure (default: 800)')
    group.add_argument('--speed', type=float, default=1.2,
                       help='survey speed to plan for: effective time over exposure time (default: 1.2)')
    group.add_argument('--overhead', type=float, default=35.0, metavar='SEC', help='time between exposures (default: 35)')
    group.add_argument('--floor-time', type=float, default=110.0, metavar='SEC',
                       help='request at least this effective time (default: 110)')
    group.add_argument('--propid', default=PROPID, help='proposal ID (default: %(default)s)')

    group = parser.add_argument_group('observing limits')
    group.add_argument('--twilight', type=float, default=15.0, metavar='DEG',
                       help='the night is when the Sun is this far below the horizon (default: 15)')
    group.add_argument('--max-airmass', type=float, default=2.1, metavar='AIRMASS', help='(default: 2.1)')
    group.add_argument('--moon-sep', type=float, default=40.0, metavar='DEG',
                       help='minimum distance from the Moon while it is up (default: 40)')
    group.add_argument('--planet-avoid', type=float, default=1.2, metavar='DEG',
                       help='minimum distance from Venus, Mars, Jupiter, Saturn and Uranus; 0 turns this off (default: 1.2)')
    group.add_argument('--lmst-window', type=float, metavar='DEG',
                       help='prefer tiles this close to their design LST (default: 10 for wide, 75 for deep)')

    group = parser.add_argument_group('files')
    group.add_argument('--prefix', nargs='+', metavar='NAME',
                       help='name of the output files, one per night (default: DATE-FILTER, or DATE-deep-FILTER)')
    group.add_argument('--outdir', type=Path, default=ROOT / 'json', metavar='DIR', help='(default: json/)')
    group.add_argument('--overwrite', action='store_true')
    group.add_argument('--no-pointing', action='store_true', help='do not write the pointing exposure')
    group.add_argument('--tiles', type=Path, default=ROOT / 'obstatus/ibis-tiles.ecsv', metavar='FILE',
                       help='(default: obstatus/ibis-tiles.ecsv)')
    group.add_argument('--dates', type=Path, default=ROOT / 'obstatus/ibis-dates.txt', metavar='FILE',
                       help='nights still to come, whose dark time sets the design LSTs (default: obstatus/ibis-dates.txt)')
    args = parser.parse_args(argv)

    args.filter = [name.upper() for name in args.filter]
    if args.lmst_window is None:
        args.lmst_window = 75.0 if args.survey == 'deep' else 10.0
    if args.min_frac is None and args.min_time is None:
        args.min_frac = 0.75
    if args.prefix is None:
        kind = '-deep-' if args.survey == 'deep' else '-'
        args.prefix = [night + kind + '-'.join(args.filter) for night in args.night]
    if len(args.prefix) != len(args.night):
        parser.error('--prefix needs one name for each night')
    if sorted(set(args.night)) != args.night:
        parser.error('--night must list different nights in order')
    if min(args.exptime, args.speed, args.max_airmass, args.lmst_window) <= 0:
        parser.error('--exptime, --speed, --max-airmass and --lmst-window must be positive')
    if args.fill and not (args.stripes or args.ra or args.dec or args.names):
        parser.error('--fill needs --stripes, --ra, --dec or --names')
    if args.survey == 'wide' and {'tilenum', 'efftime'} & set(args.prioritize):
        parser.error('--prioritize tilenum and efftime need --survey deep')
    return args


def in_ra_range(ra, ra_min, ra_max):
    """True for RA between the limits, through 0 if ra_min > ra_max."""
    if ra_max - ra_min >= 360.0:
        return np.ones(np.shape(ra), dtype=bool)
    return (np.asarray(ra) - ra_min) % 360.0 <= (ra_max - ra_min) % 360.0


def read_stripes(path=ROOT / 'obstatus/desi2-stripes.ecsv'):
    """The DESI Run 2 stripes that DECam images."""
    stripes = Table.read(path, format='ascii.ecsv')
    return stripes[stripes['POLU_IBIS'] == 1]


def expand_stripes(requested, stripes):
    """The names in ``requested``, with Y1, Y2, ... replaced by all stripes of that year."""
    names = []
    for item in requested:
        found = [str(row['STRIPE']) for row in stripes if item.upper() in (row['STRIPE'], row['YEAR'])]
        if not found:
            raise SystemExit(f'{item} is not a stripe that DECam images. Choose from {", ".join(stripes["STRIPE"])}.')
        names += [name for name in found if name not in names]
    return names


def stripe_members(ra, dec, stripes):
    """Array (tile, stripe), true where the tile center is within the tabulated RA and DEC limits of the stripe."""
    dec = np.asarray(dec)
    return np.stack([in_ra_range(ra, row['RA_MIN'], row['RA_MAX']) & (dec >= row['DEC_MIN']) & (dec <= row['DEC_MAX'])
                     for row in stripes], axis=1)


def home_stripe(ra, dec, stripes, members, rank=0):
    """Index of one stripe for each tile: of those it is in, the lowest ``rank``, then the nearest in DEC.

    Tiles at the edge of the footprint may be in none; they get the nearest stripe in their Galactic cap.
    """
    ra = np.asarray(ra) % 360.0
    same_cap = np.array([name.startswith('NGC') for name in stripes['STRIPE']]) == ((ra > 90) & (ra < 270))[:, None]
    distance = np.abs(np.asarray(dec)[:, None] - np.asarray(stripes['DEC_CENTER']))
    inside = np.where(members, 1000.0 * np.asarray(rank) + distance, np.inf)
    edge = np.where(same_cap, distance, np.inf)
    return np.argmin(np.where(members.any(axis=1)[:, None], inside, edge), axis=1)


def read_words(path):
    """First word of each line of a text file, without comments (#)."""
    lines = (line.split('#', 1)[0].split() for line in Path(path).read_text().splitlines())
    return [words[0] for words in lines if words]


def prioritized(tiles, schemes, years):
    """PRIORITY of each tile after the --prioritize schemes; tiles with PRIORITY 0 keep it."""
    base = np.asarray(tiles['PRIORITY'], dtype=float)
    result = 11.0 - np.asarray(years) if 'year' in schemes else base.copy()     # Y1 = 10, Y2 = 9, ... as for CFHT
    if 'rubinsv' in schemes:
        # A tilted rectangle of about 350 sq deg
        sine = 23.0 / 70.0
        cosine = np.sqrt(1.0 - sine ** 2)
        x, y = 360.0 - np.asarray(tiles['RA']), np.asarray(tiles['DEC']) + 7.0
        along, across = x * cosine - y * sine, x * sine + y * cosine
        result[(along > 0) & (along < 35) & (across > 0) & (across < 10)] *= 1.1
    for scheme, order in (('redder', BLUE_TO_RED), ('bluer', BLUE_TO_RED[::-1])):
        if scheme in schemes:
            result += 0.1 * np.array([order.index(name) + 1 for name in tiles['FILTER']])
    # Within each deep field, up to 0.1 more for the tiles that come first in this order
    field = np.array([str(name).split('_')[2] for name in tiles['OBJECT']])
    for scheme, group, key in (('tilenum', np.char.add(field, np.asarray(tiles['FILTER'], dtype=str)), np.arange(len(tiles))),
                               ('efftime', field, np.asarray(tiles['EFFTIME_TOT']))):
        if scheme in schemes:
            for value in np.unique(group):
                rows = np.flatnonzero(group == value)
                last_to_first = rows[np.argsort(key[rows], kind='stable')][::-1]
                result[last_to_first] += 0.1 * np.arange(len(rows)) / len(rows)
    return np.where(base > 0, result, 0.0)


def read_catalog(args, stripes):
    """Tiles of the survey in the requested filters, with STRIPE, FINISHED and tonight's PRIORITY."""
    catalog = Table.read(args.tiles, format='ascii.ecsv')
    unknown = sorted(set(args.filter) - set(catalog['FILTER']))
    if unknown:
        raise SystemExit(f'{args.tiles} has no tiles in {", ".join(unknown)}')
    survey = np.char.startswith(np.asarray(catalog['OBJECT'], dtype=str), f'IBIS_{args.survey}_')
    catalog = catalog[survey & np.isin(catalog['FILTER'], args.filter) & (catalog['IN_IBIS'] == 1)]

    minimum = args.min_time if args.min_frac is None else args.min_frac * np.asarray(catalog['EFFTIME_GOAL'])
    catalog['FINISHED'] = (np.asarray(catalog['DONE']) > 0) & (np.asarray(catalog['EFFTIME_TOT']) >= minimum)

    # A tile in several stripes is counted in a requested one, or with --prioritize year in the earliest one.
    members = stripe_members(catalog['RA'], catalog['DEC'], stripes)
    years = np.array([int(str(year)[1:]) for year in stripes['YEAR']])
    not_requested = ~np.isin(stripes['STRIPE'], args.stripes or [])
    home = home_stripe(catalog['RA'], catalog['DEC'], stripes, members,
                       rank=100 * not_requested + years * ('year' in args.prioritize))
    catalog['STRIPE'] = stripes['STRIPE'][home]
    if args.survey == 'deep':
        catalog['STRIPE'][~members.any(axis=1)] = ''
    catalog['PRIORITY'] = prioritized(catalog, args.prioritize, years[home])
    return catalog


def select(args, tiles, stripes):
    """(true for the requested tiles, a description of the request)"""
    wanted, request = np.ones(len(tiles), dtype=bool), []
    if args.stripes:
        columns = np.isin(stripes['STRIPE'], args.stripes)
        wanted &= stripe_members(tiles['RA'], tiles['DEC'], stripes)[:, columns].any(axis=1)
        request.append('stripes ' + ' '.join(args.stripes))
    if args.ra:
        wanted &= in_ra_range(tiles['RA'], *args.ra)
        request.append(f'RA {args.ra[0]:g} to {args.ra[1]:g}')
    if args.dec:
        wanted &= (np.asarray(tiles['DEC']) >= args.dec[0]) & (np.asarray(tiles['DEC']) <= args.dec[1])
        request.append(f'DEC {args.dec[0]:g} to {args.dec[1]:g}')
    if args.names:
        wanted &= np.isin(tiles['OBJECT'], read_words(args.names))
        request.append(f'names in {args.names.name}')
    return wanted, ', '.join(request)


def add_designs(args, tiles):
    """Add LST_DESIGN, and the effective time to request and the time to allow for each tile."""
    if args.survey == 'deep':
        tiles['LST_DESIGN'] = np.asarray(tiles['RA'], dtype=float)
    else:
        dates = [date for date in read_words(args.dates) if date[:10] >= args.night[0][:10]]
        if not dates:
            raise SystemExit(f'{args.dates} has no nights from {args.night[0][:10]} on; add the nights still to come')
        dark = np.concatenate([Night(date, step=10.0).dark_lst() for date in dates])
        tiles['LST_DESIGN'] = design_lst(tiles['RA'], tiles['DEC'], dark)
    tiles['EFFTIME_REQ'] = np.maximum(tiles['EFFTIME_GOAL'] - tiles['EFFTIME_TOT'], args.floor_time)
    tiles['DURATION'] = np.minimum(np.asarray(tiles['EFFTIME_REQ']) / args.speed, args.exptime)


def near_planets(tiles, night, radius):
    """{planet: rows of the tiles within ``radius`` degrees of it in the middle of the night}"""
    vectors = unit_vector(tiles['RA'], tiles['DEC'])
    return {name: np.flatnonzero(vectors @ unit_vector(*position) > np.cos(np.radians(radius)))
            for name, position in night.planets().items()}


def main(argv=None):
    args = parse_args(argv)
    suffixes = ['.json', '.ecsv', '.fits', '.pdf'] + ([] if args.no_pointing else ['-pointing.json'])
    existing = [str(path) for path in (args.outdir / (prefix + suffix) for prefix in args.prefix for suffix in suffixes)
                if path.exists()]
    if existing and not args.overwrite:
        raise SystemExit('These files exist already; --overwrite replaces them:\n  ' + '\n  '.join(existing))

    stripes = read_stripes()
    if args.stripes:
        args.stripes = expand_stripes(args.stripes, stripes)
    catalog = read_catalog(args, stripes)
    program = np.asarray(catalog['IN_HSC']) == 0
    tiles = catalog[program & ~catalog['FINISHED'] & (catalog['PRIORITY'] > 0)]
    logs = sorted(path.stem[3:] for path in (ROOT / 'logs').glob('db-*.ecsv'))
    print(f'{" ".join(args.filter)} {args.survey}: {len(tiles)} of {np.count_nonzero(program)} program tiles left'
          + (f'; latest night in logs/ is {logs[-1]}' if logs else ''))
    if not len(tiles):
        raise SystemExit('There is nothing left to observe')
    add_designs(args, tiles)       # from all tiles that are left, whatever is requested tonight

    wanted, request = select(args, tiles, stripes)
    if request:
        print(f'{request}: {np.count_nonzero(wanted)} tiles left')
    if not wanted.any():
        raise SystemExit('There is nothing left to observe there')
    tiles['FIRST_CHOICE'] = wanted
    if not args.fill:
        tiles = tiles[wanted]
    if args.avoid_done:
        free = np.ones(len(tiles), dtype=bool)
        for row in catalog[catalog['FINISHED']]:
            free &= ~(fields_overlap(tiles['RA'], tiles['DEC'], row['RA'], row['DEC']) & (tiles['FILTER'] == row['FILTER']))
        print(f'{np.count_nonzero(free)} of {len(tiles)} tiles do not overlap a finished one')
        tiles = tiles[free]

    args.outdir.mkdir(parents=True, exist_ok=True)
    for name, prefix in zip(args.night, args.prefix):
        night = Night(name, args.twilight)
        print(f'\nNight {name}: {ut_datetime(night.start):%H:%M} to {ut_datetime(night.end):%H:%M} UT, '
              f'{24 * (night.end - night.start):.1f} hours; LST {local_sidereal_time(night.start) / 15:.1f} to '
              f'{local_sidereal_time(night.end) / 15:.1f} h; Moon {100 * night.moon_illumination:.0f}% illuminated')
        allowed = np.ones(len(tiles), dtype=bool)
        for planet, rows in (near_planets(tiles, night, args.planet_avoid) if args.planet_avoid > 0 else {}).items():
            if len(rows):
                print(f'  {len(rows)} tiles skipped near {planet.capitalize()}')
                allowed[rows] = False
        candidates = np.flatnonzero(allowed)
        exposures, gaps = schedule_night(
            tiles[candidates], night, lst_window=args.lmst_window, max_airmass=args.max_airmass, moon_sep=args.moon_sep,
            overhead=args.overhead, non_overlapping=args.non_overlapping or args.avoid_done)
        if not len(exposures):
            raise SystemExit(f'  None of the requested tiles can be observed on {name}')
        exposures['INDEX'] = candidates[exposures['INDEX']]
        plan = plan_table(tiles, exposures)
        report(args, plan, gaps, request)

        plan.meta.update(NIGHT=name, PROPID=args.propid,
                         COMMAND=' '.join(['planning/make_ibis_plan.py'] + list(sys.argv[1:] if argv is None else argv)))
        write_json(args.outdir / f'{prefix}.json', plan, args.exptime, args.propid)
        if not args.no_pointing:
            write_json(args.outdir / f'{prefix}-pointing.json', plan[:1], 35, args.propid, pointing=True)
        write_tables(args.outdir / prefix, plan)
        plot_night(args.outdir / f'{prefix}.pdf', plan, catalog, night, stripes, args.stripes or [], request)
        print(f'  Wrote {args.outdir / prefix}: ' + ' '.join(suffixes))
        tiles = tiles[np.setdiff1d(np.arange(len(tiles)), exposures['INDEX'])]      # not again on the next night


def report(args, plan, gaps, request):
    """Print a summary of one night's plan."""
    print(f'  {len(plan)} tiles at airmass {np.mean(plan["AIRMASS"]):.2f} on average, {np.max(plan["AIRMASS"]):.2f} at most; '
          f'tiles with some effective time already: {np.count_nonzero(plan["EFFTIME_TOT"] > 0)}')
    if args.survey == 'wide':
        names, counts = np.unique(plan['STRIPE'], return_counts=True)
        print('  Stripes: ' + ', '.join(f'{name} {count}' for name, count in zip(names, counts)))
    if args.fill:
        print(f'  {np.count_nonzero(~plan["FIRST_CHOICE"])} tiles are not in {request}')
    offset = np.abs(wrap180(plan['LST_DESIGN'] - plan['LST_APPROX']))
    far = np.count_nonzero(offset > args.lmst_window + 0.05)
    if far:
        print(f'  {far} tiles are more than {args.lmst_window:g} deg from their design LST, up to {offset.max():.0f} deg, '
              'for lack of closer ones')
    if gaps:
        times = ', '.join(f'{ut_datetime(first):%H:%M}-{ut_datetime(last):%H:%M}' for first, last in gaps)
        print(f'  NOTHING TO OBSERVE for {1440 * sum(last - first for first, last in gaps):.0f} minutes: {times} UT'
              + (' (--fill would use the rest of the program)' if request and not args.fill else ''))


if __name__ == '__main__':
    main()
