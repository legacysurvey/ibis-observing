"""Files for one night of IBIS: the plan for decbot (JSON), tables (ECSV, FITS) and a sky plot (PDF).

Requires numpy and astropy; the plot also requires matplotlib.
"""

import json

import numpy as np
from astropy.table import Table

from night_planning import local_sidereal_time, ut_datetime

# name: (unit, decimals, description)
COLUMNS = {
    'SEQNUM': (None, None, 'position in the plan'),
    'UT': (None, None, 'start of the exposure'),
    'OBJECT': (None, None, 'tile name'),
    'TILEID': (None, None, 'tile number'),
    'FILTER': (None, None, 'DECam filter'),
    'STRIPE': (None, None, 'DESI Run 2 stripe'),
    'RA': ('deg', 3, 'J2000'),
    'DEC': ('deg', 3, 'J2000'),
    'AIRMASS': (None, 3, 'at the start of the exposure'),
    'HA': ('deg', 2, 'hour angle at the start of the exposure, positive to the west'),
    'LST_APPROX': ('deg', 2, 'LST at the start of the exposure'),
    'LST_DESIGN': ('deg', 2, 'LST at which the survey design observes this tile'),
    'MOON_SEP': ('deg', 1, 'distance from the Moon, up or not'),
    'PRIORITY': (None, 3, 'the highest is observed first'),
    'PASS': (None, None, 'survey pass of the tile'),
    'EBV_MED': ('mag', 4, 'median E(B-V) in the field'),
    'EFFTIME_GOAL': ('s', 1, 'effective time wanted in total'),
    'EFFTIME_TOT': ('s', 1, 'effective time so far'),
    'EFFTIME_REQ': ('s', 1, 'effective time requested in this plan'),
    'FIRST_CHOICE': (None, None, 'False if the tile only fills time (--fill)'),
    'JD': ('d', 7, 'UTC Julian date at the start of the exposure')}


def plan_table(tiles, exposures):
    """One row per exposure in time order, from the rows of ``tiles`` in ``exposures`` (see schedule_night)."""
    rows = tiles[exposures['INDEX']]
    plan = Table()
    for name, (unit, decimals, description) in COLUMNS.items():
        if name == 'SEQNUM':
            values = np.arange(len(rows), dtype=np.int32)
        elif name == 'UT':
            values = np.array([f'{ut_datetime(jd):%Y-%m-%dT%H:%M:%S}' for jd in exposures['JD']])
        else:
            values = np.asarray((exposures if name in exposures.colnames else rows)[name])
        if values.dtype.kind == 'U':
            values = np.array(values.tolist())       # no wider than needed, so that IDL sees no padding
        plan[name] = values if decimals is None else np.round(values.astype(float), decimals)
        plan[name].unit, plan[name].description = unit, description
    return plan


def write_json(path, plan, exptime, propid, pointing=False):
    """The plan in the format that decbot reads; decbot drops tiles once approx_datetime has passed."""
    exptime = int(exptime) if float(exptime).is_integer() else float(exptime)
    entries = []
    for row in plan:
        when = ut_datetime(row['JD'])
        entries.append({
            'seqid': '1',
            'seqnum': int(row['SEQNUM']),
            'seqtot': len(plan),
            'expType': 'object',
            'propid': propid,
            'object': 'pointing test' if pointing else str(row['OBJECT']),
            'expTime': exptime,
            'efftime': exptime if pointing else float(row['EFFTIME_REQ']),
            'filter': str(row['FILTER']),
            'approx_datetime': f'{when:%Y/%m/%d %H:%M:%S}.{when.microsecond // 10000:02d}',
            'approx_airmass': float(row['AIRMASS']),
            'RA': float(row['RA']),
            'dec': float(row['DEC'])})
    path.write_text(json.dumps(entries, indent=1) + '\n')


def write_tables(prefix, plan):
    """The plan as PREFIX.ecsv, for reading by eye, and as PREFIX.fits."""
    plan.write(f'{prefix}.ecsv', format='ascii.ecsv', overwrite=True)
    fits = plan.copy()
    fits.meta = {name: plan.meta[name] for name in ('NIGHT', 'PROPID')}
    for name in fits.colnames:
        fits[name].description = None       # astropy would add them as pages of COMMENT cards
    fits.write(f'{prefix}.fits', format='fits', overwrite=True)


# Sky panels: RA window (east to the left) and DEC window, wide enough to show any planet that tiles have to avoid
CAPS = {'NGC': ((108.0, 270.0), (-13.8, 17.7)), 'SGC': ((-68.0, 74.0), (-23.8, 7.7))}
INK, GRAY, GRID = '#191919', '#666666', '#e7e7e7'
TILE_COLORS = [('left', '#d4d4d4', 'still to be observed'), ('finished', '#8c8c8c', 'finished'),
               ('hsc', '#f8d5ba', 'HSC-Niji and VST only')]
PLAN_COLOR = '#0a50ff'                                                     # all tiles of tonight's plan
LABEL_SIZE = (31.0, 2.4)       # room that the label of the first or last tile takes on the maps (deg of RA and DEC)


def panel_ra(ra, cap):
    """RA as plotted: 0 to 360 for the NGC, -180 to 180 for the SGC."""
    ra = np.asarray(ra, dtype=float) % 360.0
    return ra if cap == 'NGC' else (ra + 180.0) % 360.0 - 180.0


def in_cap(ra, cap):
    """True for RA in this Galactic cap, 'NGC' or 'SGC'."""
    return ((np.asarray(ra) > 90) & (np.asarray(ra) < 270)) == (cap == 'NGC')


def label_center(x, y, side, x_range, y_range, points):
    """Where to center the label of a tile at (x, y): inside the panel, and hiding the fewest ``points`` (x, y).

    Of equally good places, the one beside the tile toward larger (``side`` = 1) or smaller (-1) x comes first,
    then above and below the tile, then the rest around it.
    """
    width, height = LABEL_SIZE
    beside, above = side * (width / 2 + 2.0), height / 2 + 1.6
    x_inside = min(max(x, x_range[0] + width / 2), x_range[1] - width / 2)
    places = [(x + beside, y), (x_inside, y + above), (x_inside, y - above)]
    places += [(x + dx, y + dy) for dx in (beside, -beside) for dy in (above, -above, 0.0)]
    places = [(cx, cy) for cx, cy in places if x_range[0] <= cx - width / 2 and cx + width / 2 <= x_range[1]
              and y_range[0] <= cy - height / 2 and cy + height / 2 <= y_range[1]]
    points = np.asarray(points)
    return min(places, key=lambda place: np.count_nonzero(np.all(2 * np.abs(points - place) < LABEL_SIZE, axis=1)))


def plot_night(path, plan, catalog, night, stripes, requested=(), request=''):
    """Sky map for each filter, over the tiles of the survey, and airmass against time."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle
    from matplotlib.patheffects import withStroke

    halo = [withStroke(linewidth=2.5, foreground='white')]      # keeps labels legible over the tiles
    filters = list(dict.fromkeys(catalog['FILTER']))
    hours = (np.asarray(plan['JD']) - np.floor(night.start - 0.5) - 0.5) * 24.0
    limits = (np.array([night.start, night.end]) - np.floor(night.start - 0.5) - 0.5) * 24.0
    kind = {'finished': np.asarray(catalog['FINISHED']), 'hsc': np.asarray(catalog['IN_HSC']) == 1}
    kind['left'] = ~kind['finished'] & ~kind['hsc']
    sky = bodies(night)

    widths = [window[1] - window[0] for window, _ in CAPS.values()]
    fig = plt.figure(figsize=(14, 3.0 * len(filters) + 2.9))
    grid = fig.add_gridspec(len(filters) + 1, 2, width_ratios=widths, height_ratios=[3.0] * len(filters) + [1.7],
                            wspace=0.05, hspace=0.42, left=0.05, right=0.985, top=1 - 0.75 / fig.get_figheight(),
                            bottom=0.5 / fig.get_figheight())
    for row, band in enumerate(filters):
        in_band, in_plan = catalog['FILTER'] == band, plan['FILTER'] == band
        for column, (cap, (ra_window, dec_window)) in enumerate(CAPS.items()):
            ax = fig.add_subplot(grid[row, column])
            # Deep fields can lie outside the windows of the wide survey.
            here = in_band & in_cap(catalog['RA'], cap)
            dec = np.asarray(catalog['DEC'])
            low, high = (min(dec_window[0], dec[here].min() - 1.5), max(dec_window[1], dec[here].max() + 1.5)) if here.any() \
                else dec_window
            ax.scatter([], [], s=5, c=PLAN_COLOR, linewidths=0, label=f'planned ({np.count_nonzero(in_plan)})')
            for name, shade, label in TILE_COLORS:
                shown = here & kind[name]
                total = np.count_nonzero(in_band & kind[name])
                if total:
                    ax.scatter(panel_ra(catalog['RA'][shown], cap), dec[shown], s=5, c=shade, linewidths=0,
                               rasterized=True, label=f'{label} ({total})')
            for stripe in stripes:
                if not stripe['STRIPE'].startswith(cap):
                    continue
                wanted = stripe['STRIPE'] in requested
                x0, x1 = panel_ra([stripe['RA_MIN'], stripe['RA_MAX']], cap)
                ax.add_patch(Rectangle((x0, stripe['DEC_CENTER'] - 1.4), x1 - x0, 2.8, fill=False, zorder=2,
                                       edgecolor=INK if wanted else GRAY, linewidth=1.3 if wanted else 0.4))
                ax.text(ra_window[1] - 1.0, stripe['DEC_CENTER'], stripe['STRIPE'], fontsize=7, va='center',
                        color=INK if wanted else GRAY, weight='bold' if wanted else 'normal')
            planned = in_plan & in_cap(plan['RA'], cap)
            occupied = list(zip(panel_ra(plan['RA'][planned], cap), plan['DEC'][planned]))
            if occupied:
                ax.scatter(*zip(*occupied), c=PLAN_COLOR, s=26, edgecolors='white', linewidths=0.6, zorder=4)
            for body, (ra, body_dec) in sky.items():
                x = float(panel_ra(ra, cap))
                if ra_window[0] < x < ra_window[1] and low + 0.7 < body_dec < high - 0.7:
                    moon = body.startswith('Moon')
                    ax.scatter(x, body_dec, marker='o' if moon else '*', s=90 if moon else 70, zorder=5,
                               facecolors='white' if moon else INK, edgecolors=INK, linewidths=1.0)
                    ax.annotate(body, (x, body_dec), xytext=(7, 0), textcoords='offset points', fontsize=8,
                                va='center', color=INK, zorder=5, path_effects=halo)
                    occupied += [(x - offset, body_dec) for offset in (0.0, 4.0, 8.0, 12.0)]
            # The night moves to larger RA, so there is usually room west of the first tile and east of the last one.
            for order, tile, side in (('first', plan[0], -1), ('last', plan[-1], 1)):
                if tile['FILTER'] == band and in_cap(tile['RA'], cap):
                    x, y = float(panel_ra(tile['RA'], cap)), float(tile['DEC'])
                    center = label_center(x, y, side, (ra_window[0] + 1.0, ra_window[1] - 11.0), (low, high), occupied)
                    ax.scatter(x, y, c=PLAN_COLOR, s=80, edgecolors=INK, linewidths=2.0, zorder=6)
                    ax.annotate(f'{order} tile, {ut_datetime(tile["JD"]):%H:%M} UT', (x, y), xytext=center, ha='center',
                                va='center', fontsize=8.5, weight='bold', color=INK, zorder=7,
                                arrowprops=dict(arrowstyle='-', color=INK, linewidth=1.5, shrinkA=0, shrinkB=5),
                                bbox=dict(boxstyle='round,pad=0.25', facecolor='white', edgecolor=INK, linewidth=0.9))
                    occupied += [(center[0] + offset, center[1]) for offset in np.linspace(-15.0, 15.0, 7)]
            for jd in (night.start, night.end):
                x = float(panel_ra(local_sidereal_time(jd), cap))
                if ra_window[0] < x < ra_window[1]:
                    ax.axvline(x, color=GRAY, linewidth=1.0, linestyle=(0, (6, 4)), zorder=3)
                    align = 'right' if x < ra_window[0] + 12 else 'left' if x > ra_window[1] - 12 else 'center'
                    ax.text(x, high, f'meridian {ut_datetime(jd):%H:%M} UT', fontsize=7.5, color=GRAY, ha=align, va='bottom')
            ax.set_xlim(ra_window[1], ra_window[0])
            ax.set_ylim(low, high)
            ticks = np.arange(np.ceil(ra_window[0] / 20) * 20, ra_window[1], 20)
            ax.set_xticks(ticks)
            ax.set_xticklabels([f'{tick % 360:.0f}' for tick in ticks])
            ax.set_xlabel('RA (deg)', fontsize=9, color=GRAY)
            if column == 0:
                ax.set_ylabel('DEC (deg)', fontsize=9, color=GRAY)
                ax.set_title(f'{band}: {np.count_nonzero(in_plan)} tiles', loc='left', fontsize=11, color=INK, pad=14)
            else:
                handles, labels = ax.get_legend_handles_labels()
                ax.legend(handles, labels, loc='lower right', bbox_to_anchor=(1.0, 1.06), ncol=4, fontsize=8, frameon=False,
                          markerscale=2.5, handletextpad=0.2, columnspacing=1.2, borderaxespad=0.0, labelcolor=GRAY)
            tidy(ax)

    ax = fig.add_subplot(grid[-1, :])
    ax.grid(axis='y', color=GRID, linewidth=0.8)
    ax.plot(hours, plan['AIRMASS'], color='#b5c9f9', linewidth=1.5, zorder=2)
    ax.scatter(hours, plan['AIRMASS'], c=PLAN_COLOR, s=30, edgecolors='white', linewidths=0.6, zorder=3, clip_on=False)
    up = [night.moon(jd)[1] > 0 for jd in np.linspace(night.start, night.end, 400)]
    ax.fill_between(np.linspace(*limits, 400), 0, 1, where=up, transform=ax.get_xaxis_transform(), color='#fbeec2',
                    linewidth=0, zorder=0)
    if any(up):
        ax.text(np.linspace(*limits, 400)[np.flatnonzero(up)].mean(), 0.93, 'Moon up', transform=ax.get_xaxis_transform(),
                ha='center', va='top', fontsize=8, color=GRAY)
    ax.set_xlim(*limits)
    ax.set_ylim(1.0, max(1.5, np.ceil(10 * np.max(plan['AIRMASS']) + 0.5) / 10))
    ticks = np.arange(np.ceil(limits[0]), limits[1])
    ax.set_xticks(ticks)
    ax.set_xticklabels([f'{tick % 24:.0f}:00' for tick in ticks])
    ax.set_xlabel('UT at the start of the exposure', fontsize=9, color=GRAY)
    ax.set_ylabel('Airmass', fontsize=9, color=GRAY)
    tidy(ax)

    fig.suptitle(f'IBIS plan for the night of {night.name}: {len(plan)} tiles, {ut_datetime(night.start):%H:%M} to '
                 f'{ut_datetime(night.end):%H:%M} UT' + (f' ({request})' if request else ''),
                 x=0.05, y=1 - 0.12 / fig.get_figheight(), ha='left', va='top', fontsize=13, color=INK)
    fig.savefig(path, dpi=200)
    plt.close(fig)


def bodies(night):
    """{label: (RA, DEC)} of the Moon and planets at the middle of the night."""
    vector = night.moon(night.middle)[0] @ night.precession       # from the frame of date to J2000
    moon = np.degrees(np.arctan2(vector[1], vector[0])) % 360.0, np.degrees(np.arcsin(vector[2]))
    planets = {name.capitalize(): position for name, position in night.planets().items()}
    return {f'Moon ({100 * night.moon_illumination:.0f}%)': moon, **planets}


def tidy(ax):
    ax.tick_params(labelsize=8, length=3, color='#c2c2c2', labelcolor=GRAY)
    for spine in ax.spines.values():
        spine.set_color('#c2c2c2')
        spine.set_linewidth(0.8)
