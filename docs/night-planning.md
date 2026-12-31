# Planning a night of IBIS

`planning/make_ibis_plan.py` makes the plan for one or more nights with DECam. It is the
Python version of `dstrategy_ibis.pro` in the "observing" repository. Run
`git pull` first, so that the tile file includes last night's results.

```sh
python planning/make_ibis_plan.py --night 2026-12-15B --filter M490
python planning/make_ibis_plan.py --night 2027-01-05 --filter M517 --stripes SGC-6 SGC-7
python planning/make_ibis_plan.py --night 2027-01-05 --filter M517 --stripes Y1 --fill
python planning/make_ibis_plan.py --night 2027-01-05 2027-01-06A --filter M464 --prioritize year
```

`--night` is the local date of the evening. The night is the time with the Sun
at least 15 degrees below the horizon. A letter after the date selects part of it:

| Letter | Part of the night |
|---|---|
| `A` | first half |
| `B` | second half |
| `C` | second half, starting an hour early |
| `D` | first half, ending an hour late |

`python planning/make_ibis_plan.py --help` lists all options. The code needs numpy, astropy
and matplotlib (`requirements.txt`) and downloads nothing.

## Files

All files go to `json/`. `--prefix` changes the name.

| File | Content |
|---|---|
| `DATE-FILTER.json` | the plan for decbot, in the same format as before |
| `DATE-FILTER-pointing.json` | one 35 s exposure at the first tile, to check the pointing |
| `DATE-FILTER.ecsv` | the plan as a table to read, with units and a description of each column |
| `DATE-FILTER.fits` | the same table |
| `DATE-FILTER.pdf` | sky maps with the planned tiles in blue, the first and last one labeled, and airmass against time |

## Which tiles

The tiles of the program are those with `IN_IBIS=1` and `IN_HSC=0` in
`obstatus/ibis-tiles.ecsv`. A tile is finished when it is `DONE` with at least 75%
of `EFFTIME_GOAL` (`--min-frac`, or `--min-time` for a time in seconds). Tiles with
`PRIORITY` 0 are never planned.

These options select tiles, as in `make_cfht_targets.py`:

- `--stripes SGC-6 NGC-7` takes the tiles centered within the RA and DEC limits
  tabulated in `obstatus/desi2-stripes.ecsv`. `Y1` stands for all stripes of
  year 1, `Y2` for year 2, and so on. The DEC limits of neighboring stripes
  overlap, so a tile can belong to two stripes. A stripe's own tiles give 80 to 94%
  of the full number of exposures inside its limits; the rest comes from tiles
  centered outside them.
- `--ra MIN MAX`, `--dec MIN MAX` and `--names FILE` select by position or by name.
- `--non-overlapping` keeps the tiles of one night from overlapping in the same
  filter, for the most area. `--avoid-done` also avoids finished tiles.

A selection may not last all night. Time without any tile to observe is
reported. `--fill` uses other tiles of the program whenever none of the selected
ones is close to its design LST.

`--prioritize year` puts the stripes in the order of their DESI Run 2 year and
always fills the night. The other schemes are those of the IDL code.

## How a night is filled

1. Every tile still to be observed gets a design LST. The dark time of the nights
   in `obstatus/ibis-dates.txt` is cut into as many equal slots as there are
   tiles, and the tiles are assigned to the slots so that their total airmass is as low
   as possible. The selection for tonight plays no role here. Deep tiles are designed
   for the meridian.
2. At each step of the night, a tile can be observed if its airmass is at most 2.1
   (`--max-airmass`), it is at least 40 degrees from the Moon (`--moon-sep`) or
   the Moon is down, and it is more than 1.2 degrees from Venus, Mars, Jupiter, Saturn
   and Uranus (`--planet-avoid`).
3. Of those within 10 degrees of their design LST (`--lmst-window`; 75 for deep
   tiles), the plan takes the one with the highest `PRIORITY`, and at equal priority
   the one at the lowest airmass. If none is that close, any design LST will do.
4. Time moves on by the requested effective time divided by the survey speed
   (`--speed`), plus 35 s (`--overhead`).

The requested effective time is what is missing to `EFFTIME_GOAL`, and at least 110 s
(`--floor-time`). No exposure is longer than 800 s (`--exptime`).

decbot skips tiles whose planned time has passed, and goes on to the next tile when it is
early. In poor conditions it therefore skips part of the plan. In conditions better
than `--speed` it runs out of tiles before the end of the night, so choose a speed
at the high end of what you expect.

`ibis-dates.txt` holds nominal nights near new Moon over one year. Replace them with the
scheduled nights when these are known; half nights (`A`, `B`) work there too.

## Coming from dstrategy_ibis.pro

| IDL | Python | Default (IDL default if different) |
|---|---|---|
| `datestr` | `--night` | today |
| `filterlist` | `--filter` | none, must be given (all five) |
| `survey` | `--survey` | `wide` |
| `outfile` | `--prefix` | `DATE-FILTER` (`DATE-wide`) |
| `minfrac` | `--min-frac` | 0.75 (0.60) |
| `mintime` | `--min-time` | not used |
| `exptime` | `--exptime` | 800 s (500 s) |
| `speed` | `--speed` | 1.2 (1.0) |
| `deadtime` | `--overhead` | 35 s |
| `floortime` | `--floor-time` | 110 s |
| `moonsep` | `--moon-sep` | 40 deg |
| `maxair` | `--max-airmass` | 2.1 |
| `max_dlst` | `--lmst-window` | 10 deg, deep 75 deg |
| `twilim` | `--twilight` | 15 deg |
| `decrange` | `--dec` | all |
| `prioritize`, `/redder` | `--prioritize` | none |
| `/pointing` | on; `--no-pointing` turns it off | (off) |

What differs on purpose:

- When no tile was left near its design LST, the IDL code repeated finished tiles, or stopped
  if there were none. The Python code takes unfinished tiles at any design LST, and
  otherwise reports the empty time. To repeat finished tiles, raise `--min-frac` or `--min-time`.
- Design LSTs come from the tiles still to be observed. The IDL code used all wide tiles,
  finished or not.
- The distance from the Moon matters only while the Moon is above -5 degrees altitude.
- Tiles near a planet are left out. The IDL code gave them priority 0 and could still
  choose them. Venus is new in the list.
- The minimum request and the longest exposure count in the timing of the plan.
- Tile coordinates are precessed to the date, which changed airmasses by less than 0.005 in recent plans.
- Existing files are replaced only with `--overwrite`, and there is no `.eps` file.

For 16 nights from February to December 2026, planned again from the tile file of
that day with the settings of `json/zz`, both codes give the same number of tiles to within
3 and the same mean airmass to within 0.013, with 71 to 91% of the tiles in common.

## Tests

```sh
python -m unittest discover -v
```
