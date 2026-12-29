# Map puzzle maker (browser version)

**Live:** https://gooodufo.github.io/map-puzzle-maker/

Turns a geoBoundaries country into a printable puzzle plate, with every step running
locally in the browser. The Python pipeline (`py/extrude_map.py`, `py/verify_plate.py`)
runs in Pyodide inside a web worker.

## Run it

```bash
cd web && python3 -m http.server 8642
```

Then open http://127.0.0.1:8642. The page is usable once the Python runtime and the
geometry libraries are in (about 15 MB from jsDelivr on the first visit). The 3D build
libraries (another 13 MB) download in the background meanwhile and install while you look
at the layout. The browser caches all of it, so later visits start in a few seconds.

To host it, copy the `web/` folder to any static host, such as GitHub Pages. No server
code is needed.

## Files

| File | What it does |
| --- | --- |
| `index.html`, `style.css`, `app.js` | The interface: the four steps, the clickable layout preview, the 3D viewer and the check table. |
| `countries.json` | Country names and the levels each has, built from geoBoundaries' `releaseData/geoBoundariesOpen-meta.csv`. It's bundled because the geoboundaries.org API is often down. |
| `worker.js` | Loads Pyodide and runs the pipeline off the main thread. Boots with the core packages only (`py/boot.json`); the build ones are prefetched and installed later. |
| `py/boot.json` | Which Pyodide packages the page needs to start (`core`) and which only the build needs (`build`, `wheels`). |
| `vendor/` | The trimesh wheel, self-hosted so the build doesn't depend on a PyPI lookup (checked against PyPI's sha256). |
| `tools/` | Node test harness: `bench.mjs` times every stage and can dump the built tiles for before/after comparison, `profile.mjs` profiles one call, `packrace.mjs` races two packers, `splitcheck.mjs` splits a map over several files and checks every piece is on its bed, `serve.mjs` is a tiny static server. Run `npm i` there first. |
| `py/webapp.py` | The browser glue: name matching, merges, filling holes, dropping islands, moving far parts, then building and checking the plate. |
| `py/nest.py` | The optimized arrangement's packer: finds the largest shared scale at which every piece fits on the bed. |
| `py/split.py` | Shares a big map between several beds in real positions. |
| `py/extrude_map.py`, `py/verify_plate.py` | Copies of the desktop scripts. Run `./sync.sh` after changing the originals in the project root. |

## Notes

- **Printer presets** in `app.js` (`PRINTERS`) are the makers' published bed sizes (X × Y). The map is fitted to the bed minus the edge margin. On a rectangular bed it may be laid out sideways when that prints bigger; the page tells you to rotate it 90° in the slicer.
- **Arrangements:** *Map* keeps pieces in their real positions. *Optimized* cuts the tiles at their true positions, so they still mate, then rotates and packs each physical piece across the bed at the largest scale that fits. Every loose piece carries its region's name, and the assembled map ends up larger than the bed.
- **Split over several files:** *Split over* prints the map as 2 to 6 plates at one shared scale, so tiles from different files still mate. With *Map*, `py/split.py` finds the largest scale at which that many bed-sized windows cover the map, keeps each file one compact chunk, and moves far-off regions (Alaska, Hawaii) to a bed with room. With *Optimized*, the packer fills all the beds at once. The page suggests three optimized files for countries over 1.8 million km² on beds up to 240 mm, or for any map with three or more tiles too small to print, when that makes the pieces at least 25% bigger.
- **Far-apart regions:** groups more than 3 degrees apart are each drawn at their own latitude's width when the map's shared factor would be over 10% off. Without that, Alaska came out twice as wide as it is. A single country that spans too much latitude for one factor (Canada, Russia, Greenland) is drawn in Lambert azimuthal equal-area instead.
- **Huge files:** over 40 MB, the page takes geoBoundaries' own simplified copy (Canada's full file is 648 MB, and a browser can't hold more than about 512 MB as text). Very heavy maps also lose detail finer than 0.01 mm, and specks under 0.005 mm², when they load.
- **Removing pieces:** click any piece to remove it, whatever its size. Removed pieces are listed under Layout so they can be added back, and settings changes keep them removed.
- **Speed:** the merged, projected regions are cached between clicks, so a click or a settings change only redoes the layout. Packing runs in short slices: the first result shows in about a second, then it keeps improving between clicks for up to 25 seconds. Every packing found is kept. Removing a piece reuses the current packing at the same scale, so it's instant. Putting a piece back, or an island that now passes the size check, is fitted into the free space.
- **gbOpen** files load straight from GitHub. **gbHumanitarian** and **gbAuthoritative** aren't on GitHub's main branch, so they go through the geoBoundaries API and fail when it's down.
- **Publishing:** this folder is its own git repo ([GoooDUFO/map-puzzle-maker](https://github.com/GoooDUFO/map-puzzle-maker)). GitHub Pages serves `main` from the root. To update the site, bump the `?v=` tags in `index.html` and `app.js` (so browsers don't keep the old files for up to 10 minutes), then push to `main`.
