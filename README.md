# AaltoView

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.22959226.svg)](https://doi.org/10.5281/zenodo.22959226)

**Data viewer and analysis software for N-dimensional lab measurements:
netCDF scans of any number of axes as maps or curves, with loading scripts,
analysis modules and export.**

![AaltoView with measured data: Faraday loops, loading scripts, analysis modules, the run catalogue](docs/aaltoview-hero.png)

- **Any two axes as a map, any one as curves**: every other axis is held at a
  value or averaged; complex signals are averaged coherently; up/down
  (hysteresis) runs are kept apart.
- **Loading scripts correct data as it is read**: a short `.py` file
  (`load(ds, path)`). Edit it and press Reload, or drop a new one into the
  folder and press ↻ -- no restart. Maps, curves, exports and fits all see the
  corrected data.
- **Analysis modules are separate programs**: a folder with a `module.toml`,
  listed the next time the Analysis menu opens. Two are included: VNA-FMR fit
  (Kittel, standing spin waves, damping) and Spin-wave FFT (k-space,
  dispersion).
- **Find any run in a database**: AaltoFlow's run catalogue indexes every file
  in SQLite -- sample, conditions and the instrument settings stored in each
  file -- and a run found there opens in the viewer that is already running.
  AaltoView itself needs only the files.
- **Export**: PNG / PDF / SVG, `.dat` / `.csv`, Origin, or a Jupyter notebook
  that recomputes the view from the files.
- **Not tied to one technique**: any netCDF-4 file with named axes opens;
  AaltoFlow's conventions (complex pairs, up/down segments) add to that. No
  instruments needed.

Windows 10/11 · Python >= 3.11 · MIT licence · NanoSpin group, Aalto University ·
under active development

**[Install](#install-and-run)** · **[Try it without lab data](#try-it-without-lab-data)** ·
**[Loading scripts](#loading-scripts)** · **[Analysis modules](#analysis-modules)** ·
**[File format](#the-files-it-reads)** · **[AaltoFlow](https://github.com/FlashLukas/AaltoFlow)** ·
**[How to cite](#how-to-cite)**

*The image at the top is a real measurement: Faraday loops of a Bi:LuIG garnet
film measured with AaltoFlow on a magneto-optical spectrometer, and that
setup's runs in the catalogue.*

## The viewer

![a 3-D FMR cube: field against frequency at 2 um from the antenna](docs/map.png)

*A three-dimensional measurement (distance from the antenna × field × RF
frequency) shown as field against frequency, with the distance held at 2 µm: the
Kittel mode and a weaker standing spin wave. The cursor sits on the resonance;
**Row → 1D** sent the spectrum through it to the 1D plots. The screenshots
below use simulated data (see [Try it without lab data](#try-it-without-lab-data));
the image at the top is a real measurement.*

- **Files** — a data folder (day sub-folders included), newest first, with each
  measurement's axes, shape and detectors, and the selected file's header.
- **Map** — any two dimensions as X/Y. Every other dimension gets a row: hold it
  at one value (a slider showing the coordinate) or average it (all of it, or a
  range). Colour map, inverse, symmetric limits, automatic (percentile) or typed
  limits — or drag the colour bar — log, and normalise each row or column.
  **Drawing**: with more points than screen pixels, each pixel shows a block's
  average (smooth), max (keeps a one-point peak, e.g. a tone in a long
  spectrum) or min (keeps a dip); zoomed in, every point is drawn as it is.
  **Reference**: divide by (or subtract) one line, e.g. a VNA field sweep ÷ the
  highest field, where the resonance is out of the band; ÷ the median line when
  no reference was measured; or derivative-divide along X or Y. It is applied
  to the complex values, so |z| and arg z are of the ratio. Click to place a
  cursor; **Row → 1D** / **Column → 1D** send the line through it, as shown
  (referenced too).
- **1D plots** — a grey preview of the current selection. **Add current**, or
  pick a dimension, select several of its values and **Add selected** (one curve
  per value). Curves are frozen copies that remember their file, so curves from
  different measurements overlay. Normalise (peak, 0…1, first point, zero mean),
  stack as a waterfall, log Y, rename, hide, remove. **values** next to X: plot
  against a quantity MEASURED along X instead of the coordinate that was set
  (a loop against the gaussmeter's field, not the magnet current); it is held
  and averaged like the signal and kept in measured order. **Reference along** the
  "one per value of" dimension, as on the map: ÷ (or −) the curve at one value
  (the highest field), ÷ the median curve, or derivative-divide -- for the
  preview and the curves added. The view fits the visible curves.
- **Export**, from both tabs:
  | | |
  |---|---|
  | Save image | publication-style PNG / PDF / SVG (white background) |
  | Copy image / Copy data | to the clipboard (data tab-separated) |
  | Save data | `.dat` / `.csv` with Long Name / Units / Comments header rows; a map as a matrix or XYZ columns |
  | Send to Origin | into a running Origin (or starts one): worksheet + graph, or matrix + colour map |
  | Notebook | a Jupyter notebook that **recomputes** the view from the `.nc` files |
  | Analysis | the curves (1D plots) or the whole map (Map) into an **analysis module**: see below |

![spectra from two measurements overlaid](docs/curves.png)

*1D plots: the spectrum at 100 mT for every distance, added in one go with "one per
value of distance", plus the same spectrum from a separate measurement on a
different frequency grid. Each curve remembers the file it came from.*

![spin waves leaving the antenna](docs/spinwave.png)

*A complex lock-in signal shown as its real part, red-blue with symmetric limits:
spin waves travelling away from the antenna at 8 GHz. The field is one of three,
held on its slider; |z|, arg z, Re z and Im z are one click apart, and averages of
a complex signal are taken coherently.*

| | |
|---|---|
| ![normalised, stacked field sweeps](docs/curves-normalised-light.png) | ![map with every line normalised](docs/map-rows-light.png) |
| Field sweeps at 6–12 GHz, each normalised to its peak and stacked. | The same kind of map with every frequency line scaled to its own peak, so the resonance can be followed where the signal is weak. Light theme. |
| ![VNA map divided by its reference](docs/map-reference.png) | ![the same, light theme](docs/map-reference-light.png) |
| |S21| of 200 nm YIG, the field set and the frequency swept, every line ÷ the 800 mT line: the cables, amplifier and delay cancel, and the uniform mode and the weaker PSSW are left. The field steps are uneven (25 … 300 mT, then 800 mT), so every cell reaches halfway to its neighbours, as in a saved figure. | The same, light theme. |

### Up and down: hysteresis loops

An axis swept up AND down (AaltoFlow's `segments` axis, e.g. a field
0 → 100 → −100 → 100 mT) visits the same values more than once. The file says
which **run** every point is on (`<dim>_segment`, `<dim>_direction`; see
[The files it reads](#the-files-it-reads)), and the viewer keeps the runs apart
everywhere instead of folding the loop onto itself:

- **1D plots**: one line per run, each its own colour, named "up" / "down" (or
  "seg 2 down" for more than two); a run that starts where the last one stopped
  is drawn from that point, so the loop is closed as measured. A **runs**
  chooser shows every run, one run alone, or every point against its point
  number.
- **Map**: ONE run at a time (two values cannot share a cell), each drawn
  ascending — or all points by point number. The cursor and the cuts name the
  run and hold the file's own point.
- A **held** loop dimension names its run on the slider ("50 mT · seg 2 down");
  **mean of run** averages one run; an average across runs is marked
  "up and down mixed", never silently.
- **Exports**: `.dat` / `.csv` get `<x>_segment` and `<x>_direction` columns,
  Origin gets one X/Y column pair per run, the notebook recomputes the same
  split, and an analysis module receives one curve per run, labelled.
- An older file of a typed loop (no `<dim>_segment`) is split where its values
  turn back — the same rule the scan engine uses.

| | |
|---|---|
| ![a Kerr hysteresis loop, one colour per run](docs/hysteresis-loop.png) | ![FMR on the way down, log-spaced frequency](docs/hysteresis-map.png) |
| A Kerr loop, field 0 → 100 → −100 → 100 mT: the virgin run, the way down and the way up, each its own line. | FMR through the same loop on the way DOWN (one run of three), frequency log-spaced 1–20 GHz: the resonance follows the field along the magnetisation until the film switches at −30 mT. Every frequency cell is drawn at its true width. |

## Loading scripts

Some files need a correction before anything looks at them. A **loading
script** does it as the file is read: choose one in **load with** (Files
panel, above the file list) and every file you open goes through it. The map,
the 1D plots, every export, the notebook (it loads through the same script)
and the analysis modules all see the corrected data. The status line says
which script was used. **Reload** (next to the list) reads the open file
again through the chosen script, which also picks up a script you have just
edited. A script that fails shows nothing, never the previous picture or an
uncorrected file.

Scripts are `.py` files in a **`LoadingScripts/`** folder: drop one in and it
is listed. Your own go into **`%APPDATA%\AaltoView\LoadingScripts`** (the
"load with" tooltip names it); the ones in the repository's `LoadingScripts/`
ship with AaltoView. A new file is listed after a press on ↻ next to the
list. The folder's [README](LoadingScripts/README.md) has the three-line
contract. Two come with AaltoView: **TR-MOKE unfold (80 MHz laser)** and
**(100 MHz laser)**. They undo the laser's aliasing, which conjugates the
complex lock-in signal on half of the frequencies (a spatial FFT then shows a
dashed V instead of one branch).

## Analysis modules

Fits and other analyses are separate programs that the viewer sends curves to
(**1D plots → Analysis**) or whole maps (**Map → Analysis**: the map on
screen, reference applied, complex values kept). Several can be open at once,
and a busy or crashed module never takes the viewer down. A module is a folder with a
`module.toml`: drop one in and the viewer lists it (the Analysis menu looks
again each time it opens).

Loading scripts and analysis modules are ordinary Python, run with your rights:
put in only ones you trust.

Where the viewer looks (the first folder with a module of a given name wins;
later copies are skipped and logged):

1. `AALTOVIEW_HOME\AnalysisModules` -- an override, if that variable is set;
2. the checkout the viewer runs from (`uv run aaltoview`), and the checkout
   that last ran on this PC (remembered in `%LOCALAPPDATA%\AaltoView\checkout.txt`);
3. the modules **bundled inside the installed package** -- the repository's
   `AnalysisModules/` travels in the wheel, so the viewer started from AaltoFlow
   (Mission Control's Data viewer button, the measurement suite's Data tab, the
   catalogue), which is installed inside scan-core with no checkout, offers them
   too. Their packages (scipy, lmfit) are dependencies of AaltoView itself;
4. **your own folder, `%APPDATA%\AaltoView\AnalysisModules`**: drop a module in
   here, never into a `.venv`. **Analysis → Open my analysis-modules folder**
   creates and opens it.

Loading scripts are searched the same way (`...\LoadingScripts`). In a
checkout, a module dropped into `AnalysisModules/` gets its packages installed
on its first start (`uv run --all-packages`); anywhere else it starts with the
viewer's own Python, so its packages must already be there.

- **VNA-FMR fit** ([AnalysisModules/vna-fmr-fit](AnalysisModules/vna-fmr-fit/README.md)): complex
  Lorentzian for VNA data. It gives the resonance position, the linewidth
  (HWHM and FWHM, with 1σ errors), the amplitude and the mixing phase. It fits
  Re and Im together, has a fit range, several peaks, and fixed or bounded
  parameters, and exports its results as a table with one row per curve
  (`.csv`, clipboard, Origin). Its **Dispersion** tab then fits all the
  resonances with one magnetic model: γ, M_eff, in-plane uniaxial, 4- and
  6-fold anisotropy, PSSW exchange (A) and damping (α, ΔH0). It handles field
  sweeps at any angle, frequency sweeps, and angle series. A map sent to it
  arrives as one sweep per X value, along Y (X = field, Y = frequency:
  one frequency sweep per field).
- **Spin-wave FFT** ([AnalysisModules/spinwave-fft](AnalysisModules/spinwave-fft/README.md)):
  - the spatial FFT of every line of a map (e.g. lock-in vs pos_x × rf_freq),
    coherent on complex data, so waves travelling towards +x and −x are
    separated;
  - a choice of window, offset removal and zero-padding, with k in rad/µm
    or 1/µm;
  - the peaks of every line, exported as a table;
  - the dispersion fit, Kalinikos–Slavin for a stripe with Guslienko's
    effective width: μ0Ms, A, thickness, width, field and angle, each fitted
    or held.

![Spin-wave FFT: every frequency line in k-space, peaks and the fitted dispersion](docs/sw-fft.png)

*The simulated permalloy stripe, sent from the Map tab. The peaks lie on the
stripe's dispersion, and the fit gives back μ0Ms and the width; the tests check
that against the numbers the data was made from.*

![VNA-FMR fit: four field sweeps fitted](docs/fmr-fit.png)

*The simulated field sweeps at 6–12 GHz, sent from 1D plots and fitted with
**Fit all**. The resonance fields and widths agree with the Kittel formula the
data was made from; the tests check that.*

**Case study:** [FMR with standing spin waves, background removed, three
fits → all](docs/CASE_STUDY_FMR_PSSW.md). It works through 200 nm YIG measured
with a VNA:

- divide by a reference line to remove the cables;
- fit the uniform mode + PSSW 1–4 on three sweeps by hand;
- let the dispersion predict, bound and fit the other nine;
- end with one exchange stiffness.

It is reproduced by `tools/case_study_fmr_pssw.py`, and every number is
checked against the truth the data was made from.

Writing a new module: [docs/ANALYSIS_MODULES.md](docs/ANALYSIS_MODULES.md)
(`tools/new_analysis_module.py` sets one up).

## Install and run

```bash
git clone https://github.com/FlashLukas/AaltoView.git
cd AaltoView
uv sync --extra gui                  # add --extra origin for "Send to Origin"
uv run aaltoview             # or: uv run aaltoview path\to\scan.nc --folder D:\data
```

`uv` brings its own Python (3.11 or newer). Analysis modules install their own
packages the first time they start (`uv sync --all-packages --extra gui` does all
of them at once). The `origin` extra installs
OriginLab's `originpro` package and works on Windows with Origin 2021 or newer
installed; without it, every other export still works.

It starts in the folder you used last time (or the AaltoFlow suite's data
directory, if the suite is installed on the same PC).

**The run catalogue.** AaltoFlow keeps an index of every run in the data
folder (`catalogue.sqlite`, rebuilt from the files at any time; its Catalogue
tab or `apps/catalogue.py`). Search it by sample, date, axes, conditions or the
instrument settings stored in each file; double-click a run to open it here.

**One window.** Opening a file from AaltoFlow's catalogue, or with
`aaltoview file.nc`, while a viewer is already running loads it in that window
and brings it to the front (about half a second, against several seconds for a
new viewer). Use `--new-window` to force a second one. A start without a file
(the launcher's Data viewer button) still opens a new window.

## Try it without lab data

```bash
uv run python tools/make_demo_data.py demo_data     # thirteen simulated measurements
uv run aaltoview --folder demo_data
```

The simulated measurements are a permalloy-like film: the Kittel mode
f = γ/2π·√(B(B + μ0Ms)), a weaker perpendicular standing spin wave, a linewidth
growing with frequency, detection phase and noise. They are a field × frequency
map, a distance × field × frequency cube, a spin-wave image at 8 GHz for three
fields, and field sweeps at four frequencies. Further files cover the
analysis modules:
- an anisotropic film measured at 36 in-plane angles;
- VNA sweeps with a cable background;
- 200 nm YIG with four standing spin waves, both as field sweeps and as VNA
  sweeps;
- a spin-wave line scan along a permalloy stripe;
- a Kerr hysteresis loop, the same loop against a log-spaced frequency (FMR),
  and an older-style file of a typed loop without the segment coordinates.

`tools/render_docs.py` regenerates them and every screenshot above.

## Without the window

Everything except the window is plain Python and can be used in a script or a
notebook:

```python
from aaltoview.data import load
from aaltoview.view import Slice
from aaltoview import export as E

ds = load("demo_data/2026-09-15/101530_fmr_distance_cube.nc").load()

# a map: field x frequency, 2 um from the antenna (distance index 1)
sel = E.Selection("lockin", x="field", y="rf_freq", slices={"distance": Slice("at", 1)})
m, _ = E.make_map(ds, sel, E.MapStyle(cmap="magma"))
E.save_figure(E.figure_map(m), "map.png")

# one spectrum per distance at 100 mT (field index 40), peak-normalised, to a file
curves = E.curves_along(ds, E.Selection("lockin", x="rf_freq",
                                        slices={"field": Slice("at", 40)}),
                        "distance", range(4))
E.write_curves("curves.dat", curves, norm="peak")
```

## The files it reads

netCDF-4 (HDF5), one variable per detector, named coordinates with a `units`
attribute. Only named dimensions are required; the conventions of the
AaltoFlow scan engine below are used when present:

- a complex detector is stored as `<name>_real` + `<name>_imag` (attributes
  `complex_pair` / `complex_part`), because a native complex netCDF variable is
  not readable by MATLAB or Igor; the viewer recombines it and averages it
  **coherently** (the complex mean first, then |z| or arg z);
- dataset attributes `name`, `comment`, `dims` (outer → inner), `n_points`,
  `seconds`, `recipe_json`;
- autosaves are named `<YYYY-MM-DD>/<HHMMSS>_<name>.nc`, which is where the
  "measured" time in the file list comes from;
- an axis that goes up AND down keeps its values as visited (not unique, not
  monotonic) plus `<dim>_segment` (int32, the run, 0 = first) and
  `<dim>_direction` (int8, +1 / −1) along it, and the attributes
  `segments_json` / `segment_source` / `n_segments` on `<dim>`. Run k is
  `ds.isel(<dim>=np.flatnonzero(ds["<dim>_segment"] == k))` — use `isel`, never
  `sel`, on such a dimension. `aaltoview.segments.segments_of(ds, dim)` reads
  them (and splits an older file at its reversals). The contract is
  AaltoFlow's `docs/DEVELOPER_NOTES.md` section 4l.

**Your own files.** Anything that writes netCDF-4 works; with xarray:

```python
import numpy as np
import xarray as xr

field = np.linspace(-100, 100, 81)           # mT
freq = np.linspace(2, 12, 101)               # GHz
signal = np.random.default_rng(0).normal(size=(field.size, freq.size))

ds = xr.Dataset(
    {"signal": (("field", "freq"), signal, {"units": "V"})},
    coords={"field": ("field", field, {"units": "mT"}),
            "freq": ("freq", freq, {"units": "GHz"})},
    attrs={"name": "my measurement"},
)
ds.to_netcdf("my_measurement.nc", engine="h5netcdf")   # netCDF-4 (HDF5)
```

Put the file in the data folder (or use **Open file...**): it is listed with
its name, axes and detector, and opens as a field × frequency map.

**File size.** The viewer reads the whole file into memory when it opens it
(it does not keep the file open, so a running scan can go on writing next to
it). A file is practical up to a good fraction of the PC's RAM; a 2-D image
detector over several scan axes can get there quickly.

## Not yet

TR-MOKE corrections beyond the unfold scripts: the harmonic, the amplitude
correction file and phase autocorrection. Only tested on Windows.

## Tests

```bash
uv run pytest -q                              # viewer + modules, offline, GUI offscreen
uv run python tools/render_docs.py            # refresh the screenshots in docs/
uv run --all-packages python tools/case_study_fmr_pssw.py   # and the case study's
$env:AALTOVIEW_TEST_ORIGIN = "1"; uv run pytest -q -k origin    # also pushes into Origin
```

## How to cite

If you publish scientific work with data analysed or plotted using AaltoView, we
would be grateful for a citation. [`CITATION.cff`](CITATION.cff) has the details
(GitHub's "Cite this repository" button gives it as BibTeX or APA); in short:

> L. Flajšman, *AaltoView: a viewer for N-dimensional measurement data*,
> NanoSpin group, Aalto University, https://github.com/FlashLukas/AaltoView,
> doi:10.5281/zenodo.22959226

DOI: [10.5281/zenodo.22959226](https://doi.org/10.5281/zenodo.22959226) (always the latest version; Zenodo lists the DOI of each
release too).

## Acknowledgments

This work was supported by the Research Council of Finland (formerly the Academy
of Finland), fellowship project no. 376211.

## Credits and licence

AaltoView was developed by Lukáš Flajšman in the NanoSpin group, Aalto
University, as the data viewer of [AaltoFlow](https://github.com/FlashLukas/AaltoFlow).
It is the Python successor of the LabVIEW viewer AaltoView, whose name it
carries again (it was `trmoke-dataviewer` until 2026-09-24). As in AaltoFlow,
most of the code was written with an AI coding assistant (Claude Code) and
reviewed by the developer; the fits are
checked by tests against the numbers the data was made from.
The copyright is held by Aalto University.

MIT -- see [LICENSE](LICENSE).
