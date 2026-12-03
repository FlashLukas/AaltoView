"""The data viewer's window, offscreen: the things that are easy to break.

The arithmetic and the files are tested in test_export.py. Here: the
file list opens a file, the controls follow the data, a cut on the map lands in
1D plots, "Add selected" makes one curve per value, and the exports produce
files from what is on screen.
"""

import os

import numpy as np
import pytest
import xarray as xr

pytest.importorskip("PySide6")
pytest.importorskip("pyqtgraph")
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6 import QtCore, QtWidgets  # noqa: E402


def _cube() -> xr.Dataset:
    f = np.array([1.0, 2.0, 3.0, 4.0])
    y = np.array([0.0, 10.0, 20.0])
    x = np.array([0.0, 1.0])
    vals = f[:, None, None] * 100 + y[None, :, None] + x[None, None, :]
    return xr.Dataset(
        {"kerr": (("freq", "y", "x"), vals, {"units": "mdeg"}),
         "refl": (("freq", "y", "x"), vals * 0 + 1.0, {"units": "V"})},
        coords={"freq": ("freq", f, {"units": "GHz"}),
                "y": ("y", y, {"units": "um"}),
                "x": ("x", x, {"units": "um"})},
        attrs={"name": "cube", "dims": "freq,y,x"})


@pytest.fixture
def viewer(tmp_path):
    from aaltoview.apps import viewer as VW
    VW.configure_pyqtgraph()
    QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    day = tmp_path / "data" / "2026-09-16"
    day.mkdir(parents=True)
    _cube().to_netcdf(day / "120000_cube.nc", engine="h5netcdf")
    w = VW.ViewerWidget(tmp_path / "data")
    w.browser.refresh()
    yield w
    w.close()


def _open_first(viewer):
    item = viewer.browser.tree.topLevelItem(0)
    viewer.browser._activated(item)


def test_the_folder_is_listed_and_a_double_click_opens_the_file(viewer):
    assert viewer.browser.tree.topLevelItemCount() == 1
    item = viewer.browser.tree.topLevelItem(0)
    assert item.text(1) == "2026-09-16 12:00:00"
    viewer.browser._show_header(item)
    assert "freq  (4)" in viewer.browser.info.toPlainText()
    _open_first(viewer)
    assert viewer.ds is not None and viewer.path.name == "120000_cube.nc"


def test_the_map_controls_are_built_from_the_file(viewer):
    _open_first(viewer)
    c = viewer.map.controls
    assert (c.x_combo.currentText(), c.y_combo.currentText()) == ("x", "y")
    assert [r.dim for r in c.rows] == ["freq"]
    c.rows[0].slider.setValue(2)
    assert viewer.map._map.z[0].tolist() == [300.0, 301.0]
    c.x_combo.setCurrentText("freq")                     # a different question
    assert [r.dim for r in c.rows] == ["x"]
    assert viewer.map._map.z.shape == (3, 4)


def test_switching_detector_keeps_the_chosen_axes(viewer):
    _open_first(viewer)
    c = viewer.map.controls
    c.x_combo.setCurrentText("freq")
    c.y_combo.setCurrentText("x")
    c.det_combo.setCurrentText("refl")
    assert (c.x_combo.currentText(), c.y_combo.currentText()) == ("freq", "x")


def test_a_cut_through_the_cursor_lands_in_1d_plots(viewer):
    _open_first(viewer)
    m = viewer.map
    m.controls.rows[0].slider.setValue(1)                 # freq = 2 GHz
    m._place_cursor(1, 2)                                 # x = 1, y = 20
    m._cut("row")
    m._cut("column")
    row, col = viewer.lines.curves
    assert row.y.tolist() == [220.0, 221.0]               # along x at y = 20
    assert col.y.tolist() == [201.0, 211.0, 221.0]        # along y at x = 1
    assert row.label == "freq = 2 GHz, y = 20 um"
    assert viewer.lines.table.topLevelItemCount() == 2


def test_add_selected_makes_one_curve_per_value(viewer):
    _open_first(viewer)
    lines = viewer.lines
    lines.controls.x_combo.setCurrentText("y")
    lines.along_combo.setCurrentText("freq")
    assert lines.values.count() == 4
    for i in (0, 3):
        lines.values.item(i).setSelected(True)
    lines.add_selected()
    assert [c.label for c in lines.curves] == ["freq = 1 GHz, x = 0 um",
                                               "freq = 4 GHz, x = 0 um"]
    # untick one: it leaves the plot and the export
    item = lines.table.topLevelItem(0)
    from PySide6 import QtCore
    item.setCheckState(0, QtCore.Qt.Unchecked)
    assert [c.visible for c in lines.curves] == [False, True]
    assert len(lines._items) == 1


def test_exports_write_what_is_on_screen(viewer, tmp_path):
    _open_first(viewer)
    viewer.map.controls.rows[0].mode.setCurrentText("mean all")
    p = viewer.map.write_data(tmp_path / "m.dat", "matrix")
    rows = p.read_text(encoding="utf-8").splitlines()
    assert rows[1].split("\t")[1:] == ["250.0", "251.0"]  # the mean over freq
    kw = viewer.map.notebook_kwargs()
    assert kw["m"].source.endswith("120000_cube.nc")

    viewer.lines.add_current()
    viewer.lines.norm_combo.setCurrentIndex(list(
        __import__("aaltoview.export", fromlist=["NORMS"]).NORMS).index("peak"))
    p = viewer.lines.write_data(tmp_path / "c.csv", "columns")
    last = p.read_text(encoding="utf-8").splitlines()[-1]
    assert last.split(",")[1] == "1.0"
    fig = viewer.lines.figure()
    assert fig.axes[0].get_lines()


def test_exporting_nothing_says_so_instead_of_raising(viewer):
    viewer.lines.copy_data()
    assert "no curves yet" in viewer.lines.status.text()


def test_a_one_dimensional_scan_opens_on_1d_plots(viewer, tmp_path):
    ds = xr.Dataset({"r": (("field",), np.arange(5.0))},
                    coords={"field": ("field", np.linspace(0, 40, 5), {"units": "mT"})})
    viewer.set_dataset(ds, tmp_path / "line.nc")
    assert viewer.tabs.currentWidget() is viewer.lines
    assert "one dimension" in viewer.map.status.text()


def test_dragging_the_colour_bar_stays_on_the_scale_of_the_data(tmp_path):
    """pyqtgraph rounds dragged levels to multiples of `rounding` (default 1):
    on a 0.004..0.014 V map one nudge of a handle threw the range out to whole
    volts (found on the rig, 2026-09-24)."""
    from aaltoview.apps import viewer as VW
    VW.configure_pyqtgraph()
    QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    day = tmp_path / "data" / "2026-09-24"
    day.mkdir(parents=True)
    ds = _cube()
    ds["kerr"] = ds["kerr"] * 1e-5 + 0.004            # ~0.005 .. 0.008
    ds.to_netcdf(day / "120000_small.nc", engine="h5netcdf")
    w = VW.ViewerWidget(tmp_path / "data")
    try:
        w.browser.refresh()
        _open_first(w)
        lo, hi = w.map.cbar.levels()
        w.map.cbar.region.setRegion((70, 191))        # nudge the lower handle (rest: 63)
        w.map.cbar._regionChanged()                   # release
        new_lo, new_hi = w.map.cbar.levels()
        assert lo < new_lo < hi and new_hi == pytest.approx(hi, rel=1e-3)
        assert not w.map.auto.isChecked()
    finally:
        w.close()


def test_the_viewer_has_its_own_window_icon():
    """It had none: the suite's apply_window_icon never reached this repo, so the
    viewer showed up as a generic Python window (found 2026-09-24)."""
    from aaltoview.apps import theme
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    assert theme.ICON_FILE.exists()
    # well-formed XML: a "--" inside an SVG comment makes Qt drop the whole
    # file SILENTLY -- the icon is simply null (it happened while writing this)
    import xml.etree.ElementTree as ET
    ET.parse(theme.ICON_FILE)
    theme.apply_window_icon(app)
    assert not app.windowIcon().isNull()
    assert not app.windowIcon().pixmap(32, 32).isNull()   # the SVG actually renders


# ───────────────────── deep clean 2026-09-28: proven bugs ─────────────────────

def test_a_new_file_of_the_same_shape_shows_its_own_coordinates(viewer, tmp_path):
    """Opening a second scan with the same dims and sizes kept the rows of the
    first one -- INCLUDING their coordinate values. The map showed the new
    file's 6 GHz slice while its row still said "1 GHz", and the 1D value list
    offered the old frequencies."""
    _open_first(viewer)
    ds2 = _cube().assign_coords(freq=("freq", [6.0, 7.0, 8.0, 9.0], {"units": "GHz"}))
    viewer.set_dataset(ds2, tmp_path / "second.nc")
    row = viewer.map.controls.rows[0]
    assert row.value.text() == "6 GHz"
    lines = viewer.lines
    lines.controls.x_combo.setCurrentText("y")
    lines.along_combo.setCurrentText("freq")
    assert lines.values.item(0).text() == "freq = 6 GHz"


def test_the_complex_part_choice_follows_the_detector(viewer, tmp_path):
    """The |z| / arg / Re / Im chooser was shown or hidden only when the dims
    changed. A real detector followed by a complex one with the same dims left
    it hidden, so the phase of that detector could not be chosen."""
    _open_first(viewer)                                   # real detectors only
    c = viewer.map.controls
    assert c.part_combo.isHidden()
    z = _cube()["kerr"].values * (1 + 1j)
    ds2 = xr.Dataset({"s_real": (("freq", "y", "x"), z.real,
                                 {"complex_pair": "s", "complex_part": "real"}),
                      "s_imag": (("freq", "y", "x"), z.imag,
                                 {"complex_pair": "s", "complex_part": "imag"})},
                     coords=_cube().coords)
    viewer.set_dataset(ds2, tmp_path / "complex.nc")
    assert c.det_combo.currentText() == "s"
    assert not c.part_combo.isHidden()


def test_the_map_divided_by_a_reference_line(viewer):
    """Reference = one Y line, picked from its values or at the cursor; the
    values of the axis follow the axis; the 1D cuts are the referenced lines."""
    _open_first(viewer)                                   # x, y; freq held at 1 GHz
    m = viewer.map
    m.ref_combo.setCurrentIndex(m.ref_combo.findData("row"))
    assert not m.ref_value.isHidden() and not m.ref_op.isHidden()
    assert m.ref_value.currentText() == "20 um"           # the last value by default
    np.testing.assert_allclose(m._map.z, [[100 / 120, 101 / 121], [110 / 120, 111 / 121],
                                          [1.0, 1.0]])
    assert m._map.z_name == "kerr (÷ y = 20 um)" and m._map.z_unit == ""
    m._place_cursor(0, 0)
    m._ref_at_cursor()
    assert m.ref_value.currentText() == "0 um"
    m.ref_op.setCurrentIndex(m.ref_op.findData("subtract"))
    np.testing.assert_allclose(m._map.z, [[0, 0], [10, 10], [20, 20]])
    m._cut("row")                                         # through y = 0 um
    c = viewer.lines.curves[-1]
    assert c.y.tolist() == [0.0, 0.0]                     # the map's row, referenced
    assert c.label == "freq = 1 GHz, y = 0 um (− y = 0 um)"
    m._place_cursor(1, 2)
    m._cut("column")                                      # along y at x = 1
    assert viewer.lines.curves[-1].y.tolist() == [0.0, 10.0, 20.0]
    m.controls.x_combo.setCurrentText("freq")             # the Y axis is now x...
    m.controls.y_combo.setCurrentText("y")
    assert m.ref_value.count() == 3
    m.ref_combo.setCurrentIndex(m.ref_combo.findData("dd_x"))
    assert m.ref_op.isHidden() and m.ref_value.isHidden()
    assert m._map.z_unit == "1/GHz"


def test_1d_curves_divided_by_the_curve_at_another_value(viewer):
    """The 1D reference: the same selection at another value of the 'one per
    value of' dim -- on the preview and on the curves added."""
    _open_first(viewer)
    lines = viewer.lines
    lines.controls.x_combo.setCurrentText("freq")        # along freq, one per y
    lines.along_combo.setCurrentText("y")
    lines.ref_combo.setCurrentIndex(lines.ref_combo.findData("row"))
    assert lines.ref_value.currentText() == "20 um"       # the last value
    for i in range(lines.values.count()):
        lines.values.item(i).setSelected(True)
    lines.add_selected()
    f = np.array([1.0, 2.0, 3.0, 4.0])
    for c, yv in zip(lines.curves, (0.0, 10.0, 20.0)):
        np.testing.assert_allclose(c.y, (f * 100 + yv) / (f * 100 + 20))   # x = 0 held
    assert lines.curves[0].label.endswith("(÷ y = 20 um)")
    np.testing.assert_allclose(lines.preview.yData, lines.curves[0].y)  # preview at y = 0


def test_the_1d_view_fits_the_visible_curves(viewer):
    """A curve on another scale added, then hidden: the view follows what is
    visible, and the preview does not stretch it when curves are shown."""
    _open_first(viewer)
    lines = viewer.lines
    lines.controls.x_combo.setCurrentText("freq")
    lines.add_current()                                   # 100 ... 400 mdeg
    lines.plot.vb.setRange(yRange=(-5000, 5000))          # the operator zoomed out
    lines.ref_combo.setCurrentIndex(lines.ref_combo.findData("row"))
    lines.add_current()                                   # ~0.8 ... 0.95
    lines.table.topLevelItem(0).setCheckState(0, QtCore.Qt.Unchecked)
    lo, hi = lines.plot.vb.viewRange()[1]
    assert -0.5 < lo < 0.9 and 0.9 < hi < 1.5, (lo, hi)


def test_a_curve_divided_by_itself_does_not_freeze_the_plot(viewer):
    """The reference curve itself is 1 +- 1e-16: the view fitted to that and
    pyqtgraph's tick loop never ended (the viewer froze). The view keeps a
    sane height, and painting it finishes."""
    _open_first(viewer)
    lines = viewer.lines
    lines.controls.x_combo.setCurrentText("freq")
    lines.along_combo.setCurrentText("y")
    lines.ref_combo.setCurrentIndex(lines.ref_combo.findData("row"))   # y = 20 um
    next(r for r in lines.controls.rows if r.dim == "y").slider.setValue(2)
    assert np.allclose(lines.preview.yData, 1.0)
    lo, hi = lines.plot.vb.viewRange()[1]
    assert hi - lo >= 1e-6
    lines.add_current()
    lo, hi = lines.plot.vb.viewRange()[1]
    assert hi - lo >= 1e-6
    lines.glw.grab()                                      # paints the axes


def test_a_long_noisy_sweep_paints_fast(viewer, tmp_path):
    """arg of a difference jumps +-pi at every point: antialiased (or dashed),
    16001 such points took Qt 8-14 s per repaint and the window froze. Long
    curves -- the preview and the added ones -- are drawn without it."""
    import time
    rng = np.random.default_rng(0)
    f = np.linspace(2.0, 18.0, 16001)
    z = rng.normal(size=(2, f.size)) + 1j * rng.normal(size=(2, f.size))
    ds = xr.Dataset({"s_real": (("field", "freq"), z.real,
                                {"complex_pair": "s", "complex_part": "real"}),
                     "s_imag": (("field", "freq"), z.imag,
                                {"complex_pair": "s", "complex_part": "imag"})},
                    coords={"field": ("field", [0.0, 800.0]), "freq": ("freq", f)})
    viewer.set_dataset(ds, tmp_path / "noisy.nc")
    viewer.resize(1400, 900)
    lines = viewer.lines
    lines.controls.x_combo.setCurrentText("freq")
    lines.controls.part_combo.setCurrentText("arg z")
    lines.add_current()
    assert not lines.preview.opts["antialias"] and not lines._items[0].opts["antialias"]
    t = time.perf_counter()
    lines.glw.grab()
    assert time.perf_counter() - t < 2.0
    lines.plot.vb.setRange(xRange=(10.0, 10.2), padding=0)   # zoomed in: all drawn
    t = time.perf_counter()
    lines.glw.grab()
    assert time.perf_counter() - t < 2.0


def test_a_long_sweep_is_fitted_whole_after_switching_x(viewer, tmp_path):
    """Blue Box, 2026-11-10: a 2048-point S11 sweep, 9 kHz .. 3 GHz, opened at
    0 .. 0.22 GHz and View All widened it by a sliver only. The preview had
    been drawn along the supply current (+-0.2 A) first; a curve clipped to
    that view reports only the clipped points as its bounds, so every fit
    grew from what was already on screen."""
    f = np.linspace(9e-6, 3.0, 2048)
    cur = np.array([-0.2, 0.0, 0.2])
    ds = xr.Dataset({"s": (("current", "freq"), cur[:, None] + np.sin(4 * f)[None, :])},
                    coords={"current": ("current", cur, {"units": "A"}),
                            "freq": ("freq", f, {"units": "GHz"})})
    viewer.set_dataset(ds, tmp_path / "sweep.nc")
    viewer.resize(1400, 900)
    lines = viewer.lines
    lines.controls.x_combo.setCurrentText("current")     # drawn along +-0.2 A first
    lines.glw.grab()
    lines.controls.x_combo.setCurrentText("freq")
    lines.glw.grab()
    lo, hi = lines.plot.vb.viewRange()[0]
    assert lo <= 0.01 and hi >= 2.99, (lo, hi)
    lines.plot.vb.setRange(xRange=(0.0, 0.2), padding=0)  # zoomed in, then View All
    lines.glw.grab()
    lines.plot.vb.autoRange()
    lo, hi = lines.plot.vb.viewRange()[0]
    assert lo <= 0.01 and hi >= 2.99, (lo, hi)


# ───────────────────── drawing a map with more points than pixels ─────────────

def test_block_reduce_max_and_min_keep_a_one_point_line():
    from aaltoview.apps.viewer import block_reduce
    data = np.zeros((6, 4))
    data[4, 1] = 9.0
    data[1, 2] = -5.0
    data[0, 0] = np.nan
    mx = block_reduce(data, 3, axis=0, how="max")
    mn = block_reduce(data, 3, axis=0, how="min")
    assert mx.shape == (2, 4) and mx[1, 1] == 9.0 and mx[0, 0] == 0.0   # NaN skipped
    assert mn[0, 2] == -5.0
    assert np.isnan(block_reduce(np.full((4, 2), np.nan), 2, how="max")).all()


def test_a_one_point_line_survives_the_drawing_with_max(viewer):
    """A spectrum analyser map: 21000 frequencies, a generator tone ONE point
    wide at each setting (2026-10-02). On a ~200-pixel map, pyqtgraph's average
    over ~100 points loses it; 'max' keeps it, exactly as high."""
    n_f, n_set = 21000, 40
    f = np.linspace(0.0, 4.4, n_f)                                  # GHz
    z = np.full((n_set, n_f), -75.0)                                # dBm, the floor
    rows = np.arange(n_set)
    cols = (np.linspace(0.1, 0.9, n_set) * n_f).astype(int)        # the tone, 1 point
    z[rows, cols] = -20.0
    ds = xr.Dataset({"trace": (("setting", "freq"), z, {"units": "dBm"})},
                    coords={"setting": ("setting", np.arange(n_set) * 1.0, {"units": ""}),
                            "freq": ("freq", f, {"units": "GHz"})},
                    attrs={"dims": "setting,freq"})
    viewer.set_dataset(ds, None)
    m = viewer.map
    m.controls.x_combo.setCurrentText("freq")
    m.controls.y_combo.setCurrentText("setting")
    viewer.resize(700, 500)
    viewer.show()
    QtWidgets.QApplication.processEvents()

    def drawn_max():
        m.img._renderRequired = True
        m.img.render()
        xds, yds = m.img._lastDownsample
        # it IS downsampled, by enough for the mean to hide the tone: one -20
        # point among xds of -75 averages to -75 + 55/xds, below -60 from xds = 4.
        # (How much exactly depends on the map's on-screen width, which the
        # offscreen platform does not pin to the window size -- 16 on one PC;
        # the old "> 20" failed there.)
        assert xds >= 4
        return float(np.nanmax(m.img._last_drawn))

    # what render() handed on: catch the downsampled image
    from aaltoview.apps import viewer as VW
    orig = VW.pg.ImageItem.render

    def spy(self):
        import pyqtgraph.functions as fn
        ds_ = fn.downsample

        def keep(*a, **kw):
            out = ds_(*a, **kw)
            self._last_drawn = out
            return out
        fn.downsample = keep
        try:
            return orig(self)
        finally:
            fn.downsample = ds_
    VW.pg.ImageItem.render, saved = spy, orig
    try:
        assert m.img.reduce == "mean"
        assert drawn_max() < -60.0                                  # averaged away
        m.reduce_combo.setCurrentIndex(m.reduce_combo.findData("max"))
        assert m.img.reduce == "max"
        assert drawn_max() == pytest.approx(-20.0)                  # kept, at its height
    finally:
        VW.pg.ImageItem.render = saved


def test_the_icon_is_handed_to_windows_again_after_the_window_shows():
    """The taskbar sometimes kept a blank icon for a freshly started viewer
    until it was made to look again (2026-10-09): the icon is set anew after
    the window shows."""
    import time
    from aaltoview.apps.theme import refresh_taskbar_icon
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    w = QtWidgets.QWidget()
    w.show()
    key = w.windowIcon().cacheKey()
    refresh_taskbar_icon(w, delays_ms=(10,))
    t = time.time()
    while time.time() - t < 0.5:
        app.processEvents()
    assert w.windowIcon().cacheKey() != key and not w.windowIcon().isNull()
    w.close()


# ───────────── axes that go up AND down (hysteresis loops, 2026-10-14) ─────────

@pytest.fixture(scope="module")
def loop_files(tmp_path_factory):
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
    import make_demo_data as DEMO
    out = tmp_path_factory.mktemp("loops")
    DEMO.main([str(out)])
    day = out / "2026-10-14"
    return {"loop": day / "091500_kerr_loop.nc", "map": day / "103000_fmr_loop_logfreq.nc",
            "old": day / "110000_kerr_loop_typed.nc"}


def test_a_loop_on_1d_plots_is_one_line_per_run(viewer, loop_files):
    viewer.load_file(loop_files["loop"])
    lines = viewer.lines
    combo = lines.controls._run_combos["field"]
    assert combo.itemText(0) == "every run, one line each"
    assert combo.count() == 3 + 2                         # every / 3 runs / by point #
    lines.add_current()
    assert [it.name() for it in lines._items] == ["kerr · seg 1 up", "kerr · seg 2 down",
                                                  "kerr · seg 3 up"]
    # the down run starts at the up run's last point: the loop is closed on screen
    assert lines._items[1].xData[0] == 100.0
    # a module gets the runs apart, labelled
    assert [c.label for c in lines.analysis_curves()][1] == "kerr · seg 2 down"
    # one run alone
    lines.controls.set_run_choice("field", 1)
    lines.clear()
    lines.add_current()
    assert len(lines._items) == 1 and lines.curves[0].label == "kerr (field seg 2 down)"


def test_the_preview_of_a_loop_is_one_line_per_run_too(viewer, loop_files):
    """Lukas 2026-12-03: the Measurement tab showed up and down, the viewer's
    preview one grey path -- as if the file held one sweep."""
    viewer.load_file(loop_files["loop"])
    lines = viewer.lines
    lines.controls.set_run_choice("field", "lines")
    lines.clear()
    names = [it.name() for it in lines._preview_items]
    assert names == ["preview: kerr · seg 1 up", "preview: kerr · seg 2 down",
                     "preview: kerr · seg 3 up"]
    assert len(lines.legend.items) == 3                 # each named once
    assert lines.preview.xData is None or len(lines.preview.xData) == 0
    assert lines._preview_items[1].xData[0] == 100.0   # the loop stays closed
    # one run chosen: the single grey preview again
    lines.controls.set_run_choice("field", 1)
    lines.redraw()
    assert lines._preview_items == [] and len(lines.preview.xData) > 0


def test_an_older_typed_loop_is_drawn_the_same_way(viewer, loop_files):
    viewer.load_file(loop_files["old"])
    viewer.lines.add_current()
    assert len(viewer.lines._items) == 3


def test_a_map_of_a_loop_shows_one_run_and_cuts_by_file_index(viewer, loop_files):
    viewer.load_file(loop_files["map"])
    m = viewer.map
    c = m.controls
    c.x_combo.setCurrentText("rf_freq")
    c.y_combo.setCurrentText("field")
    combo = c._run_combos["field"]
    assert "every run" not in combo.itemText(0)            # a map cannot fold runs
    assert m._map.z.shape == (21, 61)                     # the first run
    c.set_run_choice("field", 1)
    assert m._map.z.shape == (40, 61)
    assert "shown: field seg 2 down" in m.status.text()
    # log-spaced frequency: redrawn on a fine even grid, every cell its true width
    assert m.img.image.shape[1] > 61
    xe = E_edges(m._map.x)
    assert m.img.mapRectToParent(m.img.boundingRect()).left() == pytest.approx(xe[0])
    # the cursor names the run; a cut holds the FILE index of that point
    m._place_cursor(10, 1)                                # row 1 = -95 mT, down
    assert "field = -95 mT · seg 2 down" in m.readout.text()
    m._cut("row")
    sel = viewer.lines.curves[-1].selection
    assert sel.slices["field"].i0 == 59
    assert viewer.lines.curves[-1].label == "field = -95 mT · seg 2 down"
    # by point number
    c.set_run_choice("field", "index")
    assert m._map.z.shape == (101, 61) and m._map.y_unit == "point #"


def E_edges(x):
    from aaltoview import export as E
    return E.edges(x)


def test_a_held_loop_names_its_run_and_offers_a_per_run_mean(viewer, loop_files):
    viewer.load_file(loop_files["map"])
    lines = viewer.lines
    lines.controls.x_combo.setCurrentText("rf_freq")
    row = lines.controls.rows[0]
    assert row.dim == "field" and "mean of run" in row.modes()
    row.slider.setValue(30)
    assert row.value.text() == "50 mT · seg 2 down"
    row.mode.setCurrentText("mean all")
    assert "up and down mixed" in row.value.text()
    row.mode.setCurrentText("mean of run")
    row.run.setCurrentIndex(1)
    assert lines.controls.selection().slices["field"].span(101) == (21, 60)
    assert "mixed" not in row.value.text()
    lines.add_current()
    assert lines.curves[-1].label == "field mean of the seg 2 down run"
    # "one per value of" lists every point with its run
    lines.along_combo.setCurrentText("field")
    assert lines.values.item(30).text() == "field = 50 mT · seg 2 down"


def test_an_uneven_axis_that_is_not_a_loop_is_drawn_at_true_widths():
    from aaltoview.apps.viewer import even_index
    from aaltoview import export as E
    assert even_index(E.edges(np.linspace(0, 1, 11))) is None
    e = E.edges(np.geomspace(1, 20, 61))
    idx = even_index(e)
    centres = e[0] + (np.arange(idx.size) + 0.5) * (e[-1] - e[0]) / idx.size
    # every column of the even grid lies in the cell it takes its value from
    assert np.all((e[idx] <= centres) & (centres <= e[idx + 1]))
    assert np.bincount(idx).min() >= 3                   # the narrowest cell ~4 columns
    # a descending axis: the same cells, counted from the other end
    assert np.array_equal(even_index(E.edges(np.geomspace(20, 1, 61))), 60 - idx[::-1])


def test_a_plain_dim_row_state_is_the_four_values_it_always_was():
    """scan-core publishes DimRow.state() as a view state and applies it on
    another PC only when it has FOUR entries (mode, at, lo, hi). The run index
    added for loops broke that (the held index stayed at 0), so only a row of
    an up-and-down axis carries a fifth entry."""
    from aaltoview.apps.widgets import DimRow
    from aaltoview.segments import Segments
    QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    a, b = DimRow("freq", np.arange(5.0)), DimRow("freq", np.arange(5.0))
    a.slider.setValue(3)
    st = a.state()
    assert st == ("at", 3, 0, 4)
    b.restore(tuple(list(st)))
    assert b.state() == st and b.slice_().i0 == 3
    seg = Segments(np.array([0, 0, 0, 1, 1]), [{"direction": 1}, {"direction": -1}])
    c = DimRow("field", np.array([0.0, 1, 2, 1, 0]), segments=seg)
    c.mode.setCurrentText("mean of run"); c.run.setCurrentIndex(1)
    d = DimRow("field", np.array([0.0, 1, 2, 1, 0]), segments=seg)
    d.restore(c.state())
    assert len(c.state()) == 5 and d.slice_().span(5) == (3, 4)


def test_inverse_follows_the_box_not_the_number_of_redraws(viewer):
    # pyqtgraph caches colour maps and reverse() flips the cached object in
    # place, so "inverse" used to flip the map again at EVERY redraw (moving a
    # slider, a cursor ...) while the box stayed as it was (2026-11-10).
    _open_first(viewer)
    m = viewer.map

    def first_colour():
        return tuple(m.cbar.colorMap().getStops()[1][0])

    plain = first_colour()
    m.invert.setChecked(True)
    inverted = first_colour()
    assert inverted != plain
    for _ in range(3):                                   # redraw, box unchanged
        m.refresh()
        assert first_colour() == inverted
    m.invert.setChecked(False)
    m.refresh()
    assert first_colour() == plain
