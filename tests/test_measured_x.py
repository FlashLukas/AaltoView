"""A line plotted against a MEASURED quantity (Lukas, 2026-12-03).

The scan sets a magnet current; a gaussmeter records the field it really
made. The Kerr loop is wanted against the MEASURED field, not the current.
The scan coordinate stays the axis the line runs along -- what is held,
averaged and split into up/down runs is unchanged -- and only the X numbers
come from the measured variable, reduced exactly like the signal.

The file is built by hand: temperature (2) x a current loop 2 -> -2 -> 2
(9 points, two runs, the second joined), a Kerr signal that depends on the
branch, and a gaussmeter reading with its own hysteresis, so a test can tell
the measured X from the setpoint and from a sorted copy of it.
"""

import json
import os
from pathlib import Path

import numpy as np
import pytest
import xarray as xr

from aaltoview import export as E
from aaltoview.view import Slice

CURRENT = np.array([2.0, 1.0, 0.0, -1.0, -2.0, -1.0, 0.0, 1.0, 2.0])
SEGMENT = np.array([0, 0, 0, 0, 0, 1, 1, 1, 1])
TEMP = np.array([5.0, 300.0])


def _loop() -> xr.Dataset:
    down = SEGMENT == 0
    # the gaussmeter: 100 mT per A, a remanence that depends on the branch
    # (+3 mT coming down, -3 going up), a little warmer = a little weaker
    field = (100.0 * CURRENT[None, :] + np.where(down, 3.0, -3.0)[None, :]
             - 0.01 * TEMP[:, None])
    kerr = np.tanh(field / 50.0) + 0.1 * TEMP[:, None] / 300.0
    info = [{"direction": -1, "joined": 0, "first": 0, "count": 5},
            {"direction": 1, "joined": 1, "first": 5, "count": 4}]
    return xr.Dataset(
        {"kerr": (("temp", "current"), kerr, {"units": "mdeg"}),
         "gm08.field": (("temp", "current"), field, {"units": "mT"}),
         "kerr_n": (("temp", "current"), np.ones((2, 9), dtype=np.int32)),
         "scan_mask": (("temp", "current"), np.ones((2, 9), dtype=np.int8),
                       {"dtype": "bool"}),
         "temp_only": (("temp",), TEMP * 1.0, {"units": "K"}),
         "lockin_real": (("temp", "current"), kerr,
                         {"complex_pair": "lockin", "complex_part": "real"}),
         "lockin_imag": (("temp", "current"), kerr,
                         {"complex_pair": "lockin", "complex_part": "imag"})},
        coords={"temp": ("temp", TEMP, {"units": "K"}),
                "current": ("current", CURRENT, {"units": "A",
                                                 "segments_json": json.dumps(info)}),
                "current_segment": ("current", SEGMENT),
                "current_direction": ("current", np.where(down, -1, 1))},
        attrs={"name": "loop", "dims": "temp,current"})


@pytest.fixture
def ds():
    return _loop()


def test_only_real_quantities_along_x_are_offered(ds):
    # not the detector itself, not counts (int), masks (bool), a complex
    # pair's halves, nor a variable that does not run along the line
    assert E.x_measures(ds, "kerr", "current") == ["gm08.field"]
    assert E.x_measures(ds, "kerr", "temp") == ["gm08.field", "temp_only"]
    assert E.x_measures(ds, "temp_only", "temp") == []     # gm08 has a dim it lacks
    assert E.x_measures(ds, "nope", "current") == []


def test_the_curve_runs_against_the_measured_values_in_measured_order(ds):
    plain = E.make_curve(ds, E.Selection("kerr", "current", slices={"temp": Slice("at", 1)}))
    c = E.make_curve(ds, E.Selection("kerr", "current", slices={"temp": Slice("at", 1)},
                                     x_of="gm08.field"))
    np.testing.assert_allclose(c.x, ds["gm08.field"].values[1])      # not sorted
    np.testing.assert_allclose(c.y, plain.y)                         # Y untouched
    assert (c.x_name, c.x_unit) == ("gm08.field", "mT")
    np.testing.assert_array_equal(c.segment, SEGMENT)                # still a loop
    assert [r for r, _ in E.curve_runs(c)] == [r for r, _ in E.curve_runs(plain)]
    assert c.held == plain.held and c.label == plain.label


def test_an_average_averages_the_x_too(ds):
    c = E.make_curve(ds, E.Selection("kerr", "current", slices={"temp": Slice("mean")},
                                     x_of="gm08.field"))
    np.testing.assert_allclose(c.x, ds["gm08.field"].values.mean(axis=0))


def test_one_run_keeps_x_and_y_paired(ds):
    # run 1 (up) is shown in ascending SETPOINT order; X must follow the same order
    c = E.make_curve(ds, E.Selection("kerr", "current", runs={"current": 1},
                                     x_of="gm08.field"))
    order = np.argsort(CURRENT[5:], kind="stable") + 5
    np.testing.assert_allclose(c.x, ds["gm08.field"].values[0, order])
    np.testing.assert_allclose(c.y, ds["kerr"].values[0, order])


def test_the_choice_travels_with_the_selection(ds):
    sel = E.Selection("kerr", "current", x_of="gm08.field")
    assert E.Selection.from_dict(sel.to_dict()).x_of == "gm08.field"
    assert "x_of" not in E.Selection("kerr", "current").to_dict()   # old dicts unchanged
    cs = E.curves_along(ds, sel, "temp", [0, 1])
    for k, c in enumerate(cs):
        np.testing.assert_allclose(c.x, ds["gm08.field"].values[k])
        assert c.selection.x_of == "gm08.field"


def test_a_quantity_that_cannot_be_x_is_refused(ds):
    with pytest.raises(ValueError, match="cannot be the X"):
        E.make_curve(ds, E.Selection("kerr", "current", x_of="kerr_n"))


def test_a_referenced_cut_gets_the_measured_x_of_its_line(ds):
    ref = {"x": "current", "y": "temp", "mode": "row", "op": "subtract", "i": 0}
    c = E.make_curve(ds, E.Selection("kerr", "current", slices={"temp": Slice("at", 1)},
                                     ref=ref, x_of="gm08.field"))
    np.testing.assert_allclose(c.x, ds["gm08.field"].values[1])
    np.testing.assert_allclose(c.y, ds["kerr"].values[1] - ds["kerr"].values[0], atol=1e-12)


def test_the_text_file_carries_the_measured_x_and_the_runs(ds, tmp_path):
    c = E.make_curve(ds, E.Selection("kerr", "current", x_of="gm08.field"))
    path = E.write_curves(tmp_path / "c.dat", [c])
    lines = path.read_text(encoding="utf-8").splitlines()
    names = lines[0].split("\t")
    assert names[0] == "gm08.field" and "current_segment" in names
    first = lines[3].split("\t")
    assert float(first[0]) == pytest.approx(ds["gm08.field"].values[0, 0])
    assert float(first[names.index("kerr")]) == pytest.approx(ds["kerr"].values[0, 0])


def test_the_notebook_recomputes_the_measured_x(ds, tmp_path):
    src = tmp_path / "loop.nc"
    ds.to_netcdf(src, engine="h5netcdf")
    c = E.make_curve(ds, E.Selection("kerr", "current", slices={"temp": Slice("mean")},
                                     x_of="gm08.field"), source=src)
    nb = json.loads(E.write_notebook(tmp_path / "n.ipynb", curves=[c])
                    .read_text(encoding="utf-8"))
    import matplotlib
    matplotlib.use("Agg")
    ns: dict = {}
    here = os.getcwd()
    os.chdir(tmp_path)
    try:
        for cell in nb["cells"]:
            if cell["cell_type"] == "code":
                exec("".join(cell["source"]).replace("plt.show()", "plt.close('all')"), ns)
    finally:
        os.chdir(here)
    x, y = ns["lines"][0]
    np.testing.assert_allclose(x, c.x)
    np.testing.assert_allclose(y, c.y)


# ────────────────────────────────── the panel ─────────────────────────────────

def test_the_1d_tab_offers_and_draws_the_measured_x(tmp_path):
    pytest.importorskip("PySide6")
    pytest.importorskip("pyqtgraph")
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6 import QtWidgets
    from aaltoview.apps import viewer as VW
    VW.configure_pyqtgraph()
    QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    day = tmp_path / "data" / "2026-12-03"
    day.mkdir(parents=True)
    path = day / "120000_loop.nc"
    _loop().to_netcdf(path, engine="h5netcdf")
    w = VW.ViewerWidget(tmp_path / "data")
    try:
        w.load_file(path)
        lines = w.lines
        ctl = lines.controls
        ctl.det_combo.setCurrentText("kerr")
        ctl.x_combo.setCurrentText("current")
        texts = [ctl.xof_combo.itemText(i) for i in range(ctl.xof_combo.count())]
        assert texts == ["current (set)", "gm08.field (measured)"]
        assert ctl.selection().x_of is None                      # the setpoint by default
        ctl.set_x_of("gm08.field")
        assert lines.selection().x_of == "gm08.field"
        # the preview is drawn against the gaussmeter: one line per run
        xs = np.concatenate([np.asarray(it.xData) for it in lines._preview_items])
        assert set(np.round(xs, 6)) <= set(np.round(_loop()["gm08.field"].values[0], 6))
        assert "gm08.field" in lines.plot.getAxis("bottom").labelText
        lines.add_current()
        assert lines.curves[-1].x_name == "gm08.field"
        # switching the signal keeps plotting against the gaussmeter
        ctl.det_combo.setCurrentText("lockin")
        assert ctl.selection().x_of == "gm08.field"
        # the map has no such choice
        assert w.map.controls.selection() is None or w.map.controls.selection().x_of is None
    finally:
        w.close()


def test_the_measured_points_follow_the_plots_own_points_menu(tmp_path, monkeypatch):
    """Lukas 2026-12-04: dots on the measured points, on the preview too,
    switched in the plot's right-click menu (Plot Options > Points / Auto),
    which pyqtgraph draws but never acts on by itself."""
    pytest.importorskip("PySide6")
    pytest.importorskip("pyqtgraph")
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6 import QtWidgets
    from aaltoview.apps import viewer as VW
    VW.configure_pyqtgraph()
    QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    day = tmp_path / "data" / "2026-12-04"
    day.mkdir(parents=True)
    path = day / "120000_loop.nc"
    _loop().to_netcdf(path, engine="h5netcdf")
    w = VW.ViewerWidget(tmp_path / "data")
    try:
        w.load_file(path)
        lines = w.lines
        ctrl = lines.plot.ctrl
        lines.controls.det_combo.setCurrentText("kerr")
        lines.controls.x_combo.setCurrentText("current")
        assert ctrl.pointsGroup.isChecked() and ctrl.autoPointsCheck.isChecked()
        assert not hasattr(lines, "show_points")                 # no second switch
        assert lines._preview_items
        assert all(it.opts["symbol"] == "o" for it in lines._preview_items)
        lines.add_current()
        assert all(it.opts["symbol"] == "o" for it in lines._items)
        ctrl.pointsGroup.setChecked(False)                       # Points off
        assert all(it.opts["symbol"] is None for it in lines._items + lines._preview_items)
        ctrl.pointsGroup.setChecked(True)
        assert all(it.opts["symbol"] == "o" for it in lines._items)
        # Auto: a line longer than the limit is drawn without dots ...
        monkeypatch.setattr(VW, "POINT_LIMIT", 5)
        lines.redraw()
        assert all(it.opts["symbol"] is None for it in lines._items + lines._preview_items)
        # ... and with Auto off it gets them anyway
        ctrl.autoPointsCheck.setChecked(False)
        assert all(it.opts["symbol"] == "o" for it in lines._items + lines._preview_items)
    finally:
        w.close()
