# quick_db_plotter (`dbplot`)

Quick loading and plotting of QCoDeS `.db` files: gate voltages → **n, D**, V/I → **R**, binned
**n–D maps**, linecuts and symmetrization. It is laid out like the Igor `plot_scanN()` workflow in
`IgorProcedures` (`conc` → derived waves → `bin_image` → `imageplot`), so the steps and the
units are the same.

You only need the path to the `.db`. Nothing is written to the measurement file (it is opened read-only),
and `qcodes` does not need to be installed.

## Setup

```bash
conda env create -f environment.yml
```

```bash
conda activate dbplot
```

```bash
python -m ipykernel install --user --name dbplot --display-name "Python (dbplot)"
```

The package is installed in editable mode, so changes to `dbplot/` are picked up on kernel restart.

## Quick start

### Notebook

Copy `notebooks/nD_map_template.ipynb` into `work/` (git-ignored), set `db = r"/path/to/file.db"` and the
device YAML, and run all. The template walks through the long form (like `plot_scan1()`) and the one-call form.

```python
import dbplot as dp

db  = "/path/to/D1_..._nD.db"
dev = dp.Device.from_yaml("devices/s24_D1.yaml")

dp.list_runs(db)                                   # what's in the file
scan = dp.conc(db, 1, 151, names=dev.names)        # conc(): one DataFrame, one row per point
dp.add_nD(scan, dev)                               # n [m^-2], D [V/m]
dp.add_R(scan, "V_x", "I_x", dev)                  # R = V_x*Vgain/(I_x*Igain)

xpnts, ypnts = dp.suggest_pnts(scan, "direction == -1")
R_map = dp.bin_scan(scan, "n", "D", "R", xpnts, ypnts, 1e16, 0, 0.6e9, 0.95e9,
                    where="direction == -1")
dp.imageplot(R_map, zlabel=dp.RxxkOhmLabel, zscale=1e-3, vmin=-500, vmax=500)
```

Or the whole recipe in one call:

```python
res = dp.plot_scan(db, "devices/s24_D1.yaml", 1, 151, maps=["R", "I_x"], direction="split")
res.maps["R_down"], res.scan
```

### I–V curves (`.dat` files from the Upload folder)

The IV sweeps come as one tab-separated `.dat` per sweep (`4816_scan32_IV_7mK.dat`). The leading
number is the file number and is used as `run_id`, so the rest works as for `.db` scans.

```python
folder = "~/MIT Dropbox/Jackson Butler/Upload"
dp.list_dat(folder)                                          # file numbers, tags, points
scan = dp.conc_dat(folder, 4816, 4835, pattern="*_IV_*.dat") # forward 4816-25, back 4826-35
dp.add_vbias(scan)                       # VBiasFull = VBias - VBias2 (symmetric bias)
dp.add_nD(scan, dev)                     # n, D from Vtg/Vbg, to color the curves
dp.plot_iv(scan, color_by="n")           # waterfall; back sweeps dashed in the partner's color
dp.plot_iv(scan, color_by="n", logy=True)          # |I| on a log axis
dp.plot_iv(scan, color_by="n", offset=1e-9)        # Igor offset=, in A
dp.add_dIdV(scan, smooth=5); dp.plot_iv(scan, "VBiasFull", "dIdV")
I_map = dp.bin_scan(scan, "VBiasFull", "n", "IBias", 1001, 10, where="direction == 1")
dp.imageplot(I_map, zscale=1e9, zlabel=dp.IbiasLabel)
```

To show where the IV curves were taken, mark them on any map (like the Igor `*_markings` figures):

```python
ax = dp.imageplot(I_x_map, zscale=1e9, zlabel="I (nA)", vmin=0, vmax=1)
dp.mark_iv(ax, scan)                     # one dot per gate setting, same colors as plot_iv
dp.mark_iv(ax, scan, label=True)         # with file numbers; label="{n:.2f}" for the n value
```

`mark_iv` uses the axis units of the `imageplot` it draws on, so a map with `xscale=1e-15, yscale=1e-6`
(n in 10¹¹ cm⁻², D in mV/nm) still gets its dots in the right place. Keep `color_by`/`cmap`/`skip` the same
as in `plot_iv` so the dots match the curves. Both default to Igor's BlueBlackRed (`dp.BLUEBLACKRED`).

The header names are shortened (`V_{BG}` → `Vbg`, `V_{Bias2}` → `VBias2`, `*B_Z` → `Bz`, `V_{GG}` → `Vgg`; see
`dp.dat.DAT_NAMES`). Back sweeps are paired with the forward sweep at the same gate voltages. If the pairing
comes out wrong, pass `hysteresis=10` to `plot_iv` to pair run i with run i+10, the same as Igor's `hysterisis=`.

### Reading values off a map

With `%matplotlib widget`, every `imageplot` shows n, D and the value under the cursor below the figure.
To pin points instead, call `click_readout` on the figure:

```python
fig, axs = dp.panels(2)
dp.imageplot(Rxx_map, ax=axs[0]); dp.imageplot(Rxy_map, ax=axs[1])
picks = dp.click_readout(fig)     # left-click: mark the bin, show n, D, value; right-click: clear
picks                             # every clicked point: {'x': n, 'y': D, '<panel title>': value, ...}
```

A click marks the same (n, D) on every map in the figure, each with its own value (`linked=False` marks only
the clicked map). Clicks are ignored while the toolbar's zoom or pan tool is on.

### Command line

```bash
dbplot /path/to/file.db
```

```bash
dbplot /path/to/file.db -d devices/s24_D1.yaml -z R --direction -1 --vmin -5e5 --vmax 5e5 -o R.png
```

The first command lists the runs. The second bins R on an n–D map.

## Igor → Python

| Igor (`IgorProcedures`)                               | `dbplot`                                                |
|-------------------------------------------------------|---------------------------------------------------------|
| `initialize()` globals `h, ec, e0`, `nlabel`, ...     | `dp.h, dp.ec, dp.e0, dp.nlabel, dp.RxxkOhmLabel`, ...   |
| `nvar Ctg, Cbg, noff, doff, Dpolarity`                | `devices/<device>.yaml` → `dp.Device`                   |
| `loadandGraphAll(path1, wavenames)`                   | `dp.list_runs(db)`, `dp.load_run(db, run_id)`           |
| `conc(start, stop, "Vtg", "Vbg", "I_x", "scan1", 0)`  | `scan = dp.conc(db, start, stop, names=dev.names, type=0)` |
| `Vtg_scan1`                                           | `scan["Vtg"]`                                           |
| `n_scan1 = cbg*Vbg + Ctg*Vtg - noff`, `n_many`        | `dp.add_nD(scan, dev)` / `dp.n_from_gates(Vtg, Vbg, dev)` |
| `D_scan1 = ec*(Ctg*Vtg - cbg*Vbg)/(2*e0) - doff`      | (same call) / `dp.D_from_gates(...)`                    |
| `R_many(..., Vgain=1E-3)`                             | `dp.add_R(scan, "V_x", "I_x", dev)` (gain from YAML)    |
| `gate_res()` (round.ipf)                              | `dp.gate_res(V)`: rounds only where \|V\| ≥ 2 V         |
| `Vtgeff / Vbgeff` (gates.ipf, "Contacts")             | `gate_scheme: Contacts` in the YAML                     |
| `n_bilayer / D_bilayer` (s24)                         | `dp.add_bilayer(scan, dev)` → `Vttg`, `nbilayer`, `Dbilayer` columns |
| `imagePlot(nbilayer_scan_map, ...)` (s24)             | `dp.plot_bilayer(scan, ...)`: Vttg, nbilayer, Dbilayer maps on (n, D) |
| `bin_image(x, y, z, map, xpnts, ypnts, ...)`          | `dp.bin_image(...)` / `dp.bin_scan(scan, "n", "D", "R", ...)` |
| `imageplot(map, nlabel, Dlabel, zlabel, color=...)`   | `dp.imageplot(map, nlabel, Dlabel, zlabel, cmap=...)`   |
| `imagescale(lo, hi, lgz="True")`                      | `vmin=lo, vmax=hi, log=True` (or `dp.imagescale(ax, ...)`) |
| `plot(x, y, ...)`                                     | `dp.plot(x, y, ...)`                                    |
| `colormapTraceColor` / waterfall                      | `dp.plot_runs(scan, "n", "R", color_by="D", offset=...)` |
| `ScatterPlotImage`                                    | `dp.scatter_image(scan, "n", "D", "R")`                 |
| `Vbias_many` / `VBiasFull = VBias - VBias2`           | `dp.add_vbias(scan)`                                    |
| `waterfall_plot(.., "VBiasFull", "IBias", "n", hysterisis=10)` | `dp.plot_iv(scan, color_by="n")`              |
| `symmetrize_scanA_B()`                                | `sym, anti = dp.symmetrize(mapA, mapB)`                 |
| `cut_n` / `cut_D` (Transport_Linecuts)                | `map.cut_y(D0)` → R vs n, `map.cut_x(n0)` → R vs D      |
| `bin_average_1D`                                      | `dp.bin_average_1D(x, y, npts)`                         |
| Igor color tables (`berlin`, `rdblu`, ...)            | `cmap="berlin_igor"` or `dp.load_igor_colortable("berlin")` |

## Units (same as the Igor code)

| quantity      | stored as          | plotted as (default)       |
|---------------|--------------------|----------------------------|
| `Ctg, Cbg`    | C/e, m⁻² V⁻¹       |                            |
| `n`           | m⁻²                | 10¹² cm⁻² (×1e-16)         |
| `D`           | V/m                | V/nm (×1e-9)               |
| `R`           | Ω                  | use `zscale=1e-3` for kΩ   |

## Device files

`devices/<name>.yaml` holds one device's constants and the map from short names to QCoDeS columns:

```yaml
Ctg: 4.2785e16
Cbg: 1.5211e16
noff: 0.0
doff: 0.0
Dpolarity: 1
Vgain: 1.0e-3
names:
  Vtg: keithley1_BLG_volt
  Vbg: keithley2_BG_volt
  V_x: Vxx1_X
  I_x: Ix_X
```

For the bilayer plots, set `Cttg` (TTG capacitance, C/e). If the TTG voltage isn't measured,
`add_bilayer` uses `Vttg:` from the YAML, or else reads it from `TTG<V>V` in the file name (`TTG0V`, `TTG-1p5V`).

Any column you don't map keeps its QCoDeS name (e.g. `scan["keithley3_TTG_curr"]`).
Any `key=value` in the run's sample/experiment name (e.g. `D1D=0.600`) becomes a `meta_<key>` column.
If you don't know the capacitances but the run names carry the nominal n/D range,
`dp.fit_gate_params(Vtg, Vbg, n, D)` recovers them from a few known points (see the notebook).

## Things to know

- **Trace and retrace** are kept in point order. The `direction` column is +1/−1 for points where the
  swept gate is going up/down. The two can have different step counts (the S24 nD sweeps are 151 points
  down and 76 back), so bin them separately with `where="direction == -1"`.
- **xpnts:** more bins than points per sweep leaves empty (NaN) stripes, the same as with Igor's `bin_image`.
  `dp.suggest_pnts(scan, where)` gives points per sweep and the number of runs.
- **Gate rounding** (`gate_res`, 500 µV) only applies to points with |V| ≥ 2 V (`round_above` in the YAML).
  Where a swept gate passes 2 V, its rounded steps are slightly uneven, so a few n bins can come out empty.
- Empty bins are NaN (in Igor they come out as 0/0 = NaN too).

## Layout

```
dbplot/            package: load.py, transforms.py, binning.py, plotting.py, workflow.py, cli.py
devices/           one YAML per device (the Igor globals)
notebooks/         templates, committed without outputs or real paths
work/              your notebooks with real paths and outputs (git-ignored)
environment.yml    conda env "dbplot"
```

`.db` files, `work/` and figures are git-ignored, so data and Dropbox paths stay off GitHub.
