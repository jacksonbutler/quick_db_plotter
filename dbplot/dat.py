"""Read the tab-separated .dat files (one sweep per file, '#Timestamp ...' header).

These are the files Copy_Files.sh puts in the Dropbox Upload folder, e.g.
    4816_scan32_IV_7mK.dat
The leading number is the file number (the Igor wave suffix, VBias_4816), used here as run_id
so the rest of dbplot (conc-style scans, direction, plot_runs, bin_scan) works unchanged.

    Igor                                       Python
    loadandGraphAll(path1, wavenames)          dp.list_dat(folder)
    VBias_4816                                 dp.load_dat(path)["VBias"]
    conc(4816, 4835, "VBias", ...)             scan = dp.conc_dat(folder, 4816, 4835)
"""
from __future__ import annotations

import json
import re
import sqlite3
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from .load import _add_direction

# header label (braces, '*' and unit removed) -> short name used in the rest of dbplot
DAT_NAMES = {
    "V_BG": "Vbg", "I_BG": "Ibg",
    "V_TG": "Vtg", "I_TG": "Itg",
    "V_TTG": "Vttg", "I_TTG": "Ittg",
    "V_GG": "Vgg", "I_GG": "Igg",
    "B_Z": "Bz", "B_Y": "By", "B_X": "Bx",
    "V_Bias": "VBias", "I_Bias": "IBias",
    "V_Bias2": "VBias2", "I_Bias2": "IBias2",
}

_FILE_RE = re.compile(r"^(\d+)_(.*)\.dat$")


def _clean_label(label: str) -> str:
    """'V_{BG} (V)' -> 'V_BG', '*B_Z (T)' -> 'B_Z', 'I_{TTG} A)' -> 'I_TTG' (header typo)."""
    s = label.strip()
    s = re.sub(r"\s*\(?\s*[A-Za-zΩµ]*\s*\)\s*$", "", s)    # trailing unit '(V)' or 'A)'
    return re.sub(r"[{}*\s]", "", s)


def load_dat(path, names: dict | None = None) -> pd.DataFrame:
    """One .dat file as a DataFrame: one row per point, columns with short names (Vbg, VBias, ...).

    names: extra {cleaned_header_label: short_name} renames, on top of DAT_NAMES.
           Labels not in either keep their cleaned header name (e.g. 'I_x', 'V_y').
    """
    path = Path(path).expanduser()
    with open(path) as f:
        header = f.readline().lstrip("#").rstrip("\n").split("\t")
    labels = [_clean_label(h) for h in header]
    rename = {**DAT_NAMES, **(names or {})}
    cols = [rename.get(c, c) for c in labels]

    df = pd.read_csv(path, sep="\t", comment=None, skiprows=1, header=None, names=cols,
                     skipinitialspace=True)
    if "Timestamp" in df.columns:
        df["time"] = pd.to_datetime(df.pop("Timestamp").str.strip(), errors="coerce")
    for c in df.columns:
        if c != "time":
            df[c] = pd.to_numeric(df[c], errors="coerce")
    return df


def list_dat(folder, pattern: str = "*.dat") -> pd.DataFrame:
    """Files in `folder` as a table indexed by file number: name, tag (rest of the name), n_rows."""
    rows = []
    for p in sorted(Path(folder).expanduser().glob(pattern)):
        m = _FILE_RE.match(p.name)
        if not m:
            continue
        with open(p) as f:
            n = sum(1 for _ in f) - 1
        rows.append({"run_id": int(m.group(1)), "tag": m.group(2), "n_rows": n, "path": str(p)})
    if not rows:
        raise FileNotFoundError(f"no '<number>_*.dat' files matching {pattern!r} in {folder}")
    return pd.DataFrame(rows).set_index("run_id").sort_index()


def save_scan(scan: pd.DataFrame, path) -> Path:
    """Save a scan DataFrame to an `.npz` or SQLite `.db` file (default `.npz` if no suffix).

    Creates parent directories if needed. Reload with `load_scan(path)`.
    """
    p = Path(path).expanduser()
    if p.suffix.lower() not in (".npz", ".db", ".sqlite"):
        p = p.with_suffix(".npz")
    p.parent.mkdir(parents=True, exist_ok=True)

    meta = {
        "columns": list(scan.columns),
        "datetime_cols": [c for c in scan.columns if pd.api.types.is_datetime64_any_dtype(scan[c])],
        "attrs": {k: v for k, v in scan.attrs.items() if _is_jsonable(v)},
    }
    if p.suffix.lower() in (".db", ".sqlite"):
        with sqlite3.connect(p) as con:
            scan.to_sql("scan", con, if_exists="replace", index=False)
            con.execute("CREATE TABLE IF NOT EXISTS _meta (key TEXT PRIMARY KEY, value TEXT)")
            con.execute("INSERT OR REPLACE INTO _meta (key, value) VALUES ('meta', ?)",
                        (json.dumps(meta),))
    else:
        arrays = {"__meta__": np.array(json.dumps(meta))}
        for c in scan.columns:
            col = scan[c]
            if c in meta["datetime_cols"]:
                arrays[c] = col.astype("int64").to_numpy()
            elif col.dtype == object or pd.api.types.is_string_dtype(col):
                arrays[c] = col.astype(str).to_numpy(dtype=str)
            else:
                arrays[c] = col.to_numpy()
        np.savez_compressed(p, **arrays)
    return p


def load_scan(path) -> pd.DataFrame:
    """Load a scan DataFrame previously saved with `save_scan()` (`.npz` or `.db`)."""
    p = Path(path).expanduser()
    if not p.exists():
        raise FileNotFoundError(p)
    if p.suffix.lower() in (".db", ".sqlite"):
        with sqlite3.connect(p) as con:
            df = pd.read_sql_query("SELECT * FROM scan", con)
            row = con.execute("SELECT value FROM _meta WHERE key='meta'").fetchone()
            meta = json.loads(row[0]) if row else {}
        for c in meta.get("datetime_cols", []):
            if c in df.columns:
                df[c] = pd.to_datetime(df[c], errors="coerce")
        df.attrs.update(meta.get("attrs", {}))
        return df

    with np.load(p, allow_pickle=False) as z:
        meta = json.loads(str(z["__meta__"]))
        cols = meta.get("columns", [k for k in z.files if k != "__meta__"])
        data = {}
        for c in cols:
            arr = z[c]
            data[c] = pd.to_datetime(arr, unit="ns") if c in meta.get("datetime_cols", []) else arr
        df = pd.DataFrame(data)
        df.attrs.update(meta.get("attrs", {}))
        return df


def _is_jsonable(v) -> bool:
    try:
        json.dumps(v)
        return True
    except (TypeError, ValueError):
        return False


def conc_dat(folder, start: int | None = None, stop: int | None = None, *, runs=None,
             pattern: str = "*.dat", names: dict | None = None, sweep: str = "VBias",
             skip: int = 1, save: str | Path | None = None,
             refresh: bool = False) -> pd.DataFrame:
    """Concatenate files start..stop (by file number, inclusive) — conc() for .dat files.

    Adds 'run_id' (file number), 'point', 'tag' and 'direction' (+1 / -1 where `sweep`
    goes up / down within the file). pattern narrows the files, e.g. "*_IV_*.dat".
    If `save` is given (e.g. "data/scan3.npz" or ".db"), loads from that file if it
    already exists (skipping `folder`); pass `refresh=True` to re-read from `folder`
    and overwrite `save`.
    """
    if save is not None and not refresh:
        p = Path(save).expanduser()
        if p.suffix.lower() not in (".npz", ".db", ".sqlite"):
            p = p.with_suffix(".npz")
        if p.exists():
            return load_scan(p)

    files = list_dat(folder, pattern)
    if files.index.duplicated().any():
        dup = sorted(set(files.index[files.index.duplicated()]))
        warnings.warn(f"several files share numbers {dup}; using the first of each "
                      "(narrow `pattern` to pick)", stacklevel=2)
        files = files[~files.index.duplicated()]
    if runs is None:
        lo = files.index.min() if start is None else start
        hi = files.index.max() if stop is None else stop
        runs = [r for r in files.index if lo <= r <= hi]
    runs = [r for r in list(runs)[::skip]]
    missing = [r for r in runs if r not in files.index]
    if missing:
        raise KeyError(f"no file for numbers {missing} in {folder}")

    frames = []
    for r in runs:
        df = load_dat(files.at[r, "path"], names=names)
        df.insert(0, "point", np.arange(len(df)))
        df.insert(0, "run_id", int(r))
        df["tag"] = files.at[r, "tag"]
        frames.append(df)
    scan = pd.concat(frames, ignore_index=True)
    if sweep in scan.columns:
        scan["direction"] = _add_direction(scan, sweep)
        scan.attrs["sweep"] = sweep
    scan.attrs["folder"] = str(folder)
    scan.attrs["runs"] = runs
    if save is not None:
        save_scan(scan, save)
    return scan
