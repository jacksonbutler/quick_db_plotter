"""Read QCoDeS .db files with plain sqlite3 + pandas (no qcodes install needed).

The Igor equivalent of this module is LoadingFiles.ipf + Conc.ipf:

    Igor                                     Python
    loadandGraphAll(path1, wavenames)        list_runs(db)
    conc(start, stop, "Vtg", "Vbg", ...)     scan = conc(db, start, stop, names=...)
    Vtg_scan1                                scan["Vtg"]
    Vtg_13 (a single file)                   load_run(db, 13)
"""
from __future__ import annotations

import json
import re
import sqlite3
import warnings
from pathlib import Path
from urllib.parse import quote

import numpy as np
import pandas as pd


_IMMUTABLE_WARNED: set = set()


def _connect(db) -> sqlite3.Connection:
    """Open a .db read-only (we never modify a measurement file).

    If the file's -wal log doesn't match the main file (this happens when Dropbox syncs them
    separately), SQLite reports a 'malformed database schema'. Then we reopen with
    immutable=1, which reads only the main .db and ignores the -wal/-shm files.
    """
    path = Path(db).expanduser()
    if not path.exists():
        raise FileNotFoundError(path)
    uri = f"file:{quote(str(path))}?mode=ro"
    con = sqlite3.connect(uri, uri=True)
    try:
        con.execute("SELECT count(*) FROM sqlite_master").fetchone()
        return con
    except sqlite3.DatabaseError as err:
        con.close()
        if str(path) not in _IMMUTABLE_WARNED:
            _IMMUTABLE_WARNED.add(str(path))
            warnings.warn(f"{path.name}: {err}. Its -wal file doesn't match the main file "
                          "(often a Dropbox sync issue); reading the main .db only.", stacklevel=3)
        return sqlite3.connect(uri + "&immutable=1", uri=True)


def _parse_keyvals(text: str | None) -> dict:
    """Pull 'key=value' pairs (e.g. 'D1D=0.600') out of an experiment/sample name."""
    out = {}
    for key, val in re.findall(r"([A-Za-z_][\w]*)\s*=\s*([-+0-9.eE]+)", text or ""):
        try:
            out[key] = float(val)
        except ValueError:
            pass
    return out


def list_runs(db) -> pd.DataFrame:
    """One row per run: run_id, experiment/sample names, points, start time, parameters.

    Any 'key=value' found in the sample or experiment name becomes its own numeric
    column (e.g. 'D1D'), which is handy for picking runs.
    """
    with _connect(db) as con:
        runs = pd.read_sql_query(
            """SELECT r.run_id, e.name AS exp_name, e.sample_name, r.name AS run_name,
                      r.result_table_name, r.run_timestamp, r.completed_timestamp,
                      r.is_completed, r.parameters
               FROM runs r LEFT JOIN experiments e ON r.exp_id = e.exp_id
               ORDER BY r.run_id""",
            con,
        )
        counts = []
        for table in runs["result_table_name"]:
            try:
                counts.append(con.execute(f'SELECT COUNT(*) FROM "{table}"').fetchone()[0])
            except sqlite3.OperationalError:
                counts.append(0)
    runs["n_rows"] = counts
    runs["start"] = pd.to_datetime(runs["run_timestamp"], unit="s")
    kv = pd.DataFrame([{**_parse_keyvals(e), **_parse_keyvals(s)}
                       for e, s in zip(runs["exp_name"], runs["sample_name"])])
    runs = pd.concat([runs, kv], axis=1)
    cols = ["run_id", "sample_name", "exp_name", *kv.columns, "n_rows", "start",
            "is_completed", "parameters"]
    return runs[cols].set_index("run_id")


def run_info(db, run_id: int) -> dict:
    """Parameter specs (name, label, unit, depends_on) and the snapshot for one run."""
    with _connect(db) as con:
        row = con.execute(
            "SELECT result_table_name, run_description, snapshot FROM runs WHERE run_id=?",
            (int(run_id),),
        ).fetchone()
    if row is None:
        raise KeyError(f"run {run_id} not in {db}")
    table, desc, snap = row
    desc = json.loads(desc) if desc else {}
    specs = desc.get("interdependencies", {}).get("paramspecs", [])
    return {
        "table": table,
        "params": {p["name"]: p for p in specs},
        "snapshot": json.loads(snap) if snap else {},
    }


def snapshot_value(db, run_id: int, full_name: str):
    """Value of an instrument parameter recorded in the run snapshot, e.g. 'keithley3_TTG_volt'."""
    snap = run_info(db, run_id)["snapshot"]

    def walk(obj):
        if isinstance(obj, dict):
            if obj.get("full_name") == full_name and "value" in obj:
                return obj["value"]
            for v in obj.values():
                found = walk(v)
                if found is not None:
                    return found
        return None

    return walk(snap)


def load_run(db, run_id: int, names: dict | None = None) -> pd.DataFrame:
    """Load one run as a tidy DataFrame: one row per measured point, one column per parameter.

    QCoDeS often stores each parameter in its own row (sparse); the k-th non-null value
    of every parameter belongs to point k, so we rebuild points that way. This keeps
    point order, so trace/retrace sweeps stay intact.

    names: optional {short_name: qcodes_name} to rename columns, e.g. {"Vtg": "keithley1_BLG_volt"}.
           Names whose column isn't in this file are skipped with a warning.
    """
    info = run_info(db, run_id)
    with _connect(db) as con:
        raw = pd.read_sql_query(f'SELECT * FROM "{info["table"]}" ORDER BY id', con)
    raw = raw.drop(columns="id")
    raw = raw.apply(pd.to_numeric, errors="coerce")

    params = info["params"]
    setpoints = [c for c in raw.columns if c in params and not params[c]["depends_on"]]
    dependents = [c for c in raw.columns if c not in setpoints]

    if not dependents:
        df = raw.reset_index(drop=True)
    else:
        counts = raw[dependents].notna().sum()
        ref = counts.idxmax()                    # most complete dependent defines the points
        npts = int(counts.max())
        df = pd.DataFrame(index=range(npts))
        ref_rows = raw.index[raw[ref].notna()]
        for c in setpoints:
            df[c] = raw.loc[ref_rows, c].to_numpy()
        for c in dependents:
            vals = raw[c].dropna().to_numpy()
            col = np.full(npts, np.nan)
            col[: min(len(vals), npts)] = vals[:npts]
            df[c] = col

    if names:
        # a device file can map columns that only some measurements record (e.g. Vttg):
        # skip the ones this file doesn't have instead of failing
        missing = {k: v for k, v in names.items() if v not in df.columns}
        if missing:
            warnings.warn(f"not in this file, skipped: {missing}", stacklevel=2)
        df = df.rename(columns={v: k for k, v in names.items() if k not in missing})

    df.insert(0, "point", np.arange(len(df)))
    df.insert(0, "run_id", int(run_id))
    df.attrs["setpoints"] = setpoints
    return df


def _add_direction(df: pd.DataFrame, sweep_col: str) -> pd.Series:
    """+1 / -1 for points where `sweep_col` is increasing / decreasing within each run."""
    def per_run(s):
        d = np.sign(np.gradient(s.to_numpy())) if len(s) > 1 else np.zeros(len(s))
        # turning points / flat steps inherit the previous direction
        d = pd.Series(d, index=s.index).replace(0, np.nan).ffill().bfill().fillna(1)
        return d.astype(int)
    return df.groupby("run_id", group_keys=False)[sweep_col].apply(per_run)


def conc(db, start: int | None = None, stop: int | None = None, names: dict | None = None,
         runs=None, type: int = 0, skip: int = 1) -> pd.DataFrame:
    """Concatenate runs start..stop (inclusive) into one DataFrame — Python version of conc().

    type: 0 = all runs, 1 = odd run_ids only, 2 = even run_ids only (same as Igor conc).
    skip: take every `skip`-th run.
    runs: explicit list of run_ids (overrides start/stop).

    Adds 'run_id', 'point' and 'direction' (+1 forward / -1 back along the fast-axis setpoint).
    """
    if runs is None:
        all_ids = list_runs(db).index
        start = all_ids.min() if start is None else start
        stop = all_ids.max() if stop is None else stop
        runs = [r for r in all_ids if start <= r <= stop]
    runs = list(runs)[::skip]
    if type == 1:
        runs = [r for r in runs if r % 2 == 1]
    elif type == 2:
        runs = [r for r in runs if r % 2 == 0]

    with warnings.catch_warnings(record=True) as caught:   # report each warning once, not per run
        warnings.simplefilter("always")
        frames = [load_run(db, r, names=names) for r in runs]
    for msg in dict.fromkeys(str(w.message) for w in caught):
        warnings.warn(msg, stacklevel=2)
    scan = pd.concat(frames, ignore_index=True)

    setpoints = frames[0].attrs.get("setpoints", [])
    if setpoints:
        sweep = setpoints[0]
        if names:
            sweep = {v: k for k, v in names.items()}.get(sweep, sweep)
        scan["direction"] = _add_direction(scan, sweep)
        scan.attrs["sweep"] = sweep

    # attach per-run 'key=value' metadata (e.g. the nominal D of each line)
    meta = list_runs(db).drop(columns=["sample_name", "exp_name", "n_rows", "start",
                                       "is_completed", "parameters"], errors="ignore")
    meta = meta.select_dtypes("number")
    if not meta.empty:
        scan = scan.join(meta.add_prefix("meta_"), on="run_id")
    scan.attrs["db"] = str(db)
    scan.attrs["runs"] = runs
    return scan
