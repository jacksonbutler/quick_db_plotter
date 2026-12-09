"""Command line: quick look at a .db without opening a notebook.

    dbplot FILE.db                         # list runs
    dbplot FILE.db -d devices/s24_D1.yaml  # n-D map of R for all runs
    dbplot FILE.db -d dev.yaml -z R --runs 1 151 --xpnts 201 --ypnts 151 --log -o R.png
    dbplot FILE.db --run 5 -x Vtg -y R -d dev.yaml   # one linecut
"""
from __future__ import annotations

import argparse

import matplotlib.pyplot as plt
import pandas as pd

from . import binning, load, plotting, transforms


def main(argv=None):
    p = argparse.ArgumentParser(prog="dbplot", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("db")
    p.add_argument("-d", "--device", help="device YAML (capacitances, gains, column names)")
    p.add_argument("--runs", nargs=2, type=int, metavar=("START", "STOP"))
    p.add_argument("--run", type=int, help="plot a single run as a line")
    p.add_argument("-x", default="n")
    p.add_argument("-y", default="D")
    p.add_argument("-z", default="R")
    p.add_argument("--xpnts", type=int, default=None, help="default: points per sweep")
    p.add_argument("--ypnts", type=int, default=None, help="default: number of runs")
    p.add_argument("--vmin", type=float)
    p.add_argument("--vmax", type=float)
    p.add_argument("--log", action="store_true")
    p.add_argument("--cmap", default="RdBu_r")
    p.add_argument("--direction", type=int, choices=[1, -1], help="trace (1) or retrace (-1) only")
    p.add_argument("--no-round", action="store_true", help="turn gate rounding (gate_res) off")
    p.add_argument("--round", action="store_true", help="turn gate rounding (gate_res) on")
    p.add_argument("-o", "--out", help="save figure here instead of showing it")
    a = p.parse_args(argv)

    if not a.device:
        with pd.option_context("display.max_rows", 500, "display.width", 200):
            print(load.list_runs(a.db).drop(columns=["parameters"]))
        return

    dev = transforms.Device.from_yaml(a.device)
    runs = [a.run] if a.run else None
    start, stop = (a.runs if a.runs else (None, None))
    scan = load.conc(a.db, start, stop, names=dev.names, runs=runs)
    if {"Vtg", "Vbg"} <= set(scan.columns):
        rg = False if a.no_round else (True if a.round else None)
        transforms.add_nD(scan, dev, round_gates=rg)
    if {"V_x", "I_x"} <= set(scan.columns):
        transforms.add_R(scan, "V_x", "I_x", dev)
    where = f"direction == {a.direction}" if a.direction else None

    if a.run:
        df = scan if where is None else scan.query(where)
        plotting.plot(df[a.x] * plotting._scale_for(a.x, None), df[a.y],
                      plotting._label_for(a.x, None), a.y, logy=a.log)
    else:
        xpnts, ypnts = binning.suggest_pnts(scan, where)
        m = binning.bin_scan(scan, a.x, a.y, a.z, a.xpnts or xpnts, a.ypnts or ypnts, where=where)
        plotting.imageplot(m, cmap=a.cmap, vmin=a.vmin, vmax=a.vmax, log=a.log)
    if a.out:
        plt.savefig(a.out, dpi=200)
        print(f"saved {a.out}")
    else:
        plt.show()


if __name__ == "__main__":
    main()
