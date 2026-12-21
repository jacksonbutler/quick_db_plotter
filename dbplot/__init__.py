"""dbplot: quick plots of QCoDeS .db files, laid out like the Igor plot_scan workflow.

    import dbplot as dp
    dp.list_runs(db)                                  # what is in the file
    dev  = dp.Device.from_yaml("devices/s24_D1.yaml") # Ctg, Cbg, noff, doff, gains, names
    scan = dp.conc(db, 1, 151, names=dev.names)       # concatenate runs
    dp.add_nD(scan, dev); dp.add_R(scan, "V_x", "I_x", dev)
    R_map = dp.bin_scan(scan, "n", "D", "R", 201, 151)
    dp.imageplot(R_map, zlabel=dp.RxxkOhmLabel, zscale=1e-3)
"""
from .constants import *  # noqa: F401,F403  (h, ec, e0 and the label strings)
from .load import list_runs, load_run, conc, run_info, snapshot_value
from .transforms import (Device, gate_res, Vtgeff, Vbgeff, n_from_gates, D_from_gates,
                         gates_from_nD, n_bilayer, D_bilayer, add_bilayer, vttg_from_filename,
                         resistance, add_nD, add_R,
                         fit_gate_params, symmetrize)
from .binning import Map, bin_image, bin_scan, bin_average_1D, suggest_pnts
from .plotting import (imageplot, imagescale, plot, plot_runs, scatter_image, plot_bilayer,
                       panels, set_fig_width, click_readout,
                       load_igor_colortable)
from .workflow import plot_scan
from .dat import load_dat, list_dat, conc_dat, save_scan, load_scan
from .iv import add_vbias, add_dIdV, plot_iv, mark_iv, BLUEBLACKRED

__version__ = "0.1.0"
