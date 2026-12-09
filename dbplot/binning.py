"""2D/1D binning (bin_image.ipf, bin_average_1D.ipf) and linecuts (Transport_Linecuts.ipf)."""
from __future__ import annotations

from dataclasses import dataclass, field, replace

import numpy as np


@dataclass
class Map:
    """A binned image: z[ix, iy] on evenly spaced x/y (like an Igor wave with SetScale/I).

    z has shape (xpnts, ypnts), same index order as Igor (x = rows/p, y = columns/q).
    """
    z: np.ndarray
    x: np.ndarray
    y: np.ndarray
    counts: np.ndarray | None = None
    name: str = ""
    xname: str = ""
    yname: str = ""
    zname: str = ""
    note: dict = field(default_factory=dict)

    def copy(self, **kw) -> "Map":
        return replace(self, **kw)

    def plot(self, **kw):
        from .plotting import imageplot
        return imageplot(self, **kw)

    def cut_x(self, xvalue):
        """Values along y at the x bin nearest `xvalue` (e.g. R vs D at fixed n)."""
        i = int(np.nanargmin(np.abs(self.x - xvalue)))
        return self.y, self.z[i, :]

    def cut_y(self, yvalue):
        """Values along x at the y bin nearest `yvalue` (e.g. R vs n at fixed D)."""
        j = int(np.nanargmin(np.abs(self.y - yvalue)))
        return self.x, self.z[:, j]

    def __add__(self, o):
        return self.copy(z=self.z + (o.z if isinstance(o, Map) else o))

    def __sub__(self, o):
        return self.copy(z=self.z - (o.z if isinstance(o, Map) else o))

    def __mul__(self, o):
        return self.copy(z=self.z * (o.z if isinstance(o, Map) else o))

    __rmul__ = __mul__

    def __truediv__(self, o):
        return self.copy(z=self.z / (o.z if isinstance(o, Map) else o))


def _bin(values, bins, vmin, vmax):
    """bin_image.ipf: bin(): round((v-min)/(max-min)*(bins-1)); outside [0, bins-1] -> -1."""
    idx = np.round((np.asarray(values, float) - vmin) / (vmax - vmin) * (bins - 1))
    bad = ~np.isfinite(idx) | (idx < 0) | (idx > bins - 1)
    idx = np.where(bad, -1, idx).astype(int)
    return idx


def bin_image(wave_x, wave_y, wave_z, xpnts: int, ypnts: int,
              xmin=None, xmax=None, ymin=None, ymax=None, name: str = "") -> Map:
    """Average scattered (x, y, z) into an xpnts x ypnts grid — port of bin_image().

    Each point goes to the nearest of xpnts evenly spaced x values between xmin and xmax
    (inclusive, like SetScale/I; xmin > xmax is fine). Points outside the range or with NaN
    x/y are dropped. NaN z values are skipped too. Empty bins are NaN.
    min/max default to the data range (wavemin/wavemax).
    """
    x = np.asarray(wave_x, float)
    y = np.asarray(wave_y, float)
    zz = np.asarray(wave_z, float)
    if not (len(x) == len(y) == len(zz)):
        raise ValueError(f"Points are not equal: lx={len(x)} ly={len(y)} lz={len(zz)}")
    xmin = np.nanmin(x) if xmin is None else xmin
    xmax = np.nanmax(x) if xmax is None else xmax
    ymin = np.nanmin(y) if ymin is None else ymin
    ymax = np.nanmax(y) if ymax is None else ymax

    ix = _bin(x, xpnts, xmin, xmax)
    iy = _bin(y, ypnts, ymin, ymax)
    ok = (ix >= 0) & (iy >= 0) & np.isfinite(zz)

    total = np.zeros((xpnts, ypnts))
    counts = np.zeros((xpnts, ypnts))
    np.add.at(total, (ix[ok], iy[ok]), zz[ok])
    np.add.at(counts, (ix[ok], iy[ok]), 1)
    with np.errstate(invalid="ignore", divide="ignore"):
        image = total / counts

    note = dict(Xwave=getattr(wave_x, "name", ""), Ywave=getattr(wave_y, "name", ""),
                Zwave=getattr(wave_z, "name", ""), Xpnts=xpnts, Ypnts=ypnts,
                Xmin=xmin, Xmax=xmax, ymin=ymin, ymax=ymax)
    return Map(z=image, x=np.linspace(xmin, xmax, xpnts), y=np.linspace(ymin, ymax, ypnts),
               counts=counts, name=name or f"{note['Zwave']}_map",
               xname=note["Xwave"], yname=note["Ywave"], zname=note["Zwave"], note=note)


def bin_scan(scan, x: str, y: str, z: str, xpnts: int, ypnts: int,
             xstart=None, xstop=None, ystart=None, ystop=None, where=None) -> Map:
    """bin_image() straight from a scan DataFrame by column names.

    where: optional boolean mask or query string, e.g. "direction == 1" for trace only.
    """
    df = scan
    if where is not None:
        df = scan.query(where) if isinstance(where, str) else scan[where]
    return bin_image(df[x], df[y], df[z], xpnts, ypnts, xstart, xstop, ystart, ystop,
                     name=f"{z}_map")


def suggest_pnts(scan, where=None):
    """(xpnts, ypnts) = (points per one-direction sweep, number of runs).

    More x bins than measured points per sweep leaves empty (NaN) stripes in the map.
    Trace and retrace can have different step sizes, so pass the same `where` you bin with,
    e.g. suggest_pnts(scan, "direction == 1"). Without `where`, the larger of the two is used.
    """
    df = scan
    if where is not None:
        df = scan.query(where) if isinstance(where, str) else scan[where]
    if "direction" in df:
        per = df.groupby(["run_id", "direction"]).size().groupby("direction").median().max()
    else:
        per = df.groupby("run_id").size().median()
    return int(per), int(df["run_id"].nunique())


def bin_average_1D(x, y, npts: int, xmin=None, xmax=None):
    """Average y into npts evenly spaced x bins. Returns (x_centers, y_mean, counts)."""
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    xmin = np.nanmin(x) if xmin is None else xmin
    xmax = np.nanmax(x) if xmax is None else xmax
    ix = _bin(x, npts, xmin, xmax)
    ok = (ix >= 0) & np.isfinite(y)
    total = np.bincount(ix[ok], weights=y[ok], minlength=npts)
    counts = np.bincount(ix[ok], minlength=npts).astype(float)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.linspace(xmin, xmax, npts), total / counts, counts
