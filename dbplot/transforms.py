"""Gate -> (n, D), V/I -> R, and map symmetrization.

Mirrors nd_many.ipf (n_many / D_many / R_many), gates.ipf, round.ipf (gate_res),
s24/n_d_bilayer.ipf and s24/symmetrization.ipf. Units match the Igor code:

    Ctg, Cbg, Cttg : capacitance / e   [m^-2 V^-1]
    n              : [m^-2]     (1e16 m^-2 = 1e12 cm^-2)
    D              : [V/m]      (1e9 V/m  = 1 V/nm)
"""
from __future__ import annotations

import ast
import operator
from dataclasses import dataclass, field, asdict
from pathlib import Path

import numpy as np
import yaml

from .constants import ec as _ec, e0 as _e0, h as _h

_OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
        ast.Div: operator.truediv, ast.Pow: operator.pow, ast.USub: operator.neg,
        ast.UAdd: operator.pos}


def _eval_number(value, env: dict) -> float:
    """A number, or an arithmetic formula string using names in env (no other code is run)."""
    if isinstance(value, (int, float)):
        return float(value)

    def ev(node):
        if isinstance(node, ast.Expression):
            return ev(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return float(node.value)
        if isinstance(node, ast.Name):
            if node.id not in env:
                raise NameError(f"unknown name '{node.id}' (available: {sorted(env)})")
            return float(env[node.id])
        if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
            return _OPS[type(node.op)](ev(node.left), ev(node.right))
        if isinstance(node, ast.UnaryOp) and type(node.op) in _OPS:
            return _OPS[type(node.op)](ev(node.operand))
        raise ValueError("only numbers, + - * / **, parentheses and names are allowed")

    return ev(ast.parse(str(value).strip(), mode="eval"))


def gate_res(gate, res: float = 5e-4, threshold: float = 2.0):
    """Round gate voltages to the nearest 500 uV (round.ipf: gate_res).

    Only points with |V| >= threshold are rounded: below 2 V the source meter is on its
    2 V range and the read-back is already fine-grained, so those values are kept as is.
    threshold=0 rounds everything (the original Igor behavior).
    """
    g = np.asarray(gate, dtype=float)
    return np.where(np.abs(g) >= threshold, np.round(g / res) * res, g)


def Vtgeff(Vtg, Vc):
    """gates.ipf, 'Contacts' gate scheme."""
    return np.asarray(Vtg) - np.asarray(Vc)


def Vbgeff(Vtg, Vc):
    """gates.ipf, 'Contacts' gate scheme."""
    return -np.asarray(Vc)


@dataclass
class Device:
    """The Igor globals (Ctg, Cbg, noff, doff, Dpolarity, Cttg) for one device.

    Fill these in once per device in a YAML file under devices/ and load with
    Device.from_yaml(...). `names` maps short names (Vtg, Vbg, V_x, I_x, ...) to the
    QCoDeS column names in the .db.

    Numeric fields in the YAML can be plain numbers or short formulas using ec, e0, h, pi
    and any numeric field defined above them, e.g.  Cttg: 3.4*e0/(30e-9*ec)
    """
    ec: float = _ec    # electron charge (C), used in the D formulas
    e0: float = _e0    # vacuum permittivity (F/m), used in the D formulas
    Ctg: float = np.nan
    Cbg: float = np.nan
    noff: float = 0.0
    doff: float = 0.0
    Dpolarity: float = 1.0
    Cttg: float = np.nan
    Vttg: float | None = None  # fixed TTG voltage when it isn't a measured column
    Vgain: float = 1.0     # R_many(..., Vgain=...)
    Igain: float = 1.0
    round_gates: bool = True   # gate_res() like n_many/D_many, applied only where |V| >= round_above
    round_above: float = 2.0   # V; below this the source meter needs no rounding
    round_res: float = 5e-4    # V
    gate_scheme: str = ""     # "" or "Contacts"
    names: dict = field(default_factory=dict)
    notes: str = ""

    @classmethod
    def from_yaml(cls, path) -> "Device":
        with open(Path(path).expanduser()) as f:
            d = yaml.safe_load(f) or {}
        unknown = [k for k in d if k not in cls.__dataclass_fields__]
        if unknown:
            raise KeyError(f"{path}: unknown keys {unknown}")
        numeric = ("ec", "e0", "Ctg", "Cbg", "noff", "doff", "Dpolarity", "Cttg", "Vttg",
                   "Vgain", "Igain", "round_above", "round_res")
        # names usable inside formulas; ec/e0 from the file override the defaults
        env = {"ec": _ec, "e0": _e0, "h": _h, "pi": np.pi}
        known = {}
        for k, v in d.items():               # file order, so later fields can use earlier ones
            if k in numeric and v is not None:
                try:
                    v = _eval_number(v, env)
                except Exception as err:
                    raise ValueError(f"{path}: can't evaluate {k}: {v!r} ({err})") from None
                env[k] = v
            known[k] = v
        return cls(**known)

    def summary(self) -> str:
        """The values in use (formulas already evaluated), with handy unit conversions."""
        def c(v):
            if v is None or (isinstance(v, float) and np.isnan(v)):
                return "not set"
            return f"{v:.5g} m^-2 V^-1  (= {v * 1e-16:.5g} x1e12 cm^-2/V)"
        lines = [
            f"Ctg       = {c(self.Ctg)}",
            f"Cbg       = {c(self.Cbg)}",
            f"Cttg      = {c(self.Cttg)}",
            f"noff      = {self.noff:.5g} m^-2",
            f"doff      = {self.doff:.5g} V/m",
            f"Dpolarity = {self.Dpolarity:g}",
            f"Vttg      = {'from data / file name' if self.Vttg is None else f'{self.Vttg:g} V'}",
            f"ec        = {self.ec:.5g} C",
            f"e0        = {self.e0:.5g} F/m",
            f"Vgain     = {self.Vgain:g},  Igain = {self.Igain:g}",
            f"rounding  = {'on' if self.round_gates else 'off'} (|V| >= {self.round_above:g} V, {self.round_res * 1e6:g} uV)",
        ]
        return "\n".join(lines)

    def __str__(self):
        return self.summary()

    def to_yaml(self, path):
        with open(path, "w") as f:
            yaml.safe_dump(asdict(self), f, sort_keys=False)

    def replace(self, **kw) -> "Device":
        """Copy with some values overridden (like the *_override args in n_many)."""
        d = asdict(self)
        d.update(kw)
        return Device(**d)


def _effective_gates(Vtg, Vc, dev: Device, round_gates=None):
    """round_gates: None = use dev.round_gates, True/False = override for this call."""
    Vtg = np.asarray(Vtg, dtype=float)
    Vc = np.asarray(Vc, dtype=float)
    if dev.round_gates if round_gates is None else round_gates:
        Vtg = gate_res(Vtg, dev.round_res, dev.round_above)
        Vc = gate_res(Vc, dev.round_res, dev.round_above)
    if dev.gate_scheme.lower() == "contacts":
        return Vtgeff(Vtg, Vc), Vbgeff(Vtg, Vc)
    return Vtg, Vc


def n_from_gates(Vtg, Vbg, dev: Device, round_gates=None):
    """n = Ctg*Vtg + Cbg*Vbg - noff   [m^-2]   (n_many)

    round_gates: None = use the device setting, True/False = gate_res() on/off for this call.
    """
    vt, vb = _effective_gates(Vtg, Vbg, dev, round_gates)
    noff = 0.0 if np.isnan(dev.noff) else dev.noff
    return dev.Ctg * vt + dev.Cbg * vb - noff


def D_from_gates(Vtg, Vbg, dev: Device, round_gates=None):
    """D = Dpolarity * ec*(Ctg*Vtg - Cbg*Vbg)/(2*e0) - doff   [V/m]   (D_many)

    round_gates: None = use the device setting, True/False = gate_res() on/off for this call.
    """
    vt, vb = _effective_gates(Vtg, Vbg, dev, round_gates)
    doff = 0.0 if np.isnan(dev.doff) else dev.doff
    return dev.Dpolarity * dev.ec * (dev.Ctg * vt - dev.Cbg * vb) / (2 * dev.e0) - doff


def gates_from_nD(n, D, dev: Device):
    """Inverse of n_from_gates / D_from_gates (ignores gate rounding). Returns (Vtg, Vbg)."""
    noff = 0.0 if np.isnan(dev.noff) else dev.noff
    doff = 0.0 if np.isnan(dev.doff) else dev.doff
    a = np.asarray(n) + noff                                         # Ctg Vt + Cbg Vb
    b = (np.asarray(D) + doff) * 2 * dev.e0 / (dev.ec * dev.Dpolarity)   # Ctg Vt - Cbg Vb
    return (a + b) / (2 * dev.Ctg), (a - b) / (2 * dev.Cbg)


def n_bilayer(Vtg, Vttg, dev: Device):
    """s24/n_d_bilayer.ipf: n = Cttg*(Vttg - Vtg) - Ctg*Vtg"""
    Vtg, Vttg = np.asarray(Vtg), np.asarray(Vttg)
    return dev.Cttg * (Vttg - Vtg) - dev.Ctg * Vtg


def D_bilayer(Vtg, Vttg, dev: Device):
    """s24/n_d_bilayer.ipf: D = ec*(Cttg*(Vttg - Vtg) + Ctg*Vtg)/(2*e0)"""
    Vtg, Vttg = np.asarray(Vtg), np.asarray(Vttg)
    return dev.ec * (dev.Cttg * (Vttg - Vtg) + dev.Ctg * Vtg) / (2 * dev.e0)


def vttg_from_filename(path):
    """Fixed TTG voltage from a file name like '..._TTG0V_...' or '..._TTG-1p5V_...' (None if absent)."""
    import re
    m = re.search(r"TTG(-?\d+(?:p\d+)?)V", Path(str(path)).name)
    return float(m.group(1).replace("p", ".")) if m else None


def add_bilayer(scan, dev: Device, Vtg: str = "Vtg", Vttg: str = "Vttg", Vttg_value=None):
    """Add Vttg, nbilayer [m^-2] and Dbilayer [V/m] columns (s24 plot_scanN:
    nbilayer_scan = n_bilayer(Vtg_scan, Vttg_scan), Dbilayer_scan = D_bilayer(...)).

    Where the TTG voltage comes from, in order:
      1. Vttg_value, if given
      2. the measured column `Vttg` (map it in the device YAML `names:`)
      3. dev.Vttg from the YAML
      4. 'TTG<V>V' in the .db file name (e.g. TTG0V -> 0 V)
    """
    if dev.Cttg is None or np.isnan(dev.Cttg):
        raise ValueError("Cttg is not set: put the TTG capacitance (C/e, m^-2 V^-1) in the "
                         "device YAML as `Cttg:` or pass dev.replace(Cttg=...).")
    if Vttg_value is not None:
        scan[Vttg] = float(Vttg_value)
    elif Vttg not in scan.columns:
        val = dev.Vttg if dev.Vttg is not None else vttg_from_filename(scan.attrs.get("db", ""))
        if val is None:
            raise ValueError("No TTG voltage: map a measured column to 'Vttg' in names:, set "
                             "`Vttg:` in the device YAML, or pass Vttg_value=...")
        scan[Vttg] = float(val)
    scan["nbilayer"] = n_bilayer(scan[Vtg], scan[Vttg], dev)
    scan["Dbilayer"] = D_bilayer(scan[Vtg], scan[Vttg], dev)
    return scan


def resistance(V, I, Vgain: float = 1.0, Igain: float = 1.0):
    """R = (V*Vgain)/(I*Igain)   (R_many)"""
    return (np.asarray(V) * Vgain) / (np.asarray(I) * Igain)


def add_nD(scan, dev: Device, Vtg: str = "Vtg", Vbg: str = "Vbg", n: str = "n", D: str = "D",
           round_gates=None):
    """Add n and D columns to a scan DataFrame in place (and return it).

    round_gates: None = use the device setting, True/False = gate_res() on/off.
    """
    scan[n] = n_from_gates(scan[Vtg], scan[Vbg], dev, round_gates)
    scan[D] = D_from_gates(scan[Vtg], scan[Vbg], dev, round_gates)
    return scan


def add_R(scan, V: str, I: str, dev: Device | None = None, name: str = "R",
          Vgain: float | None = None, Igain: float | None = None):
    """Add a resistance column R = V*Vgain/(I*Igain) to a scan DataFrame in place."""
    Vgain = Vgain if Vgain is not None else (dev.Vgain if dev else 1.0)
    Igain = Igain if Igain is not None else (dev.Igain if dev else 1.0)
    scan[name] = resistance(scan[V], scan[I], Vgain, Igain)
    return scan


def fit_gate_params(Vtg, Vbg, n, D):
    """Solve for (Ctg, Cbg, noff, doff) from >=4 points with known gate voltages and n, D.

    Useful to recover the capacitances a sweep was programmed with, e.g. from the corners
    of an n-D map whose nominal n/D range is in the run name. Least squares, Dpolarity=+1.
    """
    Vtg, Vbg, n, D = map(lambda a: np.asarray(a, float), (Vtg, Vbg, n, D))
    k = _ec / (2 * _e0)
    # n = Ctg Vt + Cbg Vb - noff ;  D/k = Ctg Vt - Cbg Vb - doff/k
    A = np.zeros((2 * len(n), 4))
    y = np.concatenate([n, D / k])
    A[: len(n), 0], A[: len(n), 1], A[: len(n), 2] = Vtg, Vbg, -1
    A[len(n):, 0], A[len(n):, 1], A[len(n):, 3] = Vtg, -Vbg, -1
    (Ctg, Cbg, noff, doff_k), *_ = np.linalg.lstsq(A, y, rcond=None)
    return {"Ctg": Ctg, "Cbg": Cbg, "noff": noff, "doff": doff_k * k}


def symmetrize(map_a, map_b, sign: float = 1.0):
    """(sym, antisym) = ((a+b)/2, sign*(a-b)/2)   (s24/symmetrization.ipf)

    Accepts Map objects (returns Maps) or arrays.
    """
    from .binning import Map
    if isinstance(map_a, Map):
        sym = map_a.copy(z=(map_a.z + map_b.z) / 2, name=f"{map_a.name}_symm")
        anti = map_a.copy(z=sign * (map_a.z - map_b.z) / 2, name=f"{map_a.name}_antisym")
        return sym, anti
    a, b = np.asarray(map_a), np.asarray(map_b)
    return (a + b) / 2, sign * (a - b) / 2
