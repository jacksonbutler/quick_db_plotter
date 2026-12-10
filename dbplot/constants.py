"""Global constants and axis labels (mirrors initialize.ipf)."""

h = 4.136e-15   # Planck constant (eV s)
ec = 1.602e-19  # electron charge (C)
e0 = 8.854e-12  # vacuum permittivity (F/m)
h_e2 = 25812.807  # h/e^2 (Ohm)

# Labels are written for the default plotting scales:
#   n stored in m^-2  -> plotted in 1e12 cm^-2 (scale 1e-16)
#   D stored in V/m   -> plotted in V/nm      (scale 1e-9)
nlabel = r"$n$ ($10^{12}$ cm$^{-2}$)"
Dlabel = r"$D$ (V/nm)"
DmVnmLabel = r"$D$ (mV/nm)"
dudnlabel = r"$\partial\mu/\partial n$ (eV nm$^2$)"
CCstdLabel = r"$C/C_\mathrm{std}$"
RxxkOhmLabel = r"$R_{xx}$ (k$\Omega$)"
RxxohmLabel = r"$R_{xx}$ ($\Omega$)"
RxykOhmLabel = r"$R_{xy}$ (k$\Omega$)"
RxyohmLabel = r"$R_{xy}$ ($\Omega$)"
Rxxhe2Label = r"$R_{xx}$ ($h/e^2$)"
Rxyhe2Label = r"$R_{xy}$ ($h/e^2$)"
vmoireLabel = r"$\nu_\mathrm{moir\'e}$"
nbilayerLabel = r"$n_\mathrm{bilayer}$ ($10^{12}$ cm$^{-2}$)"
DbilayerLabel = r"$D_\mathrm{bilayer}$ (V/nm)"
VttgLabel = r"$V_\mathrm{TTG}$ (V)"

VbiasLabel = r"$V_\mathrm{Bias}$ (mV)"
IbiasLabel = r"$I$ (nA)"
dIdVLabel = r"$dI/dV$ ($\mu$S)"

# default axis/color scaling used by the plotting helpers, keyed by column name
DEFAULT_SCALES = {"n": 1e-16, "D": 1e-9, "nbilayer": 1e-16, "Dbilayer": 1e-9,
                  "VBiasFull": 1e3, "VBias": 1e3, "VBias2": 1e3,
                  "IBias": 1e9, "IBias2": 1e9, "dIdV": 1e6}
DEFAULT_LABELS = {"n": nlabel, "D": Dlabel, "nbilayer": nbilayerLabel,
                  "Dbilayer": DbilayerLabel, "Vttg": VttgLabel,
                  "VBiasFull": VbiasLabel, "VBias": VbiasLabel, "IBias": IbiasLabel,
                  "dIdV": dIdVLabel}
