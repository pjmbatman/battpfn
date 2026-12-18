"""Nondimensionalisation shared by the prior generator, the real-cell loader and the features.

Per-cell reference scales (available at prediction time, no label leakage):
  Q_ref    measured initial capacity (median of the capacity label over the first few cycles; never the nominal capacity)
  V_min, V_max, dV_w = V_max - V_min   the cell's cut-off voltages
  T_amb    ambient (chamber) temperature

Derived quantities:
  C-rate   c   = I / (Q_ref / 1 h)
  EFC      equivalent full cycles = cumulative discharged Ah / Q_ref
  v*       = (V - V_min) / dV_w
  SOH(n)   = Q_meas(n) / Q_ref
"""
import numpy as np

T_REF = 298.15          # K
R_GAS = 8.314           # J/mol/K
N_VGRID = 64            # points of the v* grid used for the Q(v*) curves
VGRID = np.linspace(0.02, 0.98, N_VGRID)   # the exact cut-offs, where curves are ill-defined, are avoided


def arrhenius(Ea_J, T_K, T_ref=T_REF, xp=np):
    """Rate multiplier relative to T_ref (Ea > 0: faster when hotter)."""
    return xp.exp(Ea_J / R_GAS * (1.0 / T_ref - 1.0 / T_K))


def q_ref_from_labels(efc, q_label, efc_max=6.0):
    """Q_ref = median of the measured capacity over the first few EFC."""
    efc = np.asarray(efc); q = np.asarray(q_label)
    m = (efc <= efc_max) & np.isfinite(q)
    if m.sum() == 0:
        m = np.isfinite(q)
        return float(np.median(q[m][:3]))
    return float(np.median(q[m]))
