import numpy as np
from thomas import thomas

# Soil Constants (Clay Loam - Carsel & Parrish, 1988)
thetar = 0.095
thetas = 0.410
alpha = 0.019
n = 1.31
m = 1.0 - 1.0 / n   # ~0.2366
l = 0.5
ks = 6.24

# 1D Vertical Grid (100 cm depth, 50 nodes -> dz = 2 cm)
L_SOIL = 100.0
N_NODES = 50
DZ = L_SOIL / N_NODES
ROOT_DEPTH = 40.0
ROOT_MASK = (np.arange(N_NODES) * DZ + 0.5 * DZ) >= (L_SOIL - ROOT_DEPTH)


def sw_retention(h):
    h_arr = np.asarray(h, dtype=float)
    theta = np.where(
        h_arr < 0.0,
        thetar + (thetas - thetar) / (1.0 + (alpha * np.abs(h_arr)) ** n) ** m,
        thetas,
    )
    return theta


def hydraulic_compatibility(h):
    se = (0.27 - thetar) / (thetas - thetar)
    se = np.clip(se, 1e-12, 1.0)
    return ks * (se ** l) * (1.0 - (1.0 - se ** (1.0 / m)) ** m) ** 2


def moisture_capacity(h):
    """Specific moisture capacity C(h) = d(theta)/dh."""
    h_arr = np.asarray(h, dtype=float)
    c = np.zeros_like(h_arr)
    unsat = h_arr < 0.0
    ah = alpha * np.abs(h_arr[unsat])
    c[unsat] = (
        alpha * m * n * (thetas - thetar)
        * (ah ** (n - 1.0))
        * ((1.0 + ah ** n) ** (-m - 1.0))
    )
    return c


def root_uptake(h, et0_day):
    """Feddes root water extraction sink S(h) in day^-1."""
    tp = 0.75 * et0_day
    s_max = tp / ROOT_DEPTH

    stress = np.zeros_like(h, dtype=float)
    stress[h >= -150.0] = 1.0
    mid = (h < -150.0) & (h > -15000.0)
    stress[mid] = (h[mid] + 15000.0) / (-150.0 + 15000.0)

    s = np.zeros_like(h, dtype=float)
    s[ROOT_MASK] = s_max * stress[ROOT_MASK]
    return s


def richards_eqn(h_prev, q_top, et0_day, dt):
    """Advances pressure head h by one implicit time step dt using Newton-Raphson + Thomas."""
    h = h_prev.copy()
    theta_old = sw_retention(h_prev)
    eps = 1e-5
    SS = 1e-4  # cm^-1, specific storage; keeps Jacobian non-singular when saturated

    for _ in range(25):
        theta_cur = sw_retention(h)
        c_cur = moisture_capacity(h)
        k_cur = hydraulic_compatibility(h)
        dk_cur = (hydraulic_compatibility(h + eps) - k_cur) / eps
        s_cur = root_uptake(h, et0_day)
        ds_cur = (root_uptake(h + eps, et0_day) - s_cur) / eps

        # Inter-nodal conductivities and upward fluxes
        k_half = 0.5 * (k_cur[:-1] + k_cur[1:])
        grad_h = (h[1:] - h[:-1]) / DZ + 1.0
        q_int = -k_half * grad_h

        # Top boundary = -q_top, Bottom boundary = free drainage (-k_cur[0])
        q_up = np.append(q_int, -q_top)
        q_dn = np.insert(q_int, 0, -k_cur[0])

        # Residual R(h)
        res = (theta_cur - theta_old) / dt + SS * (h - h_prev) / dt + (q_up - q_dn) / DZ + s_cur
        if np.max(np.abs(res)) < 1e-6:
            break

        # Jacobian derivatives
        dq_int_dhi = -0.5 * dk_cur[:-1] * grad_h + k_half / DZ
        dq_int_dhip1 = -0.5 * dk_cur[1:] * grad_h - k_half / DZ

        dq_up_dhi = np.append(dq_int_dhi, 0.0)
        dq_dn_dhi = np.insert(dq_int_dhip1, 0, -dk_cur[0])

        # Format diagonals to match thomas(a, b, c, d) in thomas.py (all length N)
        a_sub = np.insert(-dq_int_dhi / DZ, 0, 0.0)       # Sub-diagonal (a[0] unused)
        b_main = (c_cur + SS) / dt + (dq_up_dhi - dq_dn_dhi) / DZ + ds_cur
        c_sup = np.append(dq_int_dhip1 / DZ, 0.0)         # Super-diagonal (c[-1] unused)

        dh = thomas(a_sub, b_main, c_sup, -res)
        h += np.clip(dh, -50.0, 50.0)

    return h


def simulate_season(et0_arr, precip_arr, irrig_interval=7, canal_dose=4.5):
    """Runs the 120-day season and returns total root uptake W_total (cm) & moisture series."""
    n_days = len(et0_arr)
    h = np.full(N_NODES, -80.0)
    substeps = 24
    dt = 1.0 / substeps

    daily_uptake = np.zeros(n_days)
    root_moisture = np.zeros(n_days)

    for day in range(n_days):
        is_irrig = (day % irrig_interval == 0)
        q_top = (canal_dose if is_irrig else 0.0) + precip_arr[day] - 0.25 * et0_arr[day]

        day_u = 0.0
        for _ in range(substeps):
            h = richards_eqn(h, q_top, et0_arr[day], dt)
            day_u += np.sum(root_uptake(h, et0_arr[day])) * DZ * dt

        daily_uptake[day] = day_u
        root_moisture[day] = np.mean(sw_retention(h)[ROOT_MASK])

    return np.sum(daily_uptake), root_moisture, sw_retention(h)