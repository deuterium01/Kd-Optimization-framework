# kd_opt_framework_v10_interactive.py
#
# Interactive Kd-optimization framework with physically consistent
# load recovery (R_load <= 1) and user-driven targets for:
#   - number of wanted / unwanted metals
#   - feed concentrations (mol/L) and feed volume (L)
#   - target load recovery per wanted metal
#   - target elution recoveries per wanted metal per step
#   - qmax (mol/g) and resin mass (g), with auto-increase of resin
#     mass to ensure sufficient capacity to meet target load recovery.
#
# Core binding / elution logic is based on the v10b patch that fixes
# the R_load > 1 issue via an explicit "apply_load_binding_cap" step.
#
# Dependencies: numpy, scipy

from __future__ import annotations

import numpy as np
from dataclasses import dataclass
from typing import List, Tuple, Dict, Any
from math import log10
from scipy.optimize import differential_evolution, minimize

EPS = 1e-12


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------

@dataclass
class SystemConfig:
    species: List[str]
    wanted_idx: List[int]
    unwanted_idx: List[int]
    n_elute: int
    feed_conc: np.ndarray      # mol/L, shape (n_species,)
    feed_vol: float            # L
    resin_mass: float          # g
    qmax: float                # mol/g
    target_load_rec: np.ndarray        # shape (n_species,)
    target_elute_rec: np.ndarray       # shape (n_species, n_elute)
    w_load: float = 1.0
    w_rec: float = 1.0
    w_pur: float = 1.0
    w_resid: float = 1.0
    lam_kd: float = 0.0        # optional regularization on log10(Kd)


# ---------------------------------------------------------------------------
# Physically consistent load binding (fixes R_load > 1)
# ---------------------------------------------------------------------------

def apply_load_binding_cap(
    n_feed: np.ndarray,
    qmax_mol_per_g: float,
    resin_mass_g: float,
    kd_stage: np.ndarray,
    wanted_mask: np.ndarray
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Guarantees:
        0 <= n_bound_i <= n_feed_i  for every i
    and
        sum_i n_bound_i <= qmax * resin_mass.

    Implementation:
      - Only wanted species (e.g., RE1, RE2, RE3) are allowed to bind.
      - We assign an "affinity weight" w_i = n_feed_i / Kd_i for wanted species.
      - Allocate total capacity q_total = qmax * resin_mass across wanted
        species proportional to w_i.
      - Finally, clip n_bound_i <= n_feed_i.

    Parameters
    ----------
    n_feed : array (n_species,)
        Moles fed to the column in the load step.
    qmax_mol_per_g : float
        Langmuir saturation capacity (mol/g of protein).
    resin_mass_g : float
        Protein (resin) mass in the column (g).
    kd_stage : array (n_species,)
        Kd values for the LOAD stage (mol/L).
    wanted_mask : bool array (n_species,)
        True for wanted metals (RE-type), False for unwanted (Na, Ca, ...).

    Returns
    -------
    n_bound : array (n_species,)
        Moles bound on the resin after loading.
    n_unbound : array (n_species,)
        Moles remaining in solution after loading.
    """
    n_feed = np.asarray(n_feed, dtype=float)
    n_species = n_feed.size
    kd_stage = np.asarray(kd_stage, dtype=float)
    wanted_mask = np.asarray(wanted_mask, dtype=bool)

    n_bound = np.zeros_like(n_feed)
    q_total = qmax_mol_per_g * resin_mass_g  # total mol capacity

    if q_total <= 0.0:
        # No binding possible
        return n_bound, n_feed.copy()

    # Affinity-like weight: more moles & smaller Kd -> more binding.
    # Only wanted species are allowed to bind.
    w = np.zeros_like(n_feed)
    w[wanted_mask] = n_feed[wanted_mask] / np.maximum(kd_stage[wanted_mask], EPS)
    w_sum = np.sum(w)

    if w_sum <= 0.0:
        # No wanted moles, or Kd -> infinity
        return n_bound, n_feed.copy()

    # Allocate capacity across wanted species
    n_bound[wanted_mask] = q_total * w[wanted_mask] / w_sum

    # CRITICAL FIX: no species may bind more than is present in the feed
    n_bound = np.minimum(n_bound, n_feed)

    # Mass balance
    n_unbound = n_feed - n_bound

    return n_bound, n_unbound


# ---------------------------------------------------------------------------
# System simulation (LOAD + ELUTION)
# ---------------------------------------------------------------------------

def simulate_system(cfg: SystemConfig,
                    kd_matrix: np.ndarray) -> Dict[str, Any]:
    """
    Simulate LOAD + ELUTION steps for a given Kd matrix.

    kd_matrix has shape (1 + n_elute, n_species), with rows:
        row 0      -> LOAD
        row 1..S   -> ELUTE 1..S
    """
    species = cfg.species
    n_spec = len(species)
    n_elute = cfg.n_elute
    assert kd_matrix.shape == (1 + n_elute, n_spec)

    # ------------------ 1) LOAD STEP ------------------
    n_feed = cfg.feed_conc * cfg.feed_vol  # mol
    kd_load = kd_matrix[0, :]

    wanted_mask = np.zeros(n_spec, dtype=bool)
    wanted_mask[cfg.wanted_idx] = True

    # Physically consistent load binding with explicit cap
    n_bound_load, n_unbound = apply_load_binding_cap(
        n_feed=n_feed,
        qmax_mol_per_g=cfg.qmax,
        resin_mass_g=cfg.resin_mass,
        kd_stage=kd_load,
        wanted_mask=wanted_mask,
    )

    # Load recovery (fraction of feed captured on resin)
    R_load = np.zeros(n_spec)
    nonzero_feed = np.where(n_feed > EPS)[0]
    R_load[nonzero_feed] = n_bound_load[nonzero_feed] / n_feed[nonzero_feed]

    # ------------------ 2) ELUTION STEPS ------------------
    # By design, we take V_elute = feed_vol (same volume per step)
    V_elute = cfg.feed_vol  # currently only needed for printing C = n/V

    # Start with everything on resin after LOAD
    n_on_resin = n_bound_load.copy()
    elution_n = np.zeros((n_elute, n_spec))  # moles eluted in each step

    # Simple Kd-based desorption: monotonic in 1/Kd, so optimizer can still
    # create selective elution patterns across steps.
    for s in range(n_elute):
        kd_s = kd_matrix[1 + s, :]  # Kd in this elution step

        # Desorption fraction in (0,1) for each species:
        # Strongly bound (large Kd) -> small fraction; weakly bound
        # (small Kd) -> large fraction.
        K_ref = 1e-3  # reference scale (1 mM); can be tuned if desired
        f_desorb = 1.0 / (1.0 + kd_s / K_ref)
        f_desorb = np.clip(f_desorb, 0.0, 1.0)

        n_desorb = f_desorb * n_on_resin

        # Safety: never desorb more than remains on the resin
        n_desorb = np.minimum(n_desorb, n_on_resin)

        n_on_resin -= n_desorb
        elution_n[s, :] = n_desorb

    # ------------------ 3) MASS BALANCE CHECK ------------------
    n_total_initial = n_feed
    n_total_final = n_unbound + np.sum(elution_n, axis=0) + n_on_resin
    residual = n_total_final - n_total_initial

    # ------------------ 4) METRICS -----------------------------
    # (a) Total elution recovery per species
    R_elute_total = np.zeros(n_spec)
    nonzero_feed = np.where(n_feed > EPS)[0]
    R_elute_total[nonzero_feed] = (
        np.sum(elution_n[:, nonzero_feed], axis=0) / n_feed[nonzero_feed]
    )

    # (b) Per-step recovery
    R_elute = np.zeros_like(elution_n)
    for i in nonzero_feed:
        R_elute[:, i] = elution_n[:, i] / n_feed[i]

    # (c) Per-step purity
    purities = np.zeros_like(elution_n)
    for s in range(n_elute):
        total_s = np.sum(elution_n[s, :])
        if total_s > EPS:
            purities[s, :] = elution_n[s, :] / total_s

    return dict(
        n_feed=n_feed,
        n_bound_load=n_bound_load,
        n_unbound=n_unbound,
        R_load=R_load,
        elution_n=elution_n,
        R_elute=R_elute,
        R_elute_total=R_elute_total,
        purities=purities,
        residual=residual,
        n_on_resin=n_on_resin,
    )


# ---------------------------------------------------------------------------
# Penalty function for Kd optimization
# ---------------------------------------------------------------------------

def penalty_function(cfg: SystemConfig, kd_matrix: np.ndarray) -> float:
    """
    Objective = weighted sum of:
        (i)   load recovery errors vs target_load_rec
        (ii)  elution recovery errors vs target_elute_rec
        (iii) purity penalties (triangular mapping: step s targets wanted_idx[s])
        (iv)  mass-balance residuals
        (v)   optional Kd regularization (log10-based)
    """
    sim = simulate_system(cfg, kd_matrix)
    R_load = sim["R_load"]
    R_elute = sim["R_elute"]        # shape (n_elute, n_spec)
    purities = sim["purities"]      # shape (n_elute, n_spec)
    residual = sim["residual"]

    # (i) load recovery term
    load_err = R_load - cfg.target_load_rec
    load_pen = np.sum(load_err**2)

    # (ii) elution recovery term (species x steps)
    # Note: cfg.target_elute_rec is shape (n_spec, n_elute),
    # while R_elute is (n_elute, n_spec), so we transpose target.
    elute_err = R_elute - cfg.target_elute_rec.T
    rec_pen = np.sum(elute_err**2)

    # (iii) purity penalty: triangular pattern
    pur_pen = 0.0
    for s in range(cfg.n_elute):
        if s >= len(cfg.wanted_idx):
            break  # no primary species assigned to this step
        i_w = cfg.wanted_idx[s]
        pur_main = purities[s, i_w]
        pur_pen += (1.0 - pur_main) ** 2

    # (iv) mass-balance residuals
    resid_pen = float(np.sum(residual**2))

    total = (
        cfg.w_load * load_pen
        + cfg.w_rec * rec_pen
        + cfg.w_pur * pur_pen
        + cfg.w_resid * resid_pen
    )

    # (v) optional Kd regularization
    if cfg.lam_kd > 0.0:
        logsq = np.sum(np.log10(np.maximum(kd_matrix, EPS)) ** 2)
        total += cfg.lam_kd * logsq

    return total


# ---------------------------------------------------------------------------
# Helper functions for robust interactive input
# ---------------------------------------------------------------------------

def ask_int(prompt: str, min_val: int | None = None, max_val: int | None = None) -> int:
    while True:
        s = input(prompt).strip()
        try:
            v = int(s)
        except ValueError:
            print("  Please enter an integer.")
            continue
        if min_val is not None and v < min_val:
            print(f"  Please enter >= {min_val}.")
            continue
        if max_val is not None and v > max_val:
            print(f"  Please enter <= {max_val}.")
            continue
        return v


def ask_float(prompt: str, min_val: float | None = None, max_val: float | None = None) -> float:
    while True:
        s = input(prompt).strip()
        try:
            v = float(s)
        except ValueError:
            print("  Please enter a number (you can use e.g. 1e-3).")
            continue
        if min_val is not None and v < min_val:
            print(f"  Please enter >= {min_val}.")
            continue
        if max_val is not None and v > max_val:
            print(f"  Please enter <= {max_val}.")
            continue
        return v


def ask_yes_no(prompt: str) -> bool:
    while True:
        s = input(prompt + " [y/n]: ").strip().lower()
        if s in ("y", "yes"):
            return True
        if s in ("n", "no"):
            return False
        print("  Please answer y or n.")


# ---------------------------------------------------------------------------
# Build SystemConfig from user inputs
# ---------------------------------------------------------------------------

def build_system_from_user() -> SystemConfig:
    print("\n=== Interactive Kd-Optimization Setup ===\n")

    # 1) Metals: wanted vs unwanted
    n_wanted = ask_int("Number of wanted metals (RE-type): ", min_val=1)
    n_unwanted = ask_int("Number of unwanted metals (impurities like Na/Ca): ", min_val=0)

    wanted_names = []
    for i in range(n_wanted):
        default_name = f"RE{i+1}"
        s = input(f"  Name for wanted metal #{i+1} [default {default_name}]: ").strip()
        wanted_names.append(s if s else default_name)

    unwanted_names = []
    for i in range(n_unwanted):
        default_name = f"Imp{i+1}"
        s = input(f"  Name for unwanted metal #{i+1} [default {default_name}]: ").strip()
        unwanted_names.append(s if s else default_name)

    species = wanted_names + unwanted_names
    n_spec = len(species)
    wanted_idx = list(range(n_wanted))
    unwanted_idx = list(range(n_wanted, n_spec))

    print("\nSpecies in order:")
    for i, sp in enumerate(species,start=1):
        tag = "wanted" if i in wanted_idx else "unwanted"
        print(f"  {i}: {sp} ({tag})")

    # 2) Feed concentrations and volume
    print("\nEnter feed concentrations (mol/L):")
    feed_conc = np.zeros(n_spec)
    for i, sp in enumerate(species):
        feed_conc[i] = ask_float(f"  c_feed({sp}) [mol/L]: ", min_val=0.0)

    feed_vol = ask_float("\nFeed volume (L) (also used as each elution-step volume): ", min_val=EPS)

    # 3) Target load recoveries
    print("\nTarget load recovery R_load (fraction of FEED captured on column):")
    target_load_rec = np.zeros(n_spec)

    for i in wanted_idx:
        sp = species[i]
        target_load_rec[i] = ask_float(f"  R_load_target({sp}) in [0,1]: ", min_val=0.0, max_val=1.0)

    # For unwanted we default to 0 (do not force them to bind in load)
    for i in unwanted_idx:
        target_load_rec[i] = 0.0

    # 4) Number of elution steps + target elution recoveries
    n_elute = ask_int("\nNumber of elution steps: ", min_val=1)

    print(
        "\nEnter target elution recoveries R_elute(s) for each wanted metal.\n"
        "Definition: R_elute(s) is the fraction of FEED moles eluted in step s.\n"
        "Physical constraints: For each wanted species i:\n"
        "   sum_s R_elute_i,s  <=  R_load_target_i  (cannot elute more than was loaded).\n"
    )

    target_elute_rec = np.zeros((n_spec, n_elute))

    for i in wanted_idx:
        sp = species[i]
        while True:
            vals = []
            print(f"  {sp}:")
            for s in range(n_elute):
                v = ask_float(f"    R_elute_target step {s+1} (fraction of FEED): ", min_val=0.0, max_val=1.0)
                vals.append(v)
            vals = np.array(vals)
            svals = float(np.sum(vals))

            # We allow sum <= R_load_target[i], but not above
            if svals > target_load_rec[i] + 1e-6:
                print(
                    f"    !! Sum of elution recoveries = {svals:.3f} exceeds R_load_target({sp}) = {target_load_rec[i]:.3f}."
                    " Please re-enter."
                )
                continue

            target_elute_rec[i, :] = vals
            # Optional: warn if significantly below R_load
            if svals < target_load_rec[i] - 1e-3:
                print(
                    f"    Note: sum of elution recoveries ({svals:.3f}) is < R_load_target({sp}) "
                    f"({target_load_rec[i]:.3f}). The remainder will stay on the resin."
                )
            break

    # Unwanted species: we set targets to 0 (no constraints).
    for i in unwanted_idx:
        target_elute_rec[i, :] = 0.0

    # 5) qmax and resin mass (with auto-increase to meet capacity requirement)
    print(
        "\nEnter protein binding capacity and resin mass. The script will ensure\n"
        "there are enough binding sites for the TARGET load recoveries\n"
        "across all wanted metals (if not, resin mass will be automatically\n"
        "increased to meet the required capacity).\n"
    )

    qmax = ask_float("q_max (mol/g of protein): ", min_val=EPS)
    resin_mass_guess = ask_float("Initial resin mass guess (g): ", min_val=EPS)

    # Capacity check
    n_feed = feed_conc * feed_vol
    # Only wanted species demand binding in load; required minimum bound moles:
    required_bound = 0.0
    for i in wanted_idx:
        required_bound += target_load_rec[i] * n_feed[i]

    capacity_available = resin_mass_guess * qmax

    if capacity_available + 1e-12 < required_bound:
        # Auto-increase resin mass
        safety_factor = 1.05  # slight margin
        resin_mass = required_bound * safety_factor / qmax
        print(
            f"\n[info] Auto-increasing resin mass to meet load-recovery targets:\n"
            f"       Required bound moles (wanted) = {required_bound:.3e} mol\n"
            f"       q_max = {qmax:.3e} mol/g\n"
            f"       Previous resin mass guess = {resin_mass_guess:.3f} g\n"
            f"       New resin mass = {resin_mass:.3f} g\n"
        )
    else:
        resin_mass = resin_mass_guess
        print(
            f"\n[info] Resin capacity is sufficient for target load recoveries.\n"
            f"       Required bound moles (wanted) = {required_bound:.3e} mol\n"
            f"       Available capacity = {capacity_available:.3e} mol\n"
        )

    # Optional weights / regularization (kept as defaults here)
    w_load = 1.0
    w_rec = 1.0
    w_pur = 1.0
    w_resid = 1.0
    lam_kd = 0.0

    cfg = SystemConfig(
        species=species,
        wanted_idx=wanted_idx,
        unwanted_idx=unwanted_idx,
        n_elute=n_elute,
        feed_conc=feed_conc,
        feed_vol=feed_vol,
        resin_mass=resin_mass,
        qmax=qmax,
        target_load_rec=target_load_rec,
        target_elute_rec=target_elute_rec,
        w_load=w_load,
        w_rec=w_rec,
        w_pur=w_pur,
        w_resid=w_resid,
        lam_kd=lam_kd,
    )

    print("\n[summary] System configuration:")
    print("  Species:", ", ".join(cfg.species))
    print("  Wanted:", ", ".join(cfg.species[i] for i in cfg.wanted_idx))
    print("  Unwanted:", ", ".join(cfg.species[i] for i in cfg.unwanted_idx) if cfg.unwanted_idx else "(none)")
    print(f"  Feed volume: {cfg.feed_vol:.3f} L")
    print("  Feed conc (mol/L):")
    for i, sp in enumerate(cfg.species):
        print(f"    {sp}: {cfg.feed_conc[i]:.3e}")
    print(f"  Resin mass: {cfg.resin_mass:.3f} g")
    print(f"  q_max: {cfg.qmax:.3e} mol/g")
    print(f"  Elution steps: {cfg.n_elute}")
    print("  Target load recoveries:")
    for i, sp in enumerate(cfg.species):
        print(f"    {sp}: R_load_target = {cfg.target_load_rec[i]:.3f}")
    print("  Target elution recoveries (per step, fraction of FEED):")
    for i, sp in enumerate(cfg.species):
        if i in cfg.wanted_idx:
            vals = ", ".join(f"{cfg.target_elute_rec[i, s]:.3f}" for s in range(cfg.n_elute))
            print(f"    {sp}: [{vals}]")

    print("\n============================================================\n")

    return cfg


# ---------------------------------------------------------------------------
# Optimization driver (DE + local L-BFGS-B)
# ---------------------------------------------------------------------------

def optimize_system(cfg: SystemConfig) -> Tuple[np.ndarray, Dict[str, Any], float]:
    n_spec = len(cfg.species)
    n_stages = 1 + cfg.n_elute

    # Decision variables are log10(Kd) for each stage & species
    n_var = n_stages * n_spec
    bounds = [(-12, 6)] * n_var  # Kd in [1e-12, 1e6] mol/L

    def obj_from_flat(x: np.ndarray) -> float:
        kd = np.reshape(10 ** x, (n_stages, n_spec))
        return penalty_function(cfg, kd)

    print("[info] Starting DE global optimization...")
    result_de = differential_evolution(
        obj_from_flat,
        bounds=bounds,
        maxiter=2000,
        popsize=15,
        tol=1e-6,
        polish=False,
        disp=False,
        updating="deferred",
        workers=1,
        seed=1234,
    )
    print(f"[info] DE finished. Best penalty = {result_de.fun:.3e}")

    x0 = result_de.x.copy()
    print("[info] Starting local L-BFGS-B refinement...")
    res_local = minimize(
        obj_from_flat,
        x0,
        method="L-BFGS-B",
        bounds=bounds,
        options=dict(maxiter=2000, ftol=1e-9),
    )

    if res_local.success and res_local.fun <= result_de.fun:
        print(f"[info] Local L-BFGS-B improved penalty: {res_local.fun:.3e}")
        x_opt = res_local.x
        f_opt = res_local.fun
    else:
        print(f"[info] Local L-BFGS-B did not improve over DE. Penalty = {result_de.fun:.3e}")
        x_opt = x0
        f_opt = result_de.fun

    kd_opt = np.reshape(10 ** x_opt, (n_stages, n_spec))
    sim = simulate_system(cfg, kd_opt)
    return kd_opt, sim, f_opt


# ---------------------------------------------------------------------------
# Pretty-print results
# ---------------------------------------------------------------------------

def print_results(cfg: SystemConfig, kd_opt: np.ndarray, sim: Dict[str, Any], penalty: float) -> None:
    print("\n================= OPTIMIZATION RESULT (interactive v10) =================")
    print("Species:", ", ".join(cfg.species))
    print("Stages:  LOAD +", cfg.n_elute, "ELUTION step(s)")
    print(f"Feed volume: {cfg.feed_vol:.3f} L")
    print(f"Resin mass: {cfg.resin_mass:.3f} g, qmax = {cfg.qmax:.3e} mol/g")

    # Kd table
    stage_names = ["LOAD"] + [f"ELUTE{s+1}" for s in range(cfg.n_elute)]
    print("\n--- Kd (mol/L) per stage ---")
    for k, name in enumerate(stage_names):
        line = f"{name:>8}: "
        for j, sp in enumerate(cfg.species):
            line += f"{sp}={kd_opt[k, j]:.3e}  "
        print(line)

    # Load recoveries
    print("\n--- Load recovery (fraction of FEED captured) ---")
    for j, sp in enumerate(cfg.species):
        print(
            f" {sp:>6}: R_load = {sim['R_load'][j]:.4f} "
            f"(N_feed={sim['n_feed'][j]:.3e} mol, "
            f"N_bound={sim['n_bound_load'][j]:.3e} mol, "
            f"N_unbound={sim['n_unbound'][j]:.3e} mol)"
        )

    # Elution summary by step
    for s in range(cfg.n_elute):
        n_s = sim["elution_n"][s, :]
        N_tot_s = np.sum(n_s)
        print(f"\n[Stage {s+1} = ELUTE{s+1}]  N_total = {N_tot_s:.3e} mol")
        for j, sp in enumerate(cfg.species):
            n_ij = n_s[j]
            c_ij = n_ij / cfg.feed_vol
            P_ij = 0.0 if N_tot_s < EPS else n_ij / N_tot_s
            R_ij = sim["R_elute"][s, j]
            print(
                f" {sp:>6}: n={n_ij:.3e} mol, C={c_ij:.3e} mol/L, "
                f"P={P_ij:.4f}, R_elute={R_ij:.4f}"
            )

    # Residual on resin
    print("\n--- Residual moles on resin after all elution steps ---")
    for j, sp in enumerate(cfg.species):
        res_j = sim["n_on_resin"][j]
        frac_feed = 0.0
        if sim["n_feed"][j] > EPS:
            frac_feed = res_j / sim["n_feed"][j]
        print(f" {sp:>6}: residual = {res_j:.3e} mol ({frac_feed:.4f} of feed)")

    print("\nMass-balance max |residual| =", np.max(np.abs(sim["residual"])))
    print("Final penalty =", penalty)
    print("================================================================\n")


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------

def main():
    cfg = build_system_from_user()
    kd_opt, sim, f_opt = optimize_system(cfg)
    print_results(cfg, kd_opt, sim, f_opt)


if __name__ == "__main__":
    main()
