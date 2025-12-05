"""
kd_opt_framework_v8.py

Multi-stage protein-based separation Kd optimization framework.

Implements:
- Multi-stage competitive binding / elution toy model.
- Correct definitions of load recovery, elution recovery, and purity:
  * Recoveries are based on moles relative to FEED.
  * Purity is based on moles in each elution fraction.
  * All REs that bind are fully released across elution steps.
- Targets for RE recoveries across elution steps are enforced.
- Purity targets for REs are derived consistently from target recoveries and feed composition.
- Na, Ca are treated as impurities: not forced to bind / elute fully, only purity penalties.

Optimization:
- Global search: Differential Evolution (DE).
- Local refinement: L-BFGS-B starting from the best DE point.

NOTE:
This is a *reduced* phenomenological model to embody the optimization framework
and metric definitions, not a full column-transport model.
You can later replace the `simulate()` core with your more detailed mass-balance
solver while preserving the objective structure.
"""

import sys
from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np

try:
    from scipy.optimize import differential_evolution, minimize
except ImportError:  # pragma: no cover
    differential_evolution = None
    minimize = None


# -----------------------------------------------------------------------------
# Section 1 – Data structures and configuration
# -----------------------------------------------------------------------------


@dataclass
class ModelConfig:
    # Core definition
    species: List[str]
    metals: List[str]        # "wanted" metals (REs)
    impurities: List[str]    # "unwanted" metals (Na, Ca)
    stages: List[str]        # ['LOAD', 'ELUTE1', 'ELUTE2', 'ELUTE3', ...]

    # Feed and capacity
    feed_conc: Dict[str, float]   # mol/L
    feed_volume_L: float          # L
    resin_mass_g: float           # g
    qmax_mol_per_g: float         # mol metal / g resin (total binding capacity)

    # Targets (for metals only)
    # Target load recovery (fraction of FEED captured on column at load)
    target_load_recovery: Dict[str, float]  # e.g. {'RE1':0.95, 'RE2':0.95, 'RE3':0.95}

    # Target elution recovery (fraction of FEED recovered in each elution step)
    # Dict[metal] -> list over elution steps
    target_elute_recovery: Dict[str, List[float]]

    # Target purities (derived from feed moles + target recoveries)
    # Dict[metal] -> list over elution steps
    target_purity: Dict[str, List[float]]

    # Parameter bounds (log10 Kd)
    log10Kd_bounds: Tuple[float, float] = (-12.0, 3.0)

    # Objective weights
    w_load: float = 1.0
    w_recovery: float = 1.0
    w_purity: float = 1.0
    w_residual: float = 1.0

    # Impurity treatments
    impurity_pref_factor: float = 0.01      # how much weaker Na/Ca bind compared to REs at load
    impurity_purity_weight: float = 10.0    # how strongly purity of impurities is penalized

    # Elution shaping
    elution_alpha: float = 2.0              # exponent for mapping Kd -> elution preference


# -----------------------------------------------------------------------------
# Section 2 – Core multi-stage model class
# -----------------------------------------------------------------------------


class MultiStageProteinBinder:
    """
    Encapsulates:
      - Mapping from log10 Kd vector -> Kd matrix.
      - Phenomenological multi-stage binding / release model.
      - Objective function for Kd optimization.
    """

    def __init__(self, cfg: ModelConfig):
        self.cfg = cfg
        self.species = cfg.species
        self.metals = cfg.metals
        self.impurities = cfg.impurities
        self.stages = cfg.stages

        self.n_species = len(self.species)
        self.n_stages = len(self.stages)
        if self.n_stages < 2:
            raise ValueError("Need at least 1 LOAD + 1 ELUTE stage.")
        self.n_elute = self.n_stages - 1  # number of elution steps

        # Indices for convenience
        self.spec_idx = {name: i for i, name in enumerate(self.species)}
        self.stage_idx = {name: i for i, name in enumerate(self.stages)}

        # DE call counter for logging
        self.call_counter = 0

    # -------------------------------------------------------------------------
    # Utility – reshape log10Kd vector
    # -------------------------------------------------------------------------

    def reshape_log10Kd(self, x: np.ndarray) -> np.ndarray:
        """
        Convert flat log10(Kd) vector into [n_stages x n_species] matrix.

        Flattening order:
            [ LOAD: all species,
              ELUTE1: all species,
              ELUTE2: all species,
              ...
            ]
        """
        arr = np.asarray(x, dtype=float)
        expected = self.n_stages * self.n_species
        if arr.size != expected:
            raise ValueError(f"log10Kd vector length {arr.size} != {expected}")
        return arr.reshape((self.n_stages, self.n_species))

    # -------------------------------------------------------------------------
    # Core simulation – binding at LOAD and distribution across ELUTE steps
    # -------------------------------------------------------------------------

    def simulate(self, log10Kd_flat: np.ndarray) -> Dict[str, np.ndarray]:
        """
        Given log10 Kd for each stage/species, simulate:
          - Load capture.
          - Elution distribution.
        Returns dictionary with:
          - N_feed [n_species]
          - N_bound [n_species]
          - N_unbound [n_species]
          - R_load [n_species]
          - n_elute [n_elute x n_species] (moles eluted per stage per species)
          - N_elute_stage [n_elute]
          - P_elute [n_elute x n_species]
          - R_elute [n_elute x n_species]
          - residual [n_species] (mass-balance residual)
        """
        cfg = self.cfg
        log10Kd = self.reshape_log10Kd(log10Kd_flat)
        Kd = np.power(10.0, log10Kd)  # Kd in mol/L
        eps = 1e-18

        # ---------------------------------------------------------------------
        # 1) Feed moles
        # ---------------------------------------------------------------------
        N_feed = np.zeros(self.n_species, dtype=float)
        for name, C in cfg.feed_conc.items():
            if name not in self.spec_idx:
                continue
            i = self.spec_idx[name]
            N_feed[i] = C * cfg.feed_volume_L  # mol = conc * volume

        # ---------------------------------------------------------------------
        # 2) LOAD stage – assign bound moles based on affinities and capacity
        # ---------------------------------------------------------------------
        capacity_tot = cfg.resin_mass_g * cfg.qmax_mol_per_g  # mol sites total
        Kd_load = Kd[0, :]  # LOAD is stage index 0

        # Affinity weights at load (metals stronger, impurities scaled down)
        w_load = np.zeros(self.n_species, dtype=float)
        for i, name in enumerate(self.species):
            base = 1.0
            if name in cfg.impurities:
                base = cfg.impurity_pref_factor
            # Smaller Kd => larger affinity (1/Kd)
            affinity = base * (1.0 / (Kd_load[i] + eps))
            w_load[i] = max(affinity, 0.0)

        sum_w = np.sum(w_load)
        if sum_w <= 0.0 or capacity_tot <= 0.0:
            # Degenerate case – nothing binds
            N_bound = np.zeros(self.n_species, dtype=float)
        else:
            # Allocate binding capacity proportional to load affinities,
            # but never bind more than available moles in the feed.
            N_bound = capacity_tot * w_load / sum_w
            N_bound = np.minimum(N_bound, N_feed)

        N_unbound = N_feed - N_bound

        # Load recoveries wrt FEED
        R_load = np.zeros(self.n_species, dtype=float)
        for i in range(self.n_species):
            if N_feed[i] > 0.0:
                R_load[i] = N_bound[i] / N_feed[i]
            else:
                R_load[i] = 0.0

        # ---------------------------------------------------------------------
        # 3) ELUTION stages – distribute bound moles across elution steps
        # ---------------------------------------------------------------------
        # We enforce:
        #   sum_s n_elute[s, i] = N_bound[i]
        # so that ALL bound moles are released (for every species).
        n_elute = np.zeros((self.n_elute, self.n_species), dtype=float)

        for i in range(self.n_species):
            nb = N_bound[i]
            if nb <= 0.0:
                continue

            # Compute elution weights for stages 1..S (ELUTE1..ELUTE_S)
            w_e = np.zeros(self.n_elute, dtype=float)
            for s in range(self.n_elute):
                Kd_is = Kd[s + 1, i]
                # Smaller Kd => weaker binding => more easily eluted.
                w_val = (1.0 / (Kd_is + eps)) ** cfg.elution_alpha
                w_e[s] = max(w_val, 0.0)

            sum_we = np.sum(w_e)
            if sum_we <= 0.0:
                # If all weights degenerate, split equally across elution steps.
                frac = np.full(self.n_elute, 1.0 / self.n_elute, dtype=float)
            else:
                frac = w_e / sum_we

            n_elute[:, i] = nb * frac  # enforce full release of bound moles

        # ---------------------------------------------------------------------
        # 4) Purities and recoveries per elution step
        # ---------------------------------------------------------------------
        N_elute_stage = np.sum(n_elute, axis=1)  # total moles in each elution fraction
        P_elute = np.zeros_like(n_elute)        # purity (mole fraction per stage)
        R_elute = np.zeros_like(n_elute)        # recovery (fraction of FEED per stage)

        for s in range(self.n_elute):
            tot = N_elute_stage[s]
            if tot > 0.0:
                P_elute[s, :] = n_elute[s, :] / tot

        for s in range(self.n_elute):
            for i in range(self.n_species):
                if N_feed[i] > 0.0:
                    R_elute[s, i] = n_elute[s, i] / N_feed[i]
                else:
                    R_elute[s, i] = 0.0

        # ---------------------------------------------------------------------
        # 5) Mass-balance residual check
        # ---------------------------------------------------------------------
        # For each species:
        #   N_feed[i] = N_unbound[i] + sum_s n_elute[s, i]  (we enforced this)
        residual = N_feed - N_unbound - np.sum(n_elute, axis=0)

        return {
            "N_feed": N_feed,
            "N_bound": N_bound,
            "N_unbound": N_unbound,
            "R_load": R_load,
            "n_elute": n_elute,
            "N_elute_stage": N_elute_stage,
            "P_elute": P_elute,
            "R_elute": R_elute,
            "residual": residual,
        }

    # -------------------------------------------------------------------------
    # Objective function
    # -------------------------------------------------------------------------

    def objective(self, x: np.ndarray) -> float:
        """
        Global objective for Kd optimization.

        Terms:
          - Load recovery penalty: match target load recovery for REs.
          - Elution recovery penalty: match target elution recovery for REs.
          - Purity penalty:
              * RE purities: match target purities.
              * Impurities: penalize non-zero purity.
          - Residual penalty: ensure mass balances are tight.
          - Soft regularization on log10(Kd) magnitude.

        All recoveries and purities are based on MOLES, not concentrations.
        """
        cfg = self.cfg
        sim = self.simulate(x)

        N_feed = sim["N_feed"]
        R_load = sim["R_load"]
        P_elute = sim["P_elute"]
        R_elute = sim["R_elute"]
        residual = sim["residual"]

        # 1) Load recovery penalty – only metals
        penalty_load = 0.0
        for metal in cfg.metals:
            idx = self.spec_idx[metal]
            target = cfg.target_load_recovery.get(metal, 1.0)
            err = R_load[idx] - target
            penalty_load += err * err

        # 2) Elution recovery penalty – only metals
        penalty_recov = 0.0
        for metal in cfg.metals:
            idx = self.spec_idx[metal]
            targets = cfg.target_elute_recovery[metal]
            if len(targets) != self.n_elute:
                raise ValueError(
                    f"Target elution recovery for {metal} has length {len(targets)}, expected {self.n_elute}."
                )
            for s in range(self.n_elute):
                target = targets[s]
                err = R_elute[s, idx] - target
                penalty_recov += err * err

        # 3) Purity penalty
        # 3a) Metals: match target purities derived from target recoveries + feed
        penalty_purity = 0.0
        for metal in cfg.metals:
            idx = self.spec_idx[metal]
            targets_p = cfg.target_purity[metal]
            if len(targets_p) != self.n_elute:
                raise ValueError(
                    f"Target purity for {metal} has length {len(targets_p)}, expected {self.n_elute}."
                )
            for s in range(self.n_elute):
                target = targets_p[s]
                err = P_elute[s, idx] - target
                penalty_purity += err * err

        # 3b) Impurities: purity should be as close to 0 as possible
        for imp in cfg.impurities:
            idx = self.spec_idx[imp]
            for s in range(self.n_elute):
                val = P_elute[s, idx]
                penalty_purity += cfg.impurity_purity_weight * val * val

        # 4) Residual penalty – mass balance sanity check
        penalty_resid = float(np.sum(residual * residual))

        # 5) Regularization on log10(Kd) magnitude (keep values reasonable)
        arr = np.asarray(x, dtype=float)
        penalty_reg = 1e-4 * float(np.sum(arr * arr))

        total = (
            cfg.w_load * penalty_load
            + cfg.w_recovery * penalty_recov
            + cfg.w_purity * penalty_purity
            + cfg.w_residual * penalty_resid
            + penalty_reg
        )

        # Progress logging every 200 calls
        self.call_counter += 1
        if self.call_counter % 200 == 0:
            print(
                f"[obj] calls={self.call_counter:5d}  pen={total: .3e}\n"
                f"       breakdown: load={cfg.w_load * penalty_load: .3e}  "
                f"recovery={cfg.w_recovery * penalty_recov: .3e}  "
                f"purity={cfg.w_purity * penalty_purity: .3e}  "
                f"residual={cfg.w_residual * penalty_resid: .3e}"
            )

        return float(total)

    # -------------------------------------------------------------------------
    # Reporting – human-readable summary
    # -------------------------------------------------------------------------

    def report(self, x: np.ndarray) -> None:
        """
        Print a detailed summary of the final solution.
        """
        sim = self.simulate(x)
        N_feed = sim["N_feed"]
        N_bound = sim["N_bound"]
        N_unbound = sim["N_unbound"]
        R_load = sim["R_load"]
        n_elute = sim["n_elute"]
        N_elute_stage = sim["N_elute_stage"]
        P_elute = sim["P_elute"]
        R_elute = sim["R_elute"]
        residual = sim["residual"]

        log10Kd = self.reshape_log10Kd(x)
        Kd = np.power(10.0, log10Kd)

        print("\n=== RESULTS ===\n")

        # Mass-balance residual
        max_res = float(np.max(np.abs(residual)))
        print("=== Mass-balance residual check (mol) ===")
        print(f"max |residual| = {max_res:.3e} mol\n")

        # Kd summary
        print("=== Optimized Kd per stage (mol/L) ===")
        for s_idx, s_name in enumerate(self.stages):
            row = Kd[s_idx, :]
            parts = []
            for i, sp in enumerate(self.species):
                parts.append(f"{sp}: {row[i]:.3e}")
            print(f"  {s_name:>7s}:  " + ",  ".join(parts))
        print("")

        # Load recoveries
        print("Load recoveries (fraction of FEED captured at load):")
        for sp in self.species:
            i = self.spec_idx[sp]
            print(f"   {sp:>3s}: {R_load[i]:.4f}")
        print("")

        # Elution purities
        print("Elution purities (rows = elution steps; mole fraction per step):")
        for s in range(self.n_elute):
            parts = []
            for i, sp in enumerate(self.species):
                parts.append(f"{P_elute[s, i]:.6f}")
            print(f"  Step {s+1:>2d}: " + "  ".join(parts))
        print("")

        # Elution recoveries
        print("Elution recoveries (rows = elution steps; fraction of FEED per step):")
        for s in range(self.n_elute):
            parts = []
            for i, sp in enumerate(self.species):
                parts.append(f"{R_elute[s, i]:.6f}")
            print(f"  Step {s+1:>2d}: " + "  ".join(parts))
        print("")

        # Feed vs eluate concentration (mol/L) assuming stage volumes = feed_volume_L
        print("=== Feed vs Eluate concentration (mol/L) ===")
        print("Species      Feed_C   " + "  ".join([f"ELUTE{s+1}_C" for s in range(self.n_elute)]))
        print("-" * 60)
        V = self.cfg.feed_volume_L  # example: same volume for simplicity
        for sp in self.species:
            i = self.spec_idx[sp]
            feed_C = N_feed[i] / V
            elute_C = [n_elute[s, i] / V for s in range(self.n_elute)]
            line = f"   {sp:>3s}   {feed_C: .3e}"
            for C in elute_C:
                line += f"   {C: .3e}"
            print(line)
        print("")


# -----------------------------------------------------------------------------
# Section 3 – Helper for building a default configuration
# -----------------------------------------------------------------------------


def build_default_config() -> ModelConfig:
    """
    Build a default configuration using the feed concentrations and
    a consistent set of target recoveries / purities.

    You SHOULD edit this function to plug in your own experimental feed and targets.
    """

    # Species and stage definitions
    species = ["RE1", "RE2", "RE3", "Na", "Ca"]
    metals = ["RE1", "RE2", "RE3"]
    impurities = ["Na", "Ca"]
    stages = ["LOAD", "ELUTE1", "ELUTE2", "ELUTE3"]

    # Feed concentrations (mol/L) – from your earlier example
    feed_conc = {
        "RE1": 8.0e-4,
        "RE2": 6.0e-4,
        "RE3": 7.0e-4,
        "Na": 8.0e-3,
        "Ca": 1.5e-3,
    }
    feed_volume_L = 1.0  # can be any reference volume

    # Binding capacity
    resin_mass_g = 10.0
    qmax_mol_per_g = 2.0e-4  # adjust based on protein / resin data

    # ---------------- Target recoveries ----------------
    # Here we choose a simple "one-RE-per-fraction" target:
    #
    #  - Almost all RE1 in ELUTE1
    #  - Almost all RE2 in ELUTE2
    #  - Almost all RE3 in ELUTE3
    #
    # Load recoveries close to 1 (full capture).
    #
    # You can modify these to your preferred distribution,
    # but keep the rule:
    #   sum_s target_elute_recovery[metal][s] = target_load_recovery[metal]
    # to maintain internal consistency.
    target_load_recovery = {
        "RE1": 0.95,
        "RE2": 0.95,
        "RE3": 0.95,
    }

    target_elute_recovery = {
        "RE1": [0.95, 0.00, 0.00],  # RE1 only in ELUTE1
        "RE2": [0.00, 0.95, 0.0],  # RE2 only in ELUTE2
        "RE3": [0.00, 0.0, 0.95],  # RE3 only in ELUTE3
    }

    # Compute feed moles for metals (for purity targets)
    N_feed = {sp: feed_conc[sp] * feed_volume_L for sp in species}

    # ---------------- Target purities ----------------
    # Rule: purity is derived from moles, not directly prescribed.
    # We build a "virtual" distribution that exactly matches
    # our target recoveries, then compute the implied purities.
    n_elute_target = {
        metal: [0.0] * (len(stages) - 1) for metal in metals
    }  # metal -> [n_step1,...]

    for metal in metals:
        for s in range(len(stages) - 1):
            n_elute_target[metal][s] = target_elute_recovery[metal][s] * N_feed[metal]

    target_purity: Dict[str, List[float]] = {metal: [0.0] * (len(stages) - 1) for metal in metals}
    for s in range(len(stages) - 1):
        denom = 0.0
        for metal in metals:
            denom += n_elute_target[metal][s]
        if denom > 0.0:
            for metal in metals:
                target_purity[metal][s] = n_elute_target[metal][s] / denom
        else:
            for metal in metals:
                target_purity[metal][s] = 0.0

    # ---------------- Build configuration ----------------
    cfg = ModelConfig(
        species=species,
        metals=metals,
        impurities=impurities,
        stages=stages,
        feed_conc=feed_conc,
        feed_volume_L=feed_volume_L,
        resin_mass_g=resin_mass_g,
        qmax_mol_per_g=qmax_mol_per_g,
        target_load_recovery=target_load_recovery,
        target_elute_recovery=target_elute_recovery,
        target_purity=target_purity,
        log10Kd_bounds=(-12.0, 3.0),

        # Weights – you can tune these
        w_load=1.0e4,
        w_recovery=1.0e4,
        w_purity=1.0e4,
        w_residual=1.0e6,

        impurity_pref_factor=0.01,
        impurity_purity_weight=50.0,
        elution_alpha=2.0,
    )

    return cfg


# -----------------------------------------------------------------------------
# Section 4 – Main optimization driver (DE + L-BFGS-B)
# -----------------------------------------------------------------------------


def main() -> None:
    cfg = build_default_config()
    model = MultiStageProteinBinder(cfg)

    n_params = len(cfg.stages) * len(cfg.species)
    lower, upper = cfg.log10Kd_bounds
    bounds = [(lower, upper)] * n_params

    if differential_evolution is None or minimize is None:
        print("ERROR: scipy is required (scipy.optimize.differential_evolution, minimize).")
        sys.exit(1)

    print("[info] Starting global Differential Evolution search...")
    result_de = differential_evolution(
        model.objective,
        bounds,
        maxiter=200,        # increase for deeper global search
        popsize=15,
        tol=1e-6,
        polish=False,       # we will do our own local polish
        updating="deferred",
        workers=1,          # can set >1 if you want parallelism
    )
    x_best = result_de.x
    pen_best = float(result_de.fun)
    print(f"[info] DE finished. Best penalty = {pen_best:.3e}")

    # Local refinement
    print("[info] Starting local L-BFGS-B refinement...")
    res_local = minimize(
        model.objective,
        x_best,
        method="L-BFGS-B",
        bounds=bounds,
        options={"maxiter": 500, "ftol": 1e-9},
    )

    if res_local.success and res_local.fun < pen_best:
        print(f"[info] Local refinement improved penalty: {res_local.fun:.3e}")
        x_best = res_local.x
    else:
        print("[info] Local refinement did not improve penalty (or failed).")

    # Final report
    model.report(x_best)


if __name__ == "__main__":
    main()
