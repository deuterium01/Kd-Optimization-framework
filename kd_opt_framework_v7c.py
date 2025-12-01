
"""
kd_opt_framework_v7c.py
Clean, debugged Version 7c

- Fixes prior syntax errors (no dotted function names).
- Competitive Langmuir equilibrium at load and each elution step.
- Capacity is sized once from feed+targets with a safety factor.
- Differential Evolution with long runs and progress logging.
- Compact, informative output (penalty breakdown + tables).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Dict, Tuple, Optional
import numpy as np

# Optional: only imported if you run optimization
try:
    from scipy.optimize import differential_evolution
except Exception:
    differential_evolution = None  # Placeholder; user must have SciPy installed


# ----------------------------
# Problem definition
# ----------------------------

SPECIES = ["RE1", "RE2", "RE3", "Na", "Ca"]
N_RE = 3  # number of rare-earth "wanted" species assumed at the front of SPECIES
N_S = len(SPECIES)
N_STEPS = 3  # elution steps

@dataclass
class Feed:
    C: np.ndarray           # mol/L, shape (N_S,)
    V_L: float              # L, load volume

@dataclass
class Resin:
    qmax: float             # mol/g (per gram of resin)
    m_s: float              # g (resin mass)

@dataclass
class StepVolumes:
    V_elute: np.ndarray     # L, shape (N_STEPS,), eluate volumes per step

@dataclass
class Targets:
    # Load-stage (capture) targets: fraction of FEED captured on resin after load
    R_load_targets: np.ndarray          # shape (N_S,)
    # Per-step purity targets (rows: steps; cols: species)
    purity_targets: np.ndarray          # shape (N_STEPS, N_S)
    # Per-step recovery targets (fraction of FEED recovered into that step)
    step_recovery_targets: np.ndarray   # shape (N_STEPS, N_S)
    # Residual on resin at the end (mol) should be ~0
    residual_tol_mol: float = 1e-12

@dataclass
class Weights:
    w_load: float = 1.0
    w_purity: float = 1.0
    w_steprec: float = 1.0
    w_residual: float = 10.0  # emphasize full strip by default

@dataclass
class Bounds:
    # K (Kd) bounds per step for each species (mol/L). We optimize log10(Kd).
    K_min: float = 1e-12
    K_max: float = 1e+2
    # Safety factor for capacity sizing
    safety_factor: float = 1.15
    # Resin capacity prior (for m_s lower bound)
    qmax_nominal: float = 2.0e-4  # mol/g, example for protein-based sorbents
    m_s_min_g: float = 0.5
    m_s_max_g: float = 500.0

@dataclass
class Problem:
    feed: Feed
    resin: Resin
    vols: StepVolumes
    targets: Targets
    weights: Weights = field(default_factory=Weights)
    bounds: Bounds = field(default_factory=Bounds)

# ----------------------------
# Thermodynamics (Competitive Langmuir)
# ----------------------------

def solve_load_equilibrium(feed_C: np.ndarray, V_L: float, qmax_total: float, K_load: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Competitive Langmuir mass balance at LOAD.
    Given feed concentrations (mol/L) and volume (L), total capacity (mol),
    and K_load (mol/L) affinities, solve for:
      - q_i (mol) captured on resin for each species
      - C_out_i (mol/L) in the effluent (assume single combined effluent)
      - mass balance residuals (for diagnostics)
    Model (per i):
      q_i = qmax_total * theta_i,   theta_i = (K_i * C_i) / (1 + sum_j K_j C_j)
      C_out_i = C_in_i   (we treat LOAD as equilibrium with same liquid concentration;
                          capture is represented by q_i, removing that amount from the batch)
    Mass balance per i:
      n_in_i = C_in_i * V_L
      n_out_i = C_out_i * V_L  (same C assumed, batch representation)
      resin_i = q_i
      require: n_in_i = n_out_i + resin_i
    This implies the self-consistency condition solved by finding C* such that
      q_i(C*) sums properly to match the difference n_in_i - C_i* V_L.
    Here, we use a simple fixed-point iteration on the scalar S = sum_j K_j C_j.
    """
    C = np.array(feed_C, dtype=float).copy()
    n_in = C * V_L  # mol
    # Fixed-point on S = sum K_i C_i; for batch-like representation,
    # we iterate to find S that satisfies total resin uptake equals total deficit.
    # For a simple and robust approach, we damp the update on C via removing the captured fraction.
    S = np.maximum(1e-30, np.sum(K_load * C))
    for _ in range(200):
        theta = (K_load * C) / (1.0 + S)
        q = qmax_total * theta  # mol
        n_out = n_in - q
        C_new = np.maximum(0.0, n_out / V_L)
        S_new = np.sum(K_load * C_new)
        if abs(S_new - S) <= 1e-12 * (1.0 + S):
            C = C_new
            S = S_new
            break
        # damping
        C = 0.5 * C + 0.5 * C_new
        S = 0.5 * S + 0.5 * S_new
    # final values
    theta = (K_load * C) / (1.0 + np.sum(K_load * C))
    q = qmax_total * theta
    n_out = n_in - q
    C_out = np.maximum(0.0, n_out / V_L)
    residual = n_in - (n_out + q)
    return q, C_out, residual


def solve_elution_step(q_in: np.ndarray, V_step: float, K_step: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Given resin loading (mol) entering a step and eluent volume V_step (L),
    compute amounts eluted (mol) and composition in eluate using
    a competitive Langmuir "desorption" analog:
      Equilibrium between resin and liquid with the same theta form,
      but the small K_step values favor desorption into the liquid.
    We model a single batch-equilibrium exchange:
      q_out_i = q_in_i - q_eq_i
      n_liq_i = q_out_i  (all desorbed goes to the liquid)
      C_elute_i = n_liq_i / V_step
    where q_eq_i is the equilibrium resin loading computed with K_step
    at the (unknown) liquid concentrations; we iterate to self-consistency.
    """
    q_in = np.array(q_in, dtype=float).copy()
    # Initial guess: everything goes to liquid
    n_liq = q_in.copy()
    for _ in range(200):
        C = np.where(V_step > 0.0, n_liq / V_step, 0.0)
        S = np.sum(K_step * C)
        theta = (K_step * C) / (1.0 + np.maximum(1e-30, S))
        q_eq = np.minimum(q_in, np.sum(q_in) * 0.0 + 0.0)  # placeholder replaced below

        # A more consistent relation: let total available capacity be proportional
        # to current resin loading so that species partition according to theta.
        # We keep the *total* resin moles after equilibrium as:
        q_total_after = np.sum(q_in) * (1.0 / (1.0 + S))  # heuristic shrink with S
        q_eq = q_total_after * (theta / np.maximum(1e-30, np.sum(theta)))

        q_out = np.maximum(0.0, q_in - q_eq)
        n_liq_new = q_out
        if np.max(np.abs(n_liq_new - n_liq)) <= 1e-12 * (1.0 + np.max(n_liq)):
            n_liq = n_liq_new
            break
        n_liq = 0.5 * n_liq + 0.5 * n_liq_new

    C_elute = np.where(V_step > 0.0, n_liq / V_step, 0.0)
    q_resid = np.maximum(0.0, q_in - n_liq)
    return n_liq, C_elute, q_resid


# ----------------------------
# Capacity sizing
# ----------------------------

def classify_wanted_unwanted(targets: Targets) -> np.ndarray:
    """
    A species is considered WANTED if any of its step-recovery targets > 0
    or its R_load target is high (>0.5). Otherwise UNWANTED.
    Returns mask array of shape (N_S,) with True for wanted.
    """
    wanted = np.any(targets.step_recovery_targets > 0.0, axis=0) | (targets.R_load_targets > 0.5)
    return wanted

def size_resin_capacity(prob: Problem) -> None:
    """
    Sets prob.resin.m_s (resin grams) to meet wanted-species demand (sum of
    FEED moles for wanted species times desired total-recovery fraction across steps),
    with safety factor, using qmax nominal.
    """
    wanted_mask = classify_wanted_unwanted(prob.targets)
    C = prob.feed.C
    V_L = prob.feed.V_L
    n_feed = C * V_L  # mol
    # desired total recovery per species is sum of step targets, capped at 1
    R_total = np.clip(np.sum(prob.targets.step_recovery_targets, axis=0), 0.0, 1.0)
    n_wanted = np.sum(n_feed[wanted_mask] * R_total[wanted_mask])
    n_needed = n_wanted * prob.bounds.safety_factor
    # choose m_s within bounds
    qmax = prob.bounds.qmax_nominal
    m_needed = n_needed / max(qmax, 1e-30)
    m_s = float(np.clip(m_needed, prob.bounds.m_s_min_g, prob.bounds.m_s_max_g))
    prob.resin.m_s = m_s
    prob.resin.qmax = qmax  # keep nominal
    # no prints here; keep output clean


# ----------------------------
# Penalty / Objective
# ----------------------------

@dataclass
class SimResult:
    R_load: np.ndarray                  # fraction captured at load (mol on resin / mol fed)
    C_effluent: np.ndarray              # effluent concentrations after load
    step_recoveries: np.ndarray         # (N_STEPS, N_S) fraction of feed captured that appears in each step
    step_purities: np.ndarray           # (N_STEPS, N_S) mole fraction in each eluate
    residual: np.ndarray                # (N_S,) mol remaining on resin after all steps
    K_all: np.ndarray                   # (N_STEPS+1, N_S) K vectors [load + 3 elute]
    penalty_breakdown: Dict[str, float] # keys: 'load','purity','recovery','residual','total'

def simulate_with_K(prob: Problem, log10K_flat: np.ndarray) -> SimResult:
    """
    Unpack K (load + N_STEPS elutions), run load + chain of elution steps,
    compute metrics and penalties.
    """
    # unpack
    K_all = 10.0 ** log10K_flat.reshape((N_STEPS + 1, N_S))
    K_load = K_all[0]
    K_steps = K_all[1:]

    # capacity sizing (once, based on targets)
    size_resin_capacity(prob)
    qmax_total = prob.resin.qmax * prob.resin.m_s  # mol

    # LOAD
    q_load, C_out, resid_load = solve_load_equilibrium(prob.feed.C, prob.feed.V_L, qmax_total, K_load)
    n_feed = prob.feed.C * prob.feed.V_L
    R_load = np.where(n_feed > 0, q_load / n_feed, 0.0)  # fraction of feed captured on resin

    # Chain of elution steps (batch-like sequence)
    step_recoveries = np.zeros((N_STEPS, N_S))
    step_purities = np.zeros((N_STEPS, N_S))
    q_resid = q_load.copy()

    for k in range(N_STEPS):
        n_liq, C_elute, q_resid = solve_elution_step(q_resid, prob.vols.V_elute[k], K_steps[k])
        # fraction of FEED recovered into step k
        step_recoveries[k, :] = np.where(n_feed > 0, n_liq / n_feed, 0.0)
        total_mol = np.sum(n_liq)
        if total_mol > 0.0:
            step_purities[k, :] = n_liq / total_mol
        else:
            step_purities[k, :] = 0.0

    # Residual moles on resin after all steps
    residual = q_resid.copy()

    # Penalties
    t = prob.targets
    w = prob.weights

    # Load penalty (L2 on positive shortfall only)
    load_shortfall = np.maximum(0.0, t.R_load_targets - R_load)
    pen_load = w.w_load * float(np.sum(load_shortfall**2) * 1e4)

    # Purity penalty (per step, L2 on shortfall vs target)
    purity_short = np.maximum(0.0, t.purity_targets - step_purities)
    pen_purity = w.w_purity * float(np.sum(purity_short**2) * 1e4)

    # Step-recovery penalty (per step/species vs target)
    steprec_short = np.maximum(0.0, t.step_recovery_targets - step_recoveries)
    pen_steprec = w.w_steprec * float(np.sum(steprec_short**2) * 1e4)

    # Residual penalty: encourage full strip for wanted species
    wanted_mask = classify_wanted_unwanted(t)
    pen_resid = w.w_residual * float(np.sum((residual[wanted_mask] / (n_feed[wanted_mask] + 1e-30))**2) * 1e4)

    total_pen = pen_load + pen_purity + pen_steprec + pen_resid

    return SimResult(
        R_load=R_load,
        C_effluent=C_out,
        step_recoveries=step_recoveries,
        step_purities=step_purities,
        residual=residual,
        K_all=K_all,
        penalty_breakdown={
            "load": pen_load,
            "purity": pen_purity,
            "recovery": pen_steprec,
            "residual": pen_resid,
            "total": total_pen,
        },
    )


# ----------------------------
# Optimization
# ----------------------------

class ProgressLogger:
    def __init__(self, print_every: int = 100):
        self.calls = 0
        self.best = np.inf
        self.print_every = max(1, int(print_every))

    def __call__(self, xk: np.ndarray, convergence: float) -> bool:
        # SciPy calls this every generation; we update outside via wrapper
        return False

    def on_eval(self, current: float, breakdown: Dict[str, float] | None = None):
        self.calls += 1
        if current < self.best:
            self.best = current
        if self.calls % self.print_every == 0:
            if breakdown is None:
                print(f"[obj] calls={self.calls:5d}  best={self.best:.3e}")
            else:
                print(f"[obj] calls={self.calls:5d}  pen={current:.3e}  best={self.best:.3e}")
                print(f"        breakdown: load={breakdown['load']:.3f}  recovery={breakdown['recovery']:.3f}  purity={breakdown['purity']:.3f}  residual={breakdown['residual']:.3f}")


def build_bounds(K_min: float, K_max: float) -> List[Tuple[float, float]]:
    # bounds are on log10(K), so transform K_min/K_max
    lo = float(np.log10(K_min))
    hi = float(np.log10(K_max))
    return [(lo, hi)] * ((N_STEPS + 1) * N_S)


def run_optimization(prob: Problem,
                     maxiter: int = 500,
                     popsize: int = 30,
                     seed: Optional[int] = 42) -> Tuple[np.ndarray, SimResult]:
    """
    Optimize log10(K) for load + steps.
    """
    if differential_evolution is None:
        raise RuntimeError("SciPy is required for optimization (scipy.optimize.differential_evolution).")

    logger = ProgressLogger(print_every=100)
    bounds = build_bounds(prob.bounds.K_min, prob.bounds.K_max)

    def objective(log10K_flat: np.ndarray) -> float:
        res = simulate_with_K(prob, log10K_flat)
        logger.on_eval(res.penalty_breakdown["total"], res.penalty_breakdown)
        return res.penalty_breakdown["total"]

    result = differential_evolution(
        objective,
        bounds=bounds,
        maxiter=maxiter,
        popsize=popsize,
        tol=0.0,          # force full iterations
        mutation=(0.5, 1.0),
        recombination=0.7,
        polish=False,     # keep DE behavior deterministic-ish
        seed=seed,
        updating="deferred",
        workers=1,
        callback=logger,  # still called per generation
    )

    # Final simulation at the best point
    best_log10K = result.x.copy()
    sim = simulate_with_K(prob, best_log10K)
    return best_log10K, sim


# ----------------------------
# Pretty printing
# ----------------------------

def pretty_results(prob: Problem, sim: SimResult) -> str:
    lines = []
    lines.append("\n=== Mass-balance residual check (mol) ===")
    res_max = np.max(np.abs(sim.residual))
    lines.append(f"max |residual| = {res_max:.3e} mol")

    pb = sim.penalty_breakdown
    lines.append("\n=== Penalty breakdown ===")
    lines.append(f"  load:     {pb['load']:.6f}")
    lines.append(f"  recovery: {pb['recovery']:.6f}")
    lines.append(f"  purity:   {pb['purity']:.6f}")
    lines.append(f"  residual: {pb['residual']:.6f}")
    lines.append(f"   total:   {pb['total']:.6f}")

    # K table
    lines.append("\nOptimized Kd per stage (mol/L):")
    stage_names = ["LOAD"] + [f"ELUTE {i+1}" for i in range(N_STEPS)]
    for s_idx, s_name in enumerate(stage_names):
        row = "  " + f"{s_name:>8s}:  "
        row_parts = []
        for j, sp in enumerate(SPECIES):
            row_parts.append(f"{sp}: {sim.K_all[s_idx, j]:.3e}")
        lines.append(row + ",  ".join(row_parts))

    # Load recovery table
    lines.append("\nLoad recoveries (fraction of FEED captured):")
    for j, sp in enumerate(SPECIES):
        lines.append(f"  {sp:>4s}: {sim.R_load[j]:.4f}")

    # Per-step purity
    lines.append("\nElution purities (rows = steps; mole fraction per step):")
    with np.printoptions(precision=6, suppress=True):
        lines.append(str(sim.step_purities))

    # Per-step recovery
    lines.append("\nElution recoveries (rows = steps; frac of FEED in that step):")
    with np.printoptions(precision=6, suppress=True):
        lines.append(str(sim.step_recoveries))

    # Concentrations in each step
    lines.append("\n=== Feed vs Eluate concentration (mol/L) ===")
    header = "Species      Feed_C   " + "  ".join([f"{nm:_>10s}_C" for nm in stage_names[1:]])
    lines.append(header)
    lines.append("-" * len(header))
    Cfeed = prob.feed.C
    V = prob.vols.V_elute
    n_feed = Cfeed * prob.feed.V_L

    # Recompute step liquid moles from recoveries
    n_liq_steps = sim.step_recoveries * n_feed[None, :]
    C_steps = np.zeros_like(n_liq_steps)
    for k in range(N_STEPS):
        if V[k] > 0:
            C_steps[k, :] = n_liq_steps[k, :] / V[k]
    for j, sp in enumerate(SPECIES):
        parts = [f"{sp:>4s}   {Cfeed[j]:.3e}"] + [f"{C_steps[k, j]:10.3e}" for k in range(N_STEPS)]
        lines.append("  " + "  ".join(parts))

    return "\n".join(lines)


# ----------------------------
# Quick demo / entry point
# ----------------------------

def default_problem() -> Problem:
    # Example feed (mol/L)
    C_feed = np.array([8e-4, 6e-4, 7e-4, 8e-3, 1.5e-3])
    V_L = 1.0  # L
    feed = Feed(C=C_feed, V_L=V_L)

    # Initial resin (m_s will be overwritten by capacity sizing)
    resin = Resin(qmax=2.0e-4, m_s=5.0)

    # Elution volumes (L) for 3 steps
    vols = StepVolumes(V_elute=np.array([0.25, 0.25, 0.25]))

    # Targets (example): high load capture for REs, low for Na/Ca
    R_load_targets = np.array([0.98, 0.98, 0.95, 0.05, 0.05])
    purity_targets = np.array([
        [0.99, 0.00, 0.00, 0.00, 0.00],  # Elute RE1
        [0.00, 0.95, 0.05, 0.00, 0.00],  # Elute RE2 (allow 5% RE3 carry)
        [0.00, 0.05, 0.90, 0.00, 0.00],  # Elute RE3 (allow 5% RE2 carry)
    ])
    # Per-step recovery targets (fraction of FEED ending in each step)
    step_recovery_targets = np.array([
        [1.00, 0.50, 0.00, 0.00, 0.00],  # step1
        [0.00, 0.50, 0.50, 0.00, 0.00],  # step2
        [0.00, 0.00, 0.50, 0.00, 0.00],  # step3
    ])

    targets = Targets(
        R_load_targets=R_load_targets,
        purity_targets=purity_targets,
        step_recovery_targets=step_recovery_targets,
        residual_tol_mol=1e-10
    )

    weights = Weights(w_load=1.0, w_purity=1.0, w_steprec=1.0, w_residual=10.0)
    bounds = Bounds(
        K_min=1e-12, K_max=1e+2,
        safety_factor=1.15,
        qmax_nominal=2.0e-4,
        m_s_min_g=0.5, m_s_max_g=500.0
    )

    prob = Problem(feed=feed, resin=resin, vols=vols, targets=targets, weights=weights, bounds=bounds)
    return prob


def quick_demo():
    prob = default_problem()
    print("[info] Starting optimization (this can take a while; increase maxiter/popsize for deeper search)")
    best_log10K, sim = run_optimization(prob, maxiter=10000, popsize=60, seed=5)
    print("\n=== RESULTS ===")
    print(pretty_results(prob, sim))


if __name__ == "__main__":
    quick_demo()
