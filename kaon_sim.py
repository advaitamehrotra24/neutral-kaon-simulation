"""
Neutral kaon Monte Carlo: flavor tagging, mixing, and the Kabir (time-reversal) asymmetry.

Section numbers in the comments match the write-up (docs/physics.pdf).
Run:  pip install numpy matplotlib
      python kaon_sim.py
Outputs: results printed to the terminal + four PNG plots in ./plots/
"""
import os
import numpy as np
import matplotlib.pyplot as plt

# ---------------------------------------------------------------
# Settings
# ---------------------------------------------------------------
SEED = 42                 # fixed seed -> the same numbers every run
N0 = 10_000_000           # reference number of events per sample (section 3.1)
T_MIN, T_MAX = 0.0, 20.0  # time window in units of tau_S (CPLEAR used 1-20)
N_GRID = 20_001           # points on the time grid for the numerical CDF

# Kaon parameters (section 2.2 and 2.4)
TAU_S = 0.8954e-10        # K_S lifetime [s]
TAU_L = 5.116e-8          # K_L lifetime [s]
DM = 0.5293e10            # mass difference, in units of hbar/s
GS = 1.0                  # short-lived width (dimensionless)
GL = TAU_S / TAU_L        # long-lived width, ~0.00175
X = DM * TAU_S            # dimensionless mass difference, ~0.474
EPS_ABS = 2.228e-3        # |epsilon|
EPS_PHASE_DEG = 43.5      # phi_epsilon in degrees

rng = np.random.default_rng(SEED)
t_grid = np.linspace(T_MIN, T_MAX, N_GRID)


# ---------------------------------------------------------------
# 2.3  Time-evolution amplitudes g+(t), g-(t)   (m1 = 0)
# ---------------------------------------------------------------
def g_plus(t):
    return 0.5 * (np.exp(-GS * t / 2) + np.exp(-1j * X * t - GL * t / 2))

def g_minus(t):
    return 0.5 * (np.exp(-GS * t / 2) - np.exp(-1j * X * t - GL * t / 2))


# ---------------------------------------------------------------
# 2.4  q/p from epsilon
# ---------------------------------------------------------------
def q_over_p(eps_abs, phase_deg):
    eps = eps_abs * np.exp(1j * np.radians(phase_deg))
    return (1 - eps) / (1 + eps), eps


# ---------------------------------------------------------------
# 2.5  Semileptonic decay rates (gamma = 1, it cancels in every ratio)
# Returns (R(l+), R(l-)) for a meson born as "K" or "Kbar".
# ---------------------------------------------------------------
def rates(t, initial, r2):
    gp2 = np.abs(g_plus(t)) ** 2
    gm2 = np.abs(g_minus(t)) ** 2
    if initial == "K":
        return gp2, r2 * gm2          # l+ unmixed, l- mixed
    else:
        return gm2 / r2, gp2          # l+ mixed,   l- unmixed


# ---------------------------------------------------------------
# 3. Monte Carlo for one initial flavor
# ---------------------------------------------------------------
def simulate_sample(initial, r2, n_events):
    Rp, Rm = rates(t_grid, initial, r2)
    R_total = Rp + Rm

    # 3.2  Numerical CDF F(t), rising from 0 to 1, inverted by interpolation
    F = np.concatenate([[0.0], np.cumsum(0.5 * (R_total[1:] + R_total[:-1]) * np.diff(t_grid))])
    F /= F[-1]
    u = rng.random(n_events)
    t = np.interp(u, F, t_grid)                      # t = F^-1(u)

    # 3.3  Lepton charge: l+ with probability P(l+ | t)
    P_plus = np.interp(t, t_grid, Rp / R_total)
    is_plus = rng.random(n_events) < P_plus
    return t, is_plus


def run_experiment(eps_abs, phase_deg, eff_plus=1.0, eff_minus=1.0):
    """Simulate both samples and return the decay times and lepton charges
    for each, after applying detector efficiencies (used in Control 3)."""
    qp, eps = q_over_p(eps_abs, phase_deg)
    r2 = np.abs(qp) ** 2

    # 3.1  Events per sample are proportional to the integrated rate I,
    # so both samples represent the same number of PRODUCED mesons.
    I = {}
    for initial in ("K", "Kbar"):
        Rp, Rm = rates(t_grid, initial, r2)
        I[initial] = np.trapezoid(Rp + Rm, t_grid)
    I_ref = max(I.values())

    data = {}
    for initial in ("K", "Kbar"):
        n = rng.poisson(N0 * I[initial] / I_ref)
        t, is_plus = simulate_sample(initial, r2, n)

        # Detector: keep each lepton with its charge's efficiency
        eff = np.where(is_plus, eff_plus, eff_minus)
        seen = rng.random(n) < eff
        data[initial] = (t[seen], is_plus[seen])
    return data, eps, r2


# ---------------------------------------------------------------
# 4.1  Counters and asymmetries
# ---------------------------------------------------------------
def asymmetry(a, b):
    A = (a - b) / (a + b)
    sigma = np.sqrt((1 - A ** 2) / (a + b))          # ~ 1/sqrt(N)
    return A, sigma

def counts(data):
    tK, plusK = data["K"]
    tB, plusB = data["Kbar"]
    return {
        "N1_Kbar_to_lplus": np.sum(plusB),            # mixed: Kbar -> K
        "N2_K_to_lminus": np.sum(~plusK),             # mixed: K -> Kbar
        "U1_K_to_lplus": np.sum(plusK),               # unmixed: K -> K
        "U2_Kbar_to_lminus": np.sum(~plusB),          # unmixed: Kbar -> Kbar
    }

def analyse(data):
    c = counts(data)
    AT, sAT = asymmetry(c["N1_Kbar_to_lplus"], c["N2_K_to_lminus"])
    AU, sAU = asymmetry(c["U1_K_to_lplus"], c["U2_Kbar_to_lminus"])
    return c, (AT, sAT), (AU, sAU)


# ---------------------------------------------------------------
# Run the main measurement and the three controls (section 4.2)
# ---------------------------------------------------------------
def main():
    os.makedirs("plots", exist_ok=True)
    qp, eps = q_over_p(EPS_ABS, EPS_PHASE_DEG)
    r2 = np.abs(qp) ** 2
    AT_exact = (1 / r2 - r2) / (1 / r2 + r2)

    print(f"G_L = {GL:.5f},  X = {X:.4f}")
    print(f"Expected A_T: exact = {AT_exact:.5f},  4 Re(eps) = {4 * eps.real:.5f}")
    print(f"CPLEAR measured: 0.0066 +- 0.0013 (stat) +- 0.0010 (syst)\n")

    runs = {}
    # Main measurement: real epsilon, perfect detector
    runs["Main (real eps)"] = run_experiment(EPS_ABS, EPS_PHASE_DEG)
    # Control 1: CP violation switched off
    runs["Control 1 (eps = 0)"] = run_experiment(0.0, 0.0)
    # Control 3a: eps = 0, detector 0.5% better at l+
    runs["Control 3a (eps = 0, 0.5% bias)"] = run_experiment(0.0, 0.0, eff_minus=1 / 1.005)
    # Control 3b: real eps + the same bias, then corrected using unflipped channels
    runs["Control 3b (real eps + bias)"] = run_experiment(EPS_ABS, EPS_PHASE_DEG, eff_minus=1 / 1.005)

    summary = []
    print(f"{'Run':34s} {'A_T (flipped)':>20s} {'A_unflipped (Ctrl 2)':>22s}")
    for name, (data, _, _) in runs.items():
        c, (AT, sAT), (AU, sAU) = analyse(data)
        print(f"{name:34s} {AT:+.5f} +- {sAT:.5f}   {AU:+.5f} +- {sAU:.5f}")
        summary.append((name, AT, sAT, AU, sAU))

    # Control 3b correction: A_T(corrected) = A_T(measured) - A_unflipped
    _, AT_b, sAT_b, AU_b, sAU_b = summary[3]
    AT_corr, sAT_corr = AT_b - AU_b, np.hypot(sAT_b, sAU_b)
    print(f"{'Control 3b corrected':34s} {AT_corr:+.5f} +- {sAT_corr:.5f}")

    main_data = runs["Main (real eps)"][0]
    n_flipped = counts(main_data)["N1_Kbar_to_lplus"] + counts(main_data)["N2_K_to_lminus"]
    sig = summary[0][1] / summary[0][2]
    print(f"\nMain run: {n_flipped:,} flipped events, signal = {sig:.1f} sigma from zero")

    make_plots(main_data, r2, AT_exact, summary, (AT_corr, sAT_corr))
    print("Plots saved in ./plots/")


# ---------------------------------------------------------------
# Plots
# ---------------------------------------------------------------
def make_plots(data, r2, AT_exact, summary, corrected):
    bins = np.linspace(T_MIN, T_MAX, 81)
    centres = 0.5 * (bins[1:] + bins[:-1])
    width = bins[1] - bins[0]
    t_fine = np.linspace(T_MIN, T_MAX, 1000)

    # Plot 1: decay-time distributions vs the analytic rates (checks 3.2 and 3.3)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
    for ax, initial, label in zip(axes, ("K", "Kbar"), ("K⁰", "K̄⁰")):
        t, is_plus = data[initial]
        Rp, Rm = rates(t_fine, initial, r2)
        Rp_g, Rm_g = rates(t_grid, initial, r2)
        norm = len(t) * width / np.trapezoid(Rp_g + Rm_g, t_grid)
        for mask, R, name, col in ((is_plus, Rp, "ℓ⁺", "tab:red"), (~is_plus, Rm, "ℓ⁻", "tab:blue")):
            h, _ = np.histogram(t[mask], bins)
            ax.errorbar(centres, h, yerr=np.sqrt(h), fmt=".", color=col, ms=3, label=f"MC {name}")
            ax.plot(t_fine, norm * R, color=col, lw=1, label=f"theory {name}")
        ax.set_yscale("log")
        ax.set_title(f"Born as {label}")
        ax.set_xlabel("decay time t / τ_S")
        ax.legend(fontsize=8)
    axes[0].set_ylabel("events per bin")
    fig.suptitle("Decay-time distributions: simulation vs analytic rates")
    fig.tight_layout()
    fig.savefig("plots/1_decay_time_distributions.png", dpi=150)
    plt.close(fig)

    # Plot 2: flavor oscillation (unmixed - mixed)/(unmixed + mixed) for K0
    t, is_plus = data["K"]
    hu, _ = np.histogram(t[is_plus], bins)
    hm, _ = np.histogram(t[~is_plus], bins)
    ok = (hu + hm) > 0
    A = (hu[ok] - hm[ok]) / (hu[ok] + hm[ok])
    sA = np.sqrt((1 - A ** 2) / (hu[ok] + hm[ok]))
    gp2, gm2 = np.abs(g_plus(t_fine)) ** 2, r2 * np.abs(g_minus(t_fine)) ** 2
    fig, ax = plt.subplots(figsize=(8, 4.2))
    ax.errorbar(centres[ok], A, yerr=sA, fmt=".", color="k", ms=3, label="simulation")
    ax.plot(t_fine, (gp2 - gm2) / (gp2 + gm2), color="tab:green", label="theory")
    ax.axhline(0, color="grey", lw=0.5)
    ax.set_xlabel("decay time t / τ_S")
    ax.set_ylabel("(unmixed − mixed) / (unmixed + mixed)")
    ax.set_title("K⁰ ↔ K̄⁰ oscillation (born as K⁰)")
    ax.legend()
    fig.tight_layout()
    fig.savefig("plots/2_flavor_oscillation.png", dpi=150)
    plt.close(fig)

    # Plot 3: Kabir asymmetry A_T in time bins (should be flat)
    tb = np.linspace(T_MIN, T_MAX, 21)
    cb = 0.5 * (tb[1:] + tb[:-1])
    tK, plusK = data["K"]
    tB, plusB = data["Kbar"]
    n1, _ = np.histogram(tB[plusB], tb)
    n2, _ = np.histogram(tK[~plusK], tb)
    ok = (n1 + n2) > 100
    A = (n1[ok] - n2[ok]) / (n1[ok] + n2[ok])
    sA = np.sqrt((1 - A ** 2) / (n1[ok] + n2[ok]))
    fig, ax = plt.subplots(figsize=(8, 4.2))
    ax.axhspan(0.0066 - 0.0016, 0.0066 + 0.0016, color="orange", alpha=0.25,
               label="CPLEAR 1998 (±1σ, stat ⊕ syst)")
    ax.errorbar(cb[ok], A, yerr=sA, fmt="o", color="k", ms=4, label="simulation")
    ax.axhline(AT_exact, color="tab:red", label=f"expected {AT_exact:.4f}")
    ax.axhline(0, color="grey", lw=0.5)
    ax.set_xlabel("decay time t / τ_S")
    ax.set_ylabel("A_T")
    ax.set_title("Kabir asymmetry vs decay time")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig("plots/3_kabir_asymmetry_vs_time.png", dpi=150)
    plt.close(fig)

    # Plot 4: summary of the main run and the three controls
    labels, vals, errs, cols = [], [], [], []
    for name, AT, sAT, AU, sAU in summary:
        labels.append(f"{name}\nflipped A_T"); vals.append(AT); errs.append(sAT); cols.append("tab:red")
    labels.append("Control 2\nunflipped (real eps)"); vals.append(summary[0][3]); errs.append(summary[0][4]); cols.append("tab:blue")
    labels.append("Control 3b\ncorrected"); vals.append(corrected[0]); errs.append(corrected[1]); cols.append("tab:green")
    y = np.arange(len(labels))[::-1]
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.axvline(AT_exact, color="tab:red", ls="--", lw=1, label="expected A_T")
    ax.axvline(0, color="grey", lw=0.8)
    for v, e, yy, col in zip(vals, errs, y, cols):
        ax.errorbar(v, yy, xerr=e, fmt="o", color=col, capsize=4)
    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=8)
    ax.set_xlabel("asymmetry")
    ax.set_title("Main measurement and controls")
    ax.legend(fontsize=8, loc="lower right")
    fig.tight_layout()
    fig.savefig("plots/4_controls_summary.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()