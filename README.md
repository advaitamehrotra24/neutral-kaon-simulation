# Neutral Kaon Simulation

A Monte Carlo simulation of how neutral kaons oscillate between matter (K⁰) and antimatter (K̄⁰), and how that reveals time-reversal (T) and CP violation, assuming CPT symmetry.

The full physics is in [docs/physics.pdf](docs/physics.pdf).

## What the code does
1. Produces equal numbers of K⁰ and K̄⁰ mesons.
2. Samples a decay time for each one.
3. Uses the charge of the emitted lepton to tell which flavour it was when it decayed.
4. Compares the two flips using the Kabir asymmetry.

## Results

| Quantity                      | Value                                  |
| ----------------------------- | -------------------------------------- |
| Simulated asymmetry (seed 42) | 0.00624 ± 0.00033                      |
| Expected from the input ε     | 0.00646                                |
| CPLEAR measurement            | 0.0066 ± 0.0013 (stat) ± 0.0010 (syst) |

ε is an input to the code, so this tests the analysis method (not a new measurement).

![Kabir asymmetry against decay time](plots/3_kabir_asymmetry_vs_time.png)

## Controls
- CP violation switched off (ε = 0)
- Unflipped events, which should show no asymmetry
- A 0.5% detector bias, which is then corrected using the unflipped events

![Main measurement and controls](plots/4_controls_summary.png)

## How to run it
Needs Python 3 and NumPy 2.0 or newer.

    pip install -r requirements.txt
    python kaon_sim.py

The results print to the terminal and four plots are saved in `plots/`.

## About
I planned the Monte Carlo simulation and used an AI coding assistant to help translate the physics equations and my plan into code. I designed the three controls used in it and the multi-seed validation tests, and wrote this analysis.
