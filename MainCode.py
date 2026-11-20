import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import curve_fit
from scipy.integrate import solve_ivp


def growth_rate(S, k1, k2):
    return k1 * np.maximum(S - 1, 0) ** k2


def nucleation_rate(S, A, B):
    S = np.asarray(S, dtype=float)
    rates = np.zeros_like(S)
    supersaturated = S > 1
    rates[supersaturated] = A * np.exp(-B / np.log(S[supersaturated]) ** 2)
    return rates


data = np.loadtxt(
    "SoF-Coursework-26-27-KineticData.csv",
    delimiter=",",
    skiprows=1,
)
S, G_measured, J_measured = data.T

growth_params, _ = curve_fit(
    growth_rate, S, G_measured, p0=(G_measured.max(), 1), bounds=(0, np.inf)
)
nucleation_params, _ = curve_fit(
    nucleation_rate, S, J_measured, p0=(J_measured.max(), 1), bounds=(0, np.inf)
)

k1, k2 = growth_params
A, B = nucleation_params

print(f"Growth parameters:     k1 = {k1:.6g} µm/s, k2 = {k2:.6g}")
print(f"Nucleation parameters: A = {A:.6g} crystals/(kg·s), B = {B:.6g}")

S_plot = np.linspace(S.min(), S.max(), 300)
fig, (ax_growth, ax_nucleation) = plt.subplots(
    1, 2, figsize=(10, 4), layout="constrained"
)

ax_growth.plot(S_plot, growth_rate(S_plot, k1, k2), label="Fitted equation")
ax_growth.scatter(S, G_measured, s=18, label="Measured data", zorder=3)
ax_growth.set(
    title="Crystal growth kinetics",
    xlabel="Supersaturation, S",
    ylabel="Growth rate, G (µm/s)",
)
ax_growth.legend()

ax_nucleation.plot(S_plot, nucleation_rate(S_plot, A, B), label="Fitted equation")
ax_nucleation.scatter(S, J_measured, s=18, label="Measured data", zorder=3)
ax_nucleation.set(
    title="Primary nucleation kinetics",
    xlabel="Supersaturation, S",
    ylabel="Nucleation rate, J (crystals/(kg·s))",
)
ax_nucleation.legend()


# Reference batch conditions
temperature = 15.0       # °C
c0 = 8.0                 # g/kg of dissolved Optimus
mass_basis_kg = 1.0      # kg
simulation_end_time = 86400.0  # s

# Seed properties
seed_mass = 1.0          # g
seed_mean = 100.0        # µm
seed_std = 10.0          # µm
crystal_density = 1.11e-12  # g/µm³
shape_factor = np.pi / 4

# Size grid
bin_width = 1.0          # µm
max_size = 500.0         # µm
bin_edges = np.arange(0.0, max_size + bin_width, bin_width)
bin_centres = (bin_edges[:-1] + bin_edges[1:]) / 2

# Convert the seed distribution into crystal counts per bin
seed_weights = np.exp(-0.5 * ((bin_centres - seed_mean) / seed_std) ** 2) # Relative Counts
mass_per_crystal = (crystal_density * shape_factor * bin_centres**3) # Mass of 1 crystal in each bin

# Sum each weight times its crystal mass to get the trial mass.
# Divide the target seed mass by the trial mass to get the scaling factor
# Multiply each weight by that factor to get the crystal count in its bin
seed_counts = seed_weights * (seed_mass / np.dot(seed_weights, mass_per_crystal)) 

# Initial solubility, supersaturation and rates
c_star = 3.37 * np.exp(0.0359 * temperature)
S0 = c0 / c_star
G0 = growth_rate(S0, k1, k2)
J0 = nucleation_rate(S0, A, B)

print(f"Equilibrium concentration: {c_star:.3f} g/kg")
print(f"Initial supersaturation:   {S0:.3f}")
print(f"Initial growth rate:       {G0:.3f} µm/s")
print(f"Initial nucleation rate:   {J0:.3e} crystals/(kg·s)")
print(f"Total seed count:          {seed_counts.sum():,.0f}")
print(f"Reconstructed seed mass:   {np.dot(seed_counts, mass_per_crystal):.6f} g")