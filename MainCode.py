import matplotlib.pyplot as plt
import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import curve_fit


def growth_rate(S, k1, k2):
    return k1 * np.maximum(S - 1, 0) ** k2


def nucleation_rate(S, A, B):
    S = np.asarray(S, dtype=float)
    rates = np.zeros_like(S)
    supersaturated = S > 1
    rates[supersaturated] = A * np.exp(-B / np.log(S[supersaturated]) ** 2)
    return rates


# Fit the growth and primary nucleation equations.
data = np.loadtxt(
    "SoF-Coursework-26-27-KineticData.csv",
    delimiter=",",
    skiprows=1,
)
S_measured, G_measured, J_measured = data.T

growth_params, _ = curve_fit(
    growth_rate, S_measured, G_measured, p0=(G_measured.max(), 1), bounds=(0, np.inf)
)
nucleation_params, _ = curve_fit(
    nucleation_rate, S_measured, J_measured, p0=(J_measured.max(), 1), bounds=(0, np.inf)
)
k1, k2 = growth_params
A, B = nucleation_params

print(f"Growth parameters:     k1 = {k1:.6g} µm/s, k2 = {k2:.6g}")
print(f"Nucleation parameters: A = {A:.6g} crystals/(kg·s), B = {B:.6g}")

S_plot = np.linspace(S_measured.min(), S_measured.max(), 300)
fig_kinetics, (ax_growth, ax_nucleation) = plt.subplots(
    1, 2, figsize=(10, 4), layout="constrained"
)

ax_growth.plot(S_plot, growth_rate(S_plot, k1, k2), label="Fitted equation")
ax_growth.scatter(S_measured, G_measured, s=18, label="Measured data", zorder=3)
ax_growth.set(
    title="Crystal growth kinetics",
    xlabel="Supersaturation, S",
    ylabel="Growth rate, G (µm/s)",
)
ax_growth.legend()

ax_nucleation.plot(S_plot, nucleation_rate(S_plot, A, B), label="Fitted equation")
ax_nucleation.scatter(S_measured, J_measured, s=18, label="Measured data", zorder=3)
ax_nucleation.set(
    title="Primary nucleation kinetics",
    xlabel="Supersaturation, S",
    ylabel="Nucleation rate, J (crystals/(kg·s))",
)
ax_nucleation.legend()


# Set up the reference batch.
temperature = 15.0           # °C, held constant in the reference run
c0 = 8.0                     # g/kg of dissolved Optimus
mass_basis_kg = 1.0          # kg, assumed calculation basis
simulation_end_time = 86_400.0  # s

# Seed properties
seed_mass = 1.0              # g
seed_mean = 100.0            # µm
seed_std = 10.0              # µm
crystal_density = 1.11e-12   # g/µm³
shape_factor = np.pi / 4

# Size grid
bin_width = 1.0              # µm
max_size = 500.0             # µm
bin_edges = np.arange(0.0, max_size + bin_width, bin_width)
bin_centres = (bin_edges[:-1] + bin_edges[1:]) / 2

# Use the bell curve to set the relative count in each bin.
seed_weights = np.exp(-0.5 * ((bin_centres - seed_mean) / seed_std) ** 2)
# Use each bin midpoint to estimate the mass of one crystal in that bin.
mass_per_crystal = crystal_density * shape_factor * bin_centres**3

# Treat the bell-curve weights as trial crystal counts.
# Multiply each trial count by the mass of one crystal in its bin,
# then add the results to get the total trial mass.
trial_mass = np.dot(seed_weights, mass_per_crystal)

# Divide the given seed mass by the trial mass to get the scaling factor.
scale_factor = seed_mass / trial_mass

# Multiply each trial count by that factor to get its bin's initial count.
seed_counts = seed_weights * scale_factor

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


# Simulate the reference batch
def dissolved_concentration(crystal_mass):
    # Subtract the original seed mass to find how much Optimus left the liquid.
    mass_removed_from_liquid = crystal_mass - seed_mass
    # Convert the removed mass to g/kg and subtract it from the starting concentration.
    return c0 - mass_removed_from_liquid / mass_basis_kg


def population_balance(t, counts):
    # Multiply each bin count by its mass per crystal and add up the solid mass.
    crystal_mass = np.dot(counts, mass_per_crystal)
    concentration = dissolved_concentration(crystal_mass)

    # Divide by the equilibrium concentration to get the current supersaturation.
    supersaturation = concentration / c_star

    # Use the fitted equations to calculate the current rates.
    G = growth_rate(supersaturation, k1, k2)
    J = nucleation_rate(supersaturation, A, B)

    # Divide the growth rate (µm/s) by the bin width (µm) to get a rate in 1/s.
    # Multiply by each source bin's count to estimate how many crystals
    # cross into the next larger bin per second.
    transfers = (G / bin_width) * counts[:-1]

    # Subtract each transfer from its source bin and add it to the next bin.
    dcounts_dt = np.zeros_like(counts)
    dcounts_dt[:-1] -= transfers
    dcounts_dt[1:] += transfers

    # Convert nucleation from crystals per kg per second to crystals per second for the whole batch, then add them to the smallest bin.
    dcounts_dt[0] += J * mass_basis_kg
    return dcounts_dt


# Save more closely spaced results early in the batch when changes are fastest.
output_times = np.r_[0.0, np.geomspace(0.1, simulation_end_time, 300)]
solution = solve_ivp(
    population_balance,
    (0.0, simulation_end_time),
    seed_counts,
    t_eval=output_times,
    rtol=1e-7,
    atol=1e-9,
)
if not solution.success:
    raise RuntimeError(solution.message)

# Each column holds the counts at one saved time.
# Sum count times mass per crystal to get the solid mass at each time.
crystal_mass_over_time = mass_per_crystal @ solution.y
concentration_over_time = dissolved_concentration(crystal_mass_over_time)
final_counts = solution.y[:, -1]

print(f"Final crystal mass: {crystal_mass_over_time[-1]:.4f} g")
print(f"Final dissolved concentration: {concentration_over_time[-1]:.4f} g/kg")

fig_batch, (ax_concentration, ax_sizes) = plt.subplots(
    1, 2, figsize=(10, 4), layout="constrained"
)

# Spread out the early part of the batch while keeping time zero visible.
ax_concentration.plot(solution.t, concentration_over_time, label="Simulation")
ax_concentration.axhline(c_star, linestyle="--", color="grey", label="Equilibrium")
ax_concentration.set_xscale("symlog", linthresh=1)
ax_concentration.set(
    xlabel="Time (s)",
    ylabel="Dissolved concentration (g/kg)",
    title="Dissolved Optimus over time",
)
ax_concentration.legend()

# Draw one step per size bin to compare the starting and final counts.
ax_sizes.stairs(seed_counts, bin_edges, label="Initial seeds")
ax_sizes.stairs(final_counts, bin_edges, label="After 24 h")
ax_sizes.set(
    xlabel="Crystal size (µm)",
    ylabel="Crystals per bin",
    title="Crystal size distribution",
    xlim=(50, 230),
)
ax_sizes.legend()

# Check for buildup in the largest bin at the saved times.
max_last_bin_count = solution.y[-1, :].max()
print(f"Maximum count in the largest bin: {max_last_bin_count:.2e}")

plt.show()

# Start the moments model with the same seeds as the size-bin model.
# For each moment, multiply each bin count by the corresponding power of its midpoint size, then add the results across all bins.
initial_moments = np.array([
    seed_counts.sum(),
    np.dot(seed_counts, bin_centres),
    np.dot(seed_counts, bin_centres**2),
    np.dot(seed_counts, bin_centres**3),
])

mu0, mu1, mu2, mu3 = initial_moments

# Check that the moments recover the original mean size and seed mass.
print(f"Mean seed size from moments: {mu1 / mu0:.2f} µm")
print(f"Seed mass from moments:     {crystal_density * shape_factor * mu3:.6f} g")

def moment_balance(t, moments):
    mu0, mu1, mu2, mu3 = moments

    # Convert the third moment to solid mass, then use the mass balance
    # to find the current dissolved concentration and supersaturation.
    crystal_mass = crystal_density * shape_factor * mu3
    concentration = dissolved_concentration(crystal_mass)
    supersaturation = concentration / c_star

    G = growth_rate(supersaturation, k1, k2)
    J = nucleation_rate(supersaturation, A, B)

    # Nucleation adds crystals at zero size in the lecture model.
    # Multiply J by the kg basis to get new crystals per second for the batch.
    dmu0_dt = J * mass_basis_kg

    # Growth changes the size moments according to dm_j/dt = j * G * m_(j-1).
    dmu1_dt = G * mu0
    dmu2_dt = 2 * G * mu1
    dmu3_dt = 3 * G * mu2

    return np.array([dmu0_dt, dmu1_dt, dmu2_dt, dmu3_dt])

# Start with the four seed moments and save results at the same times as the size-bin simulation so we can compare them point by point.
moment_solution = solve_ivp(
    moment_balance,
    (0.0, simulation_end_time),
    initial_moments,
    t_eval=output_times,
    rtol=1e-7,
    atol=1e-9,
)

if not moment_solution.success:
    raise RuntimeError(moment_solution.message)

# Each row holds one moment across all saved times.
mu0_over_time, mu1_over_time, mu2_over_time, mu3_over_time = moment_solution.y

# Convert the third moment to solid mass, then calculate how much Optimus
# remains dissolved using the same mass balance as the size-bin model.
moment_crystal_mass = crystal_density * shape_factor * mu3_over_time
moment_concentration = dissolved_concentration(moment_crystal_mass)

# Divide the sum of crystal lengths by the number of crystals at each time.
moment_mean_size = mu1_over_time / mu0_over_time

print(f"Initial mean size from moments: {moment_mean_size[0]:.2f} µm")
print(f"Final mean size from moments:   {moment_mean_size[-1]:.2f} µm")

# Multiply each bin count by its midpoint to get the total crystal length.
# Divide by the total number of crystals to get the mean size at each time.
bin_mean_size = (bin_centres @ solution.y) / solution.y.sum(axis=0)

# Compare the predictions at matching times and report their largest gaps.
concentration_gap = np.abs(concentration_over_time - moment_concentration)
mean_size_gap = np.abs(bin_mean_size - moment_mean_size)

print(f"Maximum concentration difference: {concentration_gap.max():.4f} g/kg")
print(f"Maximum mean-size difference:     {mean_size_gap.max():.3f} µm")
print(f"Final mean size, bins:            {bin_mean_size[-1]:.3f} µm")
print(f"Final mean size, moments:         {moment_mean_size[-1]:.3f} µm")

fig_compare, (ax_c, ax_mean) = plt.subplots(
    1, 2, figsize=(10, 4), layout="constrained"
)

ax_c.plot(solution.t, concentration_over_time, label="Size bins")
ax_c.plot(moment_solution.t, moment_concentration, "--", label="Moments")
ax_c.set(ylabel="Dissolved Optimus (g/kg)", title="Liquid concentration")

ax_mean.plot(solution.t, bin_mean_size, label="Size bins")
ax_mean.plot(moment_solution.t, moment_mean_size, "--", label="Moments")
ax_mean.set(ylabel="Number-weighted mean size (µm)", title="Mean crystal size")

# Use the same time scale on both panels to show the early changes.
for ax in (ax_c, ax_mean):
    ax.set_xscale("symlog", linthresh=1)
    ax.set_xlabel("Time (s)")
    ax.legend()
