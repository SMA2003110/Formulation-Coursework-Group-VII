import matplotlib.pyplot as plt
import numpy as np
from scipy.integrate import solve_ivp
from scipy.interpolate import PchipInterpolator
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


def build_size_grid(size_step):
    edges = np.linspace(0.0, max_size, round(max_size / size_step) + 1)
    sizes = (edges[:-1] + edges[1:]) / 2
    particle_masses = crystal_density * shape_factor * sizes**3

    # The bell curve gives relative counts. Multiply each trial count by the
    # mass of one crystal in its bin and sum to get the total trial mass.
    weights = np.exp(-0.5 * ((sizes - seed_mean) / seed_std) ** 2)
    trial_mass = np.dot(weights, particle_masses)

    # Scale all counts by the same factor so their masses add up to 1 g.
    initial_counts = weights * (seed_mass / trial_mass)
    return edges, sizes, particle_masses, initial_counts


bin_edges, bin_centres, mass_per_crystal, seed_counts = build_size_grid(bin_width)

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
def dissolved_concentration(crystal_mass, initial_concentration=c0):
    # Subtract the original seed mass to find how much Optimus left the liquid.
    mass_removed_from_liquid = crystal_mass - seed_mass
    # Convert the removed mass to g/kg and subtract it from the starting concentration.
    return initial_concentration - mass_removed_from_liquid / mass_basis_kg


def fitted_growth(supersaturation):
    return growth_rate(supersaturation, k1, k2)


def population_balance(
    t, counts, particle_masses, size_step, initial_concentration, equilibrium, growth_model
):
    # Multiply each bin count by its mass per crystal and add up the solid mass.
    crystal_mass = np.dot(counts, particle_masses)
    concentration = dissolved_concentration(crystal_mass, initial_concentration)

    # Divide by the equilibrium concentration to get the current supersaturation.
    supersaturation = concentration / equilibrium

    # Use the selected growth model and the fitted primary nucleation equation.
    G = growth_model(supersaturation)
    J = nucleation_rate(supersaturation, A, B)

    # Divide the growth rate (µm/s) by the bin width (µm) to get a rate in 1/s.
    # Multiply by each source bin's count to estimate how many crystals
    # cross into the next larger bin per second.
    transfers = (G / size_step) * counts[:-1]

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
    args=(mass_per_crystal, bin_width, c0, c_star, fitted_growth),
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

# Reference grid convergence against the method of moments.
moment_variance = mu2_over_time / mu0_over_time - moment_mean_size**2
moment_final_sd = np.sqrt(max(0.0, moment_variance[-1]))
print("\nReference grid convergence against the method of moments")
print(" Bin (µm)   Max c error (g/kg)   Max mean error (µm)   Final SD (µm)   Order c / mean")

previous_errors = None
for size_step in (2 * bin_width, bin_width, bin_width / 2, bin_width / 4):
    if size_step == bin_width:
        sizes, particle_masses, grid_solution = bin_centres, mass_per_crystal, solution
    else:
        _, sizes, particle_masses, initial_counts = build_size_grid(size_step)
        grid_solution = solve_ivp(
            population_balance,
            (0.0, simulation_end_time),
            initial_counts,
            args=(particle_masses, size_step, c0, c_star, fitted_growth),
            t_eval=output_times,
            rtol=1e-7,
            atol=1e-9,
        )
        if not grid_solution.success:
            raise RuntimeError(grid_solution.message)

    # Compare concentration and mean size at the same saved times.
    grid_counts = grid_solution.y
    grid_concentration = dissolved_concentration(particle_masses @ grid_counts)
    grid_mean = (sizes @ grid_counts) / grid_counts.sum(axis=0)
    errors = np.array([
        np.max(np.abs(grid_concentration - moment_concentration)),
        np.max(np.abs(grid_mean - moment_mean_size)),
    ])

    # Measure the artificial spreading of the final size distribution.
    final_grid_counts = grid_counts[:, -1]
    final_grid_sd = np.sqrt(
        np.average((sizes - grid_mean[-1])**2, weights=final_grid_counts)
    )
    order_text = "     —"
    if previous_errors is not None and np.all(errors > 0) and np.all(previous_errors > 0):
        c_order, mean_order = np.log2(previous_errors / errors)
        order_text = f"{c_order:.3f} / {mean_order:.3f}"
    print(
        f"{size_step:9.2f} {errors[0]:19.6f} {errors[1]:21.4f}"
        f" {final_grid_sd:15.2f}   {order_text}"
    )
    previous_errors = errors

print(f"Final size SD from moments: {moment_final_sd:.2f} µm")

# At the finest width, tighten the time solver tolerances to see whether
# time integration contributes materially to the observed differences.
fine_step = bin_width / 4
_, fine_sizes, fine_masses, fine_seeds = build_size_grid(fine_step)
tight_solution = solve_ivp(
    population_balance,
    (0.0, simulation_end_time),
    fine_seeds,
    args=(fine_masses, fine_step, c0, c_star, fitted_growth),
    t_eval=output_times,
    rtol=1e-9,
    atol=1e-11,
)
if not tight_solution.success:
    raise RuntimeError(tight_solution.message)

tight_concentration = dissolved_concentration(fine_masses @ tight_solution.y)
tight_mean = (fine_sizes @ tight_solution.y) / tight_solution.y.sum(axis=0)
print(
    f"Tighter tolerances at {fine_step:g} µm, maximum change: "
    f"{np.max(np.abs(tight_concentration - grid_concentration)):.2e} g/kg, "
    f"{np.max(np.abs(tight_mean - grid_mean)):.2e} µm"
)


# Compare operating conditions

def run_operating_case(case_temperature, initial_concentration, size_step, growth_model):
    equilibrium = 3.37 * np.exp(0.0359 * case_temperature)
    available_mass = mass_basis_kg * (initial_concentration - equilibrium)
    if available_mass <= 0:
        return None

    _, sizes, particle_masses, initial_counts = build_size_grid(size_step)

    # The solver tracks total solid mass, including the original seeds.
    target_mass = seed_mass + 0.95 * available_mass

    def reaches_target(t, counts, *_):
        # The event occurs when the solid mass reaches the recovery target.
        return np.dot(counts, particle_masses) - target_mass

    reaches_target.direction = 1
    reaches_target.terminal = True

    result = solve_ivp(
        population_balance,
        (0.0, simulation_end_time),
        initial_counts,
        args=(particle_masses, size_step, initial_concentration, equilibrium, growth_model),
        events=reaches_target,
        rtol=1e-7,
        atol=1e-9,
    )
    if not result.success:
        raise RuntimeError(result.message)
    if not result.t_events[0].size:
        return None

    # Read the time and size-bin counts at the instant the target is reached.
    time_s = result.t_events[0][0]
    counts = result.y_events[0][0]

    # Subtract the original seeds before calculating production per minute.
    new_mass = np.dot(counts, particle_masses) - seed_mass
    mean_size = np.dot(counts, sizes) / counts.sum()
    size_std = np.sqrt(np.dot(counts, (sizes - mean_size)**2) / counts.sum())

    return {
        "temperature": case_temperature,
        "c0": initial_concentration,
        "time_s": time_s,
        "new_mass": new_mass,
        "productivity": new_mass / (time_s / 60),
        "mean_size": mean_size,
        "size_std": size_std,
        "last_bin": result.y[-1].max(),
    }


# The concentration ceiling defines the sensitivity study. The kinetic data
# supply a separate limit on initial supersaturation at each temperature.
temperatures = np.arange(0.0, 21.0, 1.0)
concentrations = np.arange(7.0, 15.25, 0.25)
concentration_ceiling = concentrations[-1]
max_supersaturation = S_measured.max()
operating_points = []

for T in temperatures:
    equilibrium = 3.37 * np.exp(0.0359 * T)
    kinetic_limit = max_supersaturation * equilibrium
    operating_points.extend(
        (T, c) for c in concentrations if equilibrium < c <= kinetic_limit
    )
    # Include the kinetic boundary even when it falls between grid points.
    if concentrations[0] <= kinetic_limit < concentration_ceiling:
        operating_points.append((T, kinetic_limit))

# Include the intersection of the concentration ceiling and the kinetic limit.
boundary_temperature = np.log(concentration_ceiling / (3.37 * max_supersaturation)) / 0.0359
if temperatures[0] <= boundary_temperature <= temperatures[-1]:
    operating_points.append((boundary_temperature, concentration_ceiling))
operating_points = sorted(set(operating_points))

# Use the measured growth rates as an alternative to the fitted growth law.
# Interpolate only within the measured range and keep the nucleation law fixed.
growth_interpolator = PchipInterpolator(S_measured, G_measured, extrapolate=False)


def interpolated_growth(supersaturation):
    if supersaturation <= 1.0:
        return 0.0
    # Allow floating-point roundoff when reconstructing S at the upper endpoint.
    if not S_measured[0] <= supersaturation <= max_supersaturation + 1e-12:
        raise ValueError(f"Supersaturation {supersaturation:g} is outside the growth data.")
    return float(growth_interpolator(min(supersaturation, max_supersaturation)))


def screen_operating_conditions(label, growth_model):
    cases = []
    print(f"\n{label} at 95% recovery")
    print(" T (°C)   c0 (g/kg)   Time (s)   New mass (g)   g/min   Mean ± SD (µm)")

    for T, starting_c in operating_points:
        case = run_operating_case(T, starting_c, bin_width, growth_model)
        if case is None:
            print(f"{T:7.2f} {starting_c:11.3f}   Recovery target not reached within 24 h")
            continue

        cases.append(case)
        print(
            f"{T:7.2f} {starting_c:11.3f} {case['time_s']:10.2f} "
            f"{case['new_mass']:14.3f} {case['productivity']:7.3f} "
            f"{case['mean_size']:8.2f} ± {case['size_std']:.2f}"
        )

    print(f"Cases reaching target: {len(cases)}/{len(operating_points)}")
    if cases:
        best = max(cases, key=lambda case: case["productivity"])
        print(
            f"Best tested case: {best['temperature']:.2f} °C, {best['c0']:g} g/kg, "
            f"{best['time_s']:.2f} s, {best['productivity']:.3f} g/min"
        )
    return cases


print(f"\nExtended sweep: {len(operating_points)} cases, S0 ≤ {max_supersaturation:.6f}")
cases = screen_operating_conditions("Fitted growth equation", fitted_growth)
screen_operating_conditions("Interpolated growth data", interpolated_growth)

# Rerun the two most productive cases with half the bin width.
leading_cases = sorted(cases, key=lambda case: case["productivity"], reverse=True)[:2]
print("\nGrid check for the two leading cases")

for coarse in leading_cases:
    fine = run_operating_case(
        coarse["temperature"], coarse["c0"], bin_width / 2, fitted_growth
    )
    if fine is None:
        print("Finer grid did not reach the target.")
        continue

    print(
        f"{coarse['temperature']:g} °C, {coarse['c0']:g} g/kg: "
        f"{coarse['productivity']:.3f} to {fine['productivity']:.3f} g/min, "
        f"{coarse['mean_size']:.2f} to {fine['mean_size']:.2f} µm"
    )

if cases:
    last_bin_max = max(case["last_bin"] for case in cases)
    print(f"Maximum last-bin count across successful fitted cases: {last_bin_max:.2e}")

# Show representative fitted curves and mark the recommended 11 °C setpoint.
fig_operating, ax_operating = plt.subplots(figsize=(6.5, 4), layout="constrained")

for T in temperatures[::5]:
    group = [case for case in cases if case["temperature"] == T]
    if not group:
        continue
    ax_operating.plot(
        [case["mean_size"] for case in group],
        [case["productivity"] for case in group],
        marker="o",
        label=f"{T:g} °C",
    )

recommended = next(
    (case for case in cases if case["temperature"] == 11.0 and case["c0"] == 15.0),
    None,
)
if recommended is not None:
    ax_operating.scatter(
        recommended["mean_size"],
        recommended["productivity"],
        marker="*",
        s=100,
        color="black",
        label=f"Recommended: {recommended['temperature']:g} °C, {recommended['c0']:g} g/kg",
    )

ax_operating.set(
    xlabel="Number-weighted mean crystal size (µm)",
    ylabel="Productivity (g/min)",
    title="Operating cases at 95% recovery (fitted growth)",
)
ax_operating.legend()

# Figure 1
blue = "#0072B2"
orange = "#D55E00"
green = "#008060"

with plt.rc_context({
    "font.family": "sans-serif",
    "font.size": 9,
    "axes.labelsize": 9,
    "axes.titlesize": 10,
    "axes.titleweight": "medium",
    "axes.linewidth": 0.7,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "legend.fontsize": 8,
    "legend.frameon": False,
    "lines.linewidth": 1.6,
    "pdf.fonttype": 42,
}):
    fig, axes = plt.subplots(
        2, 2, figsize=(6.85, 4.65), layout="constrained"
    )
    ax_a, ax_b, ax_c, ax_d = axes.flat

    # (a) Growth rates near saturation
    S_zoom = np.linspace(1.0, 1.4, 250)
    near_saturation = (S_measured >= 1.0) & (S_measured <= 1.4)

    ax_a.plot(
        S_zoom, growth_rate(S_zoom, k1, k2),
        color=blue, label="Fitted law",
    )
    ax_a.plot(
        S_zoom, growth_interpolator(S_zoom),
        color=orange, linestyle="--", label="Interpolation",
    )
    ax_a.scatter(
        S_measured[near_saturation], G_measured[near_saturation],
        s=18, facecolors="white", edgecolors="black",
        linewidths=0.8, zorder=4, label="Measured",
    )
    ax_a.set_title("(a) Growth near saturation", loc="left")
    ax_a.set(
        xlabel="Supersaturation, S",
        ylabel="Growth rate (µm s⁻¹)",
        xlim=(0.99, 1.41),
        ylim=(-0.15, 8),
    )
    ax_a.set_xticks([1.0, 1.1, 1.2, 1.3, 1.4])
    ax_a.legend(loc="upper left")

    # (b) Reference concentration over the first 60 s
    ax_b.plot(
        solution.t, concentration_over_time,
        color="#56B4E9", linewidth=2.8, zorder=2, label="Size bins",
    )
    ax_b.plot(
        moment_solution.t, moment_concentration,
        color="#222222", linewidth=1.2, linestyle=(0, (4, 3)),
        zorder=3, label="Method of moments",
    )
    ax_b.axhline(
        c_star, color="#777777", linewidth=1.0, linestyle=":",
        zorder=1, label="Equilibrium",
    )
    ax_b.set_title("(b) Reference concentration", loc="left")
    ax_b.set(
        xlabel="Time (s)",
        ylabel="Dissolved Optimus (g kg⁻¹)",
        xlim=(0, 60),
        ylim=(5.6, 8.1),
    )
    ax_b.set_xticks([0, 15, 30, 45, 60])
    ax_b.legend(loc="upper right")

    # (c) Initial, intermediate and final crystal-size distributions
    mid = np.argmin(np.abs(solution.t - 5.0))
    profiles = (
        (seed_counts, "Start", blue),
        (solution.y[:, mid], f"{solution.t[mid]:.1f} s", orange),
        (final_counts, "24 h", green),
    )

    for counts, label, colour in profiles:
        ax_c.stairs(
            counts / 1000, bin_edges, baseline=None,
            color=colour, label=label,
        )

    ax_c.set_title("(c) Reference crystal sizes", loc="left")
    ax_c.set(
        xlabel="Crystal size (µm)",
        ylabel="Crystals per bin (×10³)",
        xlim=(60, 200),
        ylim=(0, 48),
    )
    ax_c.legend(loc="upper right")

    # (d) Productivity at 95% recovery using the fitted growth law
    sweep_styles = (
        (0,  "#1f77b4", "o"),
        (5,  "#ff7f0e", "s"),
        (10, "#2ca02c", "^"),
        (15, "#d62728", "D"),
        (20, "#9467bd", "v"),
    )

    for sweep_temperature, colour, marker in sweep_styles:
        group = [
            case for case in cases
            if case["temperature"] == sweep_temperature
        ]
        ax_d.plot(
            [case["mean_size"] for case in group],
            [case["productivity"] for case in group],
            color=colour, marker=marker, markersize=2.5,
            label=f"{sweep_temperature} °C",
        )

    if recommended is not None:
        ax_d.scatter(
            recommended["mean_size"],
            recommended["productivity"],
            marker="*", s=75, color="black", zorder=5,
            label="11 °C, 15 g kg⁻¹",
        )

    ax_d.set_title("(d) Operating conditions", loc="left")
    ax_d.set(
        xlabel="Number-weighted mean size (µm)",
        ylabel="Productivity (g min⁻¹)",
        xlim=(95, 225),
        ylim=(0, 88),
    )
    ax_d.legend(loc="upper left", ncol=2, columnspacing=0.9)

    for ax in axes.flat:
        ax.tick_params(direction="out", length=3, width=0.7)

    fig.savefig("Optimus_Figure_1.pdf")
    fig.savefig("Optimus_Figure_1.png", dpi=400)


plt.show()