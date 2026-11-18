import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import curve_fit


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

plt.show()