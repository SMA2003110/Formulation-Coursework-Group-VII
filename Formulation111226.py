import numpy as np

data = np.loadtxt(
    "SoF-Coursework-26-27-KineticData.csv",
    delimiter=",",
    skiprows=1
)

print(data[:5])

import matplotlib.pyplot as plt

S = data[:, 0]
G = data[:, 1]

plt.scatter(S, G)
plt.xlabel("Supersaturation, S")
plt.ylabel("Growth rate, G (µm/s)")
plt.show()