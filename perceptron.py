import numpy as np
import matplotlib.pyplot as plt

# Motif de la lettre A
A = np.array([
    [0, 0, 0, 0, 0],
    [0, 0, 1, 0, 0],
    [0, 1, 0, 1, 0],
    [0, 1, 1, 1, 0],
    [0, 1, 0, 1, 0]
])

# Motif de la lettre C
C = np.array([
    [0, 0, 0, 0, 0],
    [0, 1, 1, 1, 0],
    [0, 1, 0, 0, 0],
    [0, 1, 0, 0, 0],
    [0, 1, 1, 1, 0]
])

# Affichage des motifs
fig, axes = plt.subplots(1, 2)

axes[0].imshow(A, cmap="binary")
axes[0].set_title("Lettre A")

axes[1].imshow(C, cmap="binary")
axes[1].set_title("Lettre C")

plt.show()