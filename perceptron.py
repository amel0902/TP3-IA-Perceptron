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

# Vectorisation des motifs
x_A = A.flatten()
x_C = C.flatten()

# Ensemble des entrées
X = np.array([x_A, x_C])

# Sorties attendues
Y = np.array([
    [1, 0],  # Classe A
    [0, 1]   # Classe C
])

# Paramètres du réseau
nb_entrees = 25
nb_sorties = 2
theta = 1
mu = 0.1

# Initialisation aléatoire des poids
W = np.random.uniform(-0.5, 0.5, (nb_sorties, nb_entrees))

#Vérification
print("Entrées :", X.shape)
print("Sorties cibles :", Y.shape)
print("Poids :", W.shape)
print(W)

# Calcul de la somme pondérée
def propagation(x, W):
    return np.dot(W, x)

# Test de la propagation
s_A = propagation(x_A, W)
s_C = propagation(x_C, W)

print("Sommes pondérées pour A :", s_A)
print("Sommes pondérées pour C :", s_C)

# Fonction d'activation de Heaviside
def heaviside(s, theta):
    return np.where(s >= theta, 1, 0)

# Calcul des sorties
y_A = heaviside(s_A, theta)
y_C = heaviside(s_C, theta)

# Vérification des sorties
print("Sortie obtenue pour A :", y_A)
print("Sortie attendue pour A :", Y[0])

print("Sortie obtenue pour C :", y_C)
print("Sortie attendue pour C :", Y[1])