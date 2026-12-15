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

# Calcul de l'erreur
def calcul_erreur(d, y):
    return d - y

# Test du calcul de l'erreur
e_A = calcul_erreur(Y[0], y_A)
e_C = calcul_erreur(Y[1], y_C)

print("Erreur pour A :", e_A)
print("Erreur pour C :", e_C)

# Mise à jour des poids
def mise_a_jour_poids(W, x, e, mu):
    for j in range(nb_sorties):
        for i in range(nb_entrees):
            W[j, i] = W[j, i] + mu * e[j] * x[i]
    return W

# Apprentissage du perceptron
nb_epochs = 100
historique_erreurs = []

for epoch in range(nb_epochs):
    erreur_totale = 0

    for i in range(len(X)):
        x = X[i]
        d = Y[i]

        # Propagation
        s = propagation(x, W)

        # Activation
        y = heaviside(s, theta)

        # Calcul de l'erreur
        e = calcul_erreur(d, y)

        # Correction des poids
        W = mise_a_jour_poids(W, x, e, mu)

        # Accumulation des erreurs
        erreur_totale += np.sum(np.abs(e))

    historique_erreurs.append(erreur_totale)

    print("Epoch :", epoch + 1,
          "| Erreur totale :", erreur_totale)

    if erreur_totale == 0:
        print("Apprentissage terminé")
        break

# Test après apprentissage
print("\nRésultats après apprentissage :")

for i in range(len(X)):
    s = propagation(X[i], W)
    y = heaviside(s, theta)

    print("Lettre :", "A" if i == 0 else "C")
    print("Sortie obtenue :", y)
    print("Sortie attendue :", Y[i])