{
 "cells": [
  {
   "cell_type": "code",
   "execution_count": null,
   "id": "6ddd1f20",
   "metadata": {},
   "outputs": [],
   "source": [
    "import numpy as np\n",
    "import matplotlib.pyplot as plt\n",
    "import seaborn as sns\n",
    "from sklearn import datasets\n",
    "from sklearn.model_selection import train_test_split\n",
    "from sklearn.svm import SVC\n",
    "from sklearn.metrics import confusion_matrix\n",
    "\n",
    "# 1. Chargement d'un jeu de données de test (2 classes)\n",
    "X, y = datasets.make_classification(n_samples=100, n_features=2, \n",
    "                                    n_informative=2, n_redundant=0, \n",
    "                                    n_classes=2, random_state=42)\n",
    "\n",
    "# Division des données en Train et Test\n",
    "X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)\n",
    "\n",
    "# 2. Entraînement avec un noyau RBF\n",
    "model_rbf = SVC(kernel='rbf', C=1.0, gamma='scale')\n",
    "model_rbf.fit(X_train, y_train)\n",
    "\n",
    "# Calcul des prédictions\n",
    "y_pred = model_rbf.predict(X_test)\n",
    "\n",
    "# 3. Dessin de la matrice de confusion visuelle\n",
    "cm = confusion_matrix(y_test, y_pred)\n",
    "\n",
    "plt.figure(figsize=(6, 5))\n",
    "sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', \n",
    "            xticklabels=['Classe 0', 'Classe 1'], \n",
    "            yticklabels=['Classe 0', 'Classe 1'])\n",
    "\n",
    "plt.title('Matrice de Confusion Visuelle')\n",
    "plt.ylabel('Vraie classe')\n",
    "plt.xlabel('Classe prédite')\n",
    "plt.show()"
   ]
  }
 ],
 "metadata": {
  "kernelspec": {
   "display_name": "Python 3",
   "language": "python",
   "name": "python3"
  },
  "language_info": {
   "name": "python",
   "version": "3.14.4"
  }
 },
 "nbformat": 4,
 "nbformat_minor": 5
}
