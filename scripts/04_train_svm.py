"""
scripts/04_train_svm.py
Entraînement du modèle SVM
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, GridSearchCV, cross_val_score
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix, classification_report
import joblib
import os
import warnings
warnings.filterwarnings('ignore')

os.makedirs('models', exist_ok=True)
os.makedirs('reports/figures', exist_ok=True)

print("=" * 60)
print("ÉTAPE 4 : ENTRAÎNEMENT DU SVM")
print("=" * 60)

# ============================================
# 1. CHARGEMENT
# ============================================
df = pd.read_csv('data/processed/svm_data.csv',sep=';')
print(f"📂 Données chargées: {len(df)} pays")

# Features et cible
feature_cols = ['ACCES_ELECTRICITE', 'ENERGIE_RENOUVELABLE', 
                'PIB_PAR_CAPITA', 'IMPORT_ENERGIE', 'CONSO_ENERGIE_PCAP']

X = df[feature_cols]
y = df['target']

print(f"\n📊 Features: {feature_cols}")
print(f"📊 Distribution:")
print(f"   Stable (1): {(y==1).sum()} pays")
print(f"   Instable (0): {(y==0).sum()} pays")

# ============================================
# 2. DIVISION TRAIN/TEST
# ============================================
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42, stratify=y
)

print(f"\n📊 Division:")
print(f"   Train: {len(X_train)} pays")
print(f"   Test: {len(X_test)} pays")

# ============================================
# 3. NORMALISATION
# ============================================
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)
print("✅ Normalisation appliquée")

# ============================================
# 4. RECHERCHE DES MEILLEURS PARAMÈTRES
# ============================================
print("\n🔍 Recherche des meilleurs hyperparamètres...")

param_grid = {
    'C': [0.1, 1, 10, 100],
    'gamma': ['scale', 'auto', 0.1, 1],
    'kernel': ['rbf']
}

grid_search = GridSearchCV(
    SVC(random_state=42, probability=True),
    param_grid,
    cv=5,
    scoring='f1',
    n_jobs=-1
)

grid_search.fit(X_train_scaled, y_train)

print(f"\n✅ Meilleurs paramètres:")
print(f"   C = {grid_search.best_params_['C']}")
print(f"   gamma = {grid_search.best_params_['gamma']}")
print(f"   Score F1 (CV) = {grid_search.best_score_:.3f}")

best_svm = grid_search.best_estimator_

# ============================================
# 5. ÉVALUATION
# ============================================
y_pred_train = best_svm.predict(X_train_scaled)
y_pred_test = best_svm.predict(X_test_scaled)

train_acc = accuracy_score(y_train, y_pred_train)
test_acc = accuracy_score(y_test, y_pred_test)
test_f1 = f1_score(y_test, y_pred_test)

print("\n" + "=" * 60)
print("PERFORMANCES DU MODÈLE")
print("=" * 60)
print(f"Accuracy (train): {train_acc:.3f} ({train_acc*100:.1f}%)")
print(f"Accuracy (test):  {test_acc:.3f} ({test_acc*100:.1f}%)")
print(f"F1-Score (test):  {test_f1:.3f}")

print("\nRAPPORT DE CLASSIFICATION:")
print(classification_report(y_test, y_pred_test, target_names=['Instable', 'Stable']))

# ============================================
# 6. MATRICE DE CONFUSION
# ============================================
cm = confusion_matrix(y_test, y_pred_test)

plt.figure(figsize=(8, 6))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=['Instable', 'Stable'],
            yticklabels=['Instable', 'Stable'])
plt.title('Matrice de Confusion - SVM Stabilité Énergétique', fontsize=14)
plt.ylabel('Vérité terrain', fontsize=12)
plt.xlabel('Prédiction', fontsize=12)
plt.tight_layout()
plt.savefig('reports/figures/confusion_matrix.png', dpi=300)
plt.show()

# ============================================
# 7. VALIDATION CROISÉE
# ============================================
cv_scores = cross_val_score(best_svm, X_train_scaled, y_train, cv=5, scoring='f1')
print(f"\n📊 Validation croisée 5-folds:")
print(f"   Scores: {cv_scores}")
print(f"   Moyenne: {cv_scores.mean():.3f} (+/- {cv_scores.std()*2:.3f})")

# ============================================
# 8. PRÉDICTIONS DÉTAILLÉES
# ============================================
# Obtenir les probabilités
y_proba = best_svm.predict_proba(X_test_scaled)[:, 1]

# Créer le dataframe des résultats
results = X_test.copy()
results['pays'] = df.loc[X_test.index, 'pays'].values
results['true_target'] = y_test.values
results['predicted'] = y_pred_test
results['probability_stable'] = y_proba
results['correct'] = results['true_target'] == results['predicted']

print("\n📋 PRÉDICTIONS DÉTAILLÉES (20 premiers):")
print(results[['pays', 'true_target', 'predicted', 'probability_stable', 'correct']].head(20).to_string(index=False))

# ============================================
# 9. PAYS MAL CLASSÉS
# ============================================
misclassified = results[~results['correct']]
print(f"\n⚠️ PAYS MAL CLASSÉS ({len(misclassified)}):")
if len(misclassified) > 0:
    print(misclassified[['pays', 'true_target', 'predicted', 'probability_stable']].to_string(index=False))
else:
    print("   Aucun pays mal classé !")

# ============================================
# 10. SAUVEGARDE DU MODÈLE
# ============================================
joblib.dump(best_svm, 'models/svm_model.pkl')
joblib.dump(scaler, 'models/scaler.pkl')
print(f"\n💾 Modèle sauvegardé: models/svm_model.pkl")
print(f"💾 Scaler sauvegardé: models/scaler.pkl")

# ============================================
# 11. RAPPORT
# ============================================
report = f"""
========================================
RAPPORT SVM - STABILITÉ ÉNERGÉTIQUE
========================================

PARAMÈTRES DU MODÈLE
--------------------
- Algorithme: Support Vector Machine (SVM)
- Kernel: {best_svm.kernel}
- C (régularisation): {best_svm.C}
- Gamma: {best_svm.gamma}

PERFORMANCES
------------
- Accuracy (entraînement): {train_acc:.3f} ({train_acc*100:.1f}%)
- Accuracy (test): {test_acc:.3f} ({test_acc*100:.1f}%)
- F1-Score (test): {test_f1:.3f}
- Validation croisée (5 folds): {cv_scores.mean():.3f} (±{cv_scores.std()*2:.3f})

FEATURES UTILISÉES
------------------
1. ACCES_ELECTRICITE : Accès à l'électricité (%)
2. ENERGIE_RENOUVELABLE : Part des énergies renouvelables (%)
3. PIB_PAR_CAPITA : PIB par habitant (USD)
4. IMPORT_ENERGIE : Dépendance aux importations (%)
5. CONSO_ENERGIE_PCAP : Consommation énergétique par habitant

MATRICE DE CONFUSION
--------------------
                 Prédit
              Instable  Stable
Vérité Instable    {cm[0,0]}       {cm[0,1]}
Vérité Stable      {cm[1,0]}       {cm[1,1]}

INTERPRÉTATION
--------------
Le modèle SVM atteint une accuracy de {test_acc*100:.1f}% sur le test set.
La matrice de confusion montre que le modèle classifie correctement 
les pays stables et instables.

LIMITES
-------
- Données basées sur la dernière année disponible uniquement
- Certains pays manquent de données historiques
- La stabilité énergétique est un concept multidimensionnel

PERSPECTIVES
------------
- Intégrer les tendances temporelles
- Ajouter des données géopolitiques
- Tester d'autres algorithmes (Random Forest, XGBoost)
"""

print(report)

with open('reports/svm_report.txt', 'w', encoding='utf-8') as f:
    f.write(report)

print("\n✅ ÉTAPE 4 TERMINÉE")
print("🎉 Modèle SVM entraîné avec succès !")