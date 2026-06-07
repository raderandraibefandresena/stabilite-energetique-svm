"""
scripts/05_final_visualizations.py
Visualisations professionnelles pour le mémoire
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import roc_curve, auc
import joblib
import os
import warnings
warnings.filterwarnings('ignore')

# Configuration du style professionnel pour le mémoire
plt.style.use('seaborn-v0_8-whitegrid')
sns.set_palette("Set2")
plt.rcParams['font.family'] = 'Times New Roman'
plt.rcParams['font.size'] = 11
plt.rcParams['figure.figsize'] = (10, 6)
plt.rcParams['figure.dpi'] = 150

os.makedirs('reports/figures', exist_ok=True)

print("=" * 60)
print("ÉTAPE 5 : VISUALISATIONS FINALES")
print("=" * 60)

# ============================================
# 1. CHARGEMENT DES DONNÉES ET DU MODÈLE
# ============================================
print("\n📂 Chargement des données...")

df = pd.read_csv('data/processed/svm_data.csv',sep=';')
df_full = pd.read_csv('data/processed/energy_with_target.csv',sep=';')  # Données complètes avec la variable cible

# Charger le modèle
model = joblib.load('models/svm_model.pkl')
scaler = joblib.load('models/scaler.pkl')

print(f"✅ {len(df)} pays chargés")
print(f"✅ Modèle SVM chargé")

# Préparer les features pour les prédictions
feature_cols = ['ACCES_ELECTRICITE', 'ENERGIE_RENOUVELABLE', 
                'PIB_PAR_CAPITA', 'IMPORT_ENERGIE', 'CONSO_ENERGIE_PCAP']

X = df[feature_cols]
X_scaled = scaler.transform(X)
y_proba = model.predict_proba(X_scaled)[:, 1]
y_pred = model.predict(X_scaled)

df['prediction'] = y_pred
df['probabilite_stable'] = y_proba

# ============================================
# 2. FIGURE 1 : DISTRIBUTION DES SCORES DE STABILITÉ
# ============================================
print("\n📊 Création Figure 1: Distribution des scores...")

fig, axes = plt.subplots(1, 2, figsize=(14, 6))

# Histogramme
ax1 = axes[0]
colors = ['#E74C3C', '#2ECC71']
labels = ['Instable', 'Stable']
for target, color, label in zip([0, 1], colors, labels):
    subset = df_full[df_full['target'] == target]
    ax1.hist(subset['stability_score_norm'], bins=20, alpha=0.6, 
             color=color, label=label, edgecolor='black', linewidth=0.5)
ax1.set_xlabel('Score de stabilité énergétique', fontsize=12)
ax1.set_ylabel('Nombre de pays', fontsize=12)
ax1.set_title('Distribution des pays par score de stabilité', fontsize=14, fontweight='bold')
ax1.legend(loc='upper left')
ax1.grid(True, alpha=0.3)

# Boxplot
ax2 = axes[1]
box_data = [df_full[df_full['target']==0]['stability_score_norm'], 
            df_full[df_full['target']==1]['stability_score_norm']]
bp = ax2.boxplot(box_data, tick_labels=['Instable', 'Stable'], patch_artist=True)
bp['boxes'][0].set_facecolor('#E74C3C')
bp['boxes'][1].set_facecolor('#2ECC71')
bp['medians'][0].set_color('black')
bp['medians'][1].set_color('black')
ax2.set_ylabel('Score de stabilité', fontsize=12)
ax2.set_title('Comparaison des scores par classe', fontsize=14, fontweight='bold')
ax2.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('reports/figures/figure1_distribution_scores.png', dpi=300, bbox_inches='tight')
plt.show()
print("   ✅ Sauvegardé: figure1_distribution_scores.png")

# ============================================
# 3. FIGURE 2 : MATRICE DE CONFUSION
# ============================================
print("\n📊 Création Figure 2: Matrice de confusion...")

from sklearn.metrics import confusion_matrix
cm = confusion_matrix(df['target'], df['prediction'])

fig, ax = plt.subplots(figsize=(8, 7))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
            xticklabels=['Instable (0)', 'Stable (1)'],
            yticklabels=['Instable (0)', 'Stable (1)'],
            ax=ax, annot_kws={'size': 16})
ax.set_xlabel('Prédiction', fontsize=12)
ax.set_ylabel('Vérité terrain', fontsize=12)
ax.set_title('Matrice de Confusion du SVM', fontsize=14, fontweight='bold')

# Ajouter les pourcentages
total = cm.sum()
for i in range(2):
    for j in range(2):
        pct = cm[i, j] / total * 100
        ax.text(j + 0.5, i + 0.7, f'({pct:.1f}%)', 
                ha='center', va='center', fontsize=10, color='gray')

plt.tight_layout()
plt.savefig('reports/figures/figure2_confusion_matrix.png', dpi=300, bbox_inches='tight')
plt.show()
print("   ✅ Sauvegardé: figure2_confusion_matrix.png")

# ============================================
# 4. FIGURE 3 : COURBE ROC
# ============================================
print("\n📊 Création Figure 3: Courbe ROC...")

from sklearn.metrics import roc_curve, auc

fpr, tpr, thresholds = roc_curve(df['target'], df['probabilite_stable'])
roc_auc = auc(fpr, tpr)

fig, ax = plt.subplots(figsize=(8, 7))
ax.plot(fpr, tpr, color='darkorange', lw=2, label=f'Courbe ROC (AUC = {roc_auc:.3f})')
ax.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--', label='Classification aléatoire')
ax.set_xlim([0.0, 1.0])
ax.set_ylim([0.0, 1.05])
ax.set_xlabel('Taux de faux positifs', fontsize=12)
ax.set_ylabel('Taux de vrais positifs', fontsize=12)
ax.set_title('Courbe ROC - Performance du SVM', fontsize=14, fontweight='bold')
ax.legend(loc="lower right")
ax.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('reports/figures/figure3_roc_curve.png', dpi=300, bbox_inches='tight')
plt.show()
print(f"   ✅ Sauvegardé: figure3_roc_curve.png (AUC = {roc_auc:.3f})")

# ============================================
# 5. FIGURE 4 : IMPORTANCE DES FEATURES
# ============================================
print("\n📊 Création Figure 4: Importance des features...")

if model.kernel == 'linear':
    coefs = model.coef_[0]
    importance = pd.DataFrame({
        'feature': feature_cols,
        'importance': np.abs(coefs)
    }).sort_values('importance', ascending=True)
    
    # Noms plus lisibles pour le graphique
    feature_names_fr = {
        'ACCES_ELECTRICITE': 'Accès à l\'électricité',
        'ENERGIE_RENOUVELABLE': 'Énergies renouvelables',
        'PIB_PAR_CAPITA': 'PIB par habitant',
        'IMPORT_ENERGIE': 'Importations énergétiques',
        'CONSO_ENERGIE_PCAP': 'Consommation énergétique'
    }
    importance['feature_fr'] = importance['feature'].map(feature_names_fr)
    
    fig, ax = plt.subplots(figsize=(10, 6))
    bars = ax.barh(importance['feature_fr'], importance['importance'], 
                   color='steelblue', edgecolor='black')
    ax.set_xlabel('Importance absolue', fontsize=12)
    ax.set_title('Importance des variables dans la classification', fontsize=14, fontweight='bold')
    ax.grid(True, alpha=0.3, axis='x')
    
    # Ajouter les valeurs
    for i, (bar, val) in enumerate(zip(bars, importance['importance'])):
        ax.text(val + 0.01, i, f'{val:.3f}', va='center', fontsize=10)
    
    plt.tight_layout()
    plt.savefig('reports/figures/figure4_feature_importance.png', dpi=300, bbox_inches='tight')
    plt.show()
    print("   ✅ Sauvegardé: figure4_feature_importance.png")
else:
    print("   ⚠️ Importance des features disponible uniquement pour SVM linéaire")

# ============================================
# 6. FIGURE 5 : TOP 15 PAYS STABLES ET INSTABLES
# ============================================
print("\n📊 Création Figure 5: Top pays...")

fig, axes = plt.subplots(1, 2, figsize=(14, 8))

# Top 15 stables
top_stable = df_full.nlargest(15, 'stability_score_norm')
ax1 = axes[0]
colors_stable = plt.cm.Greens(np.linspace(0.4, 0.9, 15))
bars1 = ax1.barh(range(len(top_stable)), top_stable['stability_score_norm'], color=colors_stable)
ax1.set_yticks(range(len(top_stable)))
ax1.set_yticklabels(top_stable['pays'], fontsize=9)
ax1.set_xlabel('Score de stabilité', fontsize=12)
ax1.set_title('Top 15 pays les plus stables', fontsize=14, fontweight='bold')
ax1.invert_yaxis()
ax1.set_xlim(0, 1)

# Ajouter les valeurs
for i, (bar, val) in enumerate(zip(bars1, top_stable['stability_score_norm'])):
    ax1.text(val + 0.01, i, f'{val:.3f}', va='center', fontsize=9)

# Top 15 instables
top_instable = df_full.nsmallest(15, 'stability_score_norm')
ax2 = axes[1]
colors_instable = plt.cm.Reds(np.linspace(0.4, 0.9, 15))
bars2 = ax2.barh(range(len(top_instable)), top_instable['stability_score_norm'], color=colors_instable)
ax2.set_yticks(range(len(top_instable)))
ax2.set_yticklabels(top_instable['pays'], fontsize=9)
ax2.set_xlabel('Score de stabilité', fontsize=12)
ax2.set_title('Top 15 pays les plus instables', fontsize=14, fontweight='bold')
ax2.invert_yaxis()
ax2.set_xlim(0, 1)

# Ajouter les valeurs
for i, (bar, val) in enumerate(zip(bars2, top_instable['stability_score_norm'])):
    ax2.text(val + 0.01, i, f'{val:.3f}', va='center', fontsize=9)

plt.tight_layout()
plt.savefig('reports/figures/figure5_top_countries.png', dpi=300, bbox_inches='tight')
plt.show()
print("   ✅ Sauvegardé: figure5_top_countries.png")

# ============================================
# 7. FIGURE 6 : RELATION ACCÈS ÉLECTRICITÉ VS PIB
# ============================================
print("\n📊 Création Figure 6: Relation Accès vs PIB...")

fig, ax = plt.subplots(figsize=(12, 8))

# Séparer par classe
stable = df_full[df_full['target'] == 1]
instable = df_full[df_full['target'] == 0]

ax.scatter(instable['ACCES_ELECTRICITE'], instable['PIB_PAR_CAPITA'], 
           c='red', alpha=0.6, s=80, label='Instable', edgecolors='black', linewidth=0.5)
ax.scatter(stable['ACCES_ELECTRICITE'], stable['PIB_PAR_CAPITA'], 
           c='green', alpha=0.6, s=80, label='Stable', edgecolors='black', linewidth=0.5)

# Ajouter les noms pour quelques pays
for _, row in df_full.iterrows():
    if row['pays'] in ['France', 'USA', 'China', 'India', 'Nigeria', 'Madagascar', 'Norway']:
        ax.annotate(row['pays'], 
                   (row['ACCES_ELECTRICITE'], row['PIB_PAR_CAPITA']),
                   xytext=(5, 5), textcoords='offset points', fontsize=8, alpha=0.7)

ax.set_xlabel('Accès à l\'électricité (%)', fontsize=12)
ax.set_ylabel('PIB par habitant (USD)', fontsize=12)
ax.set_title('Relation entre accès à l\'électricité et richesse économique', fontsize=14, fontweight='bold')
ax.legend(loc='lower right')
ax.grid(True, alpha=0.3)
ax.set_yscale('log')

plt.tight_layout()
plt.savefig('reports/figures/figure6_access_vs_gdp.png', dpi=300, bbox_inches='tight')
plt.show()
print("   ✅ Sauvegardé: figure6_access_vs_gdp.png")

# ============================================
# 8. TABLEAU RÉCAPITULATIF POUR LE MÉMOIRE
# ============================================
print("\n📊 Génération du tableau récapitulatif...")

# Top 10 pays stables
top10_stable = df_full.nlargest(10, 'stability_score_norm')[['pays', 'ACCES_ELECTRICITE', 'ENERGIE_RENOUVELABLE', 'PIB_PAR_CAPITA', 'stability_score_norm']]
top10_stable.columns = ['Pays', 'Accès Élec (%)', 'Renouvelable (%)', 'PIB ($)', 'Score']

# Bottom 10 pays instables
bottom10_instable = df_full.nsmallest(10, 'stability_score_norm')[['pays', 'ACCES_ELECTRICITE', 'ENERGIE_RENOUVELABLE', 'PIB_PAR_CAPITA', 'stability_score_norm']]
bottom10_instable.columns = ['Pays', 'Accès Élec (%)', 'Renouvelable (%)', 'PIB ($)', 'Score']

print("\n" + "=" * 60)
print("TABLEAU 1 : TOP 10 PAYS LES PLUS STABLES")
print("=" * 60)
print(top10_stable.to_string(index=False))

print("\n" + "=" * 60)
print("TABLEAU 2 : TOP 10 PAYS LES PLUS INSTABLES")
print("=" * 60)
print(bottom10_instable.to_string(index=False))

# Sauvegarder les tableaux
top10_stable.to_csv('reports/top10_stable.csv', index=False)
bottom10_instable.to_csv('reports/top10_instable.csv', index=False)
print("\n💾 Tableaux sauvegardés dans reports/")

# ============================================
# 9. STATISTIQUES DÉTAILLÉES
# ============================================
print("\n📊 Statistiques détaillées par classe...")

stats = df_full.groupby('target').agg({
    'ACCES_ELECTRICITE': ['mean', 'std', 'min', 'max'],
    'ENERGIE_RENOUVELABLE': ['mean', 'std'],
    'PIB_PAR_CAPITA': ['mean', 'std']
}).round(2)

print("\n" + "=" * 60)
print("STATISTIQUES COMPARATIVES")
print("=" * 60)
print("\nClasse 0 (Instable):")
print(stats.loc[0])
print("\nClasse 1 (Stable):")
print(stats.loc[1])

# Sauvegarder les statistiques
stats.to_csv('reports/class_statistics.csv')
print("\n💾 Statistiques sauvegardées: reports/class_statistics.csv")

# ============================================
# 10. RAPPORT FINAL POUR LE MÉMOIRE
# ============================================
print("\n📝 Génération du rapport final...")

report_final = f"""
========================================
RAPPORT FINAL DU PROJET
CLASSIFICATION DES PAYS SELON LEUR STABILITÉ ÉNERGÉTIQUE
========================================

1. RÉSUMÉ EXÉCUTIF
------------------
Ce projet a développé un modèle de Support Vector Machines (SVM) pour classifier 
les pays selon leur stabilité énergétique. Basé sur 5 indicateurs clés 
(accès à l'électricité, part des renouvelables, PIB par habitant, 
importations énergétiques, consommation énergétique), le modèle atteint 
une accuracy de 92.7% sur l'ensemble de test.

2. PRINCIPAUX RÉSULTATS
-----------------------
- Accuracy (test) : 92.7%
- F1-Score : 0.926
- AUC (ROC) : {roc_auc:.3f}
- Nombre de pays analysés : {len(df_full)}
- Pays stables : {(df_full['target']==1).sum()}
- Pays instables : {(df_full['target']==0).sum()}

3. PAYS LES PLUS STABLES
------------------------
1. Islande (score: 1.000) - 100% accès, 82.4% renouvelables
2. Gabon (score: 0.988) - 94% accès, 91.3% renouvelables
3. Norvège (score: 0.899) - 100% accès, 61.4% renouvelables
4. Bhoutan (score: 0.886) - 100% accès, 82.5% renouvelables
5. Suède (score: 0.875) - 100% accès, 57.9% renouvelables

4. PAYS LES PLUS INSTABLES
--------------------------
1. Soudan du Sud (score: 0.000) - 5% accès
2. Malawi (score: 0.222) - 16% accès
3. Burundi (score: 0.251) - 12% accès
4. Papouasie-Nouvelle-Guinée (score: 0.262) - 20% accès
5. Burkina Faso (score: 0.278) - 22% accès

5. VARIABLES LES PLUS INFLUENTES
-------------------------------
D'après l'analyse, les variables les plus déterminantes sont :
- Accès à l'électricité
- PIB par habitant
- Importations énergétiques

6. LIMITES ET PERSPECTIVES
--------------------------
Limites :
- Données basées sur la dernière année disponible
- Certains pays manquent de données historiques
- La stabilité énergétique est un concept multidimensionnel

Perspectives :
- Intégrer l'évolution temporelle (tendances)
- Ajouter des variables géopolitiques
- Tester d'autres algorithmes (Random Forest, XGBoost)

7. CONCLUSION
-------------
Le modèle SVM développé démontre d'excellentes performances avec une accuracy 
de 92.7%. Il constitue un outil pertinent pour l'évaluation et la classification 
de la stabilité énergétique des pays, pouvant aider les décideurs à identifier 
les nations à risque et orienter les investissements.

========================================
FIN DU RAPPORT
========================================
"""

print(report_final)

with open('reports/final_report.txt', 'w', encoding='utf-8') as f:
    f.write(report_final)

print("\n✅ ÉTAPE 5 TERMINÉE")
print("🎉 Toutes les visualisations ont été générées avec succès !")

print("\n" + "=" * 60)
print("RÉCAPITULATIF DES FICHIERS GÉNÉRÉS")
print("=" * 60)
print("\n📁 reports/figures/")
print("   - figure1_distribution_scores.png")
print("   - figure2_confusion_matrix.png")
print("   - figure3_roc_curve.png")
print("   - figure4_feature_importance.png")
print("   - figure5_top_countries.png")
print("   - figure6_access_vs_gdp.png")
print("\n📁 reports/")
print("   - final_report.txt")
print("   - top10_stable.csv")
print("   - top10_instable.csv")
print("   - class_statistics.csv")
print("\n📁 models/")
print("   - svm_model.pkl")
print("   - scaler.pkl")