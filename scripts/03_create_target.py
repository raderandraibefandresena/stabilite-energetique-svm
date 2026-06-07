"""
scripts/03_create_target.py
Création de la variable cible (Stable / Instable)
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os

os.makedirs('reports/figures', exist_ok=True)

print("=" * 60)
print("ÉTAPE 3 : CRÉATION DE LA VARIABLE CIBLE")
print("=" * 60)

# ============================================
# 1. CHARGEMENT DES DONNÉES NETTOYÉES
# ============================================

df = pd.read_csv('data/processed/energy_last_year_clean_final.csv', sep=';')
print(f"📂 Données chargées: {len(df)} pays")
print(f"📋 Colonnes: {list(df.columns)}")

# ============================================
# 2. CRÉATION DES SCORES INDIVIDUELS (0 à 1)
# ============================================
print("\n📊 Création des scores...")

# Score d'accès à l'électricité (déjà entre 0-100)
df['score_acces'] = df['ACCES_ELECTRICITE'] / 100
print("   ✓ score_acces")

# Score des énergies renouvelables
df['score_renouvelable'] = df['ENERGIE_RENOUVELABLE'] / 100
print("   ✓ score_renouvelable")

# Score d'indépendance énergétique (moins d'import = mieux)
df['score_independance'] = 1 - (df['IMPORT_ENERGIE'] / 100)
df['score_independance'] = df['score_independance'].clip(0, 1)
print("   ✓ score_independance")

# Score économique (logarithme du PIB)
df['score_pib'] = np.log1p(df['PIB_PAR_CAPITA'])
df['score_pib'] = df['score_pib'] / df['score_pib'].max()
print("   ✓ score_pib")

# Score de consommation énergétique
df['score_conso'] = np.log1p(df['CONSO_ENERGIE_PCAP'])
df['score_conso'] = df['score_conso'] / df['score_conso'].max()
print("   ✓ score_conso")

# ============================================
# 3. SCORE COMPOSITE DE STABILITÉ
# ============================================
print("\n📊 Calcul du score composite de stabilité...")

# Pondérations (basées sur l'importance relative)
weights = {
    'score_acces': 0.35,        # L'accès est le plus important
    'score_renouvelable': 0.20, # Durabilité
    'score_independance': 0.20, # Sécurité d'approvisionnement
    'score_pib': 0.15,          # Capacité économique
    'score_conso': 0.10         # Développement
}

df['stability_score'] = 0
for col, weight in weights.items():
    df['stability_score'] += df[col] * weight
    print(f"   {col}: {weight:.0%}")

# Normalisation entre 0 et 1
min_score = df['stability_score'].min()
max_score = df['stability_score'].max()
df['stability_score_norm'] = (df['stability_score'] - min_score) / (max_score - min_score)

print(f"\n📊 Statistiques du score de stabilité:")
print(f"   Moyenne: {df['stability_score_norm'].mean():.3f}")
print(f"   Écart-type: {df['stability_score_norm'].std():.3f}")
print(f"   Min: {df['stability_score_norm'].min():.3f}")
print(f"   Max: {df['stability_score_norm'].max():.3f}")

# ============================================
# 4. CLASSIFICATION BINAIRE (Stable vs Instable)
# ============================================
print("\n📊 Création des classes binaires...")

# Utiliser la médiane comme seuil (ou percentile 50%)
threshold = df['stability_score_norm'].median()
print(f"   Seuil: {threshold:.3f} (médiane)")

df['target'] = (df['stability_score_norm'] > threshold).astype(int)
# 1 = Stable, 0 = Instable

# Distribution
n_stable = (df['target'] == 1).sum()
n_instable = (df['target'] == 0).sum()

print(f"\n📊 Distribution:")
print(f"   Stable (1): {n_stable} pays ({100*n_stable/len(df):.1f}%)")
print(f"   Instable (0): {n_instable} pays ({100*n_instable/len(df):.1f}%)")

# ============================================
# 5. EXEMPLES DE PAYS
# ============================================
print("\n" + "=" * 60)
print("EXEMPLES DE PAYS CLASSÉS")
print("=" * 60)

print("\n🏆 TOP 10 PAYS LES PLUS STABLES:")
top_stable = df.nlargest(10, 'stability_score_norm')
for _, row in top_stable.iterrows():
    print(f"   {row['pays']}: score={row['stability_score_norm']:.3f} | "
          f"Accès={row['ACCES_ELECTRICITE']:.0f}% | "
          f"Renouvelable={row['ENERGIE_RENOUVELABLE']:.1f}%")

print("\n⚠️ BOTTOM 10 PAYS LES PLUS INSTABLES:")
bottom_instable = df.nsmallest(10, 'stability_score_norm')
for _, row in bottom_instable.iterrows():
    print(f"   {row['pays']}: score={row['stability_score_norm']:.3f} | "
          f"Accès={row['ACCES_ELECTRICITE']:.0f}% | "
          f"Renouvelable={row['ENERGIE_RENOUVELABLE']:.1f}%")

# Cas spécifique Madagascar
print("\n🔍 CAS SPÉCIFIQUE - MADAGASCAR:")
madagascar = df[df['pays'] == 'Madagascar']
if len(madagascar) > 0:
    score = madagascar['stability_score_norm'].iloc[0]
    target = "STABLE" if madagascar['target'].iloc[0] == 1 else "INSTABLE"
    print(f"   Madagascar: score={score:.3f} → {target}")
    print(f"   Accès électricité: {madagascar['ACCES_ELECTRICITE'].iloc[0]}%")
    print(f"   Énergies renouvelables: {madagascar['ENERGIE_RENOUVELABLE'].iloc[0]}%")
    print(f"   PIB par capita: ${madagascar['PIB_PAR_CAPITA'].iloc[0]:,.0f}")

# ============================================
# 6. VISUALISATION DE LA DISTRIBUTION
# ============================================
plt.figure(figsize=(12, 5))

# Histogramme
plt.subplot(1, 2, 1)
colors = ['red', 'green']
for target, color in zip([0, 1], colors):
    subset = df[df['target'] == target]
    label = 'Stable' if target == 1 else 'Instable'
    plt.hist(subset['stability_score_norm'], bins=20, alpha=0.5, 
             color=color, label=label, edgecolor='black')
plt.xlabel('Score de stabilité énergétique')
plt.ylabel('Nombre de pays')
plt.title('Distribution des scores par classe')
plt.legend()

# Boxplot
plt.subplot(1, 2, 2)
box_data = [df[df['target']==0]['stability_score_norm'], 
            df[df['target']==1]['stability_score_norm']]
bp = plt.boxplot(box_data, labels=['Instable', 'Stable'], patch_artist=True)
bp['boxes'][0].set_facecolor('red')
bp['boxes'][1].set_facecolor('green')
plt.ylabel('Score de stabilité')
plt.title('Comparaison des scores par classe')

plt.tight_layout()
plt.savefig('reports/figures/stability_distribution.png', dpi=300)
plt.show()

# ============================================
# 7. SAUVEGARDE
# ============================================
output_file = 'data/processed/energy_with_target.csv'
df.to_csv(output_file, index=False)
print(f"\n💾 Données sauvegardées: {output_file}")

# Sauvegarder aussi la version simplifiée pour le SVM
svm_cols = ['pays', 'ACCES_ELECTRICITE', 'ENERGIE_RENOUVELABLE', 
            'PIB_PAR_CAPITA', 'IMPORT_ENERGIE', 'CONSO_ENERGIE_PCAP', 
            'target', 'stability_score_norm']
df_svm = df[svm_cols]
df_svm.to_csv('data/processed/svm_data.csv', index=False)
print(f"💾 Données SVM sauvegardées: data/processed/svm_data.csv")

print("\n✅ ÉTAPE 3 TERMINÉE")