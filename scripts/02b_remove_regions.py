"""
scripts/07_remove_all_regions.py
Suppression définitive de TOUTES les régions et agrégats
"""

import pandas as pd

print("=" * 60)
print("SUPPRESSION DE TOUTES LES RÉGIONS")
print("=" * 60)

# ============================================
# 1. CHARGEMENT
# ============================================
df = pd.read_csv('data/processed/energy_last_year_clean_final.csv')
print(f"📂 Avant suppression: {len(df)} lignes")

# ============================================
# 2. LISTE COMPLÈTE DES RÉGIONS À SUPPRIMER
# ============================================
regions_a_supprimer = [
    # Régions géographiques
    'Africa Eastern and Southern',
    'Africa Western and Central', 
    'Arab World',
    'Caribbean small states',
    'Central Europe and the Baltics',
    'East Asia & Pacific',
    'Europe & Central Asia',
    'Latin America & Caribbean (excluding high income)',
    'Latin America & the Caribbean (IDA & IBRD countries)',
    'Middle East & North Africa',
    'Middle East, North Africa, Afghanistan & Pakistan (Excluding High Income)',
    'Pacific island small states',
    'South Asia',
    'Sub-Saharan Africa (IDA & IBRD countries)',
    'Sub-Saharan Africa (excluding high income)',
    
    # Catégories économiques
    'Heavily indebted poor countries (HIPC)',
    'Least developed countries: UN classification',
    'Low & middle income',
    'Lower middle income',
    'Upper middle income',
    'Low income',
    'Middle income',
    'High income',
    'Late-demographic dividend',
    'Early-demographic dividend',
    'Pre-demographic dividend',
    'Post-demographic dividend',
    
    # Institutions et organisations
    'IBRD only',
    'IDA & IBRD total',
    'IDA blend',
    'IDA only',
    'IDA total',
    'European Union',
    'OECD members',
    'G7', 
    'G20',
    'Euro area',
    
    # Autres agrégats
    'Other small states',
    'Small states',
    'World',
    'Fragile and conflict affected situations',
    'Middle East, North Africa, Afghanistan & Pakistan',
]

# ============================================
# 3. SUPPRESSION
# ============================================
df_clean = df[~df['pays'].isin(regions_a_supprimer)]
print(f"🗑️ Après suppression: {len(df_clean)} lignes")

# ============================================
# 4. VÉRIFICATION
# ============================================
print("\n🔍 Vérification - Recherche des régions restantes:")
regions_restantes = [r for r in regions_a_supprimer if r in df_clean['pays'].values]
if regions_restantes:
    print(f"   ⚠️ Régions encore présentes: {regions_restantes}")
else:
    print("   ✅ Aucune région restante !")

# ============================================
# 5. SAUVEGARDE
# ============================================
df_clean.to_csv('data/processed/energy_last_year_clean_final.csv', index=False)
print(f"\n💾 Fichier sauvegardé: {len(df_clean)} pays réels")

# ============================================
# 6. APERÇU
# ============================================
print("\n📋 Aperçu des 20 premiers pays:")
print(df_clean['pays'].head(20).to_string(index=False))
