"""
scripts/01c_clean_data_properly.py
Nettoyage COMPLET des données - Suppression des régions et valeurs aberrantes
"""

import pandas as pd
import numpy as np

print("=" * 60)
print("NETTOYAGE COMPLET DES DONNÉES")
print("=" * 60)

# Charger
df = pd.read_csv('data/processed/energy_last_year.csv')
print(f"📂 Avant nettoyage: {len(df)} lignes")

# ============================================
# 1. SUPPRESSION DES RÉGIONS ET AGRÉGATS
# ============================================
regions_a_supprimer = [
    # Régions géographiques
    'Africa Eastern and Southern', 'Africa Western and Central', 'Arab World',
    'Caribbean small states', 'Central Europe and the Baltics', 'East Asia & Pacific',
    'Europe & Central Asia', 'Latin America & Caribbean (excluding high income)',
    'Latin America & the Caribbean (IDA & IBRD countries)', 'Middle East & North Africa',
    'Pacific island small states', 'South Asia', 'Sub-Saharan Africa (IDA & IBRD countries)',
    'Sub-Saharan Africa (excluding high income)',
    
    # Catégories économiques
    'Heavily indebted poor countries (HIPC)', 'Least developed countries: UN classification',
    'Low & middle income', 'Lower middle income', 'Upper middle income',
    'Low income', 'Middle income', 'High income',
    
    # Institutions
    'IBRD only', 'IDA & IBRD total', 'IDA blend', 'IDA only', 'IDA total',
    'European Union', 'OECD members', 'G7', 'G20', 'Euro area',
    
    # Agrégats démographiques
    'Pre-demographic dividend', 'Early-demographic dividend', 'Late-demographic dividend',
    'Post-demographic dividend',
    
    # Autres
    'Other small states', 'Small states', 'World', 'Fragile and conflict affected situations',
    'Middle East, North Africa, Afghanistan & Pakistan', 'IDA & IBRD total',
    'East Asia & Pacific (IDA & IBRD countries)', 'East Asia & Pacific (excluding high income)',
    'Europe & Central Asia (IDA & IBRD countries)', 'Europe & Central Asia (excluding high income)'
]

df = df[~df['pays'].isin(regions_a_supprimer)]
print(f"🗑️ Après suppression régions: {len(df)} lignes")

# ============================================
# 2. TRAITEMENT DES PAYS AVEC CODES SPÉCIAUX
# ============================================
# Supprimer les lignes avec codes régionaux (1A, ZH, ZI, etc.)
codes_region = ['1A', 'ZH', 'ZI', 'S3', 'B8', 'Z4', 'Z7', 'ZT', 'XJ', 'ZQ', 
                'T4', '7E', 'T7', 'XF', 'XG', 'XH', 'XI', 'XE', 'XO', 'XN', 
                'XT', 'V1', 'V2', 'V3', 'V4', 'S1', 'S2', 'S4', 'T2', 'T3', 
                'T5', 'T6', 'F1']

df = df[~df['code_pays'].isin(codes_region)]
print(f"🗑️ Après suppression codes région: {len(df)} lignes")

# ============================================
# 3. NETTOYAGE DES NOMS DE PAYS
# ============================================
corrections_noms = {
    "Bahamas, The": "Bahamas",
    "Congo, Dem. Rep.": "Democratic Republic of Congo",
    "Congo, Rep.": "Republic of Congo",
    "Egypt, Arab Rep.": "Egypt",
    "Gambia, The": "Gambia",
    "Hong Kong SAR, China": "Hong Kong",
    "Iran, Islamic Rep.": "Iran",
    "Korea, Dem. People's Rep.": "North Korea",
    "Korea, Rep.": "South Korea",
    "Kyrgyz Republic": "Kyrgyzstan",
    "Macao SAR, China": "Macao",
    "Micronesia, Fed. Sts.": "Micronesia",
    "St. Kitts and Nevis": "Saint Kitts and Nevis",
    "St. Lucia": "Saint Lucia",
    "St. Vincent and the Grenadines": "Saint Vincent and the Grenadines",
    "Turkiye": "Turkey",
    "Venezuela, RB": "Venezuela",
    "Cabo Verde": "Cape Verde",
    "Cote d'Ivoire": "Ivory Coast",
    "Czechia": "Czech Republic",
    "Eswatini": "Swaziland",
}

df['pays'] = df['pays'].replace(corrections_noms)

# ============================================
# 4. TRAITEMENT DE LA VALEUR PAR DÉFAUT 1450.14
# ============================================
print("\n🔧 Traitement des valeurs par défaut...")

DEFAULT_VALUE = 1450.14177456794

colonnes_a_corriger = ['CONSO_ENERGIE_PCAP', 'CONSO_ELECTRICITE_PCAP', 'INTENSITE_ENERGETIQUE']

for col in colonnes_a_corriger:
    if col in df.columns:
        # Compter les valeurs par défaut
        default_count = (df[col] == DEFAULT_VALUE).sum()
        if default_count > 0:
            print(f"   {col}: {default_count} valeurs par défaut détectées")
            # Remplacer par NaN
            df[col] = df[col].replace(DEFAULT_VALUE, np.nan)

# ============================================
# 5. TRAITEMENT DES NAN
# ============================================
print("\n🔧 Traitement des valeurs manquantes...")

# Colonnes à garder
colonnes_importantes = [
    'pays', 'annee', 'ACCES_ELECTRICITE', 'ENERGIE_RENOUVELABLE',
    'PIB_PAR_CAPITA', 'IMPORT_ENERGIE', 'CONSO_ENERGIE_PCAP'
]

# Garder seulement les colonnes importantes
df = df[colonnes_importantes]

# Supprimer les lignes sans ACCES_ELECTRICITE
df = df.dropna(subset=['ACCES_ELECTRICITE'])
print(f"📊 Après suppression des pays sans accès électricité: {len(df)} pays")

# Remplacer les autres NaN par la médiane
for col in ['ENERGIE_RENOUVELABLE', 'PIB_PAR_CAPITA', 'IMPORT_ENERGIE', 'CONSO_ENERGIE_PCAP']:
    if col in df.columns:
        median_val = df[col].median()
        df[col] = df[col].fillna(median_val)
        print(f"   {col}: NaN remplacés par médiane ({median_val:.1f})")

# ============================================
# 6. FILTRER LES VALEURS ABERRANTES
# ============================================
print("\n🔧 Filtrage des valeurs aberrantes...")

# Accès électricité doit être entre 0 et 100
df = df[(df['ACCES_ELECTRICITE'] >= 0) & (df['ACCES_ELECTRICITE'] <= 100)]
print(f"📊 Après filtre accès électricité: {len(df)} pays")

# PIB par capita raisonnable (entre 100 et 200000)
df = df[(df['PIB_PAR_CAPITA'] >= 100) | (df['PIB_PAR_CAPITA'].isna())]

# ============================================
# 7. VÉRIFICATION FINALE
# ============================================
print("\n" + "=" * 60)
print("RÉSUMÉ FINAL")
print("=" * 60)

print(f"\n✅ {len(df)} pays après nettoyage complet")
print(f"\n📋 Premiers pays:")
print(df[['pays', 'annee', 'ACCES_ELECTRICITE', 'ENERGIE_RENOUVELABLE', 'PIB_PAR_CAPITA']].head(15).to_string(index=False))

# Vérifier Madagascar
madagascar = df[df['pays'] == 'Madagascar']
if len(madagascar) > 0:
    print(f"\n🔍 Madagascar: {madagascar['ACCES_ELECTRICITE'].iloc[0]}% accès électricité")

# ============================================
# 8. SAUVEGARDE
# ============================================
output_file = 'data/processed/energy_last_year_clean_final.csv'
df.to_csv(output_file, index=False)
print(f"\n💾 Fichier sauvegardé: {output_file}")

# Statistiques
print("\n📊 Statistiques des variables clés:")
print(df[['ACCES_ELECTRICITE', 'ENERGIE_RENOUVELABLE', 'PIB_PAR_CAPITA']].describe())