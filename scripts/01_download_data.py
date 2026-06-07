"""
scripts/01_download_data_complete.py
Téléchargement des données COMPLÈTES depuis l'API Banque Mondiale
Adapté de votre méthode existante
"""

import pandas as pd
import requests
import time
import os

# Création du dossier data/raw
os.makedirs('data/raw', exist_ok=True)

print("=" * 60)
print("TÉLÉCHARGEMENT DES DONNÉES ÉNERGÉTIQUES COMPLÈTES")
print("=" * 60)

# ============================================
# LISTE COMPLÈTE DES INDICATEURS POUR LE PROJET
# ============================================

INDICATEURS = {
    # ACCÈS À L'ÉLECTRICITÉ
    'ACCES_ELECTRICITE': 'EG.ELC.ACCS.ZS',
    'ACCES_ELECTRICITE_URBAIN': 'EG.ELC.ACCS.UR.ZS',
    'ACCES_ELECTRICITE_RURAL': 'EG.ELC.ACCS.RU.ZS',
    
    # CONSOMMATION ÉNERGÉTIQUE
    'CONSO_ENERGIE_PCAP': 'EG.USE.PCAP.KG.OE',
    'CONSO_ELECTRICITE_PCAP': 'EG.USE.ELEC.KH.PC',
    
    # PRODUCTION
    'PRODUCTION_ENERGIE': 'EG.EGY.PROD.KT.OE',
    
    # DÉPENDANCE ÉNERGÉTIQUE
    'IMPORT_ENERGIE': 'EG.IMP.CONS.ZS',
    'EXPORT_ENERGIE': 'EG.EXP.CONS.ZS',
    
    # ÉNERGIES RENOUVELABLES
    'ENERGIE_RENOUVELABLE': 'EG.FEC.RNEW.ZS',
    'ELECTRICITE_RENOUVELABLE': 'EG.ELC.RNWX.ZS',
    
    # ÉMISSIONS CO2
    'CO2_PAR_CAPITA': 'EN.ATM.CO2E.PC',
    'CO2_TOTAL': 'EN.ATM.CO2E.KT',
    
    # ÉCONOMIE
    'PIB_PAR_CAPITA': 'NY.GDP.PCAP.CD',
    'CROISSANCE_PIB': 'NY.GDP.MKTP.KD.ZG',
    
    # DÉMOGRAPHIE
    'POPULATION': 'SP.POP.TOTL',
    'POPULATION_URBAINE': 'SP.URB.TOTL.IN.ZS',
    
    # INTENSITÉ ÉNERGÉTIQUE
    'INTENSITE_ENERGETIQUE': 'EG.GDP.PUSE.KO.PP',
}

# ============================================
# FONCTION DE TÉLÉCHARGEMENT
# ============================================

def telecharger_indicateur_complet(code_indicateur, nom_indicateur):
    """
    Télécharge TOUTES les années disponibles pour TOUS les pays
    pour un indicateur donné
    """
    print(f"\n📥 Téléchargement de {nom_indicateur} ({code_indicateur})...")
    
    url = f"http://api.worldbank.org/v2/country/all/indicator/{code_indicateur}?format=json&per_page=1000"
    
    toutes_les_donnees = []
    page = 1
    
    while True:
        url_page = f"{url}&page={page}"
        
        try:
            response = requests.get(url_page, timeout=30)
            data = response.json()
            
            # Vérifier si on a des données
            if len(data) < 2 or not data[1]:
                print(f"    Page {page}: Terminé (plus de données)")
                break
            
            # Extraire les données
            lignes_page = 0
            for item in data[1]:
                if item['value'] and item['value'] != '':
                    try:
                        valeur = float(item['value'])
                        annee = int(item['date'])
                        
                        # Ne garder que les données à partir de 1990 (pour avoir assez d'historique)
                        if annee >= 1990:
                            toutes_les_donnees.append({
                                'pays': item['country']['value'],
                                'code_pays': item['country']['id'],
                                'annee': annee,
                                nom_indicateur: valeur
                            })
                            lignes_page += 1
                    except (ValueError, TypeError):
                        pass
            
            print(f"    Page {page}: {lignes_page} lignes valides")
            page += 1
            time.sleep(0.2)  # Pause pour ne pas surcharger l'API
            
        except Exception as e:
            print(f"    Erreur page {page}: {e}")
            break
    
    df = pd.DataFrame(toutes_les_donnees)
    print(f"    ✅ Total: {len(df)} valeurs pour {df['pays'].nunique()} pays")
    print(f"    📅 Années: {df['annee'].min()} - {df['annee'].max()}")
    
    return df

# ============================================
# TÉLÉCHARGEMENT DE TOUS LES INDICATEURS
# ============================================

df_dict = {}
indicateurs_reussis = []
indicateurs_echoues = []

for nom, code in INDICATEURS.items():
    try:
        df = telecharger_indicateur_complet(code, nom)
        if len(df) > 0:
            df_dict[nom] = df
            indicateurs_reussis.append(nom)
        else:
            indicateurs_echoues.append(nom)
            print(f"    ⚠️ Aucune donnée pour {nom}")
    except Exception as e:
        indicateurs_echoues.append(nom)
        print(f"    ❌ Échec pour {nom}: {e}")

# ============================================
# FUSION DE TOUS LES INDICATEURS
# ============================================

print("\n" + "=" * 60)
print("🔄 FUSION DES INDICATEURS")
print("=" * 60)

if not df_dict:
    print("❌ Aucun indicateur téléchargé avec succès")
    exit()

# Partir du premier indicateur réussi
premier_nom = indicateurs_reussis[0]
df_final = df_dict[premier_nom]
print(f"📊 Départ avec {premier_nom}: {len(df_final)} lignes")

# Ajouter les autres indicateurs un par un
for nom in indicateurs_reussis[1:]:
    if len(df_dict[nom]) > 0:
        # Fusion sur pays, code_pays, annee
        df_final = df_final.merge(
            df_dict[nom], 
            on=['pays', 'code_pays', 'annee'], 
            how='outer'
        )
        print(f"   + {nom}: {len(df_final)} lignes après fusion")

# ============================================
# NETTOYAGE INITIAL
# ============================================

print("\n" + "=" * 60)
print("🧹 NETTOYAGE INITIAL")
print("=" * 60)

# Supprimer les lignes où toutes les valeurs sont NaN
df_final = df_final.dropna(subset=[nom for nom in indicateurs_reussis], how='all')
print(f"📊 Après suppression des lignes vides: {len(df_final)} lignes")

# Supprimer les agrégats régionaux (Monde, Afrique, etc.)
regions = ['World', 'Africa', 'Asia', 'Europe', 'North America', 
           'South America', 'European Union', 'Latin America & Caribbean',
           'Middle East & North Africa', 'Sub-Saharan Africa']

df_final = df_final[~df_final['pays'].isin(regions)]
print(f"📊 Après suppression des régions: {df_final['pays'].nunique()} pays")

# ============================================
# SAUVEGARDE
# ============================================

output_file = 'data/raw/energy_data_complete.csv'
df_final.to_csv(output_file, index=False)
print(f"\n💾 Données sauvegardées: {output_file}")
print(f"   📊 Dimensions: {df_final.shape[0]} lignes, {df_final.shape[1]} colonnes")
print(f"   🌍 Pays uniques: {df_final['pays'].nunique()}")
print(f"   📅 Période: {df_final['annee'].min()} - {df_final['annee'].max()}")

# ============================================
# RÉSUMÉ
# ============================================

print("\n" + "=" * 60)
print("📋 RÉSUMÉ DU TÉLÉCHARGEMENT")
print("=" * 60)

print(f"\n✅ Indicateurs téléchargés avec succès ({len(indicateurs_reussis)}):")
for nom in indicateurs_reussis:
    non_null = df_final[nom].notna().sum()
    print(f"   - {nom}: {non_null} valeurs non-nulles")

if indicateurs_echoues:
    print(f"\n❌ Indicateurs échoués ({len(indicateurs_echoues)}):")
    for nom in indicateurs_echoues:
        print(f"   - {nom}")

print("\n" + "=" * 60)
print("✅ ÉTAPE 1 TERMINÉE - Données téléchargées")
print("=" * 60)

# Aperçu des premières lignes
print("\n📊 Aperçu des données (5 premières lignes):")
print(df_final.head())