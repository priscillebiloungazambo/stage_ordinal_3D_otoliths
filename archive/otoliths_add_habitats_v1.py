import pandas as pd

# 1. Lecture du fichier de données original sans le modifier
df = pd.read_csv("param_otoliths.csv", sep=None, engine="python", encoding="latin-1")

# 2. Association des 22 espèces vers leur habitat (Pelagic, Demersal, Benthic)
# L'orthographe correspond exactement à celle du fichier SEANOE et au regroupement en 3 classes de Mahé et al. (2024)
habitat_map = {
    "Chelidonichthys cuculus": "Benthic",     # Grondin rouge
    "Chelidonichthys lucerna": "Benthic",     # Grondin perlon
    "Clupea harengus": "Pelagic",             # Hareng commun
    "Dicentrachus labrax": "Demersal",        # Bar commun
    "Engraulis encrasilocus": "Pelagic",      # Anchois commun
    "Gadus morhua": "Demersal",               # Morue commune
    "Limanda limanda": "Benthic",             # Limande commune
    "Melanogrammus aeglefinus": "Demersal",   # Églefin
    "Merlangius merlangus": "Demersal",       # Merlan
    "Microstomus kitt": "Benthic",            # Limande-sole
    "Mullus surmuletus": "Benthic",           # Rouget barbet de roche (corrigé en Benthic)
    "Platichtys flesus": "Benthic",           # Flet commun
    "Pleuronectes platessa": "Benthic",       # Plie commune
    "Sardina pilchardus": "Pelagic",          # Sardine commune
    "Scomber scombrus": "Pelagic",            # Maquereau commun
    "Scophtalmus rhombus": "Benthic",         # Barbue
    "Scopthalmus maximus": "Benthic",         # Turbot
    "Solea solea": "Benthic",                 # Sole commune
    "Sprattus sprattus": "Pelagic",           # Sprat
    "Trachurus trachurus": "Pelagic",         # Chinchard commun
    "Trisopterus luscus": "Demersal",         # Tacaud commun
    "Zeus faber": "Demersal",                 # Saint-pierre
}

# 3. Deux colonnes, selon la consigne de l'encadrante (du fond vers la surface) :
#    - Habitat_ordinal : le RANG de la classe (0, 1, 2). C'est la classe que le modèle apprend.
#    - Habitat_valeur  : la POSITION sur l'échelle (0, 1, 5). Elle sert seulement à mesurer
#      les distances (variance, MAE, MSE) : « pélagique est loin des deux autres ».
ordinal_map = {"Benthic": 0, "Demersal": 1, "Pelagic": 2}
valeur_map = {"Benthic": 0, "Demersal": 1, "Pelagic": 5}

# 4. Nettoyage et ajout des colonnes
df["Latin_name"] = df["Latin_name"].str.strip()
df["Habitat"] = df["Latin_name"].map(habitat_map)
df["Habitat_ordinal"] = df["Habitat"].map(ordinal_map)
df["Habitat_valeur"] = df["Habitat"].map(valeur_map)

# 5. Vérifications : aucune espèce oubliée (doit afficher 0) et répartition par habitat
print("Valeurs manquantes :", df["Habitat"].isna().sum())
print("\nNombre de spécimens par habitat :")
print(df[["Habitat", "Habitat_ordinal", "Habitat_valeur"]].value_counts().sort_index(level=1))
print("\nNombre d'espèces par habitat :")
print(df.groupby("Habitat")["Latin_name"].nunique())

# 6. Exportation vers un nouveau fichier CSV (le fichier original reste intact)
df.to_csv("param_otoliths_habitat.csv", sep=";", index=False, encoding="utf-8-sig")
print("\nTerminé ! Le fichier param_otoliths_habitat.csv a bien été enregistré.")