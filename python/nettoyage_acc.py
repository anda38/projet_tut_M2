"""Nettoyage commun des données Allergen Chip Challenge (ACC).

UTILISATION
  1. Placer acc_data.csv dans data/raw/ (non versionné).
  2. Lancer une fois :  python python/nettoyage_acc.py
  3. Dans chaque analyse :
         from nettoyage_acc import charger
         patients, ige, positif, composants = charger()

Toujours passer par charger() : un CSV relu directement perd les types
(entiers avec manquants, ordre des modalités).

PRINCIPES
  - Aucun patient supprimé : chacun choisit sa sous-population et l'annonce.
  - Aucune imputation : la façon de traiter les manquants est une question du projet.
  - Un manquant reste manquant (NaN), il n'est jamais transformé en 0.
  - Aucune modélisation, standardisation ni transformation (log, etc.) des IgE.
  - Le fichier brut n'est jamais modifié.

Les libellés des codes viennent de acc_dictionnaire.xls. La correspondance entre
ses rubriques et les colonnes du CSV est faite à partir de leurs noms.
"""
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

ici = Path(__file__).resolve().parent if "__file__" in globals() else Path.cwd()
# On cherche le dossier qui contient data/raw, pour que le script marche
# sur l'ordinateur de chacune sans chemin à modifier.
RACINE = next((p for p in [ici, *ici.parents] if (p / "data" / "raw" / "acc_data.csv").exists()), None)
assert RACINE is not None, "Placer acc_data.csv dans data/raw/"
BRUT = RACINE / "data" / "raw" / "acc_data.csv"
SORTIE = RACINE / "data" / "processed"

# Empreinte du fichier : garantit qu'on travaille toutes sur la même version.
EMPREINTE = "56770dec537a267994ea1c8bf3506c84ece01abd486cb0b3e328a226740da53b"

# Strictement supérieur à 0,3 : définition des Méthodes de l'article associé
# (Martinroche et al., JACI, doi:10.1016/j.jaci.2025.09.017).
# Les puces ISAC sont habituellement exprimées en ISU et ALEX en kUA/L :
# appliquer le même seuil suppose une équivalence qui reste à confirmer.
SEUIL = 0.3

PUCES = ["ISAC_V1", "ISAC_V2", "ALEX"]

# Tranches d'âge : CONVENTION DE GROUPE pour que les tableaux descriptifs soient
# comparables entre nous (petite enfance, enfance, adolescence, deux classes
# d'adultes). Ce n'est pas une norme clinique. La variable `age` reste disponible
# en continu et doit être préférée pour étudier une relation avec l'âge.
BORNES_AGE = [-1, 5, 11, 17, 39, 200]
TRANCHES = ["0-5", "6-11", "12-17", "18-39", "40+"]

# Âge d'apparition de l'allergie alimentaire (AA) : variable ordonnée du dictionnaire.
APPARITION = {
    "0": "pas d'AA", "1": "avant 6 mois", "2": "6 mois à 2 ans", "3": "2 à 3 ans",
    "4": "3 à 10 ans", "5": "10 à 20 ans", "6": "après 20 ans",
}
# Plus petit âge (en années) compatible avec chaque code, pour le contrôle de cohérence.
BORNE_BASSE = {"1": 0, "2": 0.5, "3": 2, "4": 3, "5": 10, "6": 20}

# Variables à choix multiples : des noms lisibles plutôt que des numéros,
# pour que personne n'ait à rouvrir le dictionnaire (ni ne se trompe de code).
MULTIPLES = {
    "Treatment_of_rhinitis": ("trt_rhinite", {
        "0": "aucun", "1": "antih1_local", "2": "antih1_general",
        "3": "antih1_cs_local", "4": "cs_general"}),
    "Treatment_of_athsma": ("trt_asthme", {
        "0": "aucun", "1": "saba", "2": "ics_faible", "3": "ics_laba_faible",
        "4": "ics_laba_moyen_fort", "5": "ics_laba_fort_ou_long",
        "6": "anti_il5", "7": "anti_il4_13", "8": "non_repondeur_biotherapie",
        "10": "ltra"}),
    "Treatment_of_atopic_dematitis": ("trt_dermatite", {
        "0": "aucun", "1": "emollients", "2": "dermocorticoides", "3": "protopic",
        "4": "ciclosporine", "5": "dupilumab", "6": "upadacitinib", "7": "baricitinib"}),
    # Code 10 : "rongeur" selon le dictionnaire, mais il concerne surtout des
    # dossiers cliniques presque vides. Le nom `code10` évite d'affirmer son sens.
    "General_cofactors": ("cofacteur", {
        "0": "aucun", "1": "effort", "2": "ains", "3": "alcool", "4": "moisissures",
        "5": "acariens", "6": "chat", "7": "chien", "8": "cheval", "10": "code10",
        "11": "mucoviscidose", "12": "ipp"}),
}


def lire_codes(texte):
    """'2, 5' -> {'2', '5'}. Vide ou 9 seul -> ensemble vide (non renseigné)."""
    codes = {c.strip() for c in texte.split(",") if c.strip()}
    return set() if codes <= {"9"} else codes


def nettoyer():
    assert hashlib.sha256(BRUT.read_bytes()).hexdigest() == EMPREINTE, \
        "acc_data.csv diffère de la version de référence"

    # Tout est lu en texte : aucune conversion ne se fait sans qu'on l'ait écrite.
    # Séparateur ';' et BOM (utf-8-sig) : format du fichier publié.
    brut = pd.read_csv(BRUT, sep=";", dtype=str, encoding="utf-8-sig", keep_default_na=False)
    assert brut.shape == (4271, 256)
    assert brut["Patient_ID"].is_unique
    brut = brut.set_index("Patient_ID")
    clin = brut.iloc[:, :14]       # 14 variables cliniques (hors identifiant)
    ige_texte = brut.iloc[:, 14:]  # 241 composants

    # ---------------------------------------------------------------- IgE
    # Le fichier utilise la virgule décimale. Une case vide devient NaN.
    ige = ige_texte.apply(
        lambda s: pd.to_numeric(s.str.replace(",", ".", regex=False).replace("", np.nan)))
    assert (ige.notna() == ige_texte.ne("")).all().all()  # aucune valeur perdue

    # Quels composants chaque puce mesure. On vérifie qu'une colonne est remplie
    # pour tous les patients d'une puce ou pour aucun : une case vide signifie
    # donc "non mesuré par cette puce", et surtout pas "zéro".
    puce = clin["Chip_Type"]
    remplis = ige.notna().groupby(puce).sum()
    effectifs = puce.value_counts()
    assert all(remplis.loc[p].isin([0, effectifs[p]]).all() for p in PUCES)
    composants = (remplis.T > 0)[PUCES]
    composants["commun_3_puces"] = composants.all(axis=1)
    composants.index.name = "composant"

    # Les valeurs -1 ne peuvent pas être des concentrations et le dictionnaire ne
    # les explique pas : mises à NaN, et listées à part pour rester traçables.
    negatif = ige.lt(0)
    assert (ige.to_numpy()[negatif.to_numpy()] == -1).all()
    pile = negatif.stack()
    moins1 = pile[pile].index.to_frame(index=False)
    moins1.columns = ["Patient_ID", "composant"]
    ige = ige.mask(negatif)

    # Positivité, définie une fois pour tout le groupe. NaN reste NaN : en pandas
    # `NaN > 0.3` vaut False, ce qui ferait passer un composant non mesuré pour négatif.
    positif = ige.gt(SEUIL).astype("Int8").mask(ige.isna())

    # ---------------------------------------------------------------- Clinique
    d = pd.DataFrame(index=brut.index)

    def recoder(colonne, codes):
        """'' et '9' deviennent NaN ; tout code non prévu arrête le script."""
        inconnus = set(clin[colonne]) - set(codes) - {"", "9"}
        assert not inconnus, f"{colonne} : codes inattendus {inconnus}"
        return clin[colonne].map(codes)

    d["puce"] = puce
    # Âge en années entières dans le fichier (0 = moins d'un an) : gardé tel quel.
    d["age"] = pd.to_numeric(clin["Age"].replace("", np.nan))
    d["tranche_age"] = pd.cut(d["age"], BORNES_AGE, labels=TRANCHES)
    d["sexe"] = recoder("Gender", {"0": "F", "1": "M"})
    d["mois_prelevement"] = pd.to_numeric(clin["Blood_Month_sample"].replace("", np.nan))
    # Géographie pseudonymisée : utilisable pour grouper, pas pour situer sur une carte.
    d["departement"] = clin["French_Residence_Department"].replace("", np.nan)
    d["region"] = clin["French_Region"].replace("", np.nan)
    # Codage du dictionnaire (0 rural, 1 urbain). À recouper avec l'article avant
    # toute interprétation.
    d["habitat"] = recoder("Rural_or_urban_area", {"0": "rural", "1": "urbain"})
    # Variable calculée à partir des IgE : à décrire, mais l'expliquer par les IgE
    # serait circulaire.
    d["sensibilisation"] = recoder("Sensitization", {"0": 0, "1": 1})
    # La rubrique "Peau/urticaire" du dictionnaire note 9 = "sans objet" (et non
    # "non renseigné") : le NaN de cette colonne mélange peut-être les deux.
    d["symptomes_cutanes"] = recoder("Skin_Symptoms", {"0": 0, "1": 1})

    # Âge d'apparition. Un patient a deux codes ("2, 3") : on garde le plus précoce,
    # la variable désignant la première apparition.
    apparition = clin["Age_of_onsets"].map(lire_codes)
    assert set().union(*apparition) <= set(APPARITION)
    premier = apparition.map(lambda c: min(c) if c else np.nan)
    d["apparition_aa"] = premier.map(APPARITION)
    # allergie_alim : HYPOTHÈSE DE TRAVAIL, pas un diagnostic publié. Le dictionnaire
    # note 0 = "pas d'AA" et 1 à 6 = âge d'apparition d'une AA. À valider avec Élise.
    d["allergie_alim"] = premier.map(lambda c: np.nan if pd.isna(c) else int(c != "0"))

    # Traitements et cofacteurs : plusieurs réponses possibles à la fois, donc une
    # colonne 0/1 par modalité. Non renseigné = NaN dans toutes les colonnes.
    for colonne, (prefixe, libelles) in MULTIPLES.items():
        listes = clin[colonne].map(lire_codes)
        inconnus = set().union(*listes) - set(libelles)
        assert not inconnus, f"{colonne} : codes inattendus {inconnus}"
        renseigne = listes.map(len).gt(0)
        for code, nom in libelles.items():
            d[f"{prefixe}_{nom}"] = listes.map(lambda c: int(code in c)).where(renseigne)

    # ---------------------------------------------------------------- Variables communes
    # Nombre de positifs compté sur les composants communs uniquement : sinon un
    # patient ALEX, testé sur plus de composants, aurait mécaniquement plus de
    # positifs. Les rares -1 ne comptent pas comme positifs.
    communs = composants.index[composants["commun_3_puces"]]
    d["nb_positifs_communs"] = positif[communs].sum(axis=1)

    # ---------------------------------------------------------------- Signalements
    # On signale sans corriger : on ne sait pas laquelle des deux valeurs est fausse.
    debut = apparition.map(lambda c: min((BORNE_BASSE[x] for x in c if x != "0"), default=np.nan))
    d["flag_age_apparition"] = (d["age"] + 1 <= debut).astype(int)
    d["flag_sensibilise_sans_positif"] = (
        d["sensibilisation"].eq(1) & ~ige.gt(SEUIL).any(axis=1)).astype(int)
    # "Aucun" coché en même temps qu'une autre modalité : réponse contradictoire.
    contradiction = pd.Series(False, index=d.index)
    for colonne in MULTIPLES:
        contradiction |= clin[colonne].map(lire_codes).map(lambda c: "0" in c and len(c) > 1)
    d["flag_aucun_et_autre"] = contradiction.astype(int)
    # Lignes identiques hors identifiant : conservées, car les identifiants diffèrent
    # et des profils tous négatifs avec une clinique vide peuvent coïncider.
    d["flag_profil_identique"] = brut.duplicated(keep=False).astype(int)

    # ---------------------------------------------------------------- Écriture
    SORTIE.mkdir(parents=True, exist_ok=True)
    d.to_csv(SORTIE / "patients.csv")
    ige.to_csv(SORTIE / "ige.csv")
    positif.to_csv(SORTIE / "ige_positif.csv")
    composants.to_csv(SORTIE / "composants.csv")
    moins1.to_csv(SORTIE / "ige_moins1.csv", index=False)


def charger():
    """Renvoie (patients, ige, positif, composants) avec les bons types."""
    if not (SORTIE / "patients.csv").exists():
        nettoyer()
    p = pd.read_csv(SORTIE / "patients.csv", index_col="Patient_ID")

    # Catégories avec ordre explicite : mêmes ordres dans tous nos tableaux et graphes.
    ordres = {"puce": (PUCES, False), "tranche_age": (TRANCHES, True),
              "apparition_aa": (list(APPARITION.values()), True),
              "sexe": (["F", "M"], False), "habitat": (["rural", "urbain"], False)}
    for col, (modalites, ordonne) in ordres.items():
        p[col] = pd.Categorical(p[col], categories=modalites, ordered=ordonne)
    for col in ["departement", "region"]:
        p[col] = p[col].astype("category")
    # Entiers acceptant les manquants : évite de voir 0.0 / 1.0, et garde NaN.
    texte = set(ordres) | {"departement", "region"}
    for col in p.columns.difference(list(texte)):
        p[col] = p[col].astype("Int64")

    ige = pd.read_csv(SORTIE / "ige.csv", index_col="Patient_ID")
    positif = pd.read_csv(SORTIE / "ige_positif.csv", index_col="Patient_ID").astype("Int8")
    composants = pd.read_csv(SORTIE / "composants.csv", index_col="composant")
    assert p.index.equals(ige.index) and p.index.equals(positif.index)
    return p, ige, positif, composants


if __name__ == "__main__":
    nettoyer()
    patients, ige, positif, composants = charger()
    print(f"patients {patients.shape} | ige {ige.shape} | "
          f"composants communs : {composants['commun_3_puces'].sum()}")
    print("\nManquants (%) :")
    manquants = patients.isna().mean().mul(100).round(1)
    print(manquants[manquants > 0].sort_values(ascending=False).to_string())
    print("\nSignalements (nombre de patients) :")
    print(patients.filter(like="flag_").sum().to_string())
    print("\nÉcrit dans", SORTIE)