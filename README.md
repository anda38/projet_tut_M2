# ACC — nettoyage des données

Placer `acc_data.csv` dans `data/raw/`, puis exécuter :

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python python/nettoyage_acc.py
```

Les tables produites dans `data/processed/` et les données brutes ne sont pas versionnées. Le script vérifie l'empreinte du fichier brut et fournit une fonction `charger()` pour relire les tables avec leurs types.
