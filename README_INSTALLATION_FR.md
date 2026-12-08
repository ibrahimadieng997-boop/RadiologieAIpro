# PULMOVISION AI — version présentation institutionnelle

## Déploiement
1. Remplacez le `app.py` du dépôt par celui fourni ici.
2. Gardez `RadiologyAI_VGG16.keras` à la racine ou dans `artifacts/`.
3. Remplacez aussi `requirements.txt` et ajoutez `.python-version`.
4. Vérifiez que Streamlit Cloud utilise `app.py` comme Main file path.

Commandes Git :
```bash
git add app.py requirements.txt .python-version
git commit -m "Upgrade PULMOVISION AI interface"
git push origin main
```

Comptes de démonstration définis dans le code :
- admin / Admin@2026
- medecin / Medecin@2026
- operateur / Operateur@2026

Changez ces mots de passe avant tout usage réel.

Cette application est une aide à la décision. Une sortie IA et une carte Grad-CAM ne remplacent jamais l'interprétation d'un radiologue habilité. N'utilisez pas de données nominatives réelles lors d'une démonstration publique.
