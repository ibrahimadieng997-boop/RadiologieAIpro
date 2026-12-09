# Correctif affichage des images PULMOVISION

Ce correctif conserve les fichiers de l'application et fiabilise l'affichage des images générées par Matplotlib/PIL dans Streamlit.

## Fichiers
- apps.py : page d'accueil convertit maintenant la figure hero en PNG autonome avant st.image.
- integration.py : laboratoire multimodal convertit la planche en PNG autonome avant affichage et export HD.
- pulmovision.py : moteur de visualisation inchangé.
- pulmovision_viz.py : copie de compatibilité.
- requirements.txt : dépendances existantes conservées.

## Installation
Remplace les fichiers correspondants de ton dépôt par ceux de ce dossier, puis :
```bash
git add apps.py integration.py pulmovision.py pulmovision_viz.py requirements.txt
git commit -m "Fix image rendering in all PulmoVision pages"
git push origin main
```
Vérifie que le fichier de démarrage Streamlit reste `apps.py`.

## Important
La correction traite le rendu des figures générées. Si une image ne s'affiche toujours pas, consulte le message d'erreur Streamlit correspondant : il peut alors s'agir d'un modèle manquant ou d'une exception pendant le calcul U-Net/LayerCAM. La validation clinique doit rester effectuée par un radiologue.
