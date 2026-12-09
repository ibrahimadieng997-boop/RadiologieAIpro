PULMOVISION AI — intégration VGG16 + U-Net + LayerCAM

FICHIERS
- apps.py              : application Streamlit complète, basée sur le apps.py fourni.
- integration.py       : pont entre l'application Streamlit et le moteur de visualisation.
- pulmovision.py       : moteur de segmentation/LayerCAM/rapport PNG/GIF.
- pulmovision_viz.py   : copie de compatibilité du moteur (même code).

INSTALLATION
1. Placez les quatre fichiers dans le même dossier du dépôt GitHub.
2. Conservez vos dossiers assets/ et artifacts/ et vos fichiers de modèles.
3. Vérifiez les noms des modèles. apps.py recherche notamment :
   - RadiologyAI_VGG16.keras à la racine ou dans artifacts/.
   - PULMOVISION_UNET_VGG16.keras à la racine ou dans artifacts/.
   - lung_unet.keras / lung_unet_vgg16.keras dans artifacts/ ou à la racine.
4. Installez les dépendances de requirements-pulmovision.txt, puis fusionnez ces
   dépendances dans votre requirements.txt existant (ne remplacez pas vos autres
   dépendances propres à l'application).
5. Lancez : streamlit run apps.py

INTÉGRATION
- Page Accueil : fusion visuelle de l'examen le plus récent.
- Analyse patient : planche PULMOVISION, segmentation U-Net, LayerCAM recalé,
  six zones pulmonaires, export PNG HD et animation GIF.
- Validation médicale : même planche pour chaque examen en attente, sans supprimer
  les champs de conclusion, observations, commentaire et décision du médecin.
- Les rôles, la base SQLite, les autres pages et les fonctions de rapports du fichier
  apps.py fourni sont conservés.

IMPORTANT
La compilation Python a été vérifiée. Cela ne remplace pas un test de démarrage sur
Streamlit Cloud avec les vrais modèles et leurs dépendances. Le module de visualisation
est une aide expérimentale : LayerCAM n'identifie pas une lésion et le masque U-Net
n'est pas une preuve d'exactitude anatomique. Toute décision revient au radiologue.
