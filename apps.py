# # ============================================================
# # PULMOVISION AI - Plateforme intelligente de radiologie
# # Streamlit + SQLite + RBAC + VGG16 (NORMAL / PNEUMONIA)
# # ============================================================
# # IMPORTANT:
# # - Application de démonstration / aide à la décision.
# # - Une prédiction IA ne constitue PAS un diagnostic médical.
# # - En production: HTTPS, SSO/MFA, stockage chiffré, sauvegardes,
# #   contrôle d'accès serveur, conformité réglementaire et audit.
# # ============================================================

# from __future__ import annotations

# import os
# import io
# import sqlite3
# import hashlib
# import secrets
# import hmac
# import json
# from datetime import datetime
# from pathlib import Path
# from typing import Optional

# import numpy as np
# import pandas as pd
# import streamlit as st
# from PIL import Image, ImageEnhance, ImageOps, ImageFilter

# # --------------------------- CONFIGURATION ---------------------------
# APP_DIR = Path(__file__).parent
# ASSET_DIR = APP_DIR / "assets"
# DB_PATH = APP_DIR / "pulmovision_ai.db"
# MODEL_CANDIDATES = [
#     APP_DIR / "RadiologyAI_VGG16.keras",
#     APP_DIR / "artifacts" / "RadiologyAI_VGG16.keras",
#     APP_DIR / "modele_vgg16.keras",
#     APP_DIR / "artifacts" / "model.keras",
#     APP_DIR / "artifacts" / "modele_vgg16.keras",
# ]
# PROFILE_PATH = ASSET_DIR / "profil_medecin.webp"
# HERO_PATH = ASSET_DIR / "hero_poumon.jpg"

# st.set_page_config(
#     page_title="PULMOVISION AI | Intelligent Chest Imaging",
#     page_icon="🫁",
#     layout="wide",
#     initial_sidebar_state="expanded",
# )

# ROLES = ["Administrateur", "Radiologue / Médecin", "Opérateur"]
# STATUSES = ["À valider", "Validé", "À revoir", "Rejeté"]

# # --------------------------- STYLE ---------------------------
# st.markdown("""
# <style>
# @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700;800&display=swap');
# :root{--bg:#06142f;--panel:#0b2148;--line:#174b91;--cyan:#16c8ff;--blue:#176bff;--violet:#743cff;--green:#00d99a}
# html,body,[class*="css"]{font-family:'DM Sans',sans-serif}
# .stApp{background:radial-gradient(ellipse at 72% 0%,#102c66 0%,#071a3a 43%,#040d20 100%);color:#f3f7ff}
# [data-testid="stAppViewBlockContainer"],section.main>div.block-container,.block-container{padding-top:1.15rem!important;padding-bottom:2rem!important;max-width:1800px}
# h1,h2,h3,h4{color:#f4f8ff!important;letter-spacing:-.35px}
# p,label,[data-testid="stCaptionContainer"]{color:#d4e2fb}
# [data-testid="stSidebar"]{background:linear-gradient(180deg,#06132c 0%,#081e43 100%);border-right:1px solid #14539a}
# [data-testid="stSidebar"] *{color:#edf5ff!important}
# [data-testid="stSidebar"] .stButton button{background:linear-gradient(110deg,#172f67,#0b2857);color:white;border:1px solid rgba(90,160,255,.3);border-radius:12px;text-align:left;font-weight:700;min-height:42px}
# [data-testid="stSidebar"] .stButton button:hover{background:linear-gradient(110deg,#713cff,#087cff);border-color:#5caeff}
# .hero{border-radius:20px;padding:24px 28px;color:white;background:linear-gradient(110deg,rgba(9,36,82,.98),rgba(16,65,130,.78),rgba(15,35,84,.96));border:1px solid #1878d8;box-shadow:0 0 24px rgba(0,144,255,.18),inset 0 0 30px rgba(39,112,255,.08)}
# .hero h1{font-size:clamp(25px,3vw,39px);line-height:1.08;margin:8px 0;color:white!important}
# .hero p{font-size:15px;color:#c9ddff;margin-bottom:0}
# .kpi{background:linear-gradient(145deg,#102c5a,#091b3b);border:1px solid #1c5eaa;border-radius:16px;padding:15px 17px;box-shadow:0 7px 22px rgba(0,0,0,.2),inset 0 0 20px rgba(25,112,255,.06);min-height:108px}
# .kpi-label{font-size:12px;color:#a9c8f5;font-weight:700}.kpi-value{font-size:28px;color:white;font-weight:800;margin-top:5px}.kpi-note{font-size:11px;color:#39e6b0}
# .panel,.role-card{background:linear-gradient(145deg,#0d2854,#081a39);border:1px solid #1b579d;border-radius:17px;padding:17px;box-shadow:0 7px 22px rgba(0,0,0,.2)}
# .role-card{height:100%;min-height:190px}.role-card h4{margin-top:0;color:white!important}.small-muted{color:#a9c1e5;font-size:13px}
# div.stButton>button[kind="primary"],.stDownloadButton button{background:linear-gradient(100deg,#6535ff,#087dff);border:1px solid #4c9eff;border-radius:12px;color:white;font-weight:800;box-shadow:0 0 16px rgba(56,104,255,.28)}
# .stButton button,.stDownloadButton button{border-radius:11px}
# .stTextInput input,.stNumberInput input,.stTextArea textarea,[data-baseweb="select"]>div{background:#071a38!important;color:#f4f8ff!important;border:1px solid #28558d!important;border-radius:10px!important}
# [data-testid="stFileUploader"] section{background:#071a38;border:1px dashed #3985d5;border-radius:13px}
# [data-testid="stMetric"]{background:linear-gradient(145deg,#102b56,#091b39);border:1px solid #1b579d;padding:12px;border-radius:14px}
# [data-testid="stMetric"] *{color:white!important}
# .stTabs [data-baseweb="tab-list"]{gap:8px}.stTabs [data-baseweb="tab"]{background:#102b56;border-radius:10px 10px 0 0;padding:10px 16px;color:white}
# [data-testid="stExpander"]{background:#0a2045;border:1px solid #1b579d;border-radius:12px}
# hr{border-color:#1b477e}footer{visibility:hidden}
# </style>
# """, unsafe_allow_html=True)

# # --------------------------- DATABASE ---------------------------
# def db():
#     # timeout + busy_timeout réduisent les erreurs "database is locked".
#     con = sqlite3.connect(DB_PATH, timeout=30, check_same_thread=False)
#     con.row_factory = sqlite3.Row
#     con.execute("PRAGMA busy_timeout = 30000")
#     con.execute("PRAGMA foreign_keys = ON")
#     return con

# def hash_password(password: str, salt: Optional[bytes] = None) -> str:
#     salt = salt or secrets.token_bytes(16)
#     digest = hashlib.pbkdf2_hmac("sha256", password.encode(), salt, 240_000)
#     return salt.hex() + ":" + digest.hex()

# def verify_password(password: str, stored: str) -> bool:
#     try:
#         salt_hex, digest_hex = stored.split(":")
#         candidate = hash_password(password, bytes.fromhex(salt_hex)).split(":")[1]
#         return hmac.compare_digest(candidate, digest_hex)
#     except Exception:
#         return False

# def init_db():
#     """Crée les tables et ajoute les comptes initiaux sans doublons.

#     INSERT OR IGNORE respecte la contrainte UNIQUE sur users.username.
#     La fonction peut donc être rappelée à chaque redémarrage Streamlit.
#     """
#     with db() as con:
#         con.execute("PRAGMA journal_mode = WAL")

#         con.execute("""CREATE TABLE IF NOT EXISTS users(
#             id INTEGER PRIMARY KEY AUTOINCREMENT,
#             username TEXT NOT NULL UNIQUE,
#             full_name TEXT NOT NULL,
#             role TEXT NOT NULL,
#             password_hash TEXT NOT NULL,
#             active INTEGER NOT NULL DEFAULT 1,
#             created_at TEXT NOT NULL
#         )""")

#         con.execute("""CREATE TABLE IF NOT EXISTS exams(
#             id INTEGER PRIMARY KEY AUTOINCREMENT,
#             patient_code TEXT NOT NULL,
#             patient_age INTEGER,
#             patient_sex TEXT,
#             image_name TEXT,
#             image_blob BLOB,
#             ai_result TEXT,
#             probability REAL,
#             status TEXT NOT NULL,
#             doctor_comment TEXT,
#             corrected_result TEXT,
#             created_by INTEGER NOT NULL,
#             validated_by INTEGER,
#             created_at TEXT NOT NULL,
#             validated_at TEXT
#         )""")

#         con.execute("""CREATE TABLE IF NOT EXISTS audit(
#             id INTEGER PRIMARY KEY AUTOINCREMENT,
#             username TEXT,
#             action TEXT NOT NULL,
#             details TEXT,
#             created_at TEXT NOT NULL
#         )""")

#         seed_users = [
#             ("admin", "Administrateur PULMOVISION AI", "Administrateur", "Admin@2026"),
#             ("medecin", "Dr. Radiologue Démonstration", "Radiologue / Médecin", "Medecin@2026"),
#             ("operateur", "Opérateur Démonstration", "Opérateur", "Operateur@2026"),
#         ]

#         now = datetime.now().isoformat(timespec="seconds")
#         for username, fullname, role, password in seed_users:
#             con.execute(
#                 """INSERT OR IGNORE INTO users
#                    (username, full_name, role, password_hash, active, created_at)
#                    VALUES (?, ?, ?, ?, 1, ?)""",
#                 (username, fullname, role, hash_password(password), now),
#             )

# def audit(action: str, details: str = ""):
#     user = st.session_state.get("user", {})
#     with db() as con:
#         con.execute("INSERT INTO audit(username,action,details,created_at) VALUES(?,?,?,?)",
#                     (user.get("username", "system"), action, details, datetime.now().isoformat(timespec="seconds")))

# def get_user(username: str):
#     with db() as con:
#         return con.execute("SELECT * FROM users WHERE username=? AND active=1", (username,)).fetchone()

# def all_users():
#     with db() as con:
#         return pd.read_sql_query("SELECT id,username,full_name,role,active,created_at FROM users ORDER BY id DESC", con)

# def get_exams(where="", params=()):
#     with db() as con:
#         return con.execute(f"SELECT * FROM exams {where} ORDER BY id DESC", params).fetchall()

# def current_role():
#     return st.session_state.user["role"]

# def can_medical_records():
#     # Les dossiers médicaux nominatifs sont réservés au médecin habilité.
#     return current_role() == "Radiologue / Médecin"

# def can_validate():
#     return current_role() == "Radiologue / Médecin"

# def is_admin():
#     return current_role() == "Administrateur"

# init_db()

# # --------------------------- AUTHENTICATION ---------------------------
# def login_screen():
#     left, right = st.columns([1.1, 1], gap="large")
#     with left:
#         # IMPORTANT : chaque bloc HTML est complet dans un seul st.markdown.
#         # Ne pas ouvrir une balise dans un appel et la fermer dans un autre :
#         # cela peut perturber le DOM lors des reruns Streamlit.
#         st.markdown(
#             """
#             <div class="hero">
#               <div style="font-weight:800;color:#078b82">PULMOVISION AI</div>
#               <h1>L’intelligence au service du diagnostic radiologique</h1>
#               <p>Analyse assistée • Validation médicale • Suivi sécurisé des examens</p>
#             </div>
#             """,
#             unsafe_allow_html=True,
#         )
#         if HERO_PATH.exists():
#             st.image(str(HERO_PATH), use_container_width=True)
#     with right:
#         st.markdown("## Connexion à votre espace")
#         st.caption("Connectez-vous avec votre compte professionnel.")
#         with st.form("login_form"):
#             username = st.text_input("Nom d'utilisateur", placeholder="Ex. medecin")
#             password = st.text_input("Mot de passe", type="password")
#             submit = st.form_submit_button("Se connecter", type="primary", use_container_width=True)
#         if submit:
#             user = get_user(username.strip())
#             if user and verify_password(password, user["password_hash"]):
#                 st.session_state.user = dict(user)
#                 audit("Connexion", "Ouverture de session")
#                 st.rerun()
#             st.error("Identifiants incorrects ou compte désactivé.")
#         st.info("Comptes de démonstration disponibles après la première installation :")
#         st.code("admin / Admin@2026\nmedecin / Medecin@2026\noperateur / Operateur@2026")
#         st.warning("Changez immédiatement ces mots de passe avant toute utilisation réelle.")

# if "user" not in st.session_state:
#     login_screen()
#     st.stop()

# USER = st.session_state.user
# ROLE = USER["role"]

# # --------------------------- HELPERS ---------------------------
# def metric_card(label, value, note, icon):
#     st.markdown(f"""<div class="kpi">
#       <div class="kpi-label">{icon} &nbsp; {label}</div>
#       <div class="kpi-value">{value}</div>
#       <div class="kpi-note">{note}</div></div>""", unsafe_allow_html=True)

# def image_from_blob(blob):
#     if not blob:
#         return None
#     try:
#         return Image.open(io.BytesIO(blob)).convert("RGB")
#     except Exception:
#         return None

# @st.cache_resource(show_spinner="Chargement du modèle VGG16...")
# def load_model(path_string):
#     import tensorflow as tf
#     return tf.keras.models.load_model(path_string, compile=False)

# def find_model():
#     for p in MODEL_CANDIDATES:
#         if p.exists():
#             return p
#     return None

# def predict_xray(pil_image):
#     model_path = find_model()
#     if model_path is None:
#         return None, None, "Modèle introuvable. Ajoutez RadiologyAI_VGG16.keras à la racine ou dans artifacts/."
#     try:
#         import tensorflow as tf
#         from tensorflow.keras.applications.vgg16 import preprocess_input
#         model = load_model(str(model_path))
#         img = ImageOps.fit(pil_image.convert("RGB"), (224, 224))
#         arr = np.asarray(img, dtype=np.float32)
#         arr = np.expand_dims(arr, axis=0)
#         arr = preprocess_input(arr)
#         pred = np.asarray(model.predict(arr, verbose=0)).reshape(-1)
#         # Le notebook utilise une sortie sigmoid: 0=NORMAL, 1=PNEUMONIA.
#         probability = float(pred[0])
#         label = "PNEUMONIA" if probability >= 0.5 else "NORMAL"
#         confidence = probability if label == "PNEUMONIA" else 1.0 - probability
#         return label, confidence, None
#     except Exception as exc:
#         return None, None, f"Erreur lors de l'analyse du modèle : {exc}"

# def prepare_vgg_input(pil_image):
#     """Prépare exactement une image 224x224 pour le prétraitement VGG16."""
#     from tensorflow.keras.applications.vgg16 import preprocess_input
#     image = ImageOps.fit(pil_image.convert("RGB"), (224, 224))
#     array = np.asarray(image, dtype=np.float32)[None, ...]
#     return preprocess_input(array), image


# def lung_region_mask(height: int, width: int) -> np.ndarray:
#     """Masque thoracique bilatéral APPROXIMATIF, destiné à réduire les activations hors poumons.

#     Ce masque elliptique n'est pas une segmentation anatomique validée. Pour une
#     localisation clinique précise, remplacer par un U-Net pulmonaire validé.
#     """
#     yy, xx = np.mgrid[0:height, 0:width]
#     x = (xx + 0.5) / width
#     y = (yy + 0.5) / height
#     left = ((x - 0.36) / 0.19) ** 2 + ((y - 0.57) / 0.31) ** 2 <= 1
#     right = ((x - 0.64) / 0.19) ** 2 + ((y - 0.57) / 0.31) ** 2 <= 1
#     mask = (left | right).astype(np.uint8) * 255
#     # Adoucit le bord du masque pour éviter une découpe visuelle brutale.
#     mask_img = Image.fromarray(mask).filter(ImageFilter.GaussianBlur(radius=max(2, width * 0.012)))
#     return np.asarray(mask_img, dtype=np.float32) / 255.0


# @st.cache_resource(show_spinner="Préparation de Grad-CAM...")
# def load_grad_model(model_path: str):
#     """Construit Grad-CAM à partir du VGG16 imbriqué et de sa tête de classification."""
#     import tensorflow as tf
#     from tensorflow.keras import Model, Input
#     trained_model = load_model(model_path)
#     try:
#         vgg_base = trained_model.get_layer("vgg16")
#     except ValueError:
#         candidates = [layer for layer in trained_model.layers if isinstance(layer, tf.keras.Model)]
#         if not candidates:
#             raise ValueError("Base VGG16 imbriquée introuvable dans le modèle.")
#         vgg_base = candidates[0]
#     last_conv = vgg_base.get_layer("block5_conv3")
#     base_position = trained_model.layers.index(vgg_base)
#     head_input = Input(shape=tuple(vgg_base.output.shape[1:]))
#     x = head_input
#     for layer in trained_model.layers[base_position + 1:]:
#         x = layer(x, training=False)
#     head_model = Model(head_input, x, name="pulmovision_classification_head")
#     grad_model = Model(
#         inputs=vgg_base.input,
#         outputs=[last_conv.output, head_model(vgg_base.output)],
#         name="pulmovision_gradcam"
#     )
#     return grad_model


# def create_lung_gradcam(pil_image, target_class="PNEUMONIA"):
#     """Retourne l'overlay Grad-CAM rouge/jaune/bleu limité à une ROI pulmonaire approximative."""
#     import tensorflow as tf
#     model_path = find_model()
#     if model_path is None:
#         raise FileNotFoundError("Modèle VGG16 introuvable.")
#     grad_model = load_grad_model(str(model_path))
#     input_array, resized_image = prepare_vgg_input(pil_image)
#     with tf.GradientTape() as tape:
#         conv_outputs, predictions = grad_model(input_array, training=False)
#         if int(predictions.shape[-1]) == 1:
#             pneumonia_score = predictions[:, 0]
#             score = pneumonia_score if target_class == "PNEUMONIA" else 1.0 - pneumonia_score
#         elif int(predictions.shape[-1]) == 2:
#             class_index = 1 if target_class == "PNEUMONIA" else 0
#             score = predictions[:, class_index]
#             pneumonia_score = predictions[:, 1]
#         else:
#             raise ValueError("Le modèle doit produire une sortie sigmoid ou deux sorties softmax.")
#     gradients = tape.gradient(score, conv_outputs)
#     if gradients is None:
#         raise ValueError("Gradients indisponibles pour cette architecture.")
#     weights = tf.reduce_mean(gradients, axis=(0, 1, 2))
#     heatmap = tf.reduce_sum(conv_outputs[0] * weights, axis=-1)
#     heatmap = tf.maximum(heatmap, 0)
#     heatmap = heatmap / (tf.reduce_max(heatmap) + tf.keras.backend.epsilon())
#     heatmap = np.asarray(heatmap, dtype=np.float32)

#     # Redimensionnement et application du masque thoracique.
#     heat_img = Image.fromarray(np.uint8(np.clip(heatmap, 0, 1) * 255)).resize((224, 224), Image.Resampling.BICUBIC)
#     heat = np.asarray(heat_img, dtype=np.float32) / 255.0
#     mask = lung_region_mask(224, 224)
#     heat = heat * mask
#     heat = np.clip(heat, 0, 1)

#     # Palette personnalisée : bleu (faible), jaune (intermédiaire), rouge foncé (fort).
#     stops = np.array([[15, 65, 180], [255, 210, 35], [145, 0, 18]], dtype=np.float32)
#     t = np.clip(heat, 0, 1)
#     low = t <= 0.5
#     colors = np.empty((224, 224, 3), dtype=np.float32)
#     a = (t[low] / 0.5)[..., None]
#     b = ((t[~low] - 0.5) / 0.5)[..., None]
#     colors[low] = stops[0] * (1 - a) + stops[1] * a
#     colors[~low] = stops[1] * (1 - b) + stops[2] * b

#     base = np.asarray(resized_image, dtype=np.float32)
#     # Ne colore que les activations significatives à l'intérieur des deux régions pulmonaires.
#     alpha = (np.clip((heat - 0.12) / 0.55, 0, 1) * mask * 0.68)[..., None]
#     overlay = np.clip(base * (1 - alpha) + colors * alpha, 0, 255).astype(np.uint8)
#     probability = float(np.asarray(predictions).reshape(-1)[-1]) if int(predictions.shape[-1]) == 1 else float(pneumonia_score[0].numpy())
#     return resized_image, Image.fromarray(overlay), probability


# def build_medical_pdf(exam_row):
#     """Génère un PDF avec la radiographie originale et la conclusion validée."""
#     from reportlab.lib import colors
#     from reportlab.lib.pagesizes import A4
#     from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
#     from reportlab.lib.units import mm
#     from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, Image as RLImage
#     from reportlab.lib.enums import TA_CENTER

#     if exam_row["status"] != "Validé" or not exam_row["corrected_result"]:
#         raise ValueError("Le rapport PDF est disponible uniquement après validation médicale.")

#     output = io.BytesIO()
#     doc = SimpleDocTemplate(output, pagesize=A4, rightMargin=18*mm, leftMargin=18*mm,
#                             topMargin=16*mm, bottomMargin=16*mm)
#     styles = getSampleStyleSheet()
#     title_style = ParagraphStyle("PulmoVisionTitle", parent=styles["Title"], textColor=colors.HexColor("#12366B"), alignment=TA_CENTER, fontSize=19)
#     small = ParagraphStyle("Small", parent=styles["BodyText"], fontSize=8, leading=11, textColor=colors.HexColor("#52627A"))
#     story = [Paragraph("PULMOVISION AI — RAPPORT D’EXAMEN RADIOLOGIQUE", title_style),
#              Paragraph("Hôpital régional de Thiès · Service de Radiologie", styles["Normal"]), Spacer(1, 8*mm)]

#     doctor_name = "Médecin habilité"
#     with db() as con:
#         if exam_row["validated_by"]:
#             row = con.execute("SELECT full_name FROM users WHERE id=?", (exam_row["validated_by"],)).fetchone()
#             if row:
#                 doctor_name = row["full_name"]

#     data = [
#         ["Référence", f"RA-{exam_row['id']:04d}"],
#         ["Code patient", str(exam_row["patient_code"])],
#         ["Âge / Sexe", f"{exam_row['patient_age'] or 'Non renseigné'} / {exam_row['patient_sex'] or 'Non renseigné'}"],
#         ["Date de l'analyse", str(exam_row["created_at"])],
#         ["Résultat IA", str(exam_row["ai_result"])],
#         ["Confiance IA", f"{(exam_row['probability'] or 0)*100:.1f}%"],
#         ["Conclusion médicale validée", str(exam_row["corrected_result"])],
#         ["Médecin validateur", doctor_name],
#         ["Date de validation", str(exam_row["validated_at"] or "Non renseignée")],
#         ["Commentaire médical", str(exam_row["doctor_comment"] or "Aucun commentaire")],
#     ]
#     table = Table(data, colWidths=[53*mm, 115*mm])
#     table.setStyle(TableStyle([
#         ("BACKGROUND", (0,0), (0,-1), colors.HexColor("#EAF2FF")),
#         ("TEXTCOLOR", (0,0), (0,-1), colors.HexColor("#12366B")),
#         ("GRID", (0,0), (-1,-1), 0.4, colors.HexColor("#D5E1F0")),
#         ("VALIGN", (0,0), (-1,-1), "TOP"),
#         ("LEFTPADDING", (0,0), (-1,-1), 7), ("RIGHTPADDING", (0,0), (-1,-1), 7),
#         ("TOPPADDING", (0,0), (-1,-1), 6), ("BOTTOMPADDING", (0,0), (-1,-1), 6),
#     ]))
#     story += [table, Spacer(1, 7*mm), Paragraph("Radiographie thoracique associée à l’examen", styles["Heading2"])]
#     original = image_from_blob(exam_row["image_blob"])
#     if original:
#         image_buffer = io.BytesIO()
#         original.save(image_buffer, format="PNG")
#         image_buffer.seek(0)
#         story.append(RLImage(image_buffer, width=105*mm, height=75*mm, kind="proportional"))
#     story += [Spacer(1, 5*mm), Paragraph("Document généré par PULMOVISION AI. La conclusion ci-dessus correspond à la validation enregistrée par le médecin. Ce document ne remplace pas le dossier médical officiel ni la signature réglementaire requise.", small)]
#     doc.build(story)
#     output.seek(0)
#     return output.getvalue()


# def create_exam(patient_code, age, sex, filename, blob, result, probability):
#     with db() as con:
#         con.execute("""INSERT INTO exams(patient_code,patient_age,patient_sex,image_name,image_blob,
#             ai_result,probability,status,created_by,created_at)
#             VALUES(?,?,?,?,?,?,?,?,?,?)""",
#             (patient_code, age, sex, filename, blob, result, probability, "À valider",
#              USER["id"], datetime.now().isoformat(timespec="seconds")))
#     audit("Nouvelle analyse", f"Patient {patient_code} - {result}")

# def status_badge(status):
#     colors = {"À valider":"#fff1d6","Validé":"#d9fbe9","À revoir":"#fff3c4","Rejeté":"#ffe0e0"}
#     return f"<span style='background:{colors.get(status,'#edf2f7')};padding:5px 10px;border-radius:20px;font-weight:700;font-size:12px'>{status}</span>"

# def exam_dataframe(rows):
#     data = []
#     for r in rows:
#         data.append({
#             "ID": f"RA-{r['id']:04d}", "Patient": r["patient_code"],
#             "Résultat IA": r["ai_result"] or "Non disponible",
#             "Confiance": f"{(r['probability'] or 0)*100:.1f}%",
#             "Statut": r["status"], "Créé le": r["created_at"][:16].replace("T"," ")
#         })
#     return pd.DataFrame(data)

# # --------------------------- SIDEBAR ---------------------------
# with st.sidebar:
#     st.markdown("## 🫁 PULMOVISION AI")
#     if PROFILE_PATH.exists():
#         st.image(str(PROFILE_PATH), width=82)
#     st.markdown(f"**{USER['full_name']}**")
#     st.caption(f"Rôle : {ROLE}")
#     st.divider()

#     pages = ["Accueil", "Analyse patient", "Validation médicale", "Galerie", "Performance"]
#     if can_medical_records() or is_admin():
#         pages += ["Dossiers & rapports", "Historique médical"]
#     if is_admin():
#         pages += ["Utilisateurs", "Journal d'audit", "Paramètres"]

#     page = st.radio("NAVIGATION", pages, label_visibility="collapsed")
#     if st.session_state.get("quick_page") in pages:
#         page = st.session_state.pop("quick_page")
#     st.divider()
#     st.markdown("🔐 **Accès sécurisé**")
#     st.caption("Les permissions sont appliquées selon votre rôle.")
#     if st.button("Déconnexion", use_container_width=True):
#         audit("Déconnexion", "Fermeture de session")
#         del st.session_state["user"]
#         st.rerun()

# # --------------------------- TOP HEADER ---------------------------
# h1, h2, h3 = st.columns([1.15, 3.7, 1.5], vertical_alignment="center")
# with h1:
#     st.markdown("<div style='font-size:13px;font-weight:800;color:#dcecff'>✚ HÔPITAL RÉGIONAL DE THIÈS<br><span style='font-size:11px;color:#7fbaff'>SERVICE DE RADIOLOGIE</span></div>", unsafe_allow_html=True)
# with h2:
#     st.markdown("<div style='font-size:25px;font-weight:900;letter-spacing:1px;color:#fff'>🫁 PULMO<span style='color:#16c8ff'>VISION</span> AI</div><div style='font-size:12px;color:#b8d4ff'>Plateforme intelligente d’analyse des radiographies thoraciques</div>", unsafe_allow_html=True)
# with h3:
#     st.markdown(f"<div style='text-align:right;color:#37e6ad;font-weight:800'>● SYSTÈME OPÉRATIONNEL</div><div style='text-align:right;color:#d7e6ff;font-size:12px'>{USER['full_name']} · {ROLE}</div>", unsafe_allow_html=True)
# st.markdown("<div style='height:1px;background:linear-gradient(90deg,transparent,#168dff,#7a43ff,transparent);margin:10px 0 18px'></div>", unsafe_allow_html=True)

# # --------------------------- PAGES ---------------------------
# if page == "Accueil":
#     st.markdown("""<div class="hero">
#       <div style="font-weight:800;color:#5bdcff;font-size:12px;letter-spacing:1.2px">✦ INTELLIGENCE ARTIFICIELLE · IMAGERIE THORACIQUE</div>
#       <h1>Centre de pilotage PULMOVISION AI</h1>
#       <p>Analyse assistée des radiographies · Explicabilité Grad-CAM · Validation médicale · Traçabilité des examens</p>
#     </div>""", unsafe_allow_html=True)

#     rows = get_exams("WHERE created_by=?", (USER["id"],)) if ROLE == "Opérateur" else get_exams()
#     total = len(rows)
#     pending = sum(r["status"] == "À valider" for r in rows)
#     validated = sum(r["status"] == "Validé" for r in rows)
#     pneumonia = sum(r["ai_result"] == "PNEUMONIA" for r in rows)
#     avg_conf = np.mean([r["probability"] for r in rows if r["probability"] is not None]) if rows else 0

#     k1,k2,k3,k4,k5 = st.columns(5)
#     with k1: metric_card("Examens enregistrés", total, "Total des dossiers", "🩻")
#     with k2: metric_card("Analyses IA", total, "Prédictions effectuées", "✦")
#     with k3: metric_card("Validations médicales", validated, "Décisions enregistrées", "✓")
#     with k4: metric_card("Résultats PNEUMONIA", pneumonia, "À confirmer par le médecin", "🫁")
#     with k5: metric_card("Examens en attente", pending, "File de validation", "◷")

#     left, center, right = st.columns([1.0,1.25,1.0], gap="medium")
#     latest = rows[0] if rows else None
#     with left:
#         st.markdown("<div class='panel'><h3>🧭 Parcours d’analyse</h3>", unsafe_allow_html=True)
#         for n, label in [("01","Importation de l’image"),("02","Prétraitement 224 × 224"),("03","Prédiction VGG16"),("04","Explication Grad-CAM"),("05","Validation médicale")]:
#             st.markdown(f"<div style='padding:9px 4px;border-bottom:1px solid #173b6c'><span style='color:#37d9ff;font-weight:900'>{n}</span> &nbsp; <span style='color:#edf5ff'>{label}</span></div>", unsafe_allow_html=True)
#         st.markdown("</div>", unsafe_allow_html=True)
#         if st.button("＋ Nouvelle analyse", type="primary", use_container_width=True):
#             st.session_state["quick_page"] = "Analyse patient"
#             st.rerun()

#     with center:
#         st.markdown("<div class='panel'><h3>🩻 Dernier examen analysé</h3>", unsafe_allow_html=True)
#         if latest:
#             latest_image = image_from_blob(latest["image_blob"])
#             if latest_image:
#                 st.image(latest_image, caption=f"Radiographie originale · {latest['patient_code']}", use_container_width=True)
#                 if latest["ai_result"] == "PNEUMONIA":
#                     try:
#                         _, latest_cam, _ = create_lung_gradcam(latest_image, "PNEUMONIA")
#                         st.image(latest_cam, caption="Carte d’activation Grad-CAM", use_container_width=True)
#                     except Exception as exc:
#                         st.caption(f"Grad-CAM indisponible : {exc}")
#             st.markdown(f"**Résultat IA :** `{latest['ai_result'] or 'Non disponible'}`")
#             st.markdown(f"**Confiance indicative :** {((latest['probability'] or 0)*100):.1f}%")
#             st.markdown(f"**Statut :** {status_badge(latest['status'])}", unsafe_allow_html=True)
#         else:
#             st.markdown("<div style='padding:45px 10px;text-align:center;color:#a9c9f5'>🫁<br><br>Aucun examen disponible.<br>Importez une radiographie pour démarrer.</div>", unsafe_allow_html=True)
#         st.markdown("</div>", unsafe_allow_html=True)

#     with right:
#         st.markdown("<div class='panel'><h3>📊 Indicateurs de suivi</h3>", unsafe_allow_html=True)
#         st.metric("Confiance moyenne IA", f"{avg_conf*100:.1f}%")
#         st.metric("Examens à valider", pending)
#         st.metric("Examens validés", validated)
#         st.markdown("<div style='color:#7ebdff;font-size:12px'>Ces indicateurs décrivent l’activité enregistrée, pas une performance clinique certifiée.</div></div>", unsafe_allow_html=True)

#     st.markdown("### Espaces de travail par rôle")
#     r1, r2, r3 = st.columns(3, gap="medium")
#     with r1:
#         st.markdown("<div class='role-card' style='border-color:#814cff;background:linear-gradient(145deg,#25135c,#0b2048)'><h4>🛡️ Espace Administrateur</h4><p>Gestion des utilisateurs et des rôles</p><p>Configuration et supervision</p><p>Journal d’activité et audit</p></div>", unsafe_allow_html=True)
#         if is_admin() and st.button("Accéder à l’administration", key="admin_access", use_container_width=True):
#             st.session_state["quick_page"] = "Utilisateurs"
#             st.rerun()
#     with r2:
#         st.markdown("<div class='role-card' style='border-color:#00c99a;background:linear-gradient(145deg,#073f49,#0b2048)'><h4>🩺 Espace Médecin / Radiologue</h4><p>Examiner les prédictions et les cartes Grad-CAM</p><p>Valider, corriger ou rejeter</p><p>Générer les rapports PDF</p></div>", unsafe_allow_html=True)
#         if can_validate() and st.button("Accéder à la validation", key="doctor_access", use_container_width=True):
#             st.session_state["quick_page"] = "Validation médicale"
#             st.rerun()
#     with r3:
#         st.markdown("<div class='role-card' style='border-color:#168dff;background:linear-gradient(145deg,#092e68,#0b2048)'><h4>👤 Espace Opérateur</h4><p>Enregistrer les patients et importer les images</p><p>Lancer une analyse IA</p><p>Suivre l’état des examens</p></div>", unsafe_allow_html=True)
#         if ROLE == "Opérateur" and st.button("Accéder à l’analyse", key="operator_access", use_container_width=True):
#             st.session_state["quick_page"] = "Analyse patient"
#             st.rerun()

#     st.markdown("### Activité récente")
#     if rows:
#         st.dataframe(exam_dataframe(rows[:8]), use_container_width=True, hide_index=True)
#     else:
#         st.info("Aucune analyse pour le moment. Commencez par importer une radiographie.")
# elif page == "Analyse patient":
#     st.title("🩻 Analyse d'un patient")
#     st.caption("Importez une radiographie thoracique. Le modèle VGG16 doit être présent dans le projet.")
#     with st.form("new_exam_form"):
#         c1, c2, c3 = st.columns(3)
#         with c1: patient_code = st.text_input("Code patient *", placeholder="Ex. PAT-0001")
#         with c2: age = st.number_input("Âge", min_value=0, max_value=120, value=30)
#         with c3: sex = st.selectbox("Sexe", ["Non renseigné","Femme","Homme"])
#         uploaded = st.file_uploader("Radiographie thoracique", type=["png","jpg","jpeg"])
#         submit = st.form_submit_button("Lancer l'analyse IA", type="primary", use_container_width=True)
#     if submit:
#         if not patient_code.strip() or uploaded is None:
#             st.error("Veuillez renseigner le code patient et importer une image.")
#         else:
#             pil = Image.open(uploaded).convert("RGB")
#             with st.spinner("Analyse de la radiographie en cours..."):
#                 label, confidence, error = predict_xray(pil)
#             if error:
#                 st.error(error)
#                 st.info("Placez votre modèle entraîné dans le dossier du projet. L'application ne simulera pas de prédiction.")
#             else:
#                 buffer = io.BytesIO()
#                 pil.save(buffer, format="JPEG", quality=92)
#                 create_exam(patient_code.strip(), int(age), sex, uploaded.name, buffer.getvalue(), label, confidence)
#                 st.session_state["last_exam_result"] = (label, confidence, pil)
#                 st.success("Analyse terminée et enregistrée. Elle attend une validation médicale.")
#     if "last_exam_result" in st.session_state:
#         label, confidence, pil = st.session_state["last_exam_result"]
#         x, y = st.columns([1,1])
#         with x: st.image(pil, caption="Radiographie analysée", use_container_width=True)
#         with y:
#             if label == "PNEUMONIA":
#                 st.error("Résultat IA : PNEUMONIA")
#                 try:
#                     cam_base, cam_overlay, cam_probability = create_lung_gradcam(pil, "PNEUMONIA")
#                     st.image(
#                         cam_overlay,
#                         caption="Grad-CAM — activations du modèle dans une région thoracique approximative",
#                         use_container_width=True
#                     )
#                     st.markdown(
#                         "<div style='display:flex;gap:14px;align-items:center;flex-wrap:wrap;font-size:13px'>"
#                         "<span>🔵 Bleu : activation faible</span>"
#                         "<span>🟡 Jaune : activation intermédiaire</span>"
#                         "<span style='color:#910012;font-weight:700'>🟥 Rouge foncé : activation forte</span>"
#                         "</div>",
#                         unsafe_allow_html=True
#                     )
#                     st.caption(
#                         "La carte met en évidence les régions ayant contribué à la prédiction. "
#                         "Le masque thoracique est approximatif : il ne constitue pas une segmentation anatomique des poumons."
#                     )
#                 except Exception as cam_error:
#                     st.warning(f"Visualisation Grad-CAM indisponible : {cam_error}")
#             else:
#                 st.success("Résultat IA : NORMAL")
#             st.metric("Confiance du modèle", f"{confidence*100:.1f}%")
#             st.warning("Résultat algorithmique à interpréter et confirmer par un médecin. Ne pas utiliser seul pour une décision clinique.")

# elif page == "Validation médicale":
#     if not can_validate():
#         st.error("Accès réservé au rôle Radiologue / Médecin.")
#         st.stop()
#     st.title("🛡️ Validation médicale")
#     st.caption("Le médecin examine le résultat IA et consigne sa décision.")
#     rows = get_exams("WHERE status='À valider'")
#     if not rows:
#         st.success("Aucune analyse en attente.")
#     for r in rows:
#         with st.expander(f"RA-{r['id']:04d} · {r['patient_code']} · {r['ai_result']} · {r['created_at'][:16]}"):
#             col1, col2 = st.columns([1,1.2])
#             with col1:
#                 im = image_from_blob(r["image_blob"])
#                 if im:
#                     st.image(im, caption="Radiographie originale", use_container_width=True)
#                     if r["ai_result"] == "PNEUMONIA":
#                         try:
#                             original_cam, overlay_cam, cam_probability = create_lung_gradcam(im, "PNEUMONIA")
#                             st.image(overlay_cam, caption="Grad-CAM — activations du modèle dans la région thoracique", use_container_width=True)
#                             st.markdown(
#                                 "<div style='display:flex;gap:14px;flex-wrap:wrap;font-size:13px'>"
#                                 "<span>🔵 Bleu : activation faible</span>"
#                                 "<span>🟡 Jaune : activation intermédiaire</span>"
#                                 "<span style='color:#910012;font-weight:700'>🟥 Rouge foncé : activation forte</span>"
#                                 "</div>", unsafe_allow_html=True
#                             )
#                             st.caption("Grad-CAM visualise les activations associées à la prédiction, pas une lésion confirmée. La région thoracique utilisée est un masque elliptique approximatif, pas une segmentation anatomique des poumons.")
#                         except Exception as cam_error:
#                             st.warning(f"Grad-CAM indisponible : {cam_error}")
#             with col2:
#                 st.write(f"**Résultat IA :** {r['ai_result']}")
#                 st.write(f"**Confiance IA :** {(r['probability'] or 0)*100:.1f}%")
#                 corrected = st.selectbox("Conclusion médicale", ["NORMAL","PNEUMONIA","Indéterminé"], key=f"corr_{r['id']}")
#                 comment = st.text_area("Commentaire du médecin", key=f"comment_{r['id']}")
#                 action = st.radio("Décision", ["Valider","À revoir","Rejeter"], horizontal=True, key=f"action_{r['id']}")
#                 if st.button("Enregistrer la décision", key=f"save_{r['id']}", type="primary"):
#                     status = {"Valider":"Validé","À revoir":"À revoir","Rejeter":"Rejeté"}[action]
#                     with db() as con:
#                         con.execute("""UPDATE exams SET status=?,doctor_comment=?,corrected_result=?,
#                             validated_by=?,validated_at=? WHERE id=?""",
#                             (status, comment, corrected, USER["id"], datetime.now().isoformat(timespec="seconds"), r["id"]))
#                     audit("Validation médicale", f"RA-{r['id']} : {status} / {corrected}")
#                     st.success("Décision médicale enregistrée.")
#                     st.rerun()

# elif page == "Galerie":
#     st.title("🖼️ Galerie des radiographies")
#     if ROLE == "Opérateur":
#         rows = get_exams("WHERE created_by=?", (USER["id"],))
#     elif ROLE == "Radiologue / Médecin":
#         rows = get_exams()
#     else:
#         rows = []
#     if not rows:
#         st.info("Aucune image enregistrée.")
#     else:
#         search = st.text_input("Rechercher par code patient")
#         filtered = [r for r in rows if search.lower() in r["patient_code"].lower()]
#         for r in filtered:
#             with st.expander(f"{r['patient_code']} · {r['ai_result']} · {r['status']}"):
#                 im = image_from_blob(r["image_blob"])
#                 if im: st.image(im, width=480)
#                 st.write(f"Statut : {r['status']} | Créé le : {r['created_at'][:16]}")

# elif page == "Performance":
#     st.title("📊 Performance de la plateforme")
#     rows = get_exams("WHERE created_by=?", (USER["id"],)) if ROLE == "Opérateur" else get_exams()
#     if rows:
#         df = pd.DataFrame([dict(r) for r in rows])
#         c1, c2 = st.columns(2)
#         with c1:
#             st.subheader("Répartition des résultats IA")
#             st.bar_chart(df["ai_result"].fillna("Inconnu").value_counts())
#         with c2:
#             st.subheader("Statut des examens")
#             st.bar_chart(df["status"].value_counts())
#         st.metric("Nombre total d'examens", len(df))
#         st.caption("Ces statistiques décrivent l'activité enregistrée, pas la performance clinique du modèle.")
#     else:
#         st.info("Les graphiques apparaîtront après les premières analyses.")

# elif page == "Dossiers & rapports":
#     if not (can_medical_records() or is_admin()):
#         st.error("Accès réservé aux médecins habilités et administrateurs.")
#         st.stop()
#     st.title("📁 Dossiers médicaux & rapports")
#     rows = get_exams()
#     if rows:
#         df = exam_dataframe(rows)
#         st.dataframe(df, use_container_width=True, hide_index=True)
#         selected = st.selectbox("Choisir un examen", [r["id"] for r in rows],
#                                 format_func=lambda x: f"RA-{x:04d} · {next(r['patient_code'] for r in rows if r['id']==x)}")
#         r = next(r for r in rows if r["id"] == selected)
#         st.markdown("#### Détail du dossier")
#         col1, col2 = st.columns(2)
#         with col1:
#             im = image_from_blob(r["image_blob"])
#             if im: st.image(im, use_container_width=True)
#         with col2:
#             st.write(f"**Patient :** {r['patient_code']}")
#             st.write(f"**Résultat IA :** {r['ai_result']}")
#             st.write(f"**Conclusion médicale :** {r['corrected_result'] or 'Non renseignée'}")
#             st.write(f"**Statut :** {r['status']}")
#             st.write(f"**Commentaire :** {r['doctor_comment'] or 'Aucun'}")
#             if r["status"] == "Validé":
#                 try:
#                     pdf_bytes = build_medical_pdf(r)
#                     st.download_button(
#                         "📄 Télécharger le rapport médical PDF",
#                         data=pdf_bytes,
#                         file_name=f"PULMOVISION AI_Rapport_RA_{r['id']:04d}.pdf",
#                         mime="application/pdf",
#                         type="primary",
#                     )
#                 except Exception as pdf_error:
#                     st.error(f"Impossible de générer le PDF : {pdf_error}")
#             else:
#                 st.info("Le rapport PDF sera disponible après validation par le médecin.")
#     else:
#         st.info("Aucun dossier disponible.")

# elif page == "Historique médical":
#     if not (can_medical_records() or is_admin()):
#         st.error("Accès réservé aux médecins habilités et administrateurs.")
#         st.stop()
#     st.title("🕘 Historique médical")
#     rows = get_exams()
#     if rows:
#         st.dataframe(exam_dataframe(rows), use_container_width=True, hide_index=True)
#     else:
#         st.info("Aucun historique disponible.")

# elif page == "Utilisateurs":
#     if not is_admin():
#         st.error("Accès réservé à l'administrateur.")
#         st.stop()
#     st.title("👥 Gestion des utilisateurs")
#     st.subheader("Créer un compte")
#     with st.form("create_user"):
#         c1,c2 = st.columns(2)
#         with c1:
#             new_username = st.text_input("Identifiant")
#             full_name = st.text_input("Nom complet")
#         with c2:
#             new_role = st.selectbox("Rôle", ROLES)
#             new_password = st.text_input("Mot de passe temporaire", type="password")
#         create = st.form_submit_button("Créer l'utilisateur", type="primary")
#     if create:
#         if not new_username.strip() or not full_name.strip() or len(new_password) < 10:
#             st.error("Renseignez tous les champs. Le mot de passe doit contenir au moins 10 caractères.")
#         else:
#             try:
#                 with db() as con:
#                     con.execute("INSERT INTO users(username,full_name,role,password_hash,active,created_at) VALUES(?,?,?,?,1,?)",
#                         (new_username.strip(),full_name.strip(),new_role,hash_password(new_password),datetime.now().isoformat(timespec="seconds")))
#                 audit("Création utilisateur", f"{new_username} / {new_role}")
#                 st.success("Compte créé.")
#                 st.rerun()
#             except sqlite3.IntegrityError:
#                 st.error("Cet identifiant existe déjà.")
#     st.subheader("Comptes existants")
#     users = all_users()
#     st.dataframe(users, use_container_width=True, hide_index=True)
#     st.caption("Pour désactiver ou réactiver un compte, sélectionnez son identifiant ci-dessous.")
#     if not users.empty:
#         uid = st.selectbox("Utilisateur", users["id"].tolist())
#         selected_user = users[users["id"] == uid].iloc[0]
#         new_active = st.toggle("Compte actif", value=bool(selected_user["active"]), key=f"active_{uid}")
#         if st.button("Enregistrer le statut"):
#             with db() as con:
#                 con.execute("UPDATE users SET active=? WHERE id=?", (int(new_active), int(uid)))
#             audit("Modification utilisateur", f"ID {uid} actif={new_active}")
#             st.success("Statut mis à jour.")
#             st.rerun()

# elif page == "Journal d'audit":
#     if not is_admin():
#         st.error("Accès réservé à l'administrateur.")
#         st.stop()
#     st.title("🧾 Journal d'audit")
#     with db() as con:
#         logs = pd.read_sql_query("SELECT username,action,details,created_at FROM audit ORDER BY id DESC LIMIT 500", con)
#     st.dataframe(logs, use_container_width=True, hide_index=True)

# elif page == "Paramètres":
#     if not is_admin():
#         st.error("Accès réservé à l'administrateur.")
#         st.stop()
#     st.title("⚙️ Paramètres de la plateforme")
#     st.write("**Base de données :** SQLite locale")
#     model_path = find_model()
#     st.write(f"**Modèle IA :** {model_path.name if model_path else 'Non installé'}")
#     st.write("**Architecture attendue :** VGG16, entrée 224×224×3, sortie sigmoid binaire.")
#     st.warning("Avant déploiement hospitalier, remplacez SQLite local par une base sécurisée, activez HTTPS/MFA et configurez les sauvegardes.")

# # --------------------------- FOOTER ---------------------------
# st.divider()
# st.caption("PULMOVISION AI · Aide à la décision radiologique · Une sortie IA ne remplace jamais l'interprétation et la validation d'un professionnel de santé.")
# ============================================================
# PULMOVISION AI - Plateforme intelligente de radiologie
# Streamlit + SQLite + RBAC + VGG16 (NORMAL / PNEUMONIA)
# ============================================================
# IMPORTANT:
# - Application de démonstration / aide à la décision.
# - Une prédiction IA ne constitue PAS un diagnostic médical.
# - En production: HTTPS, SSO/MFA, stockage chiffré, sauvegardes,
#   contrôle d'accès serveur, conformité réglementaire et audit.
# ============================================================
# Fin
# from __future__ import annotations

# import os
# import base64
# import io
# import sqlite3
# import hashlib
# import secrets
# import hmac
# import json
# from datetime import datetime
# from pathlib import Path
# from typing import Optional

# import numpy as np
# import pandas as pd
# import streamlit as st
# from PIL import Image, ImageEnhance, ImageOps, ImageFilter

# # --------------------------- CONFIGURATION ---------------------------
# APP_DIR = Path(__file__).parent
# ASSET_DIR = APP_DIR / "assets"
# DB_PATH = APP_DIR / "pulmovision_ai.db"
# MODEL_CANDIDATES = [
#     APP_DIR / "RadiologyAI_VGG16.keras",
#     APP_DIR / "artifacts" / "RadiologyAI_VGG16.keras",
#     APP_DIR / "modele_vgg16.keras",
#     APP_DIR / "artifacts" / "model.keras",
#     APP_DIR / "artifacts" / "modele_vgg16.keras",
# ]
# LUNG_MODEL_CANDIDATES = [
#     APP_DIR / "artifacts" / "lung_unet.keras",
#     APP_DIR / "lung_unet.keras",
# ]
# PROFILE_PATH = ASSET_DIR / "profil_medecin.png"
# HERO_PATH = ASSET_DIR / "hero_poumon.jpg"

# st.set_page_config(
#     page_title="PULMOVISION AI | Intelligent Chest Imaging",
#     page_icon="🫁",
#     layout="wide",
#     initial_sidebar_state="expanded",
# )

# ROLES = ["Administrateur", "Radiologue / Médecin", "Opérateur"]
# STATUSES = ["À valider", "Validé", "À revoir", "Rejeté"]

# # --------------------------- STYLE ---------------------------
# st.markdown("""
# <style>
# @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700;800&display=swap');
# :root{--bg:#06142f;--panel:#0b2148;--line:#174b91;--cyan:#16c8ff;--blue:#176bff;--violet:#743cff;--green:#00d99a}
# html,body,[class*="css"]{font-family:'DM Sans',sans-serif}
# .stApp{background:radial-gradient(ellipse at 72% 0%,#102c66 0%,#071a3a 43%,#040d20 100%);color:#f3f7ff}
# [data-testid="stHeader"],[data-testid="stToolbar"]{background:rgba(4,13,32,.98)!important;color:white!important}
# [data-testid="stHeader"]{height:2.7rem!important;z-index:999}
# [data-testid="stAppViewBlockContainer"],section.main>div.block-container,.block-container{padding-top:3.65rem!important;padding-bottom:1.4rem!important;max-width:1900px}
# h1,h2,h3,h4{color:#f4f8ff!important;letter-spacing:-.35px}
# p,label,[data-testid="stCaptionContainer"]{color:#d4e2fb}
# [data-testid="stSidebar"]{background:linear-gradient(180deg,#06132c 0%,#081e43 100%);border-right:1px solid #14539a}
# [data-testid="stSidebar"] *{color:#edf5ff!important}
# [data-testid="stSidebar"] .stButton button{background:linear-gradient(110deg,#172f67,#0b2857);color:white;border:1px solid rgba(90,160,255,.3);border-radius:12px;font-weight:700;min-height:42px}
# [data-testid="stSidebar"] .stButton button:hover{background:linear-gradient(110deg,#713cff,#087cff);border-color:#5caeff}
# .hero{border-radius:18px;padding:20px 24px;color:white;background:linear-gradient(110deg,rgba(9,36,82,.98),rgba(16,65,130,.78),rgba(15,35,84,.96));border:1px solid #1878d8;box-shadow:0 0 24px rgba(0,144,255,.18),inset 0 0 30px rgba(39,112,255,.08);margin:2px 0 12px}
# .hero h1{font-size:clamp(24px,2.7vw,36px);line-height:1.12;margin:8px 0;color:white!important}
# .hero p{font-size:14px;color:#c9ddff;margin-bottom:0}
# .kpi{background:linear-gradient(145deg,#102c5a,#091b3b);border:1px solid #1c5eaa;border-radius:15px;padding:12px 14px;box-shadow:0 7px 22px rgba(0,0,0,.2);min-height:96px}
# .kpi-label{font-size:12px;color:#a9c8f5;font-weight:700}.kpi-value{font-size:27px;color:white;font-weight:800;margin-top:4px}.kpi-note{font-size:11px;color:#39e6b0}
# .panel,.role-card{background:linear-gradient(145deg,#0d2854,#081a39);border:1px solid #1b579d;border-radius:16px;padding:14px;box-shadow:0 7px 22px rgba(0,0,0,.2)}
# .role-card{height:100%;min-height:165px}.role-card h4{margin-top:0;color:white!important}
# div.stButton>button[kind="primary"],.stDownloadButton button{background:linear-gradient(100deg,#6535ff,#087dff);border:1px solid #4c9eff;border-radius:12px;color:white;font-weight:800}
# .stButton button,.stDownloadButton button{border-radius:11px}
# .stTextInput input,.stNumberInput input,.stTextArea textarea,[data-baseweb="select"]>div{background:#071a38!important;color:#f4f8ff!important;border:1px solid #28558d!important;border-radius:10px!important}
# [data-testid="stFileUploader"] section{background:#071a38;border:1px dashed #3985d5;border-radius:13px}
# [data-testid="stMetric"]{background:linear-gradient(145deg,#102b56,#091b39);border:1px solid #1b579d;padding:12px;border-radius:14px}
# [data-testid="stMetric"] *{color:white!important}
# [data-testid="stExpander"]{background:#0a2045;border:1px solid #1b579d;border-radius:12px}
# .gradcam-frame{background:#06142f;border:1px solid #2787ff;border-radius:13px;padding:8px;box-shadow:0 0 16px rgba(0,110,255,.22)}
# .gradcam-label{font-size:11px;font-weight:800;letter-spacing:.6px;text-align:center;color:#c8dcff;padding:3px 0 7px}

# /* ---------- Paire Radiographie / Grad-CAM (style identique à la maquette) ---------- */
# .cam-pair{display:grid;grid-template-columns:1fr 1fr;gap:12px;width:100%}
# .cam-card{position:relative;background:#06142f;border:1.5px solid #2f7dff;border-radius:14px;
#   padding:36px 8px 8px;box-shadow:0 0 18px rgba(0,120,255,.30),inset 0 0 14px rgba(20,80,200,.15)}
# .cam-card img{width:100%;display:block;border-radius:9px;aspect-ratio:1/1;object-fit:cover}
# .cam-pill{position:absolute;top:8px;left:50%;transform:translateX(-50%);white-space:nowrap;
#   font-size:11px;font-weight:800;color:#fff;padding:4px 16px;border-radius:9px;letter-spacing:.2px;z-index:3}
# .cam-pill.orig{background:linear-gradient(100deg,#1c5fd1,#2a8cff);border:1px solid #6db3ff}
# .cam-pill.heat{background:linear-gradient(100deg,#5a2fd8,#8a4dff);border:1px solid #b99aff}
# .cam-side{position:absolute;top:44px;left:16px;color:#fff;font-weight:800;font-size:13px;
#   text-shadow:0 0 6px #000;z-index:2}
# .cam-expand{position:absolute;right:16px;bottom:16px;width:24px;height:24px;border-radius:7px;
#   background:rgba(8,28,64,.85);border:1px solid #4aa0ff;color:#fff;font-size:13px;
#   display:flex;align-items:center;justify-content:center;z-index:2}
# .cam-legend{display:flex;gap:14px;flex-wrap:wrap;font-size:12px;margin-top:10px}

# .top-user-area{display:flex;flex-direction:column;align-items:flex-end;gap:6px}
# .top-status{display:flex;align-items:center;gap:7px;color:#37e6ad;font-size:10px;font-weight:900;letter-spacing:.5px}
# .status-light{width:8px;height:8px;border-radius:50%;background:#18e89b;box-shadow:0 0 10px #18e89b}
# .top-user-line{display:flex;align-items:center;gap:10px}
# .alarm-wrap{position:relative;width:34px;height:34px;border:1px solid #2676c9;border-radius:50%;display:flex;align-items:center;justify-content:center;background:linear-gradient(145deg,#102e60,#071a38);box-shadow:0 0 12px #087cff44}
# .alarm-icon{font-size:21px;color:#eaf5ff;line-height:1}
# .alarm-dot{position:absolute;right:-3px;top:-4px;width:15px;height:15px;border-radius:50%;background:#ff365d;color:white;font-size:10px;font-weight:900;display:flex;align-items:center;justify-content:center;border:1px solid #071a38}
# .top-avatar{width:43px;height:43px;object-fit:cover;border-radius:50%;border:2px solid #25baff;box-shadow:0 0 13px #078bff88;display:block}
# .top-avatar-fallback{width:43px;height:43px;border-radius:50%;display:flex;align-items:center;justify-content:center;background:#173c70;border:2px solid #25baff;font-size:22px}
# .top-user-name{display:flex;flex-direction:column;gap:3px;color:#f4f8ff;font-size:11px;white-space:nowrap}
# .top-user-name span{color:#39e6ad;font-size:10px}
# .result-pneumonia{background:linear-gradient(100deg,#510b1b,#a80f2d);border:1px solid #ff4668;color:#fff;border-radius:12px;padding:13px 9px;text-align:center;font-weight:900;font-size:16px;box-shadow:0 0 18px #ff244744;transition:all .2s ease}
# .result-pneumonia:hover{background:linear-gradient(100deg,#861027,#e21b42);box-shadow:0 0 25px #ff244799;transform:translateY(-2px)}
# .result-normal{background:linear-gradient(100deg,#064333,#087d58);border:1px solid #25e6a2;color:#fff;border-radius:12px;padding:13px 9px;text-align:center;font-weight:900;font-size:16px;box-shadow:0 0 18px #00d99a33;transition:all .2s ease}
# .result-normal:hover{background:linear-gradient(100deg,#087c56,#0ab77c);box-shadow:0 0 25px #00d99a88;transform:translateY(-2px)}

# hr{border-color:#1b477e}footer{visibility:hidden}
# </style>
# """, unsafe_allow_html=True)

# # --------------------------- DATABASE ---------------------------
# def db():
#     # timeout + busy_timeout réduisent les erreurs "database is locked".
#     con = sqlite3.connect(DB_PATH, timeout=30, check_same_thread=False)
#     con.row_factory = sqlite3.Row
#     con.execute("PRAGMA busy_timeout = 30000")
#     con.execute("PRAGMA foreign_keys = ON")
#     return con

# def hash_password(password: str, salt: Optional[bytes] = None) -> str:
#     salt = salt or secrets.token_bytes(16)
#     digest = hashlib.pbkdf2_hmac("sha256", password.encode(), salt, 240_000)
#     return salt.hex() + ":" + digest.hex()

# def verify_password(password: str, stored: str) -> bool:
#     try:
#         salt_hex, digest_hex = stored.split(":")
#         candidate = hash_password(password, bytes.fromhex(salt_hex)).split(":")[1]
#         return hmac.compare_digest(candidate, digest_hex)
#     except Exception:
#         return False

# def init_db():
#     """Crée les tables et ajoute les comptes initiaux sans doublons.

#     INSERT OR IGNORE respecte la contrainte UNIQUE sur users.username.
#     La fonction peut donc être rappelée à chaque redémarrage Streamlit.
#     """
#     with db() as con:
#         con.execute("PRAGMA journal_mode = WAL")

#         con.execute("""CREATE TABLE IF NOT EXISTS users(
#             id INTEGER PRIMARY KEY AUTOINCREMENT,
#             username TEXT NOT NULL UNIQUE,
#             full_name TEXT NOT NULL,
#             role TEXT NOT NULL,
#             password_hash TEXT NOT NULL,
#             active INTEGER NOT NULL DEFAULT 1,
#             created_at TEXT NOT NULL
#         )""")

#         con.execute("""CREATE TABLE IF NOT EXISTS exams(
#             id INTEGER PRIMARY KEY AUTOINCREMENT,
#             patient_code TEXT NOT NULL,
#             patient_age INTEGER,
#             patient_sex TEXT,
#             image_name TEXT,
#             image_blob BLOB,
#             ai_result TEXT,
#             probability REAL,
#             status TEXT NOT NULL,
#             doctor_comment TEXT,
#             corrected_result TEXT,
#             created_by INTEGER NOT NULL,
#             validated_by INTEGER,
#             created_at TEXT NOT NULL,
#             validated_at TEXT
#         )""")

#         con.execute("""CREATE TABLE IF NOT EXISTS audit(
#             id INTEGER PRIMARY KEY AUTOINCREMENT,
#             username TEXT,
#             action TEXT NOT NULL,
#             details TEXT,
#             created_at TEXT NOT NULL
#         )""")

#         seed_users = [
#             ("admin", "Administrateur PULMOVISION AI", "Administrateur", "Admin@2026"),
#             ("medecin", "Dr. Radiologue Démonstration", "Radiologue / Médecin", "Medecin@2026"),
#             ("operateur", "Opérateur Démonstration", "Opérateur", "Operateur@2026"),
#         ]

#         now = datetime.now().isoformat(timespec="seconds")
#         for username, fullname, role, password in seed_users:
#             con.execute(
#                 """INSERT OR IGNORE INTO users
#                    (username, full_name, role, password_hash, active, created_at)
#                    VALUES (?, ?, ?, ?, 1, ?)""",
#                 (username, fullname, role, hash_password(password), now),
#             )

# def audit(action: str, details: str = ""):
#     user = st.session_state.get("user", {})
#     with db() as con:
#         con.execute("INSERT INTO audit(username,action,details,created_at) VALUES(?,?,?,?)",
#                     (user.get("username", "system"), action, details, datetime.now().isoformat(timespec="seconds")))

# def get_user(username: str):
#     with db() as con:
#         return con.execute("SELECT * FROM users WHERE username=? AND active=1", (username,)).fetchone()

# def all_users():
#     with db() as con:
#         return pd.read_sql_query("SELECT id,username,full_name,role,active,created_at FROM users ORDER BY id DESC", con)

# def get_exams(where="", params=()):
#     with db() as con:
#         return con.execute(f"SELECT * FROM exams {where} ORDER BY id DESC", params).fetchall()

# def current_role():
#     return st.session_state.user["role"]

# def can_medical_records():
#     # Les dossiers médicaux nominatifs sont réservés au médecin habilité.
#     return current_role() == "Radiologue / Médecin"

# def can_validate():
#     return current_role() == "Radiologue / Médecin"

# def is_admin():
#     return current_role() == "Administrateur"

# init_db()

# # --------------------------- AUTHENTICATION ---------------------------
# def login_screen():
#     left, right = st.columns([1.1, 1], gap="large")
#     with left:
#         # IMPORTANT : chaque bloc HTML est complet dans un seul st.markdown.
#         # Ne pas ouvrir une balise dans un appel et la fermer dans un autre :
#         # cela peut perturber le DOM lors des reruns Streamlit.
#         st.markdown(
#             """
#             <div class="hero">
#               <div style="font-weight:800;color:#078b82">PULMOVISION AI</div>
#               <h1>L’intelligence au service du diagnostic radiologique</h1>
#               <p>Analyse assistée • Validation médicale • Suivi sécurisé des examens</p>
#             </div>
#             """,
#             unsafe_allow_html=True,
#         )
#         if HERO_PATH.exists():
#             st.image(str(HERO_PATH), use_container_width=True)
#     with right:
#         st.markdown("## Connexion à votre espace")
#         st.caption("Connectez-vous avec votre compte professionnel.")
#         with st.form("login_form"):
#             username = st.text_input("Nom d'utilisateur", placeholder="Ex. medecin")
#             password = st.text_input("Mot de passe", type="password")
#             submit = st.form_submit_button("Se connecter", type="primary", use_container_width=True)
#         if submit:
#             user = get_user(username.strip())
#             if user and verify_password(password, user["password_hash"]):
#                 st.session_state.user = dict(user)
#                 audit("Connexion", "Ouverture de session")
#                 st.rerun()
#             st.error("Identifiants incorrects ou compte désactivé.")
#         st.info("Comptes de démonstration disponibles après la première installation :")
#         st.code("admin / Admin@2026\nmedecin / Medecin@2026\noperateur / Operateur@2026")
#         st.warning("Changez immédiatement ces mots de passe avant toute utilisation réelle.")

# if "user" not in st.session_state:
#     login_screen()
#     st.stop()

# USER = st.session_state.user
# ROLE = USER["role"]

# # --------------------------- HELPERS ---------------------------
# def metric_card(label, value, note, icon):
#     st.markdown(f"""<div class="kpi">
#       <div class="kpi-label">{icon} &nbsp; {label}</div>
#       <div class="kpi-value">{value}</div>
#       <div class="kpi-note">{note}</div></div>""", unsafe_allow_html=True)

# def image_from_blob(blob):
#     if not blob:
#         return None
#     try:
#         return Image.open(io.BytesIO(blob)).convert("RGB")
#     except Exception:
#         return None

# def pil_to_b64(img, fmt="JPEG"):
#     buf = io.BytesIO()
#     img.convert("RGB").save(buf, format=fmt, quality=92)
#     return base64.b64encode(buf.getvalue()).decode("ascii")

# def render_gradcam_pair(original, overlay, show_legend=True):
#     """Affiche la paire « Radiographie originale / Localisation (Grad-CAM) »
#     dans deux cadres bleu nuit avec pastilles, lettre R et icône d'agrandissement.

#     Le HTML est volontairement construit sur UNE seule ligne sans indentation :
#     en Markdown, quatre espaces de tête transformeraient le bloc en code brut.
#     """
#     o = pil_to_b64(original.resize((448, 448)))
#     h = pil_to_b64(overlay.resize((448, 448)))
#     html = (
#         "<div class='cam-pair'>"
#         "<div class='cam-card'>"
#         "<div class='cam-pill orig'>Radiographie originale</div>"
#         "<div class='cam-side'>R</div>"
#         f"<img src='data:image/jpeg;base64,{o}' alt='Radiographie originale'>"
#         "<div class='cam-expand'>⤢</div>"
#         "</div>"
#         "<div class='cam-card'>"
#         "<div class='cam-pill heat'>Localisation (Grad-CAM)</div>"
#         "<div class='cam-side'>R</div>"
#         f"<img src='data:image/jpeg;base64,{h}' alt='Localisation Grad-CAM'>"
#         "<div class='cam-expand'>⤢</div>"
#         "</div>"
#         "</div>"
#     )
#     if show_legend:
#         html += (
#             "<div class='cam-legend'>"
#             "<span style='color:#28a5ff'>🔵 Bleu : faible</span>"
#             "<span style='color:#37df8b'>🟢 Vert : intermédiaire</span>"
#             "<span style='color:#ffb52e'>🟡 Jaune/orange : élevée</span>"
#             "<span style='color:#ff5267;font-weight:700'>🟥 Rouge : forte</span>"
#             "</div>"
#         )
#     st.markdown(html, unsafe_allow_html=True)

# @st.cache_resource(show_spinner="Chargement du modèle VGG16...")
# def load_model(path_string):
#     import tensorflow as tf
#     return tf.keras.models.load_model(path_string, compile=False)

# def find_model():
#     for p in MODEL_CANDIDATES:
#         if p.exists():
#             return p
#     return None

# def predict_xray(pil_image):
#     model_path = find_model()
#     if model_path is None:
#         return None, None, "Modèle introuvable. Ajoutez RadiologyAI_VGG16.keras à la racine ou dans artifacts/."
#     try:
#         import tensorflow as tf
#         from tensorflow.keras.applications.vgg16 import preprocess_input
#         model = load_model(str(model_path))
#         img = ImageOps.fit(pil_image.convert("RGB"), (224, 224))
#         arr = np.asarray(img, dtype=np.float32)
#         arr = np.expand_dims(arr, axis=0)
#         arr = preprocess_input(arr)
#         pred = np.asarray(model.predict(arr, verbose=0)).reshape(-1)
#         # Le notebook utilise une sortie sigmoid: 0=NORMAL, 1=PNEUMONIA.
#         probability = float(pred[0])
#         label = "PNEUMONIA" if probability >= 0.5 else "NORMAL"
#         confidence = probability if label == "PNEUMONIA" else 1.0 - probability
#         return label, confidence, None
#     except Exception as exc:
#         return None, None, f"Erreur lors de l'analyse du modèle : {exc}"

# def prepare_vgg_input(pil_image):
#     """Prépare exactement une image 224x224 pour le prétraitement VGG16."""
#     from tensorflow.keras.applications.vgg16 import preprocess_input
#     image = ImageOps.fit(pil_image.convert("RGB"), (224, 224))
#     array = np.asarray(image, dtype=np.float32)[None, ...]
#     return preprocess_input(array), image


# def lung_region_mask(height: int, width: int) -> np.ndarray:
#     """Masque thoracique bilatéral APPROXIMATIF, destiné à réduire les activations hors poumons.

#     Ce masque elliptique n'est pas une segmentation anatomique validée. Pour une
#     localisation clinique précise, remplacer par un U-Net pulmonaire validé.
#     """
#     yy, xx = np.mgrid[0:height, 0:width]
#     x = (xx + 0.5) / width
#     y = (yy + 0.5) / height
#     left = ((x - 0.36) / 0.19) ** 2 + ((y - 0.57) / 0.31) ** 2 <= 1
#     right = ((x - 0.64) / 0.19) ** 2 + ((y - 0.57) / 0.31) ** 2 <= 1
#     mask = (left | right).astype(np.uint8) * 255
#     # Adoucit le bord du masque pour éviter une découpe visuelle brutale.
#     mask_img = Image.fromarray(mask).filter(ImageFilter.GaussianBlur(radius=max(2, width * 0.012)))
#     return np.asarray(mask_img, dtype=np.float32) / 255.0


# @st.cache_resource(show_spinner="Préparation de Grad-CAM...")
# def load_grad_model(model_path: str):
#     """Construit Grad-CAM à partir du VGG16 imbriqué et de sa tête de classification."""
#     import tensorflow as tf
#     from tensorflow.keras import Model, Input
#     trained_model = load_model(model_path)
#     try:
#         vgg_base = trained_model.get_layer("vgg16")
#     except ValueError:
#         candidates = [layer for layer in trained_model.layers if isinstance(layer, tf.keras.Model)]
#         if not candidates:
#             raise ValueError("Base VGG16 imbriquée introuvable dans le modèle.")
#         vgg_base = candidates[0]
#     last_conv = vgg_base.get_layer("block5_conv3")
#     base_position = trained_model.layers.index(vgg_base)
#     head_input = Input(shape=tuple(vgg_base.output.shape[1:]))
#     x = head_input
#     for layer in trained_model.layers[base_position + 1:]:
#         x = layer(x, training=False)
#     head_model = Model(head_input, x, name="pulmovision_classification_head")
#     grad_model = Model(
#         inputs=vgg_base.input,
#         outputs=[last_conv.output, head_model(vgg_base.output)],
#         name="pulmovision_gradcam"
#     )
#     return grad_model


# @st.cache_resource(show_spinner="Chargement du modèle U-Net pulmonaire...")
# def load_lung_unet(model_path: str):
#     """Charge un modèle U-Net pulmonaire déjà entraîné."""
#     import tensorflow as tf
#     return tf.keras.models.load_model(model_path, compile=False)


# def find_lung_model():
#     for candidate in LUNG_MODEL_CANDIDATES:
#         if candidate.exists():
#             return candidate
#     return None


# def predict_lung_mask(pil_image, lung_model, output_size=(224, 224), threshold=0.5):
#     """Prédit le masque pulmonaire avec le prétraitement du script train_lung.py."""
#     image = pil_image.convert("L").resize((256, 256), Image.Resampling.BILINEAR)
#     x = np.asarray(image, dtype=np.float32) / 255.0
#     x = x[None, ..., None]
#     prediction = lung_model.predict(x, verbose=0)[0, ..., 0]
#     mask = (prediction >= threshold).astype(np.uint8) * 255
#     mask_image = Image.fromarray(mask).resize(output_size, Image.Resampling.NEAREST)
#     mask = np.asarray(mask_image, dtype=np.uint8)
#     try:
#         import cv2
#         kernel = np.ones((3, 3), np.uint8)
#         mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
#         mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
#     except ImportError:
#         pass
#     coverage = float((mask > 0).mean())
#     if coverage < 0.08 or coverage > 0.85:
#         raise ValueError(f"Masque U-Net suspect ({coverage:.1%} de l'image).")
#     return mask.astype(np.float32) / 255.0


# def create_lung_gradcam(pil_image, target_class="PNEUMONIA"):
#     """
#     Grad-CAM VGG16 + masque pulmonaire (U-Net si disponible, sinon ellipse bilatérale).
#     Le masque ne modifie jamais les activations calculées : il masque seulement
#     l'affichage de la carte en dehors des champs pulmonaires.
#     Retour : image originale, overlay, score pneumonie, nom du segmentateur.
#     """
#     import tensorflow as tf

#     model_path = find_model()
#     if model_path is None:
#         raise FileNotFoundError("Modèle VGG16 introuvable.")

#     lung_path = find_lung_model()
#     lung_model = load_lung_unet(str(lung_path)) if lung_path is not None else None
#     segmentation_status = (
#         "U-Net" if lung_model is not None
#         else "Masque thoracique approximatif"
#     )

#     grad_model = load_grad_model(str(model_path))
#     input_array, original = prepare_vgg_input(pil_image)

#     # 1. Score de la classe cible et activations de block5_conv3.
#     with tf.GradientTape() as tape:
#         conv_outputs, predictions = grad_model(input_array, training=False)
#         if int(predictions.shape[-1]) == 1:
#             pneumonia_score = predictions[:, 0]
#             class_score = pneumonia_score if target_class == "PNEUMONIA" else 1.0 - pneumonia_score
#         elif int(predictions.shape[-1]) == 2:
#             class_index = 1 if target_class == "PNEUMONIA" else 0
#             class_score = predictions[:, class_index]
#             pneumonia_score = predictions[:, 1]
#         else:
#             raise ValueError("Le modèle doit avoir une sortie sigmoid ou softmax à 2 classes.")

#     # 2. Grad-CAM classique.
#     gradients = tape.gradient(class_score, conv_outputs)
#     if gradients is None:
#         raise ValueError("Gradients indisponibles pour la couche convolutionnelle.")
#     weights = tf.reduce_mean(gradients, axis=(0, 1, 2))
#     cam = tf.reduce_sum(conv_outputs[0] * weights, axis=-1)
#     cam = tf.nn.relu(cam)
#     cam = cam / (tf.reduce_max(cam) + tf.keras.backend.epsilon())
#     cam = np.asarray(cam, dtype=np.float32)

#     # 3. Interpolation bicubique + lissage léger.
#     cam_img = Image.fromarray(np.uint8(np.clip(cam, 0, 1) * 255))
#     cam_img = cam_img.resize((224, 224), Image.Resampling.BICUBIC)
#     cam_img = cam_img.filter(ImageFilter.GaussianBlur(radius=1.25))
#     heat = np.asarray(cam_img, dtype=np.float32) / 255.0

#     # 4. Masque pulmonaire : U-Net si disponible, sinon ellipse bilatérale.
#     if lung_model is not None:
#         lung_mask = predict_lung_mask(pil_image, lung_model, (224, 224), 0.5)
#         lung_values = heat[lung_mask > 0.5]
#         if lung_values.size == 0:
#             raise ValueError("U-Net n'a détecté aucun champ pulmonaire.")
#         segmentation_status = "U-Net"
#     else:
#         lung_mask = lung_region_mask(224, 224)
#         lung_values = heat[lung_mask > 0.5]

#     # 5. Contraste robuste calculé dans la zone pulmonaire.
#     low = float(np.percentile(lung_values, 5))
#     high = float(np.percentile(lung_values, 99.5))
#     heat = np.clip((heat - low) / max(high - low, 1e-6), 0, 1)
#     heat = np.power(heat, 1.15)

#     # 6. Palette de type « jet » : bleu profond -> cyan -> vert -> jaune -> orange -> rouge.
#     palette = np.array([
#         [0, 30, 160], [0, 90, 255], [0, 200, 255],
#         [40, 230, 120], [255, 235, 0], [255, 120, 0], [200, 0, 10]
#     ], dtype=np.float32)
#     scaled = heat * (len(palette) - 1)
#     idx0 = np.floor(scaled).astype(np.int32)
#     idx1 = np.minimum(idx0 + 1, len(palette) - 1)
#     fraction = (scaled - idx0)[..., None]
#     color_map = palette[idx0] * (1 - fraction) + palette[idx1] * fraction

#     # 7. Opacité : voile bleu visible sur tous les poumons, plus dense sur le foyer.
#     alpha = ((0.38 + 0.50 * heat) * lung_mask)[..., None]
#     base = np.asarray(original.convert("RGB"), dtype=np.float32)
#     overlay = np.clip(base * (1 - alpha) + color_map * alpha, 0, 255).astype(np.uint8)

#     probability = (
#         float(predictions.numpy().reshape(-1)[0])
#         if int(predictions.shape[-1]) == 1
#         else float(pneumonia_score[0].numpy())
#     )
#     return original, Image.fromarray(overlay), probability, segmentation_status


# def build_medical_pdf(exam_row):
#     """Génère un PDF avec la radiographie originale et la conclusion validée."""
#     from reportlab.lib import colors
#     from reportlab.lib.pagesizes import A4
#     from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
#     from reportlab.lib.units import mm
#     from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, Image as RLImage
#     from reportlab.lib.enums import TA_CENTER

#     if exam_row["status"] != "Validé" or not exam_row["corrected_result"]:
#         raise ValueError("Le rapport PDF est disponible uniquement après validation médicale.")

#     output = io.BytesIO()
#     doc = SimpleDocTemplate(output, pagesize=A4, rightMargin=18*mm, leftMargin=18*mm,
#                             topMargin=16*mm, bottomMargin=16*mm)
#     styles = getSampleStyleSheet()
#     title_style = ParagraphStyle("PulmoVisionTitle", parent=styles["Title"], textColor=colors.HexColor("#12366B"), alignment=TA_CENTER, fontSize=19)
#     small = ParagraphStyle("Small", parent=styles["BodyText"], fontSize=8, leading=11, textColor=colors.HexColor("#52627A"))
#     story = [Paragraph("PULMOVISION AI — RAPPORT D’EXAMEN RADIOLOGIQUE", title_style),
#              Paragraph("Hôpital régional de Thiès · Service de Radiologie", styles["Normal"]), Spacer(1, 8*mm)]

#     doctor_name = "Médecin habilité"
#     with db() as con:
#         if exam_row["validated_by"]:
#             row = con.execute("SELECT full_name FROM users WHERE id=?", (exam_row["validated_by"],)).fetchone()
#             if row:
#                 doctor_name = row["full_name"]

#     data = [
#         ["Référence", f"RA-{exam_row['id']:04d}"],
#         ["Code patient", str(exam_row["patient_code"])],
#         ["Âge / Sexe", f"{exam_row['patient_age'] or 'Non renseigné'} / {exam_row['patient_sex'] or 'Non renseigné'}"],
#         ["Date de l'analyse", str(exam_row["created_at"])],
#         ["Résultat IA", str(exam_row["ai_result"])],
#         ["Confiance IA", f"{(exam_row['probability'] or 0)*100:.1f}%"],
#         ["Conclusion médicale validée", str(exam_row["corrected_result"])],
#         ["Médecin validateur", doctor_name],
#         ["Date de validation", str(exam_row["validated_at"] or "Non renseignée")],
#         ["Commentaire médical", str(exam_row["doctor_comment"] or "Aucun commentaire")],
#     ]
#     table = Table(data, colWidths=[53*mm, 115*mm])
#     table.setStyle(TableStyle([
#         ("BACKGROUND", (0,0), (0,-1), colors.HexColor("#EAF2FF")),
#         ("TEXTCOLOR", (0,0), (0,-1), colors.HexColor("#12366B")),
#         ("GRID", (0,0), (-1,-1), 0.4, colors.HexColor("#D5E1F0")),
#         ("VALIGN", (0,0), (-1,-1), "TOP"),
#         ("LEFTPADDING", (0,0), (-1,-1), 7), ("RIGHTPADDING", (0,0), (-1,-1), 7),
#         ("TOPPADDING", (0,0), (-1,-1), 6), ("BOTTOMPADDING", (0,0), (-1,-1), 6),
#     ]))
#     story += [table, Spacer(1, 7*mm), Paragraph("Radiographie thoracique associée à l’examen", styles["Heading2"])]
#     original = image_from_blob(exam_row["image_blob"])
#     if original:
#         image_buffer = io.BytesIO()
#         original.save(image_buffer, format="PNG")
#         image_buffer.seek(0)
#         story.append(RLImage(image_buffer, width=105*mm, height=75*mm, kind="proportional"))
#     story += [Spacer(1, 5*mm), Paragraph("Document généré par PULMOVISION AI. La conclusion ci-dessus correspond à la validation enregistrée par le médecin. Ce document ne remplace pas le dossier médical officiel ni la signature réglementaire requise.", small)]
#     doc.build(story)
#     output.seek(0)
#     return output.getvalue()


# def create_exam(patient_code, age, sex, filename, blob, result, probability):
#     with db() as con:
#         con.execute("""INSERT INTO exams(patient_code,patient_age,patient_sex,image_name,image_blob,
#             ai_result,probability,status,created_by,created_at)
#             VALUES(?,?,?,?,?,?,?,?,?,?)""",
#             (patient_code, age, sex, filename, blob, result, probability, "À valider",
#              USER["id"], datetime.now().isoformat(timespec="seconds")))
#     audit("Nouvelle analyse", f"Patient {patient_code} - {result}")

# def status_badge(status):
#     colors = {"À valider":"#fff1d6","Validé":"#d9fbe9","À revoir":"#fff3c4","Rejeté":"#ffe0e0"}
#     return f"<span style='background:{colors.get(status,'#edf2f7')};padding:5px 10px;border-radius:20px;font-weight:700;font-size:12px'>{status}</span>"

# def exam_dataframe(rows):
#     data = []
#     for r in rows:
#         data.append({
#             "ID": f"RA-{r['id']:04d}", "Patient": r["patient_code"],
#             "Résultat IA": r["ai_result"] or "Non disponible",
#             "Confiance": f"{(r['probability'] or 0)*100:.1f}%",
#             "Statut": r["status"], "Créé le": r["created_at"][:16].replace("T"," ")
#         })
#     return pd.DataFrame(data)

# # --------------------------- SIDEBAR ---------------------------
# with st.sidebar:
#     st.markdown("## 🫁 PULMOVISION AI")
#     if PROFILE_PATH.exists():
#         st.image(str(PROFILE_PATH), width=82)
#     st.markdown(f"**{USER['full_name']}**")
#     st.caption(f"Rôle : {ROLE}")
#     st.divider()

#     pages = ["Accueil", "Analyse patient", "Validation médicale", "Galerie", "Performance"]
#     if can_medical_records() or is_admin():
#         pages += ["Dossiers & rapports", "Historique médical"]
#     if is_admin():
#         pages += ["Utilisateurs", "Journal d'audit", "Paramètres"]

#     if "active_page" not in st.session_state or st.session_state["active_page"] not in pages:
#         st.session_state["active_page"] = "Accueil"
#     if st.session_state.get("quick_page") in pages:
#         st.session_state["active_page"] = st.session_state.pop("quick_page")
#     page = st.radio("NAVIGATION", pages, key="active_page", label_visibility="collapsed")
#     if st.session_state.get("quick_page") in pages:
#         page = st.session_state.pop("quick_page")
#     st.divider()
#     st.markdown("🔐 **Accès sécurisé**")
#     st.caption("Les permissions sont appliquées selon votre rôle.")
#     if st.button("Déconnexion", use_container_width=True):
#         audit("Déconnexion", "Fermeture de session")
#         del st.session_state["user"]
#         st.rerun()

# # --------------------------- TOP HEADER ---------------------------
# head_a, head_b, head_c = st.columns([1.15, 3.0, 1.9], vertical_alignment="center")
# with head_a:
#     st.markdown(
#         "<div style='font-size:12px;font-weight:900;line-height:1.3;color:#eaf4ff'>✚ HÔPITAL RÉGIONAL DE THIÈS"
#         "<br><span style='font-size:10px;color:#7ebdff'>SERVICE DE RADIOLOGIE</span></div>",
#         unsafe_allow_html=True
#     )
# with head_b:
#     st.markdown(
#         "<div style='font-size:26px;font-weight:900;letter-spacing:.5px;color:#fff'>🫁 PULMO"
#         "<span style='color:#16c8ff'>VISION</span> AI</div>"
#         "<div style='font-size:11px;color:#b8d4ff'>Plateforme intelligente d’analyse des radiographies thoraciques</div>",
#         unsafe_allow_html=True
#     )
# with head_c:
#     avatar_html = ""
#     if PROFILE_PATH.exists():
#         try:
#             avatar_bytes = PROFILE_PATH.read_bytes()
#             avatar_b64 = base64.b64encode(avatar_bytes).decode("ascii")
#             avatar_ext = PROFILE_PATH.suffix.lower().replace(".", "")
#             avatar_mime = "image/png" if avatar_ext == "png" else "image/webp" if avatar_ext == "webp" else "image/jpeg"
#             avatar_html = f"<img src='data:{avatar_mime};base64,{avatar_b64}' class='top-avatar' alt='Photo de profil'>"
#         except Exception:
#             avatar_html = "<div class='top-avatar-fallback'>👤</div>"
#     else:
#         avatar_html = "<div class='top-avatar-fallback'>👤</div>"

#     st.markdown(
#         "<div class='top-user-area'>"
#         "<div class='top-status'><span class='status-light'></span>SYSTÈME OPÉRATIONNEL</div>"
#         "<div class='top-user-line'>"
#         "<div class='alarm-wrap'><span class='alarm-icon'>🔔</span><span class='alarm-dot'>!</span></div>"
#         + avatar_html +
#         f"<div class='top-user-name'><b>{USER['full_name']}</b><span>● {ROLE}</span></div>"
#         "</div></div>",
#         unsafe_allow_html=True
#     )
# st.markdown("<div style='height:2px;background:linear-gradient(90deg,#168dff,#22d8ff,#7a43ff);margin:8px 0 13px'></div>", unsafe_allow_html=True)

# # --------------------------- PAGES ---------------------------
# if page == "Accueil":
#     rows = get_exams("WHERE created_by=?", (USER["id"],)) if ROLE == "Opérateur" else get_exams()
#     total = len(rows)
#     pending = sum(r["status"] == "À valider" for r in rows)
#     validated = sum(r["status"] == "Validé" for r in rows)
#     pneumonia = sum(r["ai_result"] == "PNEUMONIA" for r in rows)
#     latest = rows[0] if rows else None

#     kpis = st.columns(5, gap="small")
#     with kpis[0]: metric_card("Examens enregistrés", total, "Dossiers présents", "▱")
#     with kpis[1]: metric_card("Analyses IA réalisées", total, "Prédictions enregistrées", "✦")
#     with kpis[2]: metric_card("Validations médicales", validated, "Décisions enregistrées", "✓")
#     with kpis[3]: metric_card("Résultats PNEUMONIA", pneumonia, "À confirmer médicalement", "🫁")
#     with kpis[4]: metric_card("Examens en attente", pending, "File de validation", "◷")

#     st.markdown("<div style='height:7px'></div><div class='panel' style='padding:10px 14px;margin-bottom:7px'><span style='font-size:18px;font-weight:900;color:#fff'>🫁 Analyse d’une radiographie thoracique</span><span style='float:right;color:#7ecbff;font-size:10px'>VGG16 · GRAD-CAM · VALIDATION MÉDICALE</span></div>", unsafe_allow_html=True)

#     left, center, right = st.columns([0.72,1.55,1.0], gap="small")
#     with left:
#         st.markdown("<div class='panel'><h4>Parcours d’analyse</h4>", unsafe_allow_html=True)
#         for n, title, sub in [("1","Importation","Image thoracique"),("2","Prétraitement","224 × 224"),("3","Prédiction","VGG16"),("4","Explication","Grad-CAM"),("5","Validation","Médecin")]:
#             st.markdown(f"<div style='padding:8px 2px;border-bottom:1px solid #173b6c'><span style='color:#42e5a7;font-weight:900'>{n}</span> &nbsp;<b style='color:#f4f8ff;font-size:11px'>{title}</b><br><span style='color:#9dbde8;font-size:10px;margin-left:22px'>{sub}</span></div>", unsafe_allow_html=True)
#         st.markdown("</div>", unsafe_allow_html=True)
#         if st.button("▶ Nouvelle analyse", type="primary", use_container_width=True):
#             st.session_state["quick_page"] = "Analyse patient"
#             st.rerun()

#     with center:
#         st.markdown("<div class='panel'><h3>🩻 Radiographie originale & localisation Grad-CAM</h3>", unsafe_allow_html=True)
#         if latest:
#             im = image_from_blob(latest["image_blob"])
#             if im:
#                 try:
#                     target = "PNEUMONIA" if latest["ai_result"] == "PNEUMONIA" else "NORMAL"
#                     cam_original, cam_overlay, _, _ = create_lung_gradcam(im, target)
#                     render_gradcam_pair(cam_original, cam_overlay)
#                 except Exception as exc:
#                     st.warning(f"Grad-CAM indisponible : {exc}")
#                     st.image(im, use_container_width=True)
#                 st.caption(f"Examen RA-{latest['id']:04d} · Patient {latest['patient_code']} · {latest['created_at'][:16].replace('T',' ')}")
#             else:
#                 st.warning("L’image de cet examen ne peut pas être affichée.")
#         else:
#             st.markdown("<div style='padding:42px 8px;text-align:center;border:1px dashed #2867a8;border-radius:12px;background:#071a38;color:#b8d4ff'>🩻<br><br><b>Aucune radiographie enregistrée</b><br><span style='font-size:11px'>L’image et sa carte Grad-CAM apparaîtront après la première analyse.</span></div>", unsafe_allow_html=True)
#         st.markdown("</div>", unsafe_allow_html=True)

#     with right:
#         st.markdown("<div class='panel'><h4>Résultat de l’analyse IA</h4>", unsafe_allow_html=True)
#         if latest:
#             label = latest["ai_result"] or "Non disponible"
#             conf = (latest["probability"] or 0) * 100
#             color = "#ff617d" if label == "PNEUMONIA" else "#36e6ad"
#             title = "PNEUMONIE DÉTECTÉE" if label == "PNEUMONIA" else label
#             badge_class = "result-pneumonia" if label == "PNEUMONIA" else "result-normal"
#             st.markdown(f"<div class='{badge_class}'>{'🫁 ' if label == 'PNEUMONIA' else '✓ '}{title}</div>", unsafe_allow_html=True)
#             st.markdown(f"<div style='padding:11px 0 4px;color:#dcecff;font-size:11px'>Confiance indicative <b style='float:right;color:#43e6ad;font-size:17px'>{conf:.1f}%</b></div><div style='height:8px;background:#18365d;border-radius:10px;overflow:hidden'><div style='width:{conf:.1f}%;height:8px;background:linear-gradient(90deg,#00c98d,#a6ff5d)'></div></div>", unsafe_allow_html=True)
#             st.markdown(f"<p style='font-size:11px;margin-top:12px'>Statut : <b>{latest['status']}</b></p>", unsafe_allow_html=True)
#             st.caption("Résultat algorithmique à confirmer par un médecin.")
#         else:
#             st.markdown("<div style='padding:32px 6px;text-align:center;color:#b8d4ff'>En attente d’une radiographie pour afficher le résultat du modèle.</div>", unsafe_allow_html=True)
#         st.markdown("</div>", unsafe_allow_html=True)
#         if st.button("🩺 Soumettre au médecin", use_container_width=True):
#             st.session_state["quick_page"] = "Validation médicale"
#             st.rerun()

#     r1,r2,r3 = st.columns(3, gap="small")
#     with r1:
#         st.markdown("<div class='role-card' style='border-color:#814cff;background:linear-gradient(145deg,#25135c,#0b2048)'><h4>🛡️ Espace Administrateur</h4><p style='font-size:11px'>Gestion des utilisateurs et des rôles</p><p style='font-size:11px'>Paramètres et journal d’activité</p><p style='font-size:11px'>Supervision de la plateforme</p></div>", unsafe_allow_html=True)
#         if is_admin() and st.button("Accéder →", key="role_admin", use_container_width=True):
#             st.session_state["quick_page"] = "Utilisateurs"; st.rerun()
#     with r2:
#         st.markdown("<div class='role-card' style='border-color:#00c99a;background:linear-gradient(145deg,#073f49,#0b2048)'><h4>🩺 Espace Médecin / Radiologue</h4><p style='font-size:11px'>Consulter les analyses et Grad-CAM</p><p style='font-size:11px'>Valider ou rejeter une conclusion</p><p style='font-size:11px'>Générer les rapports PDF</p></div>", unsafe_allow_html=True)
#         if can_validate() and st.button("Accéder →", key="role_doctor", use_container_width=True):
#             st.session_state["quick_page"] = "Validation médicale"; st.rerun()
#     with r3:
#         st.markdown("<div class='role-card' style='border-color:#168dff;background:linear-gradient(145deg,#092e68,#0b2048)'><h4>👤 Espace Opérateur</h4><p style='font-size:11px'>Enregistrer les patients</p><p style='font-size:11px'>Importer les radiographies et lancer l’IA</p><p style='font-size:11px'>Suivre les examens</p></div>", unsafe_allow_html=True)
#         if ROLE == "Opérateur" and st.button("Accéder →", key="role_operator", use_container_width=True):
#             st.session_state["quick_page"] = "Analyse patient"; st.rerun()

#     st.markdown("<div style='text-align:center;color:#91b5e7;font-size:10px;padding:6px'>PULMOVISION AI · VGG16 (Transfer Learning) · Grad-CAM explicatif · Validation médicale obligatoire</div>", unsafe_allow_html=True)

# elif page == "Analyse patient":
#     st.title("🩻 Analyse d'un patient")
#     st.caption("Importez une radiographie thoracique. Le modèle VGG16 doit être présent dans le projet.")
#     with st.form("new_exam_form"):
#         c1, c2, c3 = st.columns(3)
#         with c1: patient_code = st.text_input("Code patient *", placeholder="Ex. PAT-0001")
#         with c2: age = st.number_input("Âge", min_value=0, max_value=120, value=30)
#         with c3: sex = st.selectbox("Sexe", ["Non renseigné","Femme","Homme"])
#         uploaded = st.file_uploader("Radiographie thoracique", type=["png","jpg","jpeg"])
#         submit = st.form_submit_button("Lancer l'analyse IA", type="primary", use_container_width=True)
#     if submit:
#         if not patient_code.strip() or uploaded is None:
#             st.error("Veuillez renseigner le code patient et importer une image.")
#         else:
#             pil = Image.open(uploaded).convert("RGB")
#             with st.spinner("Analyse de la radiographie en cours..."):
#                 label, confidence, error = predict_xray(pil)
#             if error:
#                 st.error(error)
#                 st.info("Placez votre modèle entraîné dans le dossier du projet. L'application ne simulera pas de prédiction.")
#             else:
#                 buffer = io.BytesIO()
#                 pil.save(buffer, format="JPEG", quality=92)
#                 create_exam(patient_code.strip(), int(age), sex, uploaded.name, buffer.getvalue(), label, confidence)
#                 st.session_state["last_exam_result"] = (label, confidence, pil)
#                 st.success("Analyse terminée et enregistrée. Elle attend une validation médicale.")
#     if "last_exam_result" in st.session_state:
#         label, confidence, pil = st.session_state["last_exam_result"]
#         x, y = st.columns([1.5, 1], gap="large")
#         with x:
#             if label == "PNEUMONIA":
#                 try:
#                     cam_base, cam_overlay, cam_probability, segmentation_status = create_lung_gradcam(pil, "PNEUMONIA")
#                     render_gradcam_pair(cam_base, cam_overlay)
#                     if segmentation_status != "U-Net":
#                         st.caption(
#                             "Le modèle U-Net entraîné n'est pas installé : le masque thoracique est approximatif "
#                             "et ne constitue pas une segmentation anatomique des poumons."
#                         )
#                 except Exception as cam_error:
#                     st.image(pil, caption="Radiographie analysée", use_container_width=True)
#                     st.warning(f"Visualisation Grad-CAM indisponible : {cam_error}")
#             else:
#                 st.image(pil, caption="Radiographie analysée", use_container_width=True)
#         with y:
#             if label == "PNEUMONIA":
#                 st.error("Résultat IA : PNEUMONIA")
#             else:
#                 st.success("Résultat IA : NORMAL")
#             st.metric("Confiance du modèle", f"{confidence*100:.1f}%")
#             if label == "PNEUMONIA":
#                 st.caption("La carte met en évidence les régions ayant contribué à la prédiction ; ce n'est pas une lésion confirmée.")
#             st.warning("Résultat algorithmique à interpréter et confirmer par un médecin. Ne pas utiliser seul pour une décision clinique.")

# elif page == "Validation médicale":
#     if not can_validate():
#         st.error("Accès réservé au rôle Radiologue / Médecin.")
#         st.stop()
#     st.title("🛡️ Validation médicale")
#     st.caption("Le médecin examine le résultat IA et consigne sa décision.")
#     rows = get_exams("WHERE status='À valider'")
#     if not rows:
#         st.success("Aucune analyse en attente.")
#     for r in rows:
#         with st.expander(f"RA-{r['id']:04d} · {r['patient_code']} · {r['ai_result']} · {r['created_at'][:16]}"):
#             col1, col2 = st.columns([1.5,1], gap="large")
#             with col1:
#                 im = image_from_blob(r["image_blob"])
#                 if im:
#                     if r["ai_result"] == "PNEUMONIA":
#                         try:
#                             original_cam, overlay_cam, cam_probability, segmentation_status = create_lung_gradcam(im, "PNEUMONIA")
#                             render_gradcam_pair(original_cam, overlay_cam)
#                             st.caption("Grad-CAM visualise les activations associées à la prédiction, pas une lésion confirmée."
#                                        + ("" if segmentation_status == "U-Net" else " Le masque thoracique est approximatif, pas une segmentation anatomique des poumons."))
#                         except Exception as cam_error:
#                             st.image(im, caption="Radiographie originale", use_container_width=True)
#                             st.warning(f"Grad-CAM indisponible : {cam_error}")
#                     else:
#                         st.image(im, caption="Radiographie originale", use_container_width=True)
#             with col2:
#                 st.write(f"**Résultat IA :** {r['ai_result']}")
#                 st.write(f"**Confiance IA :** {(r['probability'] or 0)*100:.1f}%")
#                 corrected = st.selectbox("Conclusion médicale", ["NORMAL","PNEUMONIA","Indéterminé"], key=f"corr_{r['id']}")
#                 comment = st.text_area("Commentaire du médecin", key=f"comment_{r['id']}")
#                 action = st.radio("Décision", ["Valider","À revoir","Rejeter"], horizontal=True, key=f"action_{r['id']}")
#                 if st.button("Enregistrer la décision", key=f"save_{r['id']}", type="primary"):
#                     status = {"Valider":"Validé","À revoir":"À revoir","Rejeter":"Rejeté"}[action]
#                     with db() as con:
#                         con.execute("""UPDATE exams SET status=?,doctor_comment=?,corrected_result=?,
#                             validated_by=?,validated_at=? WHERE id=?""",
#                             (status, comment, corrected, USER["id"], datetime.now().isoformat(timespec="seconds"), r["id"]))
#                     audit("Validation médicale", f"RA-{r['id']} : {status} / {corrected}")
#                     st.success("Décision médicale enregistrée.")
#                     st.rerun()

# elif page == "Galerie":
#     st.title("🖼️ Galerie des radiographies")
#     if ROLE == "Opérateur":
#         rows = get_exams("WHERE created_by=?", (USER["id"],))
#     elif ROLE == "Radiologue / Médecin":
#         rows = get_exams()
#     else:
#         rows = []
#     if not rows:
#         st.info("Aucune image enregistrée.")
#     else:
#         search = st.text_input("Rechercher par code patient")
#         filtered = [r for r in rows if search.lower() in r["patient_code"].lower()]
#         for r in filtered:
#             with st.expander(f"{r['patient_code']} · {r['ai_result']} · {r['status']}"):
#                 im = image_from_blob(r["image_blob"])
#                 if im: st.image(im, width=480)
#                 st.write(f"Statut : {r['status']} | Créé le : {r['created_at'][:16]}")

# elif page == "Performance":
#     st.title("📊 Performance de la plateforme")
#     rows = get_exams("WHERE created_by=?", (USER["id"],)) if ROLE == "Opérateur" else get_exams()
#     if rows:
#         df = pd.DataFrame([dict(r) for r in rows])
#         c1, c2 = st.columns(2)
#         with c1:
#             st.subheader("Répartition des résultats IA")
#             st.bar_chart(df["ai_result"].fillna("Inconnu").value_counts())
#         with c2:
#             st.subheader("Statut des examens")
#             st.bar_chart(df["status"].value_counts())
#         st.metric("Nombre total d'examens", len(df))
#         st.caption("Ces statistiques décrivent l'activité enregistrée, pas la performance clinique du modèle.")
#     else:
#         st.info("Les graphiques apparaîtront après les premières analyses.")

# elif page == "Dossiers & rapports":
#     if not (can_medical_records() or is_admin()):
#         st.error("Accès réservé aux médecins habilités et administrateurs.")
#         st.stop()
#     st.title("📁 Dossiers médicaux & rapports")
#     rows = get_exams()
#     if rows:
#         df = exam_dataframe(rows)
#         st.dataframe(df, use_container_width=True, hide_index=True)
#         selected = st.selectbox("Choisir un examen", [r["id"] for r in rows],
#                                 format_func=lambda x: f"RA-{x:04d} · {next(r['patient_code'] for r in rows if r['id']==x)}")
#         r = next(r for r in rows if r["id"] == selected)
#         st.markdown("#### Détail du dossier")
#         col1, col2 = st.columns(2)
#         with col1:
#             im = image_from_blob(r["image_blob"])
#             if im: st.image(im, use_container_width=True)
#         with col2:
#             st.write(f"**Patient :** {r['patient_code']}")
#             st.write(f"**Résultat IA :** {r['ai_result']}")
#             st.write(f"**Conclusion médicale :** {r['corrected_result'] or 'Non renseignée'}")
#             st.write(f"**Statut :** {r['status']}")
#             st.write(f"**Commentaire :** {r['doctor_comment'] or 'Aucun'}")
#             if r["status"] == "Validé":
#                 try:
#                     pdf_bytes = build_medical_pdf(r)
#                     st.download_button(
#                         "📄 Télécharger le rapport médical PDF",
#                         data=pdf_bytes,
#                         file_name=f"PULMOVISION AI_Rapport_RA_{r['id']:04d}.pdf",
#                         mime="application/pdf",
#                         type="primary",
#                     )
#                 except Exception as pdf_error:
#                     st.error(f"Impossible de générer le PDF : {pdf_error}")
#             else:
#                 st.info("Le rapport PDF sera disponible après validation par le médecin.")
#     else:
#         st.info("Aucun dossier disponible.")

# elif page == "Historique médical":
#     if not (can_medical_records() or is_admin()):
#         st.error("Accès réservé aux médecins habilités et administrateurs.")
#         st.stop()
#     st.title("🕘 Historique médical")
#     rows = get_exams()
#     if rows:
#         st.dataframe(exam_dataframe(rows), use_container_width=True, hide_index=True)
#     else:
#         st.info("Aucun historique disponible.")

# elif page == "Utilisateurs":
#     if not is_admin():
#         st.error("Accès réservé à l'administrateur.")
#         st.stop()
#     st.title("👥 Gestion des utilisateurs")
#     st.subheader("Créer un compte")
#     with st.form("create_user"):
#         c1,c2 = st.columns(2)
#         with c1:
#             new_username = st.text_input("Identifiant")
#             full_name = st.text_input("Nom complet")
#         with c2:
#             new_role = st.selectbox("Rôle", ROLES)
#             new_password = st.text_input("Mot de passe temporaire", type="password")
#         create = st.form_submit_button("Créer l'utilisateur", type="primary")
#     if create:
#         if not new_username.strip() or not full_name.strip() or len(new_password) < 10:
#             st.error("Renseignez tous les champs. Le mot de passe doit contenir au moins 10 caractères.")
#         else:
#             try:
#                 with db() as con:
#                     con.execute("INSERT INTO users(username,full_name,role,password_hash,active,created_at) VALUES(?,?,?,?,1,?)",
#                         (new_username.strip(),full_name.strip(),new_role,hash_password(new_password),datetime.now().isoformat(timespec="seconds")))
#                 audit("Création utilisateur", f"{new_username} / {new_role}")
#                 st.success("Compte créé.")
#                 st.rerun()
#             except sqlite3.IntegrityError:
#                 st.error("Cet identifiant existe déjà.")
#     st.subheader("Comptes existants")
#     users = all_users()
#     st.dataframe(users, use_container_width=True, hide_index=True)
#     st.caption("Pour désactiver ou réactiver un compte, sélectionnez son identifiant ci-dessous.")
#     if not users.empty:
#         uid = st.selectbox("Utilisateur", users["id"].tolist())
#         selected_user = users[users["id"] == uid].iloc[0]
#         new_active = st.toggle("Compte actif", value=bool(selected_user["active"]), key=f"active_{uid}")
#         if st.button("Enregistrer le statut"):
#             with db() as con:
#                 con.execute("UPDATE users SET active=? WHERE id=?", (int(new_active), int(uid)))
#             audit("Modification utilisateur", f"ID {uid} actif={new_active}")
#             st.success("Statut mis à jour.")
#             st.rerun()

# elif page == "Journal d'audit":
#     if not is_admin():
#         st.error("Accès réservé à l'administrateur.")
#         st.stop()
#     st.title("🧾 Journal d'audit")
#     with db() as con:
#         logs = pd.read_sql_query("SELECT username,action,details,created_at FROM audit ORDER BY id DESC LIMIT 500", con)
#     st.dataframe(logs, use_container_width=True, hide_index=True)

# elif page == "Paramètres":
#     if not is_admin():
#         st.error("Accès réservé à l'administrateur.")
#         st.stop()
#     st.title("⚙️ Paramètres de la plateforme")
#     st.write("**Base de données :** SQLite locale")
#     model_path = find_model()
#     st.write(f"**Modèle IA :** {model_path.name if model_path else 'Non installé'}")
#     st.write("**Architecture attendue :** VGG16, entrée 224×224×3, sortie sigmoid binaire.")
#     st.warning("Avant déploiement hospitalier, remplacez SQLite local par une base sécurisée, activez HTTPS/MFA et configurez les sauvegardes.")

# # --------------------------- FOOTER ---------------------------
# st.divider()
# st.caption("PULMOVISION AI · Aide à la décision radiologique · Une sortie IA ne remplace jamais l'interprétation et la validation d'un professionnel de santé.")
# Fin
# from __future__ import annotations

# import os
# import base64
# import io
# import sqlite3
# import hashlib
# import secrets
# import hmac
# import json
# from datetime import datetime
# from pathlib import Path
# from typing import Optional

# import numpy as np
# import pandas as pd
# import streamlit as st
# from PIL import Image, ImageEnhance, ImageOps, ImageFilter

# # --------------------------- CONFIGURATION ---------------------------
# APP_DIR = Path(__file__).parent
# ASSET_DIR = APP_DIR / "assets"
# DB_PATH = APP_DIR / "pulmovision_ai.db"
# MODEL_CANDIDATES = [
#     APP_DIR / "RadiologyAI_VGG16.keras",
#     APP_DIR / "artifacts" / "RadiologyAI_VGG16.keras",
#     APP_DIR / "modele_vgg16.keras",
#     APP_DIR / "artifacts" / "model.keras",
#     APP_DIR / "artifacts" / "modele_vgg16.keras",
# ]
# LUNG_MODEL_CANDIDATES = [
#     APP_DIR / "artifacts" / "lung_unet.keras",
#     APP_DIR / "lung_unet.keras",
# ]
# PROFILE_PATH = ASSET_DIR / "profil_medecin.png"
# HERO_PATH = ASSET_DIR / "hero_poumon.jpg"

# st.set_page_config(
#     page_title="PULMOVISION AI | Intelligent Chest Imaging",
#     page_icon="🫁",
#     layout="wide",
#     initial_sidebar_state="expanded",
# )

# ROLES = ["Administrateur", "Radiologue / Médecin", "Opérateur"]
# STATUSES = ["À valider", "Validé", "À revoir", "Rejeté"]

# # --------------------------- STYLE ---------------------------
# st.markdown("""
# <style>
# @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700;800&display=swap');
# :root{--bg:#06142f;--panel:#0b2148;--line:#174b91;--cyan:#16c8ff;--blue:#176bff;--violet:#743cff;--green:#00d99a}
# html,body,[class*="css"]{font-family:'DM Sans',sans-serif}
# .stApp{background:radial-gradient(ellipse at 72% 0%,#102c66 0%,#071a3a 43%,#040d20 100%);color:#f3f7ff}
# [data-testid="stHeader"],[data-testid="stToolbar"]{background:rgba(4,13,32,.98)!important;color:white!important}
# [data-testid="stHeader"]{height:2.7rem!important;z-index:999}
# [data-testid="stAppViewBlockContainer"],section.main>div.block-container,.block-container{padding-top:3.65rem!important;padding-bottom:1.4rem!important;max-width:1900px}
# h1,h2,h3,h4{color:#f4f8ff!important;letter-spacing:-.35px}
# p,label,[data-testid="stCaptionContainer"]{color:#d4e2fb}
# [data-testid="stSidebar"]{background:linear-gradient(180deg,#06132c 0%,#081e43 100%);border-right:1px solid #14539a}
# [data-testid="stSidebar"] *{color:#edf5ff!important}
# [data-testid="stSidebar"] .stButton button{background:linear-gradient(110deg,#172f67,#0b2857);color:white;border:1px solid rgba(90,160,255,.3);border-radius:12px;font-weight:700;min-height:42px}
# [data-testid="stSidebar"] .stButton button:hover{background:linear-gradient(110deg,#713cff,#087cff);border-color:#5caeff}
# .hero{border-radius:18px;padding:20px 24px;color:white;background:linear-gradient(110deg,rgba(9,36,82,.98),rgba(16,65,130,.78),rgba(15,35,84,.96));border:1px solid #1878d8;box-shadow:0 0 24px rgba(0,144,255,.18),inset 0 0 30px rgba(39,112,255,.08);margin:2px 0 12px}
# .hero h1{font-size:clamp(24px,2.7vw,36px);line-height:1.12;margin:8px 0;color:white!important}
# .hero p{font-size:14px;color:#c9ddff;margin-bottom:0}
# .kpi{background:linear-gradient(145deg,#102c5a,#091b3b);border:1px solid #1c5eaa;border-radius:15px;padding:12px 14px;box-shadow:0 7px 22px rgba(0,0,0,.2);min-height:96px}
# .kpi-label{font-size:12px;color:#a9c8f5;font-weight:700}.kpi-value{font-size:27px;color:white;font-weight:800;margin-top:4px}.kpi-note{font-size:11px;color:#39e6b0}
# .panel,.role-card{background:linear-gradient(145deg,#0d2854,#081a39);border:1px solid #1b579d;border-radius:16px;padding:14px;box-shadow:0 7px 22px rgba(0,0,0,.2)}
# .role-card{height:100%;min-height:165px}
# @media (max-width: 900px){
#   [data-testid="stHorizontalBlock"]{gap:12px!important}
# }
# @media (max-width: 680px){
#   .hero{padding:16px}
#   .hero h1{font-size:24px}
# }.role-card h4{margin-top:0;color:white!important}
# div.stButton>button[kind="primary"],.stDownloadButton button{background:linear-gradient(100deg,#6535ff,#087dff);border:1px solid #4c9eff;border-radius:12px;color:white;font-weight:800}
# .stButton button,.stDownloadButton button{border-radius:11px}
# .stTextInput input,.stNumberInput input,.stTextArea textarea,[data-baseweb="select"]>div{background:#071a38!important;color:#f4f8ff!important;border:1px solid #28558d!important;border-radius:10px!important}
# [data-testid="stFileUploader"] section{background:#071a38;border:1px dashed #3985d5;border-radius:13px}
# [data-testid="stMetric"]{background:linear-gradient(145deg,#102b56,#091b39);border:1px solid #1b579d;padding:12px;border-radius:14px}
# [data-testid="stMetric"] *{color:white!important}
# [data-testid="stExpander"]{background:#0a2045;border:1px solid #1b579d;border-radius:12px}
# .gradcam-frame{background:#06142f;border:1px solid #2787ff;border-radius:13px;padding:8px;box-shadow:0 0 16px rgba(0,110,255,.22)}
# .gradcam-label{font-size:11px;font-weight:800;letter-spacing:.6px;text-align:center;color:#c8dcff;padding:3px 0 7px}

# /* ---------- Paire Radiographie / Grad-CAM (style identique à la maquette) ---------- */
# .cam-pair{display:grid;grid-template-columns:1fr 1fr;gap:12px;width:100%}
# .cam-card{position:relative;background:#06142f;border:1.5px solid #2f7dff;border-radius:14px;
#   padding:36px 8px 8px;box-shadow:0 0 18px rgba(0,120,255,.30),inset 0 0 14px rgba(20,80,200,.15)}
# .cam-card img{width:100%;display:block;border-radius:9px;aspect-ratio:1/1;object-fit:cover}
# .cam-pill{position:absolute;top:8px;left:50%;transform:translateX(-50%);white-space:nowrap;
#   font-size:11px;font-weight:800;color:#fff;padding:4px 16px;border-radius:9px;letter-spacing:.2px;z-index:3}
# .cam-pill.orig{background:linear-gradient(100deg,#1c5fd1,#2a8cff);border:1px solid #6db3ff}
# .cam-pill.heat{background:linear-gradient(100deg,#5a2fd8,#8a4dff);border:1px solid #b99aff}
# .cam-side{position:absolute;top:44px;left:16px;color:#fff;font-weight:800;font-size:13px;
#   text-shadow:0 0 6px #000;z-index:2}
# .cam-expand{position:absolute;right:16px;bottom:16px;width:24px;height:24px;border-radius:7px;
#   background:rgba(8,28,64,.85);border:1px solid #4aa0ff;color:#fff;font-size:13px;
#   display:flex;align-items:center;justify-content:center;z-index:2}
# .cam-legend{display:flex;gap:14px;flex-wrap:wrap;font-size:12px;margin-top:10px}

# .top-user-area{display:flex;flex-direction:column;align-items:flex-end;gap:6px}
# .top-status{display:flex;align-items:center;gap:7px;color:#37e6ad;font-size:10px;font-weight:900;letter-spacing:.5px}
# .status-light{width:8px;height:8px;border-radius:50%;background:#18e89b;box-shadow:0 0 10px #18e89b}
# .top-user-line{display:flex;align-items:center;gap:10px}
# .alarm-wrap{position:relative;width:34px;height:34px;border:1px solid #2676c9;border-radius:50%;display:flex;align-items:center;justify-content:center;background:linear-gradient(145deg,#102e60,#071a38);box-shadow:0 0 12px #087cff44}
# .alarm-icon{font-size:21px;color:#eaf5ff;line-height:1}
# .alarm-dot{position:absolute;right:-3px;top:-4px;width:15px;height:15px;border-radius:50%;background:#ff365d;color:white;font-size:10px;font-weight:900;display:flex;align-items:center;justify-content:center;border:1px solid #071a38}
# .top-avatar{width:43px;height:43px;object-fit:cover;border-radius:50%;border:2px solid #25baff;box-shadow:0 0 13px #078bff88;display:block}
# .top-avatar-fallback{width:43px;height:43px;border-radius:50%;display:flex;align-items:center;justify-content:center;background:#173c70;border:2px solid #25baff;font-size:22px}
# .top-user-name{display:flex;flex-direction:column;gap:3px;color:#f4f8ff;font-size:11px;white-space:nowrap}
# .top-user-name span{color:#39e6ad;font-size:10px}
# .result-pneumonia{background:linear-gradient(100deg,#510b1b,#a80f2d);border:1px solid #ff4668;color:#fff;border-radius:12px;padding:13px 9px;text-align:center;font-weight:900;font-size:16px;box-shadow:0 0 18px #ff244744;transition:all .2s ease}
# .result-pneumonia:hover{background:linear-gradient(100deg,#861027,#e21b42);box-shadow:0 0 25px #ff244799;transform:translateY(-2px)}
# .result-normal{background:linear-gradient(100deg,#064333,#087d58);border:1px solid #25e6a2;color:#fff;border-radius:12px;padding:13px 9px;text-align:center;font-weight:900;font-size:16px;box-shadow:0 0 18px #00d99a33;transition:all .2s ease}
# .result-normal:hover{background:linear-gradient(100deg,#087c56,#0ab77c);box-shadow:0 0 25px #00d99a88;transform:translateY(-2px)}

# hr{border-color:#1b477e}footer{visibility:hidden}
# </style>
# """, unsafe_allow_html=True)

# # --------------------------- DATABASE ---------------------------
# def db():
#     # timeout + busy_timeout réduisent les erreurs "database is locked".
#     con = sqlite3.connect(DB_PATH, timeout=30, check_same_thread=False)
#     con.row_factory = sqlite3.Row
#     con.execute("PRAGMA busy_timeout = 30000")
#     con.execute("PRAGMA foreign_keys = ON")
#     return con

# def hash_password(password: str, salt: Optional[bytes] = None) -> str:
#     salt = salt or secrets.token_bytes(16)
#     digest = hashlib.pbkdf2_hmac("sha256", password.encode(), salt, 240_000)
#     return salt.hex() + ":" + digest.hex()

# def verify_password(password: str, stored: str) -> bool:
#     try:
#         salt_hex, digest_hex = stored.split(":")
#         candidate = hash_password(password, bytes.fromhex(salt_hex)).split(":")[1]
#         return hmac.compare_digest(candidate, digest_hex)
#     except Exception:
#         return False

# def init_db():
#     """Crée les tables et ajoute les comptes initiaux sans doublons.

#     INSERT OR IGNORE respecte la contrainte UNIQUE sur users.username.
#     La fonction peut donc être rappelée à chaque redémarrage Streamlit.
#     """
#     with db() as con:
#         con.execute("PRAGMA journal_mode = WAL")

#         con.execute("""CREATE TABLE IF NOT EXISTS users(
#             id INTEGER PRIMARY KEY AUTOINCREMENT,
#             username TEXT NOT NULL UNIQUE,
#             full_name TEXT NOT NULL,
#             role TEXT NOT NULL,
#             password_hash TEXT NOT NULL,
#             active INTEGER NOT NULL DEFAULT 1,
#             created_at TEXT NOT NULL
#         )""")

#         con.execute("""CREATE TABLE IF NOT EXISTS exams(
#             id INTEGER PRIMARY KEY AUTOINCREMENT,
#             patient_code TEXT NOT NULL,
#             patient_age INTEGER,
#             patient_sex TEXT,
#             image_name TEXT,
#             image_blob BLOB,
#             ai_result TEXT,
#             probability REAL,
#             status TEXT NOT NULL,
#             doctor_comment TEXT,
#             corrected_result TEXT,
#             created_by INTEGER NOT NULL,
#             validated_by INTEGER,
#             created_at TEXT NOT NULL,
#             validated_at TEXT
#         )""")

#         con.execute("""CREATE TABLE IF NOT EXISTS audit(
#             id INTEGER PRIMARY KEY AUTOINCREMENT,
#             username TEXT,
#             action TEXT NOT NULL,
#             details TEXT,
#             created_at TEXT NOT NULL
#         )""")

#         seed_users = [
#             ("admin", "Administrateur PULMOVISION AI", "Administrateur", "Admin@2026"),
#             ("medecin", "Dr. Radiologue Démonstration", "Radiologue / Médecin", "Medecin@2026"),
#             ("operateur", "Opérateur Démonstration", "Opérateur", "Operateur@2026"),
#         ]

#         now = datetime.now().isoformat(timespec="seconds")
#         for username, fullname, role, password in seed_users:
#             con.execute(
#                 """INSERT OR IGNORE INTO users
#                    (username, full_name, role, password_hash, active, created_at)
#                    VALUES (?, ?, ?, ?, 1, ?)""",
#                 (username, fullname, role, hash_password(password), now),
#             )

# def audit(action: str, details: str = ""):
#     user = st.session_state.get("user", {})
#     with db() as con:
#         con.execute("INSERT INTO audit(username,action,details,created_at) VALUES(?,?,?,?)",
#                     (user.get("username", "system"), action, details, datetime.now().isoformat(timespec="seconds")))

# def get_user(username: str):
#     with db() as con:
#         return con.execute("SELECT * FROM users WHERE username=? AND active=1", (username,)).fetchone()

# def all_users():
#     with db() as con:
#         return pd.read_sql_query("SELECT id,username,full_name,role,active,created_at FROM users ORDER BY id DESC", con)

# def get_exams(where="", params=()):
#     with db() as con:
#         return con.execute(f"SELECT * FROM exams {where} ORDER BY id DESC", params).fetchall()

# def current_role():
#     return st.session_state.user["role"]

# def can_medical_records():
#     # Les dossiers médicaux nominatifs sont réservés au médecin habilité.
#     return current_role() == "Radiologue / Médecin"

# def can_validate():
#     return current_role() == "Radiologue / Médecin"

# def is_admin():
#     return current_role() == "Administrateur"

# init_db()

# # --------------------------- AUTHENTICATION ---------------------------
# def login_screen():
#     left, right = st.columns([1.1, 1], gap="large")
#     with left:
#         # IMPORTANT : chaque bloc HTML est complet dans un seul st.markdown.
#         # Ne pas ouvrir une balise dans un appel et la fermer dans un autre :
#         # cela peut perturber le DOM lors des reruns Streamlit.
#         st.markdown(
#             """
#             <div class="hero">
#               <div style="font-weight:800;color:#078b82">PULMOVISION AI</div>
#               <h1>L’intelligence au service du diagnostic radiologique</h1>
#               <p>Analyse assistée • Validation médicale • Suivi sécurisé des examens</p>
#             </div>
#             """,
#             unsafe_allow_html=True,
#         )
#         if HERO_PATH.exists():
#             st.image(str(HERO_PATH), use_container_width=True)
#     with right:
#         st.markdown("## Connexion à votre espace")
#         st.caption("Connectez-vous avec votre compte professionnel.")
#         with st.form("login_form"):
#             username = st.text_input("Nom d'utilisateur", placeholder="Ex. medecin")
#             password = st.text_input("Mot de passe", type="password")
#             submit = st.form_submit_button("Se connecter", type="primary", use_container_width=True)
#         if submit:
#             user = get_user(username.strip())
#             if user and verify_password(password, user["password_hash"]):
#                 st.session_state.user = dict(user)
#                 audit("Connexion", "Ouverture de session")
#                 st.rerun()
#             st.error("Identifiants incorrects ou compte désactivé.")
#         st.info("Comptes de démonstration disponibles après la première installation :")
#         st.code("admin / Admin@2026\nmedecin / Medecin@2026\noperateur / Operateur@2026")
#         st.warning("Changez immédiatement ces mots de passe avant toute utilisation réelle.")

# if "user" not in st.session_state:
#     login_screen()
#     st.stop()

# USER = st.session_state.user
# ROLE = USER["role"]

# # --------------------------- HELPERS ---------------------------
# def metric_card(label, value, note, icon):
#     st.markdown(f"""<div class="kpi">
#       <div class="kpi-label">{icon} &nbsp; {label}</div>
#       <div class="kpi-value">{value}</div>
#       <div class="kpi-note">{note}</div></div>""", unsafe_allow_html=True)

# def image_from_blob(blob):
#     if not blob:
#         return None
#     try:
#         return Image.open(io.BytesIO(blob)).convert("RGB")
#     except Exception:
#         return None

# def pil_to_b64(img, fmt="JPEG"):
#     buf = io.BytesIO()
#     img.convert("RGB").save(buf, format=fmt, quality=92)
#     return base64.b64encode(buf.getvalue()).decode("ascii")

# def render_gradcam_pair(original, overlay, show_legend=True):
#     """Affiche la paire « Radiographie originale / Localisation (Grad-CAM) »
#     dans deux cadres bleu nuit avec pastilles, lettre R et icône d'agrandissement.

#     Le HTML est volontairement construit sur UNE seule ligne sans indentation :
#     en Markdown, quatre espaces de tête transformeraient le bloc en code brut.
#     """
#     o = pil_to_b64(original.resize((448, 448)))
#     h = pil_to_b64(overlay.resize((448, 448)))
#     html = (
#         "<div class='cam-pair'>"
#         "<div class='cam-card'>"
#         "<div class='cam-pill orig'>Radiographie originale</div>"
#         "<div class='cam-side'>R</div>"
#         f"<img src='data:image/jpeg;base64,{o}' alt='Radiographie originale'>"
#         "<div class='cam-expand'>⤢</div>"
#         "</div>"
#         "<div class='cam-card'>"
#         "<div class='cam-pill heat'>Localisation (Grad-CAM)</div>"
#         "<div class='cam-side'>R</div>"
#         f"<img src='data:image/jpeg;base64,{h}' alt='Localisation Grad-CAM'>"
#         "<div class='cam-expand'>⤢</div>"
#         "</div>"
#         "</div>"
#     )
#     if show_legend:
#         html += (
#             "<div style='margin-top:12px'>"
#             "<div style='height:10px;border-radius:6px;background:linear-gradient(90deg,"
#             "#001ea0,#005aff,#00c8ff,#28e678,#ffeb00,#ff7800,#c8000a)'></div>"
#             "<div style='display:flex;justify-content:space-between;font-size:11px;color:#b8d4ff;margin-top:4px'>"
#             "<span>Faible</span><span>Intermédiaire</span><span>Élevée</span><span>Forte</span></div>"
#             "<div style='font-size:10px;color:#8fb0e0;margin-top:6px'>Intensité d'activation du modèle "
#             "(contour blanc = zone la plus activée). Ce n'est pas une lésion confirmée.</div></div>"
#         )
#         info = st.session_state.get("cam_info")
#         if info:
#             html += (
#                 "<div style='margin-top:8px;padding:8px 12px;border:1px solid #2f7dff;border-radius:10px;"
#                 "background:#071a38;font-size:12px;color:#dcecff'>"
#                 f"🎯 Zone la plus activée : <b>{info['zone']}</b> · "
#                 f"{info['area']:.0f}% de la surface pulmonaire</div>"
#             )
#     st.markdown(html, unsafe_allow_html=True)

# @st.cache_resource(show_spinner="Chargement du modèle VGG16...")
# def load_model(path_string):
#     import tensorflow as tf
#     return tf.keras.models.load_model(path_string, compile=False)

# def find_model():
#     for p in MODEL_CANDIDATES:
#         if p.exists():
#             return p
#     return None

# def predict_xray(pil_image):
#     model_path = find_model()
#     if model_path is None:
#         return None, None, "Modèle introuvable. Ajoutez RadiologyAI_VGG16.keras à la racine ou dans artifacts/."
#     try:
#         import tensorflow as tf
#         from tensorflow.keras.applications.vgg16 import preprocess_input
#         model = load_model(str(model_path))
#         img = ImageOps.fit(pil_image.convert("RGB"), (224, 224))
#         arr = np.asarray(img, dtype=np.float32)
#         arr = np.expand_dims(arr, axis=0)
#         arr = preprocess_input(arr)
#         pred = np.asarray(model.predict(arr, verbose=0)).reshape(-1)
#         # Le notebook utilise une sortie sigmoid: 0=NORMAL, 1=PNEUMONIA.
#         probability = float(pred[0])
#         label = "PNEUMONIA" if probability >= 0.5 else "NORMAL"
#         confidence = probability if label == "PNEUMONIA" else 1.0 - probability
#         return label, confidence, None
#     except Exception as exc:
#         return None, None, f"Erreur lors de l'analyse du modèle : {exc}"

# def prepare_vgg_input(pil_image):
#     """Prépare exactement une image 224x224 pour le prétraitement VGG16."""
#     from tensorflow.keras.applications.vgg16 import preprocess_input
#     image = ImageOps.fit(pil_image.convert("RGB"), (224, 224))
#     array = np.asarray(image, dtype=np.float32)[None, ...]
#     return preprocess_input(array), image


# def lung_region_mask(height: int, width: int) -> np.ndarray:
#     """Masque thoracique bilatéral APPROXIMATIF (deux champs pulmonaires séparés par le médiastin).

#     Ce masque n'est pas une segmentation anatomique validée. Pour une
#     localisation clinique précise, utiliser un U-Net pulmonaire validé.
#     """
#     yy, xx = np.mgrid[0:height, 0:width]
#     x = (xx + 0.5) / width
#     y = (yy + 0.5) / height
#     spread = 0.06 * (y - 0.5)                      # les poumons s'écartent vers le bas
#     rx = 0.175 + 0.04 * (y - 0.5)
#     left = ((x - (0.34 - spread)) / rx) ** 2 + ((y - 0.53) / 0.345) ** 2 <= 1
#     right = ((x - (0.66 + spread)) / rx) ** 2 + ((y - 0.53) / 0.345) ** 2 <= 1
#     mask = (left | right).astype(np.uint8) * 255
#     mask_img = Image.fromarray(mask).filter(ImageFilter.GaussianBlur(radius=max(3, width * 0.022)))
#     return np.asarray(mask_img, dtype=np.float32) / 255.0


# @st.cache_resource(show_spinner="Préparation de Grad-CAM...")
# def load_grad_model(model_path: str):
#     """Construit Grad-CAM à partir du VGG16 imbriqué et de sa tête de classification."""
#     import tensorflow as tf
#     from tensorflow.keras import Model, Input
#     trained_model = load_model(model_path)
#     try:
#         vgg_base = trained_model.get_layer("vgg16")
#     except ValueError:
#         candidates = [layer for layer in trained_model.layers if isinstance(layer, tf.keras.Model)]
#         if not candidates:
#             raise ValueError("Base VGG16 imbriquée introuvable dans le modèle.")
#         vgg_base = candidates[0]
#     last_conv = vgg_base.get_layer("block5_conv3")
#     base_position = trained_model.layers.index(vgg_base)
#     head_input = Input(shape=tuple(vgg_base.output.shape[1:]))
#     x = head_input
#     for layer in trained_model.layers[base_position + 1:]:
#         x = layer(x, training=False)
#     head_model = Model(head_input, x, name="pulmovision_classification_head")
#     grad_model = Model(
#         inputs=vgg_base.input,
#         outputs=[last_conv.output, head_model(vgg_base.output)],
#         name="pulmovision_gradcam"
#     )
#     return grad_model


# @st.cache_resource(show_spinner="Chargement du modèle U-Net pulmonaire...")
# def load_lung_unet(model_path: str):
#     """Charge un modèle U-Net pulmonaire déjà entraîné."""
#     import tensorflow as tf
#     return tf.keras.models.load_model(model_path, compile=False)


# def find_lung_model():
#     for candidate in LUNG_MODEL_CANDIDATES:
#         if candidate.exists():
#             return candidate
#     return None


# def predict_lung_mask(pil_image, lung_model, output_size=(224, 224), threshold=0.5):
#     """Prédit le masque pulmonaire avec le prétraitement du script train_lung.py."""
#     image = pil_image.convert("L").resize((256, 256), Image.Resampling.BILINEAR)
#     x = np.asarray(image, dtype=np.float32) / 255.0
#     x = x[None, ..., None]
#     prediction = lung_model.predict(x, verbose=0)[0, ..., 0]
#     mask = (prediction >= threshold).astype(np.uint8) * 255
#     mask_image = Image.fromarray(mask).resize(output_size, Image.Resampling.NEAREST)
#     mask = np.asarray(mask_image, dtype=np.uint8)
#     try:
#         import cv2
#         kernel = np.ones((3, 3), np.uint8)
#         mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
#         mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
#     except ImportError:
#         pass
#     coverage = float((mask > 0).mean())
#     if coverage < 0.08 or coverage > 0.85:
#         raise ValueError(f"Masque U-Net suspect ({coverage:.1%} de l'image).")
#     return mask.astype(np.float32) / 255.0


# @st.cache_resource(show_spinner="Préparation du Grad-CAM Pro...")
# def load_multi_grad_model(model_path: str):
#     """Modèle qui renvoie les activations de block3/4/5_conv3 + la prédiction finale."""
#     import tensorflow as tf
#     from tensorflow.keras import Model, Input
#     trained = load_model(model_path)
#     try:
#         vgg_base = trained.get_layer("vgg16")
#     except ValueError:
#         candidates = [l for l in trained.layers if isinstance(l, tf.keras.Model)]
#         if not candidates:
#             raise ValueError("Base VGG16 imbriquée introuvable dans le modèle.")
#         vgg_base = candidates[0]
#     convs = [vgg_base.get_layer(n).output for n in ("block3_conv3", "block4_conv3", "block5_conv3")]
#     position = trained.layers.index(vgg_base)
#     head_in = Input(shape=tuple(vgg_base.output.shape[1:]))
#     x = head_in
#     for layer in trained.layers[position + 1:]:
#         x = layer(x, training=False)
#     head = Model(head_in, x)
#     return Model(vgg_base.input, convs + [head(vgg_base.output)], name="pulmovision_gradcam_pro")


# def _resize_float(arr, size=224):
#     """Redimensionne une carte float32 en bicubique (mode PIL 'F')."""
#     return np.asarray(Image.fromarray(arr.astype(np.float32), mode="F").resize((size, size), Image.Resampling.BICUBIC), dtype=np.float32)


# def _norm01(arr):
#     arr = np.maximum(arr, 0)
#     return arr / (arr.max() + 1e-8)


# def create_lung_gradcam(pil_image, target_class="PNEUMONIA", style="maquette"):
#     """
#     Grad-CAM PRO :
#       - LayerCAM (poids par pixel, plus précis que Grad-CAM) sur block3/4/5_conv3 puis fusion multi-échelle ;
#       - gradient calculé sur le LOGIT (évite la saturation du sigmoid) ;
#       - Test-Time Augmentation (petits décalages) pour stabiliser la carte ;
#       - restriction au champ pulmonaire (U-Net si disponible, sinon masque approximatif) ;
#       - affichage SANS voile : seules les zones réellement activées sont colorées ;
#       - contour blanc de la zone la plus activée + localisation (côté / hauteur).
#     style="maquette" : rendu identique à la maquette (voile bleu sur les deux poumons,
#     dégradé cyan > vert > jaune > orange > rouge sur le foyer, sans contour).
#     style="precis"   : rendu sans voile, avec contour blanc de la zone la plus activée.
#     Retour : image originale, overlay, probabilité pneumonie, statut de segmentation.
#     Les détails de la zone sont dans st.session_state["cam_info"].
#     """
#     import tensorflow as tf

#     model_path = find_model()
#     if model_path is None:
#         raise FileNotFoundError("Modèle VGG16 introuvable.")

#     lung_path = find_lung_model()
#     lung_model = load_lung_unet(str(lung_path)) if lung_path is not None else None

#     grad_model = load_multi_grad_model(str(model_path))
#     input_array, original = prepare_vgg_input(pil_image)

#     # ---- 1. LayerCAM multi-couches + TTA (décalages de quelques pixels) ----
#     shifts = [(0, 0), (8, 0), (-8, 0), (0, 8), (0, -8)]
#     layer_weights = [0.25, 0.35, 0.40]            # détail fin -> sémantique
#     fused = np.zeros((224, 224), dtype=np.float32)
#     probability = None
#     eps = 1e-6

#     for k, (dy, dx) in enumerate(shifts):
#         shifted = np.roll(input_array, shift=(dy, dx), axis=(1, 2))
#         x = tf.convert_to_tensor(shifted)
#         with tf.GradientTape() as tape:
#             c3, c4, c5, out = grad_model(x, training=False)
#             if int(out.shape[-1]) == 1:
#                 p = out[:, 0]
#                 pneu_prob = p
#                 logit = tf.math.log(p + eps) - tf.math.log(1.0 - p + eps)
#                 score = logit if target_class == "PNEUMONIA" else -logit
#             elif int(out.shape[-1]) == 2:
#                 idx = 1 if target_class == "PNEUMONIA" else 0
#                 p = out[:, idx]
#                 pneu_prob = out[:, 1]
#                 score = tf.math.log(p + eps) - tf.math.log(1.0 - p + eps)
#             else:
#                 raise ValueError("Le modèle doit avoir une sortie sigmoid ou softmax à 2 classes.")
#         grads = tape.gradient(score, [c3, c4, c5])
#         if any(g is None for g in grads):
#             raise ValueError("Gradients indisponibles pour une couche convolutionnelle.")
#         if probability is None:
#             probability = float(pneu_prob.numpy().reshape(-1)[0])

#         cam_sum = np.zeros((224, 224), dtype=np.float32)
#         for act, grad, w in zip([c3, c4, c5], grads, layer_weights):
#             layercam = tf.nn.relu(tf.reduce_sum(tf.nn.relu(grad) * act, axis=-1))[0].numpy()
#             cam_sum += w * _resize_float(_norm01(layercam))
#         # on remet la carte dans le repère de l'image d'origine
#         cam_sum = np.roll(cam_sum, shift=(-dy, -dx), axis=(0, 1))
#         fused += cam_sum / len(shifts)

#     # ---- 2. Lissage léger ----
#     heat = _norm01(fused)
#     blurred = Image.fromarray(np.uint8(heat * 255)).filter(ImageFilter.GaussianBlur(radius=(6.0 if style == "maquette" else 2.0)))
#     heat = np.asarray(blurred, dtype=np.float32) / 255.0

#     # ---- 3. Masque pulmonaire ----
#     if lung_model is not None:
#         lung_mask = predict_lung_mask(pil_image, lung_model, (224, 224), 0.5)
#         segmentation_status = "U-Net"
#     else:
#         lung_mask = lung_region_mask(224, 224)
#         segmentation_status = "Masque thoracique approximatif"
#     inside = lung_mask > 0.5
#     if not inside.any():
#         raise ValueError("Aucun champ pulmonaire détecté.")
#     heat = heat * lung_mask

#     # ---- 4. Normalisation robuste dans les poumons ----
#     values = heat[inside]
#     low = float(np.percentile(values, 5 if style == "maquette" else 50))
#     high = float(np.percentile(values, 99.7))
#     heat = np.clip((heat - low) / max(high - low, 1e-6), 0, 1)
#     if style == "maquette":
#         heat = np.power(heat, 1.25)

#     # ---- 5. Palette thermique ----
#     palette = np.array([
#         [0, 30, 160], [0, 90, 255], [0, 200, 255],
#         [40, 230, 120], [255, 235, 0], [255, 120, 0], [200, 0, 10]
#     ], dtype=np.float32)
#     scaled = heat * (len(palette) - 1)
#     i0 = np.floor(scaled).astype(np.int32)
#     i1 = np.minimum(i0 + 1, len(palette) - 1)
#     frac = (scaled - i0)[..., None]
#     color_map = palette[i0] * (1 - frac) + palette[i1] * frac

#     # ---- 6. Opacité progressive : pas de voile, seulement les vraies activations ----
#     if style == "maquette":
#         alpha = ((0.42 + 0.46 * heat) * lung_mask)[..., None]
#     else:
#         t = np.clip((heat - 0.25) / 0.35, 0, 1)
#         alpha = (t * t * (3 - 2 * t) * 0.80 * lung_mask)[..., None]
#     base = np.asarray(original.convert("RGB"), dtype=np.float32)
#     overlay = base * (1 - alpha) + color_map * alpha

#     # ---- 7. Contour de la zone la plus activée ----
#     zone = (heat >= 0.55) & inside
#     zone_img = Image.fromarray(zone.astype(np.uint8) * 255)
#     edge = (np.asarray(zone_img.filter(ImageFilter.MaxFilter(5)), dtype=np.int16)
#             - np.asarray(zone_img.filter(ImageFilter.MinFilter(3)), dtype=np.int16)) > 0
#     if style != "maquette":
#         overlay[edge] = overlay[edge] * 0.15 + np.array([255, 255, 255], dtype=np.float32) * 0.85
#     overlay = np.clip(overlay, 0, 255).astype(np.uint8)

#     # ---- 8. Localisation textuelle (convention radiologique : gauche de l'image = côté droit du patient) ----
#     info = None
#     if target_class == "PNEUMONIA" and zone.any():
#         yy, xx = np.nonzero(zone)
#         wts = heat[yy, xx]
#         cx = float(np.average(xx, weights=wts))
#         cy = float(np.average(yy, weights=wts))
#         left_mass = float(wts[xx < 112].sum()) / float(wts.sum())
#         if 0.25 <= left_mass <= 0.75:
#             side = "Atteinte bilatérale"
#         elif left_mass > 0.75:
#             side = "Poumon droit du patient"
#         else:
#             side = "Poumon gauche du patient"
#         rows_in = np.nonzero(inside.any(axis=1))[0]
#         rel = (cy - rows_in.min()) / max(rows_in.max() - rows_in.min(), 1)
#         level = "zone supérieure" if rel < 0.33 else "zone moyenne" if rel < 0.66 else "zone inférieure"
#         info = {
#             "zone": f"{side} · {level}",
#             "area": 100.0 * float(zone.sum()) / float(inside.sum()),
#             "cx": cx, "cy": cy,
#         }
#     st.session_state["cam_info"] = info

#     return original, Image.fromarray(overlay), probability, segmentation_status


# def build_medical_pdf(exam_row):
#     """Génère un PDF avec la radiographie originale et la conclusion validée."""
#     from reportlab.lib import colors
#     from reportlab.lib.pagesizes import A4
#     from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
#     from reportlab.lib.units import mm
#     from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, Image as RLImage
#     from reportlab.lib.enums import TA_CENTER

#     if exam_row["status"] != "Validé" or not exam_row["corrected_result"]:
#         raise ValueError("Le rapport PDF est disponible uniquement après validation médicale.")

#     output = io.BytesIO()
#     doc = SimpleDocTemplate(output, pagesize=A4, rightMargin=18*mm, leftMargin=18*mm,
#                             topMargin=16*mm, bottomMargin=16*mm)
#     styles = getSampleStyleSheet()
#     title_style = ParagraphStyle("PulmoVisionTitle", parent=styles["Title"], textColor=colors.HexColor("#12366B"), alignment=TA_CENTER, fontSize=19)
#     small = ParagraphStyle("Small", parent=styles["BodyText"], fontSize=8, leading=11, textColor=colors.HexColor("#52627A"))
#     story = [Paragraph("PULMOVISION AI — RAPPORT D’EXAMEN RADIOLOGIQUE", title_style),
#              Paragraph("Hôpital régional de Thiès · Service de Radiologie", styles["Normal"]), Spacer(1, 8*mm)]

#     doctor_name = "Médecin habilité"
#     with db() as con:
#         if exam_row["validated_by"]:
#             row = con.execute("SELECT full_name FROM users WHERE id=?", (exam_row["validated_by"],)).fetchone()
#             if row:
#                 doctor_name = row["full_name"]

#     data = [
#         ["Référence", f"RA-{exam_row['id']:04d}"],
#         ["Code patient", str(exam_row["patient_code"])],
#         ["Âge / Sexe", f"{exam_row['patient_age'] or 'Non renseigné'} / {exam_row['patient_sex'] or 'Non renseigné'}"],
#         ["Date de l'analyse", str(exam_row["created_at"])],
#         ["Résultat IA", str(exam_row["ai_result"])],
#         ["Confiance IA", f"{(exam_row['probability'] or 0)*100:.1f}%"],
#         ["Conclusion médicale validée", str(exam_row["corrected_result"])],
#         ["Médecin validateur", doctor_name],
#         ["Date de validation", str(exam_row["validated_at"] or "Non renseignée")],
#         ["Commentaire médical", str(exam_row["doctor_comment"] or "Aucun commentaire")],
#     ]
#     table = Table(data, colWidths=[53*mm, 115*mm])
#     table.setStyle(TableStyle([
#         ("BACKGROUND", (0,0), (0,-1), colors.HexColor("#EAF2FF")),
#         ("TEXTCOLOR", (0,0), (0,-1), colors.HexColor("#12366B")),
#         ("GRID", (0,0), (-1,-1), 0.4, colors.HexColor("#D5E1F0")),
#         ("VALIGN", (0,0), (-1,-1), "TOP"),
#         ("LEFTPADDING", (0,0), (-1,-1), 7), ("RIGHTPADDING", (0,0), (-1,-1), 7),
#         ("TOPPADDING", (0,0), (-1,-1), 6), ("BOTTOMPADDING", (0,0), (-1,-1), 6),
#     ]))
#     story += [table, Spacer(1, 7*mm), Paragraph("Radiographie thoracique associée à l’examen", styles["Heading2"])]
#     original = image_from_blob(exam_row["image_blob"])
#     if original:
#         image_buffer = io.BytesIO()
#         original.save(image_buffer, format="PNG")
#         image_buffer.seek(0)
#         story.append(RLImage(image_buffer, width=105*mm, height=75*mm, kind="proportional"))
#     story += [Spacer(1, 5*mm), Paragraph("Document généré par PULMOVISION AI. La conclusion ci-dessus correspond à la validation enregistrée par le médecin. Ce document ne remplace pas le dossier médical officiel ni la signature réglementaire requise.", small)]
#     doc.build(story)
#     output.seek(0)
#     return output.getvalue()


# def create_exam(patient_code, age, sex, filename, blob, result, probability):
#     with db() as con:
#         con.execute("""INSERT INTO exams(patient_code,patient_age,patient_sex,image_name,image_blob,
#             ai_result,probability,status,created_by,created_at)
#             VALUES(?,?,?,?,?,?,?,?,?,?)""",
#             (patient_code, age, sex, filename, blob, result, probability, "À valider",
#              USER["id"], datetime.now().isoformat(timespec="seconds")))
#     audit("Nouvelle analyse", f"Patient {patient_code} - {result}")

# def status_badge(status):
#     colors = {"À valider":"#fff1d6","Validé":"#d9fbe9","À revoir":"#fff3c4","Rejeté":"#ffe0e0"}
#     return f"<span style='background:{colors.get(status,'#edf2f7')};padding:5px 10px;border-radius:20px;font-weight:700;font-size:12px'>{status}</span>"

# def exam_dataframe(rows):
#     data = []
#     for r in rows:
#         data.append({
#             "ID": f"RA-{r['id']:04d}", "Patient": r["patient_code"],
#             "Résultat IA": r["ai_result"] or "Non disponible",
#             "Confiance": f"{(r['probability'] or 0)*100:.1f}%",
#             "Statut": r["status"], "Créé le": r["created_at"][:16].replace("T"," ")
#         })
#     return pd.DataFrame(data)

# # --------------------------- SIDEBAR ---------------------------
# with st.sidebar:
#     st.markdown("## 🫁 PULMOVISION AI")
#     if PROFILE_PATH.exists():
#         st.image(str(PROFILE_PATH), width=82)
#     st.markdown(f"**{USER['full_name']}**")
#     st.caption(f"Rôle : {ROLE}")
#     st.divider()

#     pages = ["Accueil", "Analyse patient", "Validation médicale", "Galerie", "Performance"]
#     if can_medical_records() or is_admin():
#         pages += ["Dossiers & rapports", "Historique médical"]
#     if is_admin():
#         pages += ["Utilisateurs", "Journal d'audit", "Paramètres"]

#     if "active_page" not in st.session_state or st.session_state["active_page"] not in pages:
#         st.session_state["active_page"] = "Accueil"
#     if st.session_state.get("quick_page") in pages:
#         st.session_state["active_page"] = st.session_state.pop("quick_page")
#     page = st.radio("NAVIGATION", pages, key="active_page", label_visibility="collapsed")
#     if st.session_state.get("quick_page") in pages:
#         page = st.session_state.pop("quick_page")
#     st.divider()
#     st.markdown("🔐 **Accès sécurisé**")
#     st.caption("Les permissions sont appliquées selon votre rôle.")
#     if st.button("Déconnexion", use_container_width=True):
#         audit("Déconnexion", "Fermeture de session")
#         del st.session_state["user"]
#         st.rerun()

# # --------------------------- TOP HEADER ---------------------------
# head_a, head_b, head_c = st.columns([1.15, 3.0, 1.9], vertical_alignment="center")
# with head_a:
#     st.markdown(
#         "<div style='font-size:12px;font-weight:900;line-height:1.3;color:#eaf4ff'>✚ HÔPITAL RÉGIONAL DE THIÈS"
#         "<br><span style='font-size:10px;color:#7ebdff'>SERVICE DE RADIOLOGIE</span></div>",
#         unsafe_allow_html=True
#     )
# with head_b:
#     st.markdown(
#         "<div style='font-size:26px;font-weight:900;letter-spacing:.5px;color:#fff'>🫁 PULMO"
#         "<span style='color:#16c8ff'>VISION</span> AI</div>"
#         "<div style='font-size:11px;color:#b8d4ff'>Plateforme intelligente d’analyse des radiographies thoraciques</div>",
#         unsafe_allow_html=True
#     )
# with head_c:
#     avatar_html = ""
#     if PROFILE_PATH.exists():
#         try:
#             avatar_bytes = PROFILE_PATH.read_bytes()
#             avatar_b64 = base64.b64encode(avatar_bytes).decode("ascii")
#             avatar_ext = PROFILE_PATH.suffix.lower().replace(".", "")
#             avatar_mime = "image/png" if avatar_ext == "png" else "image/webp" if avatar_ext == "webp" else "image/jpeg"
#             avatar_html = f"<img src='data:{avatar_mime};base64,{avatar_b64}' class='top-avatar' alt='Photo de profil'>"
#         except Exception:
#             avatar_html = "<div class='top-avatar-fallback'>👤</div>"
#     else:
#         avatar_html = "<div class='top-avatar-fallback'>👤</div>"

#     st.markdown(
#         "<div class='top-user-area'>"
#         "<div class='top-status'><span class='status-light'></span>SYSTÈME OPÉRATIONNEL</div>"
#         "<div class='top-user-line'>"
#         "<div class='alarm-wrap'><span class='alarm-icon'>🔔</span><span class='alarm-dot'>!</span></div>"
#         + avatar_html +
#         f"<div class='top-user-name'><b>{USER['full_name']}</b><span>● {ROLE}</span></div>"
#         "</div></div>",
#         unsafe_allow_html=True
#     )
# st.markdown("<div style='height:2px;background:linear-gradient(90deg,#168dff,#22d8ff,#7a43ff);margin:8px 0 13px'></div>", unsafe_allow_html=True)

# # --------------------------- PAGES ---------------------------
# if page == "Accueil":
#     rows = get_exams("WHERE created_by=?", (USER["id"],)) if ROLE == "Opérateur" else get_exams()
#     total = len(rows)
#     pending = sum(r["status"] == "À valider" for r in rows)
#     validated = sum(r["status"] == "Validé" for r in rows)
#     pneumonia = sum(r["ai_result"] == "PNEUMONIA" for r in rows)
#     latest = rows[0] if rows else None

#     kpis = st.columns(5, gap="small")
#     with kpis[0]: metric_card("Examens enregistrés", total, "Dossiers présents", "▱")
#     with kpis[1]: metric_card("Analyses IA réalisées", total, "Prédictions enregistrées", "✦")
#     with kpis[2]: metric_card("Validations médicales", validated, "Décisions enregistrées", "✓")
#     with kpis[3]: metric_card("Résultats PNEUMONIA", pneumonia, "À confirmer médicalement", "🫁")
#     with kpis[4]: metric_card("Examens en attente", pending, "File de validation", "◷")

#     st.markdown("<div style='height:7px'></div><div class='panel' style='padding:10px 14px;margin-bottom:7px'><span style='font-size:18px;font-weight:900;color:#fff'>🫁 Analyse d’une radiographie thoracique</span><span style='float:right;color:#7ecbff;font-size:10px'>VGG16 · GRAD-CAM · VALIDATION MÉDICALE</span></div>", unsafe_allow_html=True)

#     left, center, right = st.columns([0.72,1.55,1.0], gap="small")
#     with left:
#         st.markdown("<div class='panel'><h4>Parcours d’analyse</h4>", unsafe_allow_html=True)
#         for n, title, sub in [("1","Importation","Image thoracique"),("2","Prétraitement","224 × 224"),("3","Prédiction","VGG16"),("4","Explication","Grad-CAM"),("5","Validation","Médecin")]:
#             st.markdown(f"<div style='padding:8px 2px;border-bottom:1px solid #173b6c'><span style='color:#42e5a7;font-weight:900'>{n}</span> &nbsp;<b style='color:#f4f8ff;font-size:11px'>{title}</b><br><span style='color:#9dbde8;font-size:10px;margin-left:22px'>{sub}</span></div>", unsafe_allow_html=True)
#         st.markdown("</div>", unsafe_allow_html=True)
#         if st.button("▶ Nouvelle analyse", type="primary", use_container_width=True):
#             st.session_state["quick_page"] = "Analyse patient"
#             st.rerun()

#     with center:
#         st.markdown("<div class='panel'><h3>🩻 Radiographie originale & localisation Grad-CAM</h3>", unsafe_allow_html=True)
#         if latest:
#             im = image_from_blob(latest["image_blob"])
#             if im:
#                 try:
#                     target = "PNEUMONIA" if latest["ai_result"] == "PNEUMONIA" else "NORMAL"
#                     cam_original, cam_overlay, _, _ = create_lung_gradcam(im, target)
#                     render_gradcam_pair(cam_original, cam_overlay)
#                 except Exception as exc:
#                     st.warning(f"Grad-CAM indisponible : {exc}")
#                     st.image(im, use_container_width=True)
#                 st.caption(f"Examen RA-{latest['id']:04d} · Patient {latest['patient_code']} · {latest['created_at'][:16].replace('T',' ')}")
#             else:
#                 st.warning("L’image de cet examen ne peut pas être affichée.")
#         else:
#             st.markdown("<div style='padding:42px 8px;text-align:center;border:1px dashed #2867a8;border-radius:12px;background:#071a38;color:#b8d4ff'>🩻<br><br><b>Aucune radiographie enregistrée</b><br><span style='font-size:11px'>L’image et sa carte Grad-CAM apparaîtront après la première analyse.</span></div>", unsafe_allow_html=True)
#         st.markdown("</div>", unsafe_allow_html=True)

#     with right:
#         st.markdown("<div class='panel'><h4>Résultat de l’analyse IA</h4>", unsafe_allow_html=True)
#         if latest:
#             label = latest["ai_result"] or "Non disponible"
#             conf = (latest["probability"] or 0) * 100
#             color = "#ff617d" if label == "PNEUMONIA" else "#36e6ad"
#             title = "PNEUMONIE DÉTECTÉE" if label == "PNEUMONIA" else label
#             badge_class = "result-pneumonia" if label == "PNEUMONIA" else "result-normal"
#             st.markdown(f"<div class='{badge_class}'>{'🫁 ' if label == 'PNEUMONIA' else '✓ '}{title}</div>", unsafe_allow_html=True)
#             st.markdown(f"<div style='padding:11px 0 4px;color:#dcecff;font-size:11px'>Confiance indicative <b style='float:right;color:#43e6ad;font-size:17px'>{conf:.1f}%</b></div><div style='height:8px;background:#18365d;border-radius:10px;overflow:hidden'><div style='width:{conf:.1f}%;height:8px;background:linear-gradient(90deg,#00c98d,#a6ff5d)'></div></div>", unsafe_allow_html=True)
#             st.markdown(f"<p style='font-size:11px;margin-top:12px'>Statut : <b>{latest['status']}</b></p>", unsafe_allow_html=True)
#             st.caption("Résultat algorithmique à confirmer par un médecin.")
#         else:
#             st.markdown("<div style='padding:32px 6px;text-align:center;color:#b8d4ff'>En attente d’une radiographie pour afficher le résultat du modèle.</div>", unsafe_allow_html=True)
#         st.markdown("</div>", unsafe_allow_html=True)
#         if st.button("🩺 Soumettre au médecin", use_container_width=True):
#             st.session_state["quick_page"] = "Validation médicale"
#             st.rerun()

#     # ---------- CARTES DES TROIS ESPACES PROFESSIONNELS ----------
#     role_columns = st.columns(3, gap="medium")
#     role_cards = [
#         {
#             "column": role_columns[0],
#             "title": "🛡️ Espace Administrateur",
#             "image": ASSET_DIR / "admin_workspace.jpg",
#             "color": "#8b4dff",
#             "background": "linear-gradient(145deg,#25135c,#0b2048)",
#             "items": ["Gestion des utilisateurs et des rôles",
#                       "Paramétrage du système et du modèle IA",
#                       "Suivi des activités et audit"],
#             "button": "Accéder à l'administration",
#             "allowed": is_admin(),
#             "target": "Utilisateurs",
#             "key": "role_admin",
#         },
#         {
#             "column": role_columns[1],
#             "title": "🩺 Espace Médecin (Radiologue)",
#             "image": ASSET_DIR / "doctor_workspace.jpg",
#             "color": "#00d99a",
#             "background": "linear-gradient(145deg,#073f49,#0b2048)",
#             "items": ["Consulter les analyses IA et Grad-CAM",
#                       "Valider ou rejeter une conclusion",
#                       "Générer les rapports médicaux PDF"],
#             "button": "Accéder à l'espace médecin",
#             "allowed": can_validate(),
#             "target": "Validation médicale",
#             "key": "role_doctor",
#         },
#         {
#             "column": role_columns[2],
#             "title": "👩🏾‍⚕️ Espace Opérateur",
#             "image": ASSET_DIR / "operator_workspace.jpg",
#             "color": "#168dff",
#             "background": "linear-gradient(145deg,#092e68,#0b2048)",
#             "items": ["Enregistrer les patients",
#                       "Importer les radiographies et lancer l'IA",
#                       "Suivre les examens"],
#             "button": "Accéder à l'espace opérateur",
#             "allowed": ROLE == "Opérateur",
#             "target": "Analyse patient",
#             "key": "role_operator",
#         },
#     ]

#     for card in role_cards:
#         with card["column"]:
#             st.markdown(
#                 f"<div style='border:1px solid {card['color']};"
#                 f"border-radius:16px 16px 0 0;padding:13px 14px 9px;"
#                 f"background:{card['background']};min-height:78px;"
#                 f"box-shadow:0 0 17px {card['color']}33'>"
#                 f"<div style='font-size:17px;font-weight:900;color:#fff'>"
#                 f"{card['title']}</div></div>",
#                 unsafe_allow_html=True,
#             )
#             if card["image"].exists():
#                 st.image(str(card["image"]), use_container_width=True)
#             st.markdown(
#                 f"<div style='background:{card['background']};"
#                 f"border:1px solid {card['color']};border-top:0;"
#                 f"border-radius:0 0 16px 16px;padding:12px 14px 8px;"
#                 f"min-height:148px;box-shadow:0 8px 22px rgba(0,0,0,.22)'>"
#                 + "".join(
#                     f"<div style='display:flex;gap:8px;align-items:flex-start;"
#                     f"margin:7px 0;color:#e8f2ff;font-size:12px'>"
#                     f"<span style='color:#38e7ad;font-weight:900'>✓</span>"
#                     f"<span>{item}</span></div>"
#                     for item in card["items"]
#                 )
#                 + "</div>",
#                 unsafe_allow_html=True,
#             )
#             if card["allowed"]:
#                 if st.button("Accéder  →", key=card["key"], use_container_width=True, type="primary"):
#                     st.session_state["quick_page"] = card["target"]
#                     st.rerun()
#             else:
#                 st.button("Accès réservé à votre rôle", key=card["key"] + "_disabled",
#                           use_container_width=True, disabled=True)

#     st.markdown("<div style='text-align:center;color:#91b5e7;font-size:10px;padding:6px'>PULMOVISION AI · VGG16 (Transfer Learning) · Grad-CAM explicatif · Validation médicale obligatoire</div>", unsafe_allow_html=True)

# elif page == "Analyse patient":
#     st.title("🩻 Analyse d'un patient")
#     st.caption("Importez une radiographie thoracique. Le modèle VGG16 doit être présent dans le projet.")
#     with st.form("new_exam_form"):
#         c1, c2, c3 = st.columns(3)
#         with c1: patient_code = st.text_input("Code patient *", placeholder="Ex. PAT-0001")
#         with c2: age = st.number_input("Âge", min_value=0, max_value=120, value=30)
#         with c3: sex = st.selectbox("Sexe", ["Non renseigné","Femme","Homme"])
#         uploaded = st.file_uploader("Radiographie thoracique", type=["png","jpg","jpeg"])
#         submit = st.form_submit_button("Lancer l'analyse IA", type="primary", use_container_width=True)
#     if submit:
#         if not patient_code.strip() or uploaded is None:
#             st.error("Veuillez renseigner le code patient et importer une image.")
#         else:
#             pil = Image.open(uploaded).convert("RGB")
#             with st.spinner("Analyse de la radiographie en cours..."):
#                 label, confidence, error = predict_xray(pil)
#             if error:
#                 st.error(error)
#                 st.info("Placez votre modèle entraîné dans le dossier du projet. L'application ne simulera pas de prédiction.")
#             else:
#                 buffer = io.BytesIO()
#                 pil.save(buffer, format="JPEG", quality=92)
#                 create_exam(patient_code.strip(), int(age), sex, uploaded.name, buffer.getvalue(), label, confidence)
#                 st.session_state["last_exam_result"] = (label, confidence, pil)
#                 st.success("Analyse terminée et enregistrée. Elle attend une validation médicale.")
#     if "last_exam_result" in st.session_state:
#         label, confidence, pil = st.session_state["last_exam_result"]
#         x, y = st.columns([1.5, 1], gap="large")
#         with x:
#             if label == "PNEUMONIA":
#                 try:
#                     cam_base, cam_overlay, cam_probability, segmentation_status = create_lung_gradcam(pil, "PNEUMONIA")
#                     render_gradcam_pair(cam_base, cam_overlay)
#                     if segmentation_status != "U-Net":
#                         st.caption(
#                             "Le modèle U-Net entraîné n'est pas installé : le masque thoracique est approximatif "
#                             "et ne constitue pas une segmentation anatomique des poumons."
#                         )
#                 except Exception as cam_error:
#                     st.image(pil, caption="Radiographie analysée", use_container_width=True)
#                     st.warning(f"Visualisation Grad-CAM indisponible : {cam_error}")
#             else:
#                 st.image(pil, caption="Radiographie analysée", use_container_width=True)
#         with y:
#             if label == "PNEUMONIA":
#                 st.error("Résultat IA : PNEUMONIA")
#             else:
#                 st.success("Résultat IA : NORMAL")
#             st.metric("Confiance du modèle", f"{confidence*100:.1f}%")
#             if label == "PNEUMONIA":
#                 st.caption("La carte met en évidence les régions ayant contribué à la prédiction ; ce n'est pas une lésion confirmée.")
#             st.warning("Résultat algorithmique à interpréter et confirmer par un médecin. Ne pas utiliser seul pour une décision clinique.")

# elif page == "Validation médicale":
#     if not can_validate():
#         st.error("Accès réservé au rôle Radiologue / Médecin.")
#         st.stop()
#     st.title("🛡️ Validation médicale")
#     st.caption("Le médecin examine le résultat IA et consigne sa décision.")
#     rows = get_exams("WHERE status='À valider'")
#     if not rows:
#         st.success("Aucune analyse en attente.")
#     for r in rows:
#         with st.expander(f"RA-{r['id']:04d} · {r['patient_code']} · {r['ai_result']} · {r['created_at'][:16]}"):
#             col1, col2 = st.columns([1.5,1], gap="large")
#             with col1:
#                 im = image_from_blob(r["image_blob"])
#                 if im:
#                     if r["ai_result"] == "PNEUMONIA":
#                         try:
#                             original_cam, overlay_cam, cam_probability, segmentation_status = create_lung_gradcam(im, "PNEUMONIA")
#                             render_gradcam_pair(original_cam, overlay_cam)
#                             st.caption("Grad-CAM visualise les activations associées à la prédiction, pas une lésion confirmée."
#                                        + ("" if segmentation_status == "U-Net" else " Le masque thoracique est approximatif, pas une segmentation anatomique des poumons."))
#                         except Exception as cam_error:
#                             st.image(im, caption="Radiographie originale", use_container_width=True)
#                             st.warning(f"Grad-CAM indisponible : {cam_error}")
#                     else:
#                         st.image(im, caption="Radiographie originale", use_container_width=True)
#             with col2:
#                 st.write(f"**Résultat IA :** {r['ai_result']}")
#                 st.write(f"**Confiance IA :** {(r['probability'] or 0)*100:.1f}%")
#                 corrected = st.selectbox("Conclusion médicale", ["NORMAL","PNEUMONIA","Indéterminé"], key=f"corr_{r['id']}")
#                 comment = st.text_area("Commentaire du médecin", key=f"comment_{r['id']}")
#                 action = st.radio("Décision", ["Valider","À revoir","Rejeter"], horizontal=True, key=f"action_{r['id']}")
#                 if st.button("Enregistrer la décision", key=f"save_{r['id']}", type="primary"):
#                     status = {"Valider":"Validé","À revoir":"À revoir","Rejeter":"Rejeté"}[action]
#                     with db() as con:
#                         con.execute("""UPDATE exams SET status=?,doctor_comment=?,corrected_result=?,
#                             validated_by=?,validated_at=? WHERE id=?""",
#                             (status, comment, corrected, USER["id"], datetime.now().isoformat(timespec="seconds"), r["id"]))
#                     audit("Validation médicale", f"RA-{r['id']} : {status} / {corrected}")
#                     st.success("Décision médicale enregistrée.")
#                     st.rerun()

# elif page == "Galerie":
#     st.title("🖼️ Galerie des radiographies")
#     if ROLE == "Opérateur":
#         rows = get_exams("WHERE created_by=?", (USER["id"],))
#     elif ROLE == "Radiologue / Médecin":
#         rows = get_exams()
#     else:
#         rows = []
#     if not rows:
#         st.info("Aucune image enregistrée.")
#     else:
#         search = st.text_input("Rechercher par code patient")
#         filtered = [r for r in rows if search.lower() in r["patient_code"].lower()]
#         for r in filtered:
#             with st.expander(f"{r['patient_code']} · {r['ai_result']} · {r['status']}"):
#                 im = image_from_blob(r["image_blob"])
#                 if im: st.image(im, width=480)
#                 st.write(f"Statut : {r['status']} | Créé le : {r['created_at'][:16]}")

# elif page == "Performance":
#     st.title("📊 Performance de la plateforme")
#     rows = get_exams("WHERE created_by=?", (USER["id"],)) if ROLE == "Opérateur" else get_exams()
#     if rows:
#         df = pd.DataFrame([dict(r) for r in rows])
#         c1, c2 = st.columns(2)
#         with c1:
#             st.subheader("Répartition des résultats IA")
#             st.bar_chart(df["ai_result"].fillna("Inconnu").value_counts())
#         with c2:
#             st.subheader("Statut des examens")
#             st.bar_chart(df["status"].value_counts())
#         st.metric("Nombre total d'examens", len(df))
#         st.caption("Ces statistiques décrivent l'activité enregistrée, pas la performance clinique du modèle.")
#     else:
#         st.info("Les graphiques apparaîtront après les premières analyses.")

# elif page == "Dossiers & rapports":
#     if not (can_medical_records() or is_admin()):
#         st.error("Accès réservé aux médecins habilités et administrateurs.")
#         st.stop()
#     st.title("📁 Dossiers médicaux & rapports")
#     rows = get_exams()
#     if rows:
#         df = exam_dataframe(rows)
#         st.dataframe(df, use_container_width=True, hide_index=True)
#         selected = st.selectbox("Choisir un examen", [r["id"] for r in rows],
#                                 format_func=lambda x: f"RA-{x:04d} · {next(r['patient_code'] for r in rows if r['id']==x)}")
#         r = next(r for r in rows if r["id"] == selected)
#         st.markdown("#### Détail du dossier")
#         col1, col2 = st.columns(2)
#         with col1:
#             im = image_from_blob(r["image_blob"])
#             if im: st.image(im, use_container_width=True)
#         with col2:
#             st.write(f"**Patient :** {r['patient_code']}")
#             st.write(f"**Résultat IA :** {r['ai_result']}")
#             st.write(f"**Conclusion médicale :** {r['corrected_result'] or 'Non renseignée'}")
#             st.write(f"**Statut :** {r['status']}")
#             st.write(f"**Commentaire :** {r['doctor_comment'] or 'Aucun'}")
#             if r["status"] == "Validé":
#                 try:
#                     pdf_bytes = build_medical_pdf(r)
#                     st.download_button(
#                         "📄 Télécharger le rapport médical PDF",
#                         data=pdf_bytes,
#                         file_name=f"PULMOVISION AI_Rapport_RA_{r['id']:04d}.pdf",
#                         mime="application/pdf",
#                         type="primary",
#                     )
#                 except Exception as pdf_error:
#                     st.error(f"Impossible de générer le PDF : {pdf_error}")
#             else:
#                 st.info("Le rapport PDF sera disponible après validation par le médecin.")
#     else:
#         st.info("Aucun dossier disponible.")

# elif page == "Historique médical":
#     if not (can_medical_records() or is_admin()):
#         st.error("Accès réservé aux médecins habilités et administrateurs.")
#         st.stop()
#     st.title("🕘 Historique médical")
#     rows = get_exams()
#     if rows:
#         st.dataframe(exam_dataframe(rows), use_container_width=True, hide_index=True)
#     else:
#         st.info("Aucun historique disponible.")

# elif page == "Utilisateurs":
#     if not is_admin():
#         st.error("Accès réservé à l'administrateur.")
#         st.stop()
#     st.title("👥 Gestion des utilisateurs")
#     st.subheader("Créer un compte")
#     with st.form("create_user"):
#         c1,c2 = st.columns(2)
#         with c1:
#             new_username = st.text_input("Identifiant")
#             full_name = st.text_input("Nom complet")
#         with c2:
#             new_role = st.selectbox("Rôle", ROLES)
#             new_password = st.text_input("Mot de passe temporaire", type="password")
#         create = st.form_submit_button("Créer l'utilisateur", type="primary")
#     if create:
#         if not new_username.strip() or not full_name.strip() or len(new_password) < 10:
#             st.error("Renseignez tous les champs. Le mot de passe doit contenir au moins 10 caractères.")
#         else:
#             try:
#                 with db() as con:
#                     con.execute("INSERT INTO users(username,full_name,role,password_hash,active,created_at) VALUES(?,?,?,?,1,?)",
#                         (new_username.strip(),full_name.strip(),new_role,hash_password(new_password),datetime.now().isoformat(timespec="seconds")))
#                 audit("Création utilisateur", f"{new_username} / {new_role}")
#                 st.success("Compte créé.")
#                 st.rerun()
#             except sqlite3.IntegrityError:
#                 st.error("Cet identifiant existe déjà.")
#     st.subheader("Comptes existants")
#     users = all_users()
#     st.dataframe(users, use_container_width=True, hide_index=True)
#     st.caption("Pour désactiver ou réactiver un compte, sélectionnez son identifiant ci-dessous.")
#     if not users.empty:
#         uid = st.selectbox("Utilisateur", users["id"].tolist())
#         selected_user = users[users["id"] == uid].iloc[0]
#         new_active = st.toggle("Compte actif", value=bool(selected_user["active"]), key=f"active_{uid}")
#         if st.button("Enregistrer le statut"):
#             with db() as con:
#                 con.execute("UPDATE users SET active=? WHERE id=?", (int(new_active), int(uid)))
#             audit("Modification utilisateur", f"ID {uid} actif={new_active}")
#             st.success("Statut mis à jour.")
#             st.rerun()

# elif page == "Journal d'audit":
#     if not is_admin():
#         st.error("Accès réservé à l'administrateur.")
#         st.stop()
#     st.title("🧾 Journal d'audit")
#     with db() as con:
#         logs = pd.read_sql_query("SELECT username,action,details,created_at FROM audit ORDER BY id DESC LIMIT 500", con)
#     st.dataframe(logs, use_container_width=True, hide_index=True)

# elif page == "Paramètres":
#     if not is_admin():
#         st.error("Accès réservé à l'administrateur.")
#         st.stop()
#     st.title("⚙️ Paramètres de la plateforme")
#     st.write("**Base de données :** SQLite locale")
#     model_path = find_model()
#     st.write(f"**Modèle IA :** {model_path.name if model_path else 'Non installé'}")
#     st.write("**Architecture attendue :** VGG16, entrée 224×224×3, sortie sigmoid binaire.")
#     st.warning("Avant déploiement hospitalier, remplacez SQLite local par une base sécurisée, activez HTTPS/MFA et configurez les sauvegardes.")

# # --------------------------- FOOTER ---------------------------
# st.divider()
# st.caption("PULMOVISION AI · Aide à la décision radiologique · Une sortie IA ne remplace jamais l'interprétation et la validation d'un professionnel de santé.")
# Fin
# Fin 3
# from __future__ import annotations

# import os
# import base64
# import io
# import sqlite3
# import hashlib
# import secrets
# import hmac
# import json
# from datetime import datetime
# from pathlib import Path
# from typing import Optional

# import numpy as np
# import pandas as pd
# import streamlit as st
# from PIL import Image, ImageEnhance, ImageOps, ImageFilter

# # --------------------------- CONFIGURATION ---------------------------
# APP_DIR = Path(__file__).parent
# ASSET_DIR = APP_DIR / "assets"
# DB_PATH = APP_DIR / "pulmovision_ai.db"
# MODEL_CANDIDATES = [
#     APP_DIR / "RadiologyAI_VGG16.keras",
#     APP_DIR / "artifacts" / "RadiologyAI_VGG16.keras",
#     APP_DIR / "modele_vgg16.keras",
#     APP_DIR / "artifacts" / "model.keras",
#     APP_DIR / "artifacts" / "modele_vgg16.keras",
# ]
# LUNG_MODEL_CANDIDATES = [
#     APP_DIR / "PULMOVISION_UNET_VGG16.keras",
#     APP_DIR / "artifacts" / "PULMOVISION_UNET_VGG16.keras",
#     APP_DIR / "artifacts" / "lung_unet_vgg16.keras",
#     APP_DIR / "lung_unet_vgg16.keras",
#     APP_DIR / "artifacts" / "lung_unet.keras",
#     APP_DIR / "lung_unet.keras",
# ]
# PROFILE_PATH = ASSET_DIR / "profil_medecin.png"
# HERO_PATH = ASSET_DIR / "hero_poumon.jpg"

# st.set_page_config(
#     page_title="PULMOVISION AI | Intelligent Chest Imaging",
#     page_icon="🫁",
#     layout="wide",
#     initial_sidebar_state="expanded",
# )

# ROLES = ["Administrateur", "Radiologue / Médecin", "Opérateur"]
# STATUSES = ["À valider", "Validé", "À revoir", "Rejeté"]

# # --------------------------- STYLE ---------------------------
# st.markdown("""
# <style>
# @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700;800&display=swap');
# :root{--bg:#06142f;--panel:#0b2148;--line:#174b91;--cyan:#16c8ff;--blue:#176bff;--violet:#743cff;--green:#00d99a}
# html,body,[class*="css"]{font-family:'DM Sans',sans-serif}
# .stApp{background:radial-gradient(ellipse at 72% 0%,#102c66 0%,#071a3a 43%,#040d20 100%);color:#f3f7ff}
# [data-testid="stHeader"],[data-testid="stToolbar"]{background:rgba(4,13,32,.98)!important;color:white!important}
# [data-testid="stHeader"]{height:2.7rem!important;z-index:999}
# [data-testid="stAppViewBlockContainer"],section.main>div.block-container,.block-container{padding-top:3.65rem!important;padding-bottom:1.4rem!important;max-width:1900px}
# h1,h2,h3,h4{color:#f4f8ff!important;letter-spacing:-.35px}
# p,label,[data-testid="stCaptionContainer"]{color:#d4e2fb}
# [data-testid="stSidebar"]{background:linear-gradient(180deg,#06132c 0%,#081e43 100%);border-right:1px solid #14539a}
# [data-testid="stSidebar"] *{color:#edf5ff!important}
# [data-testid="stSidebar"] .stButton button{background:linear-gradient(110deg,#172f67,#0b2857);color:white;border:1px solid rgba(90,160,255,.3);border-radius:12px;font-weight:700;min-height:42px}
# [data-testid="stSidebar"] .stButton button:hover{background:linear-gradient(110deg,#713cff,#087cff);border-color:#5caeff}
# .hero{border-radius:18px;padding:20px 24px;color:white;background:linear-gradient(110deg,rgba(9,36,82,.98),rgba(16,65,130,.78),rgba(15,35,84,.96));border:1px solid #1878d8;box-shadow:0 0 24px rgba(0,144,255,.18),inset 0 0 30px rgba(39,112,255,.08);margin:2px 0 12px}
# .hero h1{font-size:clamp(24px,2.7vw,36px);line-height:1.12;margin:8px 0;color:white!important}
# .hero p{font-size:14px;color:#c9ddff;margin-bottom:0}
# .kpi{background:linear-gradient(145deg,#102c5a,#091b3b);border:1px solid #1c5eaa;border-radius:15px;padding:12px 14px;box-shadow:0 7px 22px rgba(0,0,0,.2);min-height:96px}
# .kpi-label{font-size:12px;color:#a9c8f5;font-weight:700}.kpi-value{font-size:27px;color:white;font-weight:800;margin-top:4px}.kpi-note{font-size:11px;color:#39e6b0}
# .panel,.role-card{background:linear-gradient(145deg,#0d2854,#081a39);border:1px solid #1b579d;border-radius:16px;padding:14px;box-shadow:0 7px 22px rgba(0,0,0,.2)}
# .role-card{height:100%;min-height:165px}
# @media (max-width: 900px){
#   [data-testid="stHorizontalBlock"]{gap:12px!important}
# }
# @media (max-width: 680px){
#   .hero{padding:16px}
#   .hero h1{font-size:24px}
# }.role-card h4{margin-top:0;color:white!important}
# div.stButton>button[kind="primary"],.stDownloadButton button{background:linear-gradient(100deg,#6535ff,#087dff);border:1px solid #4c9eff;border-radius:12px;color:white;font-weight:800}
# .stButton button,.stDownloadButton button{border-radius:11px}
# .stTextInput input,.stNumberInput input,.stTextArea textarea,[data-baseweb="select"]>div{background:#071a38!important;color:#f4f8ff!important;border:1px solid #28558d!important;border-radius:10px!important}
# [data-testid="stFileUploader"] section{background:#071a38;border:1px dashed #3985d5;border-radius:13px}
# [data-testid="stMetric"]{background:linear-gradient(145deg,#102b56,#091b39);border:1px solid #1b579d;padding:12px;border-radius:14px}
# [data-testid="stMetric"] *{color:white!important}
# [data-testid="stExpander"]{background:#0a2045;border:1px solid #1b579d;border-radius:12px}
# .gradcam-frame{background:#06142f;border:1px solid #2787ff;border-radius:13px;padding:8px;box-shadow:0 0 16px rgba(0,110,255,.22)}
# .gradcam-label{font-size:11px;font-weight:800;letter-spacing:.6px;text-align:center;color:#c8dcff;padding:3px 0 7px}

# /* ---------- Paire Radiographie / Grad-CAM (style identique à la maquette) ---------- */
# .cam-pair{display:grid;grid-template-columns:1fr 1fr;gap:12px;width:100%}
# .cam-card{position:relative;background:#06142f;border:1.5px solid #2f7dff;border-radius:14px;
#   padding:36px 8px 8px;box-shadow:0 0 18px rgba(0,120,255,.30),inset 0 0 14px rgba(20,80,200,.15)}
# .cam-card img{width:100%;height:auto;display:block;border-radius:9px;object-fit:contain;background:#020916}
# @media(max-width:620px){.cam-pair{grid-template-columns:1fr}.cam-card{padding-top:36px}}
# .cam-pill{position:absolute;top:8px;left:50%;transform:translateX(-50%);white-space:nowrap;
#   font-size:11px;font-weight:800;color:#fff;padding:4px 16px;border-radius:9px;letter-spacing:.2px;z-index:3}
# .cam-pill.orig{background:linear-gradient(100deg,#1c5fd1,#2a8cff);border:1px solid #6db3ff}
# .cam-pill.heat{background:linear-gradient(100deg,#5a2fd8,#8a4dff);border:1px solid #b99aff}
# .cam-side{position:absolute;top:44px;left:16px;color:#fff;font-weight:800;font-size:13px;
#   text-shadow:0 0 6px #000;z-index:2}
# .cam-expand{position:absolute;right:16px;bottom:16px;width:24px;height:24px;border-radius:7px;
#   background:rgba(8,28,64,.85);border:1px solid #4aa0ff;color:#fff;font-size:13px;
#   display:flex;align-items:center;justify-content:center;z-index:2}
# .cam-legend{display:flex;gap:14px;flex-wrap:wrap;font-size:12px;margin-top:10px}

# .top-user-area{display:flex;flex-direction:column;align-items:flex-end;gap:6px}
# .top-status{display:flex;align-items:center;gap:7px;color:#37e6ad;font-size:10px;font-weight:900;letter-spacing:.5px}
# .status-light{width:8px;height:8px;border-radius:50%;background:#18e89b;box-shadow:0 0 10px #18e89b}
# .top-user-line{display:flex;align-items:center;gap:10px}
# .alarm-wrap{position:relative;width:34px;height:34px;border:1px solid #2676c9;border-radius:50%;display:flex;align-items:center;justify-content:center;background:linear-gradient(145deg,#102e60,#071a38);box-shadow:0 0 12px #087cff44}
# .alarm-icon{font-size:21px;color:#eaf5ff;line-height:1}
# .alarm-dot{position:absolute;right:-3px;top:-4px;width:15px;height:15px;border-radius:50%;background:#ff365d;color:white;font-size:10px;font-weight:900;display:flex;align-items:center;justify-content:center;border:1px solid #071a38}
# .top-avatar{width:43px;height:43px;object-fit:cover;border-radius:50%;border:2px solid #25baff;box-shadow:0 0 13px #078bff88;display:block}
# .top-avatar-fallback{width:43px;height:43px;border-radius:50%;display:flex;align-items:center;justify-content:center;background:#173c70;border:2px solid #25baff;font-size:22px}
# .top-user-name{display:flex;flex-direction:column;gap:3px;color:#f4f8ff;font-size:11px;white-space:nowrap}
# .top-user-name span{color:#39e6ad;font-size:10px}
# .result-pneumonia{background:linear-gradient(100deg,#510b1b,#a80f2d);border:1px solid #ff4668;color:#fff;border-radius:12px;padding:13px 9px;text-align:center;font-weight:900;font-size:16px;box-shadow:0 0 18px #ff244744;transition:all .2s ease}
# .result-pneumonia:hover{background:linear-gradient(100deg,#861027,#e21b42);box-shadow:0 0 25px #ff244799;transform:translateY(-2px)}
# .result-normal{background:linear-gradient(100deg,#064333,#087d58);border:1px solid #25e6a2;color:#fff;border-radius:12px;padding:13px 9px;text-align:center;font-weight:900;font-size:16px;box-shadow:0 0 18px #00d99a33;transition:all .2s ease}
# .result-normal:hover{background:linear-gradient(100deg,#087c56,#0ab77c);box-shadow:0 0 25px #00d99a88;transform:translateY(-2px)}

# /* ---------- Cartes des espaces professionnels (style maquette) ---------- */
# [class*="st-key-rolecard_"]{border-radius:18px;padding:14px 16px 12px!important;gap:.35rem!important}
# .rc-title{display:flex;align-items:center;gap:10px;font-size:18px;font-weight:800;color:#fff;margin-bottom:10px}
# .rc-ico{width:34px;height:34px;border-radius:10px;display:flex;align-items:center;justify-content:center;
#   font-size:20px;background:rgba(255,255,255,.10);border:1px solid rgba(255,255,255,.28)}
# .rc-body{display:flex;gap:14px;align-items:stretch;flex-wrap:wrap}
# .rc-img{flex:0 0 42%;max-width:42%;min-width:150px;border-radius:12px;overflow:hidden;
#   border:1px solid rgba(255,255,255,.22);box-shadow:0 4px 16px rgba(0,0,0,.35)}
# .rc-img img{width:100%;height:100%;min-height:150px;object-fit:cover;display:block}
# .rc-list{flex:1 1 150px;display:flex;flex-direction:column;justify-content:center;gap:7px}
# .rc-item{display:flex;gap:8px;align-items:flex-start;color:#eaf3ff;font-size:12.5px;line-height:1.3}
# .rc-item b{color:#38e7ad;font-weight:900}
# .st-key-rolecard_admin{background:linear-gradient(135deg,#3a1a8f,#1a1654 60%,#0d1e4a);border:1px solid #8b4dff;box-shadow:0 0 22px #8b4dff44}
# .st-key-rolecard_doctor{background:linear-gradient(135deg,#0b6b57,#0a3b45 60%,#0b2048);border:1px solid #00d99a;box-shadow:0 0 22px #00d99a44}
# .st-key-rolecard_operator{background:linear-gradient(135deg,#0d4aa8,#0b2f6b 60%,#0b2048);border:1px solid #168dff;box-shadow:0 0 22px #168dff44}
# [class*="st-key-rolecard_"] button{border-radius:11px;font-weight:800;min-height:38px;color:#fff}
# .st-key-rolecard_admin button[kind="primary"]{background:linear-gradient(100deg,#7a43ff,#5a2fd8);border:1px solid #b99aff}
# .st-key-rolecard_doctor button[kind="primary"]{background:linear-gradient(100deg,#18c97e,#0a9f66);border:1px solid #6ff0b8}
# .st-key-rolecard_operator button[kind="primary"]{background:linear-gradient(100deg,#1c8cff,#1165d6);border:1px solid #7cc0ff}
# [class*="st-key-rolecard_"] button:disabled{opacity:.55;background:rgba(255,255,255,.07)!important;border:1px solid rgba(255,255,255,.18)!important}

# hr{border-color:#1b477e}footer{visibility:hidden}
# </style>
# """, unsafe_allow_html=True)

# # --------------------------- DATABASE ---------------------------
# def db():
#     # timeout + busy_timeout réduisent les erreurs "database is locked".
#     con = sqlite3.connect(DB_PATH, timeout=30, check_same_thread=False)
#     con.row_factory = sqlite3.Row
#     con.execute("PRAGMA busy_timeout = 30000")
#     con.execute("PRAGMA foreign_keys = ON")
#     return con

# def hash_password(password: str, salt: Optional[bytes] = None) -> str:
#     salt = salt or secrets.token_bytes(16)
#     digest = hashlib.pbkdf2_hmac("sha256", password.encode(), salt, 240_000)
#     return salt.hex() + ":" + digest.hex()

# def verify_password(password: str, stored: str) -> bool:
#     try:
#         salt_hex, digest_hex = stored.split(":")
#         candidate = hash_password(password, bytes.fromhex(salt_hex)).split(":")[1]
#         return hmac.compare_digest(candidate, digest_hex)
#     except Exception:
#         return False

# def init_db():
#     """Crée les tables et ajoute les comptes initiaux sans doublons.

#     INSERT OR IGNORE respecte la contrainte UNIQUE sur users.username.
#     La fonction peut donc être rappelée à chaque redémarrage Streamlit.
#     """
#     with db() as con:
#         con.execute("PRAGMA journal_mode = WAL")

#         con.execute("""CREATE TABLE IF NOT EXISTS users(
#             id INTEGER PRIMARY KEY AUTOINCREMENT,
#             username TEXT NOT NULL UNIQUE,
#             full_name TEXT NOT NULL,
#             role TEXT NOT NULL,
#             password_hash TEXT NOT NULL,
#             active INTEGER NOT NULL DEFAULT 1,
#             created_at TEXT NOT NULL
#         )""")

#         con.execute("""CREATE TABLE IF NOT EXISTS exams(
#             id INTEGER PRIMARY KEY AUTOINCREMENT,
#             patient_code TEXT NOT NULL,
#             patient_age INTEGER,
#             patient_sex TEXT,
#             image_name TEXT,
#             image_blob BLOB,
#             ai_result TEXT,
#             probability REAL,
#             status TEXT NOT NULL,
#             doctor_comment TEXT,
#             corrected_result TEXT,
#             created_by INTEGER NOT NULL,
#             validated_by INTEGER,
#             created_at TEXT NOT NULL,
#             validated_at TEXT
#         )""")

#         con.execute("""CREATE TABLE IF NOT EXISTS audit(
#             id INTEGER PRIMARY KEY AUTOINCREMENT,
#             username TEXT,
#             action TEXT NOT NULL,
#             details TEXT,
#             created_at TEXT NOT NULL
#         )""")

#         seed_users = [
#             ("admin", "Administrateur PULMOVISION AI", "Administrateur", "Admin@2026"),
#             ("medecin", "Dr. Radiologue Démonstration", "Radiologue / Médecin", "Medecin@2026"),
#             ("operateur", "Opérateur Démonstration", "Opérateur", "Operateur@2026"),
#         ]

#         now = datetime.now().isoformat(timespec="seconds")
#         for username, fullname, role, password in seed_users:
#             con.execute(
#                 """INSERT OR IGNORE INTO users
#                    (username, full_name, role, password_hash, active, created_at)
#                    VALUES (?, ?, ?, ?, 1, ?)""",
#                 (username, fullname, role, hash_password(password), now),
#             )

# def audit(action: str, details: str = ""):
#     user = st.session_state.get("user", {})
#     with db() as con:
#         con.execute("INSERT INTO audit(username,action,details,created_at) VALUES(?,?,?,?)",
#                     (user.get("username", "system"), action, details, datetime.now().isoformat(timespec="seconds")))

# def get_user(username: str):
#     with db() as con:
#         return con.execute("SELECT * FROM users WHERE username=? AND active=1", (username,)).fetchone()

# def all_users():
#     with db() as con:
#         return pd.read_sql_query("SELECT id,username,full_name,role,active,created_at FROM users ORDER BY id DESC", con)

# def get_exams(where="", params=()):
#     with db() as con:
#         return con.execute(f"SELECT * FROM exams {where} ORDER BY id DESC", params).fetchall()

# def current_role():
#     return st.session_state.user["role"]

# def can_medical_records():
#     # Les dossiers médicaux nominatifs sont réservés au médecin habilité.
#     return current_role() == "Radiologue / Médecin"

# def can_validate():
#     return current_role() == "Radiologue / Médecin"

# def is_admin():
#     return current_role() == "Administrateur"

# init_db()

# # --------------------------- AUTHENTICATION ---------------------------
# def login_screen():
#     left, right = st.columns([1.1, 1], gap="large")
#     with left:
#         # IMPORTANT : chaque bloc HTML est complet dans un seul st.markdown.
#         # Ne pas ouvrir une balise dans un appel et la fermer dans un autre :
#         # cela peut perturber le DOM lors des reruns Streamlit.
#         st.markdown(
#             """
#             <div class="hero">
#               <div style="font-weight:800;color:#078b82">PULMOVISION AI</div>
#               <h1>L’intelligence au service du diagnostic radiologique</h1>
#               <p>Analyse assistée • Validation médicale • Suivi sécurisé des examens</p>
#             </div>
#             """,
#             unsafe_allow_html=True,
#         )
#         if HERO_PATH.exists():
#             st.image(str(HERO_PATH), use_container_width=True)
#     with right:
#         st.markdown("## Connexion à votre espace")
#         st.caption("Connectez-vous avec votre compte professionnel.")
#         with st.form("login_form"):
#             username = st.text_input("Nom d'utilisateur", placeholder="Ex. medecin")
#             password = st.text_input("Mot de passe", type="password")
#             submit = st.form_submit_button("Se connecter", type="primary", use_container_width=True)
#         if submit:
#             user = get_user(username.strip())
#             if user and verify_password(password, user["password_hash"]):
#                 st.session_state.user = dict(user)
#                 audit("Connexion", "Ouverture de session")
#                 st.rerun()
#             st.error("Identifiants incorrects ou compte désactivé.")
#         st.info("Comptes de démonstration disponibles après la première installation :")
#         st.code("admin / Admin@2026\nmedecin / Medecin@2026\noperateur / Operateur@2026")
#         st.warning("Changez immédiatement ces mots de passe avant toute utilisation réelle.")

# if "user" not in st.session_state:
#     login_screen()
#     st.stop()

# USER = st.session_state.user
# ROLE = USER["role"]

# # --------------------------- HELPERS ---------------------------
# def metric_card(label, value, note, icon):
#     st.markdown(f"""<div class="kpi">
#       <div class="kpi-label">{icon} &nbsp; {label}</div>
#       <div class="kpi-value">{value}</div>
#       <div class="kpi-note">{note}</div></div>""", unsafe_allow_html=True)

# def image_from_blob(blob):
#     if not blob:
#         return None
#     try:
#         return Image.open(io.BytesIO(blob)).convert("RGB")
#     except Exception:
#         return None

# def pil_to_b64(img, fmt="JPEG"):
#     buf = io.BytesIO()
#     img.convert("RGB").save(buf, format=fmt, quality=92)
#     return base64.b64encode(buf.getvalue()).decode("ascii")

# def img_to_data_uri(path: Path) -> str:
#     """Convertit une image locale en data-URI pour l'intégrer dans le HTML d'une carte."""
#     if not path.exists():
#         return ""
#     suffix = path.suffix.lower()
#     mime = "image/png" if suffix == ".png" else "image/webp" if suffix == ".webp" else "image/jpeg"
#     return f"data:{mime};base64," + base64.b64encode(path.read_bytes()).decode("ascii")

# def render_gradcam_pair(original, overlay, show_legend=True):
#     """Affiche la paire « Radiographie originale / Localisation (Grad-CAM) »
#     dans deux cadres bleu nuit avec pastilles, lettre R et icône d'agrandissement.

#     Le HTML est volontairement construit sur UNE seule ligne sans indentation :
#     en Markdown, quatre espaces de tête transformeraient le bloc en code brut.
#     """
#     # Redimensionnement proportionnel : aucune déformation ni coupe des poumons.
#     def fit_width(image, width=560):
#         image = image.convert("RGB")
#         height = max(1, round(image.height * width / image.width))
#         return image.resize((width, height), Image.Resampling.LANCZOS)

#     o = pil_to_b64(fit_width(original))
#     h = pil_to_b64(fit_width(overlay))
#     html = (
#         "<div class='cam-pair'>"
#         "<div class='cam-card'>"
#         "<div class='cam-pill orig'>Radiographie originale</div>"
#         "<div class='cam-side'>R</div>"
#         f"<img src='data:image/jpeg;base64,{o}' alt='Radiographie originale'>"
#         "<div class='cam-expand'>⤢</div>"
#         "</div>"
#         "<div class='cam-card'>"
#         "<div class='cam-pill heat'>Localisation (Grad-CAM)</div>"
#         "<div class='cam-side'>R</div>"
#         f"<img src='data:image/jpeg;base64,{h}' alt='Localisation Grad-CAM'>"
#         "<div class='cam-expand'>⤢</div>"
#         "</div>"
#         "</div>"
#     )
#     if show_legend:
#         html += (
#             "<div style='margin-top:12px'>"
#             "<div style='height:10px;border-radius:6px;background:linear-gradient(90deg,"
#             "#001ea0,#005aff,#00c8ff,#28e678,#ffeb00,#ff7800,#c8000a)'></div>"
#             "<div style='display:flex;justify-content:space-between;font-size:11px;color:#b8d4ff;margin-top:4px'>"
#             "<span>Faible</span><span>Intermédiaire</span><span>Élevée</span><span>Forte</span></div>"
#             "<div style='font-size:10px;color:#8fb0e0;margin-top:6px'>Intensité d'activation du modèle "
#             "(contour blanc = zone la plus activée). Ce n'est pas une lésion confirmée.</div></div>"
#         )
#         info = st.session_state.get("cam_info")
#         if info:
#             html += (
#                 "<div style='margin-top:8px;padding:8px 12px;border:1px solid #2f7dff;border-radius:10px;"
#                 "background:#071a38;font-size:12px;color:#dcecff'>"
#                 f"🎯 Zone la plus activée : <b>{info['zone']}</b> · "
#                 f"{info['area']:.0f}% de la surface pulmonaire</div>"
#             )
#     st.markdown(html, unsafe_allow_html=True)

# @st.cache_resource(show_spinner="Chargement du modèle VGG16...")
# def load_model(path_string):
#     import tensorflow as tf
#     return tf.keras.models.load_model(path_string, compile=False)

# def find_model():
#     for p in MODEL_CANDIDATES:
#         if p.exists():
#             return p
#     return None

# def predict_xray(pil_image):
#     model_path = find_model()
#     if model_path is None:
#         return None, None, "Modèle introuvable. Ajoutez RadiologyAI_VGG16.keras à la racine ou dans artifacts/."
#     try:
#         import tensorflow as tf
#         from tensorflow.keras.applications.vgg16 import preprocess_input
#         model = load_model(str(model_path))
#         img = ImageOps.fit(pil_image.convert("RGB"), (224, 224))
#         arr = np.asarray(img, dtype=np.float32)
#         arr = np.expand_dims(arr, axis=0)
#         arr = preprocess_input(arr)
#         pred = np.asarray(model.predict(arr, verbose=0)).reshape(-1)
#         # Le notebook utilise une sortie sigmoid: 0=NORMAL, 1=PNEUMONIA.
#         probability = float(pred[0])
#         label = "PNEUMONIA" if probability >= 0.5 else "NORMAL"
#         confidence = probability if label == "PNEUMONIA" else 1.0 - probability
#         return label, confidence, None
#     except Exception as exc:
#         return None, None, f"Erreur lors de l'analyse du modèle : {exc}"

# def prepare_vgg_input(pil_image):
#     """Prépare exactement une image 224x224 pour le prétraitement VGG16."""
#     from tensorflow.keras.applications.vgg16 import preprocess_input
#     image = ImageOps.fit(pil_image.convert("RGB"), (224, 224))
#     array = np.asarray(image, dtype=np.float32)[None, ...]
#     return preprocess_input(array), image


# def lung_region_mask(height: int, width: int) -> np.ndarray:
#     """Masque thoracique bilatéral APPROXIMATIF (deux champs pulmonaires séparés par le médiastin).

#     Ce masque n'est pas une segmentation anatomique validée. Pour une
#     localisation clinique précise, utiliser un U-Net pulmonaire validé.
#     """
#     yy, xx = np.mgrid[0:height, 0:width]
#     x = (xx + 0.5) / width
#     y = (yy + 0.5) / height
#     spread = 0.06 * (y - 0.5)                      # les poumons s'écartent vers le bas
#     rx = 0.175 + 0.04 * (y - 0.5)
#     left = ((x - (0.34 - spread)) / rx) ** 2 + ((y - 0.53) / 0.345) ** 2 <= 1
#     right = ((x - (0.66 + spread)) / rx) ** 2 + ((y - 0.53) / 0.345) ** 2 <= 1
#     mask = (left | right).astype(np.uint8) * 255
#     mask_img = Image.fromarray(mask).filter(ImageFilter.GaussianBlur(radius=max(3, width * 0.022)))
#     return np.asarray(mask_img, dtype=np.float32) / 255.0


# @st.cache_resource(show_spinner="Préparation de Grad-CAM...")
# def load_grad_model(model_path: str):
#     """Construit Grad-CAM à partir du VGG16 imbriqué et de sa tête de classification."""
#     import tensorflow as tf
#     from tensorflow.keras import Model, Input
#     trained_model = load_model(model_path)
#     try:
#         vgg_base = trained_model.get_layer("vgg16")
#     except ValueError:
#         candidates = [layer for layer in trained_model.layers if isinstance(layer, tf.keras.Model)]
#         if not candidates:
#             raise ValueError("Base VGG16 imbriquée introuvable dans le modèle.")
#         vgg_base = candidates[0]
#     last_conv = vgg_base.get_layer("block5_conv3")
#     base_position = trained_model.layers.index(vgg_base)
#     head_input = Input(shape=tuple(vgg_base.output.shape[1:]))
#     x = head_input
#     for layer in trained_model.layers[base_position + 1:]:
#         x = layer(x, training=False)
#     head_model = Model(head_input, x, name="pulmovision_classification_head")
#     grad_model = Model(
#         inputs=vgg_base.input,
#         outputs=[last_conv.output, head_model(vgg_base.output)],
#         name="pulmovision_gradcam"
#     )
#     return grad_model


# @st.cache_resource(show_spinner="Chargement du modèle U-Net pulmonaire...")
# def load_lung_unet(model_path: str):
#     """Charge un modèle U-Net pulmonaire déjà entraîné."""
#     import tensorflow as tf
#     return tf.keras.models.load_model(model_path, compile=False)


# def find_lung_model():
#     for candidate in LUNG_MODEL_CANDIDATES:
#         if candidate.exists():
#             return candidate
#     return None


# def predict_lung_mask(pil_image, lung_model, output_size=(224, 224), threshold=0.5):
#     """
#     Prédit un masque pulmonaire en s'adaptant à l'entrée du U-Net.
#     Le notebook VGG16-U-Net fourni utilise une entrée RGB 224x224
#     avec le prétraitement VGG16 intégré au modèle. Les anciens U-Net
#     grayscale 256x256x1 restent également pris en charge.
#     """
#     input_shape = lung_model.input_shape
#     if isinstance(input_shape, list):
#         input_shape = input_shape[0]

#     height = int(input_shape[1] or 224)
#     width = int(input_shape[2] or 224)
#     channels = int(input_shape[3] or 3)

#     if channels == 1:
#         image = pil_image.convert("L").resize(
#             (width, height), Image.Resampling.BILINEAR
#         )
#         x = np.asarray(image, dtype=np.float32) / 255.0
#         x = x[None, ..., None]
#     elif channels == 3:
#         image = ImageOps.fit(
#             pil_image.convert("RGB"), (width, height),
#             method=Image.Resampling.BILINEAR
#         )
#         # Le prétraitement VGG16 est intégré au U-Net du notebook.
#         x = np.asarray(image, dtype=np.float32)[None, ...]
#     else:
#         raise ValueError(f"Entrée U-Net non prise en charge : {channels} canaux.")

#     prediction = lung_model.predict(x, verbose=0)
#     if isinstance(prediction, (list, tuple)):
#         prediction = prediction[0]
#     prediction = np.asarray(prediction)
#     if prediction.ndim == 4:
#         prediction = prediction[0]
#     if prediction.ndim == 3:
#         prediction = prediction[..., 0]
#     if prediction.ndim != 2:
#         raise ValueError(f"Sortie U-Net inattendue : forme {prediction.shape}.")

#     mask_image = Image.fromarray(
#         np.asarray(np.clip(prediction, 0, 1) * 255, dtype=np.uint8)
#     ).resize(output_size, Image.Resampling.BILINEAR)
#     mask = (np.asarray(mask_image, dtype=np.float32) / 255.0 >= threshold).astype(np.uint8) * 255

#     try:
#         import cv2
#         kernel = np.ones((3, 3), np.uint8)
#         mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
#         mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
#     except ImportError:
#         pass

#     coverage = float((mask > 0).mean())
#     if coverage < 0.08 or coverage > 0.85:
#         raise ValueError(
#             f"Masque U-Net suspect ({coverage:.1%} de l'image). "
#             "Vérifiez le modèle, les masques d'entraînement et le seuil."
#         )
#     return mask.astype(np.float32) / 255.0


# @st.cache_resource(show_spinner="Préparation du Grad-CAM Pro...")
# def load_multi_grad_model(model_path: str):
#     """Modèle qui renvoie les activations de block3/4/5_conv3 + la prédiction finale."""
#     import tensorflow as tf
#     from tensorflow.keras import Model, Input
#     trained = load_model(model_path)
#     try:
#         vgg_base = trained.get_layer("vgg16")
#     except ValueError:
#         candidates = [l for l in trained.layers if isinstance(l, tf.keras.Model)]
#         if not candidates:
#             raise ValueError("Base VGG16 imbriquée introuvable dans le modèle.")
#         vgg_base = candidates[0]
#     convs = [vgg_base.get_layer(n).output for n in ("block3_conv3", "block4_conv3", "block5_conv3")]
#     position = trained.layers.index(vgg_base)
#     head_in = Input(shape=tuple(vgg_base.output.shape[1:]))
#     x = head_in
#     for layer in trained.layers[position + 1:]:
#         x = layer(x, training=False)
#     head = Model(head_in, x)
#     return Model(vgg_base.input, convs + [head(vgg_base.output)], name="pulmovision_gradcam_pro")


# def _resize_float(arr, size=224):
#     """Redimensionne une carte float32 en bicubique (mode PIL 'F')."""
#     return np.asarray(Image.fromarray(arr.astype(np.float32), mode="F").resize((size, size), Image.Resampling.BICUBIC), dtype=np.float32)


# def _norm01(arr):
#     arr = np.maximum(arr, 0)
#     return arr / (arr.max() + 1e-8)


# def create_lung_gradcam(pil_image, target_class="PNEUMONIA", style="maquette"):
#     """
#     Grad-CAM PRO :
#       - LayerCAM (poids par pixel, plus précis que Grad-CAM) sur block3/4/5_conv3 puis fusion multi-échelle ;
#       - gradient calculé sur le LOGIT (évite la saturation du sigmoid) ;
#       - Test-Time Augmentation (petits décalages) pour stabiliser la carte ;
#       - restriction au champ pulmonaire (U-Net si disponible, sinon masque approximatif) ;
#       - affichage SANS voile : seules les zones réellement activées sont colorées ;
#       - contour blanc de la zone la plus activée + localisation (côté / hauteur).
#     style="maquette" : rendu identique à la maquette (voile bleu sur les deux poumons,
#     dégradé cyan > vert > jaune > orange > rouge sur le foyer, sans contour).
#     style="precis"   : rendu sans voile, avec contour blanc de la zone la plus activée.
#     Retour : image originale, overlay, probabilité pneumonie, statut de segmentation.
#     Les détails de la zone sont dans st.session_state["cam_info"].
#     """
#     import tensorflow as tf

#     model_path = find_model()
#     if model_path is None:
#         raise FileNotFoundError("Modèle VGG16 introuvable.")

#     lung_path = find_lung_model()
#     lung_model = load_lung_unet(str(lung_path)) if lung_path is not None else None

#     grad_model = load_multi_grad_model(str(model_path))
#     input_array, original = prepare_vgg_input(pil_image)

#     # ---- 1. LayerCAM multi-couches + TTA (décalages de quelques pixels) ----
#     shifts = [(0, 0), (8, 0), (-8, 0), (0, 8), (0, -8)]
#     layer_weights = [0.25, 0.35, 0.40]            # détail fin -> sémantique
#     fused = np.zeros((224, 224), dtype=np.float32)
#     probability = None
#     eps = 1e-6

#     for k, (dy, dx) in enumerate(shifts):
#         shifted = np.roll(input_array, shift=(dy, dx), axis=(1, 2))
#         x = tf.convert_to_tensor(shifted)
#         with tf.GradientTape() as tape:
#             c3, c4, c5, out = grad_model(x, training=False)
#             if int(out.shape[-1]) == 1:
#                 p = out[:, 0]
#                 pneu_prob = p
#                 logit = tf.math.log(p + eps) - tf.math.log(1.0 - p + eps)
#                 score = logit if target_class == "PNEUMONIA" else -logit
#             elif int(out.shape[-1]) == 2:
#                 idx = 1 if target_class == "PNEUMONIA" else 0
#                 p = out[:, idx]
#                 pneu_prob = out[:, 1]
#                 score = tf.math.log(p + eps) - tf.math.log(1.0 - p + eps)
#             else:
#                 raise ValueError("Le modèle doit avoir une sortie sigmoid ou softmax à 2 classes.")
#         grads = tape.gradient(score, [c3, c4, c5])
#         if any(g is None for g in grads):
#             raise ValueError("Gradients indisponibles pour une couche convolutionnelle.")
#         if probability is None:
#             probability = float(pneu_prob.numpy().reshape(-1)[0])

#         cam_sum = np.zeros((224, 224), dtype=np.float32)
#         for act, grad, w in zip([c3, c4, c5], grads, layer_weights):
#             layercam = tf.nn.relu(tf.reduce_sum(tf.nn.relu(grad) * act, axis=-1))[0].numpy()
#             cam_sum += w * _resize_float(_norm01(layercam))
#         # on remet la carte dans le repère de l'image d'origine
#         cam_sum = np.roll(cam_sum, shift=(-dy, -dx), axis=(0, 1))
#         fused += cam_sum / len(shifts)

#     # ---- 2. Lissage léger ----
#     heat = _norm01(fused)
#     blurred = Image.fromarray(np.uint8(heat * 255)).filter(ImageFilter.GaussianBlur(radius=(6.0 if style == "maquette" else 2.0)))
#     heat = np.asarray(blurred, dtype=np.float32) / 255.0

#     # ---- 3. Masque pulmonaire ----
#     if lung_model is not None:
#         lung_mask = predict_lung_mask(pil_image, lung_model, (224, 224), 0.5)
#         segmentation_status = "U-Net"
#     else:
#         lung_mask = lung_region_mask(224, 224)
#         segmentation_status = "Masque thoracique approximatif"
#     inside = lung_mask > 0.5
#     if not inside.any():
#         raise ValueError("Aucun champ pulmonaire détecté.")
#     heat = heat * lung_mask

#     # ---- 4. Normalisation robuste dans les poumons ----
#     values = heat[inside]
#     low = float(np.percentile(values, 5 if style == "maquette" else 50))
#     high = float(np.percentile(values, 99.7))
#     heat = np.clip((heat - low) / max(high - low, 1e-6), 0, 1)
#     if style == "maquette":
#         heat = np.power(heat, 1.25)

#     # ---- 5. Palette thermique ----
#     palette = np.array([
#         [0, 30, 160], [0, 90, 255], [0, 200, 255],
#         [40, 230, 120], [255, 235, 0], [255, 120, 0], [200, 0, 10]
#     ], dtype=np.float32)
#     scaled = heat * (len(palette) - 1)
#     i0 = np.floor(scaled).astype(np.int32)
#     i1 = np.minimum(i0 + 1, len(palette) - 1)
#     frac = (scaled - i0)[..., None]
#     color_map = palette[i0] * (1 - frac) + palette[i1] * frac

#     # ---- 6. Opacité progressive : pas de voile, seulement les vraies activations ----
#     if style == "maquette":
#         alpha = ((0.42 + 0.46 * heat) * lung_mask)[..., None]
#     else:
#         t = np.clip((heat - 0.25) / 0.35, 0, 1)
#         alpha = (t * t * (3 - 2 * t) * 0.80 * lung_mask)[..., None]
#     base = np.asarray(original.convert("RGB"), dtype=np.float32)
#     overlay = base * (1 - alpha) + color_map * alpha

#     # ---- 7. Contour de la zone la plus activée ----
#     zone = (heat >= 0.55) & inside
#     zone_img = Image.fromarray(zone.astype(np.uint8) * 255)
#     edge = (np.asarray(zone_img.filter(ImageFilter.MaxFilter(5)), dtype=np.int16)
#             - np.asarray(zone_img.filter(ImageFilter.MinFilter(3)), dtype=np.int16)) > 0
#     if style != "maquette":
#         overlay[edge] = overlay[edge] * 0.15 + np.array([255, 255, 255], dtype=np.float32) * 0.85
#     overlay = np.clip(overlay, 0, 255).astype(np.uint8)

#     # ---- 8. Localisation textuelle (convention radiologique : gauche de l'image = côté droit du patient) ----
#     info = None
#     if target_class == "PNEUMONIA" and zone.any():
#         yy, xx = np.nonzero(zone)
#         wts = heat[yy, xx]
#         cx = float(np.average(xx, weights=wts))
#         cy = float(np.average(yy, weights=wts))
#         left_mass = float(wts[xx < 112].sum()) / float(wts.sum())
#         if 0.25 <= left_mass <= 0.75:
#             side = "Atteinte bilatérale"
#         elif left_mass > 0.75:
#             side = "Poumon droit du patient"
#         else:
#             side = "Poumon gauche du patient"
#         rows_in = np.nonzero(inside.any(axis=1))[0]
#         rel = (cy - rows_in.min()) / max(rows_in.max() - rows_in.min(), 1)
#         level = "zone supérieure" if rel < 0.33 else "zone moyenne" if rel < 0.66 else "zone inférieure"
#         info = {
#             "zone": f"{side} · {level}",
#             "area": 100.0 * float(zone.sum()) / float(inside.sum()),
#             "cx": cx, "cy": cy,
#         }
#     st.session_state["cam_info"] = info

#     return original, Image.fromarray(overlay), probability, segmentation_status


# def build_medical_pdf(exam_row):
#     """Génère un PDF avec la radiographie originale et la conclusion validée."""
#     from reportlab.lib import colors
#     from reportlab.lib.pagesizes import A4
#     from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
#     from reportlab.lib.units import mm
#     from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, Image as RLImage
#     from reportlab.lib.enums import TA_CENTER

#     if exam_row["status"] != "Validé" or not exam_row["corrected_result"]:
#         raise ValueError("Le rapport PDF est disponible uniquement après validation médicale.")

#     output = io.BytesIO()
#     doc = SimpleDocTemplate(output, pagesize=A4, rightMargin=18*mm, leftMargin=18*mm,
#                             topMargin=16*mm, bottomMargin=16*mm)
#     styles = getSampleStyleSheet()
#     title_style = ParagraphStyle("PulmoVisionTitle", parent=styles["Title"], textColor=colors.HexColor("#12366B"), alignment=TA_CENTER, fontSize=19)
#     small = ParagraphStyle("Small", parent=styles["BodyText"], fontSize=8, leading=11, textColor=colors.HexColor("#52627A"))
#     story = [Paragraph("PULMOVISION AI — RAPPORT D’EXAMEN RADIOLOGIQUE", title_style),
#              Paragraph("Hôpital régional de Thiès · Service de Radiologie", styles["Normal"]), Spacer(1, 8*mm)]

#     doctor_name = "Médecin habilité"
#     with db() as con:
#         if exam_row["validated_by"]:
#             row = con.execute("SELECT full_name FROM users WHERE id=?", (exam_row["validated_by"],)).fetchone()
#             if row:
#                 doctor_name = row["full_name"]

#     data = [
#         ["Référence", f"RA-{exam_row['id']:04d}"],
#         ["Code patient", str(exam_row["patient_code"])],
#         ["Âge / Sexe", f"{exam_row['patient_age'] or 'Non renseigné'} / {exam_row['patient_sex'] or 'Non renseigné'}"],
#         ["Date de l'analyse", str(exam_row["created_at"])],
#         ["Résultat IA", str(exam_row["ai_result"])],
#         ["Confiance IA", f"{(exam_row['probability'] or 0)*100:.1f}%"],
#         ["Conclusion médicale validée", str(exam_row["corrected_result"])],
#         ["Médecin validateur", doctor_name],
#         ["Date de validation", str(exam_row["validated_at"] or "Non renseignée")],
#         ["Commentaire médical", str(exam_row["doctor_comment"] or "Aucun commentaire")],
#     ]
#     table = Table(data, colWidths=[53*mm, 115*mm])
#     table.setStyle(TableStyle([
#         ("BACKGROUND", (0,0), (0,-1), colors.HexColor("#EAF2FF")),
#         ("TEXTCOLOR", (0,0), (0,-1), colors.HexColor("#12366B")),
#         ("GRID", (0,0), (-1,-1), 0.4, colors.HexColor("#D5E1F0")),
#         ("VALIGN", (0,0), (-1,-1), "TOP"),
#         ("LEFTPADDING", (0,0), (-1,-1), 7), ("RIGHTPADDING", (0,0), (-1,-1), 7),
#         ("TOPPADDING", (0,0), (-1,-1), 6), ("BOTTOMPADDING", (0,0), (-1,-1), 6),
#     ]))
#     story += [table, Spacer(1, 7*mm), Paragraph("Radiographie thoracique associée à l’examen", styles["Heading2"])]
#     original = image_from_blob(exam_row["image_blob"])
#     if original:
#         image_buffer = io.BytesIO()
#         original.save(image_buffer, format="PNG")
#         image_buffer.seek(0)
#         story.append(RLImage(image_buffer, width=105*mm, height=75*mm, kind="proportional"))
#     story += [Spacer(1, 5*mm), Paragraph("Document généré par PULMOVISION AI. La conclusion ci-dessus correspond à la validation enregistrée par le médecin. Ce document ne remplace pas le dossier médical officiel ni la signature réglementaire requise.", small)]
#     doc.build(story)
#     output.seek(0)
#     return output.getvalue()


# def create_exam(patient_code, age, sex, filename, blob, result, probability):
#     with db() as con:
#         con.execute("""INSERT INTO exams(patient_code,patient_age,patient_sex,image_name,image_blob,
#             ai_result,probability,status,created_by,created_at)
#             VALUES(?,?,?,?,?,?,?,?,?,?)""",
#             (patient_code, age, sex, filename, blob, result, probability, "À valider",
#              USER["id"], datetime.now().isoformat(timespec="seconds")))
#     audit("Nouvelle analyse", f"Patient {patient_code} - {result}")

# def status_badge(status):
#     colors = {"À valider":"#fff1d6","Validé":"#d9fbe9","À revoir":"#fff3c4","Rejeté":"#ffe0e0"}
#     return f"<span style='background:{colors.get(status,'#edf2f7')};padding:5px 10px;border-radius:20px;font-weight:700;font-size:12px'>{status}</span>"

# def exam_dataframe(rows):
#     data = []
#     for r in rows:
#         data.append({
#             "ID": f"RA-{r['id']:04d}", "Patient": r["patient_code"],
#             "Résultat IA": r["ai_result"] or "Non disponible",
#             "Confiance": f"{(r['probability'] or 0)*100:.1f}%",
#             "Statut": r["status"], "Créé le": r["created_at"][:16].replace("T"," ")
#         })
#     return pd.DataFrame(data)

# # --------------------------- SIDEBAR ---------------------------
# with st.sidebar:
#     st.markdown("## 🫁 PULMOVISION AI")
#     if PROFILE_PATH.exists():
#         st.image(str(PROFILE_PATH), width=82)
#     st.markdown(f"**{USER['full_name']}**")
#     st.caption(f"Rôle : {ROLE}")
#     st.divider()

#     pages = ["Accueil", "Analyse patient", "Validation médicale", "Galerie", "Performance"]
#     if can_medical_records() or is_admin():
#         pages += ["Dossiers & rapports", "Historique médical"]
#     if is_admin():
#         pages += ["Utilisateurs", "Journal d'audit", "Paramètres"]

#     if "active_page" not in st.session_state or st.session_state["active_page"] not in pages:
#         st.session_state["active_page"] = "Accueil"
#     if st.session_state.get("quick_page") in pages:
#         st.session_state["active_page"] = st.session_state.pop("quick_page")
#     page = st.radio("NAVIGATION", pages, key="active_page", label_visibility="collapsed")
#     if st.session_state.get("quick_page") in pages:
#         page = st.session_state.pop("quick_page")
#     st.divider()
#     st.markdown("🔐 **Accès sécurisé**")
#     st.caption("Les permissions sont appliquées selon votre rôle.")
#     if st.button("Déconnexion", use_container_width=True):
#         audit("Déconnexion", "Fermeture de session")
#         del st.session_state["user"]
#         st.rerun()

# # --------------------------- TOP HEADER ---------------------------
# head_a, head_b, head_c = st.columns([1.15, 3.0, 1.9], vertical_alignment="center")
# with head_a:
#     st.markdown(
#         "<div style='font-size:12px;font-weight:900;line-height:1.3;color:#eaf4ff'>✚ HÔPITAL RÉGIONAL DE THIÈS"
#         "<br><span style='font-size:10px;color:#7ebdff'>SERVICE DE RADIOLOGIE</span></div>",
#         unsafe_allow_html=True
#     )
# with head_b:
#     st.markdown(
#         "<div style='font-size:26px;font-weight:900;letter-spacing:.5px;color:#fff'>🫁 PULMO"
#         "<span style='color:#16c8ff'>VISION</span> AI</div>"
#         "<div style='font-size:11px;color:#b8d4ff'>Plateforme intelligente d’analyse des radiographies thoraciques</div>",
#         unsafe_allow_html=True
#     )
# with head_c:
#     avatar_html = ""
#     if PROFILE_PATH.exists():
#         try:
#             avatar_bytes = PROFILE_PATH.read_bytes()
#             avatar_b64 = base64.b64encode(avatar_bytes).decode("ascii")
#             avatar_ext = PROFILE_PATH.suffix.lower().replace(".", "")
#             avatar_mime = "image/png" if avatar_ext == "png" else "image/webp" if avatar_ext == "webp" else "image/jpeg"
#             avatar_html = f"<img src='data:{avatar_mime};base64,{avatar_b64}' class='top-avatar' alt='Photo de profil'>"
#         except Exception:
#             avatar_html = "<div class='top-avatar-fallback'>👤</div>"
#     else:
#         avatar_html = "<div class='top-avatar-fallback'>👤</div>"

#     st.markdown(
#         "<div class='top-user-area'>"
#         "<div class='top-status'><span class='status-light'></span>SYSTÈME OPÉRATIONNEL</div>"
#         "<div class='top-user-line'>"
#         "<div class='alarm-wrap'><span class='alarm-icon'>🔔</span><span class='alarm-dot'>!</span></div>"
#         + avatar_html +
#         f"<div class='top-user-name'><b>{USER['full_name']}</b><span>● {ROLE}</span></div>"
#         "</div></div>",
#         unsafe_allow_html=True
#     )
# st.markdown("<div style='height:2px;background:linear-gradient(90deg,#168dff,#22d8ff,#7a43ff);margin:8px 0 13px'></div>", unsafe_allow_html=True)

# # --------------------------- PAGES ---------------------------
# if page == "Accueil":
#     rows = get_exams("WHERE created_by=?", (USER["id"],)) if ROLE == "Opérateur" else get_exams()
#     total = len(rows)
#     pending = sum(r["status"] == "À valider" for r in rows)
#     validated = sum(r["status"] == "Validé" for r in rows)
#     pneumonia = sum(r["ai_result"] == "PNEUMONIA" for r in rows)
#     latest = rows[0] if rows else None

#     kpis = st.columns(5, gap="small")
#     with kpis[0]: metric_card("Examens enregistrés", total, "Dossiers présents", "▱")
#     with kpis[1]: metric_card("Analyses IA réalisées", total, "Prédictions enregistrées", "✦")
#     with kpis[2]: metric_card("Validations médicales", validated, "Décisions enregistrées", "✓")
#     with kpis[3]: metric_card("Résultats PNEUMONIA", pneumonia, "À confirmer médicalement", "🫁")
#     with kpis[4]: metric_card("Examens en attente", pending, "File de validation", "◷")

#     st.markdown("<div style='height:7px'></div><div class='panel' style='padding:10px 14px;margin-bottom:7px'><span style='font-size:18px;font-weight:900;color:#fff'>🫁 Analyse d’une radiographie thoracique</span><span style='float:right;color:#7ecbff;font-size:10px'>VGG16 · GRAD-CAM · VALIDATION MÉDICALE</span></div>", unsafe_allow_html=True)

#     left, center, right = st.columns([0.72,1.55,1.0], gap="small")
#     with left:
#         st.markdown("<div class='panel'><h4>Parcours d’analyse</h4>", unsafe_allow_html=True)
#         for n, title, sub in [("1","Importation","Image thoracique"),("2","Prétraitement","224 × 224"),("3","Prédiction","VGG16"),("4","Explication","Grad-CAM"),("5","Validation","Médecin")]:
#             st.markdown(f"<div style='padding:8px 2px;border-bottom:1px solid #173b6c'><span style='color:#42e5a7;font-weight:900'>{n}</span> &nbsp;<b style='color:#f4f8ff;font-size:11px'>{title}</b><br><span style='color:#9dbde8;font-size:10px;margin-left:22px'>{sub}</span></div>", unsafe_allow_html=True)
#         st.markdown("</div>", unsafe_allow_html=True)
#         if st.button("▶ Nouvelle analyse", type="primary", use_container_width=True):
#             st.session_state["quick_page"] = "Analyse patient"
#             st.rerun()

#     with center:
#         st.markdown("<div class='panel'><h3>🩻 Radiographie originale & localisation Grad-CAM</h3>", unsafe_allow_html=True)
#         if latest:
#             im = image_from_blob(latest["image_blob"])
#             if im:
#                 try:
#                     target = "PNEUMONIA" if latest["ai_result"] == "PNEUMONIA" else "NORMAL"
#                     cam_original, cam_overlay, _, _ = create_lung_gradcam(im, target)
#                     render_gradcam_pair(cam_original, cam_overlay)
#                 except Exception as exc:
#                     st.warning(f"Grad-CAM indisponible : {exc}")
#                     st.image(im, use_container_width=True)
#                 st.caption(f"Examen RA-{latest['id']:04d} · Patient {latest['patient_code']} · {latest['created_at'][:16].replace('T',' ')}")
#             else:
#                 st.warning("L’image de cet examen ne peut pas être affichée.")
#         else:
#             st.markdown("<div style='padding:42px 8px;text-align:center;border:1px dashed #2867a8;border-radius:12px;background:#071a38;color:#b8d4ff'>🩻<br><br><b>Aucune radiographie enregistrée</b><br><span style='font-size:11px'>L’image et sa carte Grad-CAM apparaîtront après la première analyse.</span></div>", unsafe_allow_html=True)
#         st.markdown("</div>", unsafe_allow_html=True)

#     with right:
#         st.markdown("<div class='panel'><h4>Résultat de l’analyse IA</h4>", unsafe_allow_html=True)
#         if latest:
#             label = latest["ai_result"] or "Non disponible"
#             conf = (latest["probability"] or 0) * 100
#             color = "#ff617d" if label == "PNEUMONIA" else "#36e6ad"
#             title = "PNEUMONIE DÉTECTÉE" if label == "PNEUMONIA" else label
#             badge_class = "result-pneumonia" if label == "PNEUMONIA" else "result-normal"
#             st.markdown(f"<div class='{badge_class}'>{'🫁 ' if label == 'PNEUMONIA' else '✓ '}{title}</div>", unsafe_allow_html=True)
#             st.markdown(f"<div style='padding:11px 0 4px;color:#dcecff;font-size:11px'>Confiance indicative <b style='float:right;color:#43e6ad;font-size:17px'>{conf:.1f}%</b></div><div style='height:8px;background:#18365d;border-radius:10px;overflow:hidden'><div style='width:{conf:.1f}%;height:8px;background:linear-gradient(90deg,#00c98d,#a6ff5d)'></div></div>", unsafe_allow_html=True)
#             st.markdown(f"<p style='font-size:11px;margin-top:12px'>Statut : <b>{latest['status']}</b></p>", unsafe_allow_html=True)
#             st.caption("Résultat algorithmique à confirmer par un médecin.")
#         else:
#             st.markdown("<div style='padding:32px 6px;text-align:center;color:#b8d4ff'>En attente d’une radiographie pour afficher le résultat du modèle.</div>", unsafe_allow_html=True)
#         st.markdown("</div>", unsafe_allow_html=True)
#         if st.button("🩺 Soumettre au médecin", use_container_width=True):
#             st.session_state["quick_page"] = "Validation médicale"
#             st.rerun()

#     # ---------- CARTES DES TROIS ESPACES PROFESSIONNELS (style maquette) ----------
#     # Chaque carte = un st.container(key=...) stylé en CSS (voir bloc STYLE),
#     # avec titre + photo à gauche + liste à droite + bouton « Accéder » en bas à droite.
#     # Nécessite Streamlit >= 1.39.
#     st.markdown("<div style='height:10px'></div>", unsafe_allow_html=True)
#     role_columns = st.columns(3, gap="medium")
#     role_cards = [
#         {
#             "column": role_columns[0], "ckey": "rolecard_admin", "icon": "🛡️",
#             "title": "Espace Administrateur",
#             "image": ASSET_DIR / "admin_workspace.jpg",
#             "items": ["Gestion des utilisateurs (Adm, Médecin, Opérateur)",
#                       "Paramétrage du système et du modèle IA",
#                       "Suivi des activités (logs et audit)",
#                       "Statistiques globales et export des données"],
#             "allowed": is_admin(), "target": "Utilisateurs", "key": "role_admin",
#         },
#         {
#             "column": role_columns[1], "ckey": "rolecard_doctor", "icon": "🩺",
#             "title": "Espace Médecin (Radiologue)",
#             "image": ASSET_DIR / "doctor_workspace.jpg",
#             "items": ["Consulter les analyses IA",
#                       "Visualiser la carte Grad-CAM",
#                       "Valider / rejeter le diagnostic",
#                       "Ajouter un compte rendu médical",
#                       "Signer et générer le rapport PDF"],
#             "allowed": can_validate(), "target": "Validation médicale", "key": "role_doctor",
#         },
#         {
#             "column": role_columns[2], "ckey": "rolecard_operator", "icon": "👤",
#             "title": "Espace Opérateur",
#             "image": ASSET_DIR / "operator_workspace.jpg",
#             "items": ["Enregistrer les patients",
#                       "Importer les radiographies",
#                       "Lancer l'analyse IA",
#                       "Suivre l'état des examens",
#                       "Imprimer les rapports"],
#             "allowed": ROLE == "Opérateur", "target": "Analyse patient", "key": "role_operator",
#         },
#     ]

#     for card in role_cards:
#         with card["column"]:
#             with st.container(key=card["ckey"]):
#                 uri = img_to_data_uri(card["image"])
#                 image_html = f"<div class='rc-img'><img src='{uri}' alt=''></div>" if uri else ""
#                 items_html = "".join(f"<div class='rc-item'><b>✓</b><span>{it}</span></div>" for it in card["items"])
#                 st.markdown(
#                     f"<div class='rc-title'><span class='rc-ico'>{card['icon']}</span>{card['title']}</div>"
#                     f"<div class='rc-body'>{image_html}<div class='rc-list'>{items_html}</div></div>",
#                     unsafe_allow_html=True,
#                 )
#                 _, btn_col = st.columns([1.3, 1])
#                 with btn_col:
#                     if card["allowed"]:
#                         if st.button("Accéder  →", key=card["key"], use_container_width=True, type="primary"):
#                             st.session_state["quick_page"] = card["target"]
#                             st.rerun()
#                     else:
#                         st.button("Réservé", key=card["key"] + "_disabled",
#                                   use_container_width=True, disabled=True)

#     st.markdown("<div style='text-align:center;color:#91b5e7;font-size:10px;padding:6px'>PULMOVISION AI · VGG16 (Transfer Learning) · Grad-CAM explicatif · Validation médicale obligatoire</div>", unsafe_allow_html=True)

# elif page == "Analyse patient":
#     st.markdown("""
#     <div class="hero">
#       <div style="font-size:11px;font-weight:900;letter-spacing:2px;color:#65dfff">
#         ADVANCED LUNG IMAGING · EXPLAINABLE AI
#       </div>
#       <h1>Centre d’analyse thoracique</h1>
#       <p>Segmentation anatomique U-Net · Classification VGG16 · Visualisation Grad-CAM · Validation médicale</p>
#     </div>
#     """, unsafe_allow_html=True)

#     vgg_path = find_model()
#     unet_path = find_lung_model()
#     model_col1, model_col2, model_col3 = st.columns(3)
#     with model_col1:
#         st.metric("Classificateur VGG16", "Disponible" if vgg_path else "Introuvable")
#         st.caption(vgg_path.name if vgg_path else "RadiologyAI_VGG16.keras requis")
#     with model_col2:
#         st.metric("Segmentation U-Net", "Disponible" if unet_path else "Introuvable")
#         st.caption(unet_path.name if unet_path else "PULMOVISION_UNET_VGG16.keras requis")
#     with model_col3:
#         st.metric("Workflow", "IA + médecin")
#         st.caption("Validation médicale obligatoire")

#     st.markdown("### 01 · Informations de l’examen")
#     with st.form("new_exam_form", clear_on_submit=False):
#         c1, c2, c3 = st.columns([1.2, 0.8, 1])
#         with c1:
#             patient_code = st.text_input("Code patient *", placeholder="Ex. PAT-2026-001")
#         with c2:
#             age = st.number_input("Âge", min_value=0, max_value=120, value=30)
#         with c3:
#             sex = st.selectbox("Sexe", ["Non renseigné", "Femme", "Homme"])
#         uploaded = st.file_uploader(
#             "Importer une radiographie thoracique",
#             type=["png", "jpg", "jpeg"],
#             help="Formats acceptés : PNG, JPG et JPEG."
#         )
#         submit = st.form_submit_button(
#             "LANCER L’ANALYSE MULTI-MODÈLES",
#             type="primary",
#             use_container_width=True
#         )

#     if submit:
#         if not patient_code.strip() or uploaded is None:
#             st.error("Veuillez renseigner le code patient et importer une radiographie.")
#         elif vgg_path is None:
#             st.error("Modèle de classification introuvable. Ajoutez RadiologyAI_VGG16.keras à la racine du projet.")
#         elif unet_path is None:
#             st.error("Modèle de segmentation introuvable. Ajoutez PULMOVISION_UNET_VGG16.keras à la racine du projet.")
#         else:
#             try:
#                 pil = Image.open(uploaded).convert("RGB")
#                 with st.spinner("Exécution de VGG16 et U-Net, génération de Grad-CAM..."):
#                     label, confidence, error = predict_xray(pil)
#                 if error:
#                     st.error(error)
#                 else:
#                     buffer = io.BytesIO()
#                     pil.save(buffer, format="JPEG", quality=94)
#                     create_exam(
#                         patient_code.strip(), int(age), sex, uploaded.name,
#                         buffer.getvalue(), label, confidence
#                     )
#                     st.session_state["last_exam_result"] = (label, confidence, pil)
#                     st.success("Analyse terminée. L’examen attend une validation médicale.")
#             except Exception as exc:
#                 st.error(f"Impossible de traiter cette image : {exc}")

#     if "last_exam_result" in st.session_state:
#         label, confidence, pil = st.session_state["last_exam_result"]
#         st.markdown("---")
#         st.markdown("### 02 · Laboratoire de visualisation multimodale")
#         st.caption(
#             "Quatre vues issues de la même radiographie : image source, masque U-Net, "
#             "superposition anatomique et carte Grad-CAM du classificateur VGG16."
#         )

#         original_224 = ImageOps.fit(
#             pil.convert("RGB"), (224, 224), method=Image.Resampling.LANCZOS
#         )
#         mask_image = None
#         segmentation_overlay = None
#         segmentation_status = "Indisponible"
#         gradcam_overlay = None
#         cam_error = None

#         # U-Net fourni : entrée 256x256x3 ; sortie sigmoid du masque pulmonaire.
#         try:
#             unet_path = find_lung_model()
#             if unet_path is not None:
#                 unet_model = load_lung_unet(str(unet_path))
#                 mask = predict_lung_mask(
#                     pil, unet_model, output_size=(224, 224), threshold=0.5
#                 )
#                 mask_image = Image.fromarray((mask * 255).astype(np.uint8), mode="L")
#                 base = np.asarray(original_224, dtype=np.float32)
#                 alpha = (mask[..., None] * 0.38).astype(np.float32)
#                 cyan = np.zeros_like(base)
#                 cyan[..., 1] = 220
#                 cyan[..., 2] = 255
#                 segmentation_overlay = Image.fromarray(
#                     np.clip(base * (1.0 - alpha) + cyan * alpha, 0, 255).astype(np.uint8)
#                 )
#                 segmentation_status = "U-Net chargé"
#         except Exception as exc:
#             st.warning(f"Segmentation U-Net indisponible : {exc}")

#         # Grad-CAM explique les activations de VGG16 ; ce n'est pas un masque de lésion.
#         try:
#             target_class = "PNEUMONIA" if label == "PNEUMONIA" else "NORMAL"
#             _, gradcam_overlay, _, cam_segmentation_status = create_lung_gradcam(
#                 pil, target_class, style="precis"
#             )
#             if cam_segmentation_status == "U-Net":
#                 segmentation_status = "U-Net chargé"
#         except Exception as exc:
#             cam_error = str(exc)

#         v1, v2 = st.columns(2, gap="large")
#         with v1:
#             with st.container(border=True):
#                 st.markdown("**A · Radiographie originale**")
#                 st.image(original_224, use_container_width=True)
#                 st.caption("Image source adaptée au format du classificateur.")
#         with v2:
#             with st.container(border=True):
#                 st.markdown("**B · Masque de segmentation U-Net**")
#                 if mask_image is not None:
#                     st.image(mask_image, use_container_width=True)
#                     st.caption("Blanc : pixels inclus dans le masque prédit ; noir : arrière-plan.")
#                 else:
#                     st.warning("Masque indisponible. Vérifiez le modèle U-Net et son format d’entrée.")

#         v3, v4 = st.columns(2, gap="large")
#         with v3:
#             with st.container(border=True):
#                 st.markdown("**C · Segmentation superposée**")
#                 if segmentation_overlay is not None:
#                     st.image(segmentation_overlay, use_container_width=True)
#                     st.caption("Superposition cyan du masque U-Net sur la radiographie.")
#                 else:
#                     st.info("Disponible après chargement correct du modèle U-Net.")
#         with v4:
#             with st.container(border=True):
#                 st.markdown("**D · Grad-CAM – Explication VGG16**")
#                 if gradcam_overlay is not None:
#                     st.image(gradcam_overlay, use_container_width=True)
#                     st.caption(
#                         "Les activations colorées indiquent les régions ayant contribué "
#                         "à la classe ciblée ; elles ne constituent pas des lésions confirmées."
#                     )
#                 else:
#                     st.warning(f"Grad-CAM indisponible : {cam_error or 'Erreur inconnue'}")

#         st.markdown("### 03 · Résultat algorithmique")
#         r1, r2, r3 = st.columns(3)
#         with r1:
#             st.metric("Classe prédite par VGG16", "PNEUMONIE" if label == "PNEUMONIA" else "NORMAL")
#         with r2:
#             st.metric("Confiance indicative", f"{confidence * 100:.1f}%")
#         with r3:
#             st.metric("Segmentation", segmentation_status)

#         export_cols = st.columns(3)
#         with export_cols[0]:
#             b = io.BytesIO()
#             original_224.save(b, format="PNG")
#             st.download_button(
#                 "Télécharger l’original", data=b.getvalue(),
#                 file_name="radiographie_originale.png", mime="image/png",
#                 use_container_width=True
#             )
#         with export_cols[1]:
#             if mask_image is not None:
#                 b = io.BytesIO()
#                 mask_image.save(b, format="PNG")
#                 st.download_button(
#                     "Télécharger le masque U-Net", data=b.getvalue(),
#                     file_name="masque_segmentation_unet.png", mime="image/png",
#                     use_container_width=True
#                 )
#         with export_cols[2]:
#             if gradcam_overlay is not None:
#                 b = io.BytesIO()
#                 gradcam_overlay.save(b, format="PNG")
#                 st.download_button(
#                     "Télécharger Grad-CAM", data=b.getvalue(),
#                     file_name="visualisation_gradcam.png", mime="image/png",
#                     use_container_width=True
#                 )

#         st.warning(
#             "AIDE À LA DÉCISION UNIQUEMENT — la prédiction VGG16 et la carte Grad-CAM "
#             "ne constituent pas un diagnostic médical. U-Net segmente les régions pulmonaires "
#             "et ne détecte pas à lui seul une pneumonie. Une interprétation et une validation "
#             "par un médecin radiologue sont indispensables."
#         )

# elif page == "Validation médicale":
#     if not can_validate():
#         st.error("Accès réservé au rôle Radiologue / Médecin.")
#         st.stop()
#     st.title("🛡️ Validation médicale")
#     st.caption("Le médecin examine le résultat IA et consigne sa décision.")
#     rows = get_exams("WHERE status='À valider'")
#     if not rows:
#         st.success("Aucune analyse en attente.")
#     for r in rows:
#         with st.expander(f"RA-{r['id']:04d} · {r['patient_code']} · {r['ai_result']} · {r['created_at'][:16]}"):
#             col1, col2 = st.columns([1.5,1], gap="large")
#             with col1:
#                 im = image_from_blob(r["image_blob"])
#                 if im:
#                     try:
#                         target_class = "PNEUMONIA" if r["ai_result"] == "PNEUMONIA" else "NORMAL"
#                         original_cam, overlay_cam, cam_probability, segmentation_status = create_lung_gradcam(
#                             im, target_class, style="maquette"
#                         )
#                         render_gradcam_pair(original_cam, overlay_cam)
#                         st.caption(
#                             "Grad-CAM met en évidence les régions ayant contribué à la prédiction ; "
#                             "ce n'est ni une segmentation anatomique garantie ni une lésion confirmée."
#                             + ("" if segmentation_status == "U-Net" else
#                                " Le masque thoracique utilisé est approximatif.")
#                         )
#                     except Exception as cam_error:
#                         st.image(im, caption="Radiographie originale", use_container_width=True)
#                         st.warning(f"Grad-CAM indisponible : {cam_error}")
#             with col2:
#                 st.write(f"**Résultat IA :** {r['ai_result']}")
#                 st.write(f"**Confiance IA :** {(r['probability'] or 0)*100:.1f}%")
#                 corrected = st.selectbox("Conclusion médicale", ["NORMAL","PNEUMONIA","Indéterminé"], key=f"corr_{r['id']}")
#                 comment = st.text_area("Commentaire du médecin", key=f"comment_{r['id']}")
#                 action = st.radio("Décision", ["Valider","À revoir","Rejeter"], horizontal=True, key=f"action_{r['id']}")
#                 if st.button("Enregistrer la décision", key=f"save_{r['id']}", type="primary"):
#                     status = {"Valider":"Validé","À revoir":"À revoir","Rejeter":"Rejeté"}[action]
#                     with db() as con:
#                         con.execute("""UPDATE exams SET status=?,doctor_comment=?,corrected_result=?,
#                             validated_by=?,validated_at=? WHERE id=?""",
#                             (status, comment, corrected, USER["id"], datetime.now().isoformat(timespec="seconds"), r["id"]))
#                     audit("Validation médicale", f"RA-{r['id']} : {status} / {corrected}")
#                     st.success("Décision médicale enregistrée.")
#                     st.rerun()

# elif page == "Galerie":
#     st.title("🖼️ Galerie des radiographies")
#     if ROLE == "Opérateur":
#         rows = get_exams("WHERE created_by=?", (USER["id"],))
#     elif ROLE == "Radiologue / Médecin":
#         rows = get_exams()
#     else:
#         rows = []
#     if not rows:
#         st.info("Aucune image enregistrée.")
#     else:
#         search = st.text_input("Rechercher par code patient")
#         filtered = [r for r in rows if search.lower() in r["patient_code"].lower()]
#         for r in filtered:
#             with st.expander(f"{r['patient_code']} · {r['ai_result']} · {r['status']}"):
#                 im = image_from_blob(r["image_blob"])
#                 if im: st.image(im, width=480)
#                 st.write(f"Statut : {r['status']} | Créé le : {r['created_at'][:16]}")

# elif page == "Performance":
#     st.title("📊 Performance de la plateforme")
#     rows = get_exams("WHERE created_by=?", (USER["id"],)) if ROLE == "Opérateur" else get_exams()
#     if rows:
#         df = pd.DataFrame([dict(r) for r in rows])
#         c1, c2 = st.columns(2)
#         with c1:
#             st.subheader("Répartition des résultats IA")
#             st.bar_chart(df["ai_result"].fillna("Inconnu").value_counts())
#         with c2:
#             st.subheader("Statut des examens")
#             st.bar_chart(df["status"].value_counts())
#         st.metric("Nombre total d'examens", len(df))
#         st.caption("Ces statistiques décrivent l'activité enregistrée, pas la performance clinique du modèle.")
#     else:
#         st.info("Les graphiques apparaîtront après les premières analyses.")

# elif page == "Dossiers & rapports":
#     if not (can_medical_records() or is_admin()):
#         st.error("Accès réservé aux médecins habilités et administrateurs.")
#         st.stop()
#     st.title("📁 Dossiers médicaux & rapports")
#     rows = get_exams()
#     if rows:
#         df = exam_dataframe(rows)
#         st.dataframe(df, use_container_width=True, hide_index=True)
#         selected = st.selectbox("Choisir un examen", [r["id"] for r in rows],
#                                 format_func=lambda x: f"RA-{x:04d} · {next(r['patient_code'] for r in rows if r['id']==x)}")
#         r = next(r for r in rows if r["id"] == selected)
#         st.markdown("#### Détail du dossier")
#         col1, col2 = st.columns(2)
#         with col1:
#             im = image_from_blob(r["image_blob"])
#             if im: st.image(im, use_container_width=True)
#         with col2:
#             st.write(f"**Patient :** {r['patient_code']}")
#             st.write(f"**Résultat IA :** {r['ai_result']}")
#             st.write(f"**Conclusion médicale :** {r['corrected_result'] or 'Non renseignée'}")
#             st.write(f"**Statut :** {r['status']}")
#             st.write(f"**Commentaire :** {r['doctor_comment'] or 'Aucun'}")
#             if r["status"] == "Validé":
#                 try:
#                     pdf_bytes = build_medical_pdf(r)
#                     st.download_button(
#                         "📄 Télécharger le rapport médical PDF",
#                         data=pdf_bytes,
#                         file_name=f"PULMOVISION AI_Rapport_RA_{r['id']:04d}.pdf",
#                         mime="application/pdf",
#                         type="primary",
#                     )
#                 except Exception as pdf_error:
#                     st.error(f"Impossible de générer le PDF : {pdf_error}")
#             else:
#                 st.info("Le rapport PDF sera disponible après validation par le médecin.")
#     else:
#         st.info("Aucun dossier disponible.")

# elif page == "Historique médical":
#     if not (can_medical_records() or is_admin()):
#         st.error("Accès réservé aux médecins habilités et administrateurs.")
#         st.stop()
#     st.title("🕘 Historique médical")
#     rows = get_exams()
#     if rows:
#         st.dataframe(exam_dataframe(rows), use_container_width=True, hide_index=True)
#     else:
#         st.info("Aucun historique disponible.")

# elif page == "Utilisateurs":
#     if not is_admin():
#         st.error("Accès réservé à l'administrateur.")
#         st.stop()
#     st.title("👥 Gestion des utilisateurs")
#     st.subheader("Créer un compte")
#     with st.form("create_user"):
#         c1,c2 = st.columns(2)
#         with c1:
#             new_username = st.text_input("Identifiant")
#             full_name = st.text_input("Nom complet")
#         with c2:
#             new_role = st.selectbox("Rôle", ROLES)
#             new_password = st.text_input("Mot de passe temporaire", type="password")
#         create = st.form_submit_button("Créer l'utilisateur", type="primary")
#     if create:
#         if not new_username.strip() or not full_name.strip() or len(new_password) < 10:
#             st.error("Renseignez tous les champs. Le mot de passe doit contenir au moins 10 caractères.")
#         else:
#             try:
#                 with db() as con:
#                     con.execute("INSERT INTO users(username,full_name,role,password_hash,active,created_at) VALUES(?,?,?,?,1,?)",
#                         (new_username.strip(),full_name.strip(),new_role,hash_password(new_password),datetime.now().isoformat(timespec="seconds")))
#                 audit("Création utilisateur", f"{new_username} / {new_role}")
#                 st.success("Compte créé.")
#                 st.rerun()
#             except sqlite3.IntegrityError:
#                 st.error("Cet identifiant existe déjà.")
#     st.subheader("Comptes existants")
#     users = all_users()
#     st.dataframe(users, use_container_width=True, hide_index=True)
#     st.caption("Pour désactiver ou réactiver un compte, sélectionnez son identifiant ci-dessous.")
#     if not users.empty:
#         uid = st.selectbox("Utilisateur", users["id"].tolist())
#         selected_user = users[users["id"] == uid].iloc[0]
#         new_active = st.toggle("Compte actif", value=bool(selected_user["active"]), key=f"active_{uid}")
#         if st.button("Enregistrer le statut"):
#             with db() as con:
#                 con.execute("UPDATE users SET active=? WHERE id=?", (int(new_active), int(uid)))
#             audit("Modification utilisateur", f"ID {uid} actif={new_active}")
#             st.success("Statut mis à jour.")
#             st.rerun()

# elif page == "Journal d'audit":
#     if not is_admin():
#         st.error("Accès réservé à l'administrateur.")
#         st.stop()
#     st.title("🧾 Journal d'audit")
#     with db() as con:
#         logs = pd.read_sql_query("SELECT username,action,details,created_at FROM audit ORDER BY id DESC LIMIT 500", con)
#     st.dataframe(logs, use_container_width=True, hide_index=True)

# elif page == "Paramètres":
#     if not is_admin():
#         st.error("Accès réservé à l'administrateur.")
#         st.stop()
#     st.title("⚙️ Paramètres de la plateforme")
#     st.write("**Base de données :** SQLite locale")
#     model_path = find_model()
#     st.write(f"**Classificateur VGG16 :** {model_path.name if model_path else 'Non installé'}")
#     lung_path = find_lung_model()
#     st.write(f"**Segmentation U-Net :** {lung_path.name if lung_path else 'Non installé'}")
#     st.write("**Classification :** VGG16, entrée 224×224×3, sortie sigmoid binaire.")
#     st.write("**Segmentation :** U-Net + encodeur VGG16, entrée 256×256×3, masque sigmoid.")
#     st.warning("Avant déploiement hospitalier, remplacez SQLite local par une base sécurisée, activez HTTPS/MFA et configurez les sauvegardes.")

# # --------------------------- FOOTER ---------------------------
# st.divider()
# st.caption("PULMOVISION AI · Aide à la décision radiologique · Une sortie IA ne remplace jamais l'interprétation et la validation d'un professionnel de santé.")
# FIN3
# dernier essai
# from __future__ import annotations

# import os
# import base64
# import io
# import sqlite3
# import hashlib
# import secrets
# import hmac
# import json
# from datetime import datetime
# from pathlib import Path
# from typing import Optional

# import numpy as np
# import pandas as pd
# import streamlit as st
# from PIL import Image, ImageEnhance, ImageOps, ImageFilter

# # --------------------------- CONFIGURATION ---------------------------
# APP_DIR = Path(__file__).parent
# ASSET_DIR = APP_DIR / "assets"
# DB_PATH = APP_DIR / "pulmovision_ai.db"
# MODEL_CANDIDATES = [
#     APP_DIR / "RadiologyAI_VGG16.keras",
#     APP_DIR / "artifacts" / "RadiologyAI_VGG16.keras",
#     APP_DIR / "modele_vgg16.keras",
#     APP_DIR / "artifacts" / "model.keras",
#     APP_DIR / "artifacts" / "modele_vgg16.keras",
# ]
# LUNG_MODEL_CANDIDATES = [
#     APP_DIR / "PULMOVISION_UNET_VGG16.keras",
#     APP_DIR / "artifacts" / "PULMOVISION_UNET_VGG16.keras",
#     APP_DIR / "artifacts" / "lung_unet_vgg16.keras",
#     APP_DIR / "lung_unet_vgg16.keras",
#     APP_DIR / "artifacts" / "lung_unet.keras",
#     APP_DIR / "lung_unet.keras",
# ]
# PROFILE_PATH = ASSET_DIR / "profil_medecin.png"
# HERO_PATH = ASSET_DIR / "hero_poumon.jpg"

# st.set_page_config(
#     page_title="PULMOVISION AI | Intelligent Chest Imaging",
#     page_icon="🫁",
#     layout="wide",
#     initial_sidebar_state="expanded",
# )

# ROLES = ["Administrateur", "Radiologue / Médecin", "Opérateur"]
# STATUSES = ["À valider", "Validé", "À revoir", "Rejeté"]

# # --------------------------- STYLE ---------------------------
# st.markdown("""
# <style>
# @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700;800&display=swap');
# :root{--bg:#06142f;--panel:#0b2148;--line:#174b91;--cyan:#16c8ff;--blue:#176bff;--violet:#743cff;--green:#00d99a}
# html,body,[class*="css"]{font-family:'DM Sans',sans-serif}
# .stApp{background:radial-gradient(ellipse at 72% 0%,#102c66 0%,#071a3a 43%,#040d20 100%);color:#f3f7ff}
# [data-testid="stHeader"],[data-testid="stToolbar"]{background:rgba(4,13,32,.98)!important;color:white!important}
# [data-testid="stHeader"]{height:2.7rem!important;z-index:999}
# [data-testid="stAppViewBlockContainer"],section.main>div.block-container,.block-container{padding-top:3.65rem!important;padding-bottom:1.4rem!important;max-width:1900px}
# h1,h2,h3,h4{color:#f4f8ff!important;letter-spacing:-.35px}
# p,label,[data-testid="stCaptionContainer"]{color:#d4e2fb}
# [data-testid="stSidebar"]{background:linear-gradient(180deg,#06132c 0%,#081e43 100%);border-right:1px solid #14539a}
# [data-testid="stSidebar"] *{color:#edf5ff!important}
# [data-testid="stSidebar"] .stButton button{background:linear-gradient(110deg,#172f67,#0b2857);color:white;border:1px solid rgba(90,160,255,.3);border-radius:12px;font-weight:700;min-height:42px}
# [data-testid="stSidebar"] .stButton button:hover{background:linear-gradient(110deg,#713cff,#087cff);border-color:#5caeff}
# .hero{border-radius:18px;padding:20px 24px;color:white;background:linear-gradient(110deg,rgba(9,36,82,.98),rgba(16,65,130,.78),rgba(15,35,84,.96));border:1px solid #1878d8;box-shadow:0 0 24px rgba(0,144,255,.18),inset 0 0 30px rgba(39,112,255,.08);margin:2px 0 12px}
# .hero h1{font-size:clamp(24px,2.7vw,36px);line-height:1.12;margin:8px 0;color:white!important}
# .hero p{font-size:14px;color:#c9ddff;margin-bottom:0}
# .kpi{background:linear-gradient(145deg,#102c5a,#091b3b);border:1px solid #1c5eaa;border-radius:15px;padding:12px 14px;box-shadow:0 7px 22px rgba(0,0,0,.2);min-height:96px}
# .kpi-label{font-size:12px;color:#a9c8f5;font-weight:700}.kpi-value{font-size:27px;color:white;font-weight:800;margin-top:4px}.kpi-note{font-size:11px;color:#39e6b0}
# .panel,.role-card{background:linear-gradient(145deg,#0d2854,#081a39);border:1px solid #1b579d;border-radius:16px;padding:14px;box-shadow:0 7px 22px rgba(0,0,0,.2)}
# .role-card{height:100%;min-height:165px}
# @media (max-width: 900px){
#   [data-testid="stHorizontalBlock"]{gap:12px!important}
# }
# @media (max-width: 680px){
#   .hero{padding:16px}
#   .hero h1{font-size:24px}
# }.role-card h4{margin-top:0;color:white!important}
# div.stButton>button[kind="primary"],.stDownloadButton button{background:linear-gradient(100deg,#6535ff,#087dff);border:1px solid #4c9eff;border-radius:12px;color:white;font-weight:800}
# .stButton button,.stDownloadButton button{border-radius:11px}
# .stTextInput input,.stNumberInput input,.stTextArea textarea,[data-baseweb="select"]>div{background:#071a38!important;color:#f4f8ff!important;border:1px solid #28558d!important;border-radius:10px!important}
# [data-testid="stFileUploader"] section{background:#071a38;border:1px dashed #3985d5;border-radius:13px}
# [data-testid="stMetric"]{background:linear-gradient(145deg,#102b56,#091b39);border:1px solid #1b579d;padding:12px;border-radius:14px}
# [data-testid="stMetric"] *{color:white!important}
# [data-testid="stExpander"]{background:#0a2045;border:1px solid #1b579d;border-radius:12px}
# .gradcam-frame{background:#06142f;border:1px solid #2787ff;border-radius:13px;padding:8px;box-shadow:0 0 16px rgba(0,110,255,.22)}
# .gradcam-label{font-size:11px;font-weight:800;letter-spacing:.6px;text-align:center;color:#c8dcff;padding:3px 0 7px}

# /* ---------- Paire Radiographie / Grad-CAM (style identique à la maquette) ---------- */
# .cam-pair{display:grid;grid-template-columns:1fr 1fr;gap:12px;width:100%}
# .cam-card{position:relative;background:#06142f;border:1.5px solid #2f7dff;border-radius:14px;
#   padding:36px 8px 8px;box-shadow:0 0 18px rgba(0,120,255,.30),inset 0 0 14px rgba(20,80,200,.15)}
# .cam-card img{width:100%;height:auto;display:block;border-radius:9px;object-fit:contain;background:#020916}
# @media(max-width:620px){.cam-pair{grid-template-columns:1fr}.cam-card{padding-top:36px}}
# .cam-pill{position:absolute;top:8px;left:50%;transform:translateX(-50%);white-space:nowrap;
#   font-size:11px;font-weight:800;color:#fff;padding:4px 16px;border-radius:9px;letter-spacing:.2px;z-index:3}
# .cam-pill.orig{background:linear-gradient(100deg,#1c5fd1,#2a8cff);border:1px solid #6db3ff}
# .cam-pill.heat{background:linear-gradient(100deg,#5a2fd8,#8a4dff);border:1px solid #b99aff}
# .cam-side{position:absolute;top:44px;left:16px;color:#fff;font-weight:800;font-size:13px;
#   text-shadow:0 0 6px #000;z-index:2}
# .cam-expand{position:absolute;right:16px;bottom:16px;width:24px;height:24px;border-radius:7px;
#   background:rgba(8,28,64,.85);border:1px solid #4aa0ff;color:#fff;font-size:13px;
#   display:flex;align-items:center;justify-content:center;z-index:2}
# .cam-legend{display:flex;gap:14px;flex-wrap:wrap;font-size:12px;margin-top:10px}

# .top-user-area{display:flex;flex-direction:column;align-items:flex-end;gap:6px}
# .top-status{display:flex;align-items:center;gap:7px;color:#37e6ad;font-size:10px;font-weight:900;letter-spacing:.5px}
# .status-light{width:8px;height:8px;border-radius:50%;background:#18e89b;box-shadow:0 0 10px #18e89b}
# .top-user-line{display:flex;align-items:center;gap:10px}
# .alarm-wrap{position:relative;width:34px;height:34px;border:1px solid #2676c9;border-radius:50%;display:flex;align-items:center;justify-content:center;background:linear-gradient(145deg,#102e60,#071a38);box-shadow:0 0 12px #087cff44}
# .alarm-icon{font-size:21px;color:#eaf5ff;line-height:1}
# .alarm-dot{position:absolute;right:-3px;top:-4px;width:15px;height:15px;border-radius:50%;background:#ff365d;color:white;font-size:10px;font-weight:900;display:flex;align-items:center;justify-content:center;border:1px solid #071a38}
# .top-avatar{width:43px;height:43px;object-fit:cover;border-radius:50%;border:2px solid #25baff;box-shadow:0 0 13px #078bff88;display:block}
# .top-avatar-fallback{width:43px;height:43px;border-radius:50%;display:flex;align-items:center;justify-content:center;background:#173c70;border:2px solid #25baff;font-size:22px}
# .top-user-name{display:flex;flex-direction:column;gap:3px;color:#f4f8ff;font-size:11px;white-space:nowrap}
# .top-user-name span{color:#39e6ad;font-size:10px}
# .result-pneumonia{background:linear-gradient(100deg,#510b1b,#a80f2d);border:1px solid #ff4668;color:#fff;border-radius:12px;padding:13px 9px;text-align:center;font-weight:900;font-size:16px;box-shadow:0 0 18px #ff244744;transition:all .2s ease}
# .result-pneumonia:hover{background:linear-gradient(100deg,#861027,#e21b42);box-shadow:0 0 25px #ff244799;transform:translateY(-2px)}
# .result-normal{background:linear-gradient(100deg,#064333,#087d58);border:1px solid #25e6a2;color:#fff;border-radius:12px;padding:13px 9px;text-align:center;font-weight:900;font-size:16px;box-shadow:0 0 18px #00d99a33;transition:all .2s ease}
# .result-normal:hover{background:linear-gradient(100deg,#087c56,#0ab77c);box-shadow:0 0 25px #00d99a88;transform:translateY(-2px)}

# /* ---------- Cartes des espaces professionnels (style maquette) ---------- */
# [class*="st-key-rolecard_"]{border-radius:18px;padding:14px 16px 12px!important;gap:.35rem!important}
# .rc-title{display:flex;align-items:center;gap:10px;font-size:18px;font-weight:800;color:#fff;margin-bottom:10px}
# .rc-ico{width:34px;height:34px;border-radius:10px;display:flex;align-items:center;justify-content:center;
#   font-size:20px;background:rgba(255,255,255,.10);border:1px solid rgba(255,255,255,.28)}
# .rc-body{display:flex;gap:14px;align-items:stretch;flex-wrap:wrap}
# .rc-img{flex:0 0 42%;max-width:42%;min-width:150px;border-radius:12px;overflow:hidden;
#   border:1px solid rgba(255,255,255,.22);box-shadow:0 4px 16px rgba(0,0,0,.35)}
# .rc-img img{width:100%;height:100%;min-height:150px;object-fit:cover;display:block}
# .rc-list{flex:1 1 150px;display:flex;flex-direction:column;justify-content:center;gap:7px}
# .rc-item{display:flex;gap:8px;align-items:flex-start;color:#eaf3ff;font-size:12.5px;line-height:1.3}
# .rc-item b{color:#38e7ad;font-weight:900}
# .st-key-rolecard_admin{background:linear-gradient(135deg,#3a1a8f,#1a1654 60%,#0d1e4a);border:1px solid #8b4dff;box-shadow:0 0 22px #8b4dff44}
# .st-key-rolecard_doctor{background:linear-gradient(135deg,#0b6b57,#0a3b45 60%,#0b2048);border:1px solid #00d99a;box-shadow:0 0 22px #00d99a44}
# .st-key-rolecard_operator{background:linear-gradient(135deg,#0d4aa8,#0b2f6b 60%,#0b2048);border:1px solid #168dff;box-shadow:0 0 22px #168dff44}
# [class*="st-key-rolecard_"] button{border-radius:11px;font-weight:800;min-height:38px;color:#fff}
# .st-key-rolecard_admin button[kind="primary"]{background:linear-gradient(100deg,#7a43ff,#5a2fd8);border:1px solid #b99aff}
# .st-key-rolecard_doctor button[kind="primary"]{background:linear-gradient(100deg,#18c97e,#0a9f66);border:1px solid #6ff0b8}
# .st-key-rolecard_operator button[kind="primary"]{background:linear-gradient(100deg,#1c8cff,#1165d6);border:1px solid #7cc0ff}
# [class*="st-key-rolecard_"] button:disabled{opacity:.55;background:rgba(255,255,255,.07)!important;border:1px solid rgba(255,255,255,.18)!important}

# hr{border-color:#1b477e}footer{visibility:hidden}
# </style>
# """, unsafe_allow_html=True)

# # --------------------------- DATABASE ---------------------------
# def db():
#     # timeout + busy_timeout réduisent les erreurs "database is locked".
#     con = sqlite3.connect(DB_PATH, timeout=30, check_same_thread=False)
#     con.row_factory = sqlite3.Row
#     con.execute("PRAGMA busy_timeout = 30000")
#     con.execute("PRAGMA foreign_keys = ON")
#     return con

# def hash_password(password: str, salt: Optional[bytes] = None) -> str:
#     salt = salt or secrets.token_bytes(16)
#     digest = hashlib.pbkdf2_hmac("sha256", password.encode(), salt, 240_000)
#     return salt.hex() + ":" + digest.hex()

# def verify_password(password: str, stored: str) -> bool:
#     try:
#         salt_hex, digest_hex = stored.split(":")
#         candidate = hash_password(password, bytes.fromhex(salt_hex)).split(":")[1]
#         return hmac.compare_digest(candidate, digest_hex)
#     except Exception:
#         return False

# def init_db():
#     """Crée les tables et ajoute les comptes initiaux sans doublons.

#     INSERT OR IGNORE respecte la contrainte UNIQUE sur users.username.
#     La fonction peut donc être rappelée à chaque redémarrage Streamlit.
#     """
#     with db() as con:
#         con.execute("PRAGMA journal_mode = WAL")

#         con.execute("""CREATE TABLE IF NOT EXISTS users(
#             id INTEGER PRIMARY KEY AUTOINCREMENT,
#             username TEXT NOT NULL UNIQUE,
#             full_name TEXT NOT NULL,
#             role TEXT NOT NULL,
#             password_hash TEXT NOT NULL,
#             active INTEGER NOT NULL DEFAULT 1,
#             created_at TEXT NOT NULL
#         )""")

#         con.execute("""CREATE TABLE IF NOT EXISTS exams(
#             id INTEGER PRIMARY KEY AUTOINCREMENT,
#             patient_code TEXT NOT NULL,
#             patient_age INTEGER,
#             patient_sex TEXT,
#             image_name TEXT,
#             image_blob BLOB,
#             ai_result TEXT,
#             probability REAL,
#             status TEXT NOT NULL,
#             doctor_comment TEXT,
#             corrected_result TEXT,
#             created_by INTEGER NOT NULL,
#             validated_by INTEGER,
#             created_at TEXT NOT NULL,
#             validated_at TEXT
#         )""")

#         con.execute("""CREATE TABLE IF NOT EXISTS audit(
#             id INTEGER PRIMARY KEY AUTOINCREMENT,
#             username TEXT,
#             action TEXT NOT NULL,
#             details TEXT,
#             created_at TEXT NOT NULL
#         )""")

#         seed_users = [
#             ("admin", "Administrateur PULMOVISION AI", "Administrateur", "Admin@2026"),
#             ("medecin", "Dr. Radiologue Démonstration", "Radiologue / Médecin", "Medecin@2026"),
#             ("operateur", "Opérateur Démonstration", "Opérateur", "Operateur@2026"),
#         ]

#         now = datetime.now().isoformat(timespec="seconds")
#         for username, fullname, role, password in seed_users:
#             con.execute(
#                 """INSERT OR IGNORE INTO users
#                    (username, full_name, role, password_hash, active, created_at)
#                    VALUES (?, ?, ?, ?, 1, ?)""",
#                 (username, fullname, role, hash_password(password), now),
#             )

# def audit(action: str, details: str = ""):
#     user = st.session_state.get("user", {})
#     with db() as con:
#         con.execute("INSERT INTO audit(username,action,details,created_at) VALUES(?,?,?,?)",
#                     (user.get("username", "system"), action, details, datetime.now().isoformat(timespec="seconds")))

# def get_user(username: str):
#     with db() as con:
#         return con.execute("SELECT * FROM users WHERE username=? AND active=1", (username,)).fetchone()

# def all_users():
#     with db() as con:
#         return pd.read_sql_query("SELECT id,username,full_name,role,active,created_at FROM users ORDER BY id DESC", con)

# def get_exams(where="", params=()):
#     with db() as con:
#         return con.execute(f"SELECT * FROM exams {where} ORDER BY id DESC", params).fetchall()

# def current_role():
#     return st.session_state.user["role"]

# def can_medical_records():
#     # Les dossiers médicaux nominatifs sont réservés au médecin habilité.
#     return current_role() == "Radiologue / Médecin"

# def can_validate():
#     return current_role() == "Radiologue / Médecin"

# def is_admin():
#     return current_role() == "Administrateur"

# init_db()

# # --------------------------- AUTHENTICATION ---------------------------
# def login_screen():
#     left, right = st.columns([1.1, 1], gap="large")
#     with left:
#         # IMPORTANT : chaque bloc HTML est complet dans un seul st.markdown.
#         # Ne pas ouvrir une balise dans un appel et la fermer dans un autre :
#         # cela peut perturber le DOM lors des reruns Streamlit.
#         st.markdown(
#             """
#             <div class="hero">
#               <div style="font-weight:800;color:#078b82">PULMOVISION AI</div>
#               <h1>L’intelligence au service du diagnostic radiologique</h1>
#               <p>Analyse assistée • Validation médicale • Suivi sécurisé des examens</p>
#             </div>
#             """,
#             unsafe_allow_html=True,
#         )
#         if HERO_PATH.exists():
#             st.image(str(HERO_PATH), use_container_width=True)
#     with right:
#         st.markdown("## Connexion à votre espace")
#         st.caption("Connectez-vous avec votre compte professionnel.")
#         with st.form("login_form"):
#             username = st.text_input("Nom d'utilisateur", placeholder="Ex. medecin")
#             password = st.text_input("Mot de passe", type="password")
#             submit = st.form_submit_button("Se connecter", type="primary", use_container_width=True)
#         if submit:
#             user = get_user(username.strip())
#             if user and verify_password(password, user["password_hash"]):
#                 st.session_state.user = dict(user)
#                 audit("Connexion", "Ouverture de session")
#                 st.rerun()
#             st.error("Identifiants incorrects ou compte désactivé.")
#         st.info("Comptes de démonstration disponibles après la première installation :")
#         st.code("admin / Admin@2026\nmedecin / Medecin@2026\noperateur / Operateur@2026")
#         st.warning("Changez immédiatement ces mots de passe avant toute utilisation réelle.")

# if "user" not in st.session_state:
#     login_screen()
#     st.stop()

# USER = st.session_state.user
# ROLE = USER["role"]

# # --------------------------- HELPERS ---------------------------
# def metric_card(label, value, note, icon):
#     st.markdown(f"""<div class="kpi">
#       <div class="kpi-label">{icon} &nbsp; {label}</div>
#       <div class="kpi-value">{value}</div>
#       <div class="kpi-note">{note}</div></div>""", unsafe_allow_html=True)

# def image_from_blob(blob):
#     if not blob:
#         return None
#     try:
#         return Image.open(io.BytesIO(blob)).convert("RGB")
#     except Exception:
#         return None


# def display_pulmo_image(image, caption=None):
#     """Affiche une image avec la même méthode HTML/base64 que les vues fonctionnelles
#     de l'accueil et de la validation médicale.
#     """
#     if image is None:
#         st.warning("Image indisponible.")
#         return

#     if isinstance(image, np.ndarray):
#         array = np.asarray(image)
#         if array.dtype != np.uint8:
#             if np.issubdtype(array.dtype, np.floating):
#                 array = np.nan_to_num(array, nan=0.0, posinf=255.0, neginf=0.0)
#                 if array.max(initial=0) <= 1.0:
#                     array = array * 255.0
#             array = np.clip(array, 0, 255).astype(np.uint8)
#         image = Image.fromarray(array)

#     if not isinstance(image, Image.Image):
#         raise TypeError(f"Format d'image non pris en charge : {type(image).__name__}")

#     buffer = io.BytesIO()
#     image.save(buffer, format="PNG")
#     encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
#     caption_html = (
#         f"<div style='color:#a9c8f5;font-size:12px;margin-top:8px'>{caption}</div>"
#         if caption else ""
#     )
#     st.markdown(
#         "<div style='width:100%;text-align:center'>"
#         f"<img src='data:image/png;base64,{encoded}' "
#         "style='display:block;width:100%;height:auto;max-height:620px;"
#         "object-fit:contain;border-radius:10px;background:#020916' "
#         "alt='Visualisation radiologique'>"
#         f"{caption_html}</div>",
#         unsafe_allow_html=True,
#     )

# def pil_to_b64(img, fmt="JPEG"):
#     buf = io.BytesIO()
#     img.convert("RGB").save(buf, format=fmt, quality=92)
#     return base64.b64encode(buf.getvalue()).decode("ascii")

# def img_to_data_uri(path: Path) -> str:
#     """Convertit une image locale en data-URI pour l'intégrer dans le HTML d'une carte."""
#     if not path.exists():
#         return ""
#     suffix = path.suffix.lower()
#     mime = "image/png" if suffix == ".png" else "image/webp" if suffix == ".webp" else "image/jpeg"
#     return f"data:{mime};base64," + base64.b64encode(path.read_bytes()).decode("ascii")

# def render_gradcam_pair(original, overlay, show_legend=True):
#     """Affiche la paire « Radiographie originale / Localisation (Grad-CAM) »
#     dans deux cadres bleu nuit avec pastilles, lettre R et icône d'agrandissement.

#     Le HTML est volontairement construit sur UNE seule ligne sans indentation :
#     en Markdown, quatre espaces de tête transformeraient le bloc en code brut.
#     """
#     # Redimensionnement proportionnel : aucune déformation ni coupe des poumons.
#     def fit_width(image, width=560):
#         image = image.convert("RGB")
#         height = max(1, round(image.height * width / image.width))
#         return image.resize((width, height), Image.Resampling.LANCZOS)

#     o = pil_to_b64(fit_width(original))
#     h = pil_to_b64(fit_width(overlay))
#     html = (
#         "<div class='cam-pair'>"
#         "<div class='cam-card'>"
#         "<div class='cam-pill orig'>Radiographie originale</div>"
#         "<div class='cam-side'>R</div>"
#         f"<img src='data:image/jpeg;base64,{o}' alt='Radiographie originale'>"
#         "<div class='cam-expand'>⤢</div>"
#         "</div>"
#         "<div class='cam-card'>"
#         "<div class='cam-pill heat'>Localisation (Grad-CAM)</div>"
#         "<div class='cam-side'>R</div>"
#         f"<img src='data:image/jpeg;base64,{h}' alt='Localisation Grad-CAM'>"
#         "<div class='cam-expand'>⤢</div>"
#         "</div>"
#         "</div>"
#     )
#     if show_legend:
#         html += (
#             "<div style='margin-top:12px'>"
#             "<div style='height:10px;border-radius:6px;background:linear-gradient(90deg,"
#             "#001ea0,#005aff,#00c8ff,#28e678,#ffeb00,#ff7800,#c8000a)'></div>"
#             "<div style='display:flex;justify-content:space-between;font-size:11px;color:#b8d4ff;margin-top:4px'>"
#             "<span>Faible</span><span>Intermédiaire</span><span>Élevée</span><span>Forte</span></div>"
#             "<div style='font-size:10px;color:#8fb0e0;margin-top:6px'>Intensité d'activation du modèle "
#             "(contour blanc = zone la plus activée). Ce n'est pas une lésion confirmée.</div></div>"
#         )
#         info = st.session_state.get("cam_info")
#         if info:
#             html += (
#                 "<div style='margin-top:8px;padding:8px 12px;border:1px solid #2f7dff;border-radius:10px;"
#                 "background:#071a38;font-size:12px;color:#dcecff'>"
#                 f"🎯 Zone la plus activée : <b>{info['zone']}</b> · "
#                 f"{info['area']:.0f}% de la surface pulmonaire</div>"
#             )
#     st.markdown(html, unsafe_allow_html=True)

# @st.cache_resource(show_spinner="Chargement du modèle VGG16...")
# def load_model(path_string):
#     import tensorflow as tf
#     return tf.keras.models.load_model(path_string, compile=False)

# def find_model():
#     for p in MODEL_CANDIDATES:
#         if p.exists():
#             return p
#     return None

# def predict_xray(pil_image):
#     model_path = find_model()
#     if model_path is None:
#         return None, None, "Modèle introuvable. Ajoutez RadiologyAI_VGG16.keras à la racine ou dans artifacts/."
#     try:
#         import tensorflow as tf
#         from tensorflow.keras.applications.vgg16 import preprocess_input
#         model = load_model(str(model_path))
#         img = ImageOps.fit(pil_image.convert("RGB"), (224, 224))
#         arr = np.asarray(img, dtype=np.float32)
#         arr = np.expand_dims(arr, axis=0)
#         arr = preprocess_input(arr)
#         pred = np.asarray(model.predict(arr, verbose=0)).reshape(-1)
#         # Le notebook utilise une sortie sigmoid: 0=NORMAL, 1=PNEUMONIA.
#         probability = float(pred[0])
#         label = "PNEUMONIA" if probability >= 0.5 else "NORMAL"
#         confidence = probability if label == "PNEUMONIA" else 1.0 - probability
#         return label, confidence, None
#     except Exception as exc:
#         return None, None, f"Erreur lors de l'analyse du modèle : {exc}"

# def prepare_vgg_input(pil_image):
#     """Prépare exactement une image 224x224 pour le prétraitement VGG16."""
#     from tensorflow.keras.applications.vgg16 import preprocess_input
#     image = ImageOps.fit(pil_image.convert("RGB"), (224, 224))
#     array = np.asarray(image, dtype=np.float32)[None, ...]
#     return preprocess_input(array), image


# def lung_region_mask(height: int, width: int) -> np.ndarray:
#     """Masque thoracique bilatéral APPROXIMATIF (deux champs pulmonaires séparés par le médiastin).

#     Ce masque n'est pas une segmentation anatomique validée. Pour une
#     localisation clinique précise, utiliser un U-Net pulmonaire validé.
#     """
#     yy, xx = np.mgrid[0:height, 0:width]
#     x = (xx + 0.5) / width
#     y = (yy + 0.5) / height
#     spread = 0.06 * (y - 0.5)                      # les poumons s'écartent vers le bas
#     rx = 0.175 + 0.04 * (y - 0.5)
#     left = ((x - (0.34 - spread)) / rx) ** 2 + ((y - 0.53) / 0.345) ** 2 <= 1
#     right = ((x - (0.66 + spread)) / rx) ** 2 + ((y - 0.53) / 0.345) ** 2 <= 1
#     mask = (left | right).astype(np.uint8) * 255
#     mask_img = Image.fromarray(mask).filter(ImageFilter.GaussianBlur(radius=max(3, width * 0.022)))
#     return np.asarray(mask_img, dtype=np.float32) / 255.0


# @st.cache_resource(show_spinner="Préparation de Grad-CAM...")
# def load_grad_model(model_path: str):
#     """Construit Grad-CAM à partir du VGG16 imbriqué et de sa tête de classification."""
#     import tensorflow as tf
#     from tensorflow.keras import Model, Input
#     trained_model = load_model(model_path)
#     try:
#         vgg_base = trained_model.get_layer("vgg16")
#     except ValueError:
#         candidates = [layer for layer in trained_model.layers if isinstance(layer, tf.keras.Model)]
#         if not candidates:
#             raise ValueError("Base VGG16 imbriquée introuvable dans le modèle.")
#         vgg_base = candidates[0]
#     last_conv = vgg_base.get_layer("block5_conv3")
#     base_position = trained_model.layers.index(vgg_base)
#     head_input = Input(shape=tuple(vgg_base.output.shape[1:]))
#     x = head_input
#     for layer in trained_model.layers[base_position + 1:]:
#         x = layer(x, training=False)
#     head_model = Model(head_input, x, name="pulmovision_classification_head")
#     grad_model = Model(
#         inputs=vgg_base.input,
#         outputs=[last_conv.output, head_model(vgg_base.output)],
#         name="pulmovision_gradcam"
#     )
#     return grad_model


# @st.cache_resource(show_spinner="Chargement du modèle U-Net pulmonaire...")
# def load_lung_unet(model_path: str):
#     """Charge un modèle U-Net pulmonaire déjà entraîné."""
#     import tensorflow as tf
#     return tf.keras.models.load_model(model_path, compile=False)


# def find_lung_model():
#     for candidate in LUNG_MODEL_CANDIDATES:
#         if candidate.exists():
#             return candidate
#     return None


# def predict_lung_mask(
#     pil_image,
#     lung_model,
#     output_size=(224, 224),
#     threshold=0.5,
#     return_details=False,
#     preprocess_mode="zero_one",
#     foreground_channel=1,
# ):
#     """
#     Prédit un masque pulmonaire sans inventer de segmentation.
#     preprocess_mode doit correspondre AU prétraitement du notebook d'entraînement :
#       - "vgg16" : preprocess_input VGG16 (RGB, valeurs initiales 0..255)
#       - "zero_one" : RGB normalisé dans [0,1]
#       - "zero_255" : RGB brut dans [0,255]
#       - "gray_zero_one" : niveaux de gris dans [0,1]
#     Pour le notebook U-Net fourni : RGB 256x256, resize direct, puis /255.0.
#     Ne pas appliquer preprocess_input VGG16 à ce U-Net : le notebook ne le fait pas.
#     """
#     import tensorflow as tf

#     input_shape = lung_model.input_shape
#     if isinstance(input_shape, list):
#         if len(input_shape) != 1:
#             raise ValueError(f"U-Net multi-entrées non pris en charge : {input_shape}")
#         input_shape = input_shape[0]
#     if len(input_shape) != 4:
#         raise ValueError(f"Forme d'entrée U-Net inattendue : {input_shape}")

#     height = int(input_shape[1] or 224)
#     width = int(input_shape[2] or 224)
#     channels = int(input_shape[3] or 3)

#     if channels == 1:
#         resized = pil_image.convert("L").resize(
#             (width, height), Image.Resampling.BILINEAR
#         )
#         arr = np.asarray(resized, dtype=np.float32)[..., None]
#         if preprocess_mode in ("zero_one", "gray_zero_one", "vgg16"):
#             arr = arr / 255.0
#         elif preprocess_mode != "zero_255":
#             raise ValueError(f"Prétraitement inconnu : {preprocess_mode}")
#     elif channels == 3:
#         # Le notebook d'entraînement utilise Image.resize((256,256)) sans crop.
#         # On reproduit ce même comportement pour éviter un décalage de distribution.
#         resized = pil_image.convert("RGB").resize(
#             (width, height), Image.Resampling.BILINEAR
#         )
#         arr = np.asarray(resized, dtype=np.float32)
#         if preprocess_mode == "vgg16":
#             from tensorflow.keras.applications.vgg16 import preprocess_input
#             arr = preprocess_input(arr.copy())
#         elif preprocess_mode == "zero_one":
#             arr = arr / 255.0
#         elif preprocess_mode == "zero_255":
#             pass
#         elif preprocess_mode == "gray_zero_one":
#             raise ValueError("Le mode niveaux de gris exige une entrée U-Net à 1 canal.")
#         else:
#             raise ValueError(f"Prétraitement inconnu : {preprocess_mode}")
#     else:
#         raise ValueError(f"Entrée U-Net à {channels} canaux non prise en charge.")

#     x = np.expand_dims(arr.astype(np.float32), axis=0)
#     raw = lung_model.predict(x, verbose=0)

#     if isinstance(raw, dict):
#         if not raw:
#             raise ValueError("Sortie U-Net vide.")
#         raw = next(iter(raw.values()))
#     elif isinstance(raw, (list, tuple)):
#         if not raw:
#             raise ValueError("Le modèle U-Net n'a retourné aucune sortie.")
#         raw = raw[0]

#     raw_array = np.asarray(raw, dtype=np.float32)
#     pred = raw_array
#     if pred.ndim == 4:
#         if pred.shape[0] != 1:
#             raise ValueError(f"Batch U-Net inattendu : {pred.shape}")
#         pred = pred[0]
#     if pred.ndim == 3:
#         if pred.shape[-1] == 1:
#             pred = pred[..., 0]
#         elif pred.shape[-1] == 2:
#             if foreground_channel not in (0, 1):
#                 raise ValueError("foreground_channel doit valoir 0 ou 1.")
#             pred = pred[..., foreground_channel]
#         else:
#             raise ValueError(
#                 f"Sortie U-Net à {pred.shape[-1]} canaux : ordre des classes inconnu."
#             )
#     if pred.ndim != 2:
#         raise ValueError(f"Sortie U-Net inattendue : {pred.shape}")
#     if not np.isfinite(pred).all():
#         raise ValueError("La sortie U-Net contient NaN ou des valeurs infinies.")

#     raw_min, raw_max, raw_mean = float(pred.min()), float(pred.max()), float(pred.mean())
#     # Une sortie sigmoid est déjà une probabilité. Une sortie linéaire/logit
#     # doit être explicitement identifiée par le développeur, pas devinée ici.
#     if raw_min < 0.0 or raw_max > 1.0:
#         activation = "sortie hors [0,1] : interprétation sigmoid appliquée (à confirmer)"
#         pred = 1.0 / (1.0 + np.exp(-np.clip(pred, -50.0, 50.0)))
#     else:
#         activation = "valeurs dans [0,1]"

#     prob_img = Image.fromarray(pred.astype(np.float32), mode="F")
#     prob_img = prob_img.resize(output_size, Image.Resampling.BILINEAR)
#     probabilities = np.clip(np.asarray(prob_img, dtype=np.float32), 0.0, 1.0)
#     mask = (probabilities >= float(threshold)).astype(np.uint8)

#     try:
#         import cv2
#         mask = cv2.morphologyEx(
#             mask, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8)
#         )
#     except ImportError:
#         pass

#     coverage = float(mask.mean())
#     diagnostics = {
#         "preprocessing": preprocess_mode,
#         "input_shape": tuple(x.shape),
#         "model_input_shape": tuple(input_shape),
#         "output_shape": tuple(raw_array.shape),
#         "raw_min": raw_min,
#         "raw_max": raw_max,
#         "raw_mean": raw_mean,
#         "prob_min": float(probabilities.min()),
#         "prob_max": float(probabilities.max()),
#         "prob_mean": float(probabilities.mean()),
#         "threshold": float(threshold),
#         "coverage": coverage,
#         "activation_interpretation": activation,
#         "foreground_channel": foreground_channel if len(input_shape) == 4 else None,
#     }

#     # Ne jamais forcer artificiellement un masque si la prédiction est vide.
#     if coverage < 0.01 or coverage > 0.90:
#         raise ValueError(
#             "Masque U-Net non exploitable : "
#             f"couverture={coverage:.2%}, "
#             f"probabilités=[{diagnostics['prob_min']:.6f}, "
#             f"{diagnostics['prob_max']:.6f}], "
#             f"moyenne={diagnostics['prob_mean']:.6f}, "
#             f"seuil={threshold:.2f}, "
#             f"sortie brute=[{raw_min:.6f}, {raw_max:.6f}], "
#             f"prétraitement={preprocess_mode}. "
#             "Ne pas abaisser arbitrairement le seuil : vérifier le notebook "
#             "d'entraînement, l'encodage des masques et le bon fichier .keras."
#         )
#     mask_float = mask.astype(np.float32)
#     return (mask_float, diagnostics) if return_details else mask_float


# @st.cache_resource(show_spinner="Préparation du Grad-CAM Pro...")
# def load_multi_grad_model(model_path: str):
#     """Modèle qui renvoie les activations de block3/4/5_conv3 + la prédiction finale."""
#     import tensorflow as tf
#     from tensorflow.keras import Model, Input
#     trained = load_model(model_path)
#     try:
#         vgg_base = trained.get_layer("vgg16")
#     except ValueError:
#         candidates = [l for l in trained.layers if isinstance(l, tf.keras.Model)]
#         if not candidates:
#             raise ValueError("Base VGG16 imbriquée introuvable dans le modèle.")
#         vgg_base = candidates[0]
#     convs = [vgg_base.get_layer(n).output for n in ("block3_conv3", "block4_conv3", "block5_conv3")]
#     position = trained.layers.index(vgg_base)
#     head_in = Input(shape=tuple(vgg_base.output.shape[1:]))
#     x = head_in
#     for layer in trained.layers[position + 1:]:
#         x = layer(x, training=False)
#     head = Model(head_in, x)
#     return Model(vgg_base.input, convs + [head(vgg_base.output)], name="pulmovision_gradcam_pro")


# def _resize_float(arr, size=224):
#     """Redimensionne une carte float32 en bicubique (mode PIL 'F')."""
#     return np.asarray(Image.fromarray(arr.astype(np.float32), mode="F").resize((size, size), Image.Resampling.BICUBIC), dtype=np.float32)


# def _norm01(arr):
#     arr = np.maximum(arr, 0)
#     return arr / (arr.max() + 1e-8)


# def create_lung_gradcam(
#     pil_image, target_class="PNEUMONIA", style="maquette",
#     unet_preprocess_mode="zero_one"
# ):
#     """
#     Grad-CAM PRO :
#       - LayerCAM (poids par pixel, plus précis que Grad-CAM) sur block3/4/5_conv3 puis fusion multi-échelle ;
#       - gradient calculé sur le LOGIT (évite la saturation du sigmoid) ;
#       - Test-Time Augmentation (petits décalages) pour stabiliser la carte ;
#       - restriction au champ pulmonaire (U-Net si disponible, sinon masque approximatif) ;
#       - affichage SANS voile : seules les zones réellement activées sont colorées ;
#       - contour blanc de la zone la plus activée + localisation (côté / hauteur).
#     style="maquette" : rendu identique à la maquette (voile bleu sur les deux poumons,
#     dégradé cyan > vert > jaune > orange > rouge sur le foyer, sans contour).
#     style="precis"   : rendu sans voile, avec contour blanc de la zone la plus activée.
#     Retour : image originale, overlay, probabilité pneumonie, statut de segmentation.
#     Les détails de la zone sont dans st.session_state["cam_info"].
#     """
#     import tensorflow as tf

#     model_path = find_model()
#     if model_path is None:
#         raise FileNotFoundError("Modèle VGG16 introuvable.")

#     lung_path = find_lung_model()
#     lung_model = None
#     lung_model_load_error = None
#     if lung_path is not None:
#         try:
#             lung_model = load_lung_unet(str(lung_path))
#         except Exception as unet_load_exc:
#             # Une erreur de chargement U-Net ne doit pas empêcher Grad-CAM VGG16.
#             lung_model_load_error = str(unet_load_exc)

#     grad_model = load_multi_grad_model(str(model_path))
#     input_array, original = prepare_vgg_input(pil_image)

#     # ---- 1. LayerCAM multi-couches + TTA (décalages de quelques pixels) ----
#     shifts = [(0, 0), (8, 0), (-8, 0), (0, 8), (0, -8)]
#     layer_weights = [0.25, 0.35, 0.40]            # détail fin -> sémantique
#     fused = np.zeros((224, 224), dtype=np.float32)
#     probability = None
#     eps = 1e-6

#     for k, (dy, dx) in enumerate(shifts):
#         shifted = np.roll(input_array, shift=(dy, dx), axis=(1, 2))
#         x = tf.convert_to_tensor(shifted)
#         with tf.GradientTape() as tape:
#             c3, c4, c5, out = grad_model(x, training=False)
#             if int(out.shape[-1]) == 1:
#                 p = out[:, 0]
#                 pneu_prob = p
#                 logit = tf.math.log(p + eps) - tf.math.log(1.0 - p + eps)
#                 score = logit if target_class == "PNEUMONIA" else -logit
#             elif int(out.shape[-1]) == 2:
#                 idx = 1 if target_class == "PNEUMONIA" else 0
#                 p = out[:, idx]
#                 pneu_prob = out[:, 1]
#                 score = tf.math.log(p + eps) - tf.math.log(1.0 - p + eps)
#             else:
#                 raise ValueError("Le modèle doit avoir une sortie sigmoid ou softmax à 2 classes.")
#         grads = tape.gradient(score, [c3, c4, c5])
#         if any(g is None for g in grads):
#             raise ValueError("Gradients indisponibles pour une couche convolutionnelle.")
#         if probability is None:
#             probability = float(pneu_prob.numpy().reshape(-1)[0])

#         cam_sum = np.zeros((224, 224), dtype=np.float32)
#         for act, grad, w in zip([c3, c4, c5], grads, layer_weights):
#             layercam = tf.nn.relu(tf.reduce_sum(tf.nn.relu(grad) * act, axis=-1))[0].numpy()
#             cam_sum += w * _resize_float(_norm01(layercam))
#         # on remet la carte dans le repère de l'image d'origine
#         cam_sum = np.roll(cam_sum, shift=(-dy, -dx), axis=(0, 1))
#         fused += cam_sum / len(shifts)

#     # ---- 2. Lissage léger ----
#     heat = _norm01(fused)
#     blurred = Image.fromarray(np.uint8(heat * 255)).filter(ImageFilter.GaussianBlur(radius=(6.0 if style == "maquette" else 2.0)))
#     heat = np.asarray(blurred, dtype=np.float32) / 255.0

#     # ---- 3. Masque pulmonaire ----
#     # Grad-CAM VGG16 reste calculable même si U-Net est absent ou défaillant.
#     # Le masque géométrique n'est utilisé que pour limiter visuellement la
#     # carte Grad-CAM ; il ne doit jamais être présenté comme une segmentation.
#     if lung_model is not None:
#         try:
#             lung_mask = predict_lung_mask(
#                 pil_image, lung_model, output_size=(224, 224), threshold=0.5,
#                 preprocess_mode=unet_preprocess_mode
#             )
#             segmentation_status = "U-Net"
#         except Exception as unet_exc:
#             lung_mask = lung_region_mask(224, 224)
#             segmentation_status = (
#                 "Masque thoracique approximatif — U-Net indisponible : "
#                 f"{str(unet_exc)[:220]}"
#             )
#     else:
#         lung_mask = lung_region_mask(224, 224)
#         if lung_model_load_error:
#             segmentation_status = (
#                 "Masque thoracique approximatif — échec chargement U-Net : "
#                 f"{lung_model_load_error[:220]}"
#             )
#         else:
#             segmentation_status = "Masque thoracique approximatif — modèle U-Net absent"
#     inside = lung_mask > 0.5
#     if not inside.any():
#         raise ValueError("Aucun champ pulmonaire détecté.")
#     heat = heat * lung_mask

#     # ---- 4. Normalisation robuste dans les poumons ----
#     values = heat[inside]
#     low = float(np.percentile(values, 5 if style == "maquette" else 50))
#     high = float(np.percentile(values, 99.7))
#     heat = np.clip((heat - low) / max(high - low, 1e-6), 0, 1)
#     if style == "maquette":
#         heat = np.power(heat, 1.25)

#     # ---- 5. Palette thermique ----
#     palette = np.array([
#         [0, 30, 160], [0, 90, 255], [0, 200, 255],
#         [40, 230, 120], [255, 235, 0], [255, 120, 0], [200, 0, 10]
#     ], dtype=np.float32)
#     scaled = heat * (len(palette) - 1)
#     i0 = np.floor(scaled).astype(np.int32)
#     i1 = np.minimum(i0 + 1, len(palette) - 1)
#     frac = (scaled - i0)[..., None]
#     color_map = palette[i0] * (1 - frac) + palette[i1] * frac

#     # ---- 6. Opacité progressive : pas de voile, seulement les vraies activations ----
#     if style == "maquette":
#         alpha = ((0.42 + 0.46 * heat) * lung_mask)[..., None]
#     else:
#         t = np.clip((heat - 0.25) / 0.35, 0, 1)
#         alpha = (t * t * (3 - 2 * t) * 0.80 * lung_mask)[..., None]
#     base = np.asarray(original.convert("RGB"), dtype=np.float32)
#     overlay = base * (1 - alpha) + color_map * alpha

#     # ---- 7. Contour de la zone la plus activée ----
#     zone = (heat >= 0.55) & inside
#     zone_img = Image.fromarray(zone.astype(np.uint8) * 255)
#     edge = (np.asarray(zone_img.filter(ImageFilter.MaxFilter(5)), dtype=np.int16)
#             - np.asarray(zone_img.filter(ImageFilter.MinFilter(3)), dtype=np.int16)) > 0
#     if style != "maquette":
#         overlay[edge] = overlay[edge] * 0.15 + np.array([255, 255, 255], dtype=np.float32) * 0.85
#     overlay = np.clip(overlay, 0, 255).astype(np.uint8)

#     # ---- 8. Localisation textuelle (convention radiologique : gauche de l'image = côté droit du patient) ----
#     info = None
#     if target_class == "PNEUMONIA" and zone.any():
#         yy, xx = np.nonzero(zone)
#         wts = heat[yy, xx]
#         cx = float(np.average(xx, weights=wts))
#         cy = float(np.average(yy, weights=wts))
#         left_mass = float(wts[xx < 112].sum()) / float(wts.sum())
#         if 0.25 <= left_mass <= 0.75:
#             side = "Atteinte bilatérale"
#         elif left_mass > 0.75:
#             side = "Poumon droit du patient"
#         else:
#             side = "Poumon gauche du patient"
#         rows_in = np.nonzero(inside.any(axis=1))[0]
#         rel = (cy - rows_in.min()) / max(rows_in.max() - rows_in.min(), 1)
#         level = "zone supérieure" if rel < 0.33 else "zone moyenne" if rel < 0.66 else "zone inférieure"
#         info = {
#             "zone": f"{side} · {level}",
#             "area": 100.0 * float(zone.sum()) / float(inside.sum()),
#             "cx": cx, "cy": cy,
#         }
#     st.session_state["cam_info"] = info

#     return original, Image.fromarray(overlay), probability, segmentation_status


# def build_medical_pdf(exam_row):
#     """Génère un PDF avec la radiographie originale et la conclusion validée."""
#     from reportlab.lib import colors
#     from reportlab.lib.pagesizes import A4
#     from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
#     from reportlab.lib.units import mm
#     from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, Image as RLImage
#     from reportlab.lib.enums import TA_CENTER

#     if exam_row["status"] != "Validé" or not exam_row["corrected_result"]:
#         raise ValueError("Le rapport PDF est disponible uniquement après validation médicale.")

#     output = io.BytesIO()
#     doc = SimpleDocTemplate(output, pagesize=A4, rightMargin=18*mm, leftMargin=18*mm,
#                             topMargin=16*mm, bottomMargin=16*mm)
#     styles = getSampleStyleSheet()
#     title_style = ParagraphStyle("PulmoVisionTitle", parent=styles["Title"], textColor=colors.HexColor("#12366B"), alignment=TA_CENTER, fontSize=19)
#     small = ParagraphStyle("Small", parent=styles["BodyText"], fontSize=8, leading=11, textColor=colors.HexColor("#52627A"))
#     story = [Paragraph("PULMOVISION AI — RAPPORT D’EXAMEN RADIOLOGIQUE", title_style),
#              Paragraph("Hôpital régional de Thiès · Service de Radiologie", styles["Normal"]), Spacer(1, 8*mm)]

#     doctor_name = "Médecin habilité"
#     with db() as con:
#         if exam_row["validated_by"]:
#             row = con.execute("SELECT full_name FROM users WHERE id=?", (exam_row["validated_by"],)).fetchone()
#             if row:
#                 doctor_name = row["full_name"]

#     data = [
#         ["Référence", f"RA-{exam_row['id']:04d}"],
#         ["Code patient", str(exam_row["patient_code"])],
#         ["Âge / Sexe", f"{exam_row['patient_age'] or 'Non renseigné'} / {exam_row['patient_sex'] or 'Non renseigné'}"],
#         ["Date de l'analyse", str(exam_row["created_at"])],
#         ["Résultat IA", str(exam_row["ai_result"])],
#         ["Confiance IA", f"{(exam_row['probability'] or 0)*100:.1f}%"],
#         ["Conclusion médicale validée", str(exam_row["corrected_result"])],
#         ["Médecin validateur", doctor_name],
#         ["Date de validation", str(exam_row["validated_at"] or "Non renseignée")],
#         ["Commentaire médical", str(exam_row["doctor_comment"] or "Aucun commentaire")],
#     ]
#     table = Table(data, colWidths=[53*mm, 115*mm])
#     table.setStyle(TableStyle([
#         ("BACKGROUND", (0,0), (0,-1), colors.HexColor("#EAF2FF")),
#         ("TEXTCOLOR", (0,0), (0,-1), colors.HexColor("#12366B")),
#         ("GRID", (0,0), (-1,-1), 0.4, colors.HexColor("#D5E1F0")),
#         ("VALIGN", (0,0), (-1,-1), "TOP"),
#         ("LEFTPADDING", (0,0), (-1,-1), 7), ("RIGHTPADDING", (0,0), (-1,-1), 7),
#         ("TOPPADDING", (0,0), (-1,-1), 6), ("BOTTOMPADDING", (0,0), (-1,-1), 6),
#     ]))
#     story += [table, Spacer(1, 7*mm), Paragraph("Radiographie thoracique associée à l’examen", styles["Heading2"])]
#     original = image_from_blob(exam_row["image_blob"])
#     if original:
#         image_buffer = io.BytesIO()
#         original.save(image_buffer, format="PNG")
#         image_buffer.seek(0)
#         story.append(RLImage(image_buffer, width=105*mm, height=75*mm, kind="proportional"))
#     story += [Spacer(1, 5*mm), Paragraph("Document généré par PULMOVISION AI. La conclusion ci-dessus correspond à la validation enregistrée par le médecin. Ce document ne remplace pas le dossier médical officiel ni la signature réglementaire requise.", small)]
#     doc.build(story)
#     output.seek(0)
#     return output.getvalue()


# def create_exam(patient_code, age, sex, filename, blob, result, probability):
#     with db() as con:
#         con.execute("""INSERT INTO exams(patient_code,patient_age,patient_sex,image_name,image_blob,
#             ai_result,probability,status,created_by,created_at)
#             VALUES(?,?,?,?,?,?,?,?,?,?)""",
#             (patient_code, age, sex, filename, blob, result, probability, "À valider",
#              USER["id"], datetime.now().isoformat(timespec="seconds")))
#     audit("Nouvelle analyse", f"Patient {patient_code} - {result}")

# def status_badge(status):
#     colors = {"À valider":"#fff1d6","Validé":"#d9fbe9","À revoir":"#fff3c4","Rejeté":"#ffe0e0"}
#     return f"<span style='background:{colors.get(status,'#edf2f7')};padding:5px 10px;border-radius:20px;font-weight:700;font-size:12px'>{status}</span>"

# def exam_dataframe(rows):
#     data = []
#     for r in rows:
#         data.append({
#             "ID": f"RA-{r['id']:04d}", "Patient": r["patient_code"],
#             "Résultat IA": r["ai_result"] or "Non disponible",
#             "Confiance": f"{(r['probability'] or 0)*100:.1f}%",
#             "Statut": r["status"], "Créé le": r["created_at"][:16].replace("T"," ")
#         })
#     return pd.DataFrame(data)

# # --------------------------- SIDEBAR ---------------------------
# with st.sidebar:
#     st.markdown("## 🫁 PULMOVISION AI")
#     if PROFILE_PATH.exists():
#         st.image(str(PROFILE_PATH), width=82)
#     st.markdown(f"**{USER['full_name']}**")
#     st.caption(f"Rôle : {ROLE}")
#     st.divider()

#     pages = ["Accueil", "Analyse patient", "Validation médicale", "Galerie", "Performance"]
#     if can_medical_records() or is_admin():
#         pages += ["Dossiers & rapports", "Historique médical"]
#     if is_admin():
#         pages += ["Utilisateurs", "Journal d'audit", "Paramètres"]

#     if "active_page" not in st.session_state or st.session_state["active_page"] not in pages:
#         st.session_state["active_page"] = "Accueil"
#     if st.session_state.get("quick_page") in pages:
#         st.session_state["active_page"] = st.session_state.pop("quick_page")
#     page = st.radio("NAVIGATION", pages, key="active_page", label_visibility="collapsed")
#     if st.session_state.get("quick_page") in pages:
#         page = st.session_state.pop("quick_page")
#     st.divider()
#     st.markdown("🔐 **Accès sécurisé**")
#     st.caption("Les permissions sont appliquées selon votre rôle.")
#     if st.button("Déconnexion", use_container_width=True):
#         audit("Déconnexion", "Fermeture de session")
#         del st.session_state["user"]
#         st.rerun()

# # --------------------------- TOP HEADER ---------------------------
# head_a, head_b, head_c = st.columns([1.15, 3.0, 1.9], vertical_alignment="center")
# with head_a:
#     st.markdown(
#         "<div style='font-size:12px;font-weight:900;line-height:1.3;color:#eaf4ff'>✚ HÔPITAL RÉGIONAL DE THIÈS"
#         "<br><span style='font-size:10px;color:#7ebdff'>SERVICE DE RADIOLOGIE</span></div>",
#         unsafe_allow_html=True
#     )
# with head_b:
#     st.markdown(
#         "<div style='font-size:26px;font-weight:900;letter-spacing:.5px;color:#fff'>🫁 PULMO"
#         "<span style='color:#16c8ff'>VISION</span> AI</div>"
#         "<div style='font-size:11px;color:#b8d4ff'>Plateforme intelligente d’analyse des radiographies thoraciques</div>",
#         unsafe_allow_html=True
#     )
# with head_c:
#     avatar_html = ""
#     if PROFILE_PATH.exists():
#         try:
#             avatar_bytes = PROFILE_PATH.read_bytes()
#             avatar_b64 = base64.b64encode(avatar_bytes).decode("ascii")
#             avatar_ext = PROFILE_PATH.suffix.lower().replace(".", "")
#             avatar_mime = "image/png" if avatar_ext == "png" else "image/webp" if avatar_ext == "webp" else "image/jpeg"
#             avatar_html = f"<img src='data:{avatar_mime};base64,{avatar_b64}' class='top-avatar' alt='Photo de profil'>"
#         except Exception:
#             avatar_html = "<div class='top-avatar-fallback'>👤</div>"
#     else:
#         avatar_html = "<div class='top-avatar-fallback'>👤</div>"

#     st.markdown(
#         "<div class='top-user-area'>"
#         "<div class='top-status'><span class='status-light'></span>SYSTÈME OPÉRATIONNEL</div>"
#         "<div class='top-user-line'>"
#         "<div class='alarm-wrap'><span class='alarm-icon'>🔔</span><span class='alarm-dot'>!</span></div>"
#         + avatar_html +
#         f"<div class='top-user-name'><b>{USER['full_name']}</b><span>● {ROLE}</span></div>"
#         "</div></div>",
#         unsafe_allow_html=True
#     )
# st.markdown("<div style='height:2px;background:linear-gradient(90deg,#168dff,#22d8ff,#7a43ff);margin:8px 0 13px'></div>", unsafe_allow_html=True)

# # --------------------------- PAGES ---------------------------
# if page == "Accueil":
#     rows = get_exams("WHERE created_by=?", (USER["id"],)) if ROLE == "Opérateur" else get_exams()
#     total = len(rows)
#     pending = sum(r["status"] == "À valider" for r in rows)
#     validated = sum(r["status"] == "Validé" for r in rows)
#     pneumonia = sum(r["ai_result"] == "PNEUMONIA" for r in rows)
#     latest = rows[0] if rows else None

#     kpis = st.columns(5, gap="small")
#     with kpis[0]: metric_card("Examens enregistrés", total, "Dossiers présents", "▱")
#     with kpis[1]: metric_card("Analyses IA réalisées", total, "Prédictions enregistrées", "✦")
#     with kpis[2]: metric_card("Validations médicales", validated, "Décisions enregistrées", "✓")
#     with kpis[3]: metric_card("Résultats PNEUMONIA", pneumonia, "À confirmer médicalement", "🫁")
#     with kpis[4]: metric_card("Examens en attente", pending, "File de validation", "◷")

#     st.markdown("<div style='height:7px'></div><div class='panel' style='padding:10px 14px;margin-bottom:7px'><span style='font-size:18px;font-weight:900;color:#fff'>🫁 Analyse d’une radiographie thoracique</span><span style='float:right;color:#7ecbff;font-size:10px'>VGG16 · GRAD-CAM · VALIDATION MÉDICALE</span></div>", unsafe_allow_html=True)

#     left, center, right = st.columns([0.72,1.55,1.0], gap="small")
#     with left:
#         st.markdown("<div class='panel'><h4>Parcours d’analyse</h4>", unsafe_allow_html=True)
#         for n, title, sub in [("1","Importation","Image thoracique"),("2","Prétraitement","224 × 224"),("3","Prédiction","VGG16"),("4","Explication","Grad-CAM"),("5","Validation","Médecin")]:
#             st.markdown(f"<div style='padding:8px 2px;border-bottom:1px solid #173b6c'><span style='color:#42e5a7;font-weight:900'>{n}</span> &nbsp;<b style='color:#f4f8ff;font-size:11px'>{title}</b><br><span style='color:#9dbde8;font-size:10px;margin-left:22px'>{sub}</span></div>", unsafe_allow_html=True)
#         st.markdown("</div>", unsafe_allow_html=True)
#         if st.button("▶ Nouvelle analyse", type="primary", use_container_width=True):
#             st.session_state["quick_page"] = "Analyse patient"
#             st.rerun()

#     with center:
#         st.markdown("<div class='panel'><h3>🩻 Radiographie originale & localisation Grad-CAM</h3>", unsafe_allow_html=True)
#         if latest:
#             im = image_from_blob(latest["image_blob"])
#             if im:
#                 try:
#                     target = "PNEUMONIA" if latest["ai_result"] == "PNEUMONIA" else "NORMAL"
#                     cam_original, cam_overlay, _, _ = create_lung_gradcam(im, target)
#                     render_gradcam_pair(cam_original, cam_overlay)
#                 except Exception as exc:
#                     st.warning(f"Grad-CAM indisponible : {exc}")
#                     st.image(im, use_container_width=True)
#                 st.caption(f"Examen RA-{latest['id']:04d} · Patient {latest['patient_code']} · {latest['created_at'][:16].replace('T',' ')}")
#             else:
#                 st.warning("L’image de cet examen ne peut pas être affichée.")
#         else:
#             st.markdown("<div style='padding:42px 8px;text-align:center;border:1px dashed #2867a8;border-radius:12px;background:#071a38;color:#b8d4ff'>🩻<br><br><b>Aucune radiographie enregistrée</b><br><span style='font-size:11px'>L’image et sa carte Grad-CAM apparaîtront après la première analyse.</span></div>", unsafe_allow_html=True)
#         st.markdown("</div>", unsafe_allow_html=True)

#     with right:
#         st.markdown("<div class='panel'><h4>Résultat de l’analyse IA</h4>", unsafe_allow_html=True)
#         if latest:
#             label = latest["ai_result"] or "Non disponible"
#             conf = (latest["probability"] or 0) * 100
#             color = "#ff617d" if label == "PNEUMONIA" else "#36e6ad"
#             title = "PNEUMONIE DÉTECTÉE" if label == "PNEUMONIA" else label
#             badge_class = "result-pneumonia" if label == "PNEUMONIA" else "result-normal"
#             st.markdown(f"<div class='{badge_class}'>{'🫁 ' if label == 'PNEUMONIA' else '✓ '}{title}</div>", unsafe_allow_html=True)
#             st.markdown(f"<div style='padding:11px 0 4px;color:#dcecff;font-size:11px'>Confiance indicative <b style='float:right;color:#43e6ad;font-size:17px'>{conf:.1f}%</b></div><div style='height:8px;background:#18365d;border-radius:10px;overflow:hidden'><div style='width:{conf:.1f}%;height:8px;background:linear-gradient(90deg,#00c98d,#a6ff5d)'></div></div>", unsafe_allow_html=True)
#             st.markdown(f"<p style='font-size:11px;margin-top:12px'>Statut : <b>{latest['status']}</b></p>", unsafe_allow_html=True)
#             st.caption("Résultat algorithmique à confirmer par un médecin.")
#         else:
#             st.markdown("<div style='padding:32px 6px;text-align:center;color:#b8d4ff'>En attente d’une radiographie pour afficher le résultat du modèle.</div>", unsafe_allow_html=True)
#         st.markdown("</div>", unsafe_allow_html=True)
#         if st.button("🩺 Soumettre au médecin", use_container_width=True):
#             st.session_state["quick_page"] = "Validation médicale"
#             st.rerun()

#     # ---------- CARTES DES TROIS ESPACES PROFESSIONNELS (style maquette) ----------
#     # Chaque carte = un st.container(key=...) stylé en CSS (voir bloc STYLE),
#     # avec titre + photo à gauche + liste à droite + bouton « Accéder » en bas à droite.
#     # Nécessite Streamlit >= 1.39.
#     st.markdown("<div style='height:10px'></div>", unsafe_allow_html=True)
#     role_columns = st.columns(3, gap="medium")
#     role_cards = [
#         {
#             "column": role_columns[0], "ckey": "rolecard_admin", "icon": "🛡️",
#             "title": "Espace Administrateur",
#             "image": ASSET_DIR / "admin_workspace.jpg",
#             "items": ["Gestion des utilisateurs (Adm, Médecin, Opérateur)",
#                       "Paramétrage du système et du modèle IA",
#                       "Suivi des activités (logs et audit)",
#                       "Statistiques globales et export des données"],
#             "allowed": is_admin(), "target": "Utilisateurs", "key": "role_admin",
#         },
#         {
#             "column": role_columns[1], "ckey": "rolecard_doctor", "icon": "🩺",
#             "title": "Espace Médecin (Radiologue)",
#             "image": ASSET_DIR / "doctor_workspace.jpg",
#             "items": ["Consulter les analyses IA",
#                       "Visualiser la carte Grad-CAM",
#                       "Valider / rejeter le diagnostic",
#                       "Ajouter un compte rendu médical",
#                       "Signer et générer le rapport PDF"],
#             "allowed": can_validate(), "target": "Validation médicale", "key": "role_doctor",
#         },
#         {
#             "column": role_columns[2], "ckey": "rolecard_operator", "icon": "👤",
#             "title": "Espace Opérateur",
#             "image": ASSET_DIR / "operator_workspace.jpg",
#             "items": ["Enregistrer les patients",
#                       "Importer les radiographies",
#                       "Lancer l'analyse IA",
#                       "Suivre l'état des examens",
#                       "Imprimer les rapports"],
#             "allowed": ROLE == "Opérateur", "target": "Analyse patient", "key": "role_operator",
#         },
#     ]

#     for card in role_cards:
#         with card["column"]:
#             with st.container(key=card["ckey"]):
#                 uri = img_to_data_uri(card["image"])
#                 image_html = f"<div class='rc-img'><img src='{uri}' alt=''></div>" if uri else ""
#                 items_html = "".join(f"<div class='rc-item'><b>✓</b><span>{it}</span></div>" for it in card["items"])
#                 st.markdown(
#                     f"<div class='rc-title'><span class='rc-ico'>{card['icon']}</span>{card['title']}</div>"
#                     f"<div class='rc-body'>{image_html}<div class='rc-list'>{items_html}</div></div>",
#                     unsafe_allow_html=True,
#                 )
#                 _, btn_col = st.columns([1.3, 1])
#                 with btn_col:
#                     if card["allowed"]:
#                         if st.button("Accéder  →", key=card["key"], use_container_width=True, type="primary"):
#                             st.session_state["quick_page"] = card["target"]
#                             st.rerun()
#                     else:
#                         st.button("Réservé", key=card["key"] + "_disabled",
#                                   use_container_width=True, disabled=True)

#     st.markdown("<div style='text-align:center;color:#91b5e7;font-size:10px;padding:6px'>PULMOVISION AI · VGG16 (Transfer Learning) · Grad-CAM explicatif · Validation médicale obligatoire</div>", unsafe_allow_html=True)

# elif page == "Analyse patient":
#     st.markdown("""
#     <div class="hero">
#       <div style="font-size:11px;font-weight:900;letter-spacing:2px;color:#65dfff">
#         ADVANCED LUNG IMAGING · EXPLAINABLE AI
#       </div>
#       <h1>Centre d’analyse thoracique</h1>
#       <p>Segmentation anatomique U-Net · Classification VGG16 · Visualisation Grad-CAM · Validation médicale</p>
#     </div>
#     """, unsafe_allow_html=True)

#     vgg_path = find_model()
#     unet_path = find_lung_model()
#     model_col1, model_col2, model_col3 = st.columns(3)
#     with model_col1:
#         st.metric("Classificateur VGG16", "Disponible" if vgg_path else "Introuvable")
#         st.caption(vgg_path.name if vgg_path else "RadiologyAI_VGG16.keras requis")
#     with model_col2:
#         st.metric("Segmentation U-Net", "Disponible" if unet_path else "Introuvable")
#         st.caption(unet_path.name if unet_path else "PULMOVISION_UNET_VGG16.keras requis")
#     with model_col3:
#         st.metric("Workflow", "IA + médecin")
#         st.caption("Validation médicale obligatoire")

#     st.markdown("### 01 · Informations de l’examen")
#     with st.form("new_exam_form", clear_on_submit=False):
#         c1, c2, c3 = st.columns([1.2, 0.8, 1])
#         with c1:
#             patient_code = st.text_input("Code patient *", placeholder="Ex. PAT-2026-001")
#         with c2:
#             age = st.number_input("Âge", min_value=0, max_value=120, value=30)
#         with c3:
#             sex = st.selectbox("Sexe", ["Non renseigné", "Femme", "Homme"])
#         uploaded = st.file_uploader(
#             "Importer une radiographie thoracique",
#             type=["png", "jpg", "jpeg"],
#             help="Formats acceptés : PNG, JPG et JPEG."
#         )
#         submit = st.form_submit_button(
#             "LANCER L’ANALYSE MULTI-MODÈLES",
#             type="primary",
#             use_container_width=True
#         )

#     if submit:
#         if not patient_code.strip() or uploaded is None:
#             st.error("Veuillez renseigner le code patient et importer une radiographie.")
#         elif vgg_path is None:
#             st.error("Modèle de classification introuvable. Ajoutez RadiologyAI_VGG16.keras à la racine du projet.")
#         else:
#             try:
#                 pil = Image.open(uploaded).convert("RGB")
#                 with st.spinner("Exécution de VGG16 et U-Net, génération de Grad-CAM..."):
#                     label, confidence, error = predict_xray(pil)
#                 if error:
#                     st.error(error)
#                 else:
#                     buffer = io.BytesIO()
#                     pil.save(buffer, format="JPEG", quality=94)
#                     create_exam(
#                         patient_code.strip(), int(age), sex, uploaded.name,
#                         buffer.getvalue(), label, confidence
#                     )
#                     st.session_state["last_exam_result"] = (label, confidence, pil)
#                     st.session_state.pop("unet_diagnostics", None)
#                     st.success("Analyse terminée. L’examen attend une validation médicale.")
#             except Exception as exc:
#                 st.error(f"Impossible de traiter cette image : {exc}")

#     if "last_exam_result" in st.session_state:
#         label, confidence, pil = st.session_state["last_exam_result"]
#         st.markdown("---")
#         st.markdown("### 02 · Laboratoire de visualisation multimodale")
#         st.caption(
#             "Quatre vues de la même radiographie : image source, masque U-Net "
#             "(si exploitable), superposition anatomique et carte Grad-CAM VGG16 "
#             "(calculée indépendamment de la segmentation)."
#         )

#         original_224 = ImageOps.fit(
#             pil.convert("RGB"), (224, 224), method=Image.Resampling.LANCZOS
#         )
#         mask_image = None
#         segmentation_overlay = None
#         segmentation_status = "Indisponible"
#         gradcam_overlay = None
#         cam_error = None

#         # Le prétraitement doit reproduire celui du notebook d'entraînement.
#         # Pour un encodeur VGG16, preprocess_input est une hypothèse de départ,
#         # mais elle doit être confirmée avant toute utilisation clinique.
#         # Prétraitement verrouillé sur le pipeline réellement utilisé dans le notebook.
#         # U-Net : RGB 256x256, resize direct, float32 / 255.0.
#         unet_preprocess_mode = "zero_one"
#         st.info(
#             "Prétraitement U-Net appliqué : RGB 256 × 256, redimensionnement direct, "
#             "normalisation [0,1] par division par 255 — conforme au notebook d'entraînement."
#         )

#         # Le modèle est interrogé avec le prétraitement sélectionné ; aucun masque
#         # artificiel n'est affiché si les probabilités ne permettent pas une segmentation.
#         try:
#             unet_path = find_lung_model()
#             if unet_path is not None:
#                 unet_model = load_lung_unet(str(unet_path))
#                 mask, unet_diagnostics = predict_lung_mask(
#                     pil,
#                     unet_model,
#                     output_size=(224, 224),
#                     threshold=0.5,
#                     return_details=True,
#                     preprocess_mode=unet_preprocess_mode,
#                 )
#                 st.session_state["unet_diagnostics"] = unet_diagnostics
#                 mask_image = Image.fromarray((mask * 255).astype(np.uint8), mode="L")
#                 base = np.asarray(original_224, dtype=np.float32)
#                 alpha = (mask[..., None] * 0.38).astype(np.float32)
#                 cyan = np.zeros_like(base)
#                 cyan[..., 1] = 220
#                 cyan[..., 2] = 255
#                 segmentation_overlay = Image.fromarray(
#                     np.clip(base * (1.0 - alpha) + cyan * alpha, 0, 255).astype(np.uint8)
#                 )
#                 segmentation_status = "U-Net chargé"
#         except Exception as exc:
#             st.warning(f"Segmentation U-Net indisponible : {exc}")
#             st.session_state["unet_diagnostics"] = {"error": str(exc)}

#         diagnostics = st.session_state.get("unet_diagnostics", {})
#         if diagnostics:
#             with st.expander("Diagnostic technique U-Net"):
#                 if "error" in diagnostics:
#                     st.error(diagnostics["error"])
#                 else:
#                     st.json(diagnostics)

#         # Grad-CAM explique les activations de VGG16 ; ce n'est pas un masque de lésion.
#         try:
#             target_class = "PNEUMONIA" if label == "PNEUMONIA" else "NORMAL"
#             _, gradcam_overlay, _, cam_segmentation_status = create_lung_gradcam(
#                 pil, target_class, style="precis",
#                 unet_preprocess_mode=unet_preprocess_mode
#             )
#             if cam_segmentation_status == "U-Net":
#                 segmentation_status = "U-Net chargé"
#             elif segmentation_status == "Indisponible":
#                 segmentation_status = "U-Net indisponible (Grad-CAM indépendant)"
#         except Exception as exc:
#             cam_error = str(exc)

#         v1, v2 = st.columns(2, gap="large")
#         with v1:
#             with st.container(border=True):
#                 st.markdown("**A · Radiographie originale**")
#                 display_pulmo_image(original_224)
#                 st.caption("Image source adaptée au format du classificateur.")
#         with v2:
#             with st.container(border=True):
#                 st.markdown("**B · Masque de segmentation U-Net**")
#                 if mask_image is not None:
#                     display_pulmo_image(mask_image)
#                     st.caption("Blanc : pixels inclus dans le masque prédit ; noir : arrière-plan.")
#                 else:
#                     st.warning("Masque indisponible. Vérifiez le modèle U-Net et son format d’entrée.")

#         v3, v4 = st.columns(2, gap="large")
#         with v3:
#             with st.container(border=True):
#                 st.markdown("**C · Segmentation superposée**")
#                 if segmentation_overlay is not None:
#                     display_pulmo_image(segmentation_overlay)
#                     st.caption("Superposition cyan du masque U-Net sur la radiographie.")
#                 else:
#                     st.info("Disponible après chargement correct du modèle U-Net.")
#         with v4:
#             with st.container(border=True):
#                 st.markdown("**D · Grad-CAM – Explication VGG16**")
#                 if gradcam_overlay is not None:
#                     display_pulmo_image(gradcam_overlay)
#                     st.caption(
#                         "Les activations colorées indiquent les régions ayant contribué "
#                         "à la classe ciblée ; elles ne constituent pas des lésions confirmées."
#                     )
#                 else:
#                     st.warning(f"Grad-CAM indisponible : {cam_error or 'Erreur inconnue'}")

#         st.markdown("### 03 · Résultat algorithmique")
#         r1, r2, r3 = st.columns(3)
#         with r1:
#             st.metric("Classe prédite par VGG16", "PNEUMONIE" if label == "PNEUMONIA" else "NORMAL")
#         with r2:
#             st.metric("Confiance indicative", f"{confidence * 100:.1f}%")
#         with r3:
#             st.metric("Segmentation", "U-Net exploitable" if mask_image is not None else "Indisponible")

#         export_cols = st.columns(3)
#         with export_cols[0]:
#             b = io.BytesIO()
#             original_224.save(b, format="PNG")
#             st.download_button(
#                 "Télécharger l’original", data=b.getvalue(),
#                 file_name="radiographie_originale.png", mime="image/png",
#                 use_container_width=True
#             )
#         with export_cols[1]:
#             if mask_image is not None:
#                 b = io.BytesIO()
#                 mask_image.save(b, format="PNG")
#                 st.download_button(
#                     "Télécharger le masque U-Net", data=b.getvalue(),
#                     file_name="masque_segmentation_unet.png", mime="image/png",
#                     use_container_width=True
#                 )
#         with export_cols[2]:
#             if gradcam_overlay is not None:
#                 b = io.BytesIO()
#                 gradcam_overlay.save(b, format="PNG")
#                 st.download_button(
#                     "Télécharger Grad-CAM", data=b.getvalue(),
#                     file_name="visualisation_gradcam.png", mime="image/png",
#                     use_container_width=True
#                 )

#         st.warning(
#             "AIDE À LA DÉCISION UNIQUEMENT — la prédiction VGG16 et la carte Grad-CAM "
#             "ne constituent pas un diagnostic médical. U-Net segmente les régions pulmonaires "
#             "et ne détecte pas à lui seul une pneumonie. Une interprétation et une validation "
#             "par un médecin radiologue sont indispensables."
#         )

# elif page == "Validation médicale":
#     if not can_validate():
#         st.error("Accès réservé au rôle Radiologue / Médecin.")
#         st.stop()
#     st.title("🛡️ Validation médicale")
#     st.caption("Le médecin examine le résultat IA et consigne sa décision.")
#     rows = get_exams("WHERE status='À valider'")
#     if not rows:
#         st.success("Aucune analyse en attente.")
#     for r in rows:
#         with st.expander(f"RA-{r['id']:04d} · {r['patient_code']} · {r['ai_result']} · {r['created_at'][:16]}"):
#             col1, col2 = st.columns([1.5,1], gap="large")
#             with col1:
#                 im = image_from_blob(r["image_blob"])
#                 if im:
#                     try:
#                         target_class = "PNEUMONIA" if r["ai_result"] == "PNEUMONIA" else "NORMAL"
#                         original_cam, overlay_cam, cam_probability, segmentation_status = create_lung_gradcam(
#                             im, target_class, style="maquette"
#                         )
#                         render_gradcam_pair(original_cam, overlay_cam)
#                         st.caption(
#                             "Grad-CAM met en évidence les régions ayant contribué à la prédiction ; "
#                             "ce n'est ni une segmentation anatomique garantie ni une lésion confirmée."
#                             + ("" if segmentation_status == "U-Net" else
#                                f" {segmentation_status}.")
#                         )
#                     except Exception as cam_error:
#                         st.image(im, caption="Radiographie originale", use_container_width=True)
#                         st.warning(f"Grad-CAM indisponible : {cam_error}")
#             with col2:
#                 st.write(f"**Résultat IA :** {r['ai_result']}")
#                 st.write(f"**Confiance IA :** {(r['probability'] or 0)*100:.1f}%")
#                 corrected = st.selectbox("Conclusion médicale", ["NORMAL","PNEUMONIA","Indéterminé"], key=f"corr_{r['id']}")
#                 comment = st.text_area("Commentaire du médecin", key=f"comment_{r['id']}")
#                 action = st.radio("Décision", ["Valider","À revoir","Rejeter"], horizontal=True, key=f"action_{r['id']}")
#                 if st.button("Enregistrer la décision", key=f"save_{r['id']}", type="primary"):
#                     status = {"Valider":"Validé","À revoir":"À revoir","Rejeter":"Rejeté"}[action]
#                     with db() as con:
#                         con.execute("""UPDATE exams SET status=?,doctor_comment=?,corrected_result=?,
#                             validated_by=?,validated_at=? WHERE id=?""",
#                             (status, comment, corrected, USER["id"], datetime.now().isoformat(timespec="seconds"), r["id"]))
#                     audit("Validation médicale", f"RA-{r['id']} : {status} / {corrected}")
#                     st.success("Décision médicale enregistrée.")
#                     st.rerun()

# elif page == "Galerie":
#     st.title("🖼️ Galerie des radiographies")
#     if ROLE == "Opérateur":
#         rows = get_exams("WHERE created_by=?", (USER["id"],))
#     elif ROLE == "Radiologue / Médecin":
#         rows = get_exams()
#     else:
#         rows = []
#     if not rows:
#         st.info("Aucune image enregistrée.")
#     else:
#         search = st.text_input("Rechercher par code patient")
#         filtered = [r for r in rows if search.lower() in r["patient_code"].lower()]
#         for r in filtered:
#             with st.expander(f"{r['patient_code']} · {r['ai_result']} · {r['status']}"):
#                 im = image_from_blob(r["image_blob"])
#                 if im: st.image(im, width=480)
#                 st.write(f"Statut : {r['status']} | Créé le : {r['created_at'][:16]}")

# elif page == "Performance":
#     st.title("📊 Performance de la plateforme")
#     rows = get_exams("WHERE created_by=?", (USER["id"],)) if ROLE == "Opérateur" else get_exams()
#     if rows:
#         df = pd.DataFrame([dict(r) for r in rows])
#         c1, c2 = st.columns(2)
#         with c1:
#             st.subheader("Répartition des résultats IA")
#             st.bar_chart(df["ai_result"].fillna("Inconnu").value_counts())
#         with c2:
#             st.subheader("Statut des examens")
#             st.bar_chart(df["status"].value_counts())
#         st.metric("Nombre total d'examens", len(df))
#         st.caption("Ces statistiques décrivent l'activité enregistrée, pas la performance clinique du modèle.")
#     else:
#         st.info("Les graphiques apparaîtront après les premières analyses.")

# elif page == "Dossiers & rapports":
#     if not (can_medical_records() or is_admin()):
#         st.error("Accès réservé aux médecins habilités et administrateurs.")
#         st.stop()
#     st.title("📁 Dossiers médicaux & rapports")
#     rows = get_exams()
#     if rows:
#         df = exam_dataframe(rows)
#         st.dataframe(df, use_container_width=True, hide_index=True)
#         selected = st.selectbox("Choisir un examen", [r["id"] for r in rows],
#                                 format_func=lambda x: f"RA-{x:04d} · {next(r['patient_code'] for r in rows if r['id']==x)}")
#         r = next(r for r in rows if r["id"] == selected)
#         st.markdown("#### Détail du dossier")
#         col1, col2 = st.columns(2)
#         with col1:
#             im = image_from_blob(r["image_blob"])
#             if im: st.image(im, use_container_width=True)
#         with col2:
#             st.write(f"**Patient :** {r['patient_code']}")
#             st.write(f"**Résultat IA :** {r['ai_result']}")
#             st.write(f"**Conclusion médicale :** {r['corrected_result'] or 'Non renseignée'}")
#             st.write(f"**Statut :** {r['status']}")
#             st.write(f"**Commentaire :** {r['doctor_comment'] or 'Aucun'}")
#             if r["status"] == "Validé":
#                 try:
#                     pdf_bytes = build_medical_pdf(r)
#                     st.download_button(
#                         "📄 Télécharger le rapport médical PDF",
#                         data=pdf_bytes,
#                         file_name=f"PULMOVISION AI_Rapport_RA_{r['id']:04d}.pdf",
#                         mime="application/pdf",
#                         type="primary",
#                     )
#                 except Exception as pdf_error:
#                     st.error(f"Impossible de générer le PDF : {pdf_error}")
#             else:
#                 st.info("Le rapport PDF sera disponible après validation par le médecin.")
#     else:
#         st.info("Aucun dossier disponible.")

# elif page == "Historique médical":
#     if not (can_medical_records() or is_admin()):
#         st.error("Accès réservé aux médecins habilités et administrateurs.")
#         st.stop()
#     st.title("🕘 Historique médical")
#     rows = get_exams()
#     if rows:
#         st.dataframe(exam_dataframe(rows), use_container_width=True, hide_index=True)
#     else:
#         st.info("Aucun historique disponible.")

# elif page == "Utilisateurs":
#     if not is_admin():
#         st.error("Accès réservé à l'administrateur.")
#         st.stop()
#     st.title("👥 Gestion des utilisateurs")
#     st.subheader("Créer un compte")
#     with st.form("create_user"):
#         c1,c2 = st.columns(2)
#         with c1:
#             new_username = st.text_input("Identifiant")
#             full_name = st.text_input("Nom complet")
#         with c2:
#             new_role = st.selectbox("Rôle", ROLES)
#             new_password = st.text_input("Mot de passe temporaire", type="password")
#         create = st.form_submit_button("Créer l'utilisateur", type="primary")
#     if create:
#         if not new_username.strip() or not full_name.strip() or len(new_password) < 10:
#             st.error("Renseignez tous les champs. Le mot de passe doit contenir au moins 10 caractères.")
#         else:
#             try:
#                 with db() as con:
#                     con.execute("INSERT INTO users(username,full_name,role,password_hash,active,created_at) VALUES(?,?,?,?,1,?)",
#                         (new_username.strip(),full_name.strip(),new_role,hash_password(new_password),datetime.now().isoformat(timespec="seconds")))
#                 audit("Création utilisateur", f"{new_username} / {new_role}")
#                 st.success("Compte créé.")
#                 st.rerun()
#             except sqlite3.IntegrityError:
#                 st.error("Cet identifiant existe déjà.")
#     st.subheader("Comptes existants")
#     users = all_users()
#     st.dataframe(users, use_container_width=True, hide_index=True)
#     st.caption("Pour désactiver ou réactiver un compte, sélectionnez son identifiant ci-dessous.")
#     if not users.empty:
#         uid = st.selectbox("Utilisateur", users["id"].tolist())
#         selected_user = users[users["id"] == uid].iloc[0]
#         new_active = st.toggle("Compte actif", value=bool(selected_user["active"]), key=f"active_{uid}")
#         if st.button("Enregistrer le statut"):
#             with db() as con:
#                 con.execute("UPDATE users SET active=? WHERE id=?", (int(new_active), int(uid)))
#             audit("Modification utilisateur", f"ID {uid} actif={new_active}")
#             st.success("Statut mis à jour.")
#             st.rerun()

# elif page == "Journal d'audit":
#     if not is_admin():
#         st.error("Accès réservé à l'administrateur.")
#         st.stop()
#     st.title("🧾 Journal d'audit")
#     with db() as con:
#         logs = pd.read_sql_query("SELECT username,action,details,created_at FROM audit ORDER BY id DESC LIMIT 500", con)
#     st.dataframe(logs, use_container_width=True, hide_index=True)

# elif page == "Paramètres":
#     if not is_admin():
#         st.error("Accès réservé à l'administrateur.")
#         st.stop()
#     st.title("⚙️ Paramètres de la plateforme")
#     st.write("**Base de données :** SQLite locale")
#     model_path = find_model()
#     st.write(f"**Classificateur VGG16 :** {model_path.name if model_path else 'Non installé'}")
#     lung_path = find_lung_model()
#     st.write(f"**Segmentation U-Net :** {lung_path.name if lung_path else 'Non installé'}")
#     st.write("**Classification :** le modèle chargé détermine les dimensions et la sortie réelles.")
#     if lung_path:
#         try:
#             unet_for_info = load_lung_unet(str(lung_path))
#             st.write(f"**Entrée U-Net réelle :** {unet_for_info.input_shape}")
#             st.write(f"**Sortie U-Net réelle :** {unet_for_info.output_shape}")
#             expected_in = (None, 256, 256, 3)
#             expected_out = (None, 256, 256, 1)
#             if tuple(unet_for_info.input_shape) != expected_in:
#                 st.error(
#                     f"Attention : entrée U-Net différente du notebook : "
#                     f"{unet_for_info.input_shape} (attendu {expected_in})."
#                 )
#             if tuple(unet_for_info.output_shape) != expected_out:
#                 st.error(
#                     f"Attention : sortie U-Net différente du notebook : "
#                     f"{unet_for_info.output_shape} (attendu {expected_out})."
#                 )
#         except Exception as model_info_error:
#             st.error(f"Impossible d'inspecter le modèle U-Net : {model_info_error}")
#     st.warning(
#         "Le prétraitement U-Net doit être identique à celui du notebook d'entraînement. "
#         "Le choix VGG16 preprocess_input n'est pas une validation du modèle."
#     )
#     st.warning("Avant déploiement hospitalier, remplacez SQLite local par une base sécurisée, activez HTTPS/MFA et configurez les sauvegardes.")

# # --------------------------- FOOTER ---------------------------
# st.divider()
# st.caption("PULMOVISION AI · Aide à la décision radiologique · Une sortie IA ne remplace jamais l'interprétation et la validation d'un professionnel de santé.")
# DERNIER ESSAI
from __future__ import annotations

import os
import base64
import io
import sqlite3
import hashlib
import secrets
import hmac
import json
from datetime import datetime
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image, ImageEnhance, ImageOps, ImageFilter

# --------------------------- CONFIGURATION ---------------------------
APP_DIR = Path(__file__).parent
ASSET_DIR = APP_DIR / "assets"
DB_PATH = APP_DIR / "pulmovision_ai.db"
MODEL_CANDIDATES = [
    APP_DIR / "RadiologyAI_VGG16.keras",
    APP_DIR / "artifacts" / "RadiologyAI_VGG16.keras",
    APP_DIR / "modele_vgg16.keras",
    APP_DIR / "artifacts" / "model.keras",
    APP_DIR / "artifacts" / "modele_vgg16.keras",
]
LUNG_MODEL_CANDIDATES = [
    APP_DIR / "PULMOVISION_UNET_VGG16.keras",
    APP_DIR / "artifacts" / "PULMOVISION_UNET_VGG16.keras",
    APP_DIR / "artifacts" / "lung_unet_vgg16.keras",
    APP_DIR / "lung_unet_vgg16.keras",
    APP_DIR / "artifacts" / "lung_unet.keras",
    APP_DIR / "lung_unet.keras",
]
PROFILE_PATH = ASSET_DIR / "profil_medecin.png"
HERO_PATH = ASSET_DIR / "hero_poumon.jpg"

st.set_page_config(
    page_title="PULMOVISION AI | Intelligent Chest Imaging",
    page_icon="🫁",
    layout="wide",
    initial_sidebar_state="expanded",
)

ROLES = ["Administrateur", "Radiologue / Médecin", "Opérateur"]
STATUSES = ["À valider", "Validé", "À revoir", "Rejeté"]

# --------------------------- STYLE ---------------------------
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700;800&display=swap');
:root{--bg:#06142f;--panel:#0b2148;--line:#174b91;--cyan:#16c8ff;--blue:#176bff;--violet:#743cff;--green:#00d99a}
html,body,[class*="css"]{font-family:'DM Sans',sans-serif}
.stApp{background:radial-gradient(ellipse at 72% 0%,#102c66 0%,#071a3a 43%,#040d20 100%);color:#f3f7ff}
[data-testid="stHeader"],[data-testid="stToolbar"]{background:rgba(4,13,32,.98)!important;color:white!important}
[data-testid="stHeader"]{height:2.7rem!important;z-index:999}
[data-testid="stAppViewBlockContainer"],section.main>div.block-container,.block-container{padding-top:3.65rem!important;padding-bottom:1.4rem!important;max-width:1900px}
h1,h2,h3,h4{color:#f4f8ff!important;letter-spacing:-.35px}
p,label,[data-testid="stCaptionContainer"]{color:#d4e2fb}
[data-testid="stSidebar"]{background:linear-gradient(180deg,#06132c 0%,#081e43 100%);border-right:1px solid #14539a}
[data-testid="stSidebar"] *{color:#edf5ff!important}
[data-testid="stSidebar"] .stButton button{background:linear-gradient(110deg,#172f67,#0b2857);color:white;border:1px solid rgba(90,160,255,.3);border-radius:12px;font-weight:700;min-height:42px}
[data-testid="stSidebar"] .stButton button:hover{background:linear-gradient(110deg,#713cff,#087cff);border-color:#5caeff}
.hero{border-radius:18px;padding:20px 24px;color:white;background:linear-gradient(110deg,rgba(9,36,82,.98),rgba(16,65,130,.78),rgba(15,35,84,.96));border:1px solid #1878d8;box-shadow:0 0 24px rgba(0,144,255,.18),inset 0 0 30px rgba(39,112,255,.08);margin:2px 0 12px}
.hero h1{font-size:clamp(24px,2.7vw,36px);line-height:1.12;margin:8px 0;color:white!important}
.hero p{font-size:14px;color:#c9ddff;margin-bottom:0}
.kpi{background:linear-gradient(145deg,#102c5a,#091b3b);border:1px solid #1c5eaa;border-radius:15px;padding:12px 14px;box-shadow:0 7px 22px rgba(0,0,0,.2);min-height:96px}
.kpi-label{font-size:12px;color:#a9c8f5;font-weight:700}.kpi-value{font-size:27px;color:white;font-weight:800;margin-top:4px}.kpi-note{font-size:11px;color:#39e6b0}
.panel,.role-card{background:linear-gradient(145deg,#0d2854,#081a39);border:1px solid #1b579d;border-radius:16px;padding:14px;box-shadow:0 7px 22px rgba(0,0,0,.2)}
.role-card{height:100%;min-height:165px}
@media (max-width: 900px){
  [data-testid="stHorizontalBlock"]{gap:12px!important}
}
@media (max-width: 680px){
  .hero{padding:16px}
  .hero h1{font-size:24px}
}.role-card h4{margin-top:0;color:white!important}
div.stButton>button[kind="primary"],.stDownloadButton button{background:linear-gradient(100deg,#6535ff,#087dff);border:1px solid #4c9eff;border-radius:12px;color:white;font-weight:800}
.stButton button,.stDownloadButton button{border-radius:11px}
.stTextInput input,.stNumberInput input,.stTextArea textarea,[data-baseweb="select"]>div{background:#071a38!important;color:#f4f8ff!important;border:1px solid #28558d!important;border-radius:10px!important}
[data-testid="stFileUploader"] section{background:#071a38;border:1px dashed #3985d5;border-radius:13px}
[data-testid="stMetric"]{background:linear-gradient(145deg,#102b56,#091b39);border:1px solid #1b579d;padding:12px;border-radius:14px}
[data-testid="stMetric"] *{color:white!important}
[data-testid="stExpander"]{background:#0a2045;border:1px solid #1b579d;border-radius:12px}
.gradcam-frame{background:#06142f;border:1px solid #2787ff;border-radius:13px;padding:8px;box-shadow:0 0 16px rgba(0,110,255,.22)}
.gradcam-label{font-size:11px;font-weight:800;letter-spacing:.6px;text-align:center;color:#c8dcff;padding:3px 0 7px}

/* ---------- Paire Radiographie / Grad-CAM (style identique à la maquette) ---------- */
.cam-pair{display:grid;grid-template-columns:1fr 1fr;gap:12px;width:100%}
.cam-card{position:relative;background:#06142f;border:1.5px solid #2f7dff;border-radius:14px;
  padding:36px 8px 8px;box-shadow:0 0 18px rgba(0,120,255,.30),inset 0 0 14px rgba(20,80,200,.15)}
.cam-card img{width:100%;height:auto;display:block;border-radius:9px;object-fit:contain;background:#020916}
@media(max-width:620px){.cam-pair{grid-template-columns:1fr}.cam-card{padding-top:36px}}
.cam-pill{position:absolute;top:8px;left:50%;transform:translateX(-50%);white-space:nowrap;
  font-size:11px;font-weight:800;color:#fff;padding:4px 16px;border-radius:9px;letter-spacing:.2px;z-index:3}
.cam-pill.orig{background:linear-gradient(100deg,#1c5fd1,#2a8cff);border:1px solid #6db3ff}
.cam-pill.heat{background:linear-gradient(100deg,#5a2fd8,#8a4dff);border:1px solid #b99aff}
.cam-side{position:absolute;top:44px;left:16px;color:#fff;font-weight:800;font-size:13px;
  text-shadow:0 0 6px #000;z-index:2}
.cam-expand{position:absolute;right:16px;bottom:16px;width:24px;height:24px;border-radius:7px;
  background:rgba(8,28,64,.85);border:1px solid #4aa0ff;color:#fff;font-size:13px;
  display:flex;align-items:center;justify-content:center;z-index:2}
.cam-legend{display:flex;gap:14px;flex-wrap:wrap;font-size:12px;margin-top:10px}

.top-user-area{display:flex;flex-direction:column;align-items:flex-end;gap:6px}
.top-status{display:flex;align-items:center;gap:7px;color:#37e6ad;font-size:10px;font-weight:900;letter-spacing:.5px}
.status-light{width:8px;height:8px;border-radius:50%;background:#18e89b;box-shadow:0 0 10px #18e89b}
.top-user-line{display:flex;align-items:center;gap:10px}
.alarm-wrap{position:relative;width:34px;height:34px;border:1px solid #2676c9;border-radius:50%;display:flex;align-items:center;justify-content:center;background:linear-gradient(145deg,#102e60,#071a38);box-shadow:0 0 12px #087cff44}
.alarm-icon{font-size:21px;color:#eaf5ff;line-height:1}
.alarm-dot{position:absolute;right:-3px;top:-4px;width:15px;height:15px;border-radius:50%;background:#ff365d;color:white;font-size:10px;font-weight:900;display:flex;align-items:center;justify-content:center;border:1px solid #071a38}
.top-avatar{width:43px;height:43px;object-fit:cover;border-radius:50%;border:2px solid #25baff;box-shadow:0 0 13px #078bff88;display:block}
.top-avatar-fallback{width:43px;height:43px;border-radius:50%;display:flex;align-items:center;justify-content:center;background:#173c70;border:2px solid #25baff;font-size:22px}
.top-user-name{display:flex;flex-direction:column;gap:3px;color:#f4f8ff;font-size:11px;white-space:nowrap}
.top-user-name span{color:#39e6ad;font-size:10px}
.result-pneumonia{background:linear-gradient(100deg,#510b1b,#a80f2d);border:1px solid #ff4668;color:#fff;border-radius:12px;padding:13px 9px;text-align:center;font-weight:900;font-size:16px;box-shadow:0 0 18px #ff244744;transition:all .2s ease}
.result-pneumonia:hover{background:linear-gradient(100deg,#861027,#e21b42);box-shadow:0 0 25px #ff244799;transform:translateY(-2px)}
.result-normal{background:linear-gradient(100deg,#064333,#087d58);border:1px solid #25e6a2;color:#fff;border-radius:12px;padding:13px 9px;text-align:center;font-weight:900;font-size:16px;box-shadow:0 0 18px #00d99a33;transition:all .2s ease}
.result-normal:hover{background:linear-gradient(100deg,#087c56,#0ab77c);box-shadow:0 0 25px #00d99a88;transform:translateY(-2px)}

/* ---------- Cartes des espaces professionnels (style maquette) ---------- */
[class*="st-key-rolecard_"]{border-radius:18px;padding:14px 16px 12px!important;gap:.35rem!important}
.rc-title{display:flex;align-items:center;gap:10px;font-size:18px;font-weight:800;color:#fff;margin-bottom:10px}
.rc-ico{width:34px;height:34px;border-radius:10px;display:flex;align-items:center;justify-content:center;
  font-size:20px;background:rgba(255,255,255,.10);border:1px solid rgba(255,255,255,.28)}
.rc-body{display:flex;gap:14px;align-items:stretch;flex-wrap:wrap}
.rc-img{flex:0 0 42%;max-width:42%;min-width:150px;border-radius:12px;overflow:hidden;
  border:1px solid rgba(255,255,255,.22);box-shadow:0 4px 16px rgba(0,0,0,.35)}
.rc-img img{width:100%;height:100%;min-height:150px;object-fit:cover;display:block}
.rc-list{flex:1 1 150px;display:flex;flex-direction:column;justify-content:center;gap:7px}
.rc-item{display:flex;gap:8px;align-items:flex-start;color:#eaf3ff;font-size:12.5px;line-height:1.3}
.rc-item b{color:#38e7ad;font-weight:900}
.st-key-rolecard_admin{background:linear-gradient(135deg,#3a1a8f,#1a1654 60%,#0d1e4a);border:1px solid #8b4dff;box-shadow:0 0 22px #8b4dff44}
.st-key-rolecard_doctor{background:linear-gradient(135deg,#0b6b57,#0a3b45 60%,#0b2048);border:1px solid #00d99a;box-shadow:0 0 22px #00d99a44}
.st-key-rolecard_operator{background:linear-gradient(135deg,#0d4aa8,#0b2f6b 60%,#0b2048);border:1px solid #168dff;box-shadow:0 0 22px #168dff44}
[class*="st-key-rolecard_"] button{border-radius:11px;font-weight:800;min-height:38px;color:#fff}
.st-key-rolecard_admin button[kind="primary"]{background:linear-gradient(100deg,#7a43ff,#5a2fd8);border:1px solid #b99aff}
.st-key-rolecard_doctor button[kind="primary"]{background:linear-gradient(100deg,#18c97e,#0a9f66);border:1px solid #6ff0b8}
.st-key-rolecard_operator button[kind="primary"]{background:linear-gradient(100deg,#1c8cff,#1165d6);border:1px solid #7cc0ff}
[class*="st-key-rolecard_"] button:disabled{opacity:.55;background:rgba(255,255,255,.07)!important;border:1px solid rgba(255,255,255,.18)!important}

hr{border-color:#1b477e}footer{visibility:hidden}
</style>
""", unsafe_allow_html=True)

# --------------------------- DATABASE ---------------------------
def db():
    # timeout + busy_timeout réduisent les erreurs "database is locked".
    con = sqlite3.connect(DB_PATH, timeout=30, check_same_thread=False)
    con.row_factory = sqlite3.Row
    con.execute("PRAGMA busy_timeout = 30000")
    con.execute("PRAGMA foreign_keys = ON")
    return con

def hash_password(password: str, salt: Optional[bytes] = None) -> str:
    salt = salt or secrets.token_bytes(16)
    digest = hashlib.pbkdf2_hmac("sha256", password.encode(), salt, 240_000)
    return salt.hex() + ":" + digest.hex()

def verify_password(password: str, stored: str) -> bool:
    try:
        salt_hex, digest_hex = stored.split(":")
        candidate = hash_password(password, bytes.fromhex(salt_hex)).split(":")[1]
        return hmac.compare_digest(candidate, digest_hex)
    except Exception:
        return False

def init_db():
    """Crée les tables et ajoute les comptes initiaux sans doublons.

    INSERT OR IGNORE respecte la contrainte UNIQUE sur users.username.
    La fonction peut donc être rappelée à chaque redémarrage Streamlit.
    """
    with db() as con:
        con.execute("PRAGMA journal_mode = WAL")

        con.execute("""CREATE TABLE IF NOT EXISTS users(
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            username TEXT NOT NULL UNIQUE,
            full_name TEXT NOT NULL,
            role TEXT NOT NULL,
            password_hash TEXT NOT NULL,
            active INTEGER NOT NULL DEFAULT 1,
            created_at TEXT NOT NULL
        )""")

        con.execute("""CREATE TABLE IF NOT EXISTS exams(
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            patient_code TEXT NOT NULL,
            patient_age INTEGER,
            patient_sex TEXT,
            image_name TEXT,
            image_blob BLOB,
            ai_result TEXT,
            probability REAL,
            status TEXT NOT NULL,
            doctor_comment TEXT,
            corrected_result TEXT,
            created_by INTEGER NOT NULL,
            validated_by INTEGER,
            created_at TEXT NOT NULL,
            validated_at TEXT
        )""")

        con.execute("""CREATE TABLE IF NOT EXISTS audit(
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            username TEXT,
            action TEXT NOT NULL,
            details TEXT,
            created_at TEXT NOT NULL
        )""")

        seed_users = [
            ("admin", "Administrateur PULMOVISION AI", "Administrateur", "Admin@2026"),
            ("medecin", "Dr. Radiologue Démonstration", "Radiologue / Médecin", "Medecin@2026"),
            ("operateur", "Opérateur Démonstration", "Opérateur", "Operateur@2026"),
        ]

        now = datetime.now().isoformat(timespec="seconds")
        for username, fullname, role, password in seed_users:
            con.execute(
                """INSERT OR IGNORE INTO users
                   (username, full_name, role, password_hash, active, created_at)
                   VALUES (?, ?, ?, ?, 1, ?)""",
                (username, fullname, role, hash_password(password), now),
            )

def audit(action: str, details: str = ""):
    user = st.session_state.get("user", {})
    with db() as con:
        con.execute("INSERT INTO audit(username,action,details,created_at) VALUES(?,?,?,?)",
                    (user.get("username", "system"), action, details, datetime.now().isoformat(timespec="seconds")))

def get_user(username: str):
    with db() as con:
        return con.execute("SELECT * FROM users WHERE username=? AND active=1", (username,)).fetchone()

def all_users():
    with db() as con:
        return pd.read_sql_query("SELECT id,username,full_name,role,active,created_at FROM users ORDER BY id DESC", con)

def get_exams(where="", params=()):
    with db() as con:
        return con.execute(f"SELECT * FROM exams {where} ORDER BY id DESC", params).fetchall()

def current_role():
    return st.session_state.user["role"]

def can_medical_records():
    # Les dossiers médicaux nominatifs sont réservés au médecin habilité.
    return current_role() == "Radiologue / Médecin"

def can_validate():
    return current_role() == "Radiologue / Médecin"

def is_admin():
    return current_role() == "Administrateur"

init_db()

# --------------------------- AUTHENTICATION ---------------------------
def login_screen():
    left, right = st.columns([1.1, 1], gap="large")
    with left:
        # IMPORTANT : chaque bloc HTML est complet dans un seul st.markdown.
        # Ne pas ouvrir une balise dans un appel et la fermer dans un autre :
        # cela peut perturber le DOM lors des reruns Streamlit.
        st.markdown(
            """
            <div class="hero">
              <div style="font-weight:800;color:#078b82">PULMOVISION AI</div>
              <h1>L’intelligence au service du diagnostic radiologique</h1>
              <p>Analyse assistée • Validation médicale • Suivi sécurisé des examens</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        if HERO_PATH.exists():
            st.image(str(HERO_PATH), use_container_width=True)
    with right:
        st.markdown("## Connexion à votre espace")
        st.caption("Connectez-vous avec votre compte professionnel.")
        with st.form("login_form"):
            username = st.text_input("Nom d'utilisateur", placeholder="Ex. medecin")
            password = st.text_input("Mot de passe", type="password")
            submit = st.form_submit_button("Se connecter", type="primary", use_container_width=True)
        if submit:
            user = get_user(username.strip())
            if user and verify_password(password, user["password_hash"]):
                st.session_state.user = dict(user)
                audit("Connexion", "Ouverture de session")
                st.rerun()
            st.error("Identifiants incorrects ou compte désactivé.")
        st.info("Comptes de démonstration disponibles après la première installation :")
        st.code("admin / Admin@2026\nmedecin / Medecin@2026\noperateur / Operateur@2026")
        st.warning("Changez immédiatement ces mots de passe avant toute utilisation réelle.")

if "user" not in st.session_state:
    login_screen()
    st.stop()

USER = st.session_state.user
ROLE = USER["role"]

# --------------------------- HELPERS ---------------------------
def metric_card(label, value, note, icon):
    st.markdown(f"""<div class="kpi">
      <div class="kpi-label">{icon} &nbsp; {label}</div>
      <div class="kpi-value">{value}</div>
      <div class="kpi-note">{note}</div></div>""", unsafe_allow_html=True)

def image_from_blob(blob):
    if not blob:
        return None
    try:
        return Image.open(io.BytesIO(blob)).convert("RGB")
    except Exception:
        return None


def display_pulmo_image(image, caption=None):
    """Affiche une image avec la même méthode HTML/base64 que les vues fonctionnelles
    de l'accueil et de la validation médicale.
    """
    if image is None:
        st.warning("Image indisponible.")
        return

    if isinstance(image, np.ndarray):
        array = np.asarray(image)
        if array.dtype != np.uint8:
            if np.issubdtype(array.dtype, np.floating):
                array = np.nan_to_num(array, nan=0.0, posinf=255.0, neginf=0.0)
                if array.max(initial=0) <= 1.0:
                    array = array * 255.0
            array = np.clip(array, 0, 255).astype(np.uint8)
        image = Image.fromarray(array)

    if not isinstance(image, Image.Image):
        raise TypeError(f"Format d'image non pris en charge : {type(image).__name__}")

    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
    caption_html = (
        f"<div style='color:#a9c8f5;font-size:12px;margin-top:8px'>{caption}</div>"
        if caption else ""
    )
    st.markdown(
        "<div style='width:100%;text-align:center'>"
        f"<img src='data:image/png;base64,{encoded}' "
        "style='display:block;width:100%;height:auto;max-height:620px;"
        "object-fit:contain;border-radius:10px;background:#020916' "
        "alt='Visualisation radiologique'>"
        f"{caption_html}</div>",
        unsafe_allow_html=True,
    )

def pil_to_b64(img, fmt="JPEG"):
    buf = io.BytesIO()
    img.convert("RGB").save(buf, format=fmt, quality=92)
    return base64.b64encode(buf.getvalue()).decode("ascii")

def img_to_data_uri(path: Path) -> str:
    """Convertit une image locale en data-URI pour l'intégrer dans le HTML d'une carte."""
    if not path.exists():
        return ""
    suffix = path.suffix.lower()
    mime = "image/png" if suffix == ".png" else "image/webp" if suffix == ".webp" else "image/jpeg"
    return f"data:{mime};base64," + base64.b64encode(path.read_bytes()).decode("ascii")

def render_gradcam_pair(original, overlay, show_legend=True):
    """Affiche la paire « Radiographie originale / Localisation (Grad-CAM) »
    dans deux cadres bleu nuit avec pastilles, lettre R et icône d'agrandissement.

    Le HTML est volontairement construit sur UNE seule ligne sans indentation :
    en Markdown, quatre espaces de tête transformeraient le bloc en code brut.
    """
    # Redimensionnement proportionnel : aucune déformation ni coupe des poumons.
    def fit_width(image, width=560):
        image = image.convert("RGB")
        height = max(1, round(image.height * width / image.width))
        return image.resize((width, height), Image.Resampling.LANCZOS)

    o = pil_to_b64(fit_width(original))
    h = pil_to_b64(fit_width(overlay))
    html = (
        "<div class='cam-pair'>"
        "<div class='cam-card'>"
        "<div class='cam-pill orig'>Radiographie originale</div>"
        "<div class='cam-side'>R</div>"
        f"<img src='data:image/jpeg;base64,{o}' alt='Radiographie originale'>"
        "<div class='cam-expand'>⤢</div>"
        "</div>"
        "<div class='cam-card'>"
        "<div class='cam-pill heat'>Localisation (Grad-CAM)</div>"
        "<div class='cam-side'>R</div>"
        f"<img src='data:image/jpeg;base64,{h}' alt='Localisation Grad-CAM'>"
        "<div class='cam-expand'>⤢</div>"
        "</div>"
        "</div>"
    )
    if show_legend:
        html += (
            "<div style='margin-top:12px'>"
            "<div style='height:10px;border-radius:6px;background:linear-gradient(90deg,"
            "#001ea0,#005aff,#00c8ff,#28e678,#ffeb00,#ff7800,#c8000a)'></div>"
            "<div style='display:flex;justify-content:space-between;font-size:11px;color:#b8d4ff;margin-top:4px'>"
            "<span>Faible</span><span>Intermédiaire</span><span>Élevée</span><span>Forte</span></div>"
            "<div style='font-size:10px;color:#8fb0e0;margin-top:6px'>Intensité d'activation du modèle "
            "(contour blanc = zone la plus activée). Ce n'est pas une lésion confirmée.</div></div>"
        )
        info = st.session_state.get("cam_info")
        if info:
            html += (
                "<div style='margin-top:8px;padding:8px 12px;border:1px solid #2f7dff;border-radius:10px;"
                "background:#071a38;font-size:12px;color:#dcecff'>"
                f"🎯 Zone la plus activée : <b>{info['zone']}</b> · "
                f"{info['area']:.0f}% de la surface pulmonaire</div>"
            )
    st.markdown(html, unsafe_allow_html=True)

@st.cache_resource(show_spinner="Chargement du modèle VGG16...")
def load_model(path_string):
    import tensorflow as tf
    return tf.keras.models.load_model(path_string, compile=False)

def find_model():
    for p in MODEL_CANDIDATES:
        if p.exists():
            return p
    return None

def predict_xray(pil_image):
    model_path = find_model()
    if model_path is None:
        return None, None, "Modèle introuvable. Ajoutez RadiologyAI_VGG16.keras à la racine ou dans artifacts/."
    try:
        import tensorflow as tf
        from tensorflow.keras.applications.vgg16 import preprocess_input
        model = load_model(str(model_path))
        img = ImageOps.fit(pil_image.convert("RGB"), (224, 224))
        arr = np.asarray(img, dtype=np.float32)
        arr = np.expand_dims(arr, axis=0)
        arr = preprocess_input(arr)
        pred = np.asarray(model.predict(arr, verbose=0)).reshape(-1)
        # Le notebook utilise une sortie sigmoid: 0=NORMAL, 1=PNEUMONIA.
        probability = float(pred[0])
        label = "PNEUMONIA" if probability >= 0.5 else "NORMAL"
        confidence = probability if label == "PNEUMONIA" else 1.0 - probability
        return label, confidence, None
    except Exception as exc:
        return None, None, f"Erreur lors de l'analyse du modèle : {exc}"

def prepare_vgg_input(pil_image):
    """Prépare exactement une image 224x224 pour le prétraitement VGG16."""
    from tensorflow.keras.applications.vgg16 import preprocess_input
    image = ImageOps.fit(pil_image.convert("RGB"), (224, 224))
    array = np.asarray(image, dtype=np.float32)[None, ...]
    return preprocess_input(array), image


def lung_region_mask(height: int, width: int) -> np.ndarray:
    """Masque thoracique bilatéral APPROXIMATIF (deux champs pulmonaires séparés par le médiastin).

    Ce masque n'est pas une segmentation anatomique validée. Pour une
    localisation clinique précise, utiliser un U-Net pulmonaire validé.
    """
    yy, xx = np.mgrid[0:height, 0:width]
    x = (xx + 0.5) / width
    y = (yy + 0.5) / height
    spread = 0.06 * (y - 0.5)                      # les poumons s'écartent vers le bas
    rx = 0.175 + 0.04 * (y - 0.5)
    left = ((x - (0.34 - spread)) / rx) ** 2 + ((y - 0.53) / 0.345) ** 2 <= 1
    right = ((x - (0.66 + spread)) / rx) ** 2 + ((y - 0.53) / 0.345) ** 2 <= 1
    mask = (left | right).astype(np.uint8) * 255
    mask_img = Image.fromarray(mask).filter(ImageFilter.GaussianBlur(radius=max(3, width * 0.022)))
    return np.asarray(mask_img, dtype=np.float32) / 255.0


@st.cache_resource(show_spinner="Préparation de Grad-CAM...")
def load_grad_model(model_path: str):
    """Construit Grad-CAM à partir du VGG16 imbriqué et de sa tête de classification."""
    import tensorflow as tf
    from tensorflow.keras import Model, Input
    trained_model = load_model(model_path)
    try:
        vgg_base = trained_model.get_layer("vgg16")
    except ValueError:
        candidates = [layer for layer in trained_model.layers if isinstance(layer, tf.keras.Model)]
        if not candidates:
            raise ValueError("Base VGG16 imbriquée introuvable dans le modèle.")
        vgg_base = candidates[0]
    last_conv = vgg_base.get_layer("block5_conv3")
    base_position = trained_model.layers.index(vgg_base)
    head_input = Input(shape=tuple(vgg_base.output.shape[1:]))
    x = head_input
    for layer in trained_model.layers[base_position + 1:]:
        x = layer(x, training=False)
    head_model = Model(head_input, x, name="pulmovision_classification_head")
    grad_model = Model(
        inputs=vgg_base.input,
        outputs=[last_conv.output, head_model(vgg_base.output)],
        name="pulmovision_gradcam"
    )
    return grad_model


@st.cache_resource(show_spinner="Chargement du modèle U-Net pulmonaire...")
def load_lung_unet(model_path: str):
    """Charge un modèle U-Net pulmonaire déjà entraîné."""
    import tensorflow as tf
    return tf.keras.models.load_model(model_path, compile=False)


def find_lung_model():
    for candidate in LUNG_MODEL_CANDIDATES:
        if candidate.exists():
            return candidate
    return None


def clean_lung_binary_mask(binary_mask, keep_components=2):
    """
    Nettoyage morphologique prudent du masque binaire U-Net.
    - fermeture légère des petites discontinuités ;
    - ouverture légère des petits artefacts ;
    - conservation des deux plus grandes composantes (si elles existent) ;
    - remplissage des trous internes lorsque SciPy est disponible.

    Ce post-traitement ne remplace pas une validation par masques annotés.
    """
    mask = (np.asarray(binary_mask) > 0).astype(np.uint8)
    if mask.ndim != 2:
        raise ValueError(f"Masque binaire attendu en 2D, reçu : {mask.shape}")

    try:
        import cv2
        close_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        open_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, close_kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, open_kernel)

        count, labels, stats, _ = cv2.connectedComponentsWithStats(
            mask.astype(np.uint8), connectivity=8
        )
        if count > 1:
            component_ids = list(range(1, count))
            component_ids.sort(
                key=lambda idx: int(stats[idx, cv2.CC_STAT_AREA]),
                reverse=True
            )
            largest_area = int(stats[component_ids[0], cv2.CC_STAT_AREA])
            min_area = max(12, int(mask.size * 0.0015), int(largest_area * 0.08))
            kept = [
                idx for idx in component_ids[:keep_components]
                if int(stats[idx, cv2.CC_STAT_AREA]) >= min_area
            ]
            if kept:
                mask = np.isin(labels, kept).astype(np.uint8)
    except ImportError:
        # Sans OpenCV, conserver le masque brut plutôt que d'appliquer
        # un nettoyage approximatif qui pourrait déformer l'anatomie.
        pass

    try:
        from scipy import ndimage
        mask = ndimage.binary_fill_holes(mask > 0).astype(np.uint8)
    except Exception:
        pass

    return mask


def segmentation_metrics(y_true, y_pred, threshold=0.5, smooth=1e-7):
    """
    Calcule Dice et IoU entre un masque de référence annoté et une prédiction.
    Les deux masques doivent représenter la même image et avoir la même taille.
    Cette fonction ne peut pas être utilisée sans masque de référence fiable.
    """
    true_mask = np.asarray(y_true) > 0.5
    pred_array = np.asarray(y_pred)
    pred_mask = pred_array >= threshold if pred_array.dtype.kind == "f" else pred_array > 0
    if true_mask.shape != pred_mask.shape:
        raise ValueError(
            f"Dimensions différentes : référence {true_mask.shape}, "
            f"prédiction {pred_mask.shape}"
        )
    intersection = float(np.logical_and(true_mask, pred_mask).sum())
    total_true = float(true_mask.sum())
    total_pred = float(pred_mask.sum())
    dice = (2.0 * intersection + smooth) / (total_true + total_pred + smooth)
    union = float(np.logical_or(true_mask, pred_mask).sum())
    iou = (intersection + smooth) / (union + smooth)
    return {"dice": float(dice), "iou": float(iou)}


def _shift_image_no_wrap(batch_array, dy, dx):
    """Translate une image BHWC sans réinjecter les pixels par l'autre bord."""
    src = np.asarray(batch_array)
    shifted = np.zeros_like(src)
    h, w = src.shape[1:3]

    src_y0, src_y1 = max(0, -dy), min(h, h - dy)
    dst_y0, dst_y1 = max(0, dy), min(h, h + dy)
    src_x0, src_x1 = max(0, -dx), min(w, w - dx)
    dst_x0, dst_x1 = max(0, dx), min(w, w + dx)

    if src_y1 > src_y0 and src_x1 > src_x0:
        shifted[:, dst_y0:dst_y1, dst_x0:dst_x1, :] = (
            src[:, src_y0:src_y1, src_x0:src_x1, :]
        )
    return shifted


def _shift_map_no_wrap(array_2d, dy, dx):
    """Annule une translation sans effet de rebouclage sur les bords."""
    src = np.asarray(array_2d)
    shifted = np.zeros_like(src)
    h, w = src.shape

    src_y0, src_y1 = max(0, dy), min(h, h + dy)
    dst_y0, dst_y1 = max(0, -dy), min(h, h - dy)
    src_x0, src_x1 = max(0, dx), min(w, w + dx)
    dst_x0, dst_x1 = max(0, -dx), min(w, w - dx)

    if src_y1 > src_y0 and src_x1 > src_x0:
        shifted[dst_y0:dst_y1, dst_x0:dst_x1] = (
            src[src_y0:src_y1, src_x0:src_x1]
        )
    return shifted


def predict_lung_mask(
    pil_image,
    lung_model,
    output_size=(224, 224),
    threshold=0.5,
    return_details=False,
    preprocess_mode="zero_one",
    foreground_channel=1,
):
    """
    Prédit un masque pulmonaire sans inventer de segmentation.
    preprocess_mode doit correspondre AU prétraitement du notebook d'entraînement :
      - "vgg16" : preprocess_input VGG16 (RGB, valeurs initiales 0..255)
      - "zero_one" : RGB normalisé dans [0,1]
      - "zero_255" : RGB brut dans [0,255]
      - "gray_zero_one" : niveaux de gris dans [0,1]
    Pour le notebook U-Net fourni : RGB 256x256, resize direct, puis /255.0.
    Ne pas appliquer preprocess_input VGG16 à ce U-Net : le notebook ne le fait pas.
    """
    import tensorflow as tf

    input_shape = lung_model.input_shape
    if isinstance(input_shape, list):
        if len(input_shape) != 1:
            raise ValueError(f"U-Net multi-entrées non pris en charge : {input_shape}")
        input_shape = input_shape[0]
    if len(input_shape) != 4:
        raise ValueError(f"Forme d'entrée U-Net inattendue : {input_shape}")

    height = int(input_shape[1] or 224)
    width = int(input_shape[2] or 224)
    channels = int(input_shape[3] or 3)

    if channels == 1:
        resized = pil_image.convert("L").resize(
            (width, height), Image.Resampling.BILINEAR
        )
        arr = np.asarray(resized, dtype=np.float32)[..., None]
        if preprocess_mode in ("zero_one", "gray_zero_one", "vgg16"):
            arr = arr / 255.0
        elif preprocess_mode != "zero_255":
            raise ValueError(f"Prétraitement inconnu : {preprocess_mode}")
    elif channels == 3:
        # Le notebook d'entraînement utilise Image.resize((256,256)) sans crop.
        # On reproduit ce même comportement pour éviter un décalage de distribution.
        resized = pil_image.convert("RGB").resize(
            (width, height), Image.Resampling.BILINEAR
        )
        arr = np.asarray(resized, dtype=np.float32)
        if preprocess_mode == "vgg16":
            from tensorflow.keras.applications.vgg16 import preprocess_input
            arr = preprocess_input(arr.copy())
        elif preprocess_mode == "zero_one":
            arr = arr / 255.0
        elif preprocess_mode == "zero_255":
            pass
        elif preprocess_mode == "gray_zero_one":
            raise ValueError("Le mode niveaux de gris exige une entrée U-Net à 1 canal.")
        else:
            raise ValueError(f"Prétraitement inconnu : {preprocess_mode}")
    else:
        raise ValueError(f"Entrée U-Net à {channels} canaux non prise en charge.")

    x = np.expand_dims(arr.astype(np.float32), axis=0)
    raw = lung_model.predict(x, verbose=0)

    if isinstance(raw, dict):
        if not raw:
            raise ValueError("Sortie U-Net vide.")
        raw = next(iter(raw.values()))
    elif isinstance(raw, (list, tuple)):
        if not raw:
            raise ValueError("Le modèle U-Net n'a retourné aucune sortie.")
        raw = raw[0]

    raw_array = np.asarray(raw, dtype=np.float32)
    pred = raw_array
    if pred.ndim == 4:
        if pred.shape[0] != 1:
            raise ValueError(f"Batch U-Net inattendu : {pred.shape}")
        pred = pred[0]
    if pred.ndim == 3:
        if pred.shape[-1] == 1:
            pred = pred[..., 0]
        elif pred.shape[-1] == 2:
            if foreground_channel not in (0, 1):
                raise ValueError("foreground_channel doit valoir 0 ou 1.")
            pred = pred[..., foreground_channel]
        else:
            raise ValueError(
                f"Sortie U-Net à {pred.shape[-1]} canaux : ordre des classes inconnu."
            )
    if pred.ndim != 2:
        raise ValueError(f"Sortie U-Net inattendue : {pred.shape}")
    if not np.isfinite(pred).all():
        raise ValueError("La sortie U-Net contient NaN ou des valeurs infinies.")

    raw_min, raw_max, raw_mean = float(pred.min()), float(pred.max()), float(pred.mean())
    # Une sortie sigmoid est déjà une probabilité. Une sortie linéaire/logit
    # doit être explicitement identifiée par le développeur, pas devinée ici.
    if raw_min < 0.0 or raw_max > 1.0:
        activation = "sortie hors [0,1] : interprétation sigmoid appliquée (à confirmer)"
        pred = 1.0 / (1.0 + np.exp(-np.clip(pred, -50.0, 50.0)))
    else:
        activation = "valeurs dans [0,1]"

    prob_img = Image.fromarray(pred.astype(np.float32), mode="F")
    prob_img = prob_img.resize(output_size, Image.Resampling.BILINEAR)
    probabilities = np.clip(np.asarray(prob_img, dtype=np.float32), 0.0, 1.0)
    raw_binary_mask = (probabilities >= float(threshold)).astype(np.uint8)
    raw_coverage = float(raw_binary_mask.mean())
    mask = clean_lung_binary_mask(raw_binary_mask, keep_components=2)
    coverage = float(mask.mean())

    diagnostics = {
        "preprocessing": preprocess_mode,
        "input_shape": tuple(x.shape),
        "model_input_shape": tuple(input_shape),
        "output_shape": tuple(raw_array.shape),
        "raw_min": raw_min,
        "raw_max": raw_max,
        "raw_mean": raw_mean,
        "prob_min": float(probabilities.min()),
        "prob_max": float(probabilities.max()),
        "prob_mean": float(probabilities.mean()),
        "threshold": float(threshold),
        "coverage_before_cleanup": raw_coverage,
        "coverage": coverage,
        "postprocessing": "fermeture/ouverture légères + composantes principales + remplissage des trous (si disponible)",
        "activation_interpretation": activation,
        "foreground_channel": (
            foreground_channel if pred.ndim == 3 and pred.shape[-1] == 2 else None
        ),
    }

    # Ne jamais forcer artificiellement un masque si la prédiction est vide.
    if coverage < 0.01 or coverage > 0.90:
        raise ValueError(
            "Masque U-Net non exploitable : "
            f"couverture={coverage:.2%}, "
            f"probabilités=[{diagnostics['prob_min']:.6f}, "
            f"{diagnostics['prob_max']:.6f}], "
            f"moyenne={diagnostics['prob_mean']:.6f}, "
            f"seuil={threshold:.2f}, "
            f"sortie brute=[{raw_min:.6f}, {raw_max:.6f}], "
            f"prétraitement={preprocess_mode}. "
            "Ne pas abaisser arbitrairement le seuil : vérifier le notebook "
            "d'entraînement, l'encodage des masques et le bon fichier .keras."
        )
    mask_float = mask.astype(np.float32)
    return (mask_float, diagnostics) if return_details else mask_float


@st.cache_resource(show_spinner="Préparation du Grad-CAM Pro...")
def load_multi_grad_model(model_path: str):
    """Modèle qui renvoie les activations de block3/4/5_conv3 + la prédiction finale."""
    import tensorflow as tf
    from tensorflow.keras import Model, Input
    trained = load_model(model_path)
    try:
        vgg_base = trained.get_layer("vgg16")
    except ValueError:
        candidates = [l for l in trained.layers if isinstance(l, tf.keras.Model)]
        if not candidates:
            raise ValueError("Base VGG16 imbriquée introuvable dans le modèle.")
        vgg_base = candidates[0]
    convs = [vgg_base.get_layer(n).output for n in ("block3_conv3", "block4_conv3", "block5_conv3")]
    position = trained.layers.index(vgg_base)
    head_in = Input(shape=tuple(vgg_base.output.shape[1:]))
    x = head_in
    for layer in trained.layers[position + 1:]:
        x = layer(x, training=False)
    head = Model(head_in, x)
    return Model(vgg_base.input, convs + [head(vgg_base.output)], name="pulmovision_gradcam_pro")


def _resize_float(arr, size=224):
    """Redimensionne une carte float32 en bicubique (mode PIL 'F')."""
    return np.asarray(Image.fromarray(arr.astype(np.float32), mode="F").resize((size, size), Image.Resampling.BICUBIC), dtype=np.float32)


def _norm01(arr):
    arr = np.maximum(arr, 0)
    return arr / (arr.max() + 1e-8)


def create_lung_gradcam(
    pil_image, target_class="PNEUMONIA", style="maquette",
    unet_preprocess_mode="zero_one"
):
    """
    Grad-CAM PRO :
      - LayerCAM (poids par pixel, plus précis que Grad-CAM) sur block3/4/5_conv3 puis fusion multi-échelle ;
      - gradient calculé sur le LOGIT (évite la saturation du sigmoid) ;
      - Test-Time Augmentation (petits décalages) pour stabiliser la carte ;
      - restriction au champ pulmonaire (U-Net si disponible, sinon masque approximatif) ;
      - affichage SANS voile : seules les zones réellement activées sont colorées ;
      - contour blanc de la zone la plus activée + localisation (côté / hauteur).
    style="maquette" : rendu identique à la maquette (voile bleu sur les deux poumons,
    dégradé cyan > vert > jaune > orange > rouge sur le foyer, sans contour).
    style="precis"   : rendu sans voile, avec contour blanc de la zone la plus activée.
    Retour : image originale, overlay, probabilité pneumonie, statut de segmentation.
    Les détails de la zone sont dans st.session_state["cam_info"].
    """
    import tensorflow as tf

    model_path = find_model()
    if model_path is None:
        raise FileNotFoundError("Modèle VGG16 introuvable.")

    lung_path = find_lung_model()
    lung_model = None
    lung_model_load_error = None
    if lung_path is not None:
        try:
            lung_model = load_lung_unet(str(lung_path))
        except Exception as unet_load_exc:
            # Une erreur de chargement U-Net ne doit pas empêcher Grad-CAM VGG16.
            lung_model_load_error = str(unet_load_exc)

    grad_model = load_multi_grad_model(str(model_path))
    input_array, original = prepare_vgg_input(pil_image)

    # ---- 1. LayerCAM multi-couches + TTA (décalages de quelques pixels) ----
    shifts = [(0, 0), (8, 0), (-8, 0), (0, 8), (0, -8)]
    layer_weights = [0.25, 0.35, 0.40]            # détail fin -> sémantique
    fused = np.zeros((224, 224), dtype=np.float32)
    probability = None
    eps = 1e-6

    for k, (dy, dx) in enumerate(shifts):
        # Translation sans rebouclage : évite de déplacer des pixels d'un bord
        # vers le bord opposé, ce qui créait des activations artificielles.
        shifted = _shift_image_no_wrap(input_array, dy, dx)
        x = tf.convert_to_tensor(shifted)
        with tf.GradientTape() as tape:
            c3, c4, c5, out = grad_model(x, training=False)
            if int(out.shape[-1]) == 1:
                p = out[:, 0]
                pneu_prob = p
                logit = tf.math.log(p + eps) - tf.math.log(1.0 - p + eps)
                score = logit if target_class == "PNEUMONIA" else -logit
            elif int(out.shape[-1]) == 2:
                idx = 1 if target_class == "PNEUMONIA" else 0
                p = out[:, idx]
                pneu_prob = out[:, 1]
                score = tf.math.log(p + eps) - tf.math.log(1.0 - p + eps)
            else:
                raise ValueError("Le modèle doit avoir une sortie sigmoid ou softmax à 2 classes.")
        grads = tape.gradient(score, [c3, c4, c5])
        if any(g is None for g in grads):
            raise ValueError("Gradients indisponibles pour une couche convolutionnelle.")
        if probability is None:
            probability = float(pneu_prob.numpy().reshape(-1)[0])

        cam_sum = np.zeros((224, 224), dtype=np.float32)
        for act, grad, w in zip([c3, c4, c5], grads, layer_weights):
            layercam = tf.nn.relu(tf.reduce_sum(tf.nn.relu(grad) * act, axis=-1))[0].numpy()
            cam_sum += w * _resize_float(_norm01(layercam))
        # on remet la carte dans le repère de l'image d'origine
        cam_sum = _shift_map_no_wrap(cam_sum, dy, dx)
        fused += cam_sum / len(shifts)

    # ---- 2. Lissage spatial modéré de la carte d'activation ----
    heat = _norm01(fused)
    try:
        import cv2
        heat = cv2.GaussianBlur(heat.astype(np.float32), (0, 0), sigmaX=3.0, sigmaY=3.0)
    except ImportError:
        blurred = Image.fromarray(np.uint8(heat * 255)).filter(
            ImageFilter.GaussianBlur(radius=3.0)
        )
        heat = np.asarray(blurred, dtype=np.float32) / 255.0
    heat = _norm01(heat)

    # ---- 3. Masque pulmonaire ----
    # Grad-CAM VGG16 reste calculable même si U-Net est absent ou défaillant.
    # Le masque géométrique n'est utilisé que pour limiter visuellement la
    # carte Grad-CAM ; il ne doit jamais être présenté comme une segmentation.
    if lung_model is not None:
        try:
            lung_mask = predict_lung_mask(
                pil_image, lung_model, output_size=(224, 224), threshold=0.5,
                preprocess_mode=unet_preprocess_mode
            )
            segmentation_status = "U-Net"
        except Exception as unet_exc:
            lung_mask = lung_region_mask(224, 224)
            segmentation_status = (
                "Masque thoracique approximatif — U-Net indisponible : "
                f"{str(unet_exc)[:220]}"
            )
    else:
        lung_mask = lung_region_mask(224, 224)
        if lung_model_load_error:
            segmentation_status = (
                "Masque thoracique approximatif — échec chargement U-Net : "
                f"{lung_model_load_error[:220]}"
            )
        else:
            segmentation_status = "Masque thoracique approximatif — modèle U-Net absent"
    inside = lung_mask > 0.5
    if not inside.any():
        raise ValueError("Aucun champ pulmonaire détecté.")
    heat = heat * lung_mask

    # ---- 4. Normalisation robuste dans les champs pulmonaires ----
    values = heat[inside]
    low = float(np.percentile(values, 20))
    high = float(np.percentile(values, 99.5))
    heat = np.clip((heat - low) / max(high - low, 1e-6), 0, 1)
    # Courbe douce : conserve les activations significatives sans créer
    # de petits foyers artificiellement saturés.
    heat = np.power(heat, 0.90 if style == "precis" else 1.05)
    heat = heat * inside.astype(np.float32)

    # ---- 5. Palette thermique ----
    palette = np.array([
        [0, 30, 160], [0, 90, 255], [0, 200, 255],
        [40, 230, 120], [255, 235, 0], [255, 120, 0], [200, 0, 10]
    ], dtype=np.float32)
    scaled = heat * (len(palette) - 1)
    i0 = np.floor(scaled).astype(np.int32)
    i1 = np.minimum(i0 + 1, len(palette) - 1)
    frac = (scaled - i0)[..., None]
    color_map = palette[i0] * (1 - frac) + palette[i1] * frac

    # ---- 6. Opacité progressive : pas de voile, seulement les vraies activations ----
    if style == "maquette":
        alpha = ((0.42 + 0.46 * heat) * lung_mask)[..., None]
    else:
        # Opacité progressive : transitions plus douces, toujours limitée
        # au masque pulmonaire utilisé pour cette visualisation.
        t = np.clip((heat - 0.12) / 0.58, 0, 1)
        smooth_t = t * t * (3.0 - 2.0 * t)
        alpha = (smooth_t * 0.78 * inside.astype(np.float32))[..., None]
    base = np.asarray(original.convert("RGB"), dtype=np.float32)
    overlay = base * (1 - alpha) + color_map * alpha

    # ---- 7. Contour de la zone la plus activée ----
    zone = (heat >= 0.55) & inside
    zone_img = Image.fromarray(zone.astype(np.uint8) * 255)
    edge = (np.asarray(zone_img.filter(ImageFilter.MaxFilter(5)), dtype=np.int16)
            - np.asarray(zone_img.filter(ImageFilter.MinFilter(3)), dtype=np.int16)) > 0
    if style != "maquette":
        overlay[edge] = overlay[edge] * 0.15 + np.array([255, 255, 255], dtype=np.float32) * 0.85
    overlay = np.clip(overlay, 0, 255).astype(np.uint8)

    # ---- 8. Localisation textuelle (convention radiologique : gauche de l'image = côté droit du patient) ----
    info = None
    if target_class == "PNEUMONIA" and zone.any():
        yy, xx = np.nonzero(zone)
        wts = heat[yy, xx]
        cx = float(np.average(xx, weights=wts))
        cy = float(np.average(yy, weights=wts))
        left_mass = float(wts[xx < 112].sum()) / float(wts.sum())
        if 0.25 <= left_mass <= 0.75:
            side = "Atteinte bilatérale"
        elif left_mass > 0.75:
            side = "Poumon droit du patient"
        else:
            side = "Poumon gauche du patient"
        rows_in = np.nonzero(inside.any(axis=1))[0]
        rel = (cy - rows_in.min()) / max(rows_in.max() - rows_in.min(), 1)
        level = "zone supérieure" if rel < 0.33 else "zone moyenne" if rel < 0.66 else "zone inférieure"
        info = {
            "zone": f"{side} · {level}",
            "area": 100.0 * float(zone.sum()) / float(inside.sum()),
            "cx": cx, "cy": cy,
        }
    st.session_state["cam_info"] = info

    return original, Image.fromarray(overlay), probability, segmentation_status


def build_medical_pdf(exam_row):
    """Génère un PDF avec la radiographie originale et la conclusion validée."""
    from reportlab.lib import colors
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
    from reportlab.lib.units import mm
    from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, Image as RLImage
    from reportlab.lib.enums import TA_CENTER

    if exam_row["status"] != "Validé" or not exam_row["corrected_result"]:
        raise ValueError("Le rapport PDF est disponible uniquement après validation médicale.")

    output = io.BytesIO()
    doc = SimpleDocTemplate(output, pagesize=A4, rightMargin=18*mm, leftMargin=18*mm,
                            topMargin=16*mm, bottomMargin=16*mm)
    styles = getSampleStyleSheet()
    title_style = ParagraphStyle("PulmoVisionTitle", parent=styles["Title"], textColor=colors.HexColor("#12366B"), alignment=TA_CENTER, fontSize=19)
    small = ParagraphStyle("Small", parent=styles["BodyText"], fontSize=8, leading=11, textColor=colors.HexColor("#52627A"))
    story = [Paragraph("PULMOVISION AI — RAPPORT D’EXAMEN RADIOLOGIQUE", title_style),
             Paragraph("Hôpital régional de Thiès · Service de Radiologie", styles["Normal"]), Spacer(1, 8*mm)]

    doctor_name = "Médecin habilité"
    with db() as con:
        if exam_row["validated_by"]:
            row = con.execute("SELECT full_name FROM users WHERE id=?", (exam_row["validated_by"],)).fetchone()
            if row:
                doctor_name = row["full_name"]

    data = [
        ["Référence", f"RA-{exam_row['id']:04d}"],
        ["Code patient", str(exam_row["patient_code"])],
        ["Âge / Sexe", f"{exam_row['patient_age'] or 'Non renseigné'} / {exam_row['patient_sex'] or 'Non renseigné'}"],
        ["Date de l'analyse", str(exam_row["created_at"])],
        ["Résultat IA", str(exam_row["ai_result"])],
        ["Confiance IA", f"{(exam_row['probability'] or 0)*100:.1f}%"],
        ["Conclusion médicale validée", str(exam_row["corrected_result"])],
        ["Médecin validateur", doctor_name],
        ["Date de validation", str(exam_row["validated_at"] or "Non renseignée")],
        ["Commentaire médical", str(exam_row["doctor_comment"] or "Aucun commentaire")],
    ]
    table = Table(data, colWidths=[53*mm, 115*mm])
    table.setStyle(TableStyle([
        ("BACKGROUND", (0,0), (0,-1), colors.HexColor("#EAF2FF")),
        ("TEXTCOLOR", (0,0), (0,-1), colors.HexColor("#12366B")),
        ("GRID", (0,0), (-1,-1), 0.4, colors.HexColor("#D5E1F0")),
        ("VALIGN", (0,0), (-1,-1), "TOP"),
        ("LEFTPADDING", (0,0), (-1,-1), 7), ("RIGHTPADDING", (0,0), (-1,-1), 7),
        ("TOPPADDING", (0,0), (-1,-1), 6), ("BOTTOMPADDING", (0,0), (-1,-1), 6),
    ]))
    story += [table, Spacer(1, 7*mm), Paragraph("Radiographie thoracique associée à l’examen", styles["Heading2"])]
    original = image_from_blob(exam_row["image_blob"])
    if original:
        image_buffer = io.BytesIO()
        original.save(image_buffer, format="PNG")
        image_buffer.seek(0)
        story.append(RLImage(image_buffer, width=105*mm, height=75*mm, kind="proportional"))
    story += [Spacer(1, 5*mm), Paragraph("Document généré par PULMOVISION AI. La conclusion ci-dessus correspond à la validation enregistrée par le médecin. Ce document ne remplace pas le dossier médical officiel ni la signature réglementaire requise.", small)]
    doc.build(story)
    output.seek(0)
    return output.getvalue()


def create_exam(patient_code, age, sex, filename, blob, result, probability):
    with db() as con:
        con.execute("""INSERT INTO exams(patient_code,patient_age,patient_sex,image_name,image_blob,
            ai_result,probability,status,created_by,created_at)
            VALUES(?,?,?,?,?,?,?,?,?,?)""",
            (patient_code, age, sex, filename, blob, result, probability, "À valider",
             USER["id"], datetime.now().isoformat(timespec="seconds")))
    audit("Nouvelle analyse", f"Patient {patient_code} - {result}")

def status_badge(status):
    colors = {"À valider":"#fff1d6","Validé":"#d9fbe9","À revoir":"#fff3c4","Rejeté":"#ffe0e0"}
    return f"<span style='background:{colors.get(status,'#edf2f7')};padding:5px 10px;border-radius:20px;font-weight:700;font-size:12px'>{status}</span>"

def exam_dataframe(rows):
    data = []
    for r in rows:
        data.append({
            "ID": f"RA-{r['id']:04d}", "Patient": r["patient_code"],
            "Résultat IA": r["ai_result"] or "Non disponible",
            "Confiance": f"{(r['probability'] or 0)*100:.1f}%",
            "Statut": r["status"], "Créé le": r["created_at"][:16].replace("T"," ")
        })
    return pd.DataFrame(data)

# --------------------------- SIDEBAR ---------------------------
with st.sidebar:
    st.markdown("## 🫁 PULMOVISION AI")
    if PROFILE_PATH.exists():
        st.image(str(PROFILE_PATH), width=82)
    st.markdown(f"**{USER['full_name']}**")
    st.caption(f"Rôle : {ROLE}")
    st.divider()

    pages = ["Accueil", "Analyse patient", "Validation médicale", "Galerie", "Performance"]
    if can_medical_records() or is_admin():
        pages += ["Dossiers & rapports", "Historique médical"]
    if is_admin():
        pages += ["Utilisateurs", "Journal d'audit", "Paramètres"]

    if "active_page" not in st.session_state or st.session_state["active_page"] not in pages:
        st.session_state["active_page"] = "Accueil"
    if st.session_state.get("quick_page") in pages:
        st.session_state["active_page"] = st.session_state.pop("quick_page")
    page = st.radio("NAVIGATION", pages, key="active_page", label_visibility="collapsed")
    if st.session_state.get("quick_page") in pages:
        page = st.session_state.pop("quick_page")
    st.divider()
    st.markdown("🔐 **Accès sécurisé**")
    st.caption("Les permissions sont appliquées selon votre rôle.")
    if st.button("Déconnexion", use_container_width=True):
        audit("Déconnexion", "Fermeture de session")
        del st.session_state["user"]
        st.rerun()

# --------------------------- TOP HEADER ---------------------------
head_a, head_b, head_c = st.columns([1.15, 3.0, 1.9], vertical_alignment="center")
with head_a:
    st.markdown(
        "<div style='font-size:12px;font-weight:900;line-height:1.3;color:#eaf4ff'>✚ HÔPITAL RÉGIONAL DE THIÈS"
        "<br><span style='font-size:10px;color:#7ebdff'>SERVICE DE RADIOLOGIE</span></div>",
        unsafe_allow_html=True
    )
with head_b:
    st.markdown(
        "<div style='font-size:26px;font-weight:900;letter-spacing:.5px;color:#fff'>🫁 PULMO"
        "<span style='color:#16c8ff'>VISION</span> AI</div>"
        "<div style='font-size:11px;color:#b8d4ff'>Plateforme intelligente d’analyse des radiographies thoraciques</div>",
        unsafe_allow_html=True
    )
with head_c:
    avatar_html = ""
    if PROFILE_PATH.exists():
        try:
            avatar_bytes = PROFILE_PATH.read_bytes()
            avatar_b64 = base64.b64encode(avatar_bytes).decode("ascii")
            avatar_ext = PROFILE_PATH.suffix.lower().replace(".", "")
            avatar_mime = "image/png" if avatar_ext == "png" else "image/webp" if avatar_ext == "webp" else "image/jpeg"
            avatar_html = f"<img src='data:{avatar_mime};base64,{avatar_b64}' class='top-avatar' alt='Photo de profil'>"
        except Exception:
            avatar_html = "<div class='top-avatar-fallback'>👤</div>"
    else:
        avatar_html = "<div class='top-avatar-fallback'>👤</div>"

    st.markdown(
        "<div class='top-user-area'>"
        "<div class='top-status'><span class='status-light'></span>SYSTÈME OPÉRATIONNEL</div>"
        "<div class='top-user-line'>"
        "<div class='alarm-wrap'><span class='alarm-icon'>🔔</span><span class='alarm-dot'>!</span></div>"
        + avatar_html +
        f"<div class='top-user-name'><b>{USER['full_name']}</b><span>● {ROLE}</span></div>"
        "</div></div>",
        unsafe_allow_html=True
    )
st.markdown("<div style='height:2px;background:linear-gradient(90deg,#168dff,#22d8ff,#7a43ff);margin:8px 0 13px'></div>", unsafe_allow_html=True)

# --------------------------- PAGES ---------------------------
if page == "Accueil":
    rows = get_exams("WHERE created_by=?", (USER["id"],)) if ROLE == "Opérateur" else get_exams()
    total = len(rows)
    pending = sum(r["status"] == "À valider" for r in rows)
    validated = sum(r["status"] == "Validé" for r in rows)
    pneumonia = sum(r["ai_result"] == "PNEUMONIA" for r in rows)
    latest = rows[0] if rows else None

    kpis = st.columns(5, gap="small")
    with kpis[0]: metric_card("Examens enregistrés", total, "Dossiers présents", "▱")
    with kpis[1]: metric_card("Analyses IA réalisées", total, "Prédictions enregistrées", "✦")
    with kpis[2]: metric_card("Validations médicales", validated, "Décisions enregistrées", "✓")
    with kpis[3]: metric_card("Résultats PNEUMONIA", pneumonia, "À confirmer médicalement", "🫁")
    with kpis[4]: metric_card("Examens en attente", pending, "File de validation", "◷")

    st.markdown("<div style='height:7px'></div><div class='panel' style='padding:10px 14px;margin-bottom:7px'><span style='font-size:18px;font-weight:900;color:#fff'>🫁 Analyse d’une radiographie thoracique</span><span style='float:right;color:#7ecbff;font-size:10px'>VGG16 · GRAD-CAM · VALIDATION MÉDICALE</span></div>", unsafe_allow_html=True)

    left, center, right = st.columns([0.72,1.55,1.0], gap="small")
    with left:
        st.markdown("<div class='panel'><h4>Parcours d’analyse</h4>", unsafe_allow_html=True)
        for n, title, sub in [("1","Importation","Image thoracique"),("2","Prétraitement","224 × 224"),("3","Prédiction","VGG16"),("4","Explication","Grad-CAM"),("5","Validation","Médecin")]:
            st.markdown(f"<div style='padding:8px 2px;border-bottom:1px solid #173b6c'><span style='color:#42e5a7;font-weight:900'>{n}</span> &nbsp;<b style='color:#f4f8ff;font-size:11px'>{title}</b><br><span style='color:#9dbde8;font-size:10px;margin-left:22px'>{sub}</span></div>", unsafe_allow_html=True)
        st.markdown("</div>", unsafe_allow_html=True)
        if st.button("▶ Nouvelle analyse", type="primary", use_container_width=True):
            st.session_state["quick_page"] = "Analyse patient"
            st.rerun()

    with center:
        st.markdown("<div class='panel'><h3>🩻 Radiographie originale & localisation Grad-CAM</h3>", unsafe_allow_html=True)
        if latest:
            im = image_from_blob(latest["image_blob"])
            if im:
                try:
                    target = "PNEUMONIA" if latest["ai_result"] == "PNEUMONIA" else "NORMAL"
                    cam_original, cam_overlay, _, _ = create_lung_gradcam(im, target)
                    render_gradcam_pair(cam_original, cam_overlay)
                except Exception as exc:
                    st.warning(f"Grad-CAM indisponible : {exc}")
                    st.image(im, use_container_width=True)
                st.caption(f"Examen RA-{latest['id']:04d} · Patient {latest['patient_code']} · {latest['created_at'][:16].replace('T',' ')}")
            else:
                st.warning("L’image de cet examen ne peut pas être affichée.")
        else:
            st.markdown("<div style='padding:42px 8px;text-align:center;border:1px dashed #2867a8;border-radius:12px;background:#071a38;color:#b8d4ff'>🩻<br><br><b>Aucune radiographie enregistrée</b><br><span style='font-size:11px'>L’image et sa carte Grad-CAM apparaîtront après la première analyse.</span></div>", unsafe_allow_html=True)
        st.markdown("</div>", unsafe_allow_html=True)

    with right:
        st.markdown("<div class='panel'><h4>Résultat de l’analyse IA</h4>", unsafe_allow_html=True)
        if latest:
            label = latest["ai_result"] or "Non disponible"
            conf = (latest["probability"] or 0) * 100
            color = "#ff617d" if label == "PNEUMONIA" else "#36e6ad"
            title = "PNEUMONIE DÉTECTÉE" if label == "PNEUMONIA" else label
            badge_class = "result-pneumonia" if label == "PNEUMONIA" else "result-normal"
            st.markdown(f"<div class='{badge_class}'>{'🫁 ' if label == 'PNEUMONIA' else '✓ '}{title}</div>", unsafe_allow_html=True)
            st.markdown(f"<div style='padding:11px 0 4px;color:#dcecff;font-size:11px'>Confiance indicative <b style='float:right;color:#43e6ad;font-size:17px'>{conf:.1f}%</b></div><div style='height:8px;background:#18365d;border-radius:10px;overflow:hidden'><div style='width:{conf:.1f}%;height:8px;background:linear-gradient(90deg,#00c98d,#a6ff5d)'></div></div>", unsafe_allow_html=True)
            st.markdown(f"<p style='font-size:11px;margin-top:12px'>Statut : <b>{latest['status']}</b></p>", unsafe_allow_html=True)
            st.caption("Résultat algorithmique à confirmer par un médecin.")
        else:
            st.markdown("<div style='padding:32px 6px;text-align:center;color:#b8d4ff'>En attente d’une radiographie pour afficher le résultat du modèle.</div>", unsafe_allow_html=True)
        st.markdown("</div>", unsafe_allow_html=True)
        if st.button("🩺 Soumettre au médecin", use_container_width=True):
            st.session_state["quick_page"] = "Validation médicale"
            st.rerun()

    # ---------- CARTES DES TROIS ESPACES PROFESSIONNELS (style maquette) ----------
    # Chaque carte = un st.container(key=...) stylé en CSS (voir bloc STYLE),
    # avec titre + photo à gauche + liste à droite + bouton « Accéder » en bas à droite.
    # Nécessite Streamlit >= 1.39.
    st.markdown("<div style='height:10px'></div>", unsafe_allow_html=True)
    role_columns = st.columns(3, gap="medium")
    role_cards = [
        {
            "column": role_columns[0], "ckey": "rolecard_admin", "icon": "🛡️",
            "title": "Espace Administrateur",
            "image": ASSET_DIR / "admin_workspace.jpg",
            "items": ["Gestion des utilisateurs (Adm, Médecin, Opérateur)",
                      "Paramétrage du système et du modèle IA",
                      "Suivi des activités (logs et audit)",
                      "Statistiques globales et export des données"],
            "allowed": is_admin(), "target": "Utilisateurs", "key": "role_admin",
        },
        {
            "column": role_columns[1], "ckey": "rolecard_doctor", "icon": "🩺",
            "title": "Espace Médecin (Radiologue)",
            "image": ASSET_DIR / "doctor_workspace.jpg",
            "items": ["Consulter les analyses IA",
                      "Visualiser la carte Grad-CAM",
                      "Valider / rejeter le diagnostic",
                      "Ajouter un compte rendu médical",
                      "Signer et générer le rapport PDF"],
            "allowed": can_validate(), "target": "Validation médicale", "key": "role_doctor",
        },
        {
            "column": role_columns[2], "ckey": "rolecard_operator", "icon": "👤",
            "title": "Espace Opérateur",
            "image": ASSET_DIR / "operator_workspace.jpg",
            "items": ["Enregistrer les patients",
                      "Importer les radiographies",
                      "Lancer l'analyse IA",
                      "Suivre l'état des examens",
                      "Imprimer les rapports"],
            "allowed": ROLE == "Opérateur", "target": "Analyse patient", "key": "role_operator",
        },
    ]

    for card in role_cards:
        with card["column"]:
            with st.container(key=card["ckey"]):
                uri = img_to_data_uri(card["image"])
                image_html = f"<div class='rc-img'><img src='{uri}' alt=''></div>" if uri else ""
                items_html = "".join(f"<div class='rc-item'><b>✓</b><span>{it}</span></div>" for it in card["items"])
                st.markdown(
                    f"<div class='rc-title'><span class='rc-ico'>{card['icon']}</span>{card['title']}</div>"
                    f"<div class='rc-body'>{image_html}<div class='rc-list'>{items_html}</div></div>",
                    unsafe_allow_html=True,
                )
                _, btn_col = st.columns([1.3, 1])
                with btn_col:
                    if card["allowed"]:
                        if st.button("Accéder  →", key=card["key"], use_container_width=True, type="primary"):
                            st.session_state["quick_page"] = card["target"]
                            st.rerun()
                    else:
                        st.button("Réservé", key=card["key"] + "_disabled",
                                  use_container_width=True, disabled=True)

    st.markdown("<div style='text-align:center;color:#91b5e7;font-size:10px;padding:6px'>PULMOVISION AI · VGG16 (Transfer Learning) · Grad-CAM explicatif · Validation médicale obligatoire</div>", unsafe_allow_html=True)

elif page == "Analyse patient":
    st.markdown("""
    <div class="hero">
      <div style="font-size:11px;font-weight:900;letter-spacing:2px;color:#65dfff">
        ADVANCED LUNG IMAGING · EXPLAINABLE AI
      </div>
      <h1>Centre d’analyse thoracique</h1>
      <p>Segmentation anatomique U-Net · Classification VGG16 · Visualisation Grad-CAM · Validation médicale</p>
    </div>
    """, unsafe_allow_html=True)

    vgg_path = find_model()
    unet_path = find_lung_model()
    model_col1, model_col2, model_col3 = st.columns(3)
    with model_col1:
        st.metric("Classificateur VGG16", "Disponible" if vgg_path else "Introuvable")
        st.caption(vgg_path.name if vgg_path else "RadiologyAI_VGG16.keras requis")
    with model_col2:
        st.metric("Segmentation U-Net", "Disponible" if unet_path else "Introuvable")
        st.caption(unet_path.name if unet_path else "PULMOVISION_UNET_VGG16.keras requis")
    with model_col3:
        st.metric("Workflow", "IA + médecin")
        st.caption("Validation médicale obligatoire")

    st.markdown("### 01 · Informations de l’examen")
    with st.form("new_exam_form", clear_on_submit=False):
        c1, c2, c3 = st.columns([1.2, 0.8, 1])
        with c1:
            patient_code = st.text_input("Code patient *", placeholder="Ex. PAT-2026-001")
        with c2:
            age = st.number_input("Âge", min_value=0, max_value=120, value=30)
        with c3:
            sex = st.selectbox("Sexe", ["Non renseigné", "Femme", "Homme"])
        uploaded = st.file_uploader(
            "Importer une radiographie thoracique",
            type=["png", "jpg", "jpeg"],
            help="Formats acceptés : PNG, JPG et JPEG."
        )
        submit = st.form_submit_button(
            "LANCER L’ANALYSE MULTI-MODÈLES",
            type="primary",
            use_container_width=True
        )

    if submit:
        if not patient_code.strip() or uploaded is None:
            st.error("Veuillez renseigner le code patient et importer une radiographie.")
        elif vgg_path is None:
            st.error("Modèle de classification introuvable. Ajoutez RadiologyAI_VGG16.keras à la racine du projet.")
        else:
            try:
                pil = Image.open(uploaded).convert("RGB")
                with st.spinner("Exécution de VGG16 et U-Net, génération de Grad-CAM..."):
                    label, confidence, error = predict_xray(pil)
                if error:
                    st.error(error)
                else:
                    buffer = io.BytesIO()
                    pil.save(buffer, format="JPEG", quality=94)
                    create_exam(
                        patient_code.strip(), int(age), sex, uploaded.name,
                        buffer.getvalue(), label, confidence
                    )
                    st.session_state["last_exam_result"] = (label, confidence, pil)
                    st.session_state.pop("unet_diagnostics", None)
                    st.success("Analyse terminée. L’examen attend une validation médicale.")
            except Exception as exc:
                st.error(f"Impossible de traiter cette image : {exc}")

    if "last_exam_result" in st.session_state:
        label, confidence, pil = st.session_state["last_exam_result"]
        st.markdown("---")
        st.markdown("### 02 · Laboratoire de visualisation multimodale")
        st.caption(
            "Quatre vues de la même radiographie : image source, masque U-Net "
            "avec nettoyage morphologique prudent, contour anatomique et carte "
            "Grad-CAM VGG16 lissée. Ces traitements visuels ne remplacent pas "
            "une évaluation sur des masques de référence."
        )

        original_224 = ImageOps.fit(
            pil.convert("RGB"), (224, 224), method=Image.Resampling.LANCZOS
        )
        mask_image = None
        segmentation_overlay = None
        segmentation_status = "Indisponible"
        gradcam_overlay = None
        cam_error = None

        # Le prétraitement doit reproduire celui du notebook d'entraînement.
        # Pour un encodeur VGG16, preprocess_input est une hypothèse de départ,
        # mais elle doit être confirmée avant toute utilisation clinique.
        # Prétraitement verrouillé sur le pipeline réellement utilisé dans le notebook.
        # U-Net : RGB 256x256, resize direct, float32 / 255.0.
        unet_preprocess_mode = "zero_one"
        st.info(
            "Prétraitement U-Net appliqué : RGB 256 × 256, redimensionnement direct, "
            "normalisation [0,1] par division par 255 — conforme au notebook d'entraînement."
        )

        # Le modèle est interrogé avec le prétraitement sélectionné ; aucun masque
        # artificiel n'est affiché si les probabilités ne permettent pas une segmentation.
        try:
            unet_path = find_lung_model()
            if unet_path is not None:
                unet_model = load_lung_unet(str(unet_path))
                mask, unet_diagnostics = predict_lung_mask(
                    pil,
                    unet_model,
                    output_size=(224, 224),
                    threshold=0.5,
                    return_details=True,
                    preprocess_mode=unet_preprocess_mode,
                )
                st.session_state["unet_diagnostics"] = unet_diagnostics
                mask_image = Image.fromarray((mask * 255).astype(np.uint8), mode="L")
                base = np.asarray(original_224, dtype=np.float32)
                alpha = (mask[..., None] * 0.30).astype(np.float32)
                cyan = np.zeros_like(base)
                cyan[..., 1] = 205
                cyan[..., 2] = 245
                overlay_array = base * (1.0 - alpha) + cyan * alpha

                # Contour fin pour mieux lire les limites du masque.
                try:
                    import cv2
                    boundary = cv2.morphologyEx(
                        mask.astype(np.uint8),
                        cv2.MORPH_GRADIENT,
                        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
                    ) > 0
                    overlay_array[boundary] = (
                        0.20 * overlay_array[boundary] + 0.80 * np.array([235, 250, 255])
                    )
                except ImportError:
                    pass

                segmentation_overlay = Image.fromarray(
                    np.clip(overlay_array, 0, 255).astype(np.uint8)
                )
                segmentation_status = "U-Net chargé"
        except Exception as exc:
            st.warning(f"Segmentation U-Net indisponible : {exc}")
            st.session_state["unet_diagnostics"] = {"error": str(exc)}

        diagnostics = st.session_state.get("unet_diagnostics", {})
        if diagnostics:
            with st.expander("Diagnostic technique U-Net"):
                if "error" in diagnostics:
                    st.error(diagnostics["error"])
                else:
                    st.json(diagnostics)

        # Grad-CAM explique les activations de VGG16 ; ce n'est pas un masque de lésion.
        try:
            target_class = "PNEUMONIA" if label == "PNEUMONIA" else "NORMAL"
            _, gradcam_overlay, _, cam_segmentation_status = create_lung_gradcam(
                pil, target_class, style="precis",
                unet_preprocess_mode=unet_preprocess_mode
            )
            if cam_segmentation_status == "U-Net":
                segmentation_status = "U-Net chargé"
            elif segmentation_status == "Indisponible":
                segmentation_status = "U-Net indisponible (Grad-CAM indépendant)"
        except Exception as exc:
            cam_error = str(exc)

        v1, v2 = st.columns(2, gap="large")
        with v1:
            with st.container(border=True):
                st.markdown("**A · Radiographie originale**")
                display_pulmo_image(original_224)
                st.caption("Image source adaptée au format du classificateur.")
        with v2:
            with st.container(border=True):
                st.markdown("**B · Masque de segmentation U-Net**")
                if mask_image is not None:
                    display_pulmo_image(mask_image)
                    st.caption("Blanc : pixels inclus dans le masque prédit ; noir : arrière-plan.")
                else:
                    st.warning("Masque indisponible. Vérifiez le modèle U-Net et son format d’entrée.")

        v3, v4 = st.columns(2, gap="large")
        with v3:
            with st.container(border=True):
                st.markdown("**C · Segmentation superposée**")
                if segmentation_overlay is not None:
                    display_pulmo_image(segmentation_overlay)
                    st.caption("Masque U-Net nettoyé et contour fin superposés à la radiographie ; qualité anatomique à confirmer.")
                else:
                    st.info("Disponible après chargement correct du modèle U-Net.")
        with v4:
            with st.container(border=True):
                st.markdown("**D · Grad-CAM – Explication VGG16**")
                if gradcam_overlay is not None:
                    display_pulmo_image(gradcam_overlay)
                    st.caption(
                        "Carte d'activation VGG16 lissée et limitée au champ pulmonaire "
                        "estimé ; elle explique la prédiction et ne confirme aucune lésion."
                    )
                else:
                    st.warning(f"Grad-CAM indisponible : {cam_error or 'Erreur inconnue'}")

        st.markdown("### 03 · Résultat algorithmique")
        r1, r2, r3 = st.columns(3)
        with r1:
            st.metric("Classe prédite par VGG16", "PNEUMONIE" if label == "PNEUMONIA" else "NORMAL")
        with r2:
            st.metric("Confiance indicative", f"{confidence * 100:.1f}%")
        with r3:
            st.metric("Segmentation", "U-Net exploitable" if mask_image is not None else "Indisponible")

        export_cols = st.columns(3)
        with export_cols[0]:
            b = io.BytesIO()
            original_224.save(b, format="PNG")
            st.download_button(
                "Télécharger l’original", data=b.getvalue(),
                file_name="radiographie_originale.png", mime="image/png",
                use_container_width=True
            )
        with export_cols[1]:
            if mask_image is not None:
                b = io.BytesIO()
                mask_image.save(b, format="PNG")
                st.download_button(
                    "Télécharger le masque U-Net", data=b.getvalue(),
                    file_name="masque_segmentation_unet.png", mime="image/png",
                    use_container_width=True
                )
        with export_cols[2]:
            if gradcam_overlay is not None:
                b = io.BytesIO()
                gradcam_overlay.save(b, format="PNG")
                st.download_button(
                    "Télécharger Grad-CAM", data=b.getvalue(),
                    file_name="visualisation_gradcam.png", mime="image/png",
                    use_container_width=True
                )

        st.warning(
            "AIDE À LA DÉCISION UNIQUEMENT — la prédiction VGG16 et la carte Grad-CAM "
            "ne constituent pas un diagnostic médical. U-Net segmente les régions pulmonaires "
            "et ne détecte pas à lui seul une pneumonie. Une interprétation et une validation "
            "par un médecin radiologue sont indispensables."
        )

elif page == "Validation médicale":
    if not can_validate():
        st.error("Accès réservé au rôle Radiologue / Médecin.")
        st.stop()

    st.title("🛡️ Validation médicale")
    st.caption("Le médecin examine séparément l'image, la segmentation U-Net et l'explication Grad-CAM avant de consigner sa décision.")

    rows = get_exams("WHERE status='À valider'")
    if not rows:
        st.success("Aucune analyse en attente.")

    for r in rows:
        with st.expander(
            f"RA-{r['id']:04d} · {r['patient_code']} · {r['ai_result']} · {r['created_at'][:16]}",
            expanded=False
        ):
            im = image_from_blob(r["image_blob"])
            col1, col2 = st.columns([1.55, 1], gap="large")

            with col1:
                st.markdown("#### Imagerie de l'examen")
                if im is None:
                    st.error("L'image originale de cet examen est indisponible.")
                else:
                    # Trois vues distinctes : original, masque U-Net, Grad-CAM.
                    img_a, img_b = st.columns(2, gap="medium")
                    with img_a:
                        st.markdown("**Radiographie originale**")
                        display_pulmo_image(im)

                    with img_b:
                        st.markdown("**Explication Grad-CAM VGG16**")
                        try:
                            target_class = (
                                "PNEUMONIA"
                                if r["ai_result"] == "PNEUMONIA"
                                else "NORMAL"
                            )
                            _, overlay_cam, _, cam_status = create_lung_gradcam(
                                im, target_class, style="precis",
                                unet_preprocess_mode="zero_one"
                            )
                            display_pulmo_image(overlay_cam)
                            st.caption(
                                "Carte d'activation liée à la prédiction VGG16. "
                                "Elle ne constitue pas une preuve de lésion."
                            )
                        except Exception as cam_error:
                            st.warning(f"Grad-CAM indisponible : {cam_error}")

                    st.markdown("**Segmentation anatomique U-Net**")
                    try:
                        unet_path_validation = find_lung_model()
                        if unet_path_validation is None:
                            st.warning("Modèle U-Net introuvable : masque non disponible.")
                        else:
                            unet_validation = load_lung_unet(str(unet_path_validation))
                            validation_mask, validation_diag = predict_lung_mask(
                                im,
                                unet_validation,
                                output_size=(224, 224),
                                threshold=0.5,
                                return_details=True,
                                preprocess_mode="zero_one"
                            )
                            mask_preview = Image.fromarray(
                                (validation_mask * 255).astype(np.uint8), mode="L"
                            )
                            original_preview = ImageOps.fit(
                                im.convert("RGB"), (224, 224),
                                method=Image.Resampling.LANCZOS
                            )
                            base = np.asarray(original_preview, dtype=np.float32)
                            alpha = (validation_mask[..., None] * 0.30).astype(np.float32)
                            cyan = np.zeros_like(base)
                            cyan[..., 1] = 205
                            cyan[..., 2] = 245
                            overlay_array = base * (1.0 - alpha) + cyan * alpha

                            try:
                                import cv2
                                boundary = cv2.morphologyEx(
                                    validation_mask.astype(np.uint8),
                                    cv2.MORPH_GRADIENT,
                                    cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
                                ) > 0
                                overlay_array[boundary] = (
                                    0.20 * overlay_array[boundary]
                                    + 0.80 * np.array([235, 250, 255])
                                )
                            except ImportError:
                                pass

                            overlay_preview = Image.fromarray(
                                np.clip(overlay_array, 0, 255).astype(np.uint8)
                            )
                            mask_col, overlay_col = st.columns(2, gap="medium")
                            with mask_col:
                                st.caption("Masque binaire prédit")
                                display_pulmo_image(mask_preview)
                            with overlay_col:
                                st.caption("Masque superposé à la radiographie")
                                display_pulmo_image(overlay_preview)

                            st.caption(
                                f"Couverture du masque après post-traitement : "
                                f"{validation_diag.get('coverage', 0) * 100:.1f}% "
                                "des pixels. Cette mesure n'est pas un score Dice "
                                "et ne valide pas l'exactitude anatomique."
                            )
                    except Exception as unet_error:
                        st.warning(f"Segmentation U-Net indisponible : {unet_error}")

                    with st.expander("Diagnostic technique des modèles"):
                        st.write(f"Résultat VGG16 enregistré : **{r['ai_result']}**")
                        st.write(
                            "Score VGG16 enregistré : "
                            f"**{(r['probability'] or 0) * 100:.1f}%**"
                        )
                        st.caption(
                            "Le score du classificateur n'est pas une probabilité "
                            "clinique calibrée. La carte Grad-CAM explique une "
                            "contribution du modèle, pas une lésion confirmée."
                        )

            with col2:
                st.markdown("#### Résultat algorithmique")
                st.write(f"**Résultat IA :** {r['ai_result'] or 'Non disponible'}")
                st.write(
                    f"**Score VGG16 :** {(r['probability'] or 0) * 100:.1f}%"
                )
                st.caption(
                    "Résultat algorithmique indicatif, à interpréter avec l'image "
                    "et le contexte clinique."
                )

                st.markdown("#### Conclusion du médecin")
                corrected = st.selectbox(
                    "Conclusion médicale *",
                    ["— Sélectionner une conclusion —", "NORMAL", "PNEUMONIA", "Indéterminé"],
                    index=0,
                    key=f"corr_v2_{r['id']}"
                )
                observations = st.text_area(
                    "Observations anatomiques",
                    key=f"anatomy_v2_{r['id']}",
                    placeholder=(
                        "Décrire les observations radiologiques pertinentes, "
                        "les limites de l'image ou les éléments à contrôler..."
                    ),
                    height=110
                )
                comment = st.text_area(
                    "Commentaire du médecin",
                    key=f"comment_v2_{r['id']}",
                    placeholder="Ajouter le commentaire ou la justification médicale...",
                    height=100
                )
                action = st.radio(
                    "Décision sur l'examen",
                    ["Valider", "À revoir", "Rejeter"],
                    index=1,
                    horizontal=True,
                    key=f"action_v2_{r['id']}"
                )
                confirm_review = st.checkbox(
                    "Je confirme avoir examiné personnellement les images et les informations de cet examen.",
                    key=f"confirm_v2_{r['id']}"
                )

                if st.button(
                    "Enregistrer la décision médicale",
                    key=f"save_v2_{r['id']}",
                    type="primary",
                    use_container_width=True
                ):
                    if corrected == "— Sélectionner une conclusion —":
                        st.error("Veuillez sélectionner une conclusion médicale avant de continuer.")
                    elif not confirm_review:
                        st.error("Veuillez confirmer l'examen personnel des images.")
                    else:
                        status = {
                            "Valider": "Validé",
                            "À revoir": "À revoir",
                            "Rejeter": "Rejeté"
                        }[action]

                        # Le schéma existant possède un seul champ doctor_comment.
                        # On y conserve les observations et le commentaire avec des libellés.
                        stored_comment_parts = []
                        if observations.strip():
                            stored_comment_parts.append(
                                "OBSERVATIONS ANATOMIQUES :\n" + observations.strip()
                            )
                        if comment.strip():
                            stored_comment_parts.append(
                                "COMMENTAIRE DU MÉDECIN :\n" + comment.strip()
                            )
                        stored_comment = "\n\n".join(stored_comment_parts)

                        with db() as con:
                            con.execute(
                                """UPDATE exams
                                   SET status=?, doctor_comment=?, corrected_result=?,
                                       validated_by=?, validated_at=?
                                   WHERE id=?""",
                                (
                                    status,
                                    stored_comment,
                                    corrected,
                                    USER["id"],
                                    datetime.now().isoformat(timespec="seconds"),
                                    r["id"]
                                )
                            )
                        audit(
                            "Validation médicale",
                            f"RA-{r['id']} : {status} / {corrected}"
                        )
                        st.success("Décision médicale enregistrée.")
                        st.rerun()

elif page == "Galerie":
    st.title("🖼️ Galerie des radiographies")
    if ROLE == "Opérateur":
        rows = get_exams("WHERE created_by=?", (USER["id"],))
    elif ROLE == "Radiologue / Médecin":
        rows = get_exams()
    else:
        rows = []
    if not rows:
        st.info("Aucune image enregistrée.")
    else:
        search = st.text_input("Rechercher par code patient")
        filtered = [r for r in rows if search.lower() in r["patient_code"].lower()]
        for r in filtered:
            with st.expander(f"{r['patient_code']} · {r['ai_result']} · {r['status']}"):
                im = image_from_blob(r["image_blob"])
                if im: st.image(im, width=480)
                st.write(f"Statut : {r['status']} | Créé le : {r['created_at'][:16]}")

elif page == "Performance":
    st.title("📊 Performance de la plateforme")
    rows = get_exams("WHERE created_by=?", (USER["id"],)) if ROLE == "Opérateur" else get_exams()
    if rows:
        df = pd.DataFrame([dict(r) for r in rows])
        c1, c2 = st.columns(2)
        with c1:
            st.subheader("Répartition des résultats IA")
            st.bar_chart(df["ai_result"].fillna("Inconnu").value_counts())
        with c2:
            st.subheader("Statut des examens")
            st.bar_chart(df["status"].value_counts())
        st.metric("Nombre total d'examens", len(df))
        st.caption("Ces statistiques décrivent l'activité enregistrée, pas la performance clinique du modèle.")
    else:
        st.info("Les graphiques apparaîtront après les premières analyses.")

elif page == "Dossiers & rapports":
    if not (can_medical_records() or is_admin()):
        st.error("Accès réservé aux médecins habilités et administrateurs.")
        st.stop()
    st.title("📁 Dossiers médicaux & rapports")
    rows = get_exams()
    if rows:
        df = exam_dataframe(rows)
        st.dataframe(df, use_container_width=True, hide_index=True)
        selected = st.selectbox("Choisir un examen", [r["id"] for r in rows],
                                format_func=lambda x: f"RA-{x:04d} · {next(r['patient_code'] for r in rows if r['id']==x)}")
        r = next(r for r in rows if r["id"] == selected)
        st.markdown("#### Détail du dossier")
        col1, col2 = st.columns(2)
        with col1:
            im = image_from_blob(r["image_blob"])
            if im: st.image(im, use_container_width=True)
        with col2:
            st.write(f"**Patient :** {r['patient_code']}")
            st.write(f"**Résultat IA :** {r['ai_result']}")
            st.write(f"**Conclusion médicale :** {r['corrected_result'] or 'Non renseignée'}")
            st.write(f"**Statut :** {r['status']}")
            st.write(f"**Commentaire :** {r['doctor_comment'] or 'Aucun'}")
            if r["status"] == "Validé":
                try:
                    pdf_bytes = build_medical_pdf(r)
                    st.download_button(
                        "📄 Télécharger le rapport médical PDF",
                        data=pdf_bytes,
                        file_name=f"PULMOVISION AI_Rapport_RA_{r['id']:04d}.pdf",
                        mime="application/pdf",
                        type="primary",
                    )
                except Exception as pdf_error:
                    st.error(f"Impossible de générer le PDF : {pdf_error}")
            else:
                st.info("Le rapport PDF sera disponible après validation par le médecin.")
    else:
        st.info("Aucun dossier disponible.")

elif page == "Historique médical":
    if not (can_medical_records() or is_admin()):
        st.error("Accès réservé aux médecins habilités et administrateurs.")
        st.stop()
    st.title("🕘 Historique médical")
    rows = get_exams()
    if rows:
        st.dataframe(exam_dataframe(rows), use_container_width=True, hide_index=True)
    else:
        st.info("Aucun historique disponible.")

elif page == "Utilisateurs":
    if not is_admin():
        st.error("Accès réservé à l'administrateur.")
        st.stop()
    st.title("👥 Gestion des utilisateurs")
    st.subheader("Créer un compte")
    with st.form("create_user"):
        c1,c2 = st.columns(2)
        with c1:
            new_username = st.text_input("Identifiant")
            full_name = st.text_input("Nom complet")
        with c2:
            new_role = st.selectbox("Rôle", ROLES)
            new_password = st.text_input("Mot de passe temporaire", type="password")
        create = st.form_submit_button("Créer l'utilisateur", type="primary")
    if create:
        if not new_username.strip() or not full_name.strip() or len(new_password) < 10:
            st.error("Renseignez tous les champs. Le mot de passe doit contenir au moins 10 caractères.")
        else:
            try:
                with db() as con:
                    con.execute("INSERT INTO users(username,full_name,role,password_hash,active,created_at) VALUES(?,?,?,?,1,?)",
                        (new_username.strip(),full_name.strip(),new_role,hash_password(new_password),datetime.now().isoformat(timespec="seconds")))
                audit("Création utilisateur", f"{new_username} / {new_role}")
                st.success("Compte créé.")
                st.rerun()
            except sqlite3.IntegrityError:
                st.error("Cet identifiant existe déjà.")
    st.subheader("Comptes existants")
    users = all_users()
    st.dataframe(users, use_container_width=True, hide_index=True)
    st.caption("Pour désactiver ou réactiver un compte, sélectionnez son identifiant ci-dessous.")
    if not users.empty:
        uid = st.selectbox("Utilisateur", users["id"].tolist())
        selected_user = users[users["id"] == uid].iloc[0]
        new_active = st.toggle("Compte actif", value=bool(selected_user["active"]), key=f"active_{uid}")
        if st.button("Enregistrer le statut"):
            with db() as con:
                con.execute("UPDATE users SET active=? WHERE id=?", (int(new_active), int(uid)))
            audit("Modification utilisateur", f"ID {uid} actif={new_active}")
            st.success("Statut mis à jour.")
            st.rerun()

elif page == "Journal d'audit":
    if not is_admin():
        st.error("Accès réservé à l'administrateur.")
        st.stop()
    st.title("🧾 Journal d'audit")
    with db() as con:
        logs = pd.read_sql_query("SELECT username,action,details,created_at FROM audit ORDER BY id DESC LIMIT 500", con)
    st.dataframe(logs, use_container_width=True, hide_index=True)

elif page == "Paramètres":
    if not is_admin():
        st.error("Accès réservé à l'administrateur.")
        st.stop()
    st.title("⚙️ Paramètres de la plateforme")
    st.write("**Base de données :** SQLite locale")
    model_path = find_model()
    st.write(f"**Classificateur VGG16 :** {model_path.name if model_path else 'Non installé'}")
    lung_path = find_lung_model()
    st.write(f"**Segmentation U-Net :** {lung_path.name if lung_path else 'Non installé'}")
    st.write("**Classification :** le modèle chargé détermine les dimensions et la sortie réelles.")
    if lung_path:
        try:
            unet_for_info = load_lung_unet(str(lung_path))
            st.write(f"**Entrée U-Net réelle :** {unet_for_info.input_shape}")
            st.write(f"**Sortie U-Net réelle :** {unet_for_info.output_shape}")
            expected_in = (None, 256, 256, 3)
            expected_out = (None, 256, 256, 1)
            if tuple(unet_for_info.input_shape) != expected_in:
                st.error(
                    f"Attention : entrée U-Net différente du notebook : "
                    f"{unet_for_info.input_shape} (attendu {expected_in})."
                )
            if tuple(unet_for_info.output_shape) != expected_out:
                st.error(
                    f"Attention : sortie U-Net différente du notebook : "
                    f"{unet_for_info.output_shape} (attendu {expected_out})."
                )
        except Exception as model_info_error:
            st.error(f"Impossible d'inspecter le modèle U-Net : {model_info_error}")
    st.warning(
        "Le prétraitement U-Net doit être identique à celui du notebook d'entraînement. "
        "Le choix VGG16 preprocess_input n'est pas une validation du modèle."
    )
    st.warning("Avant déploiement hospitalier, remplacez SQLite local par une base sécurisée, activez HTTPS/MFA et configurez les sauvegardes.")

# --------------------------- FOOTER ---------------------------
st.divider()
st.caption("PULMOVISION AI · Aide à la décision radiologique · Une sortie IA ne remplace jamais l'interprétation et la validation d'un professionnel de santé.")
