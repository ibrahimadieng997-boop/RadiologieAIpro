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

# import pulmovision as V
# from integration import render_clinical_viz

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
#     APP_DIR / "RadiologyAI_VGG16(3).keras",
# ]
# LUNG_MODEL_CANDIDATES = [
#     APP_DIR / "PULMOVISION_UNET_VGG16.keras",
#     APP_DIR / "artifacts" / "PULMOVISION_UNET_VGG16.keras",
#     APP_DIR / "artifacts" / "lung_unet_vgg16.keras",
#     APP_DIR / "lung_unet_vgg16.keras",
#     APP_DIR / "artifacts" / "lung_unet.keras",
#     APP_DIR / "lung_unet.keras",
#     APP_DIR / "PULMOVISION_UNET_VGG16(2).keras",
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


# def display_pil_image(img, caption=None):
#     """Affiche une image PIL en Base64, sans URL média Streamlit."""
#     if img is None:
#         st.warning("Image indisponible.")
#         return
#     buffer = io.BytesIO()
#     image = img if isinstance(img, Image.Image) else Image.fromarray(np.asarray(img))
#     image.save(buffer, format="PNG", optimize=True)
#     encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
#     st.markdown(
#         f"<img src='data:image/png;base64,{encoded}' "
#         "style='display:block;width:100%;height:auto;object-fit:contain;"
#         "border-radius:10px;background:#020916;margin:0 auto;' "
#         "alt='Image de radiologie'>",
#         unsafe_allow_html=True
#     )
#     if caption:
#         st.caption(caption)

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


# @st.cache_resource(show_spinner="Préparation du modèle Grad-CAM multi-échelle...")
# def get_pulmovision_grad_model(model_path: str):
#     """Construit une seule fois le modèle intermédiaire LayerCAM de VGG16."""
#     return V.build_gradcam_model(load_model(model_path))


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
#         resized = pil_image.convert("RGB").resize((width, height))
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
#         "foreground_channel": foreground_channel if pred.ndim == 3 and pred.shape[-1] == 2 else None,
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
#     pil_image, target_class="PNEUMONIA", style="precis",
#     unet_preprocess_mode="zero_one"
# ):
#     """LayerCAM multi-échelle VGG16, sans décalage circulaire ni masque inventé."""
#     import tensorflow as tf

#     model_path = find_model()
#     if model_path is None:
#         raise FileNotFoundError("Modèle VGG16 introuvable.")

#     grad_model = load_multi_grad_model(str(model_path))
#     input_array, original = prepare_vgg_input(pil_image)
#     x = tf.convert_to_tensor(input_array)
#     eps = tf.keras.backend.epsilon()

#     # Une seule passe conserve exactement le repère spatial de l'image.
#     with tf.GradientTape() as tape:
#         c3, c4, c5, out = grad_model(x, training=False)
#         n_outputs = int(out.shape[-1])
#         if n_outputs == 1:
#             p_pneumonia = tf.clip_by_value(out[:, 0], eps, 1.0 - eps)
#             score = (tf.math.log(p_pneumonia) if target_class == "PNEUMONIA"
#                      else tf.math.log(1.0 - p_pneumonia))
#         elif n_outputs == 2:
#             class_index = 1 if target_class == "PNEUMONIA" else 0
#             p_class = tf.clip_by_value(out[:, class_index], eps, 1.0)
#             p_pneumonia = out[:, 1]
#             score = tf.math.log(p_class)
#         else:
#             raise ValueError("Le modèle doit avoir une sortie sigmoid ou softmax à 2 classes.")

#     acts = [c3, c4, c5]
#     grads = tape.gradient(score, acts)
#     if any(g is None for g in grads):
#         raise ValueError("Gradients indisponibles pour une couche convolutionnelle.")

#     cam = np.zeros((224, 224), dtype=np.float32)
#     for act, grad, weight in zip(acts, grads, [0.25, 0.35, 0.40]):
#         local = tf.nn.relu(tf.reduce_sum(tf.nn.relu(grad) * act, axis=-1))[0].numpy()
#         cam += weight * _resize_float(_norm01(local), 224)

#     heat = _norm01(cam)
#     heat_img = Image.fromarray(np.uint8(np.clip(heat, 0, 1) * 255))
#     heat = np.asarray(
#         heat_img.filter(ImageFilter.GaussianBlur(radius=2.2 if style == "precis" else 3.5)),
#         dtype=np.float32
#     ) / 255.0

#     # Restreindre la carte au masque U-Net seulement si le modèle produit
#     # réellement un masque exploitable. Aucun masque elliptique de substitution.
#     segmentation_status = "Grad-CAM non restreint : U-Net indisponible"
#     lung_mask = None
#     lung_path = find_lung_model()
#     if lung_path is not None:
#         try:
#             lung_model = load_lung_unet(str(lung_path))
#             # Prédire le masque dans les coordonnées de l'image source, puis
#             # appliquer exactement le même ImageOps.fit que le prétraitement VGG16.
#             source_mask = predict_lung_mask(
#                 pil_image, lung_model,
#                 output_size=(pil_image.width, pil_image.height),
#                 threshold=0.5, preprocess_mode=unet_preprocess_mode
#             )
#             mask_pil = Image.fromarray((source_mask > 0.5).astype(np.uint8) * 255, mode="L")
#             mask_vgg = ImageOps.fit(
#                 mask_pil, (224, 224), method=Image.Resampling.NEAREST
#             )
#             lung_mask = (np.asarray(mask_vgg, dtype=np.uint8) > 0).astype(np.float32)
#             if float(np.mean(lung_mask)) < 0.01:
#                 raise ValueError("Masque U-Net vide.")
#             segmentation_status = "Grad-CAM limité au masque U-Net prédit, recalé au cadrage VGG16"
#         except Exception as exc:
#             lung_mask = None
#             segmentation_status = f"Grad-CAM non restreint : U-Net non exploitable ({str(exc)[:120]})"

#     inside = lung_mask > 0.5 if lung_mask is not None else np.ones_like(heat, dtype=bool)
#     if lung_mask is not None:
#         heat *= inside.astype(np.float32)
#     vals = heat[inside]
#     if vals.size == 0 or float(vals.max()) <= 1e-8:
#         raise ValueError("Carte d'activation vide pour cette image.")

#     low, high = float(np.percentile(vals, 45)), float(np.percentile(vals, 99.5))
#     heat = np.clip((heat - low) / max(high - low, 1e-6), 0, 1) ** 1.15

#     palette = np.array([
#         [0, 40, 180], [0, 100, 255], [0, 205, 255],
#         [30, 225, 135], [255, 235, 0], [255, 125, 0], [205, 0, 20]
#     ], dtype=np.float32)
#     scaled = heat * (len(palette) - 1)
#     i0 = np.floor(scaled).astype(np.int32)
#     i1 = np.minimum(i0 + 1, len(palette) - 1)
#     frac = (scaled - i0)[..., None]
#     color_map = palette[i0] * (1 - frac) + palette[i1] * frac

#     alpha = (np.clip((heat - 0.12) / 0.55, 0, 1) ** 1.15 * 0.72)[..., None]
#     base = np.asarray(original.convert("RGB"), dtype=np.float32)
#     overlay = base * (1 - alpha) + color_map * alpha

#     hot = (heat >= 0.62) & inside
#     hot_img = Image.fromarray(hot.astype(np.uint8) * 255)
#     edge = (
#         np.asarray(hot_img.filter(ImageFilter.MaxFilter(5)), dtype=np.int16)
#         - np.asarray(hot_img.filter(ImageFilter.MinFilter(3)), dtype=np.int16)
#     ) > 0
#     if style == "precis":
#         overlay[edge] = 0.12 * overlay[edge] + 0.88 * np.array([255, 255, 255], dtype=np.float32)

#     probability = float(p_pneumonia.numpy().reshape(-1)[0])
#     info = None
#     if hot.any():
#         yy, xx = np.nonzero(hot)
#         weights = heat[yy, xx]
#         cy = float(np.average(yy, weights=weights))
#         rows = np.where(inside.any(axis=1))[0]
#         rel_y = ((cy - rows.min()) / max(float(rows.max() - rows.min()), 1.0)) if rows.size else 0.5
#         level = "tiers supérieur" if rel_y < 1/3 else "tiers moyen" if rel_y < 2/3 else "tiers inférieur"
#         info = {
#             "zone": f"Activations principales : {level}",
#             "area": 100.0 * float(hot.sum()) / max(float(inside.sum()), 1.0),
#             "cx": float(np.average(xx, weights=weights)), "cy": cy
#         }
#     st.session_state["cam_info"] = info
#     return original, Image.fromarray(np.clip(overlay, 0, 255).astype(np.uint8)), probability, segmentation_status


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
#         with st.container(border=True):
#             st.subheader("Parcours d’analyse")
#         for n, title, sub in [("1","Importation","Image thoracique"),("2","Prétraitement","224 × 224"),("3","Prédiction","VGG16"),("4","Explication","Grad-CAM"),("5","Validation","Médecin")]:
#             st.markdown(f"<div style='padding:8px 2px;border-bottom:1px solid #173b6c'><span style='color:#42e5a7;font-weight:900'>{n}</span> &nbsp;<b style='color:#f4f8ff;font-size:11px'>{title}</b><br><span style='color:#9dbde8;font-size:10px;margin-left:22px'>{sub}</span></div>", unsafe_allow_html=True)
#         if st.button("▶ Nouvelle analyse", type="primary", use_container_width=True):
#             st.session_state["quick_page"] = "Analyse patient"
#             st.rerun()

#     with center:
#         with st.container(border=True):
#             st.subheader("🩻 Radiographie originale & localisation Grad-CAM")
#         if latest:
#             im = image_from_blob(latest["image_blob"])
#             if im:
#                 try:
#                     cache_key = f"home_{latest['id']}"
#                     report = st.session_state.get(f"pulmovision_result_{cache_key}")
#                     if report is None:
#                         clf_path = find_model()
#                         if clf_path is None:
#                             raise FileNotFoundError("Modèle VGG16 introuvable.")
#                         lung_path = find_lung_model()
#                         unet = load_lung_unet(str(lung_path)) if lung_path else None
#                         report = V.analyze(
#                             im, load_model(str(clf_path)), unet,
#                             get_pulmovision_grad_model(str(clf_path)),
#                         )
#                         st.session_state[f"pulmovision_result_{cache_key}"] = report
#                     st.image(V.figure_hero(report, width_px=1600), use_container_width=True)
#                     if report.get("seg_warn"):
#                         st.caption(report["seg_warn"])
#                 except Exception as exc:
#                     st.warning(f"Grad-CAM indisponible : {exc}")
#                     st.image(im, use_container_width=True)
#                 st.caption(f"Examen RA-{latest['id']:04d} · Patient {latest['patient_code']} · {latest['created_at'][:16].replace('T',' ')}")
#             else:
#                 st.warning("L’image de cet examen ne peut pas être affichée.")
#         else:
#             st.markdown("<div style='padding:42px 8px;text-align:center;border:1px dashed #2867a8;border-radius:12px;background:#071a38;color:#b8d4ff'>🩻<br><br><b>Aucune radiographie enregistrée</b><br><span style='font-size:11px'>L’image et sa carte Grad-CAM apparaîtront après la première analyse.</span></div>", unsafe_allow_html=True)
 
#     with right:
#         with st.container(border=True):
#             st.subheader("Résultat de l’analyse IA")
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
#         if st.button("🩺 Soumettre au médecin", use_container_width=True):
#             st.session_state["quick_page"] = "Validation médicale"
#             st.rerun()

#     # ---------- CARTES DES TROIS ESPACES PROFESSIONNELS (style maquette) ----------
#     # Chaque carte = un st.container Streamlit avec son contenu HTML autonome,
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
#             with st.container():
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
#                     st.session_state["last_patient_code"] = patient_code.strip()
#                     st.session_state["last_exam_cache_key"] = f"new_{datetime.now().strftime('%Y%m%d%H%M%S%f')}"
#                     st.session_state.pop("unet_diagnostics", None)
#                     st.session_state.pop("pulmovision_last_result", None)
#                     st.session_state.pop("pulmovision_gif_last", None)
#                     st.success("Analyse terminée. L’examen attend une validation médicale.")
#             except Exception as exc:
#                 st.error(f"Impossible de traiter cette image : {exc}")


#     if "last_exam_result" in st.session_state:
#         label, confidence, pil = st.session_state["last_exam_result"]
#         st.markdown("---")
#         st.markdown("### 02 · Laboratoire de visualisation multimodale PULMOVISION")
#         st.caption(
#             "Radiographie originale, segmentation pulmonaire U-Net, LayerCAM multi-échelle "
#             "recalé dans l’image et quantification des six zones anatomiques."
#         )
#         cache_key = st.session_state.get("last_exam_cache_key", "last")
#         meta = {
#             "patient": st.session_state.get("last_patient_code", ""),
#             "exam": "Nouvelle analyse",
#             "date": datetime.now().strftime("%d/%m/%Y %H:%M"),
#         }
#         render_clinical_viz(
#             pil,
#             cache_key=cache_key,
#             meta=meta,
#             with_downloads=True,
#             st_module=st,
#             viz_module=V,
#             find_model_fn=find_model,
#             find_lung_model_fn=find_lung_model,
#             load_model_fn=load_model,
#             load_lung_unet_fn=load_lung_unet,
#             grad_model_fn=get_pulmovision_grad_model,
#         )

#         st.markdown("### 03 · Résultat algorithmique")
#         visual_result = st.session_state.get(f"pulmovision_result_{cache_key}", {})
#         scores = visual_result.get("class_scores", {})
#         r1, r2, r3 = st.columns(3)
#         with r1:
#             st.metric("Classe prédite VGG16", "PNEUMONIE" if label == "PNEUMONIA" else "NORMAL")
#         with r2:
#             st.metric("Score du modèle", f"{confidence * 100:.1f}%")
#         with r3:
#             qc = visual_result.get("segmentation_qc", {})
#             st.metric("Surface segmentée", f"{qc.get('lung_coverage_pct', 0):.1f} %")
#         if scores:
#             st.markdown("#### Comparaison des classes")
#             score_a, score_b = st.columns(2)
#             score_a.metric("NORMAL", f"{scores.get('NORMAL', 0) * 100:.1f} %")
#             score_b.metric("PNEUMONIA", f"{scores.get('PNEUMONIA', 0) * 100:.1f} %")
#         if visual_result:
#             qc = visual_result.get("segmentation_qc", {})
#             st.markdown("#### Contrôle anatomique")
#             q1, q2, q3 = st.columns(3)
#             q1.metric("Ratio surface D/G", f"{qc.get('right_left_ratio', 0):.2f}")
#             q2.metric("Champ analysé", f"{visual_result.get('seen', 0) * 100:.1f} %")
#             q3.metric("Source du masque", visual_result.get("seg_source", "Non disponible"))
#             st.info(
#                 "Dice et IoU ne sont pas calculables sans masque de référence annoté. "
#                 "Les indicateurs ci-dessus contrôlent la géométrie, pas l'exactitude clinique."
#             )

#         st.warning(
#             "AIDE À LA DÉCISION UNIQUEMENT — le score VGG16 n’est pas une probabilité clinique calibrée. "
#             "Grad-CAM/LayerCAM indique les contributions relatives du modèle, pas une lésion confirmée. "
#             "La segmentation U-Net doit être contrôlée. Toute conclusion relève du médecin radiologue."
#         )




# elif page == "Validation médicale":
#     if not can_validate():
#         st.error("Accès réservé au rôle Radiologue / Médecin.")
#         st.stop()

#     st.title("🛡️ Validation médicale")
#     st.caption(
#         "Le radiologue compare la radiographie originale, le masque U-Net "
#         "et la carte d’activation VGG16 avant de consigner sa décision."
#     )
#     rows = get_exams("WHERE status='À valider'")
#     if not rows:
#         st.success("Aucune analyse en attente.")

#     for r in rows:
#         with st.expander(
#             f"RA-{r['id']:04d} · {r['patient_code']} · {r['ai_result']} · {r['created_at'][:16]}",
#             expanded=False
#         ):
#             im = image_from_blob(r["image_blob"])
#             col1, col2 = st.columns([1.55, 1], gap="large")

#             with col1:
#                 st.markdown("#### Imagerie de l’examen")
#                 if im is None:
#                     st.error("Radiographie originale indisponible.")
#                 else:
#                     # Originale et masque sont affichés dans le même repère source.
#                     try:
#                         render_clinical_viz(
#                             im,
#                             cache_key=f"exam_{r['id']}",
#                             meta={
#                                 "exam": f"RA-{r['id']:04d}",
#                                 "patient": r["patient_code"],
#                                 "age": r["patient_age"],
#                                 "sex": r["patient_sex"],
#                                 "date": r["created_at"][:16].replace("T", " "),
#                             },
#                             with_downloads=False,
#                             st_module=st,
#                             viz_module=V,
#                             find_model_fn=find_model,
#                             find_lung_model_fn=find_lung_model,
#                             load_model_fn=load_model,
#                             load_lung_unet_fn=load_lung_unet,
#                             grad_model_fn=get_pulmovision_grad_model,
#                         )
#                     except Exception as viz_error:
#                         st.image(im, caption="Radiographie originale — visualisation IA indisponible", use_container_width=True)
#                         st.warning(f"Visualisation PULMOVISION indisponible : {viz_error}")
#             with col2:
#                 st.markdown("#### Résultat algorithmique")
#                 st.write(f"**Classe prédite VGG16 :** {r['ai_result'] or 'Non disponible'}")
#                 st.write(f"**Score du modèle :** {(r['probability'] or 0)*100:.1f}%")
#                 cached_visual = st.session_state.get(f"pulmovision_result_exam_{r['id']}", {})
#                 class_scores = cached_visual.get("class_scores", {})
#                 if class_scores:
#                     st.write(
#                         f"**NORMAL :** {class_scores.get('NORMAL', 0)*100:.1f}%  ·  "
#                         f"**PNEUMONIA :** {class_scores.get('PNEUMONIA', 0)*100:.1f}%"
#                     )
#                 seg_qc = cached_visual.get("segmentation_qc", {})
#                 if seg_qc:
#                     st.write(
#                         f"**Contrôle segmentation :** surface {seg_qc.get('lung_coverage_pct', 0):.1f}% · "
#                         f"ratio D/G {seg_qc.get('right_left_ratio', 0):.2f} · "
#                         f"champ analysé {cached_visual.get('seen', 0)*100:.1f}%"
#                     )
#                 st.caption(
#                     "Le score n’est pas une probabilité clinique calibrée. "
#                     "La décision médicale doit reposer sur l’examen radiologique."
#                 )
#                 st.markdown("#### Conclusion du médecin")
#                 corrected = st.selectbox(
#                     "Conclusion médicale",
#                     ["— Sélectionner —", "NORMAL", "PNEUMONIA", "Indéterminé"],
#                     index=0, key=f"corr_{r['id']}"
#                 )
#                 observations = st.text_area(
#                     "Observations anatomiques",
#                     key=f"obs_{r['id']}",
#                     placeholder="Décrire les observations radiologiques...",
#                     height=100
#                 )
#                 comment = st.text_area(
#                     "Commentaire du médecin",
#                     key=f"comment_{r['id']}",
#                     placeholder="Commentaire ou justification...",
#                     height=90
#                 )
#                 action = st.radio(
#                     "Décision", ["À revoir", "Valider", "Rejeter"],
#                     horizontal=True, key=f"action_{r['id']}"
#                 )
#                 confirmed = st.checkbox(
#                     "Je confirme avoir examiné personnellement les images.",
#                     key=f"confirm_{r['id']}"
#                 )
#                 if st.button(
#                     "Enregistrer la décision médicale",
#                     key=f"save_{r['id']}", type="primary",
#                     use_container_width=True
#                 ):
#                     if corrected == "— Sélectionner —":
#                         st.error("Sélectionnez une conclusion médicale.")
#                     elif not confirmed:
#                         st.error("Confirmez l’examen personnel des images.")
#                     else:
#                         status = {
#                             "Valider": "Validé",
#                             "À revoir": "À revoir",
#                             "Rejeter": "Rejeté"
#                         }[action]
#                         parts = []
#                         if observations.strip():
#                             parts.append("OBSERVATIONS ANATOMIQUES :\n" + observations.strip())
#                         if comment.strip():
#                             parts.append("COMMENTAIRE DU MÉDECIN :\n" + comment.strip())
#                         stored_comment = "\n\n".join(parts)
#                         with db() as con:
#                             con.execute(
#                                 """UPDATE exams SET status=?,doctor_comment=?,corrected_result=?,
#                                    validated_by=?,validated_at=? WHERE id=?""",
#                                 (
#                                     status, stored_comment, corrected, USER["id"],
#                                     datetime.now().isoformat(timespec="seconds"), r["id"]
#                                 )
#                             )
#                         audit("Validation médicale", f"RA-{r['id']} : {status} / {corrected}")
#                         st.success("Décision médicale enregistrée.")
#                         st.rerun()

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
# deuxiéme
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

# import pulmovision as V
# from integration import render_clinical_viz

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
#     APP_DIR / "RadiologyAI_VGG16(3).keras",
# ]
# LUNG_MODEL_CANDIDATES = [
#     APP_DIR / "PULMOVISION_UNET_VGG16.keras",
#     APP_DIR / "artifacts" / "PULMOVISION_UNET_VGG16.keras",
#     APP_DIR / "artifacts" / "lung_unet_vgg16.keras",
#     APP_DIR / "lung_unet_vgg16.keras",
#     APP_DIR / "artifacts" / "lung_unet.keras",
#     APP_DIR / "lung_unet.keras",
#     APP_DIR / "PULMOVISION_UNET_VGG16(2).keras",
# ]
# PROFILE_PATH = ASSET_DIR / "profil_medecin.png"
# HERO_PATH = ASSET_DIR / "hero_poumon.jpg"

# # Photos des trois espaces professionnels, intégrées au fichier (secours).
# # Utilisées automatiquement si assets/admin_workspace.jpg, doctor_workspace.jpg
# # ou operator_workspace.jpg sont absents. Si le fichier existe dans assets/,
# # c'est lui qui est affiché en priorité.
# EMBEDDED_PHOTOS = {
#     "role_admin": (
#         "/9j/4AAQSkZJRgABAQAAAQABAAD/6xaJSlACEQAAAAEAABZ/anVtYgAAAB5qdW1kYzJwYQARABCAAACqADibcQNjMnBhAAAAFllqdW1iAAAAR2p1bWRjMm1h"
#         "ABEAEIAAAKoAOJtxA3VybjpjMnBhOmY0MjgyNzc5LTk4YWMtNDRiZC04Y2I5LWYzMzdjOGU0YjlkMgAAAAOUanVtYgAAAClqdW1kYzJhcwARABCAAACqADib"
#         "cQNjMnBhLmFzc2VydGlvbnMAAAAAuWp1bWIAAABEanVtZGNib3IAEQAQgAAAqgA4m3ETYzJwYS5pbmdyZWRpZW50LnYzAAAAABhjMnNoBGOckrQm9PY5Avwp"
#         "wGdxHAAAAG1jYm9yo2lkYzpmb3JtYXRqaW1hZ2UvanBlZ2ppbnN0YW5jZUlEeCx4bXA6aWlkOjc1Mzg4NjBlLTUyYjktNDc3Yi05ZmQ0LWI1YzI3NTMzOGQ5"
#         "YmxyZWxhdGlvbnNoaXBocGFyZW50T2YAAAHianVtYgAAAEFqdW1kY2JvcgARABCAAACqADibcRNjMnBhLmFjdGlvbnMudjIAAAAAGGMyc2hILUg0oIdmmaJx"
#         "ky32DZjNAAABmWNib3KiZ2FjdGlvbnOComZhY3Rpb25rYzJwYS5vcGVuZWRqcGFyYW1ldGVyc6FraW5ncmVkaWVudHOBomN1cmx4LXNlbGYjanVtYmY9YzJw"
#         "YS5hc3NlcnRpb25zL2MycGEuaW5ncmVkaWVudC52M2RoYXNoWCDxrvNyMMVjj7yyMAeTZxp/lF067NW2VSiyQ8ijHrytvqRmYWN0aW9ueB1jb20uYW50aHJv"
#         "cGljLmNsYXVkZS5wcm92aWRlZGpwYXJhbWV0ZXJzoXgfY29tLmFudGhyb3BpYy5vcmlnaW4tY29uZmlkZW5jZWd1bmtub3dua2Rlc2NyaXB0aW9ueGZDbGF1"
#         "ZGUgcHJvdmlkZWQgdGhpcyBmaWxlIGF0IHRoZSByZXF1ZXN0IG9mIGEgdXNlciBhbmQgbWF5IGhhdmUgY3JlYXRlZCBvciBtb2RpZmllZCB0aGUgZmlsZSBj"
#         "b250ZW50cy5tc29mdHdhcmVBZ2VudKFkbmFtZWZDbGF1ZGVyYWxsQWN0aW9uc0luY2x1ZGVk9QAAAMhqdW1iAAAAQGp1bWRjYm9yABEAEIAAAKoAOJtxE2My"
#         "cGEuaGFzaC5kYXRhAAAAABhjMnNohOnp3t0vhHlmTstoLzkNnwAAAIBjYm9ypWNhbGdmc2hhMjU2Y3BhZE4AAAAAAAAAAAAAAAAAAGRoYXNoWCCkZXfoNXVq"
#         "BZIbsxpA3rQXV8OL8qbKakhgmHDZTQcjNGRuYW1lbmp1bWJmIG1hbmlmZXN0amV4Y2x1c2lvbnOBomVzdGFydBRmbGVuZ3RoGRaLAAACPmp1bWIAAAAnanVt"
#         "ZGMyY2wAEQAQgAAAqgA4m3EDYzJwYS5jbGFpbS52MgAAAAIPY2JvcqVjYWxnZnNoYTI1NmlzaWduYXR1cmV4TXNlbGYjanVtYmY9L2MycGEvdXJuOmMycGE6"
#         "ZjQyODI3NzktOThhYy00NGJkLThjYjktZjMzN2M4ZTRiOWQyL2MycGEuc2lnbmF0dXJlamluc3RhbmNlSUR4LHhtcDppaWQ6ZGQwOTEwMDMtODk5ZS00M2Uz"
#         "LWEzYTctZjJmYTg1ZjcyYzUycmNyZWF0ZWRfYXNzZXJ0aW9uc4OiY3VybHgtc2VsZiNqdW1iZj1jMnBhLmFzc2VydGlvbnMvYzJwYS5pbmdyZWRpZW50LnYz"
#         "ZGhhc2hYIPGu83IwxWOPvLIwB5NnGn+UXTrs1bZVKLJDyKMevK2+omN1cmx4KnNlbGYjanVtYmY9YzJwYS5hc3NlcnRpb25zL2MycGEuYWN0aW9ucy52MmRo"
#         "YXNoWCBVMo1JmjyDgLnWK07XJdgmF1cwZWD7/gNkMqSqzkmo4KJjdXJseClzZWxmI2p1bWJmPWMycGEuYXNzZXJ0aW9ucy9jMnBhLmhhc2guZGF0YWRoYXNo"
#         "WCA0y9bXVUHDU/wRxfcajkby9n3/qdW7Yt2Tb3zgxU+l4XRjbGFpbV9nZW5lcmF0b3JfaW5mb6NkbmFtZW9BbnRocm9waWMgRmlsZXNndmVyc2lvbmUxLjAu"
#         "MGtzcGVjVmVyc2lvbmUyLjQuMAAAEDhqdW1iAAAAKGp1bWRjMmNzABEAEIAAAKoAOJtxA2MycGEuc2lnbmF0dXJlAAAAEAhjYm9y0oRZAhKiASYYIVkCCjCC"
#         "AgYwggGNoAMCAQICFEDloAruwjnQvriD+gZCBT1nVRMAMAoGCCqGSM49BAMDMEkxFzAVBgNVBAoTDkFudGhyb3BpYywgUEJDMS4wLAYDVQQDEyVBbnRocm9w"
#         "aWMgQ29udGVudCBDcmVkZW50aWFscyBSb290IENBMB4XDTI2MDgwNzE4NDM1NloXDTI4MDgwNjE5NDM1NlowRDEXMBUGA1UEChMOQW50aHJvcGljLCBQQkMx"
#         "KTAnBgNVBAMTIEFudGhyb3BpYyBDbGF1ZGUgQ29udGVudCBTaWduaW5nMFkwEwYHKoZIzj0CAQYIKoZIzj0DAQcDQgAEmHoKa8tQGAUU1TS9QqU5W0Tp2N3X"
#         "svlK7BfQt6YWKwEzd2R3/dzKPEUDdCjlLjp9fT+KFjRVnuZ9v0oXvTe3k6NYMFYwDgYDVR0PAQH/BAQDAgeAMBUGA1UdJQQOMAwGCisGAQQBg+heAgEwDAYD"
#         "VR0TAQH/BAIwADAfBgNVHSMEGDAWgBTOUeIEgU5kWyP448TPmj6cwddcwjAKBggqhkjOPQQDAwNnADBkAjAxcx0UngF60stVjs5G4T2eiptsBk5mf9oCtfJP"
#         "AUBl8qs/PEXa8+gk1/X5QJ2DVcYCMHBfXN31YapiSqYvlIWrDVDJKOvXMl+kkz37Wt0PBI8sw486Mq6JeOhT+lRR4b1HCaFjcGFkWQ2eAAAAAAAAAAAAAAAA"
#         "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA"
#         "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA"
#         "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA"
#         "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA"
#         "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA"
#         "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA"
#         "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA"
#         "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA"
#         "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA"
#         "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA"
#         "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA"
#         "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA"
#         "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA"
#         "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA"
#         "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA"
#         "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA"
#         "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA"
#         "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA"
#         "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA"
#         "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA"
#         "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA"
#         "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA"
#         "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA"
#         "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA"
#         "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA"
#         "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA"
#         "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA"
#         "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA"
#         "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA"
#         "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA"
#         "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA"
#         "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA"
#         "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA"
#         "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA"
#         "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA"
#         "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA"
#         "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA"
#         "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA"
#         "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA9lhA3Po3bJPsyezAsUyHWMeRJpi3kXORXaIyueLXjfP95W0y"
#         "Wt5149FKtyPKE0nRwyFOyslTtulFm1RwVjw9DGqvy//bAEMAAgEBAQEBAgEBAQICAgICBAMCAgICBQQEAwQGBQYGBgUGBgYHCQgGBwkHBgYICwgJCgoKCgoG"
#         "CAsMCwoMCQoKCv/bAEMBAgICAgICBQMDBQoHBgcKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCv/AABEIAWQBWgMB"
#         "IgACEQEDEQH/xAAfAAABBQEBAQEBAQAAAAAAAAAAAQIDBAUGBwgJCgv/xAC1EAACAQMDAgQDBQUEBAAAAX0BAgMABBEFEiExQQYTUWEHInEUMoGRoQgjQrHB"
#         "FVLR8CQzYnKCCQoWFxgZGiUmJygpKjQ1Njc4OTpDREVGR0hJSlNUVVZXWFlaY2RlZmdoaWpzdHV2d3h5eoOEhYaHiImKkpOUlZaXmJmaoqOkpaanqKmqsrO0"
#         "tba3uLm6wsPExcbHyMnK0tPU1dbX2Nna4eLj5OXm5+jp6vHy8/T19vf4+fr/xAAfAQADAQEBAQEBAQEBAAAAAAAAAQIDBAUGBwgJCgv/xAC1EQACAQIEBAME"
#         "BwUEBAABAncAAQIDEQQFITEGEkFRB2FxEyIygQgUQpGhscEJIzNS8BVictEKFiQ04SXxFxgZGiYnKCkqNTY3ODk6Q0RFRkdISUpTVFVWV1hZWmNkZWZnaGlq"
#         "c3R1dnd4eXqCg4SFhoeIiYqSk5SVlpeYmZqio6Slpqeoqaqys7S1tre4ubrCw8TFxsfIycrS09TV1tfY2dri4+Tl5ufo6ery8/T19vf4+fr/2gAMAwEAAhED"
#         "EQA/APyvFsbu58sYAzya6PT9Lt7O22QRgDHLdzWHakJMFxyTXXafbb7Tfjt3Ff1fia3t8RK2x8tjsTKpUtfQx7mHax71SuIiQRjH4Vu3toeufwrNuLbGcqTj"
#         "2rCdPQ5InM6khD9AOavaDAXcelQ6vBtl6cZrR8N225x0/KvPpQviLHS37h0NjBiMYHQVOLd+oz+NT2dtiIAjj6VYS3DdF/GvpKNL3TJbmRe2EjqVC5qkdAkb"
#         "qD+ArpjY7iABn61ah0ouBlPzrT6oqjOiEmc9pOgOvVD19Kf4isDFYMpGPl713WgeHUmPEZ+lZHxL0ZbOzYqmDjmtlgFClcuLvUsfK/xSgjj1JiB39KteALUS"
#         "QA8dKX4q25N+wx3q/wDDi2H2MZBzjrXwFGgv9YJRsepTV0ke0fBjQ0uYhvrur3wouDtArE/Z88OXeqKPKBx7V6tceA9RRiTGx/Cv3fJsqp1ctg3Hoe3hMC61"
#         "HmSPJ9Q8MXETFo88egrJntr+1YkAn617LL8P9SuPlW1Y/wDAaiPwT1nUT8mnsM99tVXySpF3gFTLq0XojxSa41BsgBvzqs9tqEozuYZr6F0b9lzWb2QF7Fse"
#         "61vXf7Jtwltk2GCBz8tcjyXESVpTS+ZKy6u1qfKklleRnJZvqTSLJeW56nivd/E/7OWp6cSYrKQAe1cTqvwr1KwYiW0Ix/s159XJMZS1RzVMDWp7o42x8R3l"
#         "swDk4HrW5pvjMFwJGqO58GypkGD81rPn8OzwE4Qj8K5JUcVQ3RzOEonX2fii0lHzyAfjWT8Q77TbvQ5MSBjsPFc8bS8hbCsRz6Vm+Lmvl0p1dv4a5cRipKhJ"
#         "Sj0M5N9TyjW7SN72YovGa5Ca0C6ngN39K7TyneaQuD3rm7q3Y6tjb/FX47mVJTmpW6mCaOx+GW77YqFuhFe06fEot0OO1eP/AA2t1XUFDDuOQa9t0y0ZrZAo"
#         "PTvX1WRxf1YiTsxIoWJ9B9KkSHHDE1aSycfw077Iw52kV7ipslSKjRc8t+VHlkHgn8asm3boBSi2JPK1Lpsrcq+UzDvikaI56Vc+zsByv5GkNtnoD+VQ6bBp"
#         "lQQbuDn86d9n9P5VaW2HVQB68U77NnggflWTpO4rFUwkAYp6xZXG7B9qtC0PU9B7U5bX0/lS9mwsUXhbHSoZYOec4PXNazW3y4xUElqudxXmm4yRLR5t8Qvh"
#         "lbXNvLrfh21EdwgLzWsYwso6kqOzd8d/rXm+wnnB/OvomW3IPyriuduvhH4KvLmS7ms2V5ZC7hTgAk5OK4MRhXKV4mtOryq0jmLSJ/tg+UfexzXd6Tau1hkr"
#         "XJWtruvE+X+KvQ9IsgunfdzxXp4Si3OR4FT3pGHeW+Thh+lULqyDqRW9qUBjfgVRlRTkbea6Z07bjinY4rXrXypunetXwtaMyhsZ9qTxJaEMGC4571p+ELPI"
#         "B6VwYej/ALXY3+ydBZWRMYynarcWngj7p/KtLS9NJjDFQRir8emKTwv4Yr66jhOaKZtTo3VzFh0ss4BHete10l9mCO3QirkGnYYcYxWra6ePL5XHFejRwlkd"
#         "lOhZFjwlogZMhOvfFc58YtFMdhISD9016L4Pswikba5r40WZOmSEr2NdM8MvZNEUqX70+KfitalNQYEcZrV+G9kDpm7HbvSfGOzMd8eP4q2Phhp/m6NuweFr"
#         "85weD5uJZq3Q9OjG80j6m/Yp8GS6/tSJM++M19V2PwFkuZA00GR9K8j/AOCaGnWEk6LdKDhhkEV9/WmgaLKo8hUHHoK/UMZnVXKcPSowX2Uz6nDYn6vhoxSP"
#         "AtI+ANhCFaSyB+q10Nj8INGtFAayTj/Zr2V/C0Wz93Gv5Vn3PhudWJ8rivCfEOIrvWVgeLlNnB6d4C0W1XH2ZR/wGrc3gvRZV2iJenTbXQXWjXMZ+WOqzWNy"
#         "nJB/Co+t1Zy5ucnmk3e5xHiH4QaVqcbAWac/7Iry7xt+zVbXW9obP8lr6OtrOUH5s/iKtNoUU8YMsIORXZQzzEYbRu6NFX5dJanwV4z/AGbb2zLmGxPsdted"
#         "at8FtZjlaMWDYH+zX6Ra14F0W9QpLapn3FcjqvwR0W4ZpEtlH0FerTzjA4lfvY2ZLhhKz1Vj86dU+Eup2uXlsWGP9muM+IvgprLSZJDCwIXutfpD4g/Z90u6"
#         "iKpbrk+q189ftXfAqPw74Wnu4IFG2MngU6+Fy3G4eSpP3rM5cVgaHsXKDPz1k09hNL8meT2rkbi3/wCJyVPHzdK9JurTZdzoy9GIrhri236+wUA/PX4bm2Fc"
#         "FH1PlrWOq+HNtjUl+XuK910SzH2NSwz8orxr4c2mdXRcfxCvoDQtNX7HH8v8Ne/kVG9Jolq7KyWAK9D9RR/Z+O2a3I9NCkHbn2p/9nqegIr6H6uCjqYDaf8A"
#         "Nkrx9KT+z/8AYrffTSTxTTp+0jH8qHhy1EwfsQ6FOlKbMHqv6VttYDP3cfhTW08dhWTw+pXIjFNkoPahbVunQfStU2B5JANH2PC4H5YrKWHJcTOWyBXAXPvT"
#         "hYDOduPwrQWzO/aFqYWLjkr9aj2CHyaGS1oQPWopLYAEBefcVtPZArk1XmsmOeDis5UWhODRgz24U4K/lUX2YnkAflWpdWwU/Kf0qH7Ln+EVzypu5nbU8zsH"
#         "zfxqOctXpmkQMdOBCjpXmWnqTqce1QMNXr+iW0Z0pSwwdtduXQcpyueFb3jndXt1yzsQoVSWYjoPWpfj+ng79jzRdFm+Nmgy6z4v8RaYmpaX8PIb57X7FZSf"
#         "6q51OaP95F5g+ZLeMhyuCzAHFdX4JvrDRfiHo2r32nRXcdpqMdwbadcxysmXRWHdd4Ukd8V8p/8ABRLxt4m8dfta+IvF3i3VpL2/1G3tZp7iVsk5iGAPQDoB"
#         "2ArwOM8Xistyp1KL5byUb9dbvTtot/uPSy+lCfNKSvboW0/bC8KXs7r4n/Z30gQu5IbQvEd/ayRL6Lvdkb/gQNdJ4a/as/ZsaUQ3uieOdD7+aWs9SiH4Ksb/"
#         "APj1fL0k0jNhjxSKRIcIQ59AwNflFDifPMPO9Ou7+aUvzVz0nRoP4oL8vysfcnhn9oX9nPXFCaZ8dtKtWzjyvEmlXWnMPxUTL+Oa9C8PWsXiqJZ/B3iLw/ra"
#         "N9xtF8S2kxb6I7pIf++a/OBYHC8owHp2p8EcUMgmSJUdTlXQbWB+owa+wy/xI4hoWVenTmvRxf4Nr8Bqnh4q0Vb5n6cDwN4z09hJqvg/VrVM/wCsn02UIf8A"
#         "gW3b+taFlpAlG1JI9wH3Q4yPw61+c3hL46fGTwHOLnwb8W/EuluBj/Q9bmA49mYivRvD/wDwUd/a90ODyNQ+KSa/EPuxeKNGt77Htl1BxX1uG8U8Ol+/wzX+"
#         "GSf58poowezPu3QbX7I2HBHHcVzfxkaGXSmVXGcelfM3h/8A4KkeNbVFbxd8BPCGoSH/AFk2lXd3prN7hYn2A/hiuml/4KFfs/eNIlsfFPgDxroLuPnuLW7t"
#         "NSiQ/wC4VSQj/gWa93DeJXCleDVScqb/AL0JW+9cyCFBKV7r+vU8t+OkUcN8Dnknmuh+EVsZPDPmBAcrxmsz4j6v8Dfijc7/AAV+0Bpdu4OTB4q0O500/g6m"
#         "ZT+Vd/8AB34eXL+GBb6H4m8MazhDtfSPFNq2/wBgszRt+lc2R5tlGO4jnWp14crjo+ZL87HdhKDdd9j6k/4J5Q6ol0XtgdoftX25aa5q1kQZGIxXyb/wTz0T"
#         "WNHv/wCztV8PXUUu7JQxb+PX5CwI9wa+vNXeyVjHIoRvST5T+Rr7jOKtKpVpwVmuVan1McNelDToaGm/EY25C3DDp3rdtPiLo04xMFye+a81vdPS4XfA4+oN"
#         "Zl3a3tscxzHj3rx3lWEr63syZ5c30PaV1fw/fDgpz2zTJLDTJ+YZkH1NeDzeMdS0piTO3HvVeX44X1lw0zce9NcOYlu9KRzvA1L6HuN9b21pyZFP0rPuNYgh"
#         "XCuOK8Ovv2jJ/uFyfxrHvf2h5mBIeuyjw3jX8ZSwNTqe5X/iCFDlpB+dZF542sbYENOB7k14Lqvx1v7hT5cpAx61yur/ABX1q7YiOZ/zr16PDsre+y44K259"
#         "Dap8UNNtyQbhfzrwr9rPx5Y634PuIopAcxN0PtXH3njDX7ptwmbGe5rifi/fateeHJRcSHGw9a9WnlVLBwc47pMK9HkoSt2PlXUbTff3TKBgu1eevb48RshP"
#         "O88V6o0CtNOMDqa83mh/4qqQAfxmvxbPcOlGD/vM+Hs0dl8ObfGtIcfxV9EeH7XdYJlO3evBfhzaltZTp98V9HeH7IjT4yV7CvXyCl+7Y4x5pBFYqyg7Rn0F"
#         "PFhj7w/A1opaFcYTipFtsYyMe1fR+xNfZGT9hBzgUjafuOcVrNasDyv50G1U8BcfQUewZSpsx/sHyn92aZJYnb/9atl7IA9MfWo2s8H7mal0NSvZmHJZEc4H"
#         "4Un2PHOP0rYksSTnbjj0qIWh3ZwaylQuHs2Zy2ShtxU+4qQ2m5ScVofZ8HO2l+yccR1jKgHIZr2wVfu5qvLZE5IGPatk2YPzYx+FRS2+0HisJUWhOnc5i/tF"
#         "JIC/pVX7I3vW3f2wLc/yqv8AZD6Vwzou5zODueL6bCDqkec8t3r2Xw/bu2kqAM/L1NeR6dCTqsYCn7/rXuHhO0WTSVBX+GuzKaL9pI+eirzOfeCSPWreTGNs"
#         "y8/jXyt+3jp4j+PiXSjH2nQLVifUgFf6V9f6rYCO8RgOkgP618sf8FAFC/EjQNQCD97ojIW9dsrV8z4h4dPh+Tl0nB/mv1PVwC5eZHmXwYurTSPiDZ3Vy0YV"
#         "oZ4/36rsyYzjO7jGcV9f+L/hD/wTk8d+MvBekeBf2gtQ0DTdV0tR431Txx4L8xdFvgmWMJtTm4hZhtGMFcgmvnD9hy08L69+1l4D0PxfoNpqWm3utm3vLG9j"
#         "3xTI8EgAYd+QD+Ffo74h/YR/ZN19mEXwpXT5Gz8+lalLBt9wMkCuDgHKf7UyOp7Ll92clZpPeEe8XtuvPe5+SeIXH+T8I5/ToY6nUbnTUlKCTVuaSs7yi+n3"
#         "M+X9a/4JqeA9aha++E/7Snwm8TRvdMkVtZeM2sLkR79iyvFOoCA8HGSRXgHxO/Z7Hw88c6t8PtV1QR6ho941teC0vo7yDzAAfklQ7ZF5GGU4NfoB8Q/+CM3h"
#         "rw9pdj4guk8ZeHLPV4fP0q51SxSWK6TsUZ1BP06kc153qP8AwSm8Y2rb/CPxi091H3I9S0ho/wBU4r2pcIwxav8AV6co66w5Vs+6a22Z5VDxe4Vpy5J4udOe"
#         "jtUhNb6r7Mlr6nwpd/CrVkJNlrlu49JYiv8AKqUvw28ZxEslhDOB3hnBz+Br7L8R/wDBM/8Aai0l2m07TtE1kdQbDVlRm/4C4rgfE37Jv7SvhANJrPwV10In"
#         "3pLe2Ey/mhNeXW8PcE9VCpH0d/zUj6nA+JeT4yyoY2jN9nKKf3Xi/wAD5luPD3iWwH+m6BdoPXys/wAqoXM4h4mhZGx/y0Ur/Ovbda0bxToD+TrOh6hYsOq3"
#         "dlLF/wChAVjy3NlcsUn8iU+jFW/nXz2L4JoQuqddp/3op/k1+R9dhuI51IqTgmu6f/Dnjst5yQkh+itUDzjIPlKT6lRn869bvfCnhq/5uPD1uT/eWHafzFZl"
#         "18LPCk4Jjt54Sf8AnnMSPyNfOYngzNV/CnCX3r80/wAz0qfEGEfxRa+5/qcfofxJ+IHhi5jvPDXjjWdPmjx5ctjq00TJ9CrV674J/wCCnP7enw/WOHw7+1H4"
#         "rMMYwLe/vVuoyPQrKpzXA3Pwbsyh+xa5KpPQSwg/yrNuPhH4gi4tr61l9mcof1rypZJxPgX7kJr/AAS/SMv0PUoZ9hfsVmvvR9V+Bv8Agu3+2p4adF8V2/g3"
#         "xNEmN41Pw2kUjf8AbSEg/jXrfhL/AIOCdOvl2fE79lqNG7zeGfE7qD77LlWx9M1+dV18O/GdrnOivIAPvQurCs650XWbMhbnSblCOu6A1tDiHjHLH/EqRt/N"
#         "G/8A6UmevQz+u/grKXzTP1i0L/gsZ+xX43VBr7eMPDMshAYaloqXUcZ93gYce+K7bw9+1T+yN8SHEXg/9pPwnPK4ytrfXj2cv5TKB+tfi6WeJsHcpHY8U4Ts"
#         "R82G/wB8A/zr6bLfGLifAtRqqnUS7pp/en+h6lLP8RH44J/gfuTD4Wh8RQC+8O3lrqMLcrLpl7FcqfxiZqztR8Iz2Dbbu2eMj/nqhX+YFfitoni/xT4bcP4d"
#         "8RX+ntuyDY3skOD6/Iwr0nwn+3Z+154I8qLQP2gPEoiixtgu737RGR6FZAcivtcF47UGksXg5LzhJP8AB8p3U8/wkvjptemv+R+qEuhIwyoBHqCDVdtCjJ4U"
#         "fhXwB4Y/4K1ftO6dMq+KtO8K69EPvfbdEEMh/wCBwkGvTvBf/BYHw7cHZ4//AGe549oy03h3XycjudlwCB+dfX4Dxj4NxdlUnOm/70G/xjzI7I5rlM18bXqn"
#         "+lz6wXQlXhYwa5r4waA7eEp3WHBEZ7e1cR4X/wCCn/7GOuJE2q634k0GWTG6PU9C81UPvJC2Me+K7HxB+0t+zZ8TvDM+l/D/AONnhjUbqSL93aPqQt5TkdNs"
#         "oXn8a+uwnGvC2ZLloYym2+jkk/ubTLrYjB1sPJU5p6Hy5baZJLcXIIxhjnNebzWDjxdKvcSHmvak8N+Kbe4umbwvesp3MstvEJ0YeoaIsCK8ikljTxrLHcFY"
#         "nMh+SU+WfybBr4LPqeHnCm4O/vM/Pq1OUd0dr8NbQf26gOM7x2r6S8PwKtgmAPujtXzz8PYJl1qN1TKlhgj/ABr6K0Bc6dGWH8I716OR0VySKw9NuTLZjXpt"
#         "/IUqwgKXKj61IIlIyBwfenIFUcV9AqNzuVFkPk5OR/Kk+zc//Wq6sJYfWnfZepI7U1RsaKiyi8JAx2pht16hetaX2NsD5cZppsTnGKfsw9iZzW4Yc4+gpn2I"
#         "HitNrMjgrxSC3Ib0/CspUkmHsTMNoR0GPwprWx6Aj8RWpLahhmmG0Lfw/SsJUlcl0jMWDI2sDUVzaL1IzxWqtoyjG3p7VDPbHaflz+FYzo6GUqdjnL2zLE5W"
#         "q32Jv7g/Ot27tlAyy49DUBtos8uK86pS945nBXPCrOzKaumDjD/nXtvg6DGmIRk/LXkgtNmsKSvR+MCvafA8DNpq4XPy9a7crpNVZHy9CF6iM7WLQvLlV5zX"
#         "yT+35bubrwtqLj5it3CT7Bgf619n6jbATDcOp9K+SP8AgoFZEeF9AvNv+p1y6hPtlFNfOeI9G/Ddb/t1/dKJ6tKPJWS/rY8q/ZD1D+yf2oPh/fF9oXxbZoT/"
#         "ALzFf/Zq/cj4C6V4Jt/jT4af4mwiXw+niKAawjHAMAl+Yt/sg4J9s1+B3w08TzeDfH+geL7WCOWbSdbtLyKKRsK7RyqwUkdAcYJ96/S/Rv8AgqRGtyZfEXwH"
#         "2szFnOna6CMk54EgFfO+GGIoxyjGYWUnHme63XNHlun0atofzp428M57muf4HH4CgqqpxaacopNxmpJNSaund3sf0JeOfCnw++OFr4p+DvxL8dWzade2QTTN"
#         "Ik0f7MLIom+PUILgkiRdm3DAhQFIr87fgZ8MvBPjP4+aB8NPGl876TfavNaXl1aXYt2kRVk2skh4TcUUjPHzYr560D/gvd9o+DE3wG1+08VW3h+VBGIGso7m"
#         "SGLOTEkytuWMkcr+HSuVj/4KGfswayQJvG97p5PVdR0eVAPxGRXtcJcO4vI8HisNUxaSqaQ5Wvdai4+0slG0no3HV3irzk9T4PjrFZrxBj8Fi/7GqOVF3nzJ"
#         "y505qXsrqVTmjGzSlorSdqcUrP79vv8AgnH4p8T2r6r8PviNYQQyENFp3i2wksrmIPuKo8ilonbCnlTjvXBeIv8AgnP+1vpSS3OleEbHVI0lkjEmj65G24pj"
#         "OASp/iGPWvnb4W/t/wDw78L6zZ6x8NP2ntMtLqzdmtYpdUYIhZSp/dS/JjBxjFel+Hf20vjFqWpza7oPx/lvnuroXEqwaxBLFI+5WB8skjGVHAA6Yr6ClhuM"
#         "qE2qOMo1IW054NP09xrp1u308z4rFPgqNJfXsqxWHnfXll7uy1XtIvrfTRdfIyviJ+zj8avAVj/a3xV+EuqWNkbgW4u9V09JIGlPRA53Ak4P5V5vr37N3wc8"
#         "XxkeJ/hF4cvN3VpNJjUn8U219CeLv2rvjF8R/hMnwi8XJa3mmpqYvku/7OAuPM8xpNu9DjZuZjjHGcZrztr/AGfK4C8dGGK9/ArMK+GazGnDnu17t3Fx0s/e"
#         "1TfVa2PkcwxWW4PGReR16sYcqb5nySUtbr3HZpaWfU8K1/8A4J3/ALJ2tZP/AAqlbF2HEml6jNAR9BkivLvjX/wS88F2PgLUvEPwb8Q6wmq6fbPcxadq1ws8"
#         "V2iDc0QbAZHwDg9M8GvsHz/NfKKD+NF5bXN3YXNpGAPNtJV590Yf1pYjKcuqQadKKv1Ss/lY9LL+O+LssqxqQx1SSi0+WcnOLS6NSvo/+GPx4t/By3dpHdx6"
#         "ltMkYYK8fTNRT+D9Tj/1Twv6YfH862ZbS+tdPeBceZCjIO/KsR/Sv0K1X/gk18Gf2gvGmp/Db9lDxunhmbwrovhi7PinxZ4sj1HTfGMWpWMclxLbom17a5gu"
#         "C6+Qu5WRWBIZRn4LHSy/BKDrRcU1e/RW5Vr6uSWiffZNn9p4OOLxabpyTtsu/wDSR+aNxoOtQjL6dIf9pMN/Kqcsd/bnbLDIv+8pr9DtV/4IPftr2gv9S8F6"
#         "14D17TrDUZbRrtPEBs3IikSOSZoZhvjjUvuLHjaMjNeZ/EH/AIJm/t8fCya+Txd+yf4ult7BHkn1DS9PF7bGJXkTzVdD8ykxOQcZIGcYNc1GeT4vSniYp9m1"
#         "f80dU6WY0FeVFtd0n/wT4yubayul2XVlBID18yJTWbc+DPCN437zQ4lPcwkp/I1758QPhZ4j+HuqpoPxP+Gt/oV9LD5sdnrelNbSvHkjeoYDcuQRkdwRXNTe"
#         "BfC1yc/2UiZ7xsVrDE8OUsUr2hUXmk/0ZVLMKlJ296L9bf5Hjs/wq8M3C/6PeXVuT0+cOB+dZ178HpVObHXY3x2mhI/lXtM/wv0KT/j3u7uH23hh+tU5fhbd"
#         "gn7FriHjgTQEfqK8OvwPganxYZf9uya/C6/I7qeeYqD0qv5q/wCjPD7r4YeLLck28dvMP+mU4z+RqhLonirRi8c2l3MRZSrnydwIPbIzXu03wy8YqMQJazf7"
#         "k+3P51v+H/EnizwZ4eTw5rfwA8Ka7bx+Zi61DTZWuvnOc+fDICcdFypxXhYjw9oJ3pupD5cy/K/4nfT4jrrfll87M+WpftER2yIykf3lIqJnc8uQ3ucGvcvF"
#         "MtjqGs3WoJ4RTS4JpS0WnBHkS3X+4rONzAep5rCudB8L3x/faRbE+oTB/SvAxXAtW9o10/WLX6s9Gnn8X8VN/J3PPNC8Z+LvDLK3hzxRqOnlWypsb+SHB9fl"
#         "YV3Wkftd/HzTGj+0eP5NQjjGPJ1aygulb6703H86gvPhz4WnGY7eaEn/AJ5y8fkay7z4V2xObLWXHtLDn+Ved/q3xFl+uHlf/DO35uJ3Us8wklZya9V/lc9E"
#         "8Oftz+KNPv11DX/hb4Tvyp+/b2UllIfq0TEfpXqPhn/gp54KS2W28S/BvUbXHBbSddEo/ATLXy3cfC/X04tbu2l/4GVJ/Oqdx4A8YQDJ0WSQDqYmDfyruw3E"
#         "HiFkz/dyqW84qa+9qX5nbSzPCfZqR/Bf5H3d4b/4KB/s064qf2h4n1nSHf8Ah1TRS6g+7wkj9K9A8MftD/ArxYyx+H/jH4ZuJH+7DJqXkyf98yAfzr8w59I1"
#         "eyP+laZcRH1eIioCzg4fnHZv/r19Dg/GLinByUcXRpz9Yyg/wdv/ACU9GnjYyV0k/Q/YTSEbVIRcaa0d3Gwyr2k6TBv++GNWpYDbnbdQPEfSRCp/UV+QWi+L"
#         "vE3hxt/h7xBfWDA53WV7JCQfX5GFegeF/wBtT9qLwcsaaP8AGzXtkeNsd3dLcKR6ESq2R+NfT4XxrwMkvrODlH/DJS/BqP5m8cZRejTX4n6gRIrDcBn6HNJI"
#         "kZyvHXvXwL4e/wCCp37RWnSKviXS/DWtRgYb7VpHkyN774mH8q7fQP8Agq/ptyQPF/wRaI5+aTSNcPP0WVf0zX02E8V+DMUrVKsqb/vQl+ceZGir4Z7M+whG"
#         "pGARSNCrZHH1xXz/AOFv+Ckf7NmuKratfeINEZuov9J85B/wKEnj3r0HQP2qv2c/EwVdK+N/h1mcgLHc3Zgcn0xIBX1GE4m4azD/AHfGU5N9OZJ/c7P8C+am"
#         "9md21qDwVz70jWxBIA4q5ZxtcRpLGwZHUMjowKsDyCCOCCOhFTGyXOGHX1r2fZp7FuBmG3Uds1WubcAcLWy9uqcEVn3giVTg8/Ws6lPQ56kDBvoju+7+dVjE"
#         "M/eH51c1BlV/meqvmJ/eFedOn7x584PmPJ7qzCaup5++OtezeA7Vf7KUkdu1eV6rAF1lVA/jr2T4e2hOlLx/DzXZgadq7PmcJC9Yq6vbBW3AdDXyl/wUCsVf"
#         "4ZrPs5tvFSkH0Dxn/CvsHW7H5iFU18rft+2DH4W67Ft/499UsrgewO4Z/Wvn/EOlzcMV/wDDL8Ff9D0pR5asX5nxdFc+RIkwbGx1bOfRga+i7i/JSOQkkMin"
#         "65Ar5snfEbY9Dg19B2F5O2mWN7GoJFtDKDjuArf0r8e8O8Q1PFQT6Qf4yPmuKaSl7FvvJfkfSnwp/wCCbn7Q/wAXPAF7460Cbw/amxtFuZ9K1DUGS5jiY4Qy"
#         "EApDuJGA5Gc14Z4v8LeKPA3iS98I+LdGudO1LTp2hvrO5Qq8MinkH/HoRzX74/8ABEj4w/DzxV+yx8RPhD/whFu3iW8tW1C5l1GfZa69bT24hRGlIKxiMkrt"
#         "5/vAV+Xf/BVJvhfp37Ueia14N068EMGh6fb6y+qwESXd1aXAjmkKNjKFFKjPLKoJ61+orE1Z5rjME6Uo+wcbSbT54uKd/K/2e6800vyTLMxxVWphnWqwmq6k"
#         "2opp05Rl8Ld3fTe9mmuzR8fPEsoDMiyKehZcg/40tqY7VxJbRCJgeGh+Qj8VxX6M+Pf+HF3x78S+MdV1/wAaaV4AvJ7yafwjdeAH1OygktxbRlFubW8gMSzm"
#         "cSLtjcJjmuZ8a/8ABOL/AIJi+MNIk8Q/AH/gqTbWsFpbtLfweLNPguGRUiSSSQeQ4faNxQDbkspFebR4kw0UvaU6lNvvCT/FXP0GWS12vcnGS8pL9T4t0b4p"
#         "/Erw6Q3h/wCJPiGxI6C21qYD8ixFdZpH7Zv7VOgqsVl8a9TnReiahBDOD9Syg/rXoH7Sf7BPwv8AgD8C774r+GP26vAnjrVrLWbG2HhnQYmSS7s7kuBdwM53"
#         "SCPapddvyhuTmvmyGVyPmbvzivWw2bRxkHKlJ2Tt1jro+tu+54mO4Yyuq+XF4enO+vvRjL80z6A0T/gpL+03pJA1IeGdUA6/a9HMbH6mN/6V2Og/8FXfH1qw"
#         "HiH4J6NccEMbHV5Ys5GOjLxXyoFydxP40oDBhswa6ZYvGJWjN/n+dz53EeHHBGJi+fAwV/5bw/8ASWiN/GaS3txNNYSJ5l1K4VSDtDSMwH4ZxSpr+ktIskZa"
#         "Bg2VZEKFT3IK4wfcVjm1u7jUWtY0GZLgqM+pPFdg3wXmEYEWvLvH3g8Bxn2xXFgI5tjeZUYuSjv/AFofTYirgMFZTfLfbf8A4JJo/wAVvGXh65+2+G/ivr+n"
#         "zlNnnWniO7ibbx8vEmCOBweOBXovgj/goF+298PdZGv+Cf2tvGcNyLtrrzJtYF0GmYKGcrMGBJCgY6YLcfMa8ovPhHrkf+p1C0k9t5U/qKoy/DHxZACy6cr4"
#         "7xSKf5V0V8sx0latheZel/0ZVLM6C1p4i3z/AOGPXf2i/wBrL9oD9rzXNE8T/H7xjHrN74f0qTT9Mlh09bcJDJO9xISFY7maWRmLcdcAAVxFtv4yx6VxtxoX"
#         "i3TTltMvo8d1V/6VHF4l8Q6ecG9nTHUSJn+YrmpV6WBiqTpOCXS1l+h0yqTxMnNz5m+v9XPQ4VLgDOPrU6JyMjNcDb/EjW4gFaeCX/fiA/lV2H4m34UedpUL"
#         "evlykf0rqhmmBfX8DGVGqdwgQHg09SRyDj0wcVyln8TbBwBd6ZcIe5QhhV+Hx94al4e8eP8A66QMK6Y43Cz2kjP2clujdYGcASjeP9sBv51VufC3hy8JN34e"
#         "spN3VjbgH9MU2x8ReHrwD7Prlt9Hk2n9a1bZ4Jxuguon4/gkBrVQo1VrZ/cxczjtoc9c/CfwFecnRDCfW3uGX/Gsy8+Bnh2Vs2Gs3kA/uuFkH9K7oI6jJU49"
#         "qUKjKBxn3rGeWYCp8VNfdb8jSOIrx2k/zPNLj4D6kBnT/Elu/oJ4GX+Wap3Pwa8d23NvaW1wPWG4X+R5r12G3PoKmSMjqKwlkOBl8Ka9H/ncr67WW+p4be+E"
#         "fGelof7Q8O3aKOpMe5f0zWNe6Vpd4SmoaLbO2MES24B/kK+jXMcYJJIGO1fQOg/8Emv2uvij8HfDfx1+FPgrwz4y0DxLoH9qAWGs2oubD94yG2ninZW84bS3"
#         "y5GD1rycwynAYeMfb11GMnZc9rN2va7srnTh8TXqN+zptta+7e5+bt18OfB14Cf7D8snvDKV/wAaz7n4M6BMf9FvruD6kOP1xX1l8U/2ddV+FPiN/B/xb+E7"
#         "6DqiwJO1pcx+W5ifOyQbGIKt2Iq/rv8AwTp+PFlaLqV5+zr4/soJLUXKTR6LNInksgcScA/KVIbPoa8XE8EZVXSk6dN32atG/o1a/wB53088xNPTmkrd9fzP"
#         "jOX4F308qQ6T4gikkkcLHHJAwLMTgAYzyTxTvE37M3xo8H6hdaXr/ga9iubJ1S8tpIWSWBmBKh0YBkJHIz17V9Ct+ze5xc6b4skjZGDIZYGBVgeOV6EEfXIq"
#         "3q+qftMaTrOpa5H8c9Svb7V/s/8Aat5e332ia78g/ufNadWLbOgyeBx0rxMV4aYVPmVCcV/dlf8ACTZ10eJ6j0VRN/3k1+SPk+88B+LtKAa88N3sXofIJ6fT"
#         "6VRmSeBvKvYHU/3ZoyD/AOPCvsDX/jn8d7i48U6t41+GXhfxNd+K4FE2oPoSQPYThCnn2wttqRuQSWGNrHnANc3+1f8AE/wH8VPg7pun+Ev2PbHwBqelQIdY"
#         "1nS7yeePUGBjXzGExJiJwxIBwTIfQV85mXA9PD4WpVozmnGLdpQ7K9rrTXvY9bC5/OpVjCcY2bSupLr5PU7/AP4JcfHDXvEGga18HNdv5Lm30KKO80d5n3GC"
#         "B3Ebwgn+EOVZR2yw719bOss/+qwfpXwV/wAEoLdT8cvEWmSS4+0+FHZc9ylzAx/TNfoJDZtZLtA3cdhX7b4XV62O4LoOvK8ouUfkpOy+Ssl5H6Xl1F1sKpGc"
#         "+l3jKSQfzrK1PTL1cjafwrrI5r1/lg0+Vz/sxk1FdaF4w1P5LPwvdPnv5ZFfezw/dnVPAyktjzi+sbpnO8HNVvsM/wDzzr02P4LfEvUwWj8NSrn1U0H9nz4p"
#         "5/5AL/8AfNccsPQb1kvvRxTy6alseA61af8AE7TA/wCWlez/AA+ssaQjHuteUazaEa5GR3kr2v4e2hOjpuH8NLBpKuz4PAK+I+RQ8QwKjfexXzJ+3XYG4+Hf"
#         "iqFRz/Y9rcf98yLmvqbxVCY5OARivnH9seyFz4Y123dCRceEJSAO+xs/0ry+M6XtuHq8e8ZL74tHq142s/M/O2T51PPVT/KvobwbItx4U0qbOc6fF/6DXzwG"
#         "Pkgg84Fe5fDu/L+BdIkzn/RApP0JFfzz4aV4rMa8X1gn90l/mfL8WU28LTf979P+Aek+G/i58SvBMBtvCPxE1/S42IBi07WJ4UOOnyowB/Kszx58S/HXxFvY"
#         "9R8d+L9R1i4ijMcM+p3TTOq5yRubnrX3f/wRp+AXgn4heGPG/wAR28D2eueJ7TWdE0bS5L21juI9Ds7wk3Op+TJ8shXGzkcZ7Vn/APBYH9j/AMIeBRovx88J"
#         "+HrfR57/AF+70DxPptrbLBG91B80V0sS8R+bHgkDAzyK/Zp16k6kqKn7y6d/dUvut36r0b/GI5/gaXEUcDKjq9FU0tzNX5e+q699D8/JXlP/AC1c5HqagaDe"
#         "wZowSpyrMoODX1p8IvDv/BKK4+C/hU/tFWvxl0zxlcafctr+peA9QsLu0Msdxtiza3AWSNnjIOQxX5a0tV/Zx/4JDeI5gngH/gov448PAxs2PHPwmcohC5CF"
#         "7aViTn5chcZ6V85PG0o1GqlOatfXkbX3xufo0cLUcV7OcX/28l+dj47haW3YmOKMZ6nywCfx61KuqPH8rQKfoa+wdJ/4Jr/swePbaef4af8ABXL4IzSwWxme"
#         "08R2uo6bIQqoWxuhYYy+0epU+hr5k/aI+E0n7P8A8Ztd+Dc3xB8OeKn0O4jifX/Cd6bjTrstGsmYZCAXADBScdQR2qqOa4ac/Z05O61s4yX/AKUkOeDxVGHP"
#         "Naeqf5HOLrKHh4WH0Iqxb6zZBhu3L9RWKXY9FBoJYdSa7Vj6q1RyuLehoJqNvFqwuUk4E4ZT+INfVf7Lmlfs8+J/2ifC2gftP+IZtL8A3t/JH4k1GC6aBreI"
#         "xPsfzFVigEmzJ2nivji7EomJBPQcg17lp/mS2sM5c5aJGBz6qK+l4Wq1sbSxeHTceZJXi7NX5ldPo1uj5/O408PVoVmlKzej2duV2Z9VXf7Bv7H3i9VvfhH/"
#         "AMFUPh1i4iaWLS/Gmk3en3UAEgXy5GRXTfg8YPzAEgYpy/8ABHv9oHXYmuPhb8bfg94wT7U0EI0fx7FG0pDImQJ9nG58fga+Xjprzwea0y4HKrIfvc9gaktd"
#         "FSORZbd4A6kFWTCMp9iMEV9JTyjPYfBjG/8AHCMv/SPZnmSzPKp/Hhrf4ZNfnzHvGuf8EnP+ChGiXJtYP2bdS1ZhD5pbw9qlrfLs3SKDmGQ9TFJgdflrw/xz"
#         "8NvGnw48X6l8PPiP4SvdG1zSLo22q6RqtvsntZRglHVuhwQfoRW/o3xI+LfhsQroXxC8SWi2xU232TxBdKsRXO3aBJhcZboP4j61k+J9d8V+L9fu/FPi3V77"
#         "U9T1CczX2o6jO809xIeru7ZLHpya9DB4XOFUaxc4SjbTlhKLv53nJWscWKxWWygvq8ZRd+sk1b5JHNzeFNBuf+PvQ7N/rbqD+mKry/DfwPccvoax/wDXGVl/"
#         "qa2nScHlDx60Ik390j8K6pZbgaj/AHlKL9Yo5Fi8VD4ajXo2c3cfCHwrL/x63N5B/wBtA4/UCqFz8GlwTZeIT9Jbb+oNduFf1P5Uvlvjkk1yVeH8nqf8uUvS"
#         "6/I2hm2Yw2qP52f5o83ufhJ4jjH7i7s5j6eYVP8A48KoXHw88bWLbo9Gc+ht5Vb+Rr1jyz6GlMIPOK86rwhltT4XKPzX6pnXDiHGw+JJ/L/JnjrJ480psEap"
#         "Bj/fwP5ipYPHvjixO2TWpDjtPCp/mK9c5QfKx/OobiGGbP2i2jkHo8YP8xXHLg909aWJkvl/k0dcOI2/jpL7/wDgM86tvjJ4rtwFkjspx3DQbSfyNaFv8dJ1"
#         "GL7wxE3HPk3JH6EV0N94W8OXSnztAtWJHJWEKfzFebnwpGPG0vhuWSQxR3DLnPzFcZHNeJmGX5vlbharzKTsvXpe56uDzDCYzmvFrlV/l8jtIfjb4amOLrR7"
#         "yHPdWRx/PNbvhL9oDSPC2oJqPh3xPfafKjbgfs5KE4IIZDlHGCQQwIrgb/4baWrbYrm4TjODID/Mc1Rk+Grhj5GqSKe26LP8jWTlnlB+9BS/r5GyxGAmr87X"
#         "9fM9g1b4oaP8Qr59U1rxvb3VxJEsQLlIgiKMKiIMKijsoAAr7P8Ag5/wXI+PPw4XRIdf+EPgbxUuh2UNpBeQ6hfabczxxRCJfNaCRkkOwAHKYOOlfmVJ4C1V"
#         "Rj+0beT2kUj+hoHgvXYCGgMGR3il2n+lZYtVswoKnicGpJX2bVr72tqvvNKValRnzQra+f8AwT7i/ZF/a5+HPwX/AGob/wCLvxt+Es/iDwlr1tqsGseHdLEJ"
#         "khF4zujwm4G3MLMNp4Py/hXpv7bHxy/4JZfGj4NQXn7PXw08baT8Q7G6tkt59T0WOCG7ttxE32mSJtjuEPysFU5Udck1+aTp480sZt7zUEA/55XbMP5mlj+I"
#         "3xE0rhtVuCB2ngVv6CuOriaFPHQxVWNWEo2+GTUZJX0kno97Pq/kjoppzw7pQcJJ90rq/Zo/Tr9nn9lb/gmh8YPhV4YHjj42LofibUdKZvEVxceMba1bTLzz"
#         "nTH2eYDegTa+A3PNfEn7Snh/R9C+Hvjjw5pGqQahBY2d9Bb31u2Y7lIXYLMuOzBQw+teTJ8efFyELfW1jc4P/LW2YH+ZrVn+OI1/w3qGh6l4chIu9PmgJinI"
#         "HzIR0Iq3meEr0MRSVeT9pGSSkvhupbWXna3ZIccLVhVpzcF7rTuutmh3/BGm5sdb/bs0TwjqcKmLWdF1O3wx4LLbPMv6x1+7Xw7/AGY/hpeFHvdPt2P+1g1/"
#         "Pt/wS+1iPw9+3f8ADi8t7vypJtWe1Dg95reSLH/j1fuFoXjvxZaxK8OqSfdH8VfG+G0cfjOGqlKlV5XGo/xjFn9F5EpTwbUej/yPqjwz+zN8GrWASTadaKAP"
#         "7orXb4R/BDTBgQ2qkegFfK1z8YfiDDblYdWlwB/erwr40/ti/EzwbqPlJfSMN2OZK+wocG59j5tvGNL1Z6VSjUiuaUrH6A+I9O+EWhRMbWK3YgcYxXDS+M/A"
#         "IlYC0t8BjjpXw1oP7XfjrxZF5dxesN3Ul62f+Fk+IpP3h1Zvm5+/XtYbgjEUY2rVnJ+pMLW1bZ83a5Ai65FnByw617X8PIMaMhAz8teG6re/atfiRD0YA817"
#         "98OYM6Gny/wCvo8J/FZ+WZXHmxHyMXxrGVkOMg4rwf8Aaf09rqyiQYH2rQL6DP8AwFj/AFr6D8bQYkbca8T/AGj4A1loRYYEl1dW7Y9GhzTz+j7TJqny/Fpf"
#         "qe3jMPL2Dl2Py2ZWjGw/wkj8q9p+EJ+0fD2w3nPlvKv5PXjepKIL+4gxwlxIv5Ma9V+DOof8UKsI/wCWd5KPzwa/lLw3qU6OfTjPrTkvxj/kfL8URlLL4tdJ"
#         "L8mfbX/BOv8Aaan/AGefidZzfZdCvNI1hUtNe03xHetb2ksaN5schlXJhkjcApIAcE4wRXqv/BUP9vLwV+0B8OW8J2Oi6bHr1941TWJJNC1hr21S3S38rMkr"
#         "Y3Tu2MgADAzivk/9mD9nz4pftK/EHT/h98Lba0a9vlnc3OoXgt7a0jiXc8k0rfKigdO5PABNemftff8ABNv9pv8AZb8Mp458c22iaxoiyLHd6l4Z1hbtbJmx"
#         "s89Bh4gxIAZlAJ4zmv3nF4zBOtGSsqrjZa2dn5Xs727X08j8Xlw1CrmixrTtGSk7LTmjezbtfS9tzzHwB8YfgvpPhKLwl8Vv2ebbxI8M8zx6xa69NZXmyQgh"
#         "CQGTCEfL8p681Jqet/sVa0zNaeA/iboDNMCPsviKyvljjwAVAkSMsc5OSR6VxEXgLxXceG5PGMGg3LaVFfLZS6gIiYkuCm8RE9mKgnHoKz5NNeMZZa8WWDnV"
#         "k3d/e/yufYwxjpxSaX3L8zoPFnh74FQ6ZeX/AIC+I/iK4mjRTY6brugJG8jZG4NJFI6DHOD3rhmtRnhAB6KMD8q1WtAOf1BqP7IoHL49qIYRxVnd+oSxXtNU"
#         "rGd9nUAYFKIQTzzx3q1LbDs/5ionhKjhhVOk49BczkQXCRIwzjlO1e0+HpoJ9Aspyw+aziP/AI4K8M1WYxlN5GSpHB969T8F3ctx4S06RXJH2RR19CR/Svpu"
#         "D8X7PH1qaW8V+D/4J4nEOHc8NTm+/wCn/APe9J/ZR+K+tfAW5/aK0nUPC91oGn2r3F5ZxeKLc6jBCsgRma13bxgkHGM4OcYrz4aF4hmtkvYPD13JC/KSpAzK"
#         "30Ip/h/4KfFfxN4Dufirovw21e98OWVwYbvW7axaSCGRVDMGYdMLgk9AKTR5dbsIQ9heXcCg9YZnUfocV+hYSpXquac1Kz0srWXZ6u7XfT0PlcTGjTjFqLWn"
#         "fd91/TKjwXlq5E1tLE3cNGVxUkF1cZwtw34Oa3rbxd4zicY8Q3L46ea4f/0IGrsXifV7ht+oWFhc+pl06Pn8VAr1qdOpY82pVgjnopbxvvSsR7jP86lRnPyy"
#         "W0TD3jFdIupaLMA154Qsc/3oHkjP5AmiWLwvOpkXRLuEDqYbkOB+YroVOS3Rxyrxuc8sdofv2Mf/AAFiKd9j05gd1tIv0kz/ADrV+z+EJCFGsXkBJ/5aWYcf"
#         "+Otn9KJ/Dukbgtp40smz2uIpYv8A0JcVEoxTtb8Gaxc5K6/MxX0/TyPlklX6jP8AKoG06E/6u6GPcGt2TwrdiPfDqthMP+md6pzSDwnrLLmO2DjH8Eqt/I1H"
#         "JBjcpRepzkmluDkSofo1RHS7ojIXP410LaHqVs4kl0+UbT/HEcVFIriVlnjjIIPylNv+FR9WjIaryRzz2UyOUdSD6V554mSex+LAkC43yxNn6pXrniMW66zK"
#         "9qCI2ClARggYFeWfFKZbTxzZXSqQZIYmz9GxXy3E9GFPBwqfyzi/0/U9/I6rniZR/mg1+R9X/s4f8FCdJ+DHwi0z4GfE39jT4V/E7QdH1LUL2xm8XWcqXyPd"
#         "lSy+fGCQqleBjOD2xXR3f7VX/BK7xpEqeO/+CWN7o08243l54D+Kc8BjJPHkpcgqRz/EBivkGS6kZjhe9M3seSTXzVfIcsq1pVIxnGUm23GpUjdt3btGSW7v"
#         "se7RzfG06ag+Vpae9GL0+auez/tQv/wT11Twfp19+yF4Y+LWi68dYI1Ww8fajY3lotj5Z5iltwD5gkxwf4c14ZKqpwj5q7+9yCuT+FT2OlavrE4g0/TZ7psj"
#         "McFuznH0UGurDYCOHpckZyfnJ3f3nLiMb7WbnJRXpojEeUpwD19BUbsXGN5I9M1p6vpM9jeyW15pslvIrnMM0TIy/UHBqk1mqnlGH41jUhU23NYTg1cpy6fZ"
#         "XBCvaxMWOBujBrD8aeFjotzGVtRBJ5hjmjXpnGQeK6lbaPPU/jVXxTbmbR/MYElJ0JJOfavOxmAo1aMnJLTU9TCYiVOSSZ4t+zTqF54J/ak8C65bMUfTvHVg"
#         "24HGAt0oI/LIr+gmy8G3kM00JiO2OVlB9gSP6V/PFrt83hj4ltfQEo9rrUc6Mp5X94r5Ff042ken6nbJqlmiNHeRLcRkd1kUOD+TV+R+HWNeW1cdhI/Zqf5r"
#         "9D+leFqvPhW+6i/vR5pc6ELaykeZOinmvjL9rW+tl14wqRy/9a/QXxhosSaFcSLHjEZr83/2upmXxmY0XP709/ev6B4br/WoVZdj3sxVsK2UvhohcqoPB6V6"
#         "vHpjGNTz90d68k+G9wY1jkbjkd69dh1aDylyw+6K+ulFqKMMNC9M+fPNMviWME/xivpb4aQn+w4+P4R/KvmnT4pG8Tx5Q/63qa+nfhw0S6MilgPlHevlsE1z"
#         "ysfmWSRUsSZvjiJfMY7c8V4t+0RaM2haFcdo/EUan6NGRXuPjYLuJVuteOftCxhvh2l0OttrdnID9WZT/Ou7NFzZPV8lf7mn+h9Vj6a+qSXkflR40tGsfGOr"
#         "2TjmPU51I+jmu/8AgUyTeGryB/8AlnfZx7Fa5b416fJZfF7xLaBcbNauB/4+a6T9n6GWW01S2BwVkjf8wRX8d8HqVHjH2aXWovuT/wAj4XiGzyiUu3K/xX+Z"
#         "9R/so/tXeLv2Xby7ufDOhabqlnqFxaXF3Yal5igy2zSNBIkkbBkKtIxI5DEDI4r6E+Ln/BZz4qfFP4U+KvAF98OLQaj4q8Ly+HrnXL7VzeeTYSzJLIBE0Kh5"
#         "coAsjN8gJwCa+Vfgx8HtS+KGvHTxeraWFogl1K/kUsII8/3RyzHBwK+v/wBsP/gjf4r/AGcv2f8AR/jzoF9q8trqdmLpLHVrWNWki2B8q8bkK+w7/LcA7e+e"
#         "K/fKmW4auqUq8YqU21C7s5OKu+XvZLX0sfjmK4lwuW4t4dzl05motxjzNKPPJK0btq1+99EeCfsw/wDBQX49/sl+E9W8B/DO18L32i61q1vqN7p3ifwzBqKi"
#         "4hXYHjMvMZZMoxHJBPTrXpFp/wAFcLzUg8XxP/Yj+DXiFHvfOBh8OixKR+YZPJXy1YbecZOTgYOa+VbLwxr2vTy23hzQb3UZIYTNJFp9pJMyRjq5CAkL7nis"
#         "eaRopWt5o2RwcFHGGB+h5rzsTgcBVqSk4rme7Wj+9an0mHx+Op04qLfKtk1dfifVnjb9vn9j7xf4M1K2l/4JgeA7PxHLGq6ZqVtrt4loh+QFpoomjZmwHPyM"
#         "o3MDjivnr40/EXwH8SvG58T/AA4+DOmeAtNawgibw9o+qXN5brMgIkmV7kmQbyQSpJAxwa5GXDcg8UiIvccfWlh8JSoyum/nKT/Ns0qY2rWhaSXyil+SHuu4"
#         "Ajj3pvksTnGcjrSmMEbefzpjQnOFLfnXa4+RgpozNc05n8s54yRwa9S+FemiXwPZfNyu9evo5/xrzTVS6QJkk4f19q9H+EOpM3g9IiP9XcyL/I/1r2uFIUIZ"
#         "5K63i/zieXn7qTyyLXSS/JnpXhLxn4/8GWc9j4U8cavpltdxSQ3UFhqcsMcySLtdHVGCsGXgg9RxUljc6pawqYJpFXttB2/1qx4O+MPjXwp4O1X4f6LqFuuk"
#         "a2Q2pWk9jFMJGCFAwLqSjAMcFSCDyKZpM17NbBoLuVVz0DDFfqeGpxU5NRSv1W79dF+bPgcVUapxu38/0JYtV1RpAsnlye0kCn+lXIZfOX95pkB91jx/I0aa"
#         "2rNIdtwWC9yoNdl8M/CSeO/Gel+Er+7igGo30dubloA3lbiBuwCM12pwpwcpaJHh4zGQw8HUk9Ers5gW0cqA/Yiv/bU194/BL9m34dfFv9g/TbNfh9pMniC8"
#         "0G6Njqn2YJcC6Er7GMi4LdAOc8HFYPxF/wCCcXgL4ffADXfiRpvjTV77WNM0Y30MTRRR277NrOpUZYjbuIO7PSvcf+Cd+r2GpfsseEGQj/R/Pif2IuXOPyNf"
#         "B8T8QYfFZLHF5dN/u6yTesdeWT8m0/xPzrPs8hjMvjWwdR+7Na6ro31Pyj1DSJbS+ls7sqskMrRyIzYIZTg/rUlzprLaJNtBH94Gux/aG8P2GhfHrxloqpj7"
#         "L4nvY1HoBM2K5q0ubCO3Nm9hLKCf4bjH5Cv0anJVaMai2kk/vVz9Dp4mdWhCa6pP70ZJtgowcA0nkfLkN+Rq7eJpTSj7P9piAHIkAf8AUGpLWDSTAwkumZjj"
#         "78DDb+R60uS51qo7XKlle3VlItz9tk2qwIQSH5vbrRfaxqc947m/kdX5CuwYD86dPYwiQrFfIQDgBgw/pTX01nZWS5gPyjP78D+dYyh7xopJlDxPeTXd/HcX"
#         "Tbna3TJwOw9q8o+Nu1NX0y7UH/UsM/Rwa9Z8RWjQrbNIVYGEgbZA3Q+1eZ/HKCM2WnXIX7ski5+ozXxvFtGTyir5Wf8A5Mj6Hh+ajmFPzuvwZYSJ3AcHhgD+"
#         "lSJBlueahsZfNsYJVbhoVPH0FTxzAEKTn8a5oKHIn3O2fMm0e3fsOfss3H7U/wAXk8I3dxLa6Hplv9t8RX8A+aODdhY0J48yRvlHpye1fqz4E+FXwz+E3gqX"
#         "wZ8LfA9jpFrFZSIq2duPMf5D8zyY3yMe7E/l0r53/wCCNXgTTdC/Zn1Xx6Y42uvE3ieVWkH3hDbKERD+Lk4rzT/gpz+2N8Q9H+Kd18APhR4qutE0/RoUTXLz"
#         "TZzFcXly67jF5i/MsaKQMKQWJ54GK+Wxf1vOc1eEpO0Yfdpa7fd3dl/w5/OvFLzfjXjSplGFqctOjo735Va3NJpbvmfLH5bas/UD4ofsS/sy/tj/AAG8OaT8"
#         "b/hVp97PceFrIW2vWkK22p2reQqiSO5QbiQR0fep6EV+IP8AwUU/4J8fEb9gL4xL4M8Qai+seGNYSS48I+J1h2LfQqfnikA4juI8gOg4IIZeDx6B+xP/AMFV"
#         "v2l/2Q/FenabrvjXVfFfw9WZY9X8J6xetceRbk/NJZSSEvbyKCWCg+W3IK85r9P/APgoR8DPCf7ev7CesQ+C7yLU5J9CTxR8P9VRBu+0RxedEV7r5ke6J192"
#         "HaviaNLOuDM4hRxU+bDVW7do6+fwtXu0rpru1p/UNCrhauDgl8UUk33stWfz9SgR/dNZniS8lGh3KhTwob8iDT21GR0D4Klhna3Uex/lVfUJjcafPER96Fh+"
#         "lfdYuadGcVo7P8jtow5ZpvufPfxbkdPG13KpwJfLkGf9xf8ACv6Tv2T/ABl/wnH7M/w18YXLfvNV+H2iXMuD/G1hDu/8eBr+bf4wIr+J4pCAPMsYz+OWFf0H"
#         "/wDBLTxDonij/gnr8HNWvNVi80eDY7WTLjIMFxPAB+AjUfhX4TwzH2PF2YUn1bl/5M3/AO3H9FcGyU6EV/cj+Gh7d42Ma+GrjB/5ZntX5mftVWpuvH7RLyTK"
#         "f51+m/xN/sa18Kz+Xq0OTEcAOPSvzJ/aW1O0tfiI7faFc+Yc4PSv6K4Hj7SjV/U+yxcYzwmr6oz/AAZpc8VsihTXbx21+EA56VwmjfEPS9Ntl8wrke9byfGb"
#         "Rdg+709a/RJ07RWqMF7GCS5jyjwZ8SdC8R+IUSBhkvkV9FeHtflsdKSWMkgL2r4i+ByNL4ziGePMx+tfbehaWk2hRRJ1MYr4PIKk68JVJLqfmOTUJRqtxMrx"
#         "L8Qrd2KTzKMZ4LV518XPFenaz8PtT06K4VnCxyrg90kB/wAa1Pij4K1OSdmtt468ivMtc8G69Bo+oXckkhSK0kZ93oBXrZm639n1Uo6csvyPbxLxcqbi1ofE"
#         "P7S2yy+PniiPZw+ptIuP9pQf61Z/Z91JI9X1OEjAa1RsfRj/AI039rGHy/jrqc4H+vgtpc+u6FTVP4BvEPF9zbs/+ssHwPcEV/HGSVp0+P1y6fvZr7+ZfqfI"
#         "5vBTyKaf8qf3Wf6H2B+yZrxv7/xB4DsNWs7PUdbsLcaSb+7WCKeeKXf5PmMQqsynjcQD0zX7O/tgeKPhn8SP2LvB9t4PtdD0OXwbam58Sx6pqAtobGE6e0cy"
#         "wuZCk7NLgbVJbJGK/AaCLYP3WDk9K0bjWPEF1YizuNWuJIV6QvcsyD/gOcV/Q1d/WI4aU21KhKUo22fMrNNXWlm7dvS6f8/5tw9Vx+KqypVIxhWSU1KHNLTl"
#         "s4y5lb4FpZ9fK3on7O/7Q91+zn4n1nW7TwdZeILDxF4dk0fVtIvtSu7ISQu6yK6z2kkc0TqyqQVYehr1vUv+Cl3gDxDok+geOP2LfB+px3AKy3cut3Mt20Zj"
#         "8oL9oukmlyqlir7twZt2SRXzZ8JbT4R6v8SbHTPj14v13RPCkqTDUdV8OaYl7d27+WfKZYXZRIvmYDDcDt6HNeoR/A3/AIJ/6mkMemf8FB9as5XIEza18GLx"
#         "I06Z5hupCe/avn8dPLqmIcqtKV32U/8A23S/47H6Fgnjo0Uqc42Xfl/U9B8Qf8FDP2VPE1xC2uf8EzPAFykZKSStqzxzvEsaRRLvjiUFlVdxYg7mOT3rmPF3"
#         "x3/4J1+OtQltv+GE9d8PWUZmbTrvw18RzHdkyMXAuFlgaKQIThdgQhBg561lWn7IP7Nmt3xtPD//AAUz+GSKVYxy654Y12yQkYwCVtZNpOT19K8Hu7T7FfTW"
#         "cd3FcLDO8a3EBPlyhWKh13AHa2NwyAcEZA6VnQoYCtpSU1bzqL83qb1sRjKSvPld/KD/ACRG1rMpKoCQDwc9u36YpmHjYM43Y7MOtSFmAySfzpm/PVv1r2Fy"
#         "paHl812U9Ww9oWx0YHFdv8FgZvD11D3S8z+a/wD1q47UVQ2b5A6A8/Wur+Cl2Fi1G2UcB42x/wB9CvTyCqqefU79U1+D/wAjhze8spnbo1+aPWPBmqa7YeG9"
#         "c8P6b4G0rU4b6BTd6jdaS09zp6DIDxShh5OSRk45wK9y/ZL/AGLvib+0l4O1DxJ4I8SaLY2ul6gtrcrqVzKshdkDggIrAjHvXz7our6haealldSxCZNkojcq"
#         "HU/wnHUexr9Bf+CNeqz3XgPx7oyD/VatZTY/3oZF/wDZa+4zrG18ryypicM0pJx313aTPx/jDMMXgMmnWo25otbq+7t+pnfsC/s1eDLL9q3x/wDBf48eFNE8"
#         "STeH9EV4PtMTSQCUTRfvUDYPKP3Fehft4fDP4f8AgH4gfDK88B+ENK0WGO7miMel2aQBiLi3ILbQNxG48nJ5pvw+S98M/wDBVfxbCAV/tjwespGfvDyIWz+a"
#         "Grn/AAUaju5JPAN7GTvTW7lE56nbCw/Va+ap4nFYni3C1J1Hy1KSla75bunK+m26Py/GZniMVjKMpPScE32u4a6etz3nxRpsHiT9ny/sGIIvvBk6Eepa0b+t"
#         "eH/8Ew9Skn/ZrbTUbc2m+ILmM47BlRx/Ovffh8sWteA7bS2lVka2ktiAwOAQVA/JhXg//BLWC0sPDPj3wROQH0/WoZlUnkZVoz+qV4GGmo8NZjTf2alKX3uU"
#         "f1PnMFTnVyqvTemsH+El+p5p4W/Y/wDht+0j+1L8adF8d3+o2dxpHiOO5srjTnUMVmZywYMCCOAfWvnP9rb4BaX+zx8etR+Guh6pc3Wn21vbz2dzeFRI6yxq"
#         "2G24HBJFfePwSW20L/goN8adJ3AC90ywvEGeoIBz/wCPVhfE3SvCuof8FIvDMPiXRbLULbU/CA/0e+tkmjLpE6g7WBGQUr7DKuI8bhs2lGo3OjHDRmoabqnC"
#         "Wjt5SPssHnWIwOMUJybgqUXa/wD07i9D86YPDo1F3mS6jiBPG8k/ypi6GIJ5bT7QsjrjGzo30r7V/a1/ZzHxf/ah0/4ffDC20Hw/KvgoX0rNbfZ4rjbKQeIU"
#         "5fBAzjoK+evHX7KPxj8M/E8/CWy0Aa5rH9mDUBHoTtKPs5/jywUjHevusBn2W47D05uShOUedxb2Xe+isfT4HPsLjIx99RbV7PdI8ivkW3vZMzhRu6e1R3tj"
#         "db0AUYKgbt4Ge/rXQ+KvCnijwhrMmgeNtBnsdQtyA9vqMBimTPIyDg9O9ZV3ZXckDg5YBldSa9ONqvvRd0z6CnWjJJp6GTrdhKumwTbR8sjqxJH+Nea/G6At"
#         "4at5B/Bern8VxXqPiiwnXw5Fcu/yfbGVQT7V5p8WSD4Kmb/nnPE30+YivmOJ6d8rrxa+y392v6H0eQzvjKUl/Nb79P1M3w87z6BZuf8AngB+VXPJYn0rM8Fa"
#         "hFL4egXPKO6n8DWuWDN1r5vCONbBU5XveK/I93EKUK81bq/zP1U/4Iy6pol/+x2dLS9H2nSvGN+l3G38PmeW6H8QD+VfDf8AwUOtdT0f9tT4iWt2G+fXhNET"
#         "/EjwxlSPbivaP+CMXxstvCvxT134Fa1eBLfxZbJd6OHbAN/ADlB7vESB7ivVv+Cof7F3iH4oyxftCfDHQ5L3U7DTxB4j0y2j3S3NumSk8ajl3QEhlGSV5GcY"
#         "r5/CShgOI6kasrKotG/Np/ndfcfgGHxtDhPxVxSxto08Uvdk9rzcZK/ZcylH13Pzgt7u42kMtftr/wAEH/i3pPjj9g/SvCPjLxZYRXHhPxPqGjxRahfJG5s2"
#         "KTRAByMqDLKv6V+NWjeGtS13VYNC0LSZ72+uZhFa2VrEXllkJwFCjnOfy74r9Rf2S/gkPgd8DtB+H2pLH/aUYa71fYQQLmVgzrnvtAVc+qmteNMpo5jlioTq"
#         "Wk5Jp7tWTT09HY+84s8QcLwZh6VT2SqTnKyhzW92zvJuz0TsttWz8tf2uPhfZfCr9qn4j/DezaH7No3jfUoLMwSqyGBp2ki2lSQRskX+VefjTLcjH867b9qL"
#         "xVaeKv2h/HHibTXDQXniq8aFkPDKr+WD+OyvPjqk0bZznnvW6eHp0lGrq7K77s/UMDVxGKwdOq1yuUYtrs2k2vkzwn45aWYNU0+ZSQWtnQ/8Bc/419gfsXft"
#         "n/Ef4X/s1eG/BGi+fLBpcl3FBsBIAa4eTH5yH86+SfjvNLPc2rbceXczpx7kGvtr/gj38LfDnxZ+AmuQ65Gryab4seNMjOFkgjb+amvyrg+rhMP4p4uOynR6"
#         "q6vam9vkz+guDfrNbD04U5Wk1Jfc7nR+L/8Agol8bb7TWgnsLpEK43MDXzt43/aR8SeKtba6vzI0xbuDX3Z+0L+zP4M0Xww89miqRGeAtfCmoeB9NPjx7KOM"
#         "FBLj9a/bsfTzKGGhPBVVyydtI2PoM3o5jRUY1Kl7sfpPjfxvrSBbWOU56cGtIN8SyMiKSvpD4D/Anw9faekktuudg7V6p/woPw4OPsq/9813vJ6qivrFeXN5"
#         "GkMhxE4KUp7nxb8ArZn8bRH/AKa19y+DrUmxh5/gFfFH7OPl3PjKNxkjzf6190+C7UvZxnBwErzeHUoYGUu7PF4ep83NIwfG9uihvlB46EVwniXT4bnwrqsA"
#         "Xl9MnHTvsP8AhXoPxAPlswGK4aX/AEm0ubdh/rLaRfzQivo5xdTCyXdP8j6itTvSkvU/M39ry2MfxWt7vtcaDZsD64Tb/SuV+DMrxfECCNWx5sMi/wDjuf6V"
#         "237YMR/4SzQLg/xaCEz/ALkzr/SuB+FErw/EXTGH8U5X81Ir+G5/7Px2n2rR/Fr/ADPzzHQvldWP92X4Jn0T8MtBuPFvi+z0BYZphJ5kssUCku8cUbSOFx3w"
#         "v5ZPav2I/Z7/AOCfuq/G7/gnz4A8U2HwPs9T/wCEntJW8Rab5ttG0OmS/Lb3dlwGEkbYfdu3Nhgc5xX46+CvEXib4f8Aiix8ZeE9an07U9NnE1leWzYeJwCM"
#         "g+hBIIPBBIPBr6e+HH/BWD9rDwD8OIfhJp/iYP4XgP8AyAYLme2tmXzPMKbYZF2oW5KrgdsYr+i4wx/sEsPOMJcyb51JpxtJNe60+qa1Wq3Vj+f+JMveYqKU"
#         "ZNJO3JJRkpdGm01+vkeH6n+zb8Rbr9pSf9l/wxpyaj4m/wCEtk8PWEDXKQrc3QkKIC7kKm4YOWIAzzRrv7Jn7Rvhq+utP1z4EeMYXtLua2ldPDN3JEZInZH2"
#         "yJGUcBlPzKSCBkHFZOt/FrxfP8SJ/irZa7c2Wuy6u+pRajZ3DJLBcs5YOj53KVJwDnIAFdzp/wDwUh/bu0iMW+k/tg/EaFB/APFdww656Fj3/PNRiadaNXmp"
#         "ODVtU7rXytfTysfU4N0nh4qspc3dWtt29ThNQ+C/xZ0J4U1f4XeJ7UzwiaAXHhy7QyRk4DrujGVzxkcVj6lpeoaNdy6bq+lzWlxC2Jre7gaOSM+jKwBU/UV7"
#         "Lo//AAVL/wCChWi3Vzeaf+1x4xZ7x5HuRdXyzK7OgRjtkUgZUAcAYxxzXOfHz9t79pn9qHQdJ8N/HX4iJrltok802ns2k2sEivLGsbl3ijVpMooHzE4PI5rK"
#         "nVxcZpSpx5e6b/Jx/U6KlPCOF4ylfzS/O55fM0Y42DPsKhcBsKpGTxjpQzEnJpChfoc1rNuXQ5o2juU9VDw200b8FVIIzmtn4K6iyatfQg5DWyt+Tj/Gsy60"
#         "+Sa3dB3Q/wAqv/B+xeLxLKjHHmWTd+uCpqMuVannlCSXX+vzFjXTnllVPt/ke4fDTx14Z8JarNe+Kfhxp/iW3mtWiWz1C+urcQuSMSo9tIjbhgjDbl5OVPFe"
#         "yfseftv+MP2TrzXV8H/DOw8Rxa+IDPbXk86vD5O/BUxdeHOcjtXzzHCE7fma6n4X/F/4n/BXxE3jD4TeOtT8O6q9s9s2oaTdGKUwvjdHuH8JwMj2r9Pr0KeJ"
#         "w1SnUip8yWjlJLTVbXt6petz85xmCwOY0vYYmPNTe6+afddu59G33/BSvWdS/an0z9py6+C9jZTWGhHS77RLXV5MXKYcbzI6EowDjjBHyitv43f8FTfBvxsu"
#         "vCpk+CU9kPDniNdSuQniKKc3EQXa0Q/dLtJODuORx0r5g+Inxr+J3xf8Uw+OPil45vte1i3t4oItQ1J1eQRRsWRDxyAWJ59ea6H4i/tU/Fj4t2djY+PbzRLs"
#         "adfLd28kHhWwtpDIBgb3hhVnTB+4xKn0rCOVYNVcPUjQipQjy3U5+6tbJae9u97NHj1eFuHakub2Xwq0d1p/4F5+Z9V/CP8A4Ku/DnwZqOrtq/w18SJZXt1D"
#         "cWiWk0E7xsI1V9+SoIyoxj8a5n9mr9v/AODnwo/aQ8d+MdWtvENh4U8UM76dGumrNNCxl8wCSNH+UfM44Jr54+DPxy074R6lqWqX/wAF/AvjA6jbrEsHjXRG"
#         "vIrQhyxeFVdNjHOCeeAAMVg/8JToc/jP/hK73wRpbWj6gbqXQLcSRWewtuMChX3pHj5RhsgY5o/sPAzlXp+zcY1IpNqSfNazVk9mmt2ea+C+HqdCcIRkudWa"
#         "Unok01a910Psjwt+218B5P2+NZ+Mlv4/uLXwrrfhOGzfUL7S54ytwiRjY0aqzDlT82CK6jx3+0z+zf4p/a++F3xI8PfGXSZ7Cxgu7TXL1/OhjtEKyGMuZEXA"
#         "JfGRn8K+DW8SeC7n4jJ4iv8AwQ1t4ek1VJ7nw7pWpOrJabwXt4biXeykrkK7biCQTmvRta8YfsA6m08umfCn4xaWWBNvH/wmumXaIccA7rFWIz3zmuatlOFw"
#         "1aEoxqN+y9n7vI0lyuFndp81n0utDKXAeVV6vtY1JRahyWutuVxv8OrS8+x91+JPit8BNR/bN8GeKdD+Mnhi50+fwbfWl1fR65B5MUgkJRHcsArEdAcZ7Vch"
#         "1zwC/wC3XYXujeNNFuor34ayRia01eCRNyzAbdyuRux/DnNflEbxZLoLKGS3MoycBmVM+nALBfoCfSupvPD3wSPiHTbPw98Y9WjsZ/MOqX+qeDfI+xkDKbEh"
#         "upTNu6E/JtPrWFbIKFKMYKrPSnKHw30u3d2666LrbQ4v+IeUJRtCva0eVaLq3ruu5+nWi6V4Z1b9sD4gx6vo1hqZbw1pTwLdW8c4ClTyu4HH4Vxr/sqfAnx3"
#         "+0T4r8M674FaG3Gj6feW9vplxJbeQ8uQ7BUOAD6Yx6V+dfw90Wz8T+OToV78YrPwzZlZfK8Q6uLpYSE+4rCBJJFL9uCF7mr+qXviTwP4yvrTw78YZdRe1m8i"
#         "PxBoWq3IhvEXBDxvIEkKem5QfatMNlGNp1pU8PiJRl7OMdpJe7yq972v7u26uctbgLMKCc6GNcbqMVZPS3L2l1t+J7t+1L+y1o3gX9ne++Jng/UdRlXTvFLw"
#         "XtteMrLFD5jRoysFBzwAc18afEW3nu/BepRFDlbfcPqGFfQnjjRvjrp3wnvNT1/462Or+HLm8iS70m2+IMN29xI53B2tBJ5jAEfMxT5T1rxzxTbJceHb+EAH"
#         "fZyfyz/SvYnRr43L66qVlP4lddNNn5q/3H2vDOEzHJIRpY2p7SXPzJ2t7rtZfgzzX4eiU6S6MPu3B/UZrp4Qq8mue+H8qta3MHoyN+YxW87hOM4r5zKFGGV0"
#         "ne9l+TZ91j7vFzXmb/g7xjrHgjxHp/jDwxqkllqelXkd1YXUR+aKVDlW/wA9ia/XH9jn9u74e/tV+EYktr2307xjaQg614feQBy4HzTwD/lpEx545TOCMYNf"
#         "jU8u0ffosddv/D+ow67pGtzafd2sge3vba5MMkTjoVcEFT+Nc+b4ShmVNKejWz/rofn3GPAWB4wwsYzlyVofBNK9r7prrF/enquqf7eeKvDngrRPE58TaN4S"
#         "0mz1C8Rjdaha2EUc0vrudQCfzrxH9tb9qXSv2bPg7f6nBqMZ8SaxaSWnhrTww3tI4KmcjqI4wSS3QnAHJr4Dj/4KJ/tfw6WmkD9oC4uFjTZFcXkNrNcKP+ur"
#         "IWJ9ySa8s8XeK/GPj/XpvFnjzxLfaxqVz/rb7ULlpZGHYZJ4A7AYA9K8ylhZQjGMtbH51kPgfmMc4p4jOsRCdGDT5Y87c7bRfNGKjHva+mite6xXmnl+aV2d"
#         "ics7dWPUk+5PP40nlh+SM/WrDJGgyaYGjByK3jDX3j+mItJaI8i+OenBQZQvCagDn/eQ19vf8ECNRW68O/E3wyT/AMe+paXdoM/3kuIz/IV8dfHK283R751G"
#         "NrQS8/Xaf519G/8ABBbxWdO+Nvjzwi8+BfeFYbtVz1aC6Rf5Smvx7ljg/Failopxkvwml/6Sj9t8PazlGk30bX3xv+p9wftaaymn+HpYOwjPU+xr88Rqyz/E"
#         "CSQf8/H9a+4/20NYU6TcBXJwh/lX5/6TeGTxq+Af9d6+9f0jKbo4HDQ7s+zz+beJpxfc++f2YVW80+PKj/VivaGsI8n5R19K8S/ZMuA9lGCf+WYr3htmTx39"
#         "a9HNG44qy7I+mpx/dqx+av7LMBbxREAc5lr738E2u3TBkfwCvhr9k/TJP+EojdunnV95+E4Qum7dv8A6V87kr5MsXqfBcNx9yRxPxKUiZlBzxXE6cglu1iY8"
#         "M208evFdv8SWAuG7VxFhKEvUYf8APQZ/OvqaC56SPq3SvFn50/tqWEtvqGgSlRiI31vn3W4Y/wBa8m8A3gsvHGlXBPAvkB/E4/rXu37eWnfZo7Yg5+zeKdSh"
#         "/A7WH9a+eNGkeDW7O4GfkuoyPwYV/C/FEpYPjWpNdJwf3cv+R+cVqftMPUg+vMvzPqCyBv8AUotNt0BknuFiQH+8zbR+pr7l/ZP/AOCY2g/Gz4N+JfH3i7Xr"
#         "fw6ml3sekaVfa1L5a3eqyfcSTcyiCHOFLgM2WHbNfCGnXF3p+rw6nbcSQXKTRkjjcrhx+or9HP2Q/wDgqp8NPBXhLxJ4Z8feLdZ8Kx61fw6hJDD4NtdehNyq"
#         "bHaJZ3TypM/Mr8gHGRxX9KUqtdYKpKly+0Tja6v7t1zWSjLW3k/1P5q4pjmtqUcGpcrvzOG6enLdXV09b6/ofCvxg+DPjH4T/FDVvhP418LXNjrmkak1jeab"
#         "KCZEnDBQnH3s5XaR94MD3rC8T/D3U/BfiK88J+NNHm0jVdPmMN/pupfuZ7eTAOx0Y5VsEcH1r2z9sf8AaU8P/Hv9p/XPjn4Sl1Robu8tZLK511ke8nNuiBZp"
#         "9ny72KbiBwBx2r0PUf8Agsh+0bq5dvEnwz+EurGSUvI+o/Du2dmJTYct1JI6sTnPeoxEMTBRnCnGTa95XtZ2Wi0d1ufSZdVjUwy9vKUJadL+t9T5BXSdJU7v"
#         "tURHqLkf40o0uxkO2A7+M/JLu/lX1tB/wVs+IrzfbtS/Zf8Agnd3UGmRWunXcvgKLzbWWI/JPuJJkIHG1sr7VB4i/wCCmXgTxvbtp3xB/wCCdvwS1S0JmnCQ"
#         "aZdWci3kiBXuhJDMp3HGdv3fQVh7bGxWuFTXlOP62PR9lhJbV384s+Uf7KtsYG4f8CpP7Lt1P3n/AO+qsPeK/Koq5zwucD2H8qjaRiOR1rvtQevKee3VvuRz"
#         "WlqIyplbJBx+Vc9pWuXOmXcd/p85jljOVYc/hjuK6MweagZJMsWIMeOgx1z/AErkdJ0mW61WK1lUhGnw30zXk5hKtCtS9krNvdd9LHfhI05U5+0d1b/M6dvi"
#         "54txnybJ8f8ATvj+RpE+MPitThtMsm/4Cw/ka6rwZ8C/HHxDttRuvAnwz1jXYtGtBdau2iaJNdixgLbRLL5KMY0zxuPGaozfD9bMf6X4bmj5x+9sJE74xyo7"
#         "8fXivVUc5lNr6zqulzj5Mt5U/YXXoY8fxk8Qqfn0K0b6O4/rVq2+NV+hHn+GYj/u3TD+YqWTwzoEUhiuLCJGBwysSjA+mDg0jeFfDjDiyH4SNXTThxDD4cQv"
#         "nb/5EwnHKHvQa+//ADLMXxuhAxJ4Yb/gN4P6rViL44aSP9b4fuh/uzqf6Vkv4M0Jj8kMi/7szU1vA2ivwHuBz/z1z/MV0KtxTDapF/KP/wAijF4bIpfYa+b/"
#         "AMzej+NfhluJdLvl/BD/AFFTJ8YPB8nWO9T624P8mrmD8PtLJyt5cAfVT/SlX4eWbfd1Kf8AFFNbxxvFa0tF/d/mjN4LI+jkvv8A+CdZH8UvBUuM386/71of"
#         "6Gpl+IngVzzrqj/egkH9K4xvh7H/AA6u4+sI/wAahf4ePzs1hT7NCf6GtFmnE1P4qMX/AF/iJ/s7JpbVJL+v8J3R8feCeq+JbYex3D+YqWHx54WYbY/Etn/4"
#         "EAfzrzWf4f3ufl1GE/8AACKgPw91AdLq3J+rVnLP+IYv/dl8r/5stZPlMlpWf9fJHqf/AAluhSnMeu2JPYm7j/xqtrHiXTItKuZpNatSgt5MhblDn5SAAAea"
#         "80/4QHUuhe3P/Az/AIUHwJqcaFliiYjssnX9K56vEOfSg4vDPVd3/kXHKMtjJP234L/Mf8ONSk+3zWksoUywrsDHGSDyPriu0WC5YfMjH8K87g0+aW4W1t4S"
#         "0hbAUdc/0q0+j69b8rBIMeko/oa8LLMzrYPCKlKm5JN6r77bM9XG4SniK/OpqN+n9M7lrObOTG35Gtz4afETxj8GvHVj8SfAc9lFq2nCT7K2paTBfQ4dSjBo"
#         "LhHjfKk/eU46jmvJy3iaHjF0Mf3ZT/Q0xtQ8Urx516P+BtXTVzzC1YuE6Daen9aGNLL69OSlCqro+s9M/wCClv7QulOn23wN8ItQRI5I2iv/AIPaPtkV1Knc"
#         "EgXOAePQ81518bv2g9Q+OCaWdV+GHgHw4+lxyIr+CPCUGlfa9+OZxDgSFcfKccZPrXhsmo+Kxybm9/EtUT6v4pTk3N1/wKPP9K86OZZbhpqdPDWa6pf8HzPQ"
#         "lRx9aHJOrdP+ux2csisM5/WoXcKM/rXHv4g8SouTdSn/AHrf/wCtUY8WeIlb5pFP+9AKU+IcNJ/BJfJf5ihllZLRr+vkQfGBpJdLvYw3Dabux/uvn+ld1/wR"
#         "28YT+Hf2x005GwdY8L6ja4PcrGJwP/IVcLqxudftLw38gZ5bN4xgYCjaeMVo/wDBMTUrDQ/26/h3d3lwscU+qyWrs5wD50EkWPxL4/GvzHOKsoceZbjVs5pf"
#         "LnV//Sj9O4Gn7GtGn1Uo3+en6H6B/tQX11qGi3IlJ6EZr4m0hDD41dDnPm/1r74/ak03TP7BuJbdlztPANfB9tHt8eShD/y14/Ov6gzFw5cNKPc/QeIoqOOg"
#         "/Q+2v2UdTWKFIyefLHevoD+0UPOD+dfK/wCz1qc2myxuXwNoBr3hPFA2D5z0r2Mww/taqkux9NQqL2SPm39nH4dT+HtQglu4Np35Iavrfw7GI9PCgD7teN63"
#         "8RPhLpuvq+ma/brGD1iPFdnpf7QPwpsbNYm8SRk7ecmvmcFRqU6Hs0j4Lh1qEZKWhn/E+Fvtj7Qc1xVvaMH8wnBzW14y+Nfww1O6Yw+IEII7CubPxM+HrZSL"
#         "XEya+mw0X7NJn2kHTatzL7z40/4KH6UIrHVnSMf6J41ZiR2EkP8A9avlCCaGIrKTgqwP5HNfY3/BQiSw1bw94ov9LnEsL6rp11HIp67o2U/rXxiI2MO4Cv4e"
#         "8S6csNxhXS/r3pL9D84qq2Iqx7SkvxPqWwuYr2G3ETBmmSPaAepKivSPhn+zX8Xfi/4ps/Afw28Ppqmt6gzLZaVBdos07KpYhd5VSQoJxntXj3gp559N0XUN"
#         "x2tBA2fy/wAK/VX/AII1+KPh/wDDnVPHHj/xP4a1LVPEmk2mk3fh218P/ZTqklubhheLALggGMrgShPn2cDqa/oLDV51MmqYz2blJRjypO13OyV/K7u/JM/n"
#         "jO688vrxhGSSbd2+ltz81viP4C8afDTX28P+LtJezuQu5VLh1YZIyGUkHkEfhWHDbahcrvhlRhnB2tnB9OOn0r7K/wCCvHhnwLoXx5v7fwloc2labq+sXOra"
#         "PpN3cwvcWNlcIG8uQRO6xfvC+I85A61L4W/af/4Jf+I/hj4Lsf2jf2UPHmr+LPDvhK10PVLzwprsGnWl0IHkK3A8sBpJWVwGaTJ4xmpx0pUpQq0qc5Qkk7Ll"
#         "urxTs9UtHo9TuySq8fguavKMZptdeV2k1daN67o+MmtdWjwCy49cf407yL8DmRR6Er1r7Ff46/8ABGGR7hT+xV8XlWNnks8fEZszYVNkUnPy5bzNzr0G3Ap2"
#         "tePP+CIniazgtLD9n/47eGZLSaZ/t2leJ4J31FH27I5VuC4j8v5sMv3u45ri/tGUXb6vVt/27+k3/XzPYWCg1f20L/P9UfHCxX6nh0/KpMXw+8Y/yrQ8SXGg"
#         "HX75vCq3a6Yb2U6at+6tOtvvPlCQqAC+zbuIGM5xVIzAnknmvVUYWvdnlylK9tBY5r6LDAR8cg81iWt4ltrse4YxdjOP96ugtRZSw3BvruSIrbk2wjjDB5Oy"
#         "t/dB9e1cdfpOuss4J+WcHP4ivOzKvKioON3ZnXhKSnzJ9UfUn7JH7dXxt/Yp1nxBrvwS/sj7T4j0+3tL06tZtMIxBcJcRSR7WGGDoM5yCCQQa9xv/wDgvP8A"
#         "ty6xdNdar4d+GlzuvftHlz+DUZR+8aXywN3C723euQOeK+LYbOYndj9Ksx2TnqPyFe1iciy/MK7r16MZTe7aV9kt/RI8+jm+NwlJU6VRqK6XPrPUv+C037Xe"
#         "t6fJp+oeDPhoTLHtluf+ELjMrv5LxNMWJz5hVgd/XMaEdK+d/wBoD4v+JP2hvjR4g+OHinRNK03UfEd6Lq8sdGtzFaxPsVMRoSSB8oJyepJr2z/gnt+w3p37"
#         "Wvia9k8U6lfRaVp1zBaJZaWwW51C7myUiVj9xQASSOegGOa+nP23f+CGMvwL+GUvjHwLZ6rY6nb2cl1FpmoamLyG+jjXdKiP95JVXkDocY+mNCPDuU5jDD3h"
#         "TqzTSWza0b/Jeh8jmPiBSeMq4St7WcaLgqlRQbpU5T+BTntFu68tVdo/MlIXJyVFTLEP/rVcurSNDhTxVYsqdq+v9mqa1PV9o57AsSipVjjHJXPFQG42Aueg"
#         "GTiv0T/ZA/4In3fx0+H8Gs+LG8SXmtTWcdzd2WhTRQQacsihkjd3HzyYIyOme1ceLzXL8touriZqEV1ei+88bNs5w2USpQqqc51W1CEIuc5NK7tGOtktW+h+"
#         "eDoq9qhlwOuBXtX7b37IPib9kH4qN4Nvr2e80+4eQWNzdQCKeN0OJIJlHAkX1HBBBHWvFmgkfqlbRxMMRTU6eqauvQ7svx2FzHCxxNCV4SvbRp6OzTTs0000"
#         "01dNNFeVgT96onx3H0q01mx+6OTX0n+wt/wTL+Jn7atpda/pmsvpOlRXL21pLDpxuri9mT74jjyAEToXJ68Vx4rE0sLTdStLlit2zXG5lgssw/tsRK0bpLRt"
#         "tt2SSSbbfRJNny+WI6/hUUty0QyB+Ve4/tu/sS/Ej9ijx1D4V8aTLfWV5uFhqSWzQlmX70UkbcxyDrjkEcg14TJcK5Kla5ViqdWClCV09V5o7MBisNmGHjXo"
#         "Pmg76+admmnZpp6NNJp6NHOQXzReOXi6b2bt6rX0b8B/2RPh58ffhO3jF/2yvh34J8Rw+IpLCXwt45uZLXfaCIMl2kyA5y2V2kY4zmvnG/tSnjeGdSBuZD+Y"
#         "Ir0n4R/A/wAdfHf4o6F8H/hzoy3+u+ItRSy023YgAu2cszEHaqgFiewFfMUaWJnGslPltNu+m3nfofRzrYejKnKcb3ij1ef/AIJ3ajJe39po/wC2X8Ar77DM"
#         "kIkX4gPALl2Td+78yDDADgtnGeM1h+O/2DPi34B8Eaz8Qbr4k/C3VNP0OyN1eLoPxOsbu4dAcYigGHlb0VRk1k/tDfsc/Ej9m/45yfAXxq2k3uqb7dbO/wBN"
#         "dvsd2k33JI3lRW2ZyCxUcg1Y/wCGMfiRZyMs6eHVeJypMev233gcHB4roo4bFzjGSqrlaTV0tVptqtyo4rB1Iu1Jv0bPIhFICdxP50bMn5j+Veqah+y78RbQ"
#         "ZMmjsP8ApnrkLfyrJu/2efH0X8GncdQNSX/Cu14eqttTmUr9LHCAR/dP5GgpHnmIY+ldTefBrxtYn98mnr251OMfzqhcfDXxhHkLbWj8f8s9SiP9a55e0j9n"
#         "8Dpir9TifF0UEckFyi7TIGR+OteXfsz603hL9pvwNrDylFsfGentI2eii5QH9M16t4otZvscMjZ+Wf8A+tXhepGfwz47mvITtktNU82Jh2Ik3A/yr8f8QOfD"
#         "47CYtqyhUT/9Jf8A7afe8I1VTqNLdWf3P/gn6wftFW+oxQ3tkbsusbuoO7PQkV8bkDTfGrTXD8eZ/WvoXxH4P/aG1/T/AO0b+1doruBZlYgncrruB/I14trf"
#         "wi+I95rjW66WPNLHOVNf0/m+KlVo0nRg5ODT0W5+nZ/iq2OrxqQpNWPYPht8UtB0ryo5boKeBktXrEXxc8MGNSdUTlR/HXyc3wF+L9oizNp8oHYpG1TL8LPj"
#         "AqhRDc8D+61RPiHHNLnwzOaGb5hS92VM+aV+K+uFQf7buM4/57GpP+Ft+IjwdfuvwnNcONFuv7+Keui3PZq/k7/WXiFO3NL73/mfOqVtmdqPil4hY5HiO6yf"
#         "+m5pf+FmeJslh4lux/23NcWdKnQ7S361JFpFw5JWQdO5q48RZ3JauX/gT/zD2ku57ndXs/jD9kXX9V1G7a4nhnIaSRst8k645+jV86R3KRx7RHxnFfT/AIS+"
#         "GfjTwn+yr4n0jxn4ZvNON/p89/prXMWFubc+WVljYEhlyDyO9fMaaa7whlcYxkn0r53i6pUrywmJlvKn97U5IdLVO/c9/wDhlqcV38PdJckbltAh+qkivXvB"
#         "vw8+Muv/AA+1X4teFfDGrTaD4ejzqeuQsY4bUHAx5hYZPIyq5IzzXdf8EvP+Cc9/8bfh5Y/Ej4+R6lovhOGRm0+yRfJn1lS2cqx5ji9Wxk9q/VOL4X/B3Wfg"
#         "nJ8CB4OS18LSae0A0fSFCN5IKswjGRmRgpGTySeTXrYnxwwmT1MHlODtOs/ZQm2/dinyqS03ku2y6vofkeZZfSljqrltzS/N7H4aa5rt5e3DSzX5mYn5nabe"
#         "SfckmseW9mJzvJz+VfpT/wAFn/2cv2PPAHwY8G+NfgFrct9r6eJprTWEbQns5tP02S2V7a1uQIURnjkBVWJZmyeSK8G/Zl+Hn/BKjxd8BtIj/ak+KHjfwt46"
#         "i1q+TV7jwxpj3MclmdhtZG3EoABvU7RuyRnIr9wrZk62GjXSm021bllzK19XG17aaadUc2Bp06q5bxT/AMSa+9af1Y+T47iQnduB9jUwubocgV9oz/swf8EY"
#         "NT33Wkf8FG/Gmlq1zLJHBqvw9MjLAChjjJVf9ZgsC3QkVm6z+yH/AMEyNQt7VPA3/BU21huBfzrqH/CQfDy7WIWoY+U8JiAJkI25DcZJxjFcSzShezU1/wBw"
#         "5/8AyJ6X9m1paxcf/Ao/5nx695ck9fwxR9qnPG4/WtTxFYaTp+u3llo2qLfWcF3LHaXoiKC4iVyEl2nldygNg9N2KzpY1LcD8q7Xz73POuk7WHRPMTkyH86z"
#         "9UdY7t3IyeD+lXlBHIFZWttL9rxt6oOgrmxs2qKfmbYdXqno9tfRPCkmD80akfiBVqC6hZhn9ax9JdpdKtZiud1un8sVv+BPCniDx9400jwD4WsPtGp63qMN"
#         "jp8Gcb5pHCqCewyck9hmvu6OKl7KMns0mfK14U6Sk5OyV7+Vj72/4IW/G7wb8NfjXPpHjTU4rS1h1S01gTStgBI1eGU++0SI/HOFNfq3/wAFNv2gvghZfs+2"
#         "/iOT4kaPNHbLPqMTwajFJ5kCwOrBQGySzOigdya+Mv2Gf+Ca37OPwu8XaD4J8WaJB4r8Q6zMtlqmu6pu8qIMMuttECBGvBAb7x4zX0b8Sf8AgkD8BPhf8N/F"
#         "njX+05/E620StFo/iG0V4be2LDco9ZACBu9F9a/LOIq3ClfirCYvFV6kKsLckVC8ZqTcVrf3bN6trVH5tl+ZZpn3D+e/2Lh1VwdVxdWTajOLpQi5SgnJcylC"
#         "K5dLqWvkfz2XTSz3DyhCoZywU9snOKgeMiQIw619m/8ABQ79g/wx8F9Ih+Mvwh0+W28PyXSW2s6UZC66fK/EcsZPIiYjaVP3Wxjg18hXdigZTzX7DhZRxmH9"
#         "rSd1+XkfU5NnmBzrAxxOG+F6We6a3T8/+HIrOySbKBfmZSF+uOP1r+ib/gjv+1J8HvGnwjj06fxhptnfa1bQX0Vvd3axs0qxLDND8xA3I6H5epBBFfjH/wAE"
#         "7v2UtA/aY+Kl9ZeMriddC8P6aL7UoLaTY90zPsig3dUDEMSRzhcDrX7BfCf/AIJH/Af4t/s5Wt5oqt4LvjJONHn0KMGEIpCqZ0PLksGOchsGvzzxFqcO1cte"
#         "CzSrKlGTiueMebllurx0bWmttbHJgcyzCvx/hYZNQ9tisNCc5RbUYezmlGUXJv4neLj0Wl97Hwt/wcU+OvAHiz4+WNl4Q1C3vGn1CW7aW2kDKyJBFC0mR1Vp"
#         "EbB6HGa/Nq4CJwPSv26/b0/4JS/s2/DDwn4blv8AQpdcju7E6fc63cTtHfpcRKDvjcH5UIOVXoMYNfjd+0f8MH+B/wAZte+Fy6k17Dps6mzvGXa01vIgeNmA"
#         "6NtIz717vCWY5XXyDDwwM3OnCPKpSVm+X3dV02DLsXUo5/jMpxlN0sVGc6s46ONqs/aXg02mlzpdH+JylpLBvBY8giv2M/4N4v2hPhf4X8DWXhPxHrltZXOm"
#         "veabcNO4URSTz+bDIT2WQHbu6ZGDX46eCPDGu+OfFuleCfDkAe/1nUYbGyVhx5krhQT7DJY+ymv2k/YE/wCCYHwJ12DUvhdp81zpeq2Oj+ZP4ntpSby8uAQu"
#         "5geGjDjOzHAPGK5+MamVYjIq1HHycKbjrKKu4ra9uu+xOeZjWwWd5Zh8FD2mMlWU6MHblbgnfnbasmm0mtb7bHB/8HP2ueDPEemeGrjQL62uLxteih8yFg3m"
#         "eVCfMbI6gZC59q/G6azuFP3efav3s/ai/wCCTXwk0H9n/Sbr486hc+I9VuNRkgXVLK5eGXS2ZSVFuScMMDJDDBPB4r8ZP2mPgvffs9/GbWfhTe3wvU0+VXsr"
#         "4R7ftNtIu6KTHY44I9Qa4+E4ZNUyinh8FWdSNJOCm1bm5W9Ut7f1sd+UZ3iFnGKwGYUfY4ucniJU3ZpRq2a5Wm72ulK9nd7bnhXiYz2mvW1wc/cU/k1e2/sx"
#         "2vi/xB8b9A0TwP4mfRdVuZZxa6mkrI0AERL4KEHJXI4rybx3HgW8wjx95f611/hPXvEHhLVNO8Z+E9UlsdSsJUuLG8gOHikA6j8CQR3Br0cFCeHzGtGD6xex"
#         "9fmCWJy+KtZuMkvXZXPun/grb+wd/wAMdt8LviF4Y+MupeJJvE+jo0s2sMi3FldRRxSpsCk4iIl43cjHNefP8F/26JkEtj8W/BzmRA5KePrRT8w3c5j688iv"
#         "Gfj3+1x8Zv2jtK0TSviPqumG00ETNp9vpGnpboJZQoklfaTuchFGe2OKw2/aV+JCQrayad4Wl8tFQed4dgdyAMAknkn3rOKxaw0I42qp1EneXKtdXbRWStGy"
#         "HglSpJxow5Y9I8z0+drvW57rdfDT/govpZCWHxy8OR4OFWD4hWJA/wC+lArz3Xvi5+25Yavc+H9a+LV/cSWczQyyWeo28sLMOuyRVw49xxXm+pfHnx/qEbRP"
#         "ZeG4twxmDw/bofwrH/4Wn44gXYl9bKo6KtrGB+QrCEcLTnzSSfpFL9Wev7WpKHLFtf8Abz/yO58eR/Hv4pm0bx7qV3rBsUdLQ3E0OYg5BYDGM5IHWuck+E3j"
#         "aEHf4fk4BJHmR/0asd/jJ40U4Oo22f8ArglIfjB41mUhdQiHH3liAxW31vArRJ/cL2VWUrt3+ZheLwF0SVhgFHVv/Hq+fPicBH4tvyOrSK4/FAa968SPdXGh"
#         "3ZJyTCzH8DmvB/iski+JfNYf6y1Rv5j+lfkvilJVsrhJLaUfykj67hJezxck3un+h/Rb+zn4K8KfFX9lbwD46Olozar4A0i5J2j7zWMWc/jmvCtU+FGkx/GH"
#         "+zotMTaZmABX3r0T/gln8Uzr/wDwT0+F14Jw6Q+EEsmJ7NbzTQEfh5dZia1Fqfx62R4OJzX7DwTjMbLAynKV4uCkte6P6KoXqYWnOS3SOs8ZfB7QtG0GF20q"
#         "LLJ1KCuSTwDoOwf6BH0/uCvZfjpeiz8KwP0OwV4UfFUmf9a/4V6mAr4jFYZTk9bs87FyjGu1Y/C3f8uCCeO1KglJ+ZTjtX3j+z3+x/8A8E+/2pfCt9q3gDTP"
#         "ibpWq6SobUtFXxDbTSpGc4nQOvzx5445B61u6/8A8Eh/gRremPc/Dn9o3X9Ju8Hy7bxb4eSaAnngy2+CvTqRX8f1OMMmw+KlQxblSnF2alF6f+A3+8/JZZjh"
#         "oT5ZOz8z873WQvkfypAZ0bK8elfSfx9/4Jr/ALSHwQ8PXHjkaFY+J/D9sM3GseFLr7SsK/3pIseYg/A4r518yA527SAcHB6H+lezhcdgMxo+1wtaM494u+vZ"
#         "9n5PU6oVY1I80dUfoL/wTF1DQ/2pv2Ztd/Zi+M6tPbaNeS2fhrVi/wC+sILyElodx6xiQB1Xtg15L+xT/wAE2tfuf2gfEb/tC6FJ/wAI/wDD7W2spLC4Qqur"
#         "XqNmNP8AahC7XbHBBA9a2f8AglfrV5Z+F/iCfDwzqNpc6Zd2aD+IruGPx5FfaXxS+MrXbrOBHHLGqrdFeMzFPmz64+7n0r8G8RM6zfKM1rYelO8KiXLr8Ddn"
#         "Ll7c1389T5jH5hisJiatOm9JW+W23qegN4wur+a00i0uVjjEiQwxRAKoUYGABwAOgA7Cu1tfG02hfEW0jkvgYIQsLqTwc8H8a+TfBPxkt4vGlp/aE+VilLnM"
#         "mBkevpWpqfxruNZ1a+1H7cCpuso2/uOlfi3+005c3VM+WnNrcqf8FjYPEus6ToHjm28aaxc6Xd61LaatpM2pNJZi7jjBgmRD90+Xlec89K+E7TVLqwgktref"
#         "ak4xIvqOo+lfe37S9hc/F79izxDfw3MUs+l61pl7EZpgnO8o3J7kHpXk/wCzB+x38IPiDpVtonxJ0PxPf+Kf7ZL3UOk6pDFpMGmmMeWZrhcsspc/dXk9K/uz"
#         "wf4rkvDCnjswm37KU4uT1bSd1e/ZNLV9ETiI0pVE725rff8A8E+ZY7qWUY+0HPoX5NRTb3JPnN+DGv0d/ac/Zp/ZB+Cf7Ml58MNC8X+HPAmueJPms9b8Sabc"
#         "P/aHkFJJYFlCs0Uh4UcY9etfN9l+y/8AsL6T8PfD/irxz/wUn0T+1NYljj1XQvD3g+5updFeSFpMzbgC6I4WN3Q8FuAa/ReF+NcBxRlrxtOnOMHJxjdNuSj9"
#         "r3U0le63e3fQJ5ZWi1yNPT0/M+aXtlbkyMT7mmi2jBHzsas3HlLdSRW9ws0ayMscyKQJFDEBgDyARg8+tCbehjzX2kYwlsefJzhowt7W2fAbd+dZ/iWyt4Ly"
#         "IryGizz9a14QmOSBnsTWL41ikD280R6qw/lU46MY4Ju17WDCuTxKV+53PhVLd/Ddm5UcQ4/ImvTv2SdXsfDn7VXw21+UhVg8b6cHJPQNOqH9GryDwFNPJ4Vt"
#         "sgnaXX8mP+NbSSyW8qTRO6OjBkeNiGVhyCCOQR619ThXHE5bBNbwX4o+azLCut7ag3pLmj990fvBeaHqMGoNcWkVzG8MvySIjKykdCD2Na+vfFn4za74c/4R"
#         "DxB491i80zgGznuMqwBGA3dsY71+Hfw/8W+KPGXjbT/DHjT9ozUfC2mXkrLd+IdX1S9nt7IBGYM6RMXYFgF47sO1ehy/DH4WzqwuP+ClmgOQCcJba2STgcdf"
#         "c/lXztbIsLGUfbzUpR1X7qUreaavZ6ep+TYHwizmnh5xw2YckZrlmo3ipLtJe0V15O6P0J/bT06fVv2SPiPY31vmNfCk8w344eJkkQ/UMgr8e31S6lCkt2He"
#         "ut+JMP8Awjnii78K+H/ja/jDS1jTZq9heXa29yGQMy+XO275TlSCMZHHFcubOFR0zX0WXYSrhsO1GeknfZroujPruEuFv9UMJUwtSr7VuV72tbRLu+3c+2f+"
#         "CMPxA0PS/EPxA8MatrNnZ3l7p+nz2v2y6SHzY4pJlkVS5AJBdTjOea/Q3wZ+0Prnw5kZ/Bvxhs9NLAho4tftyhyQeUMhFfg9FBASGcYx3zjH5V6f4G+E/wCy"
#         "NrvgzT9d+In7XOoeHdbuI3OoaDB8Prq9FmwchV89ZAsmVAbIHGcdq83NcjwuJlKpiZXUrXXs3PZdUr6adVbz1OHMeAauc59LMsJjJUKll8PutWSjpLni9bbI"
#         "/Xvx/wDFg/FPVf7W8efFzTtSnAwv2nXrfag9FXzML+FfmD/wVG03wen7U73nhjWbG+Fx4asjevYXSTIkwUrtLISN20DjNebfEn4dfsneGvBN1rfww/aj1LxR"
#         "r0VzEttoN14BubBLiNid7+e0hVdgwcEc54rzI3hHywxhQewFXlGCwmDd6T9xXio8jguj0Ttp8rG2T8AV8gzqWYVsXKtUnFpt6t3tq5c0m3p1O9/Z813RvBPx"
#         "u8GeLtWuUgttM8V2FxczucCOITAOx9AFYk+wNfrwv7UnwI8DeIn8Q6F+0d4X0+5jnZoLqz8SRq4BOeqnp7V+IE93cbSuSc/lXV/COL9lqPTb8/H7wn46vr5r"
#         "hP7MPhDUbW2hSHb8wkEyks+7oRxitM1w2Hx0lzJ2StZJO9/U7M94EocT4yliKmJdGdNOzitd7qzummmtD9jPiL+3z8JPiU8LeOf2qfD2qm2BEC3fiBCqZ6kK"
#         "BjPv1r80P+Cn3j74feM/2kbfXvh/4p07WbSXwvaJPd6XcCWNZVLAoWH8QHavPfF8X7C0/hq+i8A/Df4nw6y1uRpdxq+v2D20U2RhpUSPcy9eAc15lDpiIoUE"
#         "Lj+6MCuLLsBHBe7h4OMVolZJd9EkVlPAdHI85/tOrjp4ipKLTc9W723bbb2Vrsw/iLdxjS7eVF6XWD+K1q+DNYs57fSX1dCbM3Fv9s94RKok/wDHN1VvGujw"
#         "yeHmaSTlLiNh+dT+ELW2bw1bjIJQuuOvQ0lTxCziak9HFP7rI/QlUorL4tK9pf8ABP0t/wCCkHwYs7X9kG+8X+MLLw1psfhnx/aReA49Fs4k87Tb6GMwWqNG"
#         "oDp9mDTsSWIdTk814v8ACrwL+z1e/szeBPEPjPSfEMF3erqNve3uj6BaXNszw3A2vK8vzhyr4x0wvFfLmr+NfHmuaJb+GdX8W6te6dZMDZafd30ksEBA2goj"
#         "EhTjjI6DiodO1PxFa2X2GHUb1IAxZYBM4jB7nbnGfwpRwtSEVGctnfRW0ta1tevvddTnwU4YSLUVe/d363v+mh9VReAf2Ubp28vU/GaoCeE8H2AB6+/tUeof"
#         "Dj9lGNP3WoeMWPfPhWyH8jXytc6hrQJJ1G698TOP61n3OraoOG1G5I953/xolUUNG3+H+R6UcQpaqCZ9EeMfAXwutNSH/CvZr6a0KfM+s6XBDMH7gLHxj61l"
#         "x+G9MtCHlt7YAfxOsQH5V4D/AGvdsxEk8pOf4pm/xp4v3cfPOefWX/E044zDQjy2uzVV6jd+Uu/EY6K+uavFpNssds7yiJUOQODnHtnOK+bvi7Nb/wBo2NwE"
#         "zvtMc+xP+Ne+ahNZpbPNcXcagKesg546Yrwb4xaXLBbadclT1kQ/kpr8w8R+atktTlS0s/8AyZf5s+l4Zmo5gr9f8mfqN/wS/wD2kdH8Mf8ABP3wt4be7Cy6"
#         "Xd6nbON3TN3JMB+Uor0j9n74hw+Ovja1/BKHAk6g8V+fX7CjeJdV/Z31bStEkObTxNKSDnCh7eI/zQ19mf8ABP7wN4stPGH2y8iLuX+ZscV+p8EVIT4KwtSM"
#         "dXRim/8ACuX9D97yvGYjEexo8uiVvuPr39qzxdDpXhKEM2CE/pXzCPHMzDcAea9m/bJbWbnTILSC3YkAAnFeIWnhPWGtYmNsMmNe/tXuZZGFDAwTW5eaOaxk"
#         "kkfBH7H/AMftQ/Z4+OOhfEG0uWjtUuVg1WMNxLaSELIpHcAHcPda/Xu08P8AhfVvE2m30OpRWdhrTruu9gaNS4yrsvTa2Rk9q/De3htZwEdyNw5BH1r9X/2K"
#         "fjFp/wAYP2Q9NimuHbVPDkK6dfyynOJYxmNvoyV/Cvixkkp4anmtNfDaMv8AC9m/R6fM/Fs6w9rVl8z1j4g/A/4i/DbxhOdOP2O6O54IoJMxXMfOfKJ4cEc7"
#         "G65r5t/aj/ZL/Zv/AGj7B4/EHhnT/AfjYBhZ+LNHsxFbXMuT+7vIFwME9WHKnnmvp/UP2nk8XfACbQdThS91HR8ixuJGxIFGfkbvxyAeo+X1r5B8W/tH6J44"
#         "lubHUpQkzEqJnAySMgBx7dM9RX4VDFZnk2NjiMuqyV9dPyktpL1R89DF18PK9CdjzL9hH4UeN/2b/iz8QPAfxL0Y2V3b6daurqd0NyiyMVlifo6MOQRVnxt8"
#         "Vbm+k1gi7+V712X8ya19d+Letn4S3thKFu5dPvCtpqUkn762tcHdbkdWQt8wPbNfN+oeM/N0m/uDeEkzncM88ivSzbGVeJ8dHFVUk0oppbX6mlepLGVvaS3s"
#         "jrrL4o3a3Oo3z3J/dwHaQ3c0mg/FrVzpa2kdy5EsuWOe1eRxeJDFp0/zndM4B57V0fgux8Sax4ffXtLsY3tYbgQuxkAO488DuB3p18toU6TbS3W45YZKGx9r"
#         "fC7xZoXiz9mXXPCPizT3v7XU9TtV8lb77PsaM7w5f0XqRXYfs9/tG6dod/P4W+Geg6fp3hfSSIodWSAGWe7OCfLDdST1c529Rivl7Xtc8SWHwQsvCfhGN7xV"
#         "umGt3FkQxV3XgAeh6E9gK0/hXqWo6dotjpGra7HEmnQkR2enxhnVmOSXf+Jv516mUOMOFJUcXiFGgqlRxhd7v7Tit3/LdWs7voc88N7nPe1jd/bu+NMPxD+K"
#         "8elwa9c3tvoVitqHmumYGdjumYZOMk4BPfFeDSGK5AmjtJGA/iBY4/ECvrj4GaL8NW1R7+1+Fmmz3Pm7pbnVI/PLMSCTluAfWvr3wJ4r8GW2kwW7aX4ct2Cj"
#         "FtHoEEzEcc427V+hNfrWT+PfCvCWR4fKsHgqlSNKKTblGF3u3a0t22zhWBnWm3zr8T8hBFZyHbGg3Z7yg/p1pstq8XBXHtX68fHC2/ZxsPhzqXj/AOMfw/8A"
#         "BdvpOl2pmvtT1XwvBGsa8YBMRUgk8BerHivx3/a2/aP+GGv+PJ9T/ZnOm6dpSlh9iTRpoN4GMOqzE4P+yDX6Vwx48cN8Qxalg61O3X3ZRv2veOvyNqXD+PxM"
#         "/wB00153t+pr2F49lZXlmlhaSfbIVjMs8W6SEBg2Yzn5ScYJ9MisXxgHSztpCAf3rD/x3P8ASvHJPj/8UW+ZdeReP4bRBVHUvjP8StVjWK78TzFUbcqrEg5x"
#         "j0r6jE+JPD9SjKFOnUu/7sf/AJI9KjwjmsaqlKULLzf/AMie+eBfGmnaVaSaTqzGJN++GYJkAnGVOOnTNbU/jbw03Kaqp/3Y2P8ASvlw/EPxw/XxHc8+hA/p"
#         "TG8b+M3GW8R3n4TYqqHizSoUFSjQk0tr2/RhV4FlWquo5pN9m/1R9QHxfoMh+S7kJ/2YGp48VaSo+We5/CJq+V5PFviuXh/EV8c/9PLU3+3fEDj5tbvWz/09"
#         "v/jWn/EX5rbDfj/w4f6hr/n6fVZ8ZaUOWiuW9zF/jTH8d6ZF832af8So/rXyo2qaq33tSuj9bh/8aiku7tv9bdSn/emb/Gsp+L2Kfw4b/wAm/wDtSlwFR61f"
#         "w/4J9Uy/EfTFbiD8DcRj+tVbj4naUoyTCo/2r5B/I18uMWk+8Wb8c0fZ5GHyxEn/AHa4qvi3mkvhoL/wL/7Q6IcCYNf8vPw/+2Ppz/ha3h5BtNzZZ/2tQWmP"
#         "8XfDiAlrzT/xvxXz5ouh6Fd6a0+pz3Edz5pVI0hG0LjhiT71lvGEPKBcHqcDNcsvFTN4xTdKOv8Aev8AobLgnAXtzv7v+CfRlz8afCcTYfVtNXJ7XRP8hVWX"
#         "46+Doh8ut6cT7Fz/AEr56JzwJE/77ApfLJHE0f4zD/GuOr4sZzf3YwX3/wCaNo8E5alrKR7zP+0J4Vj4TWLX/gFu5qrJ+0doA4TV4/wsXNeIxWhmOImDn+6r"
#         "Z/lV238JeI74gWPh+/mJ6eVZStn8lrhl4o8STekoL5P/AOTN48G5RHdSf3f5HqmqfH3w5q8AtbzVp2jDbtsVgRkjpnmqkHxx8N6crLp+p6igY5KragDP4muP"
#         "074F/GbWHCaP8I/FN2zdFtvDt1IT+UddFpX7Fv7XevsqaT+y18RJy3CmPwbec/mgriqeIHENWp7S8ebvaV//AEo6YcL5XCPKk7dtP8i1N+0Ja7vk1LViP9mN"
#         "RUbftDWmeZNYf/tqgrqNJ/4JZ/8ABRPXsf2V+xV8S5d33f8Aikp1/wDQsV0ml/8ABFT/AIKr6yN2nfsJfEFge8+lLD/6G4rmnx1xTLaX/kr/AFuax4ZylfYP"
#         "LZfj/YScGy1R/rdKKrTfHOwfpo16f968FfQGl/8ABAP/AIK038ayTfse61aBu17qdpER9cyVv6b/AMG63/BUu8IF38D9Jssjrf8AjWxjx/4+awfF/FNbS/8A"
#         "5Iv8jWPD+VR2j+L/AMz5Vm+NMJJKeHpT6br5v6VC/wAapP4fDK/8CvHNfZmn/wDBtj/wUnuiv2rRPh9Zgn5jdfES1+X/AL5BrpNM/wCDYP8AbsvP+Ql8SvhT"
#         "aDvnxY8uP++ErGWecUT152v+3I//ACJtHJ8tS+D8X/mfC1t8c7OOJRc+BYZZA+S51GVQV/u4H86o+OvijY+ObS2sLbwha6atvKzlobmSVnJGMHf2r9FbT/g1"
#         "j/aokAbUv2lPhhb/AN4RzXsuP++Y+a0LT/g1i+N6uDfftfeAosd49B1GT/2QVlWzHivG0JUKkrwlo1aCv87J/iXTyrLqNZVYx95bay/K9jy3/gjFYWfi/wAO"
#         "fELwjIqE295pt2iuOcMs8bfyWv0v/Z98B2Hg/URLDboCe9fIPib/AIJ1a9/wRv8Agqfi+vxvtvG2ueNfE9voV1a6bo8tnZWNskFxcrJum+d5WeML0CgE9zXN"
#         "aF/wUT+JOlMrpp0RI9Liv33gnOKdDgrD4KvLlnHnTXlzya/Bn3WX8Q4TB4aFKafNG+vzufZn7ZWuavHppi0qBPMIwpxXyp/afxrHEbNt/h47Vznin9vzxv4r"
#         "H/Ez0SBwP70uaxR+2LrWP+QDD/33X2GGzvAUsPGmpbHBmGdU8ZiHOLaPm3/hbvw/2+Q37N3gyaMdOLhW/Bg9e7/sFftM/B/wJ8RLnwlN4Gm8MWHiqIWl55Wr"
#         "tcWLy8iMssg3QnJwJBkDvXl/w5/YK/aQ8aWLazqPhWHw9YEfLceI7gW7MOeUj5Y/lXXt+xQng+1F14g+KemXLpw8Gn2rAN7eY+ADX8a53jOHKtCphMRircys"
#         "0pSl+CutPM/M8VWwShKnKe++rZ7F8Y7vx58H/HN9aeY4t7tme3Ev3LqP3/2hx9cCvl74ma9HZ+JrjVrZ2hFy5ZoS3Rz159DXsnxK/aE0RvAFj8MfiNb3qtZK"
#         "ItM8QXFwk/ThQ7p0IAAye3WvmD41eIruynaznxIWG6CeLlZV7EH6V+KYPLsRDHcilzQ1Sfdf1ufN4PC1qlfl6d+51Wg/GCcJe6HfP5i3MJHJ+9xg/jjH5V45"
#         "q3jS6gmvLIE4MvIz3Br1X9nPwb8FfixpVzZeKvE2tafrsab47i3VWhjHOPlP3h6961/ix/wTr8b6b4bXx78OvHmk+JIZXImtIz9nnj9DtfgjHoa97Cwy/B4q"
#         "UKnuvTdaX/yPocNTweHrunVdn5nh+h66uoRSzXm7yYAGdFOC59PavXfHPjzTtP8AhFoen+GNMWx85t80MTHk45OevNeO3/g/xR8PLifQ/GGiXNhcOQfKuExu"
#         "HqD0I9xXT65/a+sW+mWdnp0ssMUIClRwTXTjcLRrV6cl8Kd99Hp9z1N8TRpuouXa51PhjxF4n0vQodKXU5kl1J/NmVXI+ToB7ZHWvXPA3i3SfC+mxWFrHFPc"
#         "Zy0kvKg98DvXzvcePLZdQJQkzIojAByFxxXcfDq/Q3EGoa9JIsMrZjiU4eYA9f8AZX379q8LNMsnWp801brbuzyMZha01e1j6w+HvxFv7geeYD5cafvJOFRP"
#         "qB0Pt1r1L4e/ESa/uH12HRtV1GKwia4a302ykuZptoz8scYOWz0Bryr9lj4DfHD9sz4hxfB34HeE0lmt7b7VeLcyi1t7K2DAG4neTGEyfqe1ftb+xf8Asu/C"
#         "X9jL4ZweALb4jeHZPEEqh/EGtDV7dJbmbH3VOdyRr0Ud+prkyXgx5tXTqPkp9ZP8l3f5GmX5RVxEk3pHufgN+1rf/wDBTn9uTW/7C8P/ALJ3xMtfB1pPu0rw"
#         "/aeF7kLKR0muGKjzZO4zwnb1ry3Sf+CPP/BUfxQ27Sf2DviVMW5zJoRTPudxFf1g2enDWLQ3mm+KTfw95LXVTMo/FXOKzdX8MqpDkOXU5Vy5JH5nmv3HLciw"
#         "OW4eNHDu0V2SPtqGHjQpqMFoj+XTTf8Aggn/AMFdtU2t/wAMK+LrcN3vHt4sfXMnFdXo3/Bt7/wVj1naZ/2ftL00P31TxpYQbfrl+K/pImsuCZLaPdnkCMVE"
#         "tukQyIEH0QV7Ucv5tXL8F/kdKP55tF/4Nef+Cn1+c6lF8MNNXv8Aa/iJbufyjBrtdD/4NQ/23byNH1z48/CSwLffUavdz7fxjiOfwr94Wd87Q4H0OKsxtvIX"
#         "zskjoDWn9mwW8n+X5FqKfQ/ETRf+DSL42SgN4l/ba8AWh/jSw8M6nc/kSig12Wif8GkWhIE/4ST9vIsf4/7N+Hkh/LzJFr9kodMupR8kEjAn+FCc/pWhbeHt"
#         "RlbjTpzx/wA8G/wpPB4eP2n94+Q/I3R/+DTL9mGN1/t/9sn4hXIx8y2PhGxh5/4HMa7Lw/8A8Gpv/BP2zVTrfxt+LeoYPzES2FvuHp8obFfqK/h6+tx5txD5"
#         "ajvK6p/6ERWfea14c0kM2peJtJgA6+fq0CfzeksFhpu0Vf53GoPofn7pX/BsH/wSlsiv9oad8T9Q2j5hceOI4g3/AHxb8V02jf8ABuP/AMEfNBcO/wCz94n1"
#         "Bh21H4iXTg/ULEK+ub/42/BizujYy/F7wos4UsYV8QQO4UdTtVicVXh+P/wLD7Zfi7oTHuIrrf8AyFdcMjqzV40ZNeUWJx5XqfNuo/8ABFn/AII5fDPw7deJ"
#         "Na/Yv8OR2FhD5t3fa14gv5ViQEDcx81RjJH510mh/wDBH7/gl0LeG/0f9gb4bSwyxrJDLLYXUwZSMhgWuOQRXsfj/wAW/sifF7wi/gr4meIbfWtLkuobh7WJ"
#         "JwDLC4eNspjOGAODkHuDXQ3H7S3wDsbZIrPXb50jQKiQaQ4wAMYHAAq1lFeKtHDSv/hZl7WEZPmkrep5doX/AATM/wCCe2ghV039hf4Uw7cY/wCKTD/+hyGu"
#         "00r9kT9knw+iLo/7J3wuthGPk8v4faexH4vGTUet/tjfBbSomlSy165wOkem4/ma8x8X/wDBUf4J+HLg2q/DnxZcPkjAjgjH5s1ddHhzNcR8GGf3L9TKeOwc"
#         "Pimj3G0+FXwg0oAaZ8FfA9vjp5HgfTVx+VvWhHpWh2SbNN8KaJagD5fs3h6zjx/3zCMV8xv/AMFT/B93FnRfghrUrn7ou9VhQfjtyag1D/gpj4htNKl1O2+A"
#         "1n8qEqk+vPg/XCV1x4Pzha+wt6uH+ZH9pYH+f8H/AJH1DcX2tAbLfVbmLsBBIYx/45iqjXXiTkvr+pke+oTf/FV8B6v/AMFs/jFFqUlnpfwC8FwBHID3OoXU"
#         "p/H5RXj3x7/4L+ftleByIfCvgv4b2gc4UvoM05H/AH1IM0PhzNqdNylBJL+8v0uYrNsBKVoyv8mfqdeajqETkXOr3Ln/AKaXkjfzaqFzqFvJ/rJlY/7R3Gvx"
#         "pvf+C7P/AAUU8WafLeR/EDwlpp2kj+z/AATCMf8Afchr5u+KH/Bcz/gqZca7Pp9n+1hfWkYcgLp/h+xhx9P3bVhi8rr4GjGpVa16LX9EdMcZRbsj+ha9eCU4"
#         "jsw3ptt8/wBKptpN5c8W2izMT/dtG/wr+cO8/wCCrX/BSnX/AJtV/bT8dkt1+z30MI/JIhise+/bm/bd8RqTrn7XvxKnB6geLZ0/9A21FDCVKr93QbxMOiP6"
#         "Uz4V19AGOjzIMdXTb/PFUNRB0gNNqep2Nso6m41SCMD/AL6cV/Mnr/x0+N+vsW8QfHDxtfM33jeeML58/h5uK5q81LUtaJOq6pfXhPU3mozy5/77c12LAT5r"
#         "Oa+7/gk+3T6H9OeofGT4ReHz5XiL4y+DrI91u/Flop/9DrD1H9sv9jvw+TH4g/ar+G9rgciXxhbkj8ia/mYm0TTCdw0u2yeu6BT/ADpseh6cGBGm2wweotk/"
#         "woeBala4nV12P1V/4Lxf8FHv2Y/ix8G/Dn7OH7NXxH03xrqw8VQ63r2s6IxksdPigimjjgWYgCSWRpiSF4VU55YV+W5+JXjKE/KV/Kmx2CYAAAA6ADAH4U26"
#         "ihhGXIP4V0qlVpU7KbSMptuVxZPi14zX5fKB9aB8V/GOP9Uv503T7CG7YuydutXBodtgcCrpUMZUjzKqwTZ+iviP/goP+yj4mll+0aX4ldCxEatZALjnGBuy"
#         "PxrkLrxP8Mvj+ZdM+EfgXxFLIOGnlVY44+vUk8185/CL4D67421+GxkGA75kdvuxr3J+gr6uHxF+HPwC8GxeD/CbopgT95MijdJJjl/c+/avwjO+HMky5+xw"
#         "XPKf+JtJd3Y+Bx8cLhqjp4e8peuiPlb4/wDwc+IvgS+nh17QboWz5zJ8ssZ9jt/nXiOoC5htzYSgz2wJ2oWzs/3fT6V9Z678TfGHxZ1K5sfB3hvUNVMfNwLO"
#         "BnWIHP334VfxNfOXxzttH0bVpY21TSYtTQMbizsNTinIx1DiMlVb8a4qPD+b4eh7SVP3e+x3ZbTxtuWpCxxfg/xjL8OfFkOrWz4i3YkGOHQ9Qa+wfhB8XNF8"
#         "TeE38PaiweC6hKBhjJTsPqK+F9V1Sw1e1Yo3zJzgd69A+A3xH+xxR6XNckNBKCoJ6iuDMst9tSVVr3lo/wBD0cyy51cOqrTUlud3+2N/Z2mnw34ag1FrmNbq"
#         "eRHc8qnHy/T2rxbVdeu7u8ay069kXf8AIdrnp6V0H7QfjCLxT41iaO53R2EBRTnqzHJNcNoGyOeTUZZMhemfWu3BYVUsHBvovxbO7AYbkwcJS3S/NnV+DPC1"
#         "s2qwpcuZERg9wF6lRyVH1r3H4Zarr9l4sPiLSdNtxcSoYrRZrQTC3UjapRSMbwOhPTrXi/hnUrDTI4ri6BlurmQFIg2AozwW/wAK9q0D4t/Avw9Yf2DrHjjW"
#         "bDVWTEurWGjLcWtvnGUwGEh92UGsvqWIzHGwo86gm/ia0XmcNTDY3G4rkg7ebPpr4UeMvCHgqX+0/jN8bP7Ie5QC+SxaW4vpl4+V1g27jxwrHaK9c0L9tr/g"
#         "kp8PHivtU8B/GDxfcwOGfyTa2UUxGOCpycH03V8VXHwX1zxL8JtT+Ovwt8e6F448LaFcQReJLzw+8qXGimZtsL3dtMiyRxu/yiQZXdwTXB/ZC4JeMg9wa/Z8"
#         "h8HuHsTg1WhWdeXWTd0n5JbfmfRYPhqCp353J+Z+p2p/8Fv/ANknwTZJ40/Z4/ZI8c+Gp7XDW93oXiy2jBxj5Z4WdkkB7hhn3FbGm/8AB0ReeLZksNE/YwXz"
#         "/LAeXUfGGxWbAy22KNtufQV+R7arqHh2R5NOmZBICHXs31FaHwenS411pZFAJYk47V95wzwLluCzWOFxFPmjLo3K3ys1Y9TA4KVDGRo1NU2frFf/APBwZ8bd"
#         "Sy2lfsv+B7Vm+6brXb2f8wI1zVDTf+C4P7X3inWLfS9P+H3w306OSTMsiaRczFEAyxy8o6AGvhSzjQgAAVqjUv8AhHPB+va+DtkXTTa2x7+bMRGMfQE1+7Uu"
#         "AuDsPRc3g46K+rk/zZ91DKcujTcnBaK/U+k5P+C5v7fGtwG4sPEXg3T0kdjCLTwahZUydvLynnGO1Y97/wAFe/8AgolqzH/jIuW0DdtO8PWUWPpmNsV8kaTf"
#         "iGBIk6KuBxWpFqXTk15NPIOG4/Dhaf8A4Cn+aPMp4fCL7KPobUf+Cjn7dviDcNT/AGs/GhBHKwXsUA/8hxDFc/fftZftSa6T/av7Snj6fPUHxZdLn/vlhXkt"
#         "rqSHBzzV631FS2MfrXpUctyqmrwoQXpGK/Q3jQoX0ivuO0n8d+Pdfdjr3xA8RX285f7b4hu5d313Smq1xpEF9/x9QibPeYl//QiayNP1IkgAj8q1odQJQADn"
#         "vXo0aVCL92KR0RoU77HvX/BP/wCF/gvTfF3iD4g6taWcMsVhFYWreQgOXbzHwcegSvr3Q/8AhGoiPsUkR9NoAr8m/Gf7U3jb4Q+KH8K+GHUQ+THPcZzkyMP8"
#         "MV23wn/4KD+L45UGryNjPOHr5LNsThMRj50vau60tbTQ/NOIK3tMxnGO0Xb7j9UrK9jZNqSj2waW5kZ+N3FfMf7OH7WWnfEi7W3uLzacgEMa+ltPvdOvoVlh"
#         "u0ORkc18viKcaNQ+am5uWoyTRYb1SGA5HpXz/wDHbRrHTNZyVxz6V9GSX1tZwMxlBIU9DXy7+0n4rEmvFFIOG7VeElVnJ2OOvpuTeELmweNQqrx6itL4gapH"
#         "B4QuFg4PlHt7V5x4W8RzxyKFkABrpvFWtWd34VmS5mHMZyc+1dShKLvIxjUaufL1/qdxceIZhuP+sP8AOvG/2ozKZICSeWFex3LaZFr0zfa0/wBYf4h614v+"
#         "1XrNk00KQXKnDDkGvncx/wB1qMMPL97G3c5TSLtLTw1LIW5ER6/Svn3XtRS/8TTOCMeaea9fu9Qm/wCEWndJ0I8o8BxXhsUNxPrckpH8RNfFcQYqUoUacUfT"
#         "4ZqTbb2Om091LKtbqJGkAbb2rnbAmKRSwrWuNTiSHYJAOPWqwNSMabcjoja5Hev+861JbMgIJb64rKu9SXflWz+NImsqoyX/AEpLEUlUbbLTNmaVex4xUEc6"
#         "bsb8e9Zc2sbhu3VVGqkuRuOO9RUx0FPQG0zo/tap0YGqOoXYlfy19elZ41FgvytS2s5uLkcd6xqYtVbRXUaOm0a2MdtkjtV5Yhgc9vWsY62LGPyzj8RTV8Ux"
#         "YGfT0r1aWIw9GCi2VdI+lfCXxLudF0+SDTZfLMq4dk4JHpXM/EPxobxAZpiSzcknrXAab41VBjzvyNR65rH9q7dspJyOpr4F4KipOSWrPmqeApwrc7R9dprn"
#         "hn4lfsGfD34H+JfBViNKtBc6jNeaVPLZXl7cyysGe4kjOLgAABQ6naBxXz3r/wCxn8Frpimk3Gv2S/3Fvo5VH5oK9a+Fjyy/s2+EHL52WEyHnuJnFUJZGEhJ"
#         "NfaZtg8FXpUXOmv4cen91NnZTq1qc2oydjxN/wBhzwMJSIvHOsop7fY4WP8A6EK1PCn7CXgiDUI7qP4q65Aw7po0LH9Za9VE+HAIHPetfQ5gsq9+a+eWSZVN"
#         "2lSX3v8AzPUp1qs42k7/AHHEaF/wTS+DPiS5L6t8XfGMksrZZodGtFB/OavYvhP/AMEYP2T9ZnQ+K/iH8S7uFjkw2C6fb5/4EzP/ACrqfhqfMuk/d55Havqn"
#         "4LWQlEIMBzkfw16EeH8l9n/BX3y/zO6DfKecfDH/AIIP/wDBOK7ZbjWPDPxQ1VgRhNQ8dQQqR/2wtc/rX1H8Hv8AgjP/AMEufB32bU9J/Yf8PahdQkEXPirW"
#         "9Q1Ms3qUaVI2P1XFemfC3SYzGm6HoBniva/CVkI7cKqjpXnYjLssov3KSRpZHyJ/wWA8L+Af2e/+CT/j3wn8Jfhx4Z8JabreuaJYT2Hhjw9b2EUiyXa7twiQ"
#         "FzgYyxJr8OBf2xLM5HzE8V+1f/ByH4ivdB/4JzWGh28Mss2t/E/SoYooYi5fyleY8Ae1fiJ4V+Hfxj8Uxj+w/hP4lvcjg2+iTtn/AMdr9U4CxVHB5XKCja8m"
#         "9F5JfoezlteFODi+5Q8VX9v5RKAZ+lX/AIRThZ2lHUN2rooP2Mf2uvF+U0r9nvxKoP8AHeWgt1/OUivQvhV/wTY/bGEZN34C0zTyzf8AMR8S2qEfUBya+wwk"
#         "5zzqFaUXypb2aOulLnx8Z20XkQ6TqgKDJzjtU3xS1R7XwDpWmoPm1HUXuH46xxLtX/x5v0r2nwd/wS8/aJvTGNd8e+C9MDEA7tRmuCPwiiI/WvH/AI3nSPBe"
#         "u2HhbXbyOY6XaT2guI0ISWSO4dJGUHkAlc884xX6Ficfh8Rl1VU52sldvZXfc+jrVoSw0lexwdhPc8AI35VrWcd7NgLC34Cqa/EbwZZjEUAk+goHxu0i2OIN"
#         "KH1NfJwxGBpP36yPDTw8HrUR0VnpWpScCFufUVp2Ph3VpHULGwz0rjP+GhY4hiKwjX6mq837Smpxn/R3iT6LWyzbJ6a1qmixmBhvM9i0L4f6zeMoHf2r0Twb"
#         "8AtY1R0Nxcoqn+8a+W7b9p/xVG2YdQI9Norc0X9qrx55irHql3jI+4a2ocR5MpcqldnTRzfLoSV02df+0F+zN4zPx51LRtA8Ca3rQNlZyRPpelS3AIaBcjKK"
#         "RkHPFaPgb9gr9rDXWVfC37J/jq5z0dvDc0a/m4Ar7P8A+CUX/BTvV/hN4L17wd8R9I1K60S5vUu7S9spwbm3uCgV12EgPGwVT1ypHAOa+xbT/gqT+zp4iYLf"
#         "eOdSsSeq6rp8yAf8CwR+tfHZ1DO6WZVKmHwfPB6qabaaaWtktPQ+CzijTlmFWcXpJt/fqfnR8C/+Cb3/AAUG0fU0vLf9nHU9NUsCW1K/t4B+IL5r7J+GX7Dn"
#         "7aL2UaeIE0HTSAMifWRIR9dgNe66F+2X8FdfjFzoHjvSbxT0MN6hP5Zrdg/ak8GlA0epRkY4KuCK+YxWZcQy09hFW/uv9WfPTo4fn1kzzKz/AGGPjKIdniD4"
#         "kaPHkc/ZopJP5gVy3iP/AIJZ6L4lv/t/iv4uaix3ZMdjYoo/Nia9tvf2pPCRznVY/wDvuud1b9qzwjG/OrRfTzK5KWL4jfl6RX+RnKjg3vr8zhNF/wCCYnwH"
#         "0cL9u1TxBeEdfNv1TP8A3ytdQv7Dv7Nljp5tJ/AxuVC4b7XeyPn68io7z9r7wTGNr6un4OKo3v7X3gSSIhdVTJH94US/t6fxuX5BGjguiRJYfsh/swaNNvsf"
#         "gd4d3A/eksQ5P/fRNR+Kv2b/ANnLULf7FqXwK8J3ERGDHLokRB/Sufu/2tvBKOT/AGpFj/fFZWp/tg/DnzP3+sRDHYOKmOEx0neSZrFYeOyRmeL/APgnz+w9"
#         "4msJoNR/Zg8K4kGGNvaPCf8AxxxXiniX/gjX/wAE8NWu5Jl+Bcti7E86drlxGB9ASRXttx+2J8KQpRtYi5/2xVNP2q/hVdyZj1aM59CKby6pJ/vIX9Vc2jUo"
#         "rZpHy/4n/wCCE37FuoszaHceNdMJ+6LfXFkA/B0rg/EX/Bv/APBucN/wj/x48YWmfui4sbeYD9VzX3XbfH/4b35Hl6gpJ9BWlb/FXwFdr8t2Dn1FZTwWHWkq"
#         "S+43jKD+0fmVr/8Awb6XpyfDf7Tzg/wjUfDP8zHIa5bVf+Dfr9oaKMnw/wDHnwheY6Lc2d1D+uw1+rs/jTwjcj9ywPpTrbxJpbjMDHHvXJLKsFLanb5v/M1V"
#         "ujPx51r/AIIOftw6chbR7/wTqZ9IvEBhP/kVFrite/4I2/8ABRDQGYp8DoNQ299L8RWk2foN+TX7ea3438MeFNMOueMPEGn6PYoMte6tex20QH+9IQK8z1z/"
#         "AIKK/sF+G5mtNR/aO0W+uFOGh0S3mvjn0zCjA/nXFUyjC36/J/8ADlJRW7sfjFrH/BNn9v3w+hfUf2SfGTKOrWmneeP/ABwmuY1D9l39pvwXPu8V/s4+OLHH"
#         "X7R4ZuAPz21+5Wgf8FHf2K9SkUW3xN1S0Ruk934TvY4x75Edes+Dfi34C+K+lvqfwm+Kmm+ILeNcy/2Tqe94v9+PO9PxArGOVU6c04uXz/4ZFxVOWikfzYeI"
#         "9C8V6ZcMms+E9VsyvVbvTZYyP++lrNXUIVUKY5AQMH9y3+Ff0razox1diNUgS5B7XMYkz/30DWZ/wq/wceT4I0Ynuf7Ht/8A4itauU1ajvz/AIf8EtU4rqfz"
#         "fWetywECWfHuSK2dM1m6v3WOxgmnbP3YImc/oK/RHwr8Lvgf4bfGjfCnw1bBThCmjxMQPq6sf1r0Xw/qfhnSVC6baW9oo/htYFiH/joFe3R8LsdF/vcSvlFv"
#         "82jimtfhPmT4Irqsf7NPh6DV9MubSWKa8Ty7q3aNtonYhsMAcEGq9zFIZCccdq96/aV1Wz1jSbDUIJy7IHjJLZPr3rwqWRCTx/WsM/wLy6rDDN35IxV9r2S1"
#         "OFxarMreXx1/CtLR9yyKT61U8vIz/SrenIFkGDzmvnY/Ed1Jnrnwoy1xHz3HSvr34FsCkIY9CK+PvhQ5W4j47ivrj4HTnEIzjpXpx1pM74PQ+tfhiFaJAvcD"
#         "tXs3hK2BRQBXi3wqYOkYyTwK938DQbkTAFfOY18rOhao+Yf+CxnimLwl8Kfh7pi4DX3ii7m/CK1bn8zXwgfivc+WFN1KQB0aZsfzr6P/AODhr4jyaB4j+EXg"
#         "mzkAZdI1bUZV9N0scSn8ia/NyX4h6xN8qzMB7Gv6d8L8upvgrDVJLWTm/wDypJfkkfR5e4ww6uj6JuPixKr7gyN9TmnW3xsvrd/3T4x6Gvm0eK9Vmf5pnP41"
#         "p6Xr+plwQCfc1+ixy6g9LHpwkm9EfTNh8fNVDK+WOGBzXwx+0ns13x/rPgrxtFLpV+us3GoaHfMm6OW3ncvggclST1GcEV7vp3ia7jgzJwQM18w/GLwfpfjf"
#         "xfeaj4gFxPILh/KlE7bkGc4U9h7V4fE2DhQyhxpQTcnZpuya9fyFmNScMOlFXucq/wAJfFwiaewWK/iUfNJp86y4HqQPmH4iss+GrxJDFMJFYHlWBBH4Yq4/"
#         "gXxVo06z+FPHWoRlP9Wl2nm7fYOMMPwrY0/xZ8d7UCHXvBdv4kt16kEPJj23APn/AIFX47LCYGE7VKU6fn8cfvjr96PmrQvrFowofCZl4IYn3q7beBi2D5ZP"
#         "4V2ugeP/AIW+YkPjvw1qXhqcnBj1GNkTPsXG3/x6vW/A/hv4DeIoEntPGMBVsEO33T/wIAr+tdUMFgrfu5xn6PX7t/wOatVp0lc8CsvBEm4KluT9FrqPD3gO"
#         "ZpF/0Nuo/hr6x8Bfsw+G/F2G8HaDea2cD/kFWj3P5+WGr2Twb/wTh+N+oRR3uk/s2+JzC33Z7vSHt0I/3pQorCeKwGCn+8lGPq0jmWNX2UfPnwA8NXeneHXt"
#         "4bB8u4OAvWvQl8HeJb0gW2lzYPcIa+nPAX7HGueBlFp441/4feGGOCYte8eackq/WOOV3z7YzXp/hb4BfD27uUsLX4q2+synrH4J8D6vrP8A4/FbCP8AHdiu"
#         "ipxtl9CCUailbteX/pKZy1nVrSbtb+vM+FH+EPia5+d9IYN6mEZ/PFLa/DTx5YMFsr+9t/aK5kX9Aa/Su2/ZE8Ni3+0r8PfinqabesvhCw0WLP8AtS396uwe"
#         "5Xj0rB8Y/Dr9mD4ZWX274kah8OfDTqMuPHHx4s02/wC9FYWzMfoG/GvIn4i4Cbsk5ei/RtP8Dingpy1Z8G6d4C+McyhbfxLfsMdJJWb+dWLz4TfGmZOdTc57"
#         "7sV9J+LP28P+CZXwqhea+/as+BY8k4MfhLwrrfiaYH0BkuUjJ+q4rzjxv/wXr/4J7eArXzPB/wAT/id4iuEH7qDwt8NdE8Own/trcQySj88151bjx837uj/4"
#         "Fp+jX4mX9m0Xu/uPKJP2eP2g79lFjYardFj8q2tpI5P/AHytLafs3/Hu6vZdJk0zUo7mBtlxDMGRom67WB5U47GnfEn/AIOIfClxYRXvgL9l7x74ljuR8k3j"
#         "H42Xgh+hg04IB9CAK8n8Qf8ABe/9p63A/wCFNfA34VeFrC7bdNE8Nxd3ayfxSSte3KsxH95s5rmfGeLn8VJL53/L/Ih5dRXwtnv3h/8AYH+O3iQr58s0e7sX"
#         "JNdro3/BJv4q6son1DV7lFxyVzxX54eM/wDgsV/wUo8eXNzHbftcWuhxhytva+G7CysUuD6ROiSE/iwryvxT+1B+1l8StVW5+IH7RvxK1KcNm60zV/E1+sBX"
#         "vhoG2Kp9SuBXnVeKcwqv3UkbRwWHjumz9Ztd/wCCb/wr+H1r9t+Knxv07RIl+/JqeuW9sP8AyI4rmp9M/wCCTnwqkx42/bV8PzTIfmt9P1g3zk+m22VzX5G6"
#         "8z6vdC11LUoLiCaTep8QiOV3fusN4pcD6uAfUVKb+30aRLLUNMezs1HyvqEQZCeek9iFYL/tFTXJUz3MZ7yt6aGiw2HjtG5+xfwu/aJ/4I9+MNe/4RXRP2mI"
#         "9Kug+2J/FGn3WmwTn/YluI1Q/iRX0xoH7OfwV1fR4/EPgjULLXLB13R32lajHdRMPXdGSK/nbi1ay1LVi2mrd3loAVKWEo1aBjz8uHKzIPou6tPwb42+Lnwv"
#         "8XNrvwv8Z614Hu4gH87wtc3+mKFGeWFy6IT7N8prjeZ4qT+Ns6IRpLeKP6Ej8HPBUMi29nYJvLbVDHpX5g/8FAv+C08Hwf8AiFr3wL/Zs8D/ANn3mg38thf+"
#         "JdXsN9zLPGSr/Z4ZPkiTIOJJA5YchcEGvPPhp/wWp/b/APAVq+keLvH3h7xVawRErP4oFlb3xTkDbcQSIS/oSrHjPNeO/E7R/wBn79tHx/ffFT4nfFj4seH/"
#         "ABdq7iS+1jWNKj8VWLkAgL5tqYriNAAAP3T4HFGLzDGvDf7PrLszePsTw/4h/tS/Gn4wa9J4n8b622qXkjE/a9Zke9lH0MpKr9EVR6Csyy+NXxO0xxLFf2zq"
#         "P+WbWSgfT5cEV65B/wAE5fFXi3U10r4G/tW/CfxfdSPtt9Mk8QyaPfOey/Z9Thgbd7Amq3iv/gll/wAFE/Bczrq/7OF/diMkOdMvLe5PHtFIT+lfP/XMyW6n"
#         "zdXv+Rfsoy10Z6F+xh/wUN+HXg7xnYeH/wBpf4Xz6v4emmVLx9MuhFcwqTgvEWGGI67Gxn+9X65al/wTl/ZU/aJ+Ag/a+/4JwfHi5n1TTLX7XE1hdrDf2pUF"
#         "mikC4dHXBBilUq2O9fglqn7MP7TvhqUxeJf2Y/G0BQ/Mf+EduCPzCV6N8B/F37ZXwfe4X4U/CT4n2ktzF5U50vS72IuuD8rFF+Yexruw+a428faVGrd47rqm"
#         "mvxVjF0ILXlP2h/Y0+Pmt/GafUPhT8XraG28a6FbCeS5tovLi1e1DBDcon8EisVEiDgbgwwDge9HwmoON4496/Kb/gk5Z/ta/wDDYWlfEv47fD34i6NoVja3"
#         "McUNxosgivZp42i23EkrJtiXd5h4YkovFfrb9h1J/nS9sgDyBJdKG/Edj7V9LRxEq8eeGie1zO7irSPxLHxEZJjtm7nHNW4Pia4IVpz+Brjovh342uLgomjz"
#         "fe/uGul0D4B/EPVWHlaLMM9yhr+hlicPF62Oi8bl/wAQeKj4h8MyruJNvKG5PqP/AK1cCl8N5Vm716rrHwD8d+C/BWp67q+mOtqkKtK5H3fmwD+teMzziK5b"
#         "2NfkXiCqbzGFWGzivw0PMxcUq1+5tw3G6tPTShdWIrnbG6Rzya3NKmj3Abvwr88jJXHSPWPhcwS5QJ6ivq/4I3W0Qlj6V8kfDS52TIeByK+oPgvqSjyju9OB"
#         "XoU23E9Cm9D7M+E18phhHsK978E3mxUHPHvXzN8KNYDRRANjpX0F4AvJJxGisSWwK8XHQVzpR+Zv/BeL/hJ/iR+2zo/hrRNOknh8OfD6zgLKMgSTzPKw/JRX"
#         "yVon7NvxP1ggQaI4z3KGv1D/AGidK8M+N/j34j8X3mlpPK10lqszLn5IUCgfTOa5yDTNIs1C2umwpjphK/oHhriN5Vw9hcJTh8EI/e1d/i2epQxXs6aij4S0"
#         "L9ir4lXjKbiMxg9flrv/AAx+wprpCm/vW98DFfVsshQ4VQPoKdbyMxAL9a9eXFmZVFo0jsjjqnQ8CsP2GtHKbb7UWHHODWLP/wAE+vhRJqDy3szMxbJ96+po"
#         "oEZeX6iuT1+2WK9LA9/SvLx+fY7EUGpTM8VjKkqerPI9A/YX+BunSK0uiC4wejgc16H4a/Zz+DXh1ALH4f6c5H/PS3DZ/OtWzvI4WBbt6CtnT9atpCDsJA6k"
#         "cfr2r5Cvj8VPRydjyvbzl1PLPiF8U/2A/BNzP4Z+KPin4XW09sSl3p2o3VnJLER1VohuKn2K5rwjxv8AHX/gglaXcl7rXgjw/qN5nLP4L0PUIZGPs1u0S/jX"
#         "yN+2h/wTW+MXwE17xF8SNAuNN17wYNRmuoNSsNahGoQxSPuHn2zsJWZd2GZA4OM96+b9N1fUPsrWGna5a3UXeG7t1lI/P5hXwmNzLG+1cXSSetm73/Nfgck6"
#         "rT1P1H+Hf/BVH/gl9+xxqsvjD4CfsbfGCO5v4gk2qf8ACY6npsFzHwQGP2w71+ora8U/8HDvh7WGXWPhl/wTl8BXxlGRqPi7XLrXZ+3LIWJz7E1+WNt4ltdJ"
#         "slhbwX5rj/WNFqc3lt052Fjj6VtWMvgS8uoP7M1qzs71mBii0fRJUn3cceZKyrmvFqONWtz1bN/NP8XZmbqz5bJ6H3FqX/BwV+3Bqt9cWXwl0T4QeA7gDCWu"
#         "i/DG2tblOn3ZJ3ILD3INec+M/wDgsh/wVP8AFUUmk+OP24PHGi+eT5U1vZR20DA4+XdCmU9AV3Z9q+c9fHiZbqA3dw12CQNmvaakrMOD96Hc3vUd7qd1o8K6"
#         "vZ6fq1iIiC5tkkuLQdM5jkA2r+dW6VHdpK3l/X5oz559zt9R/aG/aT8eQ3dr8Yvj34o19bgBobu68ayX0bMccMhmXap/vbSR/drkNAne4ur/AETVbfQ743EQ"
#         "D3ULteG15HzK0Q3q2f7wbpVKbV7+O5TxbpKwLM2CL7RrAGIDgYZAoeMeuGBPvUdrdyeL/GMMunrpkmtRsGEtreTabcM3HJEnG7H41rCu4OMYv5d1/Xl8yGk9"
#         "WO0O/vYrm+8DQ3Z1OAyhrjTH02a4tGIxiQmLZJn2Cdfzp3hS9v8AwdqN74ZlvNZs1uH3eTpkKR253f3vtnIGOK0fiXa6jotxa6j4p8L6ppt1IwEWrtrZuEg9"
#         "SfLXf+BxV2XSfCHi2yWE65oM0gUH7ZZ6bcz3GcdRvTIP40/YTdR2a5o99NH011/QTnHl8n8/yMaN5/APiH7HqE62cN04OyPVHhmOejmO2UEn8MHsTV64a6st"
#         "aOo6fpeoXkc423Cajp81wWX+/HJdRrtbuOtaE3gTS54Le3t9C1m7MGPLuS1vY5Prk7pD+LVem8L2Voiza3pmjwMRnzde1u5uWH/fRCn8DQ4Si7NpLp/WwlNM"
#         "5vWYdU01Dqel67cW1qRkx6he20csh7oI4UZefwJ71Hd6FeavBb6t4b07JQh4rWxju4th7hvJVVYnuQBXTxeNPhv4fO28+Iuj2zL0TRdOgU/gzM7fiFJrW0Jt"
#         "Y+Jsy23w7+EvxM8ayO+I/wCzrO9miY+3lBVFZSeGvZzTv8/8/wAik5PocZ4lsZtFs4vEGtaHquiQXDiOZp9Khkt2bHdlCtj/AH1J+pqvfaF/ZxW48M+JtLuX"
#         "ul+RNC1l5XfOThokQlM9OnHpX0N4P/4J+ft5+O7gf8I5+xVD4cjIyL3xrqtvafpLI8hPttr2HwP/AMEZ/wBuLxLDGnjn9onwP4St2xvtNCtru+kjHoMJDGT/"
#         "AMCxTv7R+7Fv5fq7ItQlt/X6nxVrfwY8Q65oFrq0Hh/XLu8YDzrHU9Ot7fyDzyJ2ZSw9O/qKTTfhxbaToNzF46n8O6ffyLts7+58SXLXFmOc8RMY39gTX6S+"
#         "F/8Aggl8KI28/wCLP7S3xB8Svj5odPNtpsRPftM+PxFeo+CP+CP3/BP/AMCNHOfgImu3Cf8ALx4p1m6vyx9SjOsf/jmKpYOrUlfkS9X/AJX/ADLUHtc/I/w9"
#         "478I+ENIufB8nxnttXS7yrJaeHo7ycZBBCPLkr+HTtXf/D74OfET4q+Q3w5/Zc+LPjHChIbme1ngtSB0+bcqAfjX7I+C/gJ8F/henlfDn4ReF9BA4B0jw9bW"
#         "7f8AfSIG/Wume9lUCOS4kcDoGcn9K9Cll9flV5L5L/NspUbu9j8sPB//AATK/bZ8ZXVraaj+z34M8Hac9xGbmXxF4q864ji3AtiOAyMrYzjHIPev1fubLw79"
#         "jhsrazjSOC3jiiGSxCooUAs3J4HU8nvWW94GPJyKJLxSu4sAB6kV20sDOnq22Wqbi9gbwtZ3Uv7np7cV0nhjwGlvZu8aEk+pNcmvj3w1ocuNQ1qBWH8CvuP6"
#         "V5R+0X/wV/8A2bv2a9IuNA8OXcfjDxfsYQaDp90qwWz9mu5xkRKD/Au6Q+i9a6Y4LH1ZKNGDfyJkuXVnWftc/tBeAv2Nfh3c/Ezxk8VxqU4eLwzom/8Ae6ld"
#         "44UDqI1yGd+gXjqQK/JvX/2l/j14s1298U6v8WtbW71O7ku7pbe8ZIxJIxdgqj7q5JwOwrK/aE/ad+IX7U3xKufin8X/ABdDe6lOPLt4InEdtYQA5WC3jyRH"
#         "GPTkseWJJzXIrq2mqoUX0HA/57r/AI195k+TzwVG80nN7+Xkv61POr0p15dkj9Q/AWn/AAy8Y+FdK8a6DHby2mrafDd20igcpIgYfzxXa6ToGgWwU2ttEPoo"
#         "r8yf2Pf2vtd8C+DP+FR6zeMyWDvLokjN0hY7mh/4CxJA9DjtXr8v7d3iPT8rAWIHTmtcIp4/DqtCW+9+j7G3LJ7H2f8AF/wvb+L/AIP+JvClvZq815odwtuA"
#         "vWRV3rj3yuPxr8jrrxTi+eOX5WViGU+oODX0rN/wUV+IcEwNpH90gjPPSvjT41/FDwxF8StQvNOcwR3szXEkKRHZBI5yyA+meR9a+T41wzw+XwruaspW37r/"
#         "AIBE6Mp2PSdK1+GQgBufWut8P3/nSIwYH3r530j4q6UrArq0RHoXx/Ou38M/GHR4XUyajEB/11H+NfmdLGU73uKFOceh9SfDy72zqufpX0v8GbxFMYZ/TvXw"
#         "34B+PXhCzZJrnXLZAOSXnUfzNe2eAP2yvg/pbxrP43sFcfwR3Cux+gUk/pXr0sVS5fiR1Qdj9GfhfqscKxnzOcDGDXvfhDxumiaLPqbH/UW7OnuccD86/O34"
#         "Z/tp+G74xReE/B/ivxBMfux6VoEio3/bWfy0H1ya+mfg/wDET4k+PtEubnxV4Nj0GEKDaac1+tzcEf3pWQBAf9lc49TSkqVaolJ6HRGSaG31jqF1dS3VwpaS"
#         "aVpJGPdmJJ/nVC4024X7w4+lbF14shVmDqAQcEVl3niu3OcKK+8o4mSikgU7dTHureZXIx9OKda4DfMOaW81+CRs7Bz6CqD6sisSDiu+GJmWqzXU2Wm2LgYx"
#         "iuY1yQvcE9cnNWZtbUgkHNYerasGfcCBVVK8nTaJq1242LERVzsI615r8Z/2WbX4wRSk/F7xhpXmKf3Gm60yRD/gHSu3i1MFutXIb/f/AB/lXm+1lB3Ry+08"
#         "z8+/i3/wSM8a6jez3Xhz47TXZZiUTWrZmb/vpWP8q8B8af8ABJr9pvw28l1oltZarg5Bs79QxP8AuuAa/YGezhuiWcA59qrSeH7GUYkhX8q+fx2V5fjp81VO"
#         "/dNkqc09Gfhj4w/Zu/au+GzsmvfDXWljj6lrJpF/Ncj9a4i+1fxBYSG38UeGZ4iD8wlhZcfgwr+gJfB2lseYeD27GqWsfs/fCHxnA1t4q8A6VfK4+b7RYxsT"
#         "+O3NfPYjhvld6NeSXZ2ki1U7pH4PeGvGY0+b7RoXiKTTJiME+WOnpkgivS/g546gn1mS38b+JvDmr2sq/vbfxa80tuRx91IXTn8c1+p3i7/glH+xX47Zprz4"
#         "NW0DtnMmnSvbn/yGwrG8I/8ABEP9iW21UXdz8PdXvUU7hb3niW58v8lYE/nWFPLM0ozVpRkl5tfhqEpU5H5zWNr8KfAviu78WaR8UraxiuZC8eleH7JzbxA4"
#         "+QfaXcso7ZyR60r/APCvPiN4lOq6N8MfFnjrV5ML+4tXuN+Pu5WBccetfsr8MP8AgnP+xx8Oljn0D9mrwfHJFjbNd6Ut1Jn13Tbjmva9D8B+F9EsxYaFotnY"
#         "QKMCCwtUgQD2VABXZ9SrqHI+VLslf8zJKLlc/ELwp+yl+2V40UL4D/YUudOgm4Fx4ijS0XHqTcOrfpXsPgL/AIJT/t6+LBFH4k8a+CPBtqyjclpe3N3Ig9Ak"
#         "Kqn/AI9X60xeFNGiYv8AZkJJ6kVMNPtIf9Vbr+AraGEil71ST+5fkNRi+h+engb/AIISWerbJPi7+1p4z1ME5lttAs47GM+26RpW/SvYPBP/AARG/YH8ISLd"
#         "6n8ML/xJOMZm8Ua/c3QY+pRWRD/3zivrGOeK2GFTH4Uv9oEgjGeKPqOF5r8t/XX8zRaKyPMPAv7GX7L/AMMtn/CEfs/+DdNaP7klt4atg4x/tFC3616JZ2mn"
#         "6bCLW1gjjiXgRxrtUfQDgUl1eeX87MR71VhkutSufs2nWk08h6JDEXJ/ACumFOEVokiuYvu9sQWVAD6gVJDHHkbOKi1Twxq3h7Tm1bxlfab4cs1GWu/EurW+"
#         "nRgfW4dc/gK818Xfto/sNfC/cvjT9srwtdTpnfZeErS51eXPpuhjEef+B496l16EH8X6/kPXqemXTSbzsHHaql1craxNcXThI1GWZjgAe5r5Y+IX/BbL9kLw"
#         "mZLf4cfB/wCI/ja4DbYJLt7XR4JWPAwP30nJPoDXn37Vn/BQvx/4+8I2Xguz+G2m+BdSkh8zVdO03Vpr2W3VwCsU00mN0oGMhVVVzjk19hwXwzmHGWarC4WN"
#         "orWU3tFd+78lY9rJcpqZviHGLtCOspdl+rfRfpc9m+Pn7e/w0+Gc82g+G2XU9RjBDCM5VT/n1r5h8bf8FBPjN4huXbS7qGyiJ+VQSTj0PQV8/wCo6k80zXFz"
#         "Ozu5JZ2OST6n1rNn1FjnEnFf1tkfh5wxkNCMY0VUn1lNXbfpsj72lh8DgI8lCmvVpNv7/wBD2e5/bZ+Prvk+MgeOnkg0iftt/HccN4sQ+u63WvEHvGJ+9TDf"
#         "YPSvof7GyJf8w1P/AMAj/ka/WZ32X3L/ACPfrH9tj4xji41HT5Qeol05Dn6+tWdP/a18VWzZtvBngtCxyzDwdZ5J9T+75NfPI1Rl+VWqVNadOr4+lZTyLh2e"
#         "+Fp/+Ao1hjpQ2S+5H0xbftf+MQQx8KeDM+p8F2Rz+cdXx+2d4yAx/wAIp4J/8Iaw/wDjVfMEfiGUcCQ/nUn/AAkb/wB9q5ZcM8MS3wlP/wABRf1+T3S/A+Yo"
#         "ru5tpUuLeZkkRgyOpwVI6EV9CfDSztPGnw0s/FesW6i7knaKQwjar4/iI5wT3xge1FFfyNwvKTq1I30tsfi0NzbXwL4feMs0L5xnO4f4V5lqfwr8Havqcj39"
#         "izlnJJyP8KKK83jWEJU6aa0uzOq2mjV0H9m/4T30iG60Avnrlh/hXpfg/wDZN+AskKG48B20xP8Az15oor4CjhsO27wX3IxlOfc9B8OfsvfAKykTyPhdpHHO"
#         "Xs1b+Yr1bwD8L/AOg7U0TwpY2g7fZ7RE/kKKK9GlQoxlpFfchqUm1qew+DLG3t5YRCCo9Aa98+FEjxIVVjgpzmiis8SkkddI4fxfdTweILuKNyFE7YH41gXW"
#         "oXZI/enn0oor6vDa04+iM5N3IG1C7brKagN9dM/Mp60UV6ECbuwNd3Bb/WHmqWoTSO3LUUUVPhE9iqlxKDjdVuzuJiwG/rRRXHIhGlaTyu4UtxV6PJUZPWii"
#         "uKRS2LCfM+D6VoaaAWII7UUVg9y+h0OkgbUXHWul0iNQ2QP4c0UVjIHsaaHagAqxbXEmcA0UVlLYlbl+3AkTLCpRDGy8iiiuWW5otzP1gi3dI41GGOCTXpHh"
#         "z4QeFrnwQ/iu8ub2WZI9whaZVjPH+yob9aKK568pRhoylsfn1+25/wAFMfjh+z54pk8L/CvwF4GsghKrfXehy3k/Xr/pE7pn/gNfIfxA/wCCmn7d/wAT4ZLX"
#         "W/2lfEFjazLhrLQHj06IA9gLdEOPxoorh+Knd6sz5pc9rniXiDxF4g8V3baj4r1++1W5JybjU7yS4cn1zISagt3ZAAuAM44FFFXEFqz1P9kPQ9L1/wCOdhPr"
#         "FmlwNLsLzUraKRQUM8EReMsO4DYOPUUeM7+71XV7rVb+dpLi5uGkmlY5LMxyTRRX9efR+hBZFiJJK7ktep+o8JxUchbS1c3f5JHMXkjjPNZ7TSEkE/pRRX7r"
#         "VO6oQyzODjNMMjMm4nn6UUV59Ru5zNu4x5H/AL1NaaRRwaKKxbdhNuwC6mUcN+lH224/vD8qKKzbYk2f/9k="
#     ),
#     "role_doctor": (
#         "/9j/4AAQSkZJRgABAQAAAQABAAD/6xaJSlACEQAAAAEAABZ/anVtYgAAAB5qdW1kYzJwYQARABCAAACqADibcQNjMnBhAAAAFllqdW1iAAAAR2p1bWRjMm1h"
#         "ABEAEIAAAKoAOJtxA3VybjpjMnBhOjIwZTgwYjg3LTA2ZjQtNGQyZS04NWEwLTEyZmQxOWM0Mjc1MgAAAAOUanVtYgAAAClqdW1kYzJhcwARABCAAACqADib"
#         "cQNjMnBhLmFzc2VydGlvbnMAAAAAuWp1bWIAAABEanVtZGNib3IAEQAQgAAAqgA4m3ETYzJwYS5pbmdyZWRpZW50LnYzAAAAABhjMnNofJX0vIif9m3tPEJc"
#         "KO3QAwAAAG1jYm9yo2lkYzpmb3JtYXRqaW1hZ2UvanBlZ2ppbnN0YW5jZUlEeCx4bXA6aWlkOjI0ZWUwZWIzLWE1YTQtNDBjMi1iODY5LTA0OWZkNWI2MDgy"
#         "NGxyZWxhdGlvbnNoaXBocGFyZW50T2YAAAHianVtYgAAAEFqdW1kY2JvcgARABCAAACqADibcRNjMnBhLmFjdGlvbnMudjIAAAAAGGMyc2jVLZfwwRKyKuPB"
#         "bS8/zQULAAABmWNib3KiZ2FjdGlvbnOComZhY3Rpb25rYzJwYS5vcGVuZWRqcGFyYW1ldGVyc6FraW5ncmVkaWVudHOBomN1cmx4LXNlbGYjanVtYmY9YzJw"
#         "YS5hc3NlcnRpb25zL2MycGEuaW5ncmVkaWVudC52M2RoYXNoWCDPIMNtcGeQYhQ3ogwVWu+ArQ7NaEUkUbXDKnhX8mP84aRmYWN0aW9ueB1jb20uYW50aHJv"
#         "cGljLmNsYXVkZS5wcm92aWRlZGpwYXJhbWV0ZXJzoXgfY29tLmFudGhyb3BpYy5vcmlnaW4tY29uZmlkZW5jZWd1bmtub3dua2Rlc2NyaXB0aW9ueGZDbGF1"
#         "ZGUgcHJvdmlkZWQgdGhpcyBmaWxlIGF0IHRoZSByZXF1ZXN0IG9mIGEgdXNlciBhbmQgbWF5IGhhdmUgY3JlYXRlZCBvciBtb2RpZmllZCB0aGUgZmlsZSBj"
#         "b250ZW50cy5tc29mdHdhcmVBZ2VudKFkbmFtZWZDbGF1ZGVyYWxsQWN0aW9uc0luY2x1ZGVk9QAAAMhqdW1iAAAAQGp1bWRjYm9yABEAEIAAAKoAOJtxE2My"
#         "cGEuaGFzaC5kYXRhAAAAABhjMnNoqCJU0bq1cep6luob4KCbOAAAAIBjYm9ypWNhbGdmc2hhMjU2Y3BhZE4AAAAAAAAAAAAAAAAAAGRoYXNoWCDUufX4aVkQ"
#         "j6fFt70NBWFnjPCynpUfaaxgAEYuoWRp4WRuYW1lbmp1bWJmIG1hbmlmZXN0amV4Y2x1c2lvbnOBomVzdGFydBRmbGVuZ3RoGRaLAAACPmp1bWIAAAAnanVt"
#         "ZGMyY2wAEQAQgAAAqgA4m3EDYzJwYS5jbGFpbS52MgAAAAIPY2JvcqVjYWxnZnNoYTI1NmlzaWduYXR1cmV4TXNlbGYjanVtYmY9L2MycGEvdXJuOmMycGE6"
#         "MjBlODBiODctMDZmNC00ZDJlLTg1YTAtMTJmZDE5YzQyNzUyL2MycGEuc2lnbmF0dXJlamluc3RhbmNlSUR4LHhtcDppaWQ6YWRmZDczYjMtYjdiMC00ODlj"
#         "LTgyMDItMGU1NDNlZTc0MWE3cmNyZWF0ZWRfYXNzZXJ0aW9uc4OiY3VybHgtc2VsZiNqdW1iZj1jMnBhLmFzc2VydGlvbnMvYzJwYS5pbmdyZWRpZW50LnYz"
#         "ZGhhc2hYIM8gw21wZ5BiFDeiDBVa74CtDs1oRSRRtcMqeFfyY/zhomN1cmx4KnNlbGYjanVtYmY9YzJwYS5hc3NlcnRpb25zL2MycGEuYWN0aW9ucy52MmRo"
#         "YXNoWCBzB2lxnCL8W8qg7G15OclmZGpnHjvgs2pp07L9Nsq60KJjdXJseClzZWxmI2p1bWJmPWMycGEuYXNzZXJ0aW9ucy9jMnBhLmhhc2guZGF0YWRoYXNo"
#         "WCDsVeNn0R3jKUlKJovGuu1NffzqgPc1TNesbxp5VowfjnRjbGFpbV9nZW5lcmF0b3JfaW5mb6NkbmFtZW9BbnRocm9waWMgRmlsZXNndmVyc2lvbmUxLjAu"
#         "MGtzcGVjVmVyc2lvbmUyLjQuMAAAEDhqdW1iAAAAKGp1bWRjMmNzABEAEIAAAKoAOJtxA2MycGEuc2lnbmF0dXJlAAAAEAhjYm9y0oRZAhKiASYYIVkCCjCC"
#         "AgYwggGNoAMCAQICFEDloAruwjnQvriD+gZCBT1nVRMAMAoGCCqGSM49BAMDMEkxFzAVBgNVBAoTDkFudGhyb3BpYywgUEJDMS4wLAYDVQQDEyVBbnRocm9w"
#         "aWMgQ29udGVudCBDcmVkZW50aWFscyBSb290IENBMB4XDTI2MDgwNzE4NDM1NloXDTI4MDgwNjE5NDM1NlowRDEXMBUGA1UEChMOQW50aHJvcGljLCBQQkMx"
#         "KTAnBgNVBAMTIEFudGhyb3BpYyBDbGF1ZGUgQ29udGVudCBTaWduaW5nMFkwEwYHKoZIzj0CAQYIKoZIzj0DAQcDQgAEmHoKa8tQGAUU1TS9QqU5W0Tp2N3X"
#         "svlK7BfQt6YWKwEzd2R3/dzKPEUDdCjlLjp9fT+KFjRVnuZ9v0oXvTe3k6NYMFYwDgYDVR0PAQH/BAQDAgeAMBUGA1UdJQQOMAwGCisGAQQBg+heAgEwDAYD"
#         "VR0TAQH/BAIwADAfBgNVHSMEGDAWgBTOUeIEgU5kWyP448TPmj6cwddcwjAKBggqhkjOPQQDAwNnADBkAjAxcx0UngF60stVjs5G4T2eiptsBk5mf9oCtfJP"
#         "AUBl8qs/PEXa8+gk1/X5QJ2DVcYCMHBfXN31YapiSqYvlIWrDVDJKOvXMl+kkz37Wt0PBI8sw486Mq6JeOhT+lRR4b1HCaFjcGFkWQ2eAAAAAAAAAAAAAAAA"
#         "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA"
#         "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA"
#         "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA"
#         "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA"
#         "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA"
#         "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA"
#         "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA"
#         "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA"
#         "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA"
#         "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA"
#         "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA"
#         "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA"
#         "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA"
#         "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA"
#         "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA"
#         "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA"
#         "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA"
#         "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA"
#         "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA"
#         "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA"
#         "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA"
#         "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA"
#         "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA"
#         "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA"
#         "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA"
#         "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA"
#         "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA"
#         "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA"
#         "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA"
#         "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA"
#         "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA"
#         "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA"
#         "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA"
#         "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA"
#         "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA"
#         "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA"
#         "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA"
#         "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA"
#         "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA9lhA/1exc+R6JTJxeg16Iu7dwFKY9YC0UhnkKSnlEe0WFOHQ"
#         "F3XXGBilp2adK/IlOf7aO4mRJHqypLT9/VOQMs3Gaf/bAEMAAgEBAQEBAgEBAQICAgICBAMCAgICBQQEAwQGBQYGBgUGBgYHCQgGBwkHBgYICwgJCgoKCgoG"
#         "CAsMCwoMCQoKCv/bAEMBAgICAgICBQMDBQoHBgcKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCv/AABEIAUMBggMB"
#         "IgACEQEDEQH/xAAfAAABBQEBAQEBAQAAAAAAAAAAAQIDBAUGBwgJCgv/xAC1EAACAQMDAgQDBQUEBAAAAX0BAgMABBEFEiExQQYTUWEHInEUMoGRoQgjQrHB"
#         "FVLR8CQzYnKCCQoWFxgZGiUmJygpKjQ1Njc4OTpDREVGR0hJSlNUVVZXWFlaY2RlZmdoaWpzdHV2d3h5eoOEhYaHiImKkpOUlZaXmJmaoqOkpaanqKmqsrO0"
#         "tba3uLm6wsPExcbHyMnK0tPU1dbX2Nna4eLj5OXm5+jp6vHy8/T19vf4+fr/xAAfAQADAQEBAQEBAQEBAAAAAAAAAQIDBAUGBwgJCgv/xAC1EQACAQIEBAME"
#         "BwUEBAABAncAAQIDEQQFITEGEkFRB2FxEyIygQgUQpGhscEJIzNS8BVictEKFiQ04SXxFxgZGiYnKCkqNTY3ODk6Q0RFRkdISUpTVFVWV1hZWmNkZWZnaGlq"
#         "c3R1dnd4eXqCg4SFhoeIiYqSk5SVlpeYmZqio6Slpqeoqaqys7S1tre4ubrCw8TFxsfIycrS09TV1tfY2dri4+Tl5ufo6ery8/T19vf4+fr/2gAMAwEAAhED"
#         "EQA/APzU1bRdYdyEDewFej/s4a34L+Duux+MNd8Mw6rrCHNtPeJvjs/eNDxv/wBs8jtijW9HHh6UpremXMM2MZmtyoH0NZrSWBG6MLyeFAr9qyrJo4eSrzXv"
#         "dE+n/BP5lwmKliMNa2j7H2j4F/bo8P6wVTV71VY8Hea9V0H9oP4ba5CpGsQZI6FhX5xW+nu2Hit257gGraS6vaY+zXtxFj+6TX1scRJx96Jg6fLL3X95+l0H"
#         "jrwJdjMOqQ89MMKkn1HRrpN1nqEZz6EV+blh8QPG+kMDb6/ccdmYmun0f9o/4haTgSagZFH+1iqjVpX1TJlCol0Z9l/EWzWbSJnFwrYU9Gr5S8YW7/21cBFz"
#         "gmq93+19qz2bW+pzHBGG5rn7X42aBrMzybgXfqKupVoySSdjKnCopXcTzHxgboePCqIRlh2r1X4cWd9Jq9lkMMsK881vUra+8bpcJEMM1exeB7gWl3Z3JjAA"
#         "wcmvGw1Ne2lr1PZxFV+wjp0PqjwN4fM2gQNLHn5B1HtW3H4Na6OIrY/gtY3gf4meH49Et4ZrmLIQAgmu30j4p+GAAq3Ef4Yr2Wqi2PGi4N6sr6L8FdS1eZUE"
#         "AUE9xXpXhL9maBIlkuwpOOmKxNK+L2m221reZOOnNdDaftAvCgVHU/Q1yVfrT+E9CgsIviOp0/8AZw0GVPLlhj+mBVbXv2RvDuoRnbbpn12isU/tCXifPGW/"
#         "Cnf8NMalEvyozH6VxcmYRldM7ufLpRs0cp4m/YmswzSW6AD6VwPif9lGPSo2P2hOOxr0vxD+0n4mu4mSKPaDXnPiX4pa7qspNzdnmu6g8U1+8scNb6nH4Lnl"
#         "Hiz4KQ2U7KgDEf3a4jXPhE7qxEP04r2TUPEtoMvc3G5j1JNc5rHjfSYVIJBrqcIvc4+drY8K1j4X6hasWROPcVzl94Sv4GKtD+Qr2jW/Fmn3ZIWJee4rltQl"
#         "t5yXMYPPTFYSoUy1iZo8O+Jfhy6TQZWdTjaeK+ZtXtJY9Umj2nG49q+1viTaQ3WiTBYR93sK+S/FumrHr8wEf8Z7V8tnuHSs0fUcPYyUnKLMXSLN1ONtbVhY"
#         "me9jhfPzECpNI00ZGU/DFdHoejRyatbhk/5aDtXiUcPex7eIxNm2ekfD/wCEcd1piXhh6gHpXV2vgn+yseXDnHoK9F+F3hOE+FonVRkoO1bU3g+JusQ6V9jS"
#         "wUIwVj4utjak6jTZ5jBc3VicCNhj2rQsvFtxbkF0IHvXY3HguI5/cA/hWfd+BYyCRB+VaujNbGUa66iaV47tCAsuMkc5roLHxbpdwgRbhQT2ri7vwRKMmNG9"
#         "uKzZdB1WzbEbvnsMVKdSO6NfaxZ6taXdnOcrKp+hq9FOoX5ZB+BryO1vNfsuhY469a1bHxjrcJAkic/hTVRdik0ek/asDB/nVa4vrWPLySLXL2XjC7lwkkD8"
#         "/wCzU81290nKnn2quZW0AvX3jCxs2Ko4OKytS8etdRmKMH2xWdfaUZn3bep5qrLp7W4zs/Ss22Wmgn1q/kYvng1E2qXDjMnA9ajnuCg2mOoHnRh0rFm8S4L0"
#         "uMBv1qGYpNkSrnPXNQeaAMrjFG8PyaixSdirdaLZ3BO1Bz61kan4JtZ8lQPwFdA6HsaaUcd/rxWUqUXui4zaPPNY8DXKk+QCfwrkfFHh/V9Pt2kVTwPSvbpF"
#         "QjDoK5/xrDp402QyxqPlNctTDxs7HRTrz5kj5yuLrU5p2WQkc46Vh63prMWmjjw/dQPvf/Xrt7+50eLVJVO0fMeKzrr+yHn3Er7GvBr0Y1U4t3Pdik0nY89M"
#         "q5NFdrJ4f8KyyNIyqCzEkA0V5v8AZtX+ZF2if0G/taf8E9vhFrvgK/1Kw0G3hZIGO0R+30r8rPhp+xdffED453Xw4sLuRLeK4baU6hc9K/ej9o2W2tfhXqTN"
#         "jJt2HP0r8vP2Tbnyv2uLy4SMfNK46f7VfqPDmLrZllHtMR7zhLS/a1z80zvCUcpzmNLDe7GcdUtr3Wp0Kf8ABEXXotCivdG8W3Ado922aEEVxPib/gkf8dtD"
#         "3Gxns7pVzgNEVJr9f/DWqPL4etUZRjyhxj2qzLaWN0P39sjZ/wBmvnocW4ylNqdOLVz6OfCeFrQUqdWSbR+HPiH/AIJ5/HbQ1Y3fgOOcD/njJyf0rznxV+zB"
#         "8QND3Q6h8MdSRgOTFBu/lX7/AN14J8N36kTabHg9fkFZF98B/AeqsTLpMOT38sV2w4wwcl+8pW9Dinwfj4v93Vv6n80fxc8A6z4faa3udKu7VwCQk8RU/rXH"
#         "/DLw34gvb5gyP19K/Yb/AILCfs7fDvw34Pg1eysYUuftIRHWMA4PavhrwF8GraGwkv7K0B+XOQK9angqWY8mKpv3WrnnSx9XL+fC1V7ydj5+udD1W08YQJLk"
#         "fMOte12lleJo8PlttcIMGuL8YaZcwfEmOzEJ4kAxj3r6L+CXwL1n4weL9K8D2RMTXnVwvIAHNYYeioVZ27nVXxHPRg31R5XZal40shhd7KDxg1q2XjvxdZHd"
#         "Isox14Nfofbf8EVr640SK70/xNdRTMgJ8xQw6elcp4s/4I//ABg0iNm0jWrS5AHAkhKk/lW1LMstk+VV439ThrZdmcVzOhK3ofHOlfHTXbEBZnbjrnNblj+0"
#         "lcxYMjnP1r0Px9/wTr/aB8NSOkvgoXIU/egPWvLvEv7JXxm0hW+0fDm/X1McecV3qopK8Gpeh515wlad4+p1en/tQ2AULPPg9zmtW3/aW0iReLpDx3NfOvi3"
#         "4aeMfDcvk6ppF3atnpNERXMXVr4hsj95vyPNZynUj8UTphKMlpM+q7/9orS3BWOdD9DXMax8a3vZD9nYc+lfOD63rtt99XOKWPx7qVo37yM471g8VBbqx0Kj"
#         "OfU90uvG+o6gSfMK596pveXNycySE5ryuy+LAiAEh5781p2XxftCQHI9+atYinLqRKhUXQ9BSJmbAGeO9Elu2OPSuXtPippUigmVM/Wpz8RdMlG1Zl596lzi"
#         "+olCS6EniPTxeafNFtycHpXy18QtFaDxTKgX/loa+qLHWLXWIZBGQw29jXzr8VkSPxrNEq9X9K8jOYKWHi/M9jIptYqUfIwNK01gR8ldB4fsj/bFsNn/AC0H"
#         "NVdKtw2CVrd0S2CapbsP+eg7V4tKKuj6Gq27n1l8KLAHwtF3+QV0UunnGBHWR8HZIW8Mxq7D7o612iQ2pHUfnX2MPgR8dNPnZzkmjyPyqc0i+HGflk610zQw"
#         "KPlxUMpP3UFOyIsYB8KwMCHVfpUB8D2lw+DGMVuSLMH+7TDceVkvx9aTSZasjKi+GmlStlkWrKfDPRQuRGuRVn+1rdDlp1BNSJrEfBSVT+PWpcYlqSMq68AW"
#         "cZzHEPbAqnN4NZSQiV06aujcEj8DUhu7SQ5MoB9KzcUaXujjn8HtjBQ5+lVrvwRIyk+WTXdC4sgctOp/CobzVNORMF1qJWKSkeZan8P7goWERP4Vy+reHL6x"
#         "YqEIH0r2W51vTFUqNprB1p7O/BCW6nPTiueUYs2hKS3PJWFxC2HjJx7UCdj0jrt7rwf9rkLRW5GT6U2P4cTvgiD8xWPJI2U1Y49Z5OAyHmpkXeM4NdpF8NpT"
#         "yyYqUfD1Yx83X2FPlkHMuhwr27OeFP5Vy/xG065bSJSgP3TXso8F20PLqOPWsvxF4EtdUt2hwBkelZ1KXNCxrSqOMkz4L8Y2utW+suIw+N57VnxprkzbQrZ+"
#         "lfVnjj9n2yRJdQeDhRnpXltv4a0qx1hrSSMcNjkV8zVy+pCpq9z6almFOdPbY8wGma5jlXor3ZfDfhvaOI+ntRVf2fL+Yx/tJfyn9GH7UVzIfhjfqG/5Yt/K"
#         "vzR/ZIh/4ykuJCM/v5Of+BV+k/7Ucmz4Y35b/ni38jX5sfsgOJv2mbwo3IuJBn/gVfacJq2RO38z/wDSWfB8UPm4jp3/AJV+aP1j8LSwjQLfOBiMdfpWj9qh"
#         "U/K2K5TQrqeLR4AQfuCrbalIo5FfA1MM5VZep+hUcSlTXobz6gijg1AdYmzhSfbBrAbV2DbS3NSrq1tbwyXd3cRRxRRtJNLLIqJGg5LMzEBVHdiQBUPDKC1R"
#         "f1lydkz4X/4LMX11eeErGL5sG/QGvm34MeGoJ/CLvJGCxQ49a6L/AIK5f8FK/wBlHXrub4c/C3xN/wAJrq+lXgN3Lox/4l8LrnKG5PEhH+wCPevz18Vf8FFP"
#         "2g57KXQfBWu2fhyxkjO2PSLYeaV9fNfLfWvusPxPleU5dSpzbc0tUl59eh8Y+EM6znMKtWKUYOWjlpf0Wr/A968feC2HxcidLNiDN2Q19cfsWqmj/H3wvNHa"
#         "sRvZW2j2r8bdf+M/xQ8X34vPE/xB1KWVmCtM925259QMde1QaX478Z6feLqNr4x1i2mhY+W8GpTK4I7DDZBI79q+dq8bYaUpqNF2l56/l+p9VS8PMXGnBvEL"
#         "mj/dbX5r8j+x7TNRig0S2aaF4wYVOZIyB09xTJru0u1OFR1PcAGv5Wfhd/wUd/bd+FljbQ/Db9rv4gaZArZ+yDxFJKiOMfKVl3Djr6EV9UfA/wD4OQf29vhx"
#         "LGvxMvPCnxBsYQFlTXNIFncuOOVntiCT7kfnXxKpUm3KMvv0/wAz7WVDFpJSV/R/52P3svfD+i3xP2ixjbPXKisu5+E/gXUiTc6JbnI7xivz9+Af/By/+x38"
#         "QlttJ+O/gzX/AIdX82FN6QNT03dxyZIsSRDn+JTX2p8Kf2nPhF8ffC3/AAmfwN+J2ieKtL2gveaFqCziLPaRR88R/wB5RXVReMS9yTXz/wAjzcTSwcH++p/e"
#         "j5R/4KY/BDwBovh6a/03SYUkAJBVAMV+YvibTIpLswCMY3dhX6m/8FGry71TwtKS5IPvX5rarokjaswMZ+90xX7DlXtZZTS53d23PxnNfYLNavs42V9jiW8G"
#         "RXEWfI+uBWHq/gBMkrDzXscGhKLfLJ27CsnVdFVs5T9K6Z4em1qc8a84vQ8I1LwVLHIcJjnjArMm8L3EXIDfhXsGraCu8kR9T6VlzeGQQXaOuGWEjfQ64Yqd"
#         "tWeXJpOoIxVGf6014dXgfAdq9TsvDVo77ZYx9DWfrfh3T1nxGg69QKyeFsrmqxKZpfBbRb+8spJJQzfJ3rx74xabJD4+mUjo3T8a+pfgd4eSLSJpwnGz0r52"
#         "+O6xr8SriPZ/Ef51jmdBLAr1R05RVk8e35M5zRrbGCR+GK6HS7aIXcUrcEMKzNLtwcDbWrZWVy95GiAkFhXiUoWPoqsvM92+Hni2Ww0pYkYABa6+x8escKx+"
#         "tc18NPBNxdaIsskHVR2rqI/h+UwfKx+FfUQjP2aPjqlRKozYsPFNncAeY4B9q1bPUbSUDZIOe5NcofB1xCP3ZI+lR/2Zq9mwKSN9KtcyJ9omd4BbMu7zFPHY"
#         "1k6xEpRggJJ71zyatrFqNsgJA9Kd/wAJTOo/eofypXRalc5Lxtfatp8rNbEjHpXNp491+0PzFiPeuw8TXK6ox/d59sVhN4cWRf8AViuaonfQ2g1YoRfFjU4m"
#         "xK7Crdr8Vrq4O1JefY1l6r4SQBiU5+lUtO0BbO6DPkDPXFc7lUTOiKjY7SDxdq92AA7c1btJtUuWBkdiDWZpElrAAHYY/nW7aappy42sOPeqt3Za0NLTdEec"
#         "DeSSfWt2z8NIqgGPP4ViWniOCAjaQea1LfxvBF0P6UnZFR1NWLQVT7sQ/KnnSJe0Y+gqCDxxaEhmINXYfGenP/CM0rFpruRpoVw+SFxUq+GpXGWx+VTL4rtW"
#         "Hy4H0qvc+LETJQg0mh3j3HHwlGx+cD8ap3fha2jzgKcelR3HjRx0YVm3njJ2J+fn61GponEwfifpttb+H58IOEPNfHHjCaVPFEogJGHPIHvX19461NtS0WZG"
#         "I5Q9a+X9b8OrceJJXA6ua8zHwlLlsejgpwTdzmzealnqfzorrv8AhEB3jP5UVw+xqHT7Wkf0PftcSPb/AAsvmyf9S38q/NP9hqWW8/ac1Bg/S6k4P1r9M/2w"
#         "4Nvwn1AnH+ob+Vfmt+wLpkkn7SuqMqZ/0mT+dfVcKTTyBvzl/wCknx/FEHHieC8o/mj9VNIBj0eDgE+WKSZWc4EdN09ZYNLgVkziMdfpTWu3LiNByxwATjn6"
#         "9vrXxL+JtH3UWuVJ6HL/ABZ+IvgD4L+ANX+K3xW8U2uh+HtCsmu9V1S8fCQxj0HV3Y4VUHLMQBX4I/8ABTT/AILIfF/9tjWLvwF4BuL3wj8Lba4K2fh6C6Md"
#         "zrAGQs+oSKQWJ6rACEQHBya6L/gub/wVHf8Aa9+LNx8CPhF4kKfDDwBfyIJ45MJ4l1dDskuyP4oIiDHCPYv1avzo13xQlzBJFciKQbgzhsgj29+e9eZjMc4w"
#         "5U9T6XKspjzKrNenl/wTX1Lx3O++2/dvFj91HH8ojYZ5G3jB9BxVKXXmuQZoIRIyKrlPOJZRXH3mqxy3IdpjCpyP3UeNvuBUEl7eabMJ7S7Rt4IEgPOD1yK+"
#         "Wq4hyerPsqVCKWh31prKarKji9KIfuCYZC89Pf0z2rYif7K4ttS2TsyhkkilPyjsSR1Hb1rgLJzq2nywresLmLEiwlxhwOpGO9dR4Z19tLlt7/X9PivLAr+9"
#         "EL7WIYc/Q+1Yqq7m/s1Y2Xm1SDPmXBNu+CPIz+6HQMueSOxqdb2F4/sLTo8zMCHCtGnA+6fRs/lWnpc7yaE17ZakkVnFc5idWWUru6B06jj04GM0t/aeIrqL"
#         "zrj7JdRuiiC/jUNsHGCGHT0+Yc1tGZlKmzPt49VETi4DwyIOLlZRyODjI6n+ddz8EPjZ8T/gV41tfiN8D/ibrXhXXbc711HRbprWRmGMq6D5JF9mByDiuEAG"
#         "nxwXlkquJH2y286HaDwMMRxuzwCOK6Hwro1/4hvxo9np9y008W2ztYAZWkYcEL3J5Iz2IrSOIdF8yZEsOq8eRq9z9DPh7/wXLX48eDIfhv8AtgaRZW+q8Jb+"
#         "PNGtvLguegzeWw/1Zz1lj+X1Fb1/FpF9cx6hp91DPBcRiW3ngkDxyxtyHVhwynsRX59eN/2Q/jdZ6auqL8LNdUEoY5otOfkEDgqOx4/KvRv2EvH3xh+FXxKs"
#         "fgH8U/Cutw6BrUrx6W19YS7dNvMbhtcjAicjayk4BIIr7vhTjKn7eGBrtNSdotdG9k12/L0PzbjHw/qxozzDCxacU3KLTs0ldtPo0umz6a7/AGGLJGi+UA8e"
#         "lY+rabuBO3H6128GjwiEEA9OhFZupaXnOF49K/U2j8jtyo811HTvmPGefSsu6stoI9ewFdzqWjANzGKxdR0xVGcfkKynGyBO5xs8EkZOxfpVGWxlklBODz0x"
#         "XUSaaS5wh696jOjvJMo2d/SsHA0U7I9L+Cujj/hF5mZMZQ/yr5Q/aBs0X4q3ar2f+tfanwj00W/hWZNvPl9vpXxz+0Naf8Xbu8g/f9PeuHNYt4W3mj1cn0xN"
#         "/JmDotoOARzxXR6HYb9Tt1K5zIOcVR0CxPysB2rqNAsgdWtgR/y1GfzryKMLWPZrVNz6v+D3g6ObwvDIY/8AlmO1dlD4DilH+pA/Cn/Bazij8IwHH/LMcV29"
#         "rHAvRBj6V9FzWR85Cgpas4C6+G6YJSLr7Vj33w/8vJEf6V69Kluy/Mo6Vi6lYRSt070RlcqeHgtjxrV/CRgLBofxArFn8KK+cJ+Qr1zXNIiyfkGT3xXPz6Qi"
#         "ncV47cUpcrM4wlE8q1Dwx5c2fKOM0g0FVX/U5J9a7fWLCMSkAd+4qq+nxNH8qDOOormklc3im0edaxpKRkgrz9K5nVdPkXJhOfwr0bxFpeM7U/IVzklgXl2u"
#         "P0rnnqbxVjzrUrvUrNsKze+Kl8OXuqX0u0sRz3NdL4m0W2CEgDNVfCmnLHcHYBwfzrDlkpeRqnfY29K0+6dRvBJ4zW3HojGIEgg/WpNKjAwu2t5RbiEKZF3f"
#         "3Qar3SlGTMODR2RfWpBaPEc7jn6VspY3cn7yGylK/wB7ymx+eMVj+JPF/hLwsrSeJ/GGi6aqDLfb9XgjI+oLZ/SplOEFduxrCjObtFXZagOEwfve5pZEDjk8"
#         "+leVeJv22f2TPChb+1fj1oUrr1i01pLpv/HFx+tcDrv/AAVZ/ZP0cuNJfxPq5XO02ukCBW/GVs/jiuGpm+V0f4laK+aO+lkua11enQm/+3X+bPoW8hIYqHrK"
#         "v42jG5jj8a+TfFn/AAWG8PFXXwT8CZ3b/lnLrOtgA+5WIV5l4t/4Ku/H7WAyaB4a8LaUD0MenNcMPxkNedW4pySltUcvRP8AWx6eH4Q4grPWmo+sl+lz7g8T"
#         "aoY9OlRDuO3GAc14dfagw8QSGW3ZRu5Zl2/zr5E8Y/tx/tQ+MlMWo/Fq+giOcw6fFHbr/wCODNecal448Za5cvdax4p1C6kkOXaa9ds/rXz+M4woTkvZU2/W"
#         "y/zPosFwTiYRvWqRXpd/nY/RxfEWjBQG1C1BxyPtUf8A8VRX5ote3pYk3MvX/nof8aK4/wDXCf8Az5/H/gHd/qTD/n//AOS//bH9g37YvxS0N/hre2S6lGC0"
#         "LADd7V8Gf8E99YtF+P2q3c1ymPtL7WJ9TXvv7W3haHUfA91Ppt/Jna3y+bmvj/4C+FfEfhH4oS3ekan5YLhnz3zX7Fk+DpYfK/Yw2d7+tj8PzXF18RnCr1Fq"
#         "rWt6n7GWGp293p0Xk3Ebjyx0avj3/guL+2Nc/sg/sN6tB4Q1H7N4w+Is7eGfDMkT4kt0ljze3a45HlwHYD2acHtTtN+JPxQttPQ6d4gjOxPutntX5N/8Fx/2"
#         "ofHHxa/aVtPh94lvnntvh3oItIYLeTKreXP76d/rtKIT6IK+KzbKnl2HdVzTV7W6n3uQ4/8AtPGqjyNaXe1tD4I8Z6mLa8ktrEJHHbDy1GSWc/X+eOtclfak"
#         "7KySStjrtRu/+FW/E1/9ov33oYUQEhd2Tn+tYMkpIJxg5r8yxVdubP2DDUVGmiXz5JIyTOQEHCk5/Kn21xGgLsu9hwVz1FUy7Z4IxToiVJO0njAArgctTtsa"
#         "9rqnl3X2u1jMK7cAKxwhPXntmtjR9VuIoRa20yFhIDGJOo7nr15rmrJ5XbZE21j2JADD8a07IpNcq5iG0LggenqKOYdjs7meyu7yK9tybaOWFWnSJsCJ84Iz"
#         "npnnNdFZXOpae8mm6dq5LzWaTTz28oXzVJ+bb2ZQQM9/SuO0qJLuQSS3Cwpkkl0LKABxwOuR2rpND0WzuLhJRb3Wy0VERjHnAzn5hnjIzgdO9NVLD5Gzt9Ft"
#         "9b8Qaal5ZIsW1Fa9iRhHhzgHO7gAjDbR0xnrXpvgfT/iF4A8eaN4uh0c213pNzFdW81uVMTyBlO4c8q/QY4zmuL8DxyQXL2txaNLp5bzns7NfOe32gBJgG/1"
#         "wwcFa9h8BeHbe6sdPS+NwiKVOmDUINzxbsfuFjzldwywBzjr2onOLWrOijRkpKyP2W+Dmu+FPjv8GtE+JnhuODyNQtFaWPbnyZgB5sTe6t+lYHxa+E2iQxHX"
#         "9MsIknUZlhRQUceoB6Gvmn/gnH8btV+EOqal8Pdejmj0DWJka3S4ufMNnchVA3H1YHBA9Oa+n/HPifUrYPcwQh7dwSyE9v8A638q8bEqkoX2kuq3T6M+2y6r"
#         "Wlo9U9Gns11TPBPEGlw6XeNCIcRuN0R9u4/A/wA6w7y1SUEKP0rpvGHiW0uZWsrxVjLTg27MeVJ7fjnmsmSyeIlXXP1Ff0JwFxI+IMjUqz/e03yy89FaXzX4"
#         "pn8qeJ/CMeF+JHDD/wACsueH927tKP8A269vJo5TUtFBydtY19oYcbiowPSu3vbYEfMuKyb+0HOAK+z5rn5z7No4oaEsk+1Ezz6Vfi8JxqUdk5NXVt2hu89e"
#         "asy3LCRVwPzpJxFKnJnbeA7JLXQpV28bO1fGH7REIb4t3ZRf+WnGRX2H4e1p7bSpPTbXx/8AHW/Wb4rTM1ux3vnIUmvMzC3srPuj2MuTVZW7Mg0GxYquF7Cu"
#         "i0azddWtsL/y0H86h8M/YfLV7kJGMdZGCj9TWpL4t+HOhX0M+teOtDs1RgWNxqkS4H51wRjGKu2ejOUpOyR9gfCSZ4fCkAPH7sV0x1Zk+8a+cNN/b9/Yx8A6"
#         "FHa69+0f4dWVEAaG0medvp8gri/E3/BZn9iTQ5misPFXiDVip4OnaDIFP0L4ratmuWUP4laC/wC3l/mZUcpzat/CoTf/AG6/8j7Hh1lJDhm/Wo57+JuVlFfA"
#         "Pif/AILu/s+WeYvCvwc8XaiR0e5ube2U/qTXm/ij/gvT4maRh4N/Z3sY0P3X1PXnc/ki151TirIaW9ZP0Tf5I9GlwpxFW2w7Xq4r82fpLr+pIsuNwxmsuW/t"
#         "m4Lr09a/KfxP/wAFsv2r9anLaDoHhPS0P3VXTHmI/F2rldZ/4Kw/tw6+pRfinb2Cn+HT9Fhjx9CQa86pxrk97Q5n8rfm0d9PgTPpay5I+sv8kz9YNa/ez/uo"
#         "3OT1RCajSzlICOrKeuGXBr8ZfFP7Zn7WHi1nk1v4+eJZN/3lhvfKH/jgFem/sgftv/GbwN4H+Ifh3XPFl/qxm8PG40i61K9aWbTrrds82NmycFWOV6ZAPaue"
#         "HGWDq11T9nJJ31duiv3OuXAeYUaDm6sW1bRX6u27SP0w8V3egaNHI+t6/ptkEHz/AGvUYotv1DMCK8e8Z/tM/s2+EZXGtfHfwtE6k7o4tSEz59ggOa/JHVfF"
#         "Ov67ey3muarcXs0jlpZr25eVnbuSXJyTUVrLJM2yOFQT0EajJ/IV41TjipVfLRopPzd/wSX5nt0fD2jHWrXb9El+bf5H6J/EP/gof+y/YyPBpHjDUtVde+m6"
#         "O4Q/8CkIFeey/wDBVLwFoQkHh74V6xeuCdh1DUIoVP1CAmvkCDwZ4i1OL7Suj3Hl5wJHTaM/jVgfC7W35klt4v8Aekyf0rGWZcX4p3o0Wl3UH+cro9Cnwxwv"
#         "h9KkuZ+cv/kbH0x4g/4LDfGJ4hH4L+F3hbTCD/rLtZb1j/30VArgfF//AAU7/bJ8XExr8Wn0mE/8sNE06G3UD0BwT+teUp8LpkGbnVl/7Zxk/wA6lj8AaXFg"
#         "SyTSe+QP5VyVMNxdiP4s2v8At5L/ANJPRo4LhnDfw6UX8r/+lFjxR+0X8c/Gkpl8S/GHxNe5/hl1mYKfwUgVyV3fXuoztdX1w08rH5pZ5C7H8WJNdfaeEdGS"
#         "ZYYtK812OEQ7mLH0AHU17V+z/wDsy+OPGt3PEv7LviDxCs0Bj01bS8j02NJz0aSSUElQOwHNbYThDNcyq2lNt9bKc/yTZ0VM1wOCp3hBJesY/m0j5nhsdTnG"
#         "Le0mYH/nnGcfpVqPwV4puSGj0acA95Bj+dfoBa/sCfHT7fZ+G9P/AGYfh/4bvrK13ajL4k8bS3rzvgjeUjwFwTnaPbmsv4n/APBPL4h6Vdar4k8a/ETwTpJs"
#         "7Mzz6V4V0i6eKPaDhQXJwzYBznvX1NDwsrzjeXtJddI8it3vO35Hlz4uoKWnKvnzf+ktnw1F8P8AxDnExhiHfdKD/Kr9n8OpSc3WsRD1CRk1o+LtR1/Q7x7d"
#         "NKJUMQJHBwfwrFTxZ4ifo0Uf+5Fn+dfK1sHw7l+IdKpTnJre91/8iexCvmOIpqcJRSf9eZtwfDbRtoM17cSn/ZAUU9vh94di5WykJ9ZJjisJvEevOP3upzY/"
#         "2CFqtLqNxO2bi7lfPXdKf8a6Pr3D1Ne5hV87frcz+r5jJ3lW+7+kdE/g3SA5C6XbkZ4Jn/8Ar0Vzfnw91b9aKx+v5b/0Dx/D/wCRNPYYn/n4/wAf8z9Zb/8A"
#         "4Kq654htTp2s3pdHHzDdTvBf7bnhm31b+04ZkWRxhsnrXxt4s+Fup+EIvtN9GwGP4hisbQI3vr0Q2sxGD2NfoEc9zChUVOpFfkfiEchwGIo+0pTbX3n6meCv"
#         "279CupIYpr2EqzqGDPjjIzX5HftSfFnxB8S/jD4w8favqPmXGt6/dXE7xvwQZDhR7AACvePBngXxbe3tv/Z9xKQZFzgn1r5J+JsdxY+ItU05kYGDUJ0kLH5i"
#         "Q5BH4V4fF2Y1a2Ep3jbV/kfV8D5dToYyq+bmdl8tTj726e4mMkhyc9c1XfJJcr+RqaVPNG1T3546UR28izBQa/J5tt3P12KSViJUDHjP41LHbgxk7unX1FXY"
#         "tPlEgAQsWBABGKnl01rZgu0dOaxbRoosrW1q0sQTYNueSRya2tPsrqEeRFIdrr86qBz9PSn6dpqmBS2fl6J3zW9odgn2sgQqBJFzljgHsQf85rGdTlR006PM"
#         "0X9A0yKTS/s6wZLyKyO4KrEAMZHrk133hvw1q09lb6MY3YN+/wDJQZdl6ANg8+uT2ql4P8MS6pKpW4aJIuSuRtTHc8969L0fw5ZJYrq0Mt9DdRcxSQDKyH65"
#         "4X25rhqYrlZ6tDBOetivol3B4Mlbbrs6zlwsi2FtlecAsXPAU9MD616T4X8S3Ml/Y6Xqmmo9vbWxW1lfJVWJGXXnkNnAPVa4zw/Z2WiRC91ZFlluGzAjvuyD"
#         "95255/oK7rwJf2moXsemeHpfMRVwhdc+STjKrzyP/wBdc1TFyirnpYfBRcrHtHw48Qz2zWU1xaRB7VlWzWyLybfu/dB+8fVj0NfXfhP4r6nrHhOLStYtHMwj"
#         "VVjLZcYAwCe57mvmH4QaP/wg9rBd3yLN5hBdXOSOhxnt+HFe3+GdX07XriM6fpsryKAEijJAXpwSOteTPMfaTsfU4fK/ZRuch8ZJdXdnNtasJVO9ER92BwRz"
#         "9a6K38V2V1aQ3Mr48yJWP1IGf1ruPEPwm1KDww/jvUYoY4IiGlLMAMHvyelePeOn0aw8SywaReI1swR4/KcMo3AEgYPrX694Q4uMMxxWG/njGX/gLt/7d+B+"
#         "KeOeXyqZVhMYvsTlD5TSf5w/Exv2jv2ofhp+zh4IPjvxy9w9uZhFFDaJueRz0AFfLniH/gs78Mirf8I98LdVn/u+fKqVlf8ABXnWIF+Eeg6cJj+91fJGeuFJ"
#         "qj+y9/wRMb47fB3w38XvEP7X/wAP/DNr4it45o7TUL0ebbhjwr8/eHcV+iZnjOIq+bzwuWqNoRTle3W/d/ofk+RZHkFTKY4vMG7yk0tbLS3b/MxNb/4LGeNJ"
#         "pGPh74P6fECflN3eFj+lcd4g/wCCt/7Sl6xOlaX4fsB22WZkI/M16z8e/wDgkj+zb8CfAWpatN+3j4Z8Qa/aziOz0bSlXbPyMsWLcDmvmfxd8Evh34LnhgXX"
#         "bPVFmj3iW1vQ4T2b0NY1cm45nQ9rOvGEfVL9LntUKPBMKns6dDmkv8T/ADdi7rv/AAU9/bJ1iN7ZPiobON+Ctlp8acfUg15lr/7Rvxx8U3j3+ufFDWLiZz8z"
#         "/adp/wDHcV0snhnwBb8rbWo92YGoh/whtodsH2cHtthBrwMRw/nVV2xOPX/gTf6o93D1cmo/wMGl/wBur/JnCz+L/Gur5OpeJNWuQeolvZWH86ktNG1zUjmD"
#         "RLqcnuLcsT+dfSP7LXwO8c/GbxvYz+AdG0yQWN3HMBrkB+yzFWB2uo5dT3Ar9JPD3/BMj9rx7HTfEf8Awtr4XeGE1pwxsNB+Hwm8gcc75ifSvewHhzGVGFbG"
#         "YiSjP4fdWvmm5focuJ4ohRqOlRpRvHfV6fJRZ+LcXgHx+8Rmh8LXscYIBdoSqg+hOMCmv8L/ABrc/NLBFH/11uBkV+vf7cX7AXxd8D/DCTwj49/aovNfsUlW"
#         "8j0jTfCNpYwtcKuFZvKUMcZI61+Y3xL8H/E/wFqLwXVm7RAnZKIetdWZcAZVgMJHFctWpSl9qLX5ctzPBcTV8XXdFOEJro7/AJuxwln8FtemYGfVreP2UFjW"
#         "3p/wCikAa98SSHjpFAB/OqcGv+PruX7PbmYt0CxQc/yq/ceHPjILFtTufDuutbKMvMts5UD1OBXj4XLeGIR5oYKpUt3crfOzO+tic1k7OvCP3fqjS0n4BeCJ"
#         "NVtLPWPFNxaW893FFc3szKEt42cBpSB1CgliPavpXxB+xV/wSW8DwXD3X/BSm/8AEEkdrL5FtoPg6dmacRFo1JIxsMmFJ7A5r45fU7mdtl1LMTnkO54/Cu/s"
#         "PEWnavoSaRe2sECwWQSCW2sF3qVwSzPkHLdC3PHAFd+C/sGs5+wwsI2X2rS/NaW9TjxUczhyueIn58tl28me4eLPB3/BIHw78HNTn8KeIPiTrHjFvCx+wNqF"
#         "mUs4tUMQJ+6M+Wr5AJ4xXy18I7+BNL8UtI2C/h/b9TvFdP8AEW/mvdLXTkFhJHaWbAXdpphtpZyRn95n72Og4FcN8NY5v7K1xlXhrJIyfq+f6V89xZUg8fh4"
#         "UqUYJRl8MVG/rbex6WUU5xwdWVSpKTbXxO9temit6WPUf+Cd3jT9lzwD8cdR8QftaeDp9d8Lv4Vv7eGzt9OFzIt7KoWGRVJADKckMTgV9kWf/BST/gnB4Ii0"
#         "pPhl+wbrksunjE0YFhELsLG0a7m2u2CcOx65Nfnn8C5rzRvGcGuWd7aWtxaMksFzfW6zQwNuxvdGBDKM5wQa9P8AEnj/AMX6Z471bxLaeOY5tRvVa3u9Z0eG"
#         "OBL2PaFyqqgCqwA6AGvX4TxONw2RRdFqGstba7vrzL8um5yZ1h8PVzJuonLRaXaX3JW/G/kei/tpf8FH/CH7Qfw+tPhn4W/ZU0fwebbxU2sy61HeLLezxiGW"
#         "GK1LLGoWMLLk4+8ygmvmY/Eu6UYi0qBT2LyE1sap4F13xfqKf2PYvOBF+8mx8ic5yzHge9en/Br9kb4Jau4uPjB8X7uInpaaDpryhT/tSHg/hWzwvGOcZjJY"
#         "eXut/E7RW3drX5XHGtkeX4Re0XyV2/u/zPF4/G2uXp2QRQqT02xZ/nWnZeH/ABz4gIUSSIrf3UxX3T8KP+CdH7LniJ0/4Qr45WYnl4ji1WzdJCecDHrXufgD"
#         "/gmJ4c+HN5J4i+Jl1bapHDEZdM0bTpAr3mM4dyxGxOlfWYHgDM6kU8wxW/SLdn6bX/q54mJ4mwkZWwtH5tHwl+zx+yZ431zV7LxDHpd3IIJ1kF1IDgEHtmv0"
#         "q+Bvwq1jT9S0uSeAbxImVLZ79K+K/wBp79or9oiLxPP4E8K6FF4f0ezkMcWn6G6sSASBukXnOPSvoT/gmJ+0j408R+K7H4eePJbuaVZ4zGt+p8yIFiAwY/fQ"
#         "nj2r9JyWhl2UU6mCwcWpRTu2mlJpdH/Vz5bMK2LxnLiK7TT6J3sfQUniPw1qv7QTeG4YTNqTXz277BgAop4PsB19cj0rhvjf4A0kaXrOp+NdftNOtNSunRpb"
#         "qbbuQZ4A6mvT/ht4Nz+2z4gu7XQSqQtcz3F402QWKgAKueOT1r5B/wCClHiPx/4y8Yy+DPDEn2W1sgTfalIMiIknEcY/vY616v12dNNxV7Qi7LVu97I46dKM"
#         "nq7Xe726HPRfsQfC/wCLDTxfC74maFql0Mk6cbhN7deADXlvi3/gm14si19tHbwDdxXIY/ILRsMOeRjqPeqP7Lvw58I6V48/4SnxV4ycpYPuNxJfmIBuehUg"
#         "u3oBxnvX194E/wCCgLv4ofwNb2lnqvhKVfss9q96zXpU5BlSXOUbuFzg9K8mGDwGb4ZVMVhoXd/ddm9PO2/l+J1SrYrBVuWhWlZddUfIN/8AsJeCvAMRu/iX"
#         "rFtbFP8AmG2oWW5c+m0E7fqelc9N+z74L8XXP9i+BvgzAykkefdyO8p9yVwF9a+/vGn7KXw1uoofFVtrCrompRm4sdVgjLLKuTkOM53qflZfWtTw14Q+CNz4"
#         "LuPhn4D8SzDXLiNkhubuxEIlUZJSMjvj15NTLhvIZxShQjyve0F+N07W6lrM8yjLmlVl/wCBf5H5wy/sZeB45WjuHsEkViHVJpSFPcDnpRX3gf2SPA6EpcXk"
#         "zSA4dgQMnvRUPgfhu/8Au0P/AAFEf2/nH/P6X3v/ADPGP20PDVjpnhdpraIKdp6CvlT4QxTahru1s48z+tfZv7fNgln4TYIMfKa+Rv2frCS51792pP7znFfk"
#         "Gc03LNqS8jj4Zqr+wKkj7e/Zr+HVtfWC3c0ILKgK59a/P/8Ab1+F0/wz/aj8aeGmhCJJqxvbXb0aC4USp+GG5r9LP2b/ALRa6WFMZ4X0r5i/4LLfCljdeG/j"
#         "vp9iSssJ0XWnQdGXL2zt+BdP+ACs+KMEquTc8V8Dv8tn/mdvBuPdDP8A2cpfxE1891+TXzPz5l8mG4ZGAI7Y9aswC1aQPI6jAyOe1MvNLd4xMBkk/LjofpUU"
#         "Gm3IlKshUEdfWvxetGzP3WlK6RuadAZ7hJUOMdPpW7YeG471S725Zh/qyG4JrlNPnu7KcQ53Jn5QfWuw8MeIdk7OxJbo2e3pXn1VJK6PRouD0ZZuPCMun2iz"
#         "xADA+fnr7iovBmmeIvHvjK28CeBNOe91K7k2xRIcKPVmOcKo7mnePj4t1KCG08OQvL5+fMMY5U+nsK9i/Ys+FuqeBvCHiLxxcTKNY1G/tdE0+dDuMTzMMkH1"
#         "5yfpXk4/GRweElUbTlsl5t21PeyrLqmYZhGjFNR3b8kr6Hqw/wCCbfjbTvB1nJ4N/bV+Fd143lQEfD/Ur17SSRz0hiuZP3TSdsMVBPevnz4h+M/2mvgt4nuv"
#         "hx8UvhtqPh7VrVttxaXemsHwONyHO11PYqSDXuv/AAV3/ZX+G/7PHijw1r/w78baRYGLwzbQXGlPetJqGoXw+aS5AGcZJ+8cDsK9v17xHpP7QnwA8MeBPirG"
#         "l9qmj+HrUC/uQDOHMQOA/UYGOK+fjnM8PQp16tqkJtrblat6aNf1c+sqcPU8ViauHw7dKVNJ/FzJp976p6f8A/Pj/hdvi25kVNXGrJGT8/k6OBx7YavVvgp+"
#         "0v4L8KXiPqWk+J7nGD5VtoeDxjp83/66veJPCmj+BPFCaPcWytB5mFlAGSPSvof9mPwV8KvEmrpq2oeGdOZYItm8xDLkgdu2a9WtmGEdDn9ldPzaPFwmUY6O"
#         "L5PrFpJ9ky94Z/4KM/szDSoLfxL8OfHdpLGgVp08Nuy9v7pOK7LwR/wVO/Yt8N3wlXxPq1m/Qx6hok8OOncqQPevW9B/Zp0XUoTqXwj1p9NuGUMbQt5kD/ge"
#         "leA/tlfCX4jaNpbNeeCIH1W3kUBP7PjPmqSACCQM5PevHp1strVVF0XG/VTf6pn01bD51h6LksRGVls6av8AhL9CP9sH9uez/a28IN8PPhz+0h4W8OeHlj3G"
#         "0GsGGe9lwNvmM2ML/sg15f8AsKTWvws+FuqT/FL4x6Nc3mpeJALPT4tbF5LBCFWMSttJ2IzEHJwABk1yPgr4X/tb3eufECw074CeGzL4C8ISan4hXxFpMI8i"
#         "CRUWNod/yyzNvBRRyeTjg1f039nj4Xw/s+6bZv4D06HWPEF1pmlecYALo38l2POUlW42hTlcdK/ZfD7BVaOLq18Jy81KnKdpPdbfZV23pa+mp+E+I+M+u4Kl"
#         "TxfNy1KkYXjHZ7/abSSs27a2Mj/grjI8vhPwjDCwdXv5j8pyDiMcj86+e/AZsT8PS15r0q3sAUWdl5RZHHGST0FfR3/BXGztbOLwho1sw8uK4uvLHoqqiL+g"
#         "r568I6Np8ngp5rvXJIpI4v3FpFbF95x1Zuiiv0qphpw4vxVukIre32U+6+R+f5NWjPhXD+cpPb+8/J/11OY8cTX2o2cUspDSbgqlRzj8K6z4I/sa/H348Pt8"
#         "FaEix7d3mXUwjDfTJ5r1f/gnx8CvCHx8+J1/oXjeBpYLSzWSAqc7HLAZr9MfAP7Auh6f4Wks9FNvGBEPs92kxjZTgYA5r6fJuB8tzamszzKs1CfwxTs3Z2u3"
#         "8tkZZjxLicubwWEgnOO7autUnovn1Py9T/gmX8e/D8hXxjoFzDg8FbdipHqGAwa9M+AP/BLDxv481M32r6e1rplsd1zdzrtQAdeTX6Y/sq/DL4ueBtcvJfiF"
#         "4uceHdIDPeR3rCWNo1543ZxwKp/tO/tZ/A74jfCfXdD8G6BLaQWquBa6Ywje5xxuIHY19lhOEciwOOVLC4X2nLa8+ZyjG+3Mnu/JP1PmsRxFm2JouVStyXva"
#         "NrN27M4L9kz4V/s8fD/WI/AvgLxro1/rFnj7Ra29yrSAjGT15r6w+Pfx68TfCzVvhf4Z0Lwh9rh1vUBBcykH92vy/wCNfmN+xBrPwS8T/EKa8On6l4f1a2uQ"
#         "bK5mUhSwI4LD36g1+xdt8NdO+KNj8MPEOqpHIdNl852AzuOwc1vxJXwWDxGHr4lc9O09NknySta1uv3HPgKeJrRq06btO8devxK9/kfLv/BTr9qb4f8A7P8A"
#         "BJrev+FoNWuJI1WCxmkCg8CvAvgHo/7Kv/BQjwJLNe+CZfDGtI2wFk3QM3sfStb/AILCz/D1PH+oXmr6W+r6ik7Ja25P7q3UHGfrXzz8D/2iNZ+F/wAO49Gs"
#         "fC7WrX8u1ZLE4kQHuB6+9enlGBnHLqKhNxvTT6799bq3S1tTnxOIi60243fM/u/O/mfQ8/8AwS/+EHwWT+2vG2im5lds2lrYR7hOOx39FFSaD+zn8SPiLcSe"
#         "Ffh5oOn+HNGETeYsVsp3KB0d2BLH2r1/9gPx1D8YfDt58JfH/iO8uwYftOjtqLZmhYcsmTyciup+JHxv8XfBzxDHoHhrSrGDSoJlSVPJy0w6EljShisdTxdT"
#         "BU4xlWWqfwws9mlbfpbXXrYTVH2ca05NQfTd37Nnwr8Rf+CV/gl3ufGfjfTbSMx+Y25YxGZ2VWPyquPTrX5tLbDSdRkm06Xy2huZPKOAcAOQOuQeBX7lfHrx"
#         "NqviSPU9SveIE0m4khxwqr5DtgV+En2t5JJJS33pXb83avh+NfY0aeGqOnGNSTk24pL+Xdrdo+s4clVre1jzNxXLZN3/AJtix4017UtVivtV1e+e5uJYWMs0"
#         "gGWwMc4AHT0FcV4N1Oa00LVdn8aRj+ddLrbl9Hu2x/y7t29q5nwvAp8O6izjq6/opNfi3ElSrUx1F3+zI+/yyEI4Wat1X6Gl8DHubrxpb2kM8ETy3MCJLc3K"
#         "QxId4wXkcFUX1ZgQB1ro/H2qalqPjTU5r69tbiVr+TzZ7F42gdgcZjaMBGTjhlAB6gCsj9nzw3F4g8Xw6Y+mC+E1xGrWb3q2wmHJ2mVuEHua6TxfpNpbeJ7u"
#         "3tvD66WIZvLaxS8NwIiOuJD976jj0r0ckw+J/sGnro2+/d+Vvxv5HLj6tFZrJW1SXb/O/wCFvM+kP2DfhD4z8X+FbTxJoBtJFj1GfNndKGWXBAO9W4ZecevN"
#         "fbekfsCeGbCCbxjaWOlWs2q2bCDw9c3CjZc87miJPK8nA7V83/8ABOC+i0P4caDfzttH9p3QyTgYLjr619dWHjJviX8QkSOPzYlK21knog449ya/ozJMPOlk"
#         "uG5LW9nFttX6I/MMyqp5hVcv5ntp1KPgf9mvR/2b/B198b/ijZW/naWmbO2n248052j8T0HXGTXxp8Rv24fHuu/Fa+16D7TezXUjRtdXchSILyAqjsg/u4HS"
#         "vsT/AIKNfHXwV4X0iw+F1zdh7bQIDGLfcWN3fMMySbc/NszsXsDmvyk+L3iDxTqfiie406FIonc7Q82G6ng46H2rHNc4xeAy+OJek59IrVQ6Lyvu/u6F4DBU"
#         "6+JdNbLq316/dsbnxK8UfFm+8XtrVutq63MpdTZNwvJyOT196+5v2D/E+r6v4v8ABV5rmkRrqltfxK0kyBTdwMxB2t/e6HHTjI61+ddlH4+EtnqtrfRyzRv8"
#         "6iQ8g5656jr+Vfpf+wHrlv408S+D/Cnifw1JaXkF5DcBuqyICzBkbPfHT0rl4dxU8TLE1qvPZq9parboa5xSjRp0oQ5b3tdaPfqfcPhnSPDejfEbxj8S9QuH"
#         "juY4GRIv4Apjyz9ep2j8TX5Qft+fEbxN8Q/F+oaVb3H9keH7ed9gziS6JLZllPbPZfSv2b17TfDEfw78W33kgSTWEp3A8sRGcY59eK/B39ta/wDFHjzx5eNq"
#         "+3S7S3uGQWSHCwgMwG8nq3Geazw+NVTLMVWUG5Lkile2ij+RFOk44ulFySWrva/X8zzi+1z4eeFdDjstNl+0XMynfdTsDnrkqCeF/wAa1fg3YWOv+IreXw74"
#         "q+w3Ikyru5KuRng47V5h4v8AD/hLT7/7Kuoee0MSq8sl0AN2MnFbXwy8NtC765p2rCFk/wBQ0cxck88kg5A9+lfMYLNsTLNYUpUocsekXqrfrc96vgqKwTnG"
#         "pK76tb38j9df2LfE1t8SNEvf2dPHaww3GoWxuNGnSTdE10g6oSeN4GCtcV8T/AV94G8QGeEtFcWF2HXB5RlbP9DXz3+xP8Y/EnhP4oaPB45mZovtStpuswTl"
#         "kjmByofnjPTOB6Yr7X/av0STU9fTxLBHiDWbFLpSo43MMN/48DX6fhJqeJUqbajUV7PpJb/erfdfqfJ1YOmuWerXVdhlrf2moW0d+ZI8zoJOT/eGf60V49D4"
#         "q1+xhSyUtiFQgzntxRXtKjDuee077nln/BRPWjF4beJGHQ96+bv2RIhe+IWd14D+le0f8FB9XW6054vM74615R+xfYoNXkf1bvX83458/EFKPZHRkcVT4SnL"
#         "uz9DfgLolqNI3lR90Vi/ti/CPTfiz8DPE/gG7t1kN5o80lp6pcRI0sTD33Jj/gR9a6j4MBbfQN6t2qr8SfEv2e7SDqu8BgT1BOD+hNfRVKUatOVOS0aafzPn"
#         "adWdCpGtB+9Fpr1Tufidp/h6/bTzesjkMfnUj7p7459aI7WKQNEBtb1LYxXq3xU0W28DS6ppMRUGPV7kIqn7q+Y2B19K8rn1J7i4Mi26+hI6sK/nLMqP1epy"
#         "X1R/U2X1fb01NLRk6aTA4QSwbQBnIPJ/wrY0jTrG3cAABZO4PH86pabFLOTcNk8YCiuh8M+Fp7rUIxtMisQwk3Y2j3rwK1RRjqz6GhSc5JJHXaVp8NjoLXzK"
#         "A2z5B+HWu2/Z78YajL4CitbRQx0n4raNd325sBLaVvKDnnoHIGfesJ9JlXSzDt+ULiq3wR8Z6B8IviVO/j3QX1Lwrrls1h4ksInKu1s5/wBYhHR0YBlPYivm"
#         "MUliKMtLve3p0+7Y+3y+f1TE07u0Xo369fvNT/gpLrHi/wCH37WniWfxv4Zhu9ZS7B0+XVQXjhiHKMqZww9M8V9bf8E//iT8P/it/wAE+vI+IdhZ3PiW48VX"
#         "QuvEIUfarW4XHkRkDnynXK46V6n8KP2aPhd+21e2+mfEXRNF+MXhqHwutrY67d6l/ZfibTI14jkODsuSq4HmDOcDIzXiN5+yPoP7B95eaP8ADzxZruu6L4m1"
#         "PM0+paW1vFYNAcx2+7O2WXBO5xgHHSvCq4zC18tjhuW1WFrPo0tGl27201PqKOXY7C53PFOalRmrtX1TeqbtvqrJ9meWftN+FZLTWoprSIhllwOentmtL4Oe"
#         "JL/QBE4vmkIXDM+Ae3oef8ipfjvqkvie0O5CXmONqdTnqBz+VcTb6hqGjxQpboTJG6rJGpwFQAAhRnlu57DFelhYzrYBQe54mMnChmsqi2Pvv9kv9oSz0a+S"
#         "HUp1bDD7zZ//AF19m6v4H+Gf7Qfw/j1G4a1+3Wse6Jjg5BHKn+8D+lfjv8PPFWp6XrEbpcNtJBBDfrmvqb4PftN+K/DiJpVvLMVK4xu/lzXmTlPCtxeqZ7tK"
#         "EMZFSTs0dN4s+G3jrwFafF3w7DqTXOjXHg1byyZny5FmyyJCxL5OxRMc+gFcR+2D8JvClj+0x8Jo/hR4euP7Mh8EWvj7xoLcF4bS9ug8ds8mCRGZWOQD1IzX"
#         "feJ/H3irxFo3iOV/EMmkWOreF72x1fVEQO1vbSxbHkVScFucAe/vX1v+xt+xNqPw9+A2qDxVdXni9fEljbReLPFWriNJL23t7dLe2i2AgRxwRcIg6HL8kk19"
#         "jwxxNLJsbSxVnLpKK6xvG7fTSyfqfHcXcKQzrL6uE5lBOzjJ9JtNJeur+R+C/wDwVt1+6ufFPhSz3n5YrhgM+pQV5P4H12ay+FuoWFtqkyyXNuEltVtNwYcH"
#         "Jf8Ahr6K/wCC6fwftvg3+1DoPge21E3ulPpT3mkX74zNbvLtAbHG5SpU+pGe9eF6dHpmg/DSMWWolrnU/wB3dWvlfJHEMEHPdifSv6JyXE084zvFY2lUvCUI"
#         "tPycV+PRo/nOpgquTZNh8DXhapCUk15qTv0enmfQn/BHe0ZfiJ4kv2HK2UKBuwy1fqX4givvEVvo3hXSb1lhj2NOYmILscelflT/AME4fGumeB/7emLKss80"
#         "QDew/wD11+rP7IF3H8Qdd0fcvmKXV3JPQDBr9rylfUeF8PW3VOMn+LPgM3/2nOqsf5ml+CRv/ttLpvwh/Z1g8Iz6qLa41eBZtRlDYcxgcL71+Uuu/HjUPDfi"
#         "K7i8G6PujKlPOuWIDds19rf8FjPjiV8XT7EN00B+zWFkh4AXjcfQcV+VnjrxB4w13Vvtd5qMdqA2fKibAX/69a4fH4jJMhoyk26lT33Zfzeb00Vl8jFYSnmO"
#         "YTUbKEfdV/L07n1R+xd4v8USeIr/AFHxD4dhvLWa6UvHEAGUkjn6DrX7qfAn7HYfC3wfaSffjsEYA/w5XOK/n3/Yq8G+Ok17Q9R8P+LPPOra1DbvbrLkMpdc"
#         "jGetf0TfC3wallp+jaZcjBgtY0IPbCAV81x9iXPJMJKtdN8z13tb/gnpZNR9nmNZU7W0Wmi3/wCAfiV/wV++IHi+8+MupeH9AtPJg+3SGe7PWRt33Rk18TaB"
#         "4w+IE/iS2s4tc8x4JAERpuB+vWvs7/gtnovie1+Kt7qljE/2Ox166gyh6sSSCefSvgPwpaam+orPdW8gZ5dwYjB6+te3mOKxFOthIUuZRcIbN2tZCy2hSqYW"
#         "rOXLdSl01vdn6gf8E+fi1rOl+L9Kk8YRPFNayo9veDtjGVbB5BGRX2T+2D8M7MXv9qQZMV3GtzA2ONrANXwP/wAE+tXurKeFtYlGo2AXbLDJ/rYeOor9Pv2g"
#         "30jxL+z54c8Z2jAxNpaIrHrgD/61dmdV54LO8FVjf37xb9dV+p5WGpRrYWsn0s1+TPg/9oj4xa74M8O6rYWl3BJbLoVxE8M8YP3oGXOeo61+RXhDwnp/iF3g"
#         "uvFuk6V5aBlk1aZ0EpLY2rsViTznp0r78/bl+IhtW1axt5uHtJFyG6/Ia+Bvh94l1nTIb0aV4lttMWSGMXDXEyIZcvhVUujYIPPGPrXzvHCwkcZhKVWPSbf4"
#         "W6rt3PouG/bvC15wfWNvx8n37GT8Q7CDw0mq6KNQt7z7Krx/arRiYpsY+ZCwBKnPcCuD0bVWg0G7QdWfj/vg11/xLu7mT+1f7SnMtzlhPI0gfc+Rk7hwc+o6"
#         "1w+nRr/wj1zIT/y1IH/fFfgfFVZrM4Rhsov9T9MymH+xty3bX6HZ/s4rqGo+NE06y8KWmtyyuqJpl7ceVFOTxhm3LgDr1Famv3zWeu3ljNpkdnJDdyI9pC+5"
#         "IGDEFFOTkA8ZyfrWN+zvosGt+LRaXekx3sbZzbyxSyK2EJyViDOfwBqxc2x+1OyQKimRtsaZwoyeBkA8fTNe1kksQsgotbXl+fp+vyOHHRpvNKl+0f63t/5K"
#         "vVn1l+yR4xuoPA2iaClxtjSaVtqnuz9a/Rr9iz4ejUvEy+LLlC9rpVq97N3yEUnH54r8ov2ZfFC2Nzp1hIcbHOB+NfsH+y/4iHgn9jTxp8SrbH2ya1Swstx6"
#         "u5x/Wv3rLMbUnw5TjT3koQ/8CtE/NcwoqOZSctk5P7rs/PX9tTxK158TdQ8a+M98tzdzyNZWCvgohZjz6Dnk18hfEjxZrHiK/f7DaRQLkhIrdMAD0z3NfU37"
#         "VVlpkuu3XiDxRqUb3suf3kpLAYzwqA8ivkfxPf8Aia41aWPTLCTaWOxtgBI9cA8f55rzOOasqNqabUX0irs7eG6cZy52k2ur2NrwBaePbiO0eJLjYt0EO1dx"
#         "UdmI649a/VL/AIJHeINP+JnxG07R7zQVjvPD1pcST3oODNGchdy54ZWPX3r82P2btF+JFr/auvTmWPybTNogYEs43HdtBxgANnOa/UT/AII2ajo+paxqesXt"
#         "ktt4iv7WQ3bRcJLDE+zeBnjLN+O2tsmhVpcMVKiU05Rfxb6e7/wTPNpQnmcYvlaTXw+ep91/FR9E0n4c60VtXaWK2ct5fIJOQO/TmvwB/wCCkVv4zm/aM1/w"
#         "wbKRLGdYb3T44kOLhWXlic/N824fUV/Qj4wsIZvh5r0ayRMv9nSs3mybc8H/AD+NfjV/wVd+HvizWND0n4heELdkbSJmF0IcM8kD8HJ/uhhnHvXlYHCTx/D+"
#         "Kpxcm002lu1bVfdd/I3jWhh80pSaWqsr7J30f36fM/O3xR4B8TaNrU8GpQR4WVVQLIMszDO0cnkZ/Suh8I6V4m0Jo7myikQZ58l935/1rq/EfwT1ltJ0bxTq"
#         "OqfZUvrD7SPMJJfLHJznrn1rM8OeNbjwnrQXSLlbko+3zZlwrdePcH3r5WlkMcrzD2lbmgpNcrum9ddtH1PoZ5nLG4Xkp2k1urNLTT0Pq39iu58PeKtci8Mf"
#         "EWzW1a7Oy3vkO1XY5wpOcBu4J4OPev0h8b+D/wC1/wBmXw3r010txcaY81jPIBydpOCefQZ/GvzV/Z91jwn8S7lYoStnq0SfvIy21wM5yMYyoPIxyPcV+k3w"
#         "Y1PW/HH7IGsaPrUZGp6PdZuRnO8gDEg56MuD+dftEuaGCw1eE7xjOKv5O8dfvPgm19YqQkrNp6fc9PuPnm5sFFzINg4c9veiprpLr7TJ/wBdD/OivpbI8rnR"
#         "8e/t5at5rmGJs5bnJrkP2QJLiG6aUEgbhTf2p/EV94h1MxRWTsC+M4rrv2UfCl7aaQ15c2u0NzzX8zTTxHEPNHoj0cA44PhCMJbs+0fhT4oS08PBZJgPl5ya"
#         "wPiL4lS/1FVilyd4xg+9c14U1HWtR1Gx8GeGdLkvdV1W9is9KsYjzPcSNtRPYZOSewBPavufXv2D/wBl/wAD+DdL8NeMPD2p6x4jtrZW1vxFaeIprcz3XVxH"
#         "H80axqflUbc4HJNe9iMbTwbjGabb7fnueNluVYrNXP2Vko9Xtftonqfh3+01oceo+OtdktUCD+1pwfm6/MeeteTWfhmKOMjdyPev1V/aD/4Ip+D/AIqajf65"
#         "8B/2kNV0bULq4eY6V400xbm2Z2JO0XFqFdB9Y2r4t/aN/wCCbv7aP7I9jL4m+LfwokvfDUTYbxf4XnGoacg7GV4xvt8/9NUSvwniTAY2GJnVUHytt3+Z/SfD"
#         "+IwywtOlKS5kkvuVjwrRdExefLKQrcFT0H0r0TwtpEdlFuLgk9hXLWF7pqRLMJFIIBDK3H4e1dJomrpNsWE9D61+f4uVSasj9AwFOlCVzqNxMPlbePrXOa/Y"
#         "KXLSW+BnqBXV6DaSahcKGGcnHFeiaN8FovEdmPMtCdw5wP5V4M8RChL3j6elhKmJj7p59+zl+1Z8Wf2WPFsOt/D++SeyDET6VdE+UynrsYHdGT7cHuDXunxe"
#         "/bu+JH7VV3psXifTbTSNG0omS10y1kaQvKRgyyOcZOOBgAV5L8SPhHbeHwlna2oUqaztC0i50+IsV2AL0J/Ws50cJiZe2Ufe7/1+Z0QrY/Br2Mpe6uhf+KPi"
#         "pNSmhsEheSJBl1jl2tnt+VRaAmp63B5QjKxeThmjkDPsx6npn/HNcvKbe+8S731xInhyxV84Ze+DnH1ruvCWr6LLIZVukeeK1ZVhjyoI4xtPYE+vXtXpey9j"
#         "RUYo8dVniMTKcmbXhP7fpF7b6fNAZFiiX/Sc/KATwM55r2XwfNfiWF48pgjp3+leV/8ACQ6LZ2DasIVEqwjCl/lDEAbuvKr6etd98LPHlvrVtaw3sqRy7QVO"
#         "QCy8fNjORnt7V42MpSqLmsfRZbXhTly8x7f8SvCPxB+I/wCzH4w8H/CbTHvvEl3pcTWlpC+GmEc0cjxqc9SqkAdzxXk3hH9vX/gpp8cL+P4F/B7xFH4f0nRI"
#         "4/8AhL4fEzNG1pPuUHzIS/mNwuFAX6nFe6fDj4++F/gf4K1vxrrEieXBaZMjMMYA4C57k4r5M+CXiz44fGn9si+/avvdOlttA1XTLrTbieT92t4m390kY4Mo"
#         "QqGL4IXjmvqeBskwOaZtRpYym5U723t8XTzXVnyviDxBmWT5NWq5fV5allLVXty638nrZHz/AP8ABYDx14r8UftI6JoviLWpr59I8OxQxPK+cbpWZsemTzXK"
#         "2vhTxH4h+Fen/aPEenQwWRZbe1kmVZWYjJJ79u9T/wDBTCa41H9rWUyqSY9Ptgc/Un+tc1cW2nWzolrO8iNCpYugBV+Mj6V+/wDDOFw2CzPG0ow/dq0FFPls"
#         "lt3vsfgGOxeKzDLsLXqzvUlecpNXbb3/ADOp/Z91i88PaqLTzSouJhuw3XkV+7H/AASd8FtqXhNvFNwuRaaazqT2O2vwG8HauNO8VWSgnm4XGD7iv6Cv+Cce"
#         "oahoH7F+r+I4Zfs5l0wxrcNxtyuMiv1KjiZy4Oq4ak9eaMP/AAJnxuY0lHOqdWa0acvuR8hf8FHdDk8ReIb6w8OQi6vppnM1433Y8noD2r86PEngnRdC1mW0"
#         "8T6w1xOH+ZIegr9Cf2mz4q8V3kuj+Gt6Wpci4vHOC/TPNeL/AAO/Zj+H/in4/eH/AA/rFu2pyz3gkukxlcKMnNfo2Oyj6zgqUZJPkW72SS107nzODxnsKsmm"
#         "1zPpu36nqn/BPT4TfCbTPjX8K/D1paXiahJKmpSxyIQp7jNft5p+r2MeqRmNcBfSvzl/Yh8J23jL9r83zeFIbOy0K8ey0+cRgMURcHHtX6MR6RZQasVSQHAN"
#         "flXihWw8sww+HWihS26Lmf8AlY+m4d9q8PUq31c935H5C/8ABX/TfE3jfR/HNj4E0aNZtK8QfbppvLBaRBkMBn65r8ttAb4grrkKzQqc4ZVljG1h/jX7oftA"
#         "+Gxr3xF8T+HxpvnQXzSmdsdVOQR+Oa/I79of9mj4sfAr4yvo9rYXFzo167T6TNt3IYy2Sn1FfZSwn1vB4SdJyvCMU1F9LLVr1ueXg8Qqc61Oajq27tfhc94/"
#         "YX8TLL4hgtPEdmLC4JCJJyFk9jX6c+ITcy/sUSWVwcvpd0yR5P8AASSP0Nfm/wDsUWthqt/b6J8QNP8AsytgRXQBwp9/Sv028P6TZ/8ADHXirQNSuPObTkDQ"
#         "zE58yPGVOe/FdHFMo4f6m3e8alN/e7frqc+Ci6rq225Zf5n4m/t1a1K2uX1ujHmFxn14r5q+EsOo6XY6lf2HjDS9PIW2jk0/U7VZzflpPk2oyMMIfmLErtHe"
#         "vbv29vFVmPG95Z20w5YpgH3rxP4ZS/YIptTvfhxf63HLLGtvLb3E0SBUb97H8ikPuBA7FTzXyHFlWlV4jim/gT76X9Nf61PpchpzWSNtfE121s1/Np/WmpyP"
#         "xb0ya3vNbNzqMN3KLhzLc2xBjlbcMsuONvpiuHsrbZ4UnmJ63DD/AMcrv/ixpmraXZ341TQrvTSzDZa3iMrxqzkqvzAE8dyOa4+3EH/CCSFmHN0/Xr92vxLi"
#         "ylTWa6K3uN/e33P0XKJv6itb+8l+C7aG/wDAHxDZ+GdRk1a40+0uwkwH2e9nkjjcbDkExkN+ANampXlteX8l3DaxQLLKXWCLOyMEkhV3EnA6DJzWj+y38T9M"
#         "+ENpf+JW+H3hbxHPLepHDb+KbSSaKECNssqoy5JzjnIx2rnL6czXbXMaJH5krP5cQwq5YnCjsBnAHYAV9FlVR4fIMNFtPRu3a8n1POxcPa5lVlZrZXvvp26W"
#         "O++AeqB/iBZ2BfrOAADx1r9ktUcfCz/gnJpGrXUTMNR1hpIrdD81xIifIo/4ERX4nfs6C+vfjxpNhCD+9v0XjvyK/b/9qGbSfBH7N/gKHxSxWz07SZJoIP78"
#         "74AwM9f5V+qcCYz67l9FNW/fP5qEW/zsfE8TUFRxkv8AAn97SPzD+K3hzxNqusXXiXx1fCOeZi7oX+WBeflz/CPYcmvI9S8Q+DLHWfJ03T2vBFndKw2pI3P6"
#         "fzr2/wCNVlrfxI1mW4eIw2isWis0fCgc8u3dq8vvrbw14QnEmmabBfXiv8zMMxoeemT8x9K9jOcJiFiXOLSjfd6t+iOXLatN0+V3b7LRfM95/ZKEumfBrxh8"
#         "W/FXgp/sCzwxabLbRBW/dh2kwCeUAKg+ucGv0E/4I9eEfCHiG013x/ouSW0u3hgVz88SlmZ889S3cV8TfHL4m6t8M/gZ4M+A/h/TsX+r2NvcawSMEGc7ygUH"
#         "gnI/BcV+mH/BKXwT4d8K/DbUrqytvKaZYBKp7HDHA54/xzXo8QS+ocLVYJ+8lFN97yR52GSxGZQm1ZNtpX6JW/M+gtd8IC+8Ia3b3Cny5NOlBGfY18D/ALds"
#         "/h3wd8N20NtBt7y7ltgkETdjtOGPPI9q/SDVNS8zRdRtvs20G2kVAR94bTX53/tYeBNQ1lYfFdoXuWj1GFnjl5G1ZPuj2xwRXzXANadXFzjUdldWXdtaHoZz"
#         "GnCMXH+tT8tf2qfjhrsCaJ4HufCkC6ZBa5s7mG3xKsh+WSNsk5QEAhRivJ/DMeh65rItJoPJkYnKK2GH/ATx+A/Cv0R/ar+B/wAH/i/eX+gy6RJpckExa1nR"
#         "Pmt5Bk5AJ6Z6j06V8P8AxA+AnibwZ4vfR9VtklkX5ra8t2JSZAT845yMdx1B5rsz/KM0jj1iX+8pyatFpXjpqrr8H8joy7G4J4V0rck1e7T38/8AP7z1X4I/"
#         "BvVv+Egs9e8N3xzakSRXMZIIxnnk9B0I5x2r9V/2ONai8ZfCfXohDGLh9Ie31K3Vs7ZowSjjnoy5x9K/MT9n/wCJ8/w4mh0q6RtStJkVb+2nI3qem9GHRuOn"
#         "51+jf7E7LpvjOO48NXfmaZ4g0uQKpbgkAnGM9RyK+gxdCnHIZKmrWtL5qz/Q8qM5PGJyd+n3nll+bJb6ZcKMStx+NFTeKPB99b+JtRgGRsv5lxn0c0V9XB05"
#         "QT5jwZOSk9D5r8b/AAR0PUbJ7+5hAdFJyVry2x8d634OvpdD0W2DqrbUCDrX1b48m0A+GJXtpEJMZ/irw/4LfDTxD8TPjRYeBvh/oS6l4g1e7MGjWrD5TKc/"
#         "vHODtjQZd2IwFU1+I4jCQpyU01Hu/I8nKsTOvBUpRcuy8z7M/wCCPP7O/iiWwvP25/jJo9xHDCJtP+HFlNAwEjkFLrUuR90DMMR7nzGHY19JeLPFX/CQ620Y"
#         "B2lyCc1+ZvxI/Y1/4KqfA3xbev4M+Otzqc9rOw8/wn8Q7qJWIJ4SKYxrtHQDGPapfDX/AAUe/wCCmn7NMkUX7QvgkeKdLjYBm8deFgzFfRb+12Pn3Zm+leNP"
#         "Laleo6sKinfbpp07/ofrOCjh8Fho0ox5Ut/XqfqT4I8J6dHfpdSxbwepI5WvXdF+H8l1EX05FAkjKyI2CGQjlWB4ZSOoOQe9fFX7If8AwWz/AGFPioIfDnxo"
#         "0vUfhZrU2FW51BzqGjSsfS4jUSwjP/PRCB/er9DPh7rPh3xH4atfFPgnW7LWdKuos6frOj3qXVpdr6CWMlSfxz2IFfL5pHE4SfLVpuPrs/R7P5M+mwfsqqvC"
#         "Sfpv/mfnZ+3x/wAG9XwP/aKtrz4hfs2w6d8MPHrFpXs7eEr4f1mQ8kTQID9hkY/8toBsyfmi6tX5JfEv9m74w/sr/E+6+Dv7QXw/1Dw14isju+x3y5S5izxP"
#         "byrlLiFuokQkfQ8V/VvF4XfWNJimeEo+3PPUV5J+1f8AsI/Br9sv4ZS/DD42+FLS9SLdJo2pyRf6Rpc5H+sidcOgP8QUjI55Ir8+zTJsFmF5U5KE/wAPu/yP"
#         "sMszjEYCS51zx/H+vU/nB8GTWtlcJiIMHPXPSvoL4ZXkb2SvuXA6D+lav7XH/BMf4yfsXeK74tp1zr3hiybfNeqm+606In5ZJguBPbH+G5jGB0kVGHPOfDaA"
#         "S2C3Fs4wQCpV8gj168j3r8pz/JsXl9b2eIjZ7p7pro09mj9e4czrCZhR9ph53WzWzT7NdGcZ+0jfppdx9qUgBjzg5rxnUfG8Vzpc8LAkGJshD8x+nvXqv7UF"
#         "hcy6W92obCHjJ/8Ar18yLrq2t0yyPzu5AbpRlWGhOin2Ms8xk6eIa2uXbXWv7VkSEtIm7BimkbLKP7pAP412OgeI72xgWK1vxJa20JaV9gDXEnGMEnO3J7dM"
#         "V51dzF7sajo18IXYHzY2Pyv7+xrPuPiALWCSOe3w7MMmTI2qMZwCfXrX0ssKqsdD46ONdGep7nN8Q7iy0yO0U2bTAqCzXG4KOMsf7wycAeua0fBPiWbQ/F0d"
#         "xJNhPLR7mV5P3k0jYG0jdwF9K+b5fiNCZI/sbgZbdJg7SeRxgHn+gqzD8c9Z025aHTmSa5Z/3P7wlY24+YnPzY/SuCpl0nFxj1PRpZzThJSl0Psr41T+IvjR"
#         "feHPgt4U1e1tNMDJe+JtQvZSLeJjgRxyBTlgOpUda+lfAX7Ofw5+C+jWHjCw/aFf4h6zrumqksy2y21rpUCYxbwwq7bAT1yASFHHWvz5+EmseKvGVn4a+EsG"
#         "ujTNW8Z+IorN9bmYvHBCSN0xAOWC9APWvv3wR8DPhb8FYZ/hNonjrxTq97pVtFPfag2nrcSXnm5Ik2I+FGAcAZwBya+h4NzXL8g4go/XMQqcIKT+G/M7Nauz"
#         "tq/LY8TjbLc04k4VxP8AZ+GdWpUcI35rcqum1a6vovlc/Nr/AIKFajFqP7YWuIGGIDbxjnpiMH+tczrfiSy1NLQW+kwWpggCOYf+Wh/vH3r7Ej/4JKa7+1t+"
#         "0/qXxK1/472eheHL6/jMoTRJnvoYwiqAYpGVFPGcliPavJv+ChP/AAT58Q/sG/E7TfC134+t/E/hzxBp/wBr8O+I4bX7OZQpCywTRbmEcsZIyAxBDAjuB+jZ"
#         "FxbluNzPE0sPUTdSTa03Sb8vwPhMVwhnGVZLhqmKpOKpwSeq0bSWtn30ueC+HdSSXx3pduOd93GAPxFf0MfDm8/4V3/wTn0PTAwt/wC0REbhzx8m0E1/P38H"
#         "/Ddprnxv8N6Z56uJdSiHykH+IV++P7Zp03wp+zF8P/hrZ34gW4tUluCGxhFjFfrfCcauLVOjV2liE/lCHM/zR+fcRqEJc0N40/8A0qVj5I+L/jDVviFqo8P+"
#         "FQINPibE1wON3vXrX7HHg74ceAIbr4hSSRPcWdpIBcyHJLbecelfMHxG+JukWckug+GbzEEZ2yTI33j6CtVf2g7Lwd8O5PC2kTmW5XTmPlLJ95m655r9zxlG"
#         "jiMG8PF8qf5dfvPz2m6kKinuz9Dv+Cblrba14ri8R2rbxd3M8+/PXcxNfdGieG47vVZXeQ5Cnv14r4m/4I/y2+reCNGvb3TWt5vsW542PQkda+57XVWs725Z"
#         "LcLGFJDA9eK/mnxHxFSXEtWEOiS/E/ReG6NNZdGU+5806/8ADzRT461S9mVTvlZTu9zXy3+3n+zrqGt+Bl1nwq0YvtHkee1DICJFxkoc/pX0r4o8cWd54xuU"
#         "N2I3Fy+wM3DfN3rlfih4k0rU9Hms9QdcomChYcj1/wA9q+vyPEZjg8VRqO70V15bHhYyGGq05xifn5+zD410XxSW07xLpgs7nzTEzY43A4wfSvvn4EWl7qn7"
#         "OHjXwTqFyXls7F2hYnloipK/lXw7rPh/wf4R+JepafDcx263DtPb/NgMCc8c9RX0/wDsMfF6fxj4S8UeFL2UG7tNJmhWUH/j4gKnY3uR0r7riyhKtlvtqW0Z"
#         "Ql6Wkv8AhmeVl03Ctyz6pr8D8Ov20dTF18c9Q0oS7hDdMCM9wTXn+neOfG+gaWmi6P401a0s45GeO0ttQkjiVm+8wVSBk9zV/wDaS1O7uv2m/FMV0x3Q65PH"
#         "tPYBjXOnDdTX4rm+OniM9xk4OzVSUfknb9D9MwGFjRyvDwlZrki/vRl/EzxBrGt6VNd6xqt1dzSSp5k11O0jtj1ZiTXLyGQeDohuODcuTz34FdB4+iRdDyB1"
#         "nUcVh3ZC+CbVcdZ3I9+RX5dxF7SWZyc3ryfqfX5aoxwkVFfaOw+EN5Y6T4WkvLiGZmlvHjZra78qQKUxgZBGD3JGfSp7iztDcu9nbskJcmKNn3FF7AnvWf4O"
#         "toovhpHqiXUfmjWHhMHm/PtMe7ft7rkYz61Mt9cFhmvscDVpRynDU5LaC/FXPGrwk8ZVmn1f4Hpf7EWjtrX7WXh7TfKzu1BDjHuK/Wv/AIKQaxJeeJfC3gvW"
#         "7kW2jeHvC8MzHd/rJpWOQBnrgAD61+ZH/BKfQ38S/ts6IJIA3kzgj2Oa+1P+CsPxKn+IP7QN74F8PykQ+H7OGDUHV8BGEY688jnpX6r4cRccsozSvrWkvVuM"
#         "F+p8RxU1LHyjfaME/wAX/kfK3xY8av4m1uTRPD9m8FpvKRwoxLOeeWIP3vYfjXYfsq/BnwrffGHRYPiTYxTwQOb2WxlcYKxZYbxnnkDj0rzvUfEemeEkMOko"
#         "DechrmQbnzzwo7CtPwp8TLH4VxXnjnWNRuJ9burf7PHbJJ/qY5Dgljn72P0r7bnoQxDniHe2/aK/zPDcKsqPLR0vt3bPoXQvGdz8ev2zT4hg8NWT21g8rtHO"
#         "N6xRIPLi28kbu/tmv0//AGQWW28FahGsCwObtQ6p0YYODX5H/sTfFI6/8a7+HTNCKWy2yqjKfmfByWPNfsT+yxpIv/hlJqFpayGZ7kB4ycE4H1ry+LMRRnkf"
#         "NF3i5JJ+j/4A8DRnDHqNrNL9D1bRydUN0lxKW/dEdeq4Ir528T+G7HXLNNLniQJ9okIQnlhk89a+ltEsHiE9zLB5ccMD5BYEk88cf55r5c8batd6f4lkuxGw"
#         "KOWRVPQZNfEcMOc8TVVN2ty/qexmMVGnBy8zkfi7+zx4d8TWEXiq30tROV2XYQYJI43fWvjD9tX9l4P4Tm1XwqTFe2LfabSRBzvGSR16kceh4r9ArrxrLP4V"
#         "S+Zwsi3TYX+FgR0NeN/G+HSPFejXLwQeVKFOYweh56f4V+jZVWxNROhX1jqv6/Rni11CDU6ej3Pzc+AOs6F4wlkGtWyRahG+xpgwCu3Ix14evvP/AIJ5eJbu"
#         "z+I1v8OtamMe2RrjSJM8bsEPH16FeR9K/Nvxz4TvPAnx71rSorR47cXf2yFFbAIJyCvPTd0/Gvuz9kP4j2Wt6ZpvxAaVI9Y0O4ha7Mbf62Lft3jnpg4rog6m"
#         "Ky2thai95Xjfu9kxVLU8TCpDZ2f/AAD33xfoEo8WaoMD/kIz9v8Apo3vRXV6/pVzf69e38IDJPdySKfUFiR/OiuSli1GlFN9ETKheTZ8Ufs8fsl/tC/tYXT2"
#         "ngWEaf4ctpdmr+LtX3LY2QH3lXHNxKB/yyj7/eZBzX6Afs7fs/fAz9lrwa2mfBbQIbnU7iAw6x4y1BFbUdTI+9l/+WMWekMeFAxncea9j+Jl14f0X4dQeDfB"
#         "Oi2elaZZW3kWOm6bbrDBbRgYCoi4AFZfwB8CabrWgraXSbsOeGPvX4picxliKbq1dEtl/n3/ACPpMmyHD5bywh702tZf5dl+JxNhe61qGsnHh60kLP0WEGvV"
#         "dB+FN142sBp2q/DrS7iGZNssNzbqyOD2Ixgj869F8M/CrwrpT+dBZqzjq2Old5oFotquLW3wB0wK8DGZwmv3SsfW4bLuV++z5F8e/wDBBD9g342/aNY8b/Ce"
#         "DwtqM+W+3+CL17GQMf4io3Qt9NlfPfiT/gkF/wAFAf8AgnFrknxc/wCCVn7VOpeKLQNu1HwFr0MUUl6g/gaJv9EveOORFIP4TX6rwm6mkCMF/wCBdq0QrpCI"
#         "vOLH+7GMCvOpcRZpRbjOanB7wklKLXz1+5o9D+z8M0uWPK1s1oz4k/ZE/wCC0dq2s6b8Cv8Agpv+z3rf7P8A47vZVttN1rxBpNxa+G9bmJwFjuZgVtZGP8Du"
#         "yHtJ0FfdN/a6VLGJYJVZWUMrowIKkZBBHUEc5HBFcz488D+F/iT4PvfAXxJ8Iad4i0LUITFfaLrVil3bXCHqrRyAhuvXqO1fDHjz4kfFD/gip41srjV9K1/x"
#         "d+yRr94ltA3mPfan8J7yQ4EKuxL3GlOTlEclouVU8AHhlhsNmNZvCR9nUf2L3jL/AAt6p9ou9+jvZPuhUnShy1Hdd9n8/wDM+wvjb8MPCvxL8PDSNSKQXlsX"
#         "bSdUEYZrSRhgqR/HE3R0PBBz1r8ov2uf2FbjwJrmq+Lfgj4RXTdVspGk8S+AbXiOXOW+2ab2KuMsYBw3JTBBWv2E8J3fhb4veCtN+IHw98R2WsaHrNml3pOq"
#         "6dOJILqFhkOjDt2IPIIIIBFedftE/st3PxQ8PLeaOyQeItLUvpFwTt80dTbuf7rfwn+FsEVrh1k+ZYZ5bmf8Nvf7VOXddlf4l8+6fNKrmuV4pY/LnapHddJr"
#         "s1+TP5zPjnrv/CSeFpmtzjkg5BBUjgjB5BByCDyOhr5P1LwzeS30jxuc7jyDX6uf8FNf2S2ufDusfHHwBobWus6c7/8ACbaCkW1plU4e6VB0mQ/6wD76/N15"
#         "r4U/Zx+BLfHL4jf2XcTyQ6HYbbjXdQiPKwk/LEh/56SdF9AS3QV8TPgzM8nzxZbBc/tHeEltKPfyt9rt6WPsa/GmV5tkjzKo+T2a9+L3i+3nf7Pf1PMfCP7P"
#         "vx48W+F5fGngr4Va3rOlQzGJ77T7LepcdQgzmTHfYCB3ri/HHhXxS0cukav4Q1ezv7dSwhuNNnSRMc4KsoIHrX63wX2jaLptroWgaXBZ2NjAsFlZWy7Y4I16"
#         "Ko/r1JyTyasy/tF+Evgh8I/HfivWoojr0+jSWuh/bIGkSQSIVEUZUcOZCu7dgbQcGvsuJeEIZBkrxdJyqTja6S01aTfkl8z8/wCFeMZ8S8QRwFZRpwnflbeu"
#         "iulrvJ9Nj8MbhdSinLTu6yKeQSeKXTbua0vkumZiqnJAOK+q/HHwb1nxHo8fj7WPCtve2tw5DXghVgzA4bJX7pyDwa47Uf2c/h14th2WOpz+HL88BmBmtmP+"
#         "0pO5PqDj2r85ljqUF76a/H/gn6g8ixLf7qSfro3+n4mJ+zV8QvEmufHDw7dzylYNHnV4FB/1YyOnPUn86+yfBv7TPibVP2qvFGt396VRry3sokWThUiQAY59"
#         "Sc18hD9lX9o74YRjWfCXhSXXbSVg66r4cJuVPorKuHT15Fey/svfAX4padeWl54/tJ7S+urhrqeG5/1q5xt356MeuPevmc3WErt1lNPTlXfufW8PPH4WMcLO"
#         "nJO/M7rTtvsfq/8AATQrXxC6eLLG8QNeRL5qbuGOOvX/ADxWt8QPCGir4i0lvHXhTTdct9C1EX2kjVLJLgQEja+0OCAdp/SuH/Zz0fW9F8L200GpMUjADRK3"
#         "sOnP+TXqvijUY9d0yNyAWWMg88FgPr3rzsLLkppxdmj6mq+abUkmn0Z8Yfty/sb6T4r/AG4vA3x3+B/gLTtPtQsH/CaW2mxJbxySCVRHdJEoC5Kth9oH3QTX"
#         "r3/BXrxhcWun+GvBmjan5Vxa6GhdA2CVIHA+tdb4z8RJa3NjrUQxIluoG45+aNuAee/Fc9r3wzT9q79qOP4reI4jJoun6dBbWNo/Ks4UbmI7jJI/Cv6v8B+I"
#         "oYunVwmJlrQUppt6tTUY/wDktvxR/MvjJw9HB4injqEbKraLXRSjeX/k2/yZ8RfBz9nP9of9oGN7nwd4TntbCFsfa7pCA7eq5617d4I/4J26z8OtNn8SfFbX"
#         "Zr++nQbbO0QkAdcV+m/w5+E+meGvDUOm6Lp0MKlQAkUYGB+FdBcfDLwxp9uZ9V05ZJCOSy5r9gq8Y0KWIso3Send/oj8eWXzqQ3tf+vU8m/4JTy+K47m60uX"
#         "Rnt7awtdsAlGGxwBxX2XZS6opvZ5p9xMbfJ6cV5n+zBpvh/S/GWpf2Ta+T/ovzjbjPNex2CadBaXssoyWicls9sdq/KOMcxjjs9q1lT5bqOh9Xk2E9ngYx5+"
#         "rPzY+KnxI8T3Hxkbwx4d0C+vrlbxmdbOMnaN3UnoPxrq/iT8MPid4p8J/wBtaVaC0uFhy63VyF3cDjrXofjb4d6trdpqlj4CVtKlvHf/AE+IDzSSeueuK4n4"
#         "L/BH4teENK1Lw18RPFdxqsc04e2nmclgO45Nfq1PNMNLCwq0pQhKnZcru5ST3fRL01Pkp4acajg02pdVokfmr+17YftC+BfGmma7rHg68SziusNe2ymVNueQ"
#         "Svb617p/wTG/aO8PeIvjPL4UhuP3smgzxTITjcQMjj8SMV9eePvgfayWzG5txIpXO11yPrg18baD+z23wk/bo0j4x+E7SOxsLiOe21u0hXahZkO2QAcDPevo"
#         "KeNp5xg6sIO/MnddtOhyKl9XnFT0a2ff1PzE/bk8Pr4V/bf8e6NGmFXXppE+jcj+dcApYn7te9f8FQ9EtLb9vLxTfWqjZdRQz5HclOa8LMe1uAPwr8LzLDzp"
#         "Z3i0+tST+93P1HAVVUyzDvryRX3KxzvxBdxo8anobgfyrH1LI8H2Mfq7H8zWv8SZR/ZcCAdbg/8AoNY+sceF7Ec8n+hr82z9r+06vlBfofVZf/utP/EzoPB9"
#         "tu8O25wOSx/Wtb7PCoziszwsxTw/ar/0zJ/U1oEO/Wvr8v5Y4Gkra8sfyR4+JbeInr1f5n1J/wAEYooz+2B/aTAFLQqxJHTGT/Su/wD26/i7b2HxH8R/Em2i"
#         "LPrHiWeOXDH51U7F78/drj/+COjWegfEbxf43v8AATTrOSQN/uxMa+jf2Iv2a9I+NHhWb4k/FOEajf3epS3enWNygaO1jkcsCAerHPU1+1cG0akOFKUoPklK"
#         "MrStdK9ST/yPz3PZQnnlRzV4xcbrv7i0PlP4Ifs+/GP4qzP4s0rwvL5UjFrSbU2aNSTnBA5ZvbAr1XRf+Cb3xPvr6+uviJ4ohQMqzz21sjbm2klQC33R+vtX"
#         "6ReB/gz4e8EWyS29jG12y/uflGIx64rSh+G8DfaLq5QyO5JZm/iJzzXtUnltGChP37dX1b307etzz6lbEym5R92/bol5/wCR+e37MngvxJ8JvjULHSfh8LW1"
#         "ubaUw3V3cFpLkofbgV+t/wCyV40a8+BkuoXdr5VzPeyRqitnkYHHPNfLnjP4fTxavZ3Wm6Jvazn3qyLzjBBGewxX1B+z3pF3e/B6xvL9xaKJZSlvAANmGIBJ"
#         "7tmuLjB4Wrk1NKyXOvlu7WQZbOo8Y2t7f0z1XQdVuI7W8t2U5S1YPz7Gvij4rfES8t/iNeym/WLy5NiIzDaVBIxyea+ytK0q+jjvUbUZC32dmlVsZPDYOa+F"
#         "PjN8E7/xZ4gvfEvinxLHpOlR3btEy5knuCCeI4wenbJrweCY4SOMryqNbRS+fZdTtzd1XTh8ztNI1WHxZYiwjukimnBaFC42u4zx1615T8RdfSP7RZJchZEL"
#         "LIpODkE8fX0rl7n9qPwD8MJbyy8MeHL+7vrK2cW15rvOHGcER5AH1pPhJ+0va/tE6jb6Xq/hjR5p2ONQSe2UMOvzKRX6DRoVsPVlJR93fXc8hyhOK11PiH9q"
#         "DxnLpPxtt4NamDwSWDxZTgsm8kDOfvDtXXfD743Wfww1nR7rSJAdNvgsF64k4KOSMgZ7HBHpjFep/tofs1fB/wCIXjqKBvCE+lzwRMn9o6ZO2zJJOSpzjHWv"
#         "ljx98HvH/wAGH/4RbxMGvtJuyTo2sxZ2hxyEfn5W9vyrz51MfhcXOso3pyaa8ttJLz7nXCOHr0YxvaS389d16dj9fNF+Iom0e0mBzvtozn1yo96K+cfhx8X4"
#         "W+Hmgm5u/wB4dFtfMy4zu8lc9/Wim8BGTvynn/W5J2P1K8WfDi6v8wRNuVQeRS/DzwXq/h9TmTyoy3Cj0rMuPjc0pNvDHnJ4NbPhfxpNqEim4XA7V/O81iYU"
#         "nGVrH6fR9g5JxPVPDUTOiQA9fvEmuvS8tLK2EcQVTjrXA6H4ghjjBRgDitWDWrWRw9zdDr0zXzeIpOc9T3aM1FHWWd/ED8uST1Iq+lxNIALaHYP7zcmucs/G"
#         "Ph2wj5IY/WpR8Rkl+SwtR7EmuGVGo3pE64zh1Z09usqEPLKzEdQGxU+v+H/B3jzwrqHgnxv4QsdX0jVbR7bUtM1JFlguoXGGjdGGGBrlU8R6pc/MZQgP92rl"
#         "neySEGa5J555rCeHle7dn5GsKsVscd8Ev2NPhd+yNay2P7HttL4R0qe5a5vPAd1rE91ot1I33pIo5GdrGU/34dqnjej4FetXZudVs1kktTbzGMGSBmDbT3GV"
#         "4b6jr7Vjw3EWAd/I6ODyv41pWGptcMbWRwZQMrxjePUc/mKwrOtUqe0nLml3er+b6+r187G0XHl5VofHn/BSX9mzU30d/wBobwbArtbIIfGdkkeRNbkbVvCv"
#         "8W3OyT1U57V+U3hv4ceDfhPcav4I8EaZHZW66vLeTRo2S5mO5TnPKgZVR0UcCv6EfEugW3iDTp9PuoFeK4iaOaJ+UlRgQykd1IJBr8YP+ChX7AH7Qv7Lfxpv"
#         "vif4H8D6lr/wsvYHzrmmqbhtGUncsN3Gv7yNY2GBMAU2EbiuK/VeEc+wWKy/6njGlVpfwpPdxbV4J9+y6rTofl/GWR4qnUeJwifs5/xEtrxu1Jr7/R69TxmS"
#         "5ePJAzgdaxfEE9jrGn3Gi61YQ3VpcxmO4t50DI6n1H+cVzOp/GCxspDCP3mRlWVgQQe4I6isOf4kXmo3BW1sGOTX1FR0q1Nwlqnuj89pSlQqKcXZrVPt5o8U"
#         "+L/ww+JXhPx5MPhFqEtjpVtBEttBbztIvlnkiYMdpy2c5zkACsJ9M03xs9xZaJqFkNcsLYSappdrOGU8DdJFg8r6qM7Pp09f+L/gnxT8TtGtNN02/kigSVpL"
#         "qxYMsc0hwFdiOW2jI2n6ivFPiH8EtS+CEFl8StPe8OqwXX/EtNuAiblUFzJzyhXjbxuBOa/nzPshdDFVowoyjCMnaT2tfS3lqj+q+GuIVj8uw9SWIhOpKKvB"
#         "O8rpa389G9rHWfAf47eLPhLrbaVJI/kO2GR26V7/AKT8V9E8X3y6sLZIp2Ub2QgE9K8ObwzovxU8C6f8U/CFsqLexbp4E6wTKcSRn3Vv0IPek8IapqWjTfZr"
#         "lSjKcFvUV+X5plkaVRytqfq2WZlN0lG910Ptb4b/ABgl03T0sUvCI2A3FX6Dj3/H61674H+ICa5aG3LBivIcNnP0/n+dfDugfESx0hrdprgIgI3KHyO1fRPw"
#         "c8TWd8IdR0O78xGA8yLfnHTkc815EU4NI9lyjVTZ2fji9mUSwLCSFcsrA9K9Z/Ye0u38S6HdPcMA1hqTxN9CFdf/AEI/lXlXxCaT7TDHJ+7juVDKTxmvQf2N"
#         "tWHhjXvEOnxXB8ue3tbkIT0YF0b9NtfqXhXi6uH4pjTpuzqQnD8Ob84n5j4p4SNfhSdSS/hyhL8eV/hJn2h4ZtrO2CfOCFFT6+9jIrTTAEDoD0rgNN8e+RZi"
#         "Qzcn1NTXPjYXCL58vyg8jNf0G8uxPteZn81vEUeWyPQfgsI7jX75o4AuIR84GO9dhcJdpod+z3QYmJwig9OK4L4E+LLPVLy/jtmA2qFNdgbizHh+/ktrvdtV"
#         "vMJPevAzKnUjmElJW+E9LBuLwyt5nnvh62a3YGUnIPQ1q63FbSWvmiEdOCBXOW3iGO3v9rSghj61JqPiiN7RoWl+6fXpXuToVp1lI87mhGDRR10WdyhguFXB"
#         "Xg18zftJadpnh+2v9Zt0TzUjJjYevrXsXjjxtHZ7mScZUE5Br56+P3iMeIPDN0YHyXRh174r9A4WwVeGJjL7LPBzCrCSt1PyB/4KC602vftP3usbgTJpUAY+"
#         "4GK8WeQ55avS/wBsVblPj3ewzEs62cefzNecRwMRytfA8QpviDFJf8/JH3WU2jlNC/8AKjlPiQf9DtlH/PVj+lZuugjw3p6k+v6CtX4noI4bRDjkucVleJDs"
#         "0XTkHI2sf5V+R58v+FHEX7R/Q+1y93w1K3d/qdP4atx/YVmcf8sB/WtHaEOMCoPD4T/hHrFv+nZf61LMQTgkjmvvMLCMMHSt/LH8keBVk5V5er/M+kv2A9Rf"
#         "w/4P8STFyraxLPbx4ONwCYP86/TP9ku2ttD8FWBSJI0S2QADjgLjFfmZ+y7pU1v8NtBuYMr5l/LLIf72ZNv8hX6QfBXWGs/DWn2Kg4AGR9K/eeHsO4cL4ej/"
#         "AHI/jr+p+cZpLnzWrP8AvP8ADT9D6T8PW51O5a+lJ+b7q+grsrTwpaPYtPdzCKPGWY9/p715v4J8TQxbI5JRzyOa6zVvHEdyEsYZRtQcqDxXz2NoYl1+WGi/"
#         "Q0pypqF2UvFNu9vA7aXCkMKA8kAs/uTXqnwxvtOu/g6s04W3Hltu2nCqQx569SR/OvFfF+tzSwG3ibjbzhuteleDWtovhXo9i06TLcxF5o1foSzZB59uBXFm"
#         "2HcsBTUt+dfkzbCzUa0mux33hzW7KDS7+/mvll32hxJv6gKefrX57ftU+INW8S6vNbeEmnnaKZsGInjk9OeK+3tI0+xubHVdPWfbstnHlh+oIboM9M1886V4"
#         "G0uTUGMyomXJ3ED36128JfV8Dia9Z6v3bfczPMnVrQhG3c8I+EH7P2rfHCGXQvibozJP5Ra1vMYlAHZj3611/g79g7R/hDr48U+G7ySORSS2ScMOeDX0P8Pd"
#         "KsdBvZNSiRdqRlVYd/ervizX7KbTjFkAsDnmvcxGe42eNcaSXK7HHHCU40rt6nzj8SfhtBqXnam4DOoy4r55+PNl4bv/AA1ceEtZsfMtZVxIR96FhnEinswP"
#         "NfVnjrxNZ6dMxZlMbkpJ7g8V8j/tJzmC+uzE42hTgevXFfR4OTqYd866HFK8ZaHl+l+Ide0bTLbSINYgkS0gSFHz94KoUHr7UV5fcXur/aJMT8bzjk+tFcH1"
#         "umtBewi2fu5o2veEGuFjudBvIZMElra5WdR+DBT+tdVpXi3wTlBYeKrZHLbRFeBrdx/32NuP+BV47dXZ08ExTHcR8xJ7elYmseOLlZPswkDAdQwyK/Ap4Pn2"
#         "bP0ajXjFbH043iXU7G3+0pGzwj/lvEQ6f99KSKrj4gXEp/15x6g1806H47v9KuGvbLUbizf+/ZTtGSffHBroLb49a9IzpqEtjqK7Mbrq28uXv/y1iwSfqDXL"
#         "LATT2TOuOKg+tj6I07x7YRANc3G5vRm4rbsfirpyELEyfga+YE+K+javL5cN1dWUoGXWVfOjH/A0AIH1U1o6Z4u1VJTNbyi5hU/8fFs+9PzHT8QK554CEtza"
#         "OKknofVmm+O3vlHktn2BrdsNXu5sE3GPq1fMWh/Fa6s3RHnIzjqa7nSfjJFAyfab0KvGSW6V51bLpr4UdlPFp7s9/spriRQWuRj61taaBOoSSQhA2ROz4Ebd"
#         "m3dq8etPi3prw2jaXN55nm8uJfLZhdEEbwu3kIoOfMPB6CpfiD8ZfFvw71aXTdZ8NGaznCmwvYJz5Usec7XQ8E9jXkywdaUuVbnoRrwUea57jL438PadHbxa"
#         "tOI2lZ40ckbHdPvBWzjPfFSr4r8LTO0JvY4S6FQ0gDxup7HsQehBrx/TvjB8AvifZrB4t8M/Y7kkMXhkKYfGNwx0puq/CTT9UhNx8MPiJPGTykF429T7ZHNc"
#         "yy6iny1eaD81dfermv1mVrwtJfieF/ty/wDBHz9mj49RXPxA+EOgaV8P/HM7NKJLSPboetSHnEyJxbux6SqAQT8wYcV+U/xk+GHjr9nX4h3vwr+LPw+uNA1z"
#         "T8NJZ3UfEkZOFmhkHyzRN2kQkdjg8V+00moftAfCuQxeIdA+26W5xK0QMsDj1OPu1zP7TH7OPwd/b3+E0fw98YwrpuoWoZ/DXiJVD3OgXRHBVur2zH5ZIjwQ"
#         "cjBFfW5bmOLy2mo1J+0pd73a/X5a+T6P4zOuHcHmbdWjH2dXtspevRPz+/ufipJ4rz8sSbfbNc78Y9R1bx/8M7XwPa6VbsLLV5NQNymRcyu0JiCbs42KCWxj"
#         "Oa7n4z/Afx5+zz8UtZ+D/wAV9M+wa5oV2YbyFSTHIDyk0TH70Ui4ZG7g46g1hW0OmxcvKB6kmvoM0y6hnuWuhUk+SVndP0aaPjskznFcMZtHF0Yrnptq0lpt"
#         "ZprT/gHkn7LfgX4ieAdB8Q6zrOntb+ELjV4bfbcnDW90y4WcKT8qMfkb6qe1dD8Rfh/qVmTfWtuwU8gqM5+lfd/wc/YT0z4zfsF+JV13Vzo2v+LL1L7wjfyg"
#         "lLX7OR5Typ/FHIwZSOu3kV8O+OviZ48/Zs8Rn4T/ALTPgWTQ7uNtkE0gMtleJxiW3nHVT1Hp3Ar8f4k4fhgarUIuVNWXNvr1uf0dwlxI8zy+M67jCpJtqO2j"
#         "2tc8c8UXviOyQRu7gK3y5Ney/sa/GLWtO8QRaJqN18jMAAzfTiuL8YX3gzx0U1XwdqttdQk/OkMwZozxwR1/HFcf8PNY1LRfivaabpkU0s5uF8q1tYnllcZ/"
#         "hjQFm/AGvzvMMrlTp80db7H3OBzO2JSk/U/T7x94c1DU/BNrrFmfk4eIiTJU8cdan8D+P/D3wbt/+E/8ZTXcdhc2gtJJLOye4ZJS4ZcqnOOG57Grfw/0X4pa"
#         "18Go5r74WeK4oo4FPmT+F71QOBzzFn9PWvKvjVeeIPEP7NPxC0Dw3fz2Ws6d4Yu73TnhYpLBc2yG4QEHBXIRlIIH3q6+Ecyp5FxJhMXiIvkjOPN35XpK1+tm"
#         "7G/FWAlnnDuLwtJpylCVvVar8Uj2GX/goH8ArKIy3ni3UYoYhukd9AugqDjknZwKv23/AAU3/Yne3WC9+P8ApluxX7k9rcIR+aV+D8v7WP7QF7byLdeLZZ1u"
#         "ExKrk4kU9mx1rCuPi743v5RLqGnQykHg5PFf1XifEThCt/BhUTXdf5Jn8p0uDs4hK9WcbeT/AM0j+i/4Kf8ABUb9gbwrc3zat+1B4eg84ZjZjP8A/G66Wb/g"
#         "rJ+wnL4bvbLS/wBqfwqZpEbar3Eq7j+KV/NpZ/EjxOP9Ii8PRkJ1O0sB9eKuL8YPEaMsjeF7FiOhK4/mK8urxHwxiazrS57u3pp/26dccgzKlDki1b1XX5n7"
#         "13X/AAUf/ZbmmR4P2jfC27Of+Qkf6rV6D/goL+zRqLMV/aF8KfOoB3awo5/Gv59Lnx7eXFw1xL4Wjyxy22YY/LFEPj2Jf9d4Yb/gMq/4V6MeOeH+azh+f/yB"
#         "g+FMba/O/wDyX/M/fPXf2qf2f9eiY2/x98Ivkcf8T+IfzNcC3xi+CetaZdQH40eFpPmYDOvQc/TLV+KA+Imm4w3hib8GWuh8HftIx+BLK8srP4d2d6t7jedR"
#         "s45Wjx3QsCV/CvoMB4j8P0Xyymorvq/wUDircIY9xvBOT7aL8eY9N/bUbS9R/aS1m70C8hvbUQQrFcWbiSNuOzLkGvMYI/LuFF1YT+Xn5tkJzivXPgh/wU4+"
#         "F3wf+Ht14K8VfsF+AfG15c35uF17xNA7XMCnH7pNuF2AA4yO9dpJ/wAFZP2NNTmvW1f/AIJZeCYhcabDbWv2PU3H2Zw2ZZgCuGZxxz93tXy+O4i4UxmYVa/1"
#         "pLnk38Ltrbvb+l6X9ahgM7w2GhS+qtqKSupR1t13Pjf4wsBqVrEkMsYEbkJKhBHze9YniR86dpwyf9S38xXqn7b/AO0T8Ev2jfH+k+JvgR+z3b/DjSbHREtL"
#         "nR7fUDcrPchyXuNxAI3DaMe1eZeKPJXS9MyvP2dufyr8hz6rQxOaYmph580Hy2e19F+p9xliqwwdBVYOMtbp2bW+9tDuILXRIPAfh+50nUbqW/ltnXU7SSyK"
#         "R2+D+7Kyf8tNwJz0xiq7TeT81wWUerKQK+qvBP8AwUE/4JYaX8P/AAt4d8df8EvbnV9Y0bw5bWWr6qnjueBdTukQq9w0cYAXcTn196n1j9uH/gj5q8m7SP8A"
#         "gmt4k0QiJEWSz+J90XBDMXYllKuWBVcEcAV9/h6+VypQhHEwVklrKK2SXWd/P+rHztRY1SlJ4eb1fbW7v0+41f2TtFF58IvDE4icoUZtwjJB/ft+dfbXw2vR"
#         "bQwARyAKvaJvf2r8p9N/aF/Z50mV0svhpqKWzWaxolp44v7d45QSTKMEqM/3cYHap9c/al0FvC9lpvw48WeLND1WC4Z7u/l8d3M0c0XzYQREAIRkfMDzj3r9"
#         "XwXHGU4PAU8O5Qk4RS92a1srdUvzPkq/D2Or4mdRRklJt6x2vr0k/wAj9ntA1+4+2Exq4A6ZQ+9WYvHEkd8/nTHg+vSvxK039r7496XJv039pfxNGR0K+JJP"
#         "6mt7Tv27P2prcg2n7UXiYH/a1sN/OtYcZZRXfwfjH/Mznw7jYr4l9z/yP2a1fx9GYNqTrlhgksOOvvXrXhDxZpOn/DPS7eIKJ3h3EK3JJLEk89K/C3Qf25f2"
#         "udWju/O/a81mzeCOM2q3LwSiZ2cKQd3IwDmum8K/8FEP2+DOLE/tqWtlHAgEL6lpVvJG3JGBtRu2TyOlZY3OsHi6MI06MrJ33hr0/mX4kU8qr0JScqkful+k"
#         "Wful4d1RJri/1O2m/eywbSu7OBg5xz6jFeCan4nvNOuLhnchVdsgHrgmvy9tv+CtX/BQ/wAMWlpqA/aV0u8+3Rv+6j8JWbPGAcfPmPjOeKyZf+CpH7YV1uN3"
#         "400G4Lkl/N8IWozn6LWOV5xgsLVm6kHrbt0Xr5l18rxFSK5ZJ2v3/VH6w+BPjBLdNdadcN91coPQZqDxH49a4LqZSFHTBr8oLP8A4Kh/tY6XcNdWt94TZ2GG"
#         "L+FYRx/wHFT/APD179qiQFb3SfBc4PXOhsn/AKC4r1ln+RQrOfLJfL/JmCyfMJRtdff/AMA++/il4uZrWRIpcnnHNeCfG++m1fSItTySWjw31FfNuof8FMfj"
#         "bqgZNT8BeEnDdTGlyn8pKi079sb4x/FCC58MeHvg3pF+1np8t9dJaajKrwwR/fk/eSYIGRx1ruXF2TOHJFu/+F/ojKWSY6K5pJW78yX4tmzPcWKTukl0m4OQ"
#         "2fXNFeV3Gv8AxKvZ3vR4HlXznL7RcxnGTnHL0V47z2lfSL/8Bl/kR/Zb/nj/AOBR/wAz9w9a8QlfMffXKXeuK0pZpB1POaqa7rhERAlHPvXLzaw0lxsL9Otf"
#         "B2SR7sZaI6S78SMqlIXP1zUVhr8pDtuPHU5rlb7VVhmWIN96n6ffv5M2DwFqG7Gl2d34Q1prie4ZJCD5ZGR1rZ+E3j3U/NvtKj1KOR7YloBOuGB54Drhlrz3"
#         "4S6yL7Wrqzd+fLOBmqXgbXU0n4uX2nSS7RKhxzWE4qd0zenNo98l8c2fiDTY9QDhbvJC28qBJJWGciOVfklPH3WCsfU16B4B1Dwvc6NCfFlpMYdUgRY7i2mH"
#         "yByVEYH3klDD5v7q9eteC/BG48R6xrupaNpEuJoLtrmxLgMpkTkAqTyPXuBV/wAc/EbWB8YLHxJBo1vp9lc26s4tJCUnuc4mk9Ac8dOlcdTD875Is7YVeWPM"
#         "x/xX+K3xY+AnxS/tvSfEUjpGojtjFkRCAfdjC9AAK+q/2Yv23vhv+0j4bXwH8TbS3h1EKAGkAGW9Qe1fP3xY8Nad8SfCyXzKryCPhu44r5ybTvEPw28RrqGk"
#         "XMkLxSZRlJFY18Hh8XTSmrSXVblwxNbD1Lx1i+h+qWrfAjRdKmF/ZgSWrnMcsZyMV0fgrw1baQytbXLDpjmvmb9jH9vu2uo4vAfxTkEkTgRrLKenbvX17BpO"
#         "lXFlH4h8NXq3NlMu5WjbO3NfL45YrDv2dXbo+j/4J7eH9lWXPT+467w7q0kduIZ1SRMYKsMg1j+MfhP4P8Rzf2z4dWLRtVXkSwLiKf8A2ZFHr6jmmaHqEKkI"
#         "zkVvpDBeR7El2n19K8B89CrzwbX9dV1PR0qw5Wrn5x/8FvP2apfiL+z5/wAND6fofl+MvhaEXXxCMvfeHpGw5OP9Z9nciVW7JvFfmt+yv8F9a/ab+NemfDfS"
#         "45U05JlufEmpIpMdjYqwMjsemW+6g6sxGO9f0L/F7wRp/iXwpdaZ4k0uO8tri0ltLvcmVuLSVSk0Eg7qVY/Q18N+Ev2aPhh+xHoV18DvhhpZhgjuPtE2pXMv"
#         "mXOpK+TDLLIeW2xkIo6DZ7193w9mKnhXQT13XkutvR6r1t0Phc94fhicwjiJaL7Xnbb71o/TzL+oeJPCc0dx4Y8NW4tbHSgllZWsfSGKNAqLj6D8814b8fPg"
#         "58PvjH4cm8G/E3wfYa5pUxJ+yX0IcKT/ABIfvIfdTVnxt4ql+GXjuXxLdSGXTr8r9pA6Iw/irbk8feCvE2lpfaNqUL8A7TIMj2r66lRhGFkuaLXXX7xObm9H"
#         "ZrsfEcf/AARx+E+i+NP+Es+B/jfX/D2oCTbb6dfOt5ZMrYDKwb5yu0kjnjFfpB/wTh/Zb+Ef7O1nJpXw58G2iak+19S8R3VokmoX8h6u8rAlRnoi4VRwK4f4"
#         "Ta9oGuePjYW7pI8GmzSuqc7fuqP/AEKvoT9nnxBpuk+KzDtKhwB0r5rM8qy/Dc1Shh4xlbov6t8j2cJjsbUiqdSs3G/c+tPBkV7Jp6CW8l6c/PXGftF/sN/s"
#         "9/tQeEtR0D4keDoob3UNNns08Q6Oq22oWyyxNGzJKo+bhj8rgqe4rtfDGq2r2MclvnBXvW6t/KY90VfmGNpOtNqSR9VhassPrCTT8j+Vb9uv/ghZ8Wf2A/iw"
#         "PAHj34hWV7oGq+bL4K8V2+mN5GrWyEbkkGf3N1GCvmRZPBDqSpwPAr79ijVIQTB8RNOb0BsXH8jX9Xv7bH7L3wz/AG0/gXq/wJ+LNjIttdkXGl6taoDc6RfI"
#         "D5N5AT/GuSCvR0ZkPBr+fX9sv9hL9pz9iHxzH4X+Mvh0vpt/Mw8PeLdM3PpusIOhjf8A5ZS4GWgfDDnG4DNfaZHQyjGYdQqwtVXm1zea1+9fM+Iz2tm+Brup"
#         "Rnem/JO3k9D5e8F/Cz4z/CzR9Q0Dwnr3hm4t9QkR5/tdqWbK9MEg4B7il+K/g744fFzw/a6HrWkeDbQWs4lE2mr5TuduMHA6V3v2fVAuGB+maikg1AHG017z"
#         "y/Dqi6MeZR7XPn45xjHUVR8rl3sfKfxB+HetfDW+j03xRc2qSSpuQwzb1I+uK5eaONvmjuoiPUua9j/ax8OT32safKynJtuuPevJbTw6VBtZV+b3r4LMqEqG"
#         "NnShH3Vtc+9yvErE4GFWb9572KUFrcXc3kWckbvj7qyVu2fwm+J+o2Kalp3hKeeCT7kkUikH9aq6DpENp4gWJzjKHv1r3n4N6jInhVrSaU4imPl5PQU8sy+G"
#         "MquNWTXp/wAEzzfM6uX0FUpRT23v19DxL/hUXxRPD+Bb73/d5/rUU/wk+JEalpfAt9j1FtmvpxtclgbEc5/BqU+Kb/G3z3H/AAKvd/1bwTWtSX3I+cXFmO/5"
#         "9R+9nypq/gPxvOLezi8CairK+PksXJb8hXWfFv4BfFP4Y6H4V1bxp4SmtI9UsJJrZfvsgDfdkC58tsc7T2r6Ah8WajC4eO8kBHQq1WJfFmqX+Ptl7JKc9JW3"
#         "fjzUrhnCqMv3ru7dFpYt8XYq8f3Ksr31fVf13PkRre5jyZrd1+sZFRNPbR8Sso/AV9eyanHKuyW0gb/egQ/0qjfaXoV+Ct1oGnv/AL9mh/pWE+HJL4Ki+a/4"
#         "JtT4sg/jov5S/wCAfKEV3bscRFG+gFTiEScm1Q/9sxX3d+yf8B/gr498UzW/jX4TaHqkWOI7mzGB+VfQGof8E/P2L9QJa5/Z40iPI/5dbiaL/wBBalHhjHSj"
#         "zKUfx/yZf+t2X81pQkvuf6o/Iuawtj9+0Qf9s6SOwsVOWt4fxSv1C8Tf8E4/2Kpty2/wsvrM9ja+ILgY/M1w+tf8E1/2T2YpY2nia1J7xa4Wx/30DWU+FsxW"
#         "qUX8/wDgGseMcq2bmvl/wT8/fs2mQxGV7WAhRk4XmvSNe/Ys/af0hPOuP2f9eMX2eCczWUaTRiOe3S5ibfG+AGhkRx7H2Ir6huP+CWPwCv0K6f8AEPxdaA9A"
#         "zW8oH5rVuf8A4J5eJtOhWHwp+2F4ytESNUjjmhYhVVdirhHHAX5QOw4pLh7MldSp3/wuP6mn+tOUtJxq2/xRl+h8GeJPC3iLwRrlx4Y8W6HqukalasouLC+D"
#         "wzRblDLuVuRlSCD3BBqtE16PuaxeJ9Livq349/8ABPDxvovhfxJ8afE37RA8RXem6a97dNqGlTG5vBEoUJ5jSHBCgAE9ABXy0lii8MZwfQQ5ryMTg8bgK3JV"
#         "TjfVa9Pk7Hs4PMcFmNJzoTUraPR7/NCwahrUPC+I9QH/AG0Bqyuua2BgeJrv8VU1Vtja3Mpt4bp9+CQGgIzim3ltNbjfIRgkAHBqY4vFRjeNSVv8Uv8AM2lS"
#         "pt2cVf0X+RYk17xCOniZiPR7YGi18T+L9PeSXT/FJhaWMxyNDFsLITkrkdjgcVf8F/C34k/EbWh4d8C+EptSvjA8620MqKxjTG5vmIHGR3ron/ZW/aWhH7z4"
#         "M6zx/cETfyetYYrM5e9CVT1TmZylgab5ZuC8nyr8DmT8QfiMx3N40uST1JYc/pRW+f2Yv2jAcH4NeI/wsB/8VRW39o53/wA/Kv8A4FU/zML5R3pf+SH7Qax4"
#         "gEjMVcn0yaztMvhPdbXYkn3rI1K7cqVDYOOtZuha81vriJNJgZ71+tSaPg4LY2PFeoyWl8gLHAPXNdBpE5n0OS5i53R9a4Lxjqhu3aeJiQrmuq+F2v2mp6DL"
#         "ZyyAOqnrWEpJM6Y7lf4P+IhY/FOOyuZMLNlcZqX4mrJ4Z+MS3MDlfMO4EHsa5LUbk+HfH1vqkT42XAJP416R8TdAh8X6/oGvw3KpHPERLMx+VMDOSfTt+NZX"
#         "V9TaKbR3lna3fhHwkmutpaTLqEQ/s+8W42yW94w+cYBzjZ6+tR2+pp4o8LDTL3H2nT5MxOTyQetcx4x8YyWkumaO1usVxHB9p1JFYlDLIPlwPQIBVPS/FD2l"
#         "958bcP8AeHrURUrXNpTUZWPefhZfx6hoX9n3UxYquCCawfip8PIJka5iTJwSOKwPh14uS21IR+aAsnvXqNzANX075mDccGsJJxnc2i1KNj52WxutHvPMtyUd"
#         "GyGHBFfRf7L37dXjT4RXkOjeIJnvtLYhZIpTnaPxrzDxn4La3uHuAOPYVz9np0RlVHwCD2qp0KOIp8tRXTFCrVozTg7M/VPwJ8Q/B3xe0SPxX8NtVikcruuN"
#         "P3jfGfYV0+la9cjCSMysvBVhjFfnH8FPFOt+B9Ri1Pw9rE1tIrA4jcjP+NfZfwh/af07xHBDYfEPT1lkwAL2Hhx9fWvlMwyt0Lun70fxX+f5+p7+Gxka1ubR"
#         "/h/wD2hNUkliMVwAyMMMDyCK+Xf+Cgvwt1Gxs9E+K/h4MbWB/wCzNT2n7iOd0Dn2Dbkz/tivqKxbw3rlmJ9B12KRXHEcp2tWL448HW/i3wlqvw/8S6az2OsW"
#         "MluzgbgrEZRwR0IbBB9q8zLMY8BjI1Utnqu62f8AwPM6cXh/rNBxfyZ+XfjbRhrEMtlqa+YjphlYV4V4k+DOpaRqb3XhnX5oIictAZDgD2r3LxrrbafqVzpd"
#         "3Nie0laC4HcSIxVs+nINed67q007kRSA/Q1+x0ZzaPgKyimerfsH+G7VfFuttcDzGt9BjDO3cvOn/wASa+kfCNvpui+LEuHkEcZbnJwM18u/sFeJb+91/wCI"
#         "U8OGjsJ9N08Opz+82TSuv4ZWvfYY9b8RasllbAlicsR/CPU18/j4zq4id3pt+B62XzX1aD6/8E+3vAM+i3uh2s1tcLuaIZGetdQiRom1sCvlHwJ8R77wVPa2"
#         "Vzfu8MJCk57V9HeGPEWneMdKjvtIvxIWQZUN0r81zTLqmGqczd4vqfXYXExqxst0XdZ8tSGCggjBNcH8U/hT8Mvjt8M9V+D/AMYfBtnr/h3VozFf6ZeJwT/D"
#         "JG3WKVeqyLhlIFdrci6ZXsLiMq+MofWs+10eaa48xwQsg5z6iuajaEbt2aLqpTdrXTP50f8AgoD+yncfsOftU6z8Bxrz6xpH2SDVfDOqTgCafTrjJiWYDjzU"
#         "KtGxHDFNw615LBLbTgZgH1xX2t/wcP6fa6R+35o88xP7/wCFulk/8BnuV/pXwydZtAAsQ57Yr9Qy2tOtgadSbu2kfkmbUKVDMKlKmrJNnm37UOnW73OmThF/"
#         "1bDp714tfaNGLn7UhAO3GK9g/acnvJbXTJ48gbmHFeN3l1PCm6bJr5POnB46enb8kfW5EprL4a9/zMOazlj8SwuG4JxXsnwwvdFXQWsDdqLtZSTCTgkV4q+p"
#         "GTW4GOceYBXoPh7w/Dqen3muWFw6X1jiSLB+8B1FeXltVwxLlBX3PRzaiquEUZu235notwxVzsAqE3BA29/5VV0LW4te0eDUFOC6/OPQ96kkY7uF/E19cpqU"
#         "FJPc+DcJQm4yWqHiZ8gH8xVqCcBhk8Vn5IbjP51atn3HlfpxVRkxStYvrIDwPzqQOhXhs/0qqrgd8/SnG5CrgA1d0jGzZ77+xBIq+KpmYjivq24vRtZQQOOt"
#         "fI/7FF1GmvTvu79TX1BNqsJRgD+NepQadGJwVI2qMyvEN2WZ1J+tcZqczm6xv5Jrd1zUN0zbD+dYNlCL7WIo5BwX55rVK7OWbsdF4d8P6je24eKBmz3xVvU/"
#         "DWsW0RaOP5sdzXpfhjSbS00BDHGo+QdV5rH8QOke8BOntWXN71jV03yXueIfHDw/qurfAPx1a6miqT4VviqqeuIWb+lfnF4RsPCdrrUZ8awXL6c8LrMbQ/Oj"
#         "FDsYeuGwT7V+pfxERNX+H/iTRTybrw9fxAepa2kA/Wvy4t8TWsbKOsa849q+X4it7enLyf5n2HCiksPWhfqvxX/AOY/s+0HiVjo8E7WsUY/eTJjLY5x+NWPF"
#         "Rt00kStFjE8Yz+NdC1oTyTn0rA8eywRaK0R4bzUb8Aa+QlD2dKVj7iEvaVo36WR7J+yO8Vr8c9HMfy+dbXcJ98wk/wDstfVcsjQSZBI9wa+OPgnrEfhj4oeH"
#         "NaedYo4tViWaR2wqo4KMSew+avrO+1bErKBwDxX1+SSX1Zx7P9EfAcRRf12Mujj+TZpf27dDgXb8f9ND/jRWAdUGen6UV6/P5nznIux9Ja4ssGlG+ZTtI6gV"
#         "x2p34DrdKcHtivax4Bk8XfC4appqbiic7R7V4Rq+l3tnLJZ3CspjYjDCvUlO6PqYxtFGzpd1HrFo8Dt82OM1L4FvZvD/AIk8on9252kVyemajNpN4HZjjPeu"
#         "hub+BgmpWxHXJxWN0zRaGl8VtKurTUo7tUIjkXcjgV3HwH1W68U2kmj6oVkjhZLaRJuQsMhJZ/qAp5rGn1C08eeCRHEym5tVyB3PFT/DZ4NB8LahrDQSR3lp"
#         "Z3DpIDhZFdQiA+4LNioleSNqbSdxnirxJDrXia/1pMBJblvKGeiL8qj8hTrDU4pVCq/PauMtLieILFJknGM1q2Usi8qx/Ct7GfO27nZ6brlzYzq4Yjacg5r3"
#         "D4S+Oxq1olndSZbGOtfPenSiePB+8PWuo8DeJLnw7qaShiF3cjNROCaNadRqR9E+I/DTaha+YiZBHFeba34YudMujIsRAz3r2T4XeItI8YaQiSOpYqBjIrQ8"
#         "VfDKG/jLRRA56Vwqu4S5Wdzp88bo8d8Kak9lKoc7ee5r2HwRrYMSPFcbSOnzdK8/1H4T6vb3Ja3VgAfSug8GeCdeimVLiRlUEZNTWcZxvcqlzRex9VfBLVrr"
#         "X9NayW7PmRgFMNXp2jatr+lsImu5CB1V+RXin7P13beGtUjSWZSSQDk9a+l7eysryFLxbdSHUEECvkMyl7Krqrpn0GFTqU7p6njvxq/ZC/Z0/aLsriXxr4IO"
#         "lazOCR4j8PN9nuQ5/icfck56gjmvmXxD/wAEstW+E11N4rsvE3/CeaFbozy2cVuYL6BRzvaIcSgAchea/QP7HahNkdsM/SmxaJcGZZYRsZTlSvUH2qcJnuOw"
#         "UeWFR8vZ6r5dV8n8iMTleFxWs4+93Wn39Gfnb4Ag8Dabbvb/AAv0HT7e2vbkGY6ZBtFzOAFy3dnAwvPNex6TY6b4R0byLqRBcyqGu5h2/wBgewrpfjv8CvC3"
#         "wb+IbfEPQ7OKztNd867Noi7Y4r0lfOdB23cNj1LHvXldtp/iP4u64+kaHJ5dup/fXDnCRj1Y/wBK+spYmhjcLGrF2g9W/Pt8jyFh6mGl7NrUu6r418IpMVe6"
#         "JA/ujIrd+Hvxuh8L3iN4c1tgcj91IcA11/gP9mD4OeHrRLrxJepqd2cb3u3O0H/ZQdvrXUat8DvB+oaS6eBtI0Iz7corpjn0zXm18bgZt02m13ex208PiF71"
#         "1c7X4b/tAeG/H0CaT4gjFnfADypT91j9a6zUIL+1TzRGCuQyunRh7V8V+NNU8e/CnWVs/EfhZ9PAf928eTG/urdK9k/Z1/ajGstH4R8SyGSKYbYpJDkxt2ry"
#         "MZksqdP2+GV4723+47KOPjKXs6uj7/5nin/BSj9kb9mf48/GXQPGfxx8PRyX6eFls7a5e+MJMKXMp29RnBc8+9fM+uf8E1P+CbsS+ZN4kg09uuP7fUfzNdT/"
#         "AMHKf2y28LfB34naNfXMCw6vq+h3pt5mQHzI4LiLOCO6yYr8pzr13cyCaa9mfn/lpKzfzNfSZRTlUyynLna3VvRtHxWc1aVPM6kPZKWzu/NJnW/8Fo/gX+zd"
#         "+zzpngyL4AeNY9UOoS3H9oxC+E/l4xtOR0zX536x4imIIB4r3T9rrXrrX5rPT5YRstlOPf3rwC8sYmBUx4r5vO6kvrcoxd9j38jjB4RSlG2r0Rlw6oz6xC5U"
#         "k+YOlfVP7Ef7M3xf/ak1jWfDvwn0S3urnT7D7TdQXF4sRaP0Xd94+1fMVloiC9SSNSCGBUjtX03+xvBrPhbX7jxTp/iG8s5WtjH51tctGSD2yp5rlyWjOWLX"
#         "O9P+AdGfV6cME+Tf/gna/B79gb9rnV9J1a78O/ATXdS06z1WWBbmyRXAdThlHPODU/iX9lP9onworP4j+BHiq0C9TJo0jAfioNeufDH9tb49fszW8tt8LfjP"
#         "Jp9nLO001jeKs0TOeSxDc5NevfC7/g4I8e2Xi3TPCfxj0XQdbtr28jt5rzTAY5UDMBvK8g19YlTwkVDmVvNnxEk8ZNzaafkro+BNZ0PWNBkaLVtC1C0ZSci5"
#         "sJUx+a1nwatZq+GuY856FwP51+/0P7QP7J3jK2SXWr3w3MZ0DGO+tIWPIzg7lqKX4Z/8E+vH+RrHw1+H96JPvE6bACfxXFVONSGrT+4mFOlJ2U199j8EobiO"
#         "Y/uQCD0w2atR2U0y/dI+or91dR/4Js/8EwfGkBdvgH4aUv8A8tNNvZIG/wDHWxXHeIf+CKX/AATw10MdCsPEmjM3Q6d4lZgPwcGslXprSV/uNpYGu9YNfefm"
#         "V+x9biy1GeRsfe7mvfL3WUj3BWX6V9U+Gv8Agih+z/4Gle68CfHrxXAXORHfwW9woP6Gs3xR/wAEmPFcsjN4W/aF0qUHO1dQ0V0P5oTXq4fH4WNJRvr6P/I8"
#         "nEZbj/aNuN/Rr/M+QNZ1tRIxL44rAl8ax6JeRXxYkLJzX074p/4JGftQ4Z9A8beD9S/uj7ZLAT/32K878Yf8Ep/25bWzdbf4W2OpjsdL1+Fz+Rwa0ljqNtJL"
#         "7zmeXYlbwf3Gx4G+LWj+I9Ciihu1VgoBUNV7UblblSVfcD6V41/wxr+258J3a61j9n7xdFDGcsYbDzl/Axk1p6f488b+FIvI8bfD7X7Fk4Y3ejzoB+JSlTrQ"
#         "qdV94pqVPSSf3M7C58PvfSyWm35J0aNuOzAqf51+V40qSwnksn4a3leJs+qMV/pX6T2/7Q3hWLUI0uJ0i+dc+YSp6++K/ND4g+MtOsvGmuW0Mo2prN2Fwe3n"
#         "vivC4hdNRpyb7/ofTcLynOdWMV2/Udf3kFpGZJsDFeeeNtaF4sil+D0FT654t+2kp5nFc/fkXaHDc18Piq/NFxifoODw7jJSkj174bzx6x4g0fTbvZ5V7cQw"
#         "S+YuV2yDYcj/AIFn6819E/CPx3eazpM/hTxLOF1zQZTaanCzfOwU4SYeqsuDn1zXzb4KtpLSPR9WikwYXtpQR22uh/pXt/jLw3Z6n471meF7i0v7GZHstUsW"
#         "2yxo6BsZ6Omf4TxX0uVyqw95fd3uv+AfH55GjJqEvPXs01+Dvr9/Sx6mLu3x/rBRXhsur/tBRSNFFq2iSqrELK8LBnHZiOxPWivW+uP+SX3Hzf1D/p7D7/8A"
#         "gH64fsceM9KvtPuPAusuuWX93vrm/wBpv4NHw5q0msabAPJkJJ2iuR0nRPE3gjxVDrejRSDynBJUHkV9S+HtItfjd4EC3ltmYxYbcOQcV7017OXPc9ykva0u"
#         "TqfBOuaY0oOz7y5zVbw5dTrKdPugdrcV738Xv2YvEHg3UJbqK0ZoCSQQucCvIda8LXGk3JuQhVl65FQ0papmLU4aMTRZNW8H6ylx8/2aVwCOxB7V6jrVubL4"
#         "WT32Q6XEFtDDKOpV5HdlPuMCuR8N3umeJtIbSL8DeBgMeoPrXpHjHwDfaT8MF0yW5juPtGpxtFLbNmORUgGGHoeeR61StdI2gm4tnkQlhZzGeGHr3q9YThTs"
#         "xkfWsvUbWezujHKCrKasWs+VB7itkYvQ6bT5CjCRT29K37XFzGJFUZx2rlNLvd4w/BNbVheNCygnAPvTexcT0T4X/EXUfCGporyN5W7nmvqn4efEHRfFenRn"
#         "zgW2jIJr4vs54Z8AH5h3rs/h9471XwzeosczbM9M1xYij7VHdh6vJoz69vbXTXTemNw6Y71z+sa1Fp6n7OArLXNeFPiQusWqM78kDvUuvXAulMqNgEVxRpOL"
#         "tI7XO6uivafF+/0TXo5RdMAr+tfa/wCzL8W7Tx/4Xis5roNKqjgnmvzc8YXgs9TBZiAT3r2H9k747r4O8SwWFzdFYpGAzniubM8DDFYZ8q1Rtg8U6NbXY/SG"
#         "3sYY/mIFWrZIxztGM1zvgnxdbeKNGhvLeUNuQHIPtWqZ2Rtu+vzmpSqRm4y3Pqozi4por/Er4eeAfiv4Wk8KeO9IF1ak7o2DlJIXxjejDlTz9K+dvEfwUufg"
#         "PbqNNvJLzQ3m2W13DB86uTwswH8XYN0NfSUkxaMhhniseJ7HUxcaBqkAkt7lDHLGe4P+ePQivQy3GYjBxcU24buP6rsznxNGnWd2rS7nhGj6ZrWsNvuLW8RD"
#         "91yn9K63QfAC3EYls9bkimHQPlTUGp+CNJ8Faq2lax8Qb+WZmJhiuJ1hDITxy3B4q/p6ahboJLG01G7hXq1texTHH0HNe7VxHtI3puyfl/mcMKXK7SL2peF7"
#         "LW9Ik8MfEjSI7+ykG3zGXO33B7H3r51+Jfw5f9nvxrbajZF7jRruTNjdd1I52N/tDt619T6LcJrdl/xL7iQsgAkt7qLa6/7wP86x/HPw20P4leFb/wAC6ygj"
#         "Z1D25brBJ/A6n0zx+NZYLHvC1rTfuv4l+tv6uPEYZVoXjv0Z8Sf8Fpvg74x/bC/4JnS33wVe0HiTw3410jVbEXsoSP5me0mVmPCgidTn/Zr8kbX/AIJf/wDB"
#         "WaKA3Np8MtCv4guVNtq0R3D25r9xfiH8NbnXP2NPjb8DL2Rk1KXwNqRtY95BFxDA0qMp6j5olII9a/Kf9kz/AIKB/tK/s2eFZvDr+KPDl9pl9DFKmmeMLuW6"
#         "ks3CjLwMmWQMOqkkZHFZ4nOsNlOJdGblyttpp9LLp6lUeG8RndCVajyc8bJqS332fl2Pkz4k/wDBPb/goUbtpPiB+y9rTCMYaXTkSQfhtPNebeI/2KvjRYxr"
#         "FH8APGKXOf3i3GnFUFfrB8MP+CymueP/AIr6D8ItS8DeFNSv9f1KOyt3068ntgrv0JaUbR+NfQ3xn8XfHnwL5t+37Gmq+IdNij3zXOi+I7GSQDqcQltzV0YW"
#         "rgc2i6sXJq9tV/wDyMfgsbkk1RnyptXSTv8Arofgxo/7Fvx7mUC0+BF1DJ/z01CbZiu78H/sGftQ6ogtr3xHpXh63b76xSl2A+gr9MPhj+3L+yN8cfiAnww8"
#         "R+EdQ8Ja7PcGC3s/ENsiLLMDgxh0JG7PavoKz/ZH8A6vmWLSEUEZyBXo0sHlq15n8tPyseLVr5hLRJX89fzufkj4Q/4JV+F9SkE/xO+N+p3p43xWqbVP4k17"
#         "b8Jf2Fv2N/hDf2+tW3hj+0b62YPHcajKZCGHfHSvvm9/Yy8EIx22P5Gs6b9izwXcOQtq7H+6gJNehRp5VRalGCv33f4nmV/7YqRcZS07XsvwPnjWdR+DN7b+"
#         "RdeHLF8DH+p5/SuQufDHwk1G5zo+hXEb9jazuo/nXvV38LP2SbXxfc+BJfjH4SGu2f8Ax96NL4lt1uIfZkLcH2rqtI/Zj8I3EAuPC/k3MTfdlsZkmU/8CQmv"
#         "Sji6EvhZ488uxUn70V9x89+G9D1/RdraJrup20Y6CS8Y/wA67XQPF/jvT3Uz+OLsgdvMJr1G5/ZlnjYgRTp/vow/mKqy/sw37/6q52596UsTh3uOOX4uHwlT"
#         "w/8AF7XbVVFxr80pH9566jTfjnqcRBN4xx/tVzl1+zfeaNZyajd6jIEiG5giEn8q+bvjz+2X8LvgV4+v/hVbeFtc1fxFpscb3sE220gh8xdyZd+WyvPyg1i6"
#         "mFnojT2eNoq8j7U079oe8iAEs3/j1a0X7RjlM5z/ALozX5XeKf8Agon8ZL+Rk8NeHtE0ZM/Kdj3Lj8WwM1wviH9rP9orxXuW/wDixqaI3WGw2W6j/vkZ/WsJ"
#         "UsO3qjSGMxSVkz9irn9qO00+Hff61HZoOrzXQiH5kiuM8Y/8FA/gHoaND4t+OmixkA5gN4Lpj7bAGzX45arqnibxNIZ/EGtahfMTkm8vZJc/99HFR2un3FqM"
#         "29v5fvGgX+QrP2VC+kTT63iGtZH6iav+31+w5rN2BeyQ6pmQZk/4QWORTz1yY8mvwY/ajjttf/aN+IXiXwhpLpo99421W40xI4ggS3e7kaMbP4PlI+XtX1dH"
#         "reqaYDLJI+FBJOa+O/jJZTXHjnUtVjyrXF28jEcEkkmvA4ipUpYeFr7n0vCtessXNTtqtNP+CcFcR3kLnzo3HP8AEMVEZ5ezGrtzHOxw8zn6sagTTppX2o2S"
#         "a+GqQlf3T9EjKNrs9d+E99e3Ok6Pc3mlyz2UVxCLlhESrRrMu8Ej/ZBr9mLn/gn7+yN4v8cHxT4W+GV9H4W1zTIZLfWfCniTzFspgpyskBLMFII57HivxS8F"
#         "6frw0m00WLW7xYDIP9HjnZU5bJ4FfX3hvxfr/hqzt5fD+r3unyJEuJLC9lhPT/ZYV91kbtTfP2R+e5+06q5VfV/pufoIf+CTn7IbnfH8TvFKqeVX7bHwPTla"
#         "K+Gx+0p8eUGxPi54hwOBnUWNFe3z0+7PmORX/ho+6vgX8YPhz4v0hV8SSxRSIvzlyK9i8A/Hj4I+E7g2mleJYEy3zDPGa/MTR9b1vRZ9sc0ixPw4U44ru4/h"
#         "JqfjLS4td8JeJ7mGYLkiOc9fcV6k7VFqj2aNSUErH6i3XiD4efFLSjHBqdpcB14w4NeIfF79lW3vBLeaKgIbJCqK+LNC+IPx4+Dt6Fnu7i5ijP3lYqcfyr3L"
#         "4Tf8FIL2AppfipwH4Bjvvlz9GPFZRj7L4H8mdDr06ulRfM5TU/hr4g8AeM7aK6tGjWS4Cq7D5c54z+NfUNr8Pk1vwJpMV1pMlk0j3MjWsrq+xshdykDkHGa4"
#         "fx58b/hj8WvDuyW2S0vFw8MhUFSw56iur+H/AMZNB03QPDujX86+Wba5UuWzhjO2OaHObSsi4RpRbV7o8e+MPwok0mZ54oTwTzivJZJZNOuDDcKQAcZNfa/j"
#         "/Q9H8WaQ1xahX3LkFa+V/ir4EutMvpCYCBuOCBXRTqSktTkrU+WWhz9lfruV0II+tbFnfb8fN06VxNrdz6bP5FwpxngkVv6fciUB0Y474rZSMk7HZ6RqBXGD"
#         "7V1ujTRSlScfWvPdIuCOGY10+i6i8TBNwolqbQbPWfCOqzaY6lXyp9a9H03VotTtAu88jqK8T0DWR5aq56n8q7Pw5rr2sqlZDtNclSN9TspysHxT0SRoWnhU"
#         "nHeuA8O+KrvSdQX94yvG3BBr2DWUj1vTGAXJweK8V8Y6NcaTqbTIhAJ9KKbTVgn7sro/QL9hL9pWDW7aLwtrd8BMgCrubqK+vXCTwrcRsCCMgivxa+GXxL1n"
#         "wTrEGs6VdvHJE4OVNfpN+yP+1xo3xS8Mw6PqlyovY0CurNya+Sz7Kp83t6S9T38sx0ZR9nNnv8cqlCCOfeuY1G/ez1cMjYw3NbaX8B/eRtkEZ61y2rXKXOrY"
#         "HZq+fw0LSdz1astEdDrv9j69bRab4i02C5sbxdsizRhvLfsynqPwrzzUNW0HwH4hn0nxF8NL+whicCDWdKjaWGVDjD/JyPfjg5rs9YvLZdERQeUIIFRa1I9z"
#         "4ah8Swa0bNbNh9pky5RoycfOF5IBxzjit6H7pWd7PTdrXpt92zIk+Z+YeHPEOm6rapqehavFqMIAxPFIHaPpw3AYfQineIZoJXi1KBGSQAxuU9CP5Z5rP1Dw"
#         "Loni+xWaDUjpmq7N9lrukyKJCcDDAqAsy+qsOR71m+CfGGpatc6j8PvHNtBb+JdH2m4+zjEV9A3+ruogf4W7j+E5FXGnBtzj03XW3fzXnpZ9AlJpWfU5HW5N"
#         "P8TeKvOaLy7u/wBNvtN1OLHErG3kVW/4EDiv5wdB/Yw/4KZ/GmxNt8PP2T/ENnp6zyxx3+rBLMSKJCAcy7TjjNf0j+OPC76d45sNXhBWO7lRiB2YHB/Q1w91"
#         "oYF3I8o3t5rfM/J6+9dVfL8HjXCc9bLT7zkWaY7AQnTou3M9fl/w5+R/7B//AATb/bR+A2oPrvxI/Yv+Fuua29yJYPEfjLx1M0llgggJDbqw4POetfZnij4R"
#         "ft0fESxOm+Jf2jPCXguzkiMc1t4D8JySzhCMFVubo5HHGQBX1EbBVGAAK8w/a6/aA8H/ALI3wL1P48eOPDWr6zZadcQWyadosSmWaaZisYLMQsaZB3OxwvHq"
#         "K9TDKOHgqdNL7j53Fc2Im6tWTb9WeU/s1/8ABOn9ln4DaqniM+Dn8S+JDN5zeIfE5FxOJSc70Q/KhzzkAmvcvih8avgj8AvDzeJfjH8WPDnhKyRN3ma3qccL"
#         "MP8AYjzvc+wFfjL+01/wWX/b2+LOuXOn/DP7H8PvDLuUGneEXhfU3j/2724Bw/8A1zQY7GvjHxT4w8aajr1z47+IWm6rqOqSSZW78RC51G4mB/iac5CH6H6C"
#         "sqlVRla1kFLlnH3Wm/Jo/Xf9pT/g4Y+BvgxLzTv2ZPhHq3jueBzEviDW86bpSydiFIM0o9PlAPrXwv8AtEf8FVf25P2oNKtrfU/jdJ4a015Ga88LeD9Ml0qE"
#         "rn/VtdnLuMd9y18yaZqeg37Jb29/YNPczgmK21eWBw3YnzgFwv1rfOlTvqsNtf2txcSumbSOS+XVA+OzpG+3HesYzdTZmk7U91b+u36o5nXPDvgrX9VbxHfe"
#         "F5k8+RiRa6gJ57mU5y0ksnA56tkn1rW8Kax40+HeijR/h78UfFuiie7FzMLS+vLWEBc7UTyX5OTy2MGpLm5m0+efUtWXTGK/I1vqegtDGcHgRqo49/61n3+q"
#         "2lxDNerevLfyACykg1swrAx6sIzjCAcAVk6VGMnK1n935Gka9eSUbtr7/wA+x7N4B/4KT/tx/DRoZfC37X/ij7Hp9t5c8Wp65DdebJzgolzGSwzxjPavTNF/"
#         "4L1/8FGfB9pbPrfjjwf4gON0i6p4et5g6dyTburjB46ZJr5NvVlfUbS9lS9SODie/vZo7yN/lOYxGilghPcc1iSae8drLf6rcRWLXsmyB/7B8owkE527eYkw"
#         "R8/WpnVqx0Tf9epVOFOWrt/V+33/AKH6H+G/+Dlv4zaGpk+I/wCzp4L1SNDiWbR31Gybvx88TKD7E1wX7V/7Zf8AwTv/AOChHje0+I/xT8F/Ej4feNTpMNrN"
#         "rHgrU4LuKZF3GJZ4X25dc4ByDg4NfGNvb6jcY0jR7m+njhkBuLxdccJdMMnEaSnbgdctkjGTVu6N/wDa1uPKvvLWRnjk1XTba+klnAYZ/dEMRjueOKzjWru6"
#         "m+ZPy/W6NJUaKacLxfr+lmexN8JfgtIHk+Ff/BRe7tAshRLTx74FuoMkZ48yESp2POcVqaN8Bf2mdWUy/DP49fBnxsAcLbWXiq3t7h+vHlTlGzwe1eCLrXhG"
#         "2sktoLXQ3+0oYZJUu7u1+wEMwLyA5AYnuM46UQQvazW62E2oNe/M0N/4f8QW8gigw3BY4YORnKk4INXGuo/A2vSUv1ujKeFjN+/GL/xQivysz6KuvAn7c3hC"
#         "0a91z9k+bVLaP7954flF7H+duz1z2p/tG6n4Ul+yfED4D69pMi8SCeOSLB57SoK8Vj1bxj8Pby41Tw3411fRdTEYOn2cli9u8oJYbjLasAuASQc8k816P4Z/"
#         "bj/bF0qCzi0n9pjU7u4Q7DoY16e6VVG7OUvlmjZm46N+VarMsVB8qqS+ajL8rP5GH9j4Goud00/Ryj+d189jXuP2pfhJqts8UtlqVuSDyY45AP8Avls14f8A"
#         "EO70HxPqUtx4fvVlDtlVb5D+Rr6K1r9vX4ss0bfE/wCEfwz8V+ap82DVPAukX0yj5stIbSKCRMemScjrWZY/tNfAPxh4kbR/FX/BNb4QaxD5m1r3SU1vQnVT"
#         "n532TyrGABz8uBWOKxFXEpQqTi/lJP8AC50YLB0MLLnpxkvnFr77r8z5m/4Ur8Rr8rLDo1vHG67lkn1KFAR68tWnpXwO16zcSax4m8P2oHJH9sRyN+SZr6b0"
#         "b4x/8EsbHUjafE3/AIJheKNNBiMvneF/i6bjKZI3rHcxLweMZPevdP2dvEn/AAb+/FDxIvhm9+FPjHwVdeU8gu/iDet9gULnIa4tpCq9MDdgE8VwUcFhZVLS"
#         "kr+ba/8AbUepVxmLVK8Y6eSX6SZ8PeHx4V8Hyxz32prfeSwYCAbVYj/afArt7b9oDxd4puU0f4dfDFrudiFjW3glunJ+iLj9a/Wj4M/sr/8ABKnx4TJ8Crz4"
#         "M6zJCM/utXguZU7cieQn9K9ssP2PrDSdPVvB1ppFpZ9EOkRwxx/T9yAK+go4ecFyqqkvJX/M+drTjN806bk/N2PxNXwR+3JOomj+BuuBXG5QPDbcA/jRX7Xt"
#         "+y34i3HF7HjPH700Vr9Vh/z/AGcP1h3/AN3R+aUdtZXkLRqF3Y9Ks+GvE/iXwTdifSpSY88x9jWFpPiHT9Y0ey8R6c4MN7apMmO2RyPwOR+FdJ4f1Kx1AeRM"
#         "gz24r6ZPmV09zkpu8U0ekeHfi34d8cWo0zxNpSJIwxuZaxfHnwF0nX4mvNAmVQwztGMVkr4XuXcXFlCR3GBXSeGrzX9PYQyu5UcfNT5E1aRvGbueM654M+LX"
#         "w1d5/DWuXUSLn9wWLxn/AICeB+FaXgf9r3U9JmTw18XNCNpEq7YtXsQxWI5zl06gepGcV73NZaXrlr5N/CpJHcV5p8S/g1oV3G8kenq2QTwlc8qM4O9OXyNv"
#         "aR5feR7b8D/2l5UEGmarqMV5p1yB9kvoZQ6Ov+8K9W8WeFNK8b6Wbyz2uHXIIHWvzMmu/F3wZ1iS88FXUkERfdPYSgvbzf7yZwD/ALS4NfQ37MH/AAUB0G/v"
#         "YfB3jHdpF5IQkUF3JmGU+kch7/7LYP1qPbq9nozWDTjrqjrfiN8NrrRrh2W3OAx4x2rjbae40+THVAeR3FfTWsz6H490z7RbqjFk5BHNeLeP/AFzpc73NvDg"
#         "ZPbrXVCTe5z1Icr0M/StTDqGVs/Q10umXoID7/yrzm3uJ9PlLIpwD8ymuh0PxGjbQX4PvWydyIyaPS9I1Nl2kEcetdfoGvKcK7njpivMdK1VGVT+VdPpeqlC"
#         "rDg+9TKNzohM9W0jxA0ahHb5TwcmqHjrR7fUrZpoQDkZ4FYWj6ykiBGf6e1b1jfJcQ/Z5jnPQmsXGzudHNdHmjINOuijjv3rtvhN8XdV+GviO31rSrooUcF0"
#         "U4BFUvFvhZJ8zwJ71yy2ssEmyXgg03GE1ZkKUoS0P1g/Ze+P/hH42eEllg1iKO+ijxNbySANnFdhfzW1lcPI8qFs8YOa/Kn4S+O9T8Fa9Be6fqMsPzgN5chX"
#         "I/Cvun4NeOp/FOgpetePMxj53Nk9K+VxuVqhVc4PR9D6DC4/20FGS1R61Nr0dzG8TPxWhoGq3Efhu7ntLt0e0ljmQo2Dw3I+hGc14zrfja/0a7dZFIXNb/w4"
#         "8eNqXhrW5ixKJAo69ya554GXsr9Lr80bRxMeex397rdho/iVPD0dwIH1KNrzT0XCrOoxvMYHAkTjco6ghsda4f4/XGr6HFpHxo0MH7f4Zuli1ONP+XjT5mCu"
#         "p9Qr7WHpuNV/GUzeOPA1ppEN0bbUoboSaDqCnDWl+iloiD/dcAxsO+RWj4X8aW/xg8ARR6jYLDJq+nT2OpW2P9VcbSjL+EgBFVTpSoSjUte2j9P+Cr+jXoE6"
#         "iqRcb+nr/wABm34ov18QaFouv2Mm+J7qOSNweqsuf6VyF5Ys8ztgcuf51D8APEMviH4Znw7eg+foup+W4Y8qFJyK1LgK7nC9SelDg6E3T7P8DmrNVYKfcxLj"
#         "TUPBYivNfj7+zrZfGrwZqvg/UPHGr2Nrq1i9rcwQNHLAVZcbjE6lWIPIyeoFetyxL3Wq08SsMFRxWkK04Sujz6tCFSPLLY/JD4g/8G5PxNjDTfCj9snTrkD7"
#         "lr4w8IPGT7GW1d/z214x41/4Ih/8FMPApceHvAfgTxlAmdr+HPGyW00n0iuxGc+1fuZLahT2AqCaAlfnQEe9NTmndSa/rzMZ0KLVpQT/AA/Kx/OZ8Sv2Nf2w"
#         "PhdC8vxh/Yf+ImnQISJLtfC51C24/wCmkAcEV47qen/CK2unsdbsYtDu1+9FfWE+nyqf+BKuK/qOS38hjJbkxH1iYof/AB3Fc146+Fnw7+JED2nxD8A6B4gi"
#         "ddrJruh217uHoTNGx/WlJTqPWz9V/lYxjSpU/h5o+kv80/zP5nrDwnPKgbwh8SdSMZHyrb6ql0gHoFYmkvPA/jyQkXevaXfAn/V6npIUn8QBzX7tfEz/AII9"
#         "/wDBN/4jTSXWr/sleGbC5kJJu/DclzpkoPqPIkCD/vmvFPG3/Bvj+y1qMbv8L/jN8TvCMnJjiXWodTgT/gE8aHH/AAKpVOVrcv3Sf5bA209J/fFP8VqfkQ3h"
#         "PVrUZuvhxo1wR0fTtT8pj9ATWZdT6TpUjtf+Gdf0ksMSNFA06sPqHb+VfpP48/4N+P2idILSfCz9rvw7rEY+7b+LvCUls59i9uZB+NeN+Mf+CP8A/wAFMvA5"
#         "llsfgt4W8WRJnD+FfGiRyyD1WGcq34YqZQS6NfJP/wBJ1HB1u6l6Scf/AErT8D41sNd8DJrUmqP4r0qVpXVhba5o7lFIGAOQPqat6H4Oto7TWPEcGoaZqEbw"
#         "s6Pouu28FxbfMWZo0cbsY6KOa9V+I37Ov7TfwqDP8X/2NPiJpEan95cXHho3cHufMjGCPxrzi6vPgRNKYfFHhaKxn6H7bYz2bg/iuBWFqTesoprveP53NvbV"
#         "4rSEmtNrS2/w8v5mRLa+KX8KP4g8LrrsmnsrJNqWs6VC1jbqSVLKQD+85ALe9c/dR6Fod7HonhWxtfFVyU3TXk1m8cUM3P8AqwMB15zlvQiu3vNK8D6ro0mh"
#         "+FfF2qQWEh3PY2WtCaAnOc+UWA689O1ZEul+LdC01NG8O+O7dbSNiY7bUdAUEHn+NMk9TyTWU6E7prVW3TT+67X6s6aWMpu62d9mmvvaT1Xa6Rj6V4R8Z2V3"
#         "Lrmp+KJ9OuMthdOVsR9fl642+wzUup658UbuwbThqMF/E84lM7xxpKw5+Vm4O091x361Dqem/FTVb6W+TUbB2lIDR6bdGBSozwEbit20tPEFpcRxaj4U1WS1"
#         "EZLXgnjvJkk+bG1FG0DOPpUKLa5YqcV311/Q0dWKalKUJPtpp6bMz/7fvpLwRa9JpXhSCU7hDpMrqWJ3AuNoZyOvybgD7U/U9bin0y7bTtLnieyw15Dc6zPJ"
#         "HMhLKJiEICq5++Hb6dKS506wsNSjeHxJcQrPM/8AaFzq2jEFchtrDAz3I44XrUUvh2ZY2vLZ7WexheRV1C4+WxYvuz5cWFLN04OeRnvUy9q7rf7n+X+SRrCd"
#         "HR7fevz7+bb6pFS+0aCa6stRjsIbWzurdTb6pqGmbt3OHkJViCqEYXHP1qex8OX/AJuof2b4S0iezuG2xazJDJaBVGfmjDN0PUgg81n6r400DwwFGnLLe3KA"
#         "hLi6G2KMZPEceSFHPTArm9Q8f+KvFt6tqJLq7lY/LCiE8euPT68Vz1KmGh8TvJ9F/VvuXzOmlDF1VeCtHu/6v97Xod7bXMWhBzp0VleTtCYvtL2atHGpJzsB"
#         "GXY/3zwOcCv0C/4IcfCr9sDTfjLafG+PV9U0D4ZQW9xDq9rq1xMsPiHcjKkVvbOcMUk2uZwoC7SATnFfmlp+l/Ee4uQ9mYrfY3+va7UFT67hnB9hX2X8FP22"
#         "/wBqXwtptgtv8cfEjrYQxxTlZbO4T5QcAm4k3sPZgvsBXXgeSpVvJNJbHFjFVp09Gnfz2/Q/cj/hL3PIH6UV+b1j/wAFc/iNBZQw3lhpc0yRKss0qWwZ2A5Y"
#         "hbjAJPPHHpRXu8q7L70fP/vz43/ZZ8a6fq8Uvw11K6QTLmbSUkbHmA8yRL6n+IDv83pXr0Wh6lp92JrGFsA54FfGMzrp86XtlcPFLE4eOSN9rIwOQQRyCD0I"
#         "r6v/AGZf2ioPi1oh8LeIriL/AISfT4SWDAKdSgUf65B3kX+NRz/EBgnF5PmVOUFh6uj6Pv5HI17OPP8AZ/I9j8D+LpYUW11K1Bxwciu9s9U8KToplRVbHINe"
#         "IXPjmKO5aKziJYHAIFWNM1TxBfTAvG4B9q+h5kzdS5Vqe5xS+FnO6HH1qPUodIuYGCEEEdzXnljcTWsS+fcEHHOTU194rdYjDaux4wMVV/IPaRZz3xM8LeHn"
#         "82W4hj5zxivC/G+jaHCXSx0tGb1ZMivbtS0HXPEMhaZWCZ6tXL+MPCuj6NaublVL47iuOtTUkXCbRzPwN/bh8cfAm+TQfHMM+teHt2AVP+lWS/7BP+tUf3G5"
#         "9D2r7A8F/GP4a/HLwvFr/hLXLa/tJxhZYm+63dGU8ow7qcEV+dXjrw7eeKdRey0u2Kx5+d1Hal+G7fEb4H+IP+El8AaxJZzcCeBhuhuFH8MidGHvwR2NcVHE"
#         "V6dSzV4/idko0pQ31Pvvxf8ADREVry0U4PcCvPL22utDuiyA4B+ZSKufs+ftvfDz4oJH4Q8aomh6+RsFncSfubo+sMh6n/YbDfWu68Y+FdK1qNrjTnBJ6jHI"
#         "r1oShVjeDuccoWZyXh3xhASu6QkZ59jXc6LrkMwDF+McV4/rfhjVvD98ZoY225+YdjWt4c8WtahUeQnB5B6ijmaJTsz3HStR6FGx7iul0zVSFCuenevJfDnj"
#         "SB9oaQdOK6/S/EcMigrIOentRubKaO8N4J4djHII7muc1vS3WQyxJ19qLPWGJHIIz61de88wbWFFmi+ZSRzDXeoWU3yqeK+iP2SPj9PoF6mg6zcERvgKWPSv"
#         "CtRhXmRRn8Kh0jVLzT7lZoHKsrZBXtWdSlGrBxkgp1XSkpJn2f8AGD4l2rfNazjDDgitT4aePIdK/Z68R+KGcZGpWkO7PZnr5OuPiRqupWqRXkxbC4ya960l"
#         "yf2BfEmo2ozINSt5XPptkA/rXBWw8KdOEP70fzPQo4hzqSl5P8j2qLxFb3Xw4fWLadQ0MkNxEc9CpDA/59av+Fr618NfFvUtHgZUttTMOr2SA8ZkA8zH45rw"
#         "b4beNrrWPg80BnYlrcKfwr1CaKW90j4e/ESCU+Z5X9n3TZ6joM/jmuSthvZtpve6/C/6HVDE86TS2sb/AMKHXRPjD8Q/DMP3Bd/aIlHpJ83H/fVda6HHArwX"
#         "9qjxHrnwv/4TzxR4X1uWw1PVLHS7Wwu4GxJHK75Zl99kbfnXkHgj9tD9ovwtBHDreuWXiCFQAw1SyCyEf9dI9pz7kGsZYOriF7WD6L8kZVMVTpPkl5/mfaE6"
#         "k9ulVZlO08Y/CvAvDf8AwUF8PXAWLxn8Ob6zbo02n3CzJ/3y2016B4Z/ag+B3jIrDYeOre0mbgQakpgbP1YY/WueeGr0/iiZrEUKnwyR2r9eTmoJXVRjOfbF"
#         "R/a4L23F1p91FcRMMrJBIHU/iKqSzyj1qUjOcrEk9woyMH8KqSzMTwtJLOqgkkk571WmvB93IrRIwch0zr/FVaQrz0waZPdKAciqkl1jJz+FaJNmTmieaRRw"
#         "APyqFxvBDxgj35qA3R3d6a92QDnFUk0ZuSZJsKE+SWjB6+W5X+Vc/wCLvhV8NPH1sbXx58PNB1uM9U1fRbe5H/kRCa2Wux/+qo2uSeAaq7Zm5I8B+IP/AASj"
#         "/wCCdvxInkuvEv7JvhKOeQHdcaVbSWL59R9ndAD+FeM+Mv8Ag31/YZ1dpLjwR4h+IHhSRslF07xKtzEh9kuIySPbdX3E7c5Zv0qOWUgEg8fSsnh6EnrFX9DT"
#         "61iIqyk7ep+X/jr/AIN5PFtm7yfCn9r+zuV6x2/i7wkVb2BktnfP1215P4u/4Imf8FEvCG9/DGk+AvFMacq2k+LhZyv9Eulj59q/Y57qNPmIqC41jKNFEDzw"
#         "WPan9W/kbX9eYniov+JFP5W/Kx+E3ir9hz/goh4Dn+y+I/2MviBLtbG/StMj1OF/o8TMuKi8J/8ABKT/AIKM/GiY6t4u+F6+EbaRjsufGl/HZtHGScLHbLvl"
#         "VR6BRX7nXF2qg7Bj12jBrw/9tLWfjxafBjUY/wBnnwkupa67oAi6gttKIt2XMbMpBcjjHHXrWdTBSq/xJya7Kw6ePhSuqcIpvr/w7Pzw8H/8EKvBnh511T9o"
#         "D493N5sXfPY+GdOEEeB1zPcHIHvsrxL9vh/2e/gdreh/Ab9lvwNHbadYwG68Q6w9yZ5dUnl4SLzmUFkRFzkYXcxwOAa9D+N3xx/4KWa5qTWHiT4L65pltGNr"
#         "WtvpDTI5GQHZiTvbn71eD+O/gx+0z8WNcbxN4h+C/iGe8ljWOSX+yHQMqjABHArz8RRoU6bWGptS7tO/4noYfFYqdVPFTTj2TVvuRzXhnxr4fs7lZ9dtPOtI"
#         "DuubaDMdxJHk5VGxhD79x3q3rmuQfFXxLFYeE9Ej0zTY2CWOmiQPsH9+R8YeT1atjQv2Kf2oNWZbe1+C2tID0NxGiAe+XPFfcf8AwTZ/4IY61491+D43/tke"
#         "KrPwv8N9Bf7Rqtjb3Ba71YociyhYAKN+MOyliqkjqeOabxXsrSjZehy5jmWW4KjKrUrKNk9XJWXm+it3Z86+H/2DPjhrWg2OsaJ8LNfvbK7s4prS9ttHLR3E"
#         "TIGSRDt5VlIIPoaK/Z+4/wCCqA8Lzv4Z8EeC9HsdF05za6RZR2SBbe1jOyKMcdFQKPworHnf8y+//gH4fLxbylSdq1R+lHT/ANOL8kfzr6gSTye1M0i/vtH1"
#         "KHVtKvJba6tnEtvcQSFXjdeQykcgiiiudt2Z+3QSdKzP0P8Ahzp9h4h+CXg34j6vZRS61rFmX1K8WMJ57DI3FFwgPqQAT3roXgghizFEqnB6Ciiv0nASlLCw"
#         "bd9F+R8Fw5VqVMJNSk3ac0rvZKTSS8l0RzmpSSNdbTI2M+tdV4Q0rTpoVkltVZvVsmiiu1bH0xr6vBDb2pEMYUY7V4j8QyZ7945juGcYoornqbmrbSKHhvRN"
#         "J+yl/sEeSeTisb4gadY2+kTPDaop2nkCiiqqJKjoZwbcj598TRRyTsHUH5s/j6/Wvp/9gP4i+OPFfhrVtK8S+Jbq+h0y4WKy+1MHeNMfd3n5mH1JxRRXi4Jt"
#         "Yw9asl9UZ9Da3bW9zYnz4Vb6ivJvEai0v823yZY520UV7tTY8aLdyXRr27SfatwwGfWvRPCF5dSIhedjwOpoorKG5ud/obu+AzE81tREgcE9f8KKK0e5cB33"
#         "wd3PFVYkQycqOtFFTIpktxI6Rja2K+pPgV/xNP2F/iBbagPNjisneNWH3WG0g/nRRXHjP4a/xR/9KR3YBJ15f4Zfkc5+z2iyfDKUOM4zjP4f4177ocaH9mrQ"
#         "5io3xeIlEbf3R5hoorlxzfOv8SO7BJex/wC3f1PmT/gqJ4l13TvjF4Q0Ky1KSO0vLtmuoFxtkKWqFCfpvbH1NeaabLIyAM2eB1oorown+6U/Q8nHf8jGovM0"
#         "Y4IpFO9M/jVS4tLbfgwjr3ooqm2Y2RLpHinxL4UmE/hvxBe2LA/8u1yyj8gcV9B/s4fFTx/4svItP8SeI5LyIkAieJCfz25/WiiuLFpOFx0ZSVZK57D4jhjg"
#         "lYRLt59a565nlDbQ5xRRXDS2PRqpc7KxuJieZDToiXzu5oorR7GDjG2wrKB0pGRGUZXrRRUXZLjG2xWmUByAKjyQMg0UU4tmfLG+w88pk1HP/qs/WiildkSj"
#         "HsZ96o8rd3x61ml2wRntRRW0G7HHUS5hAM9fSqepQxMpVowRjoRRRRNsxklynLeI9A0W4ifz9Mhb5T95K8+1Pw5oSIZE0qEEZ5CYoorllOd1qfNY6ck3qP8A"
#         "BWjaTdamY7jToWVYmZQYx1AP+cV5n8V/i18RtZ0+8sdQ8V3L29u7Q29uoVI4oxnCqigBR9BRRXl5nKXsd+p/PHG1atWztUqkm46aN3W/bY+ernVtSNzITePk"
#         "ue/vRRRXhrY7VTp22R//2Q=="
#     ),
#     "role_operator": (
#         "/9j/4AAQSkZJRgABAQAAAQABAAD/6xaJSlACEQAAAAEAABZ/anVtYgAAAB5qdW1kYzJwYQARABCAAACqADibcQNjMnBhAAAAFllqdW1iAAAAR2p1bWRjMm1h"
#         "ABEAEIAAAKoAOJtxA3VybjpjMnBhOmM0MDcxYTViLTJjNGMtNGE3ZC1iMDg1LWUxYWUxNzhmNTQ3YwAAAAOUanVtYgAAAClqdW1kYzJhcwARABCAAACqADib"
#         "cQNjMnBhLmFzc2VydGlvbnMAAAAAuWp1bWIAAABEanVtZGNib3IAEQAQgAAAqgA4m3ETYzJwYS5pbmdyZWRpZW50LnYzAAAAABhjMnNoHJfN3HqgHHAOvsha"
#         "kRYcHwAAAG1jYm9yo2lkYzpmb3JtYXRqaW1hZ2UvanBlZ2ppbnN0YW5jZUlEeCx4bXA6aWlkOjc4NWUxOThiLTAwYjAtNGE4ZC05ZWY1LTMyZmMxMDM3MzI2"
#         "MmxyZWxhdGlvbnNoaXBocGFyZW50T2YAAAHianVtYgAAAEFqdW1kY2JvcgARABCAAACqADibcRNjMnBhLmFjdGlvbnMudjIAAAAAGGMyc2jUBVxhpPzRza0Q"
#         "z08MOuq8AAABmWNib3KiZ2FjdGlvbnOComZhY3Rpb25rYzJwYS5vcGVuZWRqcGFyYW1ldGVyc6FraW5ncmVkaWVudHOBomN1cmx4LXNlbGYjanVtYmY9YzJw"
#         "YS5hc3NlcnRpb25zL2MycGEuaW5ncmVkaWVudC52M2RoYXNoWCDhdIEnT76p8JZyVBUM/whEVdMNBguNr+YS8TaYqBXTLqRmYWN0aW9ueB1jb20uYW50aHJv"
#         "cGljLmNsYXVkZS5wcm92aWRlZGpwYXJhbWV0ZXJzoXgfY29tLmFudGhyb3BpYy5vcmlnaW4tY29uZmlkZW5jZWd1bmtub3dua2Rlc2NyaXB0aW9ueGZDbGF1"
#         "ZGUgcHJvdmlkZWQgdGhpcyBmaWxlIGF0IHRoZSByZXF1ZXN0IG9mIGEgdXNlciBhbmQgbWF5IGhhdmUgY3JlYXRlZCBvciBtb2RpZmllZCB0aGUgZmlsZSBj"
#         "b250ZW50cy5tc29mdHdhcmVBZ2VudKFkbmFtZWZDbGF1ZGVyYWxsQWN0aW9uc0luY2x1ZGVk9QAAAMhqdW1iAAAAQGp1bWRjYm9yABEAEIAAAKoAOJtxE2My"
#         "cGEuaGFzaC5kYXRhAAAAABhjMnNoHlk+HJ+nxth6Is1/RZ18ugAAAIBjYm9ypWNhbGdmc2hhMjU2Y3BhZE4AAAAAAAAAAAAAAAAAAGRoYXNoWCAN9ORR9E5u"
#         "dzPgO5deTfV6wZJnhWDeGESs23r3EB/Xp2RuYW1lbmp1bWJmIG1hbmlmZXN0amV4Y2x1c2lvbnOBomVzdGFydBRmbGVuZ3RoGRaLAAACPmp1bWIAAAAnanVt"
#         "ZGMyY2wAEQAQgAAAqgA4m3EDYzJwYS5jbGFpbS52MgAAAAIPY2JvcqVjYWxnZnNoYTI1NmlzaWduYXR1cmV4TXNlbGYjanVtYmY9L2MycGEvdXJuOmMycGE6"
#         "YzQwNzFhNWItMmM0Yy00YTdkLWIwODUtZTFhZTE3OGY1NDdjL2MycGEuc2lnbmF0dXJlamluc3RhbmNlSUR4LHhtcDppaWQ6NzQ3ZjdiNTEtNTAzYi00OWQ4"
#         "LWE5NGQtYzA3ZDcwNjZkNDg5cmNyZWF0ZWRfYXNzZXJ0aW9uc4OiY3VybHgtc2VsZiNqdW1iZj1jMnBhLmFzc2VydGlvbnMvYzJwYS5pbmdyZWRpZW50LnYz"
#         "ZGhhc2hYIOF0gSdPvqnwlnJUFQz/CERV0w0GC42v5hLxNpioFdMuomN1cmx4KnNlbGYjanVtYmY9YzJwYS5hc3NlcnRpb25zL2MycGEuYWN0aW9ucy52MmRo"
#         "YXNoWCBvhXuFC5BreXN+wH1J29HmIV5da3faMxKR/tq4imTLKaJjdXJseClzZWxmI2p1bWJmPWMycGEuYXNzZXJ0aW9ucy9jMnBhLmhhc2guZGF0YWRoYXNo"
#         "WCCDWO14p2ZJJ9E9pIrMDQ2RA00Jo8Fy11UB9CuCOBuIp3RjbGFpbV9nZW5lcmF0b3JfaW5mb6NkbmFtZW9BbnRocm9waWMgRmlsZXNndmVyc2lvbmUxLjAu"
#         "MGtzcGVjVmVyc2lvbmUyLjQuMAAAEDhqdW1iAAAAKGp1bWRjMmNzABEAEIAAAKoAOJtxA2MycGEuc2lnbmF0dXJlAAAAEAhjYm9y0oRZAhKiASYYIVkCCjCC"
#         "AgYwggGNoAMCAQICFEDloAruwjnQvriD+gZCBT1nVRMAMAoGCCqGSM49BAMDMEkxFzAVBgNVBAoTDkFudGhyb3BpYywgUEJDMS4wLAYDVQQDEyVBbnRocm9w"
#         "aWMgQ29udGVudCBDcmVkZW50aWFscyBSb290IENBMB4XDTI2MDgwNzE4NDM1NloXDTI4MDgwNjE5NDM1NlowRDEXMBUGA1UEChMOQW50aHJvcGljLCBQQkMx"
#         "KTAnBgNVBAMTIEFudGhyb3BpYyBDbGF1ZGUgQ29udGVudCBTaWduaW5nMFkwEwYHKoZIzj0CAQYIKoZIzj0DAQcDQgAEmHoKa8tQGAUU1TS9QqU5W0Tp2N3X"
#         "svlK7BfQt6YWKwEzd2R3/dzKPEUDdCjlLjp9fT+KFjRVnuZ9v0oXvTe3k6NYMFYwDgYDVR0PAQH/BAQDAgeAMBUGA1UdJQQOMAwGCisGAQQBg+heAgEwDAYD"
#         "VR0TAQH/BAIwADAfBgNVHSMEGDAWgBTOUeIEgU5kWyP448TPmj6cwddcwjAKBggqhkjOPQQDAwNnADBkAjAxcx0UngF60stVjs5G4T2eiptsBk5mf9oCtfJP"
#         "AUBl8qs/PEXa8+gk1/X5QJ2DVcYCMHBfXN31YapiSqYvlIWrDVDJKOvXMl+kkz37Wt0PBI8sw486Mq6JeOhT+lRR4b1HCaFjcGFkWQ2eAAAAAAAAAAAAAAAA"
#         "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA"
#         "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA"
#         "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA"
#         "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA"
#         "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA"
#         "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA"
#         "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA"
#         "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA"
#         "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA"
#         "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA"
#         "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA"
#         "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA"
#         "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA"
#         "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA"
#         "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA"
#         "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA"
#         "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA"
#         "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA"
#         "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA"
#         "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA"
#         "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA"
#         "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA"
#         "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA"
#         "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA"
#         "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA"
#         "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA"
#         "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA"
#         "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA"
#         "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA"
#         "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA"
#         "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA"
#         "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA"
#         "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA"
#         "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA"
#         "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA"
#         "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA"
#         "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA"
#         "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA"
#         "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA9lhApxJ/xJwiqrr0YSTUbCDEBClHBQ2lqxIUaE3CrBEFo5g3"
#         "vfqI8vCqH//k2+Mgq3qtYA00u8nMxPPJbvmGH97Ik//bAEMAAgEBAQEBAgEBAQICAgICBAMCAgICBQQEAwQGBQYGBgUGBgYHCQgGBwkHBgYICwgJCgoKCgoG"
#         "CAsMCwoMCQoKCv/bAEMBAgICAgICBQMDBQoHBgcKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCv/AABEIAUMBZAMB"
#         "IgACEQEDEQH/xAAfAAABBQEBAQEBAQAAAAAAAAAAAQIDBAUGBwgJCgv/xAC1EAACAQMDAgQDBQUEBAAAAX0BAgMABBEFEiExQQYTUWEHInEUMoGRoQgjQrHB"
#         "FVLR8CQzYnKCCQoWFxgZGiUmJygpKjQ1Njc4OTpDREVGR0hJSlNUVVZXWFlaY2RlZmdoaWpzdHV2d3h5eoOEhYaHiImKkpOUlZaXmJmaoqOkpaanqKmqsrO0"
#         "tba3uLm6wsPExcbHyMnK0tPU1dbX2Nna4eLj5OXm5+jp6vHy8/T19vf4+fr/xAAfAQADAQEBAQEBAQEBAAAAAAAAAQIDBAUGBwgJCgv/xAC1EQACAQIEBAME"
#         "BwUEBAABAncAAQIDEQQFITEGEkFRB2FxEyIygQgUQpGhscEJIzNS8BVictEKFiQ04SXxFxgZGiYnKCkqNTY3ODk6Q0RFRkdISUpTVFVWV1hZWmNkZWZnaGlq"
#         "c3R1dnd4eXqCg4SFhoeIiYqSk5SVlpeYmZqio6Slpqeoqaqys7S1tre4ubrCw8TFxsfIycrS09TV1tfY2dri4+Tl5ufo6ery8/T19vf4+fr/2gAMAwEAAhED"
#         "EQA/APze+C/wx0LVLuLxL4yiSWEuDbWLn5XGfvOO4/2fzr6W8ZeL4NJ8GW1pZWoSNIgsSRphVHYADgCvmT4cXV5qGu2tmt4xjEqjbnjGa+0PHPw40s/DPT5v"
#         "IG4wqSxHtX63PF1cW5TPzSNCFC0T5O+I3xLv9OclIcknGK4iLxt4g1u6VZXKrnn6V3Xxh8NxW2qGIRDG7piua0vQokkBMY59BXhVfbSq2uelSVJQvY+x/wBg"
#         "GJLzw7LmHdzycV7hr3hSK9umCwjOem2vL/8AgnPpcZ8OzFIx989q+kLzSI3kb90M57V9Dh7KjG/Y8etrUfY8gv8A4YW9wCzW/X2rEv8A4L20xyLb9K9vl0Vc"
#         "EmKq8+iK/Rf0rV2Zlqj591L4DQyAlYsfhWHqHwFn3HygQPpX0nPoMXXy+h7iqdx4ei53R9faodOL6Fqckj5kuvgpqsBIjDcelVT8LvEltkoz19MXHhu37QD8"
#         "qpT+G4ACWgH4Cp9lEaqs+brjwT4tthlWkNUZ9L8ZWh4Vzj2r6Tm8M2zNn7Mv5VmXnhO1lcg24/KpdHsxqpc+exqvjKz+8khxVm18e+KLVR5sUnHXrXst/wCB"
#         "rBuDag/8BrLu/h9pzEk2owO2KTpzWzH7SPVHmv8Awt3V7Y4mVse4q1Z/HGRCBMSPrXU6n8MtJnQ4t1Bx0xXL6p8KbAkmNefYUn7dbMFKk9zYsvjfaSAB7lR+"
#         "Na1v8XNKuFCm7UZ6815lqXw1eAkxcViaj4V1S0J8mZuPSodWtHdDUacj29viHpzrmO9T65qIePYm+5fp+LV886kfEtiDsmfr61hap4y8U2S7RK+fqah4xx3R"
#         "aw0ZbM+n5viDZxRnztRT/vqsrUfi3o9spC3QY/WvnXSvEPiPU8CSdxketb2n6Vf3IBuJ2bPvQsXKWyB4eEd2el6j8aFkYpbNzWXP8R9XvSfLLVj6V4UiZwWQ"
#         "n3NdNpnhq2iAzCDx6VpGVWRnJU1sZg1TXL0cufwp0elahdNumZq6qz0O3CgCLr7Veh0JMfImM+orVU29zLnSOVtfCEMmGlXOa2LDwLYHBZQPwroLPQPmHy/p"
#         "WxaaEAowP0q1SSD2jPRv+Cc/gW2P7S9msZ6Wx7e9fY/7dvg+O2/soKc5Ydq+af8AgnVpMkX7TllhD/x7H+dfY/7d2mSudKOzgN6VzSm4YyEU+jO6jFTwNSTX"
#         "VHymuhmDBxU1raMsoz+prfu9ObPK9vSo7PSx5o+Tmu5u5yWtsQW1kWOdma1LHTtzAFBj3FX9P0tSR8gGfatjT9LUTqNuefSsnJIqMGyXQNBWVF/dY98V12j+"
#         "GA2CI8/hUvhvSE2KQoHrxXY6PpsKYwOT3xXHUqtHZSoozLPwsuwYhA+oq/H4biTBaMce1b1tYhcfLVsacD82z865JVpM6lSictPoMYTdsx+FUjokBmG5Cfwr"
#         "sbvTmCEgVnDSne4yFHAojUv1B0z4w/4KC6fClo6iHIEROCK/LP45/AnR/Gl3cap4O0+Gx1fBYxxqEiuz/dYDhXPZu/f1H60f8FAtP8yKdAhytuc1+b2sQvB4"
#         "gIZe/T8a9SM2qUTzJpe2kfE11BeWVzJZXsLRTQyFJYpFwyMDggj1Bor6g+KX7Kdv8UvFbeMtGvxZtcQIL1FUYkmGQX+pXZn3zRWykhc0TzX9nL7Ze6pBcXIO"
#         "43Q/mK/RzxZotxP8K9NlYEDyU5/CvgD9nKyH2+1Kx9bofzFfph4m0aWX4PaYRGf9SnP4V5mXx/dO514p/vD4Z+NuhAa5wuOeRXG2mmATrF5det/HPRnTXiGT"
#         "v6VwVtppOoIqjr6VnUp2mKE/dPsn/gm/owbQbhNufmOOK+mrjQlMjFY8c9K8Q/4JsaGP7EuCV/jNfT13pCLKy+Xk5rvi+WKRy8vNdnCXeilV/wBX+VU5tEfH"
#         "MR/AV3NzpiAfNH+lV5NMjAwFx7VakyeSxwsuhyEEBTiqk+ik87c+gxXeTaXETtxyemB1+lXdJ+DvxB8VDPh3wTqN0rdJFtSin/gT4FU5WWpm+WPU8rudIIXO"
#         "2s+50sEZKCvcNQ/ZK+PJjO3wGOBna2owA/8AoVc1rH7M3x60sl734S6zsH8dvCkw/wDHGP8AKhVKX8y+9GXtIt6M8nuNOxxt6+1ULjTiXOFrstT8P32lXjWG"
#         "rafPbTocPBcwtG4/4CwBqjNp0BLHHbFVc0T0OLvNOJOdhP0FZ95pW5SNpHvXbXmmr2H6Vm3+mHnCZA68UxNM4a+0vHRcisXUdLXBUJ+ld1faWAcbetYeq6aV"
#         "BCr+NNK5m7o4PUtLY5yB+Vc5qemABs4rvtU08gEkfp1rm9ashtJ2j8qmUUxxk7nneuadEVYbMke1cX4h0WFgWMQ6+lemazaNtZggrkdbscqdwwfXFcVWmmdV"
#         "ObMDw/o8adI8e1dfpOmKQMIPxFZ+g2K7AQPzFdfo2nKQFVcn6U6VNWCc2T6Ro4kwAuK6Cy0YEAFc+9P0bS2Uj5K6Sz0whQFWuyMLI5ZSbM600UbcgDNXrbRG"
#         "IyIzWvZaWo+8vX0FaVtpgxkLWlhIyLHRmB+dOPetW20kKo+TrWna6WuQdvatCGwC9UxT2CzbPT/+Ce+n7f2mrDKf8up6fWvsf9t7TxImmjy/4q+Vf+CftlH/"
#         "AMNLWLAf8ux7e9fYn7Yln9qm0uFVGS3evJxMrZlT9Gexg4t5dU9V+h8u32lZY/Jj61Da6YnmjI784FdXq2kqk7Iw+nFVLfSQJgVXv0rsckcrg7kdlpMZI+Wt"
#         "Wz0j51Kp3q1Z2GCAVH1xWrY2W2QZX9KynM2jE0/DmmgIuQRXW6VYNwMZrH0SLKrlAPwrqNKRtoworz6zdztpJWsWray24O2rq2nHAGcdCKdZoMjcK0EgjZQc"
#         "4/CuOUmjqjFGRe2n7g8DOPSqmkWatO25c8elbt9DELdsjOKpaBCklwwVOg60Rn7oSj71j4x/b6jP2q9jVeBbtxX5qeJox/wkhAPU1+mv7fNt/wATO/Uf8+71"
#         "+Z3iaPb4mJK5+b+te4taEfkeHPSvI1LVZordBGxAK54oqeFSYEI/uUVWojwT9mq1DTWj7eTdj+Yr9ULjRkufgppjGPnyE5/Cvy7/AGZ490trg9LscfjX6xaf"
#         "YvdfBPS/l/5YL/KubCK1M6a2sz4f/aH0gw6+2IuM+leX2tk39sxjy+9e8/tH6UE8QMNh4PWvJLfTgNfjXZW9SF3c5Izs2fb/APwTT0iSbQrgBf4z2r6evdBd"
#         "ZWynevCv+CZWmodCuVK/8tD29q+ndXs7O2Z5ry5SCFT80sh4+g9T7CrSlKooRWo/aU6OHdSo7JdWcNc6HI8ixpEzsWwqquSTVyTwr4a0KP7b431gW4XB+xWz"
#         "Bpj7MTwn05Ncd8ZP2gLfwPBJbeFEMfy4e6cESN9O6g+g5+lfH3xS/a81XWNffRW1K4knJObWzbcVH+03SP6/er6/L+GpzpqpiJWv06n5vm3GVarWlQy+Oi+0"
#         "/wBF+rPvDQvjv8KdL8Qw+EfCOnQJfXDbUjtIhPcMQMnfI3Ce57V718JdTv723l1bWJVFkmPJ86UsGbPLkkYAHTHQ9q+Bf2ZtMtPBXhN/HXi+GFb29tvPZpWO"
#         "yOHOQpJ52jqx6ytgDgV9Qfs1/tJfC/4iXd58MH8WXn9qTQmVbHUrIpBcoATuhYjGAOcGozzKKdHCy9hB2W73fn/T/wCG8nKs0xFXFp1qnM3td9T0T9oTRvir"
#         "pemz+LvhL4cGvKYy8+mwXgjuV4+9Cfuyg9k4IrxT4K/toweINdXwRr+o33hnW45TEYNWVvJkYEgLIpAMTdskYJ716O/iu88O+Irvw3omj3bmEAmC01F43def"
#         "mVH4GexBP5Vw/wAYfh/YfGEW9trXgy5PiAXCS6PrWyMThATuErrwyAcbXrkwFClGl7DExTi9paKSXmm2mu+zt3ZpmEqtas6+Gk4y6x1s35NWaZ79eaLo3xBt"
#         "h4e+K3gnTdRRoC6G4jEgdecskmNwI6nn6V4/8Vf+Cfen6zZy+IvgLq0jSct/wj+oz58wcnEEx78cK/4EV6/4P0GbRbKx0G5nuJm0yFHTfEfLKFcOFk9z82e1"
#         "dFYLJoLS/wBks7Qgs6QtHzGSTlSP7pOMfpXydaTpTfsJW8vsv5een+Z9dgMRi6EI+2u11vq+n5an5z+JfBWv+E9Xn8P+JdEutPvrV9txaXkJjkjPuD+hGQex"
#         "NYt3pnBBH41+lHxj+Gnwv/aY8Kx6T4mgNhrVrGwsNXhjBntWH3lb/nrHnqh9Rivg/wCMvwo8X/B3xtceCPGFmgmjXzba5tyTDdwHO2WMnnacYIPKkYPqdsJi"
#         "niPdmuWS3X6ryPpI1cPUSdOV0eZahpi9u1c9rGnqCcrz61299Z5B+U81g6lY7shV/Gu7VEys2efatZnDELmuX1ezIB3L+lejatpnykbOa5XW9NfDYHP0pt3R"
#         "nqjzjVrBTuDCuV1uw/dnjvXoWs2G3O5QK5XW7MeWcetc9RNmsWY+g6bkZAxz3rsvD+nYIytZXhuxDAAp9K7XQ7ABVO3rVUoim2XtLsQAAF/St6ysl4BU1X0+"
#         "1wRgVuafb8jOa6DIfY6eOoHFalvZYAJjNPsrZQo4/StO3tCQMDNBaRXt7MkYA/MVais/lH+FWoLUMTkYq1BakdFGM0lZFJI9X/YBsyP2j7UkjP2X096+xP2p"
#         "LET6lpa4JOTXyb+wRahf2i7Viett/Wvsb9pG1E2r6WpXueleHjZWzKH+FnuZfG+Xz/xf5Hz9rOlYu3GwZ+lZjae4mwOPpXaa/p4W9bAHPtWNcW0aShivNdMa"
#         "l0YzhZsq2dkVwT+ZrSsoQrAsMiohkj5UP5U4LdMflTHpmlLUlM39LnjTpLj2xXQafeWq43yge9cPDFe5GWx9Kv2ayrgyXR+mawnTTN4VGjv7XUbQyBFmU++a"
#         "0/tKbV2AdPWuH0ueyt3WR5C2Md66KHxNpcarhASB3rjqU2nojqhUVtWW9Xu5EtHcRHGOtHgJvtfmySdh0NZev+LYJLF0iUdKu/CQT6nFNKOmTxUuLVFtjUk6"
#         "iSPkv9vmNBquoY/59mr8y/E8W/xLhRnn+tfpz+3rZMmtaimM4tm/lX5m+IIWHirB/vf1r3Kavh4ni1navI2bTTy9pGSv8HpRWtZ2xNpHxn5aK3UTDmPnT9mC"
#         "0LPAxUjbdD+Yr9dvC1kr/A7TG2Z/cLyfpX5PfsvwAIjAdLofzr9cPBsTS/ArTSoHFsp6e1cdFctNHe9ZM+Pv2mrIprmQg5PpXjCwoPEMQIwa99/aX09ZtYyo"
#         "5zXnvwk+COs/GH4p2nhnTp/s1nBCbrWdTb7tlaKfnk/3j91R3Y+xr0Y0pVLJK7Z5NerCjzTk7Jas+yf+CbML6Z4Ovdbmt2aH7V5MJxgSyYyVU9yO/pXsHjrX"
#         "NTudWe81G4QKFPlxR42qPRR6+5rN+D+maFonhiytvDmlG00ixiFvpVnEpOxAQPMbHLMxySepJPaovG8WnWt1LfajqaDzV8zBUuAAcZZhwq54Ir6bB4Clhquv"
#         "xW1/yR+ZZznOIzGNo6U09F+rPjz9uTx/L4G0ufxZPeQrPho7GNZskuwwNq/3x1LHj0r5t/Y9+GnjD46/EYNaWEk1nBMJb2QE/Nk464xvc5GT2yah/wCCkXxA"
#         "l1X4s3HhzSt0ttZuSAGz856qpHqcEDsK9c/Zt8V23wV+CsWh3WsjSbrUrRzbrDaNJNqNyyDzTuH+rVEO0MehyRX2EG1NRj9lL73t9x8xf6vlftWveqt2t2W/"
#         "9eZ037Z/x9vfB2jRfD3QmiS5e7RJJYXVhLJEAqMFHAijx5arn5juY1594R/bq+Ouh6novivRPFTadLpN+straACS3mYcSGRCuWU91BxzgV8+/FH4paTfazc4"
#         "1GSaG1leLzpLUqFK8HaM544yx69R1rvf2U9E0jxV8RB8UfH80154Y8KSwy3K+Vkahe4zb2cS/wB4nDkdlXB61yV50Zy5E7rt+f8AXyPTwmDqUMNGc42e99fk"
#         "vyP1Vf8AaJl+L2i6FqOp/Ba3sNXmMTXi3+sFVsoHUs9xGY/3gQddr4xuAFej+EfHOg6DqE0lvLbXl2qrJLLeq0UCHn5wF5fAIODyByRzXxB4f/aCsZHmtPD+"
#         "mxWkl+Wurme9uT508zk7o+PlSUgZWNiUQDjmu28I/EnxJe36z6n4mltXgja6TU2ZJ51jGRudE6sgGDxlgea8OeU05U3BaR10u/XzdvT8T0I5hUpzUrXk7dEj"
#         "7v0r4nahqe2aYxWYhYmRLe58+B05w4789164rptK8SQ3d2twurrtZMGNUOCnJIAOCGB75r5O8GfFlLK3to3uLpxf6e8sOolfszbQ5ChV5AduSCevfpXVW3xP"
#         "8S6is+kQeKLjVNQspRPb211aBGaFc4Z3HBUj5eO4z3r5+tkPNK0LJf169e7R6f8AbU1G9TV/1/WiPpC61C3uokvLxlSaNz5NzGwCk89B1JOBkd8VzPx6+FGh"
#         "/tC+FLfQJruG11myZpNG1VomCK5HzxOcZMb45/ukA9q5rwjqepaheRytES89uZbaynbDFBu3Ox6rEG49elepeG7+81SE2OpTrJNGD+7hXbDgZwVz6DncfTmv"
#         "n8bhvqUk09V+H9deh35djZ16t4aN/j6/1c+BviX8I/G/wv1uXw/478OT2E6HCM65inHOGjkHyuD14OfauJ1HTEYFtuPxr6c8ff8ABTn9k/4p/Enxv+xx4daf"
#         "xFqmmeG5pbbUprT/AIll5dhtsospTzI1sWV2dPlYhgudpNeEappVlsOGHT86vB4qWJpc7X3bO2j9NejPtFCpF8lRNSVnZpp2aun811PN9XtFG7C/WuS1y0B3"
#         "HbkGvSNa0yIbio/MVxmv2eQwQdutd0dTKaZ53rlmjKyqmD9K4/XLAhSSnf0r0LXLJiCMZrldcsy0eMD3qZq4ovUzfDlmQB8vFdpo9mQoyOKw/DlhhQMV2WkW"
#         "RCjA5ohZDlqy1YWo4G3Nbun2rdl4qtYWhAGQR+FbNhZ9CD9c1oSkWbG2JODg1pQ2YXBC/rTbK2OMKP0rSgtQQCQc1LZok2RwWy46ZqxFASOB35FTx2wH3fTp"
#         "U0UC9x+NSUketfsFQAftGWgKf8uvf619l/tEwRjU9NZ17nHFfH/7BkYP7RNof+nU/wA6+xf2i0xqOmgDo3rXgZg7ZpT/AMLPfy1f7BP/ABf5HkfiCzX7QSUy"
#         "PcVzt5bJ5mdn5iuy1+JWfG05x3rnby2+fBFbU52RFWOplHcDgKOKFdzgMwFW30x36Y7e1SR6OcgkD8a15omHLK+hUD4PD/WpY0DDCZz9KvR6UqjJH6VagsI0"
#         "HI/SpckUot7lGC1unACirUenXpAJJrVs7dNo4A96txwJ2x164rKVQtUznNTsbiKzYknpzXefs/7Bp84kGeTXPa5BELBgwzx6V0fwLObWZF4HNY4iSlh2a0Iu"
#         "NdHy9+3nbrJrOqEKP+PZ/wCVfmL4itCPFmNv8R/nX6i/t0W7vqmqsACBbvk/hX5keI4tni/G3+L+texh0vq0fkeTif8AeJHRWNiy2cXyD7lFadlahrOI4P3B"
#         "2orpRzXPnj9liyR7f5l6XI6fWv12+HOmRyfALT2K5/0VSPyr8k/2VIw0Mi9xcD+dfr78I44ZvgJp6N/z6L/KuH4aaPTprmkz5A/aN0+afXltrW3eWWSQJFFG"
#         "Ms7k4VQO5JIH41neI/FOn/s9fD9vB+nzLLrOoXUba9cwtkGbIAhU90iBx6FiTXoPxZ1TTPBWs3vxDu4kkmsMwaNGw+9eOCBJ/wBs1Jb6kelfHvxX+IlxeRNe"
#         "pciQ2xEwLHIdt+QT7kjke9fpfC+W0lh/rdVf4f1Z+NccZrWq45Zbh3po5289l+p+n3wb1a7j+Hlq2pW7REQKFnBMySKVU4VE+bOPzNcz8T/G8+madqmsa+AI"
#         "IYSy3OwDCYAUyJ2U9AD0IzXEfsEfHPwX4/8Ahpb6hpV/dPO+Uuobr95JE643R5U5UA859CAKy/21fidF4Z8B3OiTXErR3kzKS9vxZHK8Mw4kRiehyVzXbTwl"
#         "8wkkrpu9/Ly/q35Hx+JxcqeCUXpJaW632sfnN4/u2+I3x+ksrOUraS6rvm3fN5cMbb3A9SMfjmvVviV8XIV+Dk/iK0tHhkXUFg0ea6QCQMw+ecDqEwMbOgz3"
#         "rxvwhfx2njXxBfSNsdJ3tIBnlssXYqfUKOvoad+0D8QCnh7SfBsU5As0M9zKF3Ezy4PTuwXAx0716PtFSwlWtJ7t/wCS/U9GeElisfhsLGN4xUfutdvzv7qP"
#         "PtU0y48U6jHYaDGZLnUr1VhgDZ3knCL+LHPuBX1aLPw18OfAui/B3SNcgtYbC3YXErW7yC/vnXdcSsV+4yn5Q2c4xivC/wBmTw7b32oSeO7tXeK0LRWMxTks"
#         "P9ZIB6/wL6MxPSvT9O1nX9f1KPWPtEX2EMR/ZkhDQpbJnKK3XzEP3pD16CvNwdCPsvbNe9Pb0XX5v8D1syxLeJWHUvcpXv5ya0Wz2X6nqXheDxV4o1qG7lW3"
#         "lVIIVtJVkLTQADZ5OSArNjHJHy+pNemeBfD1x4Bu4I9X1G2SS9nZFW6vFWV2GTLcjafmUqcbT1IzivJtE8T6poOqXDDVjd6jLAkkjzJthgO07ZWI4fapG2Hr"
#         "3Navhu21O6dJbuETy2MjIySldz27MWSXcx4Qv8xc9Oh616EcJfbRHhVsxjCN3rp6HuXhz4tXk8dvYeFdcu4ruyvbhpxEg8p0lzhk3Z3I4B2j+A816/4F8Y6t"
#         "4d1tlsLI3+rNZGa5jvLjZDZrliJp5M/eBP8AqxwcV8m+HPi34ftrnUfDnhpB9v1GJrWPWRlLdDljPBbOxw8vBIb7oHArp/FH7QXw6/Zk+F0fxN+PnxDgh0q1"
#         "gNj4f06D95qGusjsY1SMnM0wJ2+bjy1wSSa5MbTwdDCzqVJJRV7t6ef3f168dHEZjisZCjRjJzlblild9vvPvfwf8VfCPhPw7J4y8eaxpFnbaYWu9d8S3d6w"
#         "j2ndtkYtgJGeAsYyzcYBrzhP2zbD9qLxjceBtIivfDvw7kQopu1a3v8AxQCT80g4a1sz/DFkPJnLYHFfn94R/bp/4ak8babrfi6NINDtboy6B4QWTfa2Tkki"
#         "aUn/AI+bvP8AGw2J0QDGa+ior7SJiurxEwS796GJiys3OfcH17V/M/GHFVHF15U8E/3aer7+nZf1sf1/4Z+HNTA4eGMzVXrW92OjUPN95fgvN6no/wAbvgZ8"
#         "PPC3ivRPFnh3SYIotNlZtHngjCNZlkKPECuPkZCV29CDWXcWzOPlORjg5rC8X/GqW58NRabqEpeONuecnI/lWr4D8S6b4q8Om4gcNJbSeXIT16ZH+favG4Dz"
#         "yNPN6mXL4Jrnj5SS95L1WvyPu/Enh91clo5m1+8p+5J94t+635p6fMzdW06Qhjya5LXNOdd3y/XNd/qsZO7Iz9K5bXrXcp4r9jTufhM42PNtcsOW4rldZsQV"
#         "IIxz6V3+uWRJYVzGqWIPBUnmraujG1mUdB00KgYjNdZpFmCAdtZui2I2qGX8BXUaVZYUAKfyqUrFXLNjY7sHBxWxY2JGMqKjsrYgDjPrWxZ2iqOFPSgpILa2"
#         "C8Cr0EJABAp1vBgcqPxqyIj2A6dKi5oojFhJHzDNPihwSNtSKgJ5H5U9VBIGT+VK7HY9c/YQjx+0Ta4H/Lqf519iftEfLqem59TXx7+wwVX9oe0wf+XY/wA6"
#         "+vf2iHH9r6aCwHXivAzH/kZ0/wDCz3st0y+f+Jfoeea2gLszHtWHMFzuzW5rsgGcntXOz3OM5AH4VcNUFW1x6LGecZ571YiVO+PwrOW+BPD/AKVbtbpGbP8A"
#         "WrdzJFpIV7Ln8aljU9sVFHPGOrfhUiSrnI4qLsq2pYiIVRubv2FTLIgPU/jVRbhBzuH1pwuEzu31D3Hcj125AsmGe3Wt/wCA9zmOdQ/rXKa/Ops2we3Wtn4F"
#         "XsaRXBLetOpG9Bjpv98jw79tuMSXGqvj/l3fp9K/MbxXasPGKbVzluOfev0t/bO1e3e51RC+f3Lfyr83PFtxA3jGI4C/MeScd69bDvlw6T8jycTriHY7LTbO"
#         "X+z4f3f8FFaGnPG2nwkSJ/qx3FFdSuc1z5s/ZQtQ88qHI/fA9a/X74I6Z5/wOsI2bg2g/lX5E/snIf7TkjA6yiv2O+ANoo+DWnFzwLcZ/KuKbapRt3PUor32"
#         "fCH7YniUTeJ7zwTpcikaWp+0v1zPIclR7gYXPtXyJ8TVh8O+G7qC9mRp58ZRGzsXjAJ9fWvp34uQu/ibxR4g1TBL6rM5OfvHeefw4H1r5O+KJXU7W4JfIEoJ"
#         "bP3s/wBf8K/cPYRwuXxpw+zFL8NT+asPiauY5tUxFX7c239+iNn9h39o7Ufgx8etMtUvS2maxcol1Zyv+7eVOVOCcZIyPc4zX2r/AMFE9b8M+Nvhba+P/AV7"
#         "HdaVd2pQzxzZYMBwHXPyMMlDnkkDsBX5V+JGutDu4dXsJCJrK4WaNlJXJUg4/Svv/wABfEXwv8SvhVBp0zxR23iXS0E1wZfLgmlZFWMSAcCTPKvwDghua5Ml"
#         "pvFVXGTtKH/pMtPwf5/dfG1L6g6GLpxvCdub/FBp/jHT/t0+Q/Ad5DrviC2s9u4STzzXDZwcbwn57VNeffF/x3J4p8b3cOnWpMt1f+TZ4b5W3HavHsozXY+F"
#         "pv8AhDPGOtadeIVl05L2KRW4w6SnHf3z+NeffDtrLVPF58QXqb4dP3XLqvV5XJWNB7nnFeVmE6tTC08MnZyk7+VrJ/qz7zLaFKljK2LcbxhBcvnzNv8AH3Ue"
#         "0J4lHhnwzp/w+8MTSwySW4F99lcLI9uRtEOc/elbc3HOF5rsvB+pa7pSSaNo7GO9aNftErH93YAD77kZBKjgRdSeTXlHhe8j1PUDrN7P5fmzed9oQ5KuflVl"
#         "XOWCgbFA6sSa96+E/iHQF060t9P0mGyuPNbzrvJncuBgssXRSOjOxJ3N1r1sLat7zdlsvKPQ+SzW+DhyxjzPd+cnrr3t232v57UiavbywG5iiNzFGJ2khUrk"
#         "hSPOZXIAGDl3/izgYxWe2u67r2oPo+heHIbrw/Na+Tc3p1bc+ptg4ZdhP+jh/wCAcnirHxp/4Svwl4cuNR+LfgTUfDnhm4QStPqpaO1uowCRJJcfxf8AXJeD"
#         "05r48/aK/wCCjjXFqfA/7NenHRbNIzDL4mS3EFxIhBBS1jH/AB6xkfxHMh/2a4M54lyHJsL7WvXT7Ri05SfbyXdt/wCTnJuFOJM9xCo4fD2fWc04wgns7p3b"
#         "7JJ9/T3r4y/tm+GP2Z9Gi8HXb2Xi3x1aRtFFoduQLHTh82w3RXgbd2REnzsMbiBXzILf4z/tMfEe4+LPxW8UTarqd196e7T93BH2ihjHywxgcBVAH1PNeReA"
#         "d2ra5C00BmluJtzSSEsWYnJYk8k9yT1r7V+CfhW5k0uOKO1wm0YIGMmv5d4/48zPNXZvlp/ZjfRLu/5n5v5WP688LvDPJsmbmlz1X8U2rN31aivsxv0Xlds1"
#         "fg78Pb3RntjDcqrKQM4x+HFfoj+yx8J9Q8d6HHZ3Fw87yxgHL5PHcc/hXxLDot/4dh84AhByM/5612XgT9onxIn/ABSWofFvUPDujHi7TSZNlzcjn5fM6oPX"
#         "Ffj1HHSdbmqO6P6Ell8aVDkoxsz66+L3wT0rw/d3GgWvjHS7i+jTMlimoRmZOvVd2c1U+AGjvZ6dqkE5O5Jowyn1GRXwt+1H8Lvgd410C/8AHvwf+Jl9pusW"
#         "Ns0gEWpvJJK4B6vu3Ek96+iP+CSs37QGsfAZV+MFnNckl3bVr+U+fy37iEj+I7NzMT0BX1r7bgzD0avEdDFUJbOScWtVeEvwPhuPMZiKXDNfCYiG6i1JPR2n"
#         "HTyZ9KajZKVO0Cua1uyUg7q7K/sXiRufxrmdYgfBO3Ir+gI6n83VUjgtcsRltuMZ9K5jVrEntXdazByxK1zep2oY9MVrscjWpU0WxbaCVFdLp1oQAAKp6NaK"
#         "EUFePWuj0+yXYGUfShscVcksrUbcKtaVvbN/k0W1oQM4xVxImRegOe9S2bJBDGyjk1OIxgZXJpsThVwSPzqQyAD5QT7KM/yrJvU0Vg2Ec4B+lIrDOdvNHmzM"
#         "M/ZZcepjI/nVe58QeG9JiNzr/iPTbGNfvPeahFEB9dzVLfLqy0uZ6Hrv7EdwI/2irQbufsx/nX1z+0XOV1rSSf4ga/P39nP9tX9i74L/AByh8S/FD9qXwLol"
#         "lbWp8+4uvEEbAewCZJPsK7b9q3/g4F/4JLx31jJ4Y/aaufEclmxEsPhjwjfXefo+wJ+teFmFWm8whK+nK9eh7WAp1Fgpq2vMfRXiK6wrYbtXFalrEkLFQwPP"
#         "rXwJ8Vf+Dmz9jPTJXtfAfwU+J3iBiDsmubW106In6yybh+VeA+PP+DmrXLmVo/h5+xvp8I5xP4j8ZSS/+OQR/wBamOPwVPeX3XZc8HipvRfe0frYmsyEn5h9"
#         "TVyx1dy2FcMfQGvw58T/APBxv+2/qcbR+DvAnw08OgtxLB4fnvJQPTM0oH44rzHxp/wXH/4KgeL2YL+1JeaTE3/Lv4e0Gxs1A9AfLdh+dTUzOj9lNocMBV6y"
#         "S+//ACP6J4LnVZseVp07j1WBsfnimap4n07w7CbjxBq9hp8ajLPf6lBCAPfe4r+Xj4g/t7/tq/E4Mnjn9rP4iagh5aCTxZPFGfqsJQV5Xr/izWvE9x9p8V+J"
#         "L3UZM/f1PUZZz/5Edq5JZsltD72dMctb3l9yP6l/GP7dX7Hfw7JHjz9rH4b6UVOCl14wtyw/BCa8x8W/8FvP+CWvgi3eXUP2wtJ1FkOPI8PaNeX7sfby0wfr"
#         "X81lq1oZB9nt4y3YxW4z+grUtNL8War+70rQtVuc8ARWkjf0ohicZiWvYwv6Jy/IbweHo61JffZH71fED/g5C/4Jv6XavB4dj+JWvnb8r2PhEW6sfTNw6n8T"
#         "Xl1p/wAHU/wb8C20yfD/APY18U6qzk7G1/xZa2g/EQhyK/HSP4N/GjUmBtPhjrBB/ilttg/8erY0T9k79ovXWxaeAmiHc3F5GuPrzXfRybi7Ge5RwdWV+1Kf"
#         "52OaeLyDDe9UrwVu84/5n2/8ff8Ag4s+NHxgvL260X9mTwfoqXOQqXGt3d4yD3O1Qa+WvE3/AAU3/aU1fUDf21l4X051OUaz0Pcy/jI5/lUfhb/gnh+0t4iM"
#         "UcWhWmJSAvkNLcMc9sRqeeR+det/Cr/giZ8efinqV5YXnjrRfDi6fYtdX154mgl0+3iQFRjzJRjeS4wvXmvX/wBSPECdB1KlGVOK/mlCFvk5KX4HHHPOFPbK"
#         "MZxnJ9lKX4pNfieIy/8ABTb9tTfiD413MCjhYoNKtVVfoNhor6Kf/ghd4x0dzYeLfjL4ctr5MebDF4o05gpxyDmXIIORg88UVcfDzjuaupK3/X6P/wAkZz4r"
#         "4SpTcJLVf9Opf/InpH7JcTnWnGTzMOn1r9j/AIDwzf8ACnbAZx/ow7e1fjz+yPc2qaz83Uzj+Yr9i/hDdi3+D1g0Z4NsDx9KVZNUY27mWHs5u5+c37Ys1t4S"
#         "8e+JvAgldH+3GbJOMo/zDH5mvk7xILVt9szLIrjnJ4yOn4193/8ABQD4MzfEXVrvxl4cid9ZsLY5touTewqc7Mf3xzj1HFfn5rLXdzOTbWryrkrJETtdD3GD"
#         "zxX67l2Z08bl0G/iSSfrb8mfhuY5LUyvNqiWkJNuL6Wbvb1RxvjXS4UjdZJB5ZGA2eVPUZr0j9hv4wxDw/rHwi1mSN30eVriwjm5V7OY4dCM8qHz9MiuKu9B"
#         "f7PJFcxXHlOeElQ/L9CK4aKa++DfxI034kaZIXt4Ztl5GG/1lu/EiH145+ornjiKuW5hTxaXurSX+F7/AHaP5HpV8Bh8+yarl03ebXNB/wB+Oq9G1ePzN/46"
#         "LJ8M/ilrmgxSP9lu9KlubCV3yTCwAAJzyV5BPfArl/hPpVxqmjwLAGDalJ587KcbIFG1Oc8MecfUmun/AGytT0rXrfQNU0q8Wc3FpPZQXCtnzIZGV0Oc9gT+"
#         "VW/BNt4fsdDg0+VlisI4lVojJhrwqMZc9Vi9urdOBXFisOnnlSm5Lkjqtf57PfyV9ex6mExM6fDFGpKL9pPSWm/JeN7d27O3feyudh4H0HR71llfT7Z4LZsQ"
#         "XsTkSSdmCEnCheFDjjOcV6R4C+Ingf4c6Qt2LC21HxDcpe3Wn2165+xWlvDnN/cDd88KEfLCQPMYZNeDfFr9pHQvhb4Te8sGjm1a4j8vRbFxgDt5zIPuxJ/C"
#         "P4jWX+zpYx/G/RIH8VeJT/aXiTSLnTLaa7ufJhu9RtpRLFZyvnEYmjLBR3Ir878VOMaeS5WsDl9T97L45L7Ka/N7+nqffeEfBC4gzmWNzOF6UPgjL7TTX4Xf"
#         "pfpoYejfH74n/FH4yXp8c/ErVvEWjX9vcSavb+IdSaW1khG7DJAzeXEOnlqqjA4rz34h/Avw/Z3smt+EXZ9PkfcIXP8Aqc9vpSeI9K+I3ws+Mlh4m+Knw1v7"
#         "DTodcjae1a2YQSRRuCYUf7rAAdM19TftTSfDXxP4uXxJ8NNPghs9a0ZLm6tYIwiRyMOMKPu8dvav50r4yrhcVSnTd1NatarTu++u5/S1DAYXG4OrSqws6ctE"
#         "1Zq/ZdtNj57+EvhHTLXUYJLqFFWLByepNfYnwT8QaLb28FpCqNzivj7SI76wk2ksNvGa9T+FfjV9Ouo1kuSMN3avOzqnLFLmbPV4eqU8F7iVrn6QeFP2dbb4"
#         "0eC5JNFjRbhYd2O/T/PNfFnx8/Zh/aO8CfHLTfDlto+kR6VfXyQPqGr3hiiiLNhWkGfu9ORX2F+wh+1Bp3hDVbOK+u0eMsAwduCPQ19a/tZ/CX9n39q74XCO"
#         "C0tvtUkJKiM7XR8diPftXg5dXw2Gm5ySdnqn1XdH02Z0sTiIKlBtKW0l0fn5H5P6P4q/bY/at+IHgj4YeMfhh4G03RvCnie90aS68M6FFZz+UigSPOyHM0YC"
#         "jY7dS1fpz8CIP7M+HaeD/wDhWeq+GotEnaziGqyRMdRKkh7pNjEhHYHG7BxjiuL/AGM/2TrD4RadrGuXFs7Xj3gS2edyzYXBdgSerED8sV7x430S9trt9QtL"
#         "fEU+GfYOjdzX6jwfmmFnxBeo0ueHLC2ivdP72lY/KuNsmxdHhnkpXlyT553d3a1tPJN3+85PVII2DDGfpXL6tar8wC/nXUXkE+CWBrA1WIndk1+00z8IqanD"
#         "69ajn5cn0rmdUtsEALXZ62E+ZQo+ormtUjywUYroTOSSDRrc+Wox+ldNp1scDjpWNpMAVB649a27bzFAKqfrQ9QRrW1uAMlR9DXxt/wUC/4Kp3/7LvxCX4T/"
#         "AAc8B6Nr9/Zx417WNWvmaC3uSM/ZY4ovmLIMbmYgZ4A4zX15HqFzFcQooJzKgwP94V+Lnw2+Evhj9sX/AIKtan8IvH/iybR9E8UePtW/tPVbd1V4Ik86TcC3"
#         "A5RRz615mOliOelQofHUkop9r/JnpZdTo1PaVKvwwi5M7zxB/wAFt/21tV3DRW8I6Qp6Gy8OGRh+Mkh/lXD+IP8Agqb+3h4q3JqH7Ruq2iNnMel2dtagfQrG"
#         "T+tfoLF/wRP/AOCUHhu0SbxZ+0/fyTL/AK1H1Z3zjPaOM+lZ1t+wF/wRz8BX93JP4qk1SKO522jy2FzMXjA+8QSADnPFe7hPD3iPGP369l/grfh+7S/EivxH"
#         "kmFXu07/ADp//JNn5na5+0t8d/GsjHxR8evF1+0n30m8TXAB/wCAoyisOXSPFGvxPez6Zq+oIOXmlhnuFH1Z8iv1gjsf+CSvwzYSaf4evJkiHyra+Ho48/iw"
#         "J/Wue+Lf7W37FOofBnxL8NfhJ8NdUOr6pZmHTtQ1S/ijjtm3qd3lq+WIAIAx3r36HhTQlJLE4qV21tTS+fv1E9OulzzZ8ZtJ+xoq3+L/AORi/wAz8y9H8C/E"
#         "eQh9D8B6jz91ksfL/XitNvgr8dtcYI/hKVQehudQjH82r7K8KfETw9JPbPoX7H9nqsscCpIZ7q+lWZ8cuVQDBJ5wOK19C0D9oe8vnuvCn7Ml0hlkLRRp4ank"
#         "WIE8KMjkD35r6XC+EXCqbVfEVWl5win/AOSyZ49bjfOt6dGC9eZtfc0fFVn+x38atTw050i2z2kvGcj/AL4U1t6b+wN8S7sBrzxZbLu6i30qeT9SAK+79O+E"
#         "n/BQvWY1/sb4NXtip+6ToEEOP+/lWLj9jv8A4KO+LlW31hYLSIHOLzWrSAD8I+a9OHhx4aYR/vE5vzrP8o8pyy4r4vxHwNR9Kf8A8lc+J7D/AIJ6akihtS8T"
#         "atJxyLfTY4R+bsa0YP2EPBVh82tXF8/qLrWkT9EWvsqH/glv+1vrx/4qH4reFbMH72/Uric/+OJitnRP+CNfjG6cSeLP2j9MjyfmXT9CmlI+hkK12Q4f8NsJ"
#         "b2eDi7d+af8A6U5GTx3GOI+PEteiUfySPi2z/ZE+BGmEHUNN01yOvnXssp/9CArb0z4Ofs8eHHD2+j6ZuXoU09W/Vt1fc2jf8Eb/AIRWihvEPx08UXjd/sen"
#         "W8A/VmNdNo//AASW/ZGsQv8Aa1z4x1Rh1+0eIEiB/COL+tepQxfCWBV8Ngaa9KcV+PKjmqYPP8Qv3+Lm1/jb/U+Cre6+EGiHdZWsKEdDHAifyUVLL8UPh7ax"
#         "GNCoOOpm/pmv0f0T/gmp+w9pCD/iyEV4R/HqWtXUxP5Ooro9K/Yr/ZD8PqP7I/Zr8IKRyHn0wzn85Wau3/XN0ly0aVl8v8zn/wBWo1HepUb+Z+dWkfte/BTw"
#         "rDAvh34BeE7q6SAJPPrRudQEzjGX8vcgUnGcZOM1JrX7YPj3xnZ2ej+CfhToulRW0/mrH4Y8IPEZ2yCBIcu0g4+7kDmv0w0/4SfDDw5hPDXwr8M2QXp9m8O2"
#         "iY/Hy81rQtq2nKE00w2yjosEYjA/74ArljxHPnVRU05d22/zudX9iUFHlcnb5fokfnY/7U//AAVM8XSyT+BvD/jW3FzAInTQPCCWcbRjbhcJFgD5F5HPvXPW"
#         "vw+/4KxeI9fm8RHwP42S9vEZLi/1O4WN5FZVUhjM23kIoztz8o5r9M5dQ8Uzj/SNZdh3DyOR/Oqc41xpUEV/bKu4GQvbFmI7jk1wPMJpt0oQhfR8qtddnoeh"
#         "HCU7Lnblbvf/ADPz18Gf8E5/+CgPiuxudcufCektcTXjNcvqHi62855CqkluuScjnNFfpx4Q1yz0qwmhMyR77kuFAH91R/Sisp8XcQUp8kJqy20f+ZnLIspq"
#         "PmcNX5/8A/KX9lCxDaySrdLkd/cV+w/wyiaD4L6czP8A8ui/yr8dP2S7uSPWyG73Xr7iv198Cayy/BzToimc2i8A+1fg1XWlGx9tSdps+T/22P2jvA/7NGga"
#         "l8T/ABbMshtR5en2XmbWvLpv9XED2yeSeygmvxl8df8ABQv42+MfifrfjvxtaaHqjatemWSyewEUVsAcBIWiIKgDHJyT1NfTP/BdP4q63qv7Rsfw3vJRFpei"
#         "aMLm1thID9pnnPMjHPyYAwO/HvX5138G9jMJAUXABzwPavms1z/McHjFHCVHDk7dX5915PQ9fA5Fl2Owrli6anzd1tr07PzWp9KeGP22/BuqKLXxHol9ozt1"
#         "eKQ3UA/LDge2Grf1DWvBXxM0W4uND8S2d3GEH2iW1lyYwenmIQCoz0OBXyHGUQ5DfnXRfDz4ja58NvESeItBaNmKGO4t5gTHPGeqMPT+Vejl3iBj5zjRzG0q"
#         "b0ckrNedlo/SyPMxvAGBpxdfLm4VFqle6b7Xd2vva8jv/E174j8J6lp/gXxNdf6BbX/2nTLtpcoqEfMoOcen0q3r/wAf9O0DTTp/hi3jvLr+GVgfJQ/3m7yH"
#         "/ZHHvXB/En4uz+PbWOyi8NW1hEk3mARTM+DjGBnAUH6VxzXErHlvzrhzHiqrh61SngJ80Xa0mndK2yvbbo2tj08Hw7TxVCnPHwtJXvFWs3fd2b33aT39ToI5"
#         "dW8a+I5NZ8Q6q93cTNulmkOSfb2A6ADgCvYvgh8SLb4LX82n+IdAXWvDGqsn9saU5+ZWX7txCf4JV7Eda8W8JXEscu4Z69RXotpDJqVqse3JIr82zNLFJxq6"
#         "p733v3v38z9LyRrBcsqKs47W2t2ttbyP0v8AhXrvwF+Ln7MEPw/0r4k6fc+FZr+W419/FEcM0enhseW3zOJY33EAkDPHHFfHXjfUX8O/EPxD4Sj1e01KPSNT"
#         "lsor2wYtBMicBoz/AHMEYrwjU/CcmnXsRmJCs6uUzwcHjI7/AI13/hOdXDSSPlpTliT1PrXyNDI6WBcpwqOSlrZ9P8+x93iOIK2YqMJ01FrS6e/y6fiakNs9"
#         "67bY85JOM00W2pabMJIgwwc10/hrS4Z2+Vcmupm8HQ3VsG8nkipq4mNOXK0FHCyqx5kyX4KePtb0vUYybphg9Nxr7+/Zj+LWpapb20d7qTkDHBfqK/PzQ9Ib"
#         "RdQV/KIweuK+hPgh8QZbW5hWBmDDGADXzWbUY1WpwR9hkmIlTXs6jP0G+OPxv0vwj8OdPjsNfttLuL7Ure1W9uJQiRl2wSx7cZNe+aBouk2vhePxj4o8f6Vr"
#         "Xhy6sxbzatYS4WKfB7E89P1r85/2jP2fPi1+1h+ytrI+HGppHrmi3VvqOh2Us2wX0kLZaIMSACUyATxnFeBfs+/AH/gor+0r41uPAXib9pG88AaJ4LS0l1fR"
#         "Z5ZpZX88OPkgUlGkKoQWdgBxXs8P5fmGaVIwwzXtemtmrap/12PK4kzHLcqoOWKuqX2mo8yalo15P/PY/TvWtS0mSWT+yrxLmDewiuIzlZACRuFcnrUzsWIH"
#         "4GtHw/4Z0bwV4V0/wjpDTPbabZpBDJcPukkCjlnPdickn1NZ+rSxruwK/p/A069LC041neaS5mtm7av7z+SsfPD1MXUlQVqbk+VPflvpf5HH6usrSEDvWDqN"
#         "uxlGRXSalKsshxj8Kyr5cuA3SvRTPLaJNJgKoufyroLRYxGAyjFZVkFCJtFasODHg9cVEi47FiO5020ljnnK/u5Fc59FO4/yr8CfhV4l1zVP2qtQ1rwhqkdl"
#         "qWoazfeRdyQ+Yq+dMVztAJPDDoK/dH4g3H9k+Ctb1jcR9j0S+uM+my2lb+lfz+/BmD+0/H11cNAZg0UmYg2N+98bc9s9M1w886efYDk39pf7rHq4KMZYDFOW"
#         "3Lb77n1/+0R4P+NXwa0DSJvH3xkSXU9VvLmOPQrC6kSaG2jxtum2tsCOxICnDfKeK8emuvFOqNum1rUJyf795I2f1rT+Jfg+/wDC/jK38PS+F7LSnis4zLbW"
#         "V/Fcg7vmy8kTFd2Oo6j2rd1N9O0h4ZLLxFZyo8YJt7WxuUER9Pnxn8Div1qn7bFTm69R6Pu/1Z8lOVOjCLpRWq6L/K6OPi8CeJtTw0em3M2emVZs/nXrX/BP"
#         "7wEdU/bb+HGi6ppkUqxeJBLNBPAGA8qJ25BBBwcV5xd6xdXUxMt9LJznqw/ma+i/+CTemx6z+3f4PLpu+x2mo3RyOmy3xn/x6oqYfCQanC90118y6OIxE5cs"
#         "tmfpf4y+LenfDNrOPVXnR7+SQW0drb/eKjc2SuAox61DaftP6LPsSG01KTc+N8rBQBjry3PPH1r0DVfh94a8SBf7X0yG5ym3ZOoZcHtg8V5p+0R+0P8Ask/s"
#         "Zx6Uvxo8T2+l3er5axsNM0c3Nz5KnaZ3SJSY4QeNxxntmvUqY/KqNPmrK1urdkEaWLlPlgdDpnx18I31lHNqOoCC5cZktjGzNGc9Mgc1u2Xi7Rr6JZreSaRX"
#         "AKslo/OfwrZ8OJ4c8TeGrHxd4S1K21DTdSs47qwvbYho7iFwGR1I7EH+ea4z4kfE3V/h5NZJY+E7zVn1LVzZRRWkioLcBNxlkZuAvGM+tOFTDYh2oxt81/kJ"
#         "+0grzZ0sGoW91II0srzn+JrRwB+JFXI7QtGHIIBGQCOa8xsPjt8ZtRvpLSx/Z01Iogfy57jWIlR9pAHOMDd1Bq9p3xI/af1WALH8CtC098kk33iLzAQACB8q"
#         "jknKkngHB6UpwqwXT70NSgd+bMjp396QWrj+EmuJv7n9rfU7Q/2Z4f8AA1hIZtwI1CSYlNykIcqB93cCw74wK9Wm0213Exk4JO0Z6CuaWI5XZspRuYDI6LxT"
#         "GdyMc1tvpkHqarzWES8BT+dNVoMlwZkDgnIJyfWkMaHnp9asyxYY4XvULIOpPNdCkmLoMaCMrtIzmq72SMc4q02cZb+VIASOnahzaVyErnDfEfxvH4O1Oz07"
#         "IHm2Pm9f+m0q/wDstFfOX/BRj43P8Nvi/oGhJeJH5vhCOcqzAdb69X/2Wivg8wzd0cbUhfZs9vC4Rzw8ZWPm39ma5+y64Of+XkfzFfrZ4EvTJ8H9LIbGbZe/"
#         "tX5F/s6Mv9trz/y8j+dfrn8NUST4P6SrJwYFH6V8rOX7tHZTXvs/HH/g4A+Fdxovxl0H4qQaZKItY0o2dzeiYlXmjc7UK54IQjBr84JLWd92DkqMkA1+8n/B"
#         "Yf4FWfxo+EI8OWd6La/ibz7GYjKeYvRWH909OOR1r8OviF4O8U/DzxFL4f8AE+iSWd0gyYm+7g9wQcEV8Zn2Fca/tntL8z6rJsRCdD2V9Y/kcwV46cjrzSxl"
#         "g2FFLJJK7ZYYx6CtnwR4A8U+Ptft/DfhfT2mvrpgtrBtO6ZiQAqDBLE57V85GLnK0dT2nJRV2a3wa+E3i/43ePrH4eeCNHN5f3b7jGsioFjXl2LMQBgfriui"
#         "/ax+BNh+zr+0H4j+DNtqhvI9HuIljnb72HiR9rY43AsQccV+iP7A3/BN7UP2fPh/D8S/izoyWviq6k+0Xcj3G5tLtFUtJHgYCPsUljlsgY4r86f2lPiUfj7+"
#         "0t4x+K8KnytZ1+ee2IbI8kNsj/8AHFFexjMBHAZdCVVfvJP7lb/gq552Fx0sZjZRpv3Ir73f/hzJ8K6Jb+UpK8HFekeCNJgluUjxkA9643wtY3HyRspGPXtX"
#         "pXgPS3fUExxg818Vj6toM+8yujzTWhS+K+krbTwToDjaKg8Kyx+WMOBj0Ndx8XvC7y6DHeRpu2Dk+1eTRahdaNcFcnbmubATjXopM9HGweHxN7HsHhfWPs0i"
#         "gtj0Oa9N8MaxbXMah3Vj796+fPDfjSGbakjj867rQPFzWzqIpuPY1zY7KZSXNE9PL80jBpM9nn0eznVZ124YcYNdr8Ib7QdO1AR3JTcjctmvDB8QZ2tNouMY"
#         "HHNO8J+O7+PVcxXTbd3zMDXz7yutOLTZ9HTzWjTqJpH3l4X/AG9Pg94D16H4Zaj430/TmjhL3k15ciOOFcdCe7HsBk16N+y7+0V8Cfil8dtd8P8AwY0S81e5"
#         "1LR/tfiXxRFG8dnCsDbYIwH+8zM5A4HGeuK/Ow+Kvgh8PfFkHxK1D4EeGvEUSEtrNt4h8yRr3cMFg2/92w/hI4B7Gv0j/YY+Jfgfxt8Bk1D4W/Bs+DtF+3ML"
#         "aN9P+zvekjcWOVDSBCdgk3MCDxjBFfdcF5Nh3mdKpFyTjr5bbO3R+Z8dxtm9VcP4hTcPesrX1s2rNJ7teW2+x7HqttAqk7vpg1yGvMAjkEe1b2o3Tuh3H8Aa"
#         "5jWJAd2X/Wv3CKZ/OVSSaOavncSnP6Gs+/aRnUFqu6lMonwDmqN5IGZccV0ROZq7NLTxhF45xWzZhmXpWPY4MY57etamnu6981m9zWByv7Rd+uifs8fEHV5e"
#         "PsvgbV3yD0P2ORR+rV+Fv7Leizap4nm+yWQmlY20ccTnh3eThTz3OB+NftX+3zr7eHP2JfitrGdpXwVcxAn1lkii/wDZ6/ID9hj4deIvir45tvhz4MtYZ9W1"
#         "/XLDTdPinuPKjaV843Ofur3J7AVzYBRnxVg+Z6R5n+D/AMj0tY5NiGt3yr8f+CewePPhz44H7Qd38PLzwDpela5DdRwf2J4fljlt0fy8gKwkZWJ6n5jySDXe"
#         "fEL4UftTazo0VhqfwsEMMCjEkGiWlu3HcspzXlHjHQdd+Hnx8174Z66lpY6jomszWV4tqhvYo5oWKtsK53jI4YVsX+rzXLhdR+IKEAYKnRJgB+GK/ZcJXoOn"
#         "Ntt3b1TSPhMTRr+0jotEt03/AJ/mcp4osvFfhXUH0jXA0Fwg/eRedG2PY7M8+1fRP/BHAz3H7ZV7qkan/iXeBr+RTjozuiZr5w1+KzN8y2F99qjPLSpatFz9"
#         "D/Ovsb/ghh4Ys9V+P3j/AFloc/Y/BdvCD1wZbo/0FedWf+0Rd/dv6noYWKs7rWx+jem+IdRlv4YCxO5sfpXjPxg8A+EtR/aA8f8Ajbxn8NvD2uy6hYafZ2Fz"
#         "4j8qVLKxhtXLiOF8khpDjcu3DHrXqXxu+Lfwk/Zo8ISfFf4r6jLaaXayiKNLW3Ms1zO4+SGJB952xxkgDqSBXyT4d/b/ANB/aPt/G/xJ1+zPhyPw8kiaFpC3"
#         "G+T7CYiwklcOA0xcAcDaucDPWvneOaKxmTSVKL6XtvufT8KThQziLqNap77bXPqj9inwX4k+F/7NXgr4aa3pAs7ix09y9mJfMFustw8iRhgxyAjL0Jxmuu1+"
#         "LVICZNP0yG4eS5cMs16IFVc9cnOenSvD/wDgmV/wUW8Iftfwn4f+IvDkWi+NdD0xJ7i2t5vMtdStVwpuISTlWA2742zjOQSOB9AaxrVtpWLnV2hhSWZ/JMy5"
#         "ySScDg4OK93AS5acYQWyXz/qx4mIfNUlKXVt/eYtofE8PlsfDmlkMf3gTXkJQcdtnJ9u1bbieC3hmj0S7neUfOlrEG8s4BwxJA68ZHWqY8e6DAqsNSRc9ore"
#         "T+iVZs/F+mas5jsbl5WUZbdbyD9WArucMRu4/mYc9O1kC6lq0Thf+ET1UA92jjx+Pz1f03WZbhWF7YzWm0gKLooC49Rhj+tQCTzxwhOfXinxaXFO4UWe8+yZ"
#         "qHGNve/r8Qu76Fw6zpacS38C+7zAZ/Wq91reiCF5RqtqdiFiPtC84/GnS+HSke+TRPlz/FGKqtpsUakLosIBGPmRamMaL1T/ACE3IY/+kRLOnAkQOBnPUA1V"
#         "lhcHJq3uESJC3BSNQR6VFI6ZxnP410QdiXqVc4GATTlBYfepzqME5piEkHjt3p1X7hMNz8mv+C73jo6B+114b0qMtmP4bWZYBu7X+oN/IiivN/8Agv54gNx+"
#         "3pHYo2fsXgLSYTz0z5sv/tSivwHiPMZwzzERT2l/kfo+U4SnPLaUmt0ejfs8HOtqEPIuRnn3Ffrj8MWkPwd0n/rivb2r8iP2bZwdfAYj/j5Hf3r9h/hLapN8"
#         "HtKAb/linT6V7V17JXPnoJ+0Z8+fts2sj2Nq7sT89fIHiz9mr4UfEzxNaeJvFnhm0uri1t3hEN1AJIJEY5+ZMjkHoQQa+3/21tGVtLtiOMOK+cNL0uI3GGau"
#         "2nRo4iglJXXmcFarUo4huLszzH4D/wDBJL9lH4teKNQ8M654anie4/eLeadevCbTB6xqSygexBqT43a98Mf+CYfx/wBD+Cf7NvwY0LxNbeG9Dx4t1TxFK7al"
#         "dXFw3mfZ0uU/1ARMZARgT1FfQXwm+JUHwNOreL9N00ahq8sXk6PZAZVpj0d/9hTyfXGK8Sf9kzxt8UfF15438eaqZL7Vrx7q+urkkySyOck46+w9MV62VcMY"
#         "fFSdTlUYrZpWbZ1U8biHTtOTlfo3dGT+1p/wU61v42fsreIvhT8Cv2cvEej+KtetVsbm9Op21zFaWDf8fJh8vbI8rKAi/IMAsec4r84/Bfw5eWLYtptZG2Oj"
#         "LhkI42kHkEeh5r9eNL/Ya07wpp8d6LfeZ5EiiI7u3Oeuc8ZNYfx6/YB8FeNLE32kT2+l+LkjzY6wBi31HA4huQOoJ4WX7yHGcjivI4y8PsXjsJ9Yy6pzVIp+"
#         "49n6Po/XfyPp+Gs4wuBr8mJhaEnuunr3XofmNN4QvNHQPHatx3xXW/D7TrkyRzGLAJ6g16be/DTU7S6v9C8TaLLZahp1w1vfWU6fPDKvVT6+oPQggjrVHwto"
#         "9lpdzJbywjAPQ1/NGJxNVOVKrFqSdmnumt0/M/csJgYRcalN3i1dEPji3E/hp7eUAjYcDHTivn7X7dVuGjZR8pIwK+lfEOm/2jCbaD5lwec9a8T8ceCr6z1a"
#         "RvJypJIoyypCLauRm1KckmjhrK0l87dASDmup05tWtol3xvXpP7HH7JXib9qv4+aL8ItFmaztZnN1r+qBcjTtOiwZpv97HyoO7sBX6weLf8Aglb+wN4q0W30"
#         "i0+DM3h97W2WGLUtA124iuXCjAebzGeOWQ9WYpyc9BgV+iZVldfM8K5wtZaa9T8+zPOcLlOIjTqXu9dOnr6n49aPrWUFvckjI716r8HtJ8L6rcJFqDg7m+YB"
#         "utfVHxR/4IZQm4nuvg9+0PCYjk29l4o0Jg4/2TNbOQfr5Y+lcNp//BGb9qnQrmKTS/i54H5b9663l8vl/QfZ/m/SvPzDhLNZ3VKH3Nf5nrZdxnktNp1Ki+af"
#         "+R6L+yT+zN8JfFPx50TV9R0iLU4tKt7jUVsbwCWAyRx/u3ZDw212UjPGcV9vXwuwMvITgYAHQD0HoK8j/Y+/ZQH7L/h67uNe8cS+JfE2qxrFf6qYDFBBAp3C"
#         "3t0JJClgGZ2O5iq8ADFes393vBDNyK+54UynEZNlKo19Zttv57L5JH57xnneGz3OHWw+lNJRXy3fzbMnUbl1QgtzXM6vdtk5NdBqR3AknP41y+skbjzX1cbH"
#         "xtRtGDeXStcHJNRXDlnXn9abdNm5OG70kzAFTnv3NbbGKZtWW4QA9hV+x1BFbAI+lZ1sWa1yh7VWtUuxdklsDPrWLVzRSszx/wD4KveI4tL/AOCfHxIO/a11"
#         "Z2NovPXfexHH5Ia/Nr/gmvoUl/8AEHTp7bSLG/kGvGRbTUdcbTYZBFbs2GuVIaP2I5J4HWvu/wD4LUauumfsGapZGTD6n4p0u3UZ64M0hH/jor4H/Yz8AeGv"
#         "F/hO70/xP8RLHw3CltqF9Bd39v5q3E8MY8q2Vcj55DwD2wazyaCnxfTvtGm3+LX6npYiTXD07budvwTOp8G+EviT8Q/i9rmufCvTbpNVF7cXSx6bfjNvG0jB"
#         "gskrZcdsk5PWuy1H4MftdzsU1jSddcHvcahCf13VwXwZ8L6p4wm1BbLxnomkNbIrO2s6m1sJSSflQqDuxjkdq6LxR4B8V6JIlrJ458PXPmrlWstf3oB7sQAK"
#         "/WsJGgqF/e1bej03PkcT7V1NEtLboxtX8M+N9CnnstdhuInhJE4dlOD9QTn86+3f+CDunR2x+LPilV5M2k2Kt7APKR+tfAetLqFhdTadPcJK8fV4JxIjZ54Y"
#         "HBr9HP8AghB4cu3+BnxA1llx9s8bwRBiOoitB/jXFiatOeIjGKdlq7m2FpzjGUpbvt6o+sPjz8CPAn7SvhS08IfEWF5LWy1AXtsgXchlCFRvTI3DB6Z4Nefe"
#         "Fv8AgnZ8H/Cto+n6Nc2lvBMf30MGhoFk/wB7LHP45Fez6vrP/CPXjWM3hnWLrYqnzrOzDxnIzwSwzj6VVtPHMV9dx2Y8OaxbiQ4Mt1Y7UX6kMcV62HxmLoU+"
#         "WhKy9E/zTOavhMPXneqr/N/ozF+DH7Lvwm+C3jG18aeHIYY7u1jkSP7NpkEAYOu0hig3Y9s816NeaitrHGbfTLi73ZDC3dBt9zvYdfbNZdtM85wDnvipbq/s"
#         "dM8s6hfQQCQ4j8+YLu+mTzXLiHWxNb2lWXNLb+rW7nRh4UsPS5Kasv67kkl/d3Eqonh6+QN/E1xCMf8AkSlxqAb5dGnIHdrmP/4o0yHW9II/dataHPpdJz+t"
#         "X4L1GXcCGHYhs5rFuUOn5/5myuzRsdOsVmt2ub+ARuy+cDIcqOM9O45rvY7X4GQgMNUnfngJFLz+JIrzeO+XHMR/76FMlvEx8oxn1NebiMJPEtXnKNuzS+/R"
#         "mtOqqfRP1O+8W6j8J4dHX+wjcfaPNA/fZAK456tXG3Oq6ATuWI/hIP8AGsW9SG7j2zwxuucgOoIFZslhpG/H9n2h/wC2a5rowuXQows5yfqyaldzd7JFvVrp"
#         "LnVJDbR/uyq7Tnnp0qmwZeWp9pHb2++O3iSNSwIVRgdqnEYkHJFekrQVjnlrqUnkOPvU1JDsYj0PWrU9uv8AdFV9qRwyH/ZP8qKrTp6BTvzH4P8A/BdjWGvv"
#         "+CkXiy1jmz9h0TRbdgP4SNOgYj82ormv+Cymo/2r/wAFLPipMpz5WsQW/X/nnaQR/wDstFfy/wAQVXUz3EyX88vzZ+tZVFQyyiv7sfyR9H/s9TeTr4wf+Xkf"
#         "zr9i/ghfPN8GtJOf+WS/yr8cPgCAuuqWz/x8j+dfsh8BoYZvgppBVDzAv8q+5TTpK58dHSqzy/8AbQk3eHYpWfowrwb4Y/DPxj8TLxzoFiy2cL7bi+ZflQ/3"
#         "R/eb27d6+pvjN8Grj4vahZaJPfPa6dHIH1G4Q/PsH8Cf7TdM9hz1xXeeC/B3hbwbpFt4f0G0t7OytYwkFvCAAo9fcnuTyTX0WV4dOkpz2/M5Z4WVbEOUtjwj"
#         "wp+y7fWyK81u6qB80xI3H1OT/wDWr0Lwt+zrpMOP3cMhJ5NzqrDP/AYwP5161a2XhW4Yfa4Y5znpM2R+Vb9laaTb2Ql0+yskBYRoI4lzuJwMc9a+gqZvWhBQ"
#         "grLy0O6lhKcTx7Wfg7rmhWCa3p+jG90uzSQy2mnys8qucfv41c/PtHGM564zXN3Xw80Xxr4YXV9H1GK7spmIjuUH+rkHBVgeUYd1NfUesXAsLIfYIi/kLhUQ"
#         "8nA7e/6V4N448JXHhjxRN8SfAFu8cGonHiLQgm2K7B6zIvRZB6jmt8szbEYh2k7Po+j8n2b6Pbo+6qrQhB6Hxn+2F+zFqOrabc+PfDuliXXtItj/AGnbwrl9"
#         "RskH3gP4pYhyO7Jkdq+FfEarbX32u2kVo3wwZehB7/Sv2R8S+FjqjJqmn3ztJGPMspW6ug52Ef316YPUZr8+P27P2Xrf4YeKP+Fg+F7AJ4b8QXTERQrldNvj"
#         "8zweyPy8f1K+lfi/jBwjzS/t7Bx3sqyS+Sn+kvk+5+p8AcQNx/svEPzpt/jH9Y/Ndj5yi1iAEbg34Gub8a/YZXMr424JZie3XNbt1Y2+nRMZVbAPB9a90/4J"
#         "z/sX2f7X3xrj1X4gh7bwJ4ZlSfWJmXA1K6HzQaenruI3SY6Ip7kV+NZJluIzPHRo0Fdv8F1b9D7bOMxo4HCSq1Xovx8vmfUf/BK/9lg/Ar9nv/hZGv6Z5Xib"
#         "4grFe3IkXElrpq82sHPTf/rmHfMdfTAglU4cVseI9Cv/AAvdJbXYj8mRAbWaADynQDjZjgADA29gAKzDPGzckV/QOCwtPAYWFCmtIr/h38z+dcwxVXG4ydap"
#         "vJ39Oy+RC8a87vzAqN4U254qaaQckHiqc9yfu54rr3OJ2Q24dUUkADisi/uUGScVbvLkgEA8fWsTVboKCQeKpLUzlLQoardDBXdx3rltYusZJOc+9amqXpYN"
#         "j+dc3q10pViTXTBWOWbMu4uSLrJPepi4dlB6Vk3F4ouc7+/FWkunJU1oZJ3OptFUWww+OKI0kDEhfoaq2FwzWyknFLcax5AKg/jms7O5q7I+MP8Agu14gNn+"
#         "zD4W0GSTBvvGwfbnqIrZj/7Ur49/Zrt/AD/Dtj478R3emoulXM+nG0t/Mae6Lfu4z/dU8kmvon/gvP4nW48IfDbw8X5fUtRumXPYJCg/ka+X/A2nCLwRpkIO"
#         "PL09GI+ozU8Pc/8ArTXmvs00vvaZ6ON5VkFKL+1Nv7k0dT4A8D3vijSby5s/HOmaWYZ8PBqF7HCZflzld3J9KrXfg64ZzHL4406YKxyBc8Z/LBqXwp/wgsWn"
#         "M3iGG9e685v9QybNvbrzmq2o/wDCORyZs7meQEnh41BH5Gv0jloOhFu1/wDE/wAj5xzn7R2/JESwJplw1rJeJKq/xRPlTX6v/wDBFVLDSv2OrzUoyA2oePNR"
#         "kJ9Qiqgr8m4orWaVUhDYJAwR71+vf/BI/wAGnT/2D/Cl2Tg3+qapdkDuGucA/kKxjGMqvvbGtJ9Vue8+Jr74iyavI3h6XRJbJgvlpeCYSLxzkocHnpxVrw+P"
#         "EDhh4ggsB02fYjIee+d/aotS0DWYpo50+JUOlrIxIhu9PtZN3PAUvhsCt3w5baLYwOninxTZ6o5I8t0ijt9g9MRnDfU16cqkIU0oq/onf/L8SFBuWpd0tbKM"
#         "5KIMjnpTtafWWdBoGn6JOpT95/ak0qMD7bFII+tRSt4ZGW002wb+HbPk/wA+tZ2q3d40saWeqW0PB3xz2/mM/pj51x+tc6p+0lf8/wDgGjlyqxbtpfGSFRd+"
#         "GvDYQOPMW2vnBx6gtFj86uXP21rkRwWiuhP3hdJx+FYCSSiXbebAqgESJYn5vUY3EirFvq+kwQm1aaQ88sbWUfyXFX7Bx1Sv8n/mQ5p6G3/Zd7vGZYwD1JnH"
#         "+Nd7o2h/BWTT4Bq+ook/lr5wDXGN/foPX0ry2PWtKQbYruReeojkH8xRJq2kt11Ec92kYfzrkxGDrYlJc8o2/l0+/cqnVjTd7J+p6zq/h/4DPpeLHVYRP5i5"
#         "3C4J29xzx6VzN14X+DUo/fanEPTYkh9PyrhJL/SGO1dWQ56AXNQTPFIuyG/b2xIDipoZXVpK3t5/N/8AALnilJ/AjpdM8O+GYNQnTTdgjaUlGYfeXgA8njiq"
#         "+vWVtb3hitGyu3nB4zWGLq+t4gkWoyDHQ4HNQyXuryHJ1V/xjU13ww9Tn5nO/qYSqJxtYvzZiU5I6Vnyz7o2XGSVxSCfUmP+kXwdc8gxAZ/KnQLHJdRxbQd0"
#         "ij8yK3dO0dSU+VXP53v+Cmmrf8JH/wAFBvjHqSyZA8f6hCD/ANc5TH/7LRXLftlav/b/AO198VNa37hdfETWZQc9QbyUiiv5SzJ8+ZVpd5y/Nn6/hY8mFpx7"
#         "RX5H2T8BNSQa0Ax6XHP51+z37Oeq6dD8BtLv7yVY4orMPI7dAAK/GD4EaC51olX/AOWwPJ96/SvxT8Rr3wV+zPovha1nMUl1YpNMScER/wAI/Hr9K/UsrwM8"
#         "fVjS2119D4V1FCo35HbePf2j9OGoPZ6ZOqRBiFw3v1+tZOmfG5Lo5/tEZ6/e6/SvjjW/H+rPfxzm/P70lgd38OcZre8OfEqLSWju7+diWI2jdk/gP84r9Qo5"
#         "dhqVNQitEc6rTe59g6d8WNVuJNkMjBf7xbge+a7nwN411NfGelWOrahJEknmT77jdHAqovLGRyFBBIr5K8G/tfeCptYtvBei2siTzMBLrE0YwnTP2ZHGHYc/"
#         "vGGzggA4zXp3w61KDVv2oPD+geKfEV34g07xJpGoaSF8TXAuow0kQMcgi4jTO0AgD1rnr0F7KbUdEnr8jppS95XfY+nbjRNb1i4bS9XvZ9PvLkFrPUbe4Iiu"
#         "QeQUcEruHHHRhXgv7Unw/wD2rPhNoc/7Qf7PN9Jfat4aVn8aeAroGS31u0Tl54oySVmCjd8vLD3FR6H4U+JPgCK81D9lbxzPoN9p87R6z8NfEExvNGuZE4Pk"
#         "CQlrfOOMHHPUV1Xgr9tLxb8QrSVNK8Evpvjrw6P+J94FvifMurdfvSWrHmQDkgHJAyDkVyUqWOpTvS5ZR6p6fetbRfRptJ2d1sdsnScbO9yb9kX9oz4Fftp/"
#         "CpfiD8O3FveRgJr3h64f97ZT46HvtJztcfQ0vxe+DPgDxL4Y1PwB4stjd+HtbhaCUn/WW79Vcf3ZI2wyn2xXwn+0Pf3P7An7U2kf8FA/2Z7Wf/hVXj3UzaeN"
#         "fD0KlV0fUWOZ7SWPpGH5kiJ4yGAr9DtO1jw98VfBen/ErwjqKX2i69ZR3EcsbZDxuMhvZlPBqsZgaWsZtujUTTjLWz2lB+a/H8Qo16lNqUNJx1TX4NH5A/tK"
#         "/BHxJ8FvFuqfD7xHte6sJN1vdouI7yA5Mdwn+y4/JgRXoX/BJ39qh08SfET9kPU5Db6hpjjxB4YkiO15kWNDcID3dSVlX2Uivsn9sX9lCP4yeBpPstssmt6J"
#         "DJcaJOB81xB1ltW9em5fRgPWvzO1vSYP2Uf2vvhR+0zaMYLf/hIk0nxCQcebazfJ83/AWZT/APWr8FwGBhwDx/Tob0KztB+T+y/OL/Tufp2Nry4q4VliI/xK"
#         "VnNee115P8NV0P2N+Gvxb0zxx4WfTvFEimJpBHciPrbzModJY/QMCSB/vCk1TTJ9GvXsZ2Vyh+WRPuyKeQw9iOa8lvtPfwX4klt9JuP9E1W2mtYwrfKssbGa"
#         "Bh9QWA9jXofgfxtD8Qvh5Bqe8fbdPQrKueTGD8w/4CefpX7TneTwlh3iqC23Xkfks7SWu6Lc0zgHJ7VQuLkYJP480XN0xB5PPoazru5c5x2r41JnO2gvbwAE"
#         "BqwdUumOctx9atX1y4Vic1g6leFQSWrSK1MJMztVu3yQpx+Nc1q95uB+bpWlqt8gBH9a5rV70LkD+dbpHNNpoz577bcnL96tw3wJUZ4+tYF3c5kLE459aniu"
#         "/kUls/jVKxkdvY6kPI2jPTsar3UvnSZ8w9fWsmx1LEGGfoPWlGsRjJ46+tJWTG2z87f+C5+rPcfE7wD4cjcnyPDdzcFc95Llhn8lryvS7B7bQ7aHcQEtY1xn"
#         "0UV1H/BYzxKmvftaaTpMcgb7D4VsoSufumR2k/8AZq5+aYi2EajG1FH6UuGIwnm+OqPpyL8H/ketmfNHK8JBf3n+K/zLWn67/ZOnf2cNGsZVLEmWa3DOc+9U"
#         "77Ube6AH2OGIA5/dJioJWmZcF+KhMDscc/jX3ftanKo9D53kje7LFtcxJOhDYwwNftN/wTa0240r9hX4YWkcmDN4dNyR/wBdZnavxReBoYJJjgFYnbj2Umv3"
#         "c/ZA0CLwv+yx8NdCICG28DacGX0JjLH/ANCq6Dk5am1NJJ2Ow1u01ae+jJ8JJqEaoMTm4iVlPph1JrsPAfge18Zlor22EEqLnyndWZvoUx0965y61DQoNYM1"
#         "5qliXBVPs0+/cPxHFel/D/U/Dl2VtL21EqFfkW21DBB7d84q8wrVqWFvBNPuv+CzWjGDnaTOf8R/Cqx8LAXjQAOZQieYpyOM7gSelchq114b0zUNuo6jZRzq"
#         "AVNwhLKO2G2nFdb8Q9bkimktLVpxELrCrPMXKcdMmuSl1uy8z7Nd39skmM7JZkU4+hNaYH6zOip1Xe/9eZFZ01O0UQHXfDwCzNrungP91hegZ/Onf2/obnEG"
#         "t2TeyXsZz+TVKV0y6TBltHHb94h/rUf9g6HL85sbRv8AgCH+Vd6dPrcw94la7Z0DRPuB7h8j9DUaG9kDOkRYdz/9akOi6dHgxWcY/wB1f8KY4trblpig6YJN"
#         "NKL+ETT6iXENy0YSONNw5+Y1U8m/Eu6WwtsdyWOatLLGuWifIPvSSTb1wTWiuiGhsCRQDKxKhPUIOKmDRvximIoIySM9smlUMvJ4+lJtCSYkqKCMDqfWo4Mx"
#         "X8UrdFmVj9Ac/wBKkdyTycVkeLdbXQfDGq62zf8AHjpV3cZz/wA87eR//ZaV7Rdy7Nqx/M78UNYj8SfE/wAS+ISxf7d4gvLgMe++Z2/rRWHI0lzczXBJJeZm"
#         "Jz6nNFfyTUbqVHK+7ufsqXKkux+oP7Inw48ReKPifa6DqlhNDZRyG41Kd0IEdvH8z8+p4Ue7V71+1r8Y9UvtM8uxXyIpJhFEkfASNQAFX6KMfia+nf8Agov8"
#         "UfA3w0aw+G/gXQbCzuJbc3epyWdsiPtJ2xxkqM8/ex9K/P39orxdczw6ZppYl95eQA55OD/I1/RfD2AWFy328t5beh+c1V++5UyS8vJPtlhal8sunRbhnPJO"
#         "fzpnjHWpTeWlpo+sTRC33R6iYUwGJABhDHkkA/PjjnFYtxql8uoRS2agyrbRLCZCNoY8Bmz1AALH6VZklm1K+EUlw0u3hZG4Lf7R9yefxr6Va3Qo6JXH6rcy"
#         "W3jDTNXS5IMKRqpDcKo6Aewr6u0zxMukDwd8VbSctLoWtWtzIwPJj3BX7+hNfIXiJpg6gNzHwCRXuHwD8ZS+MPBNx4K1K45e3aNMnvjj9adOXvuD2f8ATG9k"
#         "0fo38QbDTfD/AMSP+E50JE8rUkSaZFbO5XAbnB5HNV/jB8B/Bfx30qz8YeEtZOgeM9JxNouvWbbJEkHIRyOqnuDXH6DfazqPwd8E+OsmVJ9GS1vm6/vYvkOf"
#         "yr0DwNbxX9stxZSGNsdA3FfOShOjThOM7ShdX9NLNdUerFqTtbfU+dvEfg/Rfijp/ij4UfH7w9DDc+I7I2HxD0i2QLHfxf8ALHWbReizQPtkOOwb1rzj/glN"
#         "8UPGP7MvxD8ef8E6P2hNSFxceC7lr3w/ek5W70yQ/wCui9Y2VklGOmW9K+vvj18BX+KWhRa5otwdP8T6Q3n6RqkQ+bcOsbf3kYcFT618O/trS6z4T1P4a/t6"
#         "aVops/Enwt8RR+FfinpaDAuNHuWIjlPrHhnUZ4GcV62Gq4fMaDp6e9o1/LJL3WvJ/CvkuiM7Spy1PvLxx4X1q0sZ7jT5mZrbEkMqc5Xqrj1GOtflZ/wWs+A2"
#         "pWnwN1L4o+FbRo7D+1Yr14ol/wCPC8VsyL7I4+dD67h6V+nnwF+MWn6/ot58OLrUFu7vw/cR29rM7Za50+eLzrGY+u6JthPqlcN8bfgn4Y+LfhjxL8EvH1kZ"
#         "NC8V6ZLbSvtyURwQkq+jxvg+vFfE8R8P/wCsGAeHqaVaTU6cvNa/dJaP18j2cpzWplWIc46wnFxmu6f6p6r0PBP2SfiFqX7Sf7HvgT4t2Evm3Vz4fhNwwbJS"
#         "/sj5Uqn3YKD/AMDFdx8HvE974Z1vxNo9qB5ls66haRN0eFuXXHfKswr5r/4Iw3Xjb9nPxN8Wf+Cf/wAYIWTWfAPiVdV0xWBC3FpPiGWaPPWN/wDR5Rjsx96+"
#         "gPiDrEHgD4z6N4lSIpZ6kslhdZ4HUhQfwP6V9rw5jKma5NBVYatWkv70dJL70zxcbTjRxMlF6dPR6o9Y1ea30y7e0Vy8ZVZLaQn78LqHjb8VI/HNZV1qUTE/"
#         "MBXX/s/6d4Q+Ln2PwB4gvhHrNjbTRWi55mgik+UfXa4x6gH0r12P9kXwzGdzozV+d5tTjlmNlRq6dvNdGcywtaor09UfMOoXiMpCEnPoKxbuxvr07bWzmf0C"
#         "xmvsvT/2YfB9qRusFJHqtdDpnwX8J6UoKaOjEf7AryXmFGOxay6tLdnwDdfDrxrfZNn4bvHyeMRGs26+BfxbvW/0fwddnPTIxX6TW/hrQ7BQF0KLj/YFNvZN"
#         "Nt4z5WixA44wgqP7TnfSI3lMLayPzD1z9nr4u6ZbG7vPCkqKBnnrXJ3GjeJtPcxXWiXKleD8hxX6V+P5rrULdreHRo2Ug/wV4z4y+G11qFtMsHhpDI2cEJ3r"
#         "spYrnV5HJVwCh8LufH0Y8QSwmK00ed29AlV18PfEucMY/B14V6giI19H+GPhR410nV/OuPC7GPfn7ueK9y8KS6Pa6clpqPgseZt2k+V3qqmMjT+HUilgXU+J"
#         "2P5uf+Cj1vqF/wDt563pOpQvDNZyadayRSDBQrBHkH9a6W90HRrXwomrJrcb3j3XltZg5ITH3q1f29dd+GfjL/gr18QPE3xSlv7HwivxLeHW5dKjDXENpEfL"
#         "cxjuwC8CvR9YT/gjjqHnf2D+1b8V9LwzCFL3wdFOCOcc/lXVwjicDQeLq16kYynPTmlZ6fpqdmdYfEVYYenTjJqMeib7dvQ8KneNVwDVVp1TkDvXvWqfBf8A"
#         "4Jx3+k/2l4S/4KVRK/2V5hZ6p4MdZNwViIvlwN5IAHbJ61D4V/Y0+EHjvS/C2p+Dv28vhu8nia2kkksNWElrPpMiLuMV2C21GOcAqSCa+5hUjiJWpSi/SSf9"
#         "bf1dHgSw7oq9RNeqa/Q8Ev7uWS0lhSMkvGUUAdS3yj+dfvX8NrPUNI8BeHdIIZRZ+HrCHGP7tulflLqH/BOf4laZd3Vx4Y+K3w68SwaOILu5Ol+KI0M6CVW2"
#         "Rbz87kKRgdM1+gGp/wDBSbwV4U8L3PiDxT+zd45sNN0iyjOpahb3VhdR26qqpuOyTOM4/OvXwGAzCPPN0+ZWV9Vp179jkljMFdQ9ok77X16Ht32vxU9/KrWG"
#         "nSQeYDC7yuHI9D71rQBYwJEXa3op5z9a+U9N/wCCx/7FmsMBLrviXT93/P14cLAf98SGup0X/gp3+xLqwz/wvi1tfa+0m6ix+SNXZyynG6X3amjdv+GZ9FGS"
#         "SdAskjH5s8nNRtBbZzJaxufV0B/nXkmk/t0/sga2gOm/tL+D2LdBNqLwn/yIgrf0/wDaO+A2sqH0r45+DbgN08vxTajP/fTg1kqc+pDnc7ib+znj8uXTLdh6"
#         "GFarix0xs50e3jA6bUHNZOn+PfBGrsBpnjrQLj0EHiC0fP5S1s2rfbE8yCSOcHo0MySf+gE07Ritxc/M7DHsdNcbVs09sHFNWzgTPkoFz7mrL21zFybGb6+Q"
#         "3+FRNKR95GHPdCKabezLsIlqETEZUZ684ppSRB8qqfxpTcx5wJhn3akSaNzguD9DVaisOUjjLc4p4kfoD+FIhjzxz71KsSuvBNQ3YLELjLc157+1Zq7eHP2Y"
#         "viT4kik2NY/D/WpkfPQiwmx+pFd7fg25DM6qD0LuF/ma8K/4KPeI5tA/YO+Lt/vK/wDFC3UO7/rq0cOP/ImK5Mwm6WCqzXSMn+DN8NHnrwj3aX4n89lnbM0O"
#         "4jr/AICin2Nw0cO1vX+gor+V1KlY/WpRqc2h+yv7V3xJu/FPi1fE2tai01xf6jbpI7nogA+WvFvjTqlk+vySM/C3rDOegwP6CrX7Ret3Or6RLrltPwmr71we"
#         "gDcf0riviTdi7tlvWkz5xikznqGU5/QV/U9ZqjRdNLSKVj85pRbakzqpdehj1IxTW48mOzjjjweWuJADn6KnH1atOzmgi1VVVRworg9Pma4vdMtd5bMKSuSf"
#         "vFuc/liu7toAuqAvxlBjFFKo5tvzKlG2hU8X3arISgySO1Xvg/43uPDHiKOdXIUuM81W8T2DSxmUDiuZs7k2d0JMYw1E5uFZMaSsfrR+yJ4+07xh+zXe6PfF"
#         "Wh0rWSST/wAs0mXcD7DOa6jRJL7w9fmTTb3zICeFVs4r5r/4JG/E3QfEXjjVPgt4lu08jxRorxRo7f8ALeL5kI98V6z47v8AxH8CPG8ul6pI81nHKRG7/wB3"
#         "NcDpwljatFLf3ku6e/4pndTlL2EZdtP6+R794K8ey6jdPo8kY+1RpvjjP/LQDrivMf2hvgJ4X+L1pra2VukmieMNGn0HxVZ7fmiLgmGVh2aOUKQfQ1saF4m0"
#         "Dx14etvHHgS/RNW01hIIlP3sdVI9DXM/HX4s6n8Nr+y/aI8D25l0bUCtl4z0R+kEvaTHbPY+oFcNDC1I4z9yuWT0s9Pe3S8r7xfdWN5VU6fvbfp/W58bfs7/"
#         "ABZ+Ingj40+G/At5K39v/wDCpb7R5beU4+06jo12xhB9yo2+uGr7Z8BfEbSvj38JtM+LPhaMBbtfNNuSC1rcqP31u39PXivgn9vrxjp/wo/ba+Ef7QngI40v"
#         "Wtae8TAwri48sTqcf7SDI/2q9b/ZC+Mb/BL9rPxj+zLqc+3QPE17/aPh0ucLG8w82Ir6A5eM/QV9PiMKsTh/awjaaXNbyTfMvkrfc0csajhLlb0f9I679p/4"
#         "Waf4K/aB+Hv7cmkQpbjTU/4Rn4hugwbzw/eHy1nbHV7SZlfJ/gJ9BXVftL/BHUtd8C38kcOL7Tm+0xhOf3sR+fb7HBI9Qa734h6DF4x8Da/8NNe03zrTU9Lu"
#         "UiRl6xyRskifVTz9VFcn+zJ8WtU+If7JXgHxr4lX7TfTeGI7XVZXOTPLaySWUjn1LCBWPuTXkYV1cHX5qK+J3+f/AAbO5vNRqU7S6HAeANd1vw58QvBfxG0O"
#         "8KNqGiShnVsfv4ZQ36hjX6Y/CLxHYfFfwDZ+MtMC5lUx3kPeGZfvKf5j2Nfkv8QvGdx8KtOv7G3iLL4V8RNNYhu9ndodv4BgV/Cvp79jP9p6+j02WPTNQkWH"
#         "UoVleBG48wDOR74OPeuPjTJMRmeXLEQXvQ281vb7rNBga8KVWz2Z92/2JDGMyIKY2n6emTLIoHuRXzHq/wC2T4XCv5nj62XaSGH2pcqRnIIzwc1yGtftsfD2"
#         "Lcbn4kRj123Ir8ejgK/VnqSxlGOx9hT2/h4A77qMH3YVnXlr4VbPmXcXP+0K+JdW/bx+EVuDv+I24+izVzOp/wDBRH4SW7FR4tnl/wB1zWqwE/5jF46n2Pum"
#         "+0zwS3W6i/76FUZNI8DKuTNEfyr4Rm/4KT/CmAnbdXMvp941Q1D/AIKj+ArZCtnpd0//AGzNX9UqL7Rm8XRPvWW38CxfdaLPsBVG8m8KwMJIkjIVgeg7Gvz3"
#         "13/grX4d0aAznw5c7R3MRrmLz/gsxaXKeXp3hSZs8A7MZqlhpJ6sn63StsfLv7dX/BCD9tfx1+1F4/8Ai18G9T8J+IND8U+J7zV9PE2sm1uYknkaTynRlI3L"
#         "nbkHBxmvmDxh/wAEdf8Agpl4QlcXP7MeoX6Ifv6TqlvOG9x8wJr9SbP/AIKRfEHxFAL7TfCaKjdDIeakT9vD4uStmPQrSP8AE0p5NRqS5k2m+z/zFHOeRctk"
#         "7eX+R+Mviz9in9r7wOXXxl+zB43sgn33Ph6SRR/wKMNXnGteGNQ0C8Njrmk3FjcL963vbRoXH/AXANfvDq/7fXxusNLe5jhswAOVbJB/A187/HLxJ4c/au1m"
#         "z1/4teAtDvZ9PY+S32BQTnqCQBn8axeQylpGWvn/AMAv+3qcd4/d/wAE/JtTdxAfZrqYYP8ABKwx+RqeHxH4ss42t7bxHqEcb8PGt3Jtb6jOD+NfpLrX7Ln7"
#         "L/iKHZffBLRkIH37RGhP/jprlNU/YD/ZX1NG+zeFdTsW7Naau4x+BzT/ALDzSD/dVfubRK4hy+X8SD+5P9T4S0/x74zsWBj16U4/vYP8614vjP44iiaE6pGw"
#         "b726Bea+pdd/4JqfBy4ydE8feJbPJ6O0UoH5iuR1f/gmShuD/YPxvZE7C+0XcR+KMK3h/rfhFanVnbyn/mxfXeG8Q7zUfnD/ACR4Qvxj8VKoDpaSAD+OzQ/z"
#         "FTW/xl1iaRYH8O6bM7HCqNNO5vYBOTXudn/wSY+Mus2ZuvC3xZ8LXeOi3cU1uT/MVP4N/wCCXf7d/gnxTZ+Nfh5o3hjUr7SrgS2r2utI43YxykqAEEHoa0jn"
#         "XGtBq9Wol8pf5mqo8O1V7ig39x4pafG17dvLl8L2EcgbaQs8kRB9MZBBrWtP2iNTtMfZLC5hPY2niKWM/rXuPjH4E/8ABRa68PX3wz8Ufsj297PqGmS2oudN"
#         "0yCWYRs24uhRuXHZuorwrX/2Rf2ovC5Ya9+zb45tivDbvDU7AfigNdUuNOLqFoqu2vOnFfnFihk+UVVdxS9Jt/k0b+j/ALZHxQ0hw2l+K/G1qV6fY/FTHH5s"
#         "K7TQP+Ci/wAfdPUBfjV8T7YDps1TzQP/AB+vnjXvA/jnwwf+Kk8B61p2WwP7R0aeDJ9MugGayi00P+sikTHZlYVVPxF4opv35xl6wX6WCXDWVTWkWvST/W59"
#         "qeD/APgq38fdM1OH+2P2mfHaWag+YlzoyzseOPvA9+tdNbf8FhfjnbS5T9oy1lXd8v8AafhNA2Pf93XwKupSQjK3jr9JSP61JHrV4TiPUJSPaTNelS8Us3gr"
#         "ToUX/wBuSv8A+lnHLhHBt3jUmvnH/wCQP0dX/gsZ8W7LTLW90z49eANUuXP+lWeoeGli8oezALurpNB/4LJ/H1ry3tV1D4Q6j5rAZVpIQOnUiQYr8wTfXcxx"
#         "JKHH+2in+lQTRW5H73T7Vv8Aetlroj4o1W71MFTfo5L/AOSMf9UUlaGIkvVRf5cp+t0//BXX4p3kqWfiL4BfDXXBEQ6Na6vcMoPHIKynmuG/bw/4KU+PvjX+"
#         "xR468A3/AOzzo+iWutW1lZT6xaa3PJ5ObuGXCxuMMSIiMZ4BJr8x45bWA5hs4UP/AEzDL/I1Ylv/AO0LT+zr2Wd7fcG+zm+lCEjvtzjPvV47xGy3HZdWw/1F"
#         "xnOMopqq2k2rXtyq9u3UeG4Zx2HxFOp9ZUlGSbXJa6TTtfm0OfijTBwR1ordg0jw3tONMk69r1hRX5B9V/r+kfa+2XmfoP4mt49W+Hl+sjbv9Llxn1zkV5XJ"
#         "rdxqukqslwGbTojFMrt0TBCn3JLfpXf3viS2sNLg8OXMbA6jLK8c2eAwI+X8a8n8SWy6B4mTz32WupK1vJzgBicqfwYYr+mMwnZppeTPgqSTPR/DBSfxHpyh"
#         "cj7DD/6AK7xJS+tLycbcYNcP8MLWW4v7K6kBJj0+MMcdwMf0ruHXytSR2J+aunDRtSTfcibTkXtVt/tVqADzXF63pkySsYxjnJIr0F1iktsOvGK57W7QFSU7"
#         "d8VtiKfMrkK6NL9mz4max8H/AIsaF490y5dJNM1KKYlT1QMAw/75zX7KfE34c+Ev2jfhta+MdKdHe8skuI2QjOGUEV+H+mXYgvhGeMN1Nfqf/wAE5/jBq3ib"
#         "9nOzW0vjcXPhu5axvIy2SYT8yE/hxXi4+jWUIV6LtKD/AAfR/M7cJNXdOS0ZwNsPGf7NnjYTje1kJv3in7pGe9fQQ0TwJ8Y/A134j0d0n0fW7E2niTT15MBY"
#         "YWYD1VsHNa/xQ+FehfFnQZL+1hUvKn7yMDlTXz54d0z4p/ss+NV1nTHkuNIlfbcW0oJjkjPVWH0/KtvarMaalCXLVXTv5f5PozTkdB6q8X+B8g/tpeEdUi+B"
#         "kvgbxKAda+EfjuJ4pz1l026OwOD/AHQdrZ96tftB+L4YLH4VftQeGXZjJa/Ybq4j7tE4lj59gzr/AMBNfUH7dfwB0H47/BbxR8WfhHGSNZ8G3lhf2u7MlrdR"
#         "AXFuj+qlkYI3vivnT9nT4cwfHT/gl2kFkPtN7odzNe2a9WHlvvZR77Hbj2r28NjIVlGb0d9V2b0afz1/4BhOlypry/4b8D9B/D/jTTviR8M9H+JWhgGW4sY7"
#         "ptgyCWXbJ+v6VzVp4ftfBui6d4C8KfD3T9M8LWWjj+zLrTpiCtw8sjzxSwnhdzSGRXU4JJB7Vx//AATH8c6XrPwGs9C1OcMdLu2tZdx+6jD5T9P/AK9fRc/h"
#         "PSrB30a6jH2WbPkMefKJ/hz/AHT+lfP16kMDi5U2no7r0/4F/wAWdcVKcE+58Tftf+Civhy+1iCA7LzSbixnz2kQGeBv++o2X/gXvWV+xB4+06z02zt2m2tA"
#         "V2nPOOo/nX1B8b/hp4d1Lwdqek+IZPLgRBJc3BXOxFOfNx3wucj2r5N/aL+Atp+wp4u8KJ4R+Ib+KvDfivw9HqOjeIlgSOO7KkLL5Ww4aL5o3VjztfnkV7uG"
#         "zLCYvlwcnaU78u+tld67bdDmlRnTvUWy3+Z2f7ZX7MmkXniE/GzwCGisNblUa5aW7ELbXpGPNAHRJcc+jg/3q8Nn+B6yDMgdvcsa+q/gD8StL+Jfhx/D+ux+"
#         "dY30BguoCeSjenoQQCPQgGqviH4P3HhXXbnw9eASNbviOYDiWMjKOPqpB+ua/Ps/yf8As7FO2zM5NyjzRPlb/hQ8AOVsyf1py/BOOIZFn/47X1APh9GBxBj/"
#         "AIDTJPh/CFObYflXz3LEzfMfM8XwmER/48z/AN80y5+HHlKR9m/SvpSbwNbhDmEH6isTV/BVvyfL/SnaApcyPkn40+F20rw4ZfIx1ycV5HpRTzYl2gZYdvev"
#         "qn9qPw3BZeCpGCAcnnFfL2n2SrNEVJ+8OlYVY+8ioPufQHw+ggXw7ASo5Xnit0oi8KFFYPgxWj8OwBc42jtWoJyoz/Ou6KVkcEr3M/x3uXw5Owft2rgPCTS+"
#         "S5ZyfmrtfHl4T4flXcPfFcp4NETWJJxkt2FNW9oiXfkZqREjJB/M0kofacDr3FTAxr90/pWr4ag0q5lKXrgAjqa6ovU5ZK6OZZplXlD9RTVfgb4z+NemQ+C/"
#         "Dt0N8VwpB96ZffD7QY1JEy5+tbcxgqcu5d+GEUMHhppwDuIziu/+D+oT/aJiIgQGPaub8KaRb2Pht44TnC8Vv/CMyL57HH3j0Nc1VxO+gmmkdjrcZvmEqyPF"
#         "Kn3JIZCjL9COlZtrf+L9Jj+z23i7UzHn7r3jt/M1eubhdxwT17Gs6+vyDhTwPSsE0tkderPA/wDgqTZ33iX9i7WrjUryeaTTtd0y6ikkk+ZT9oVDz16Ma/KX"
#         "Q38UWmtXOk6leXLxjJt2k+YHnsT7V+tn7fzDUv2M/HUJAPk2VvOPbZcRt/Svy81exs9UgKXMlwpgLNALVgD5n8JOewr5TO4f7WpLsvzZ9Lk8/wDZZR83+SML"
#         "UIr9kO1o2P8AtwKam+HnhjRfEmkXE+v6bDNNFesm8LsO3AIHH41Zu5oooQJMFggDH1OBmj4aXkCSapaiXAW7R8Z7Ff8A61eSoxdWNz0m5ezdj6A/Ye/Y8/Z+"
#         "+NnjnxT8KPjnB4j0/Vf7Lt9d8GX2jasIVutNZmjlUowKuUfAz1+Vwele56n/AMEVf2bb9y2jfHHx1ZeizwWc6j/x0GvMvC3iO98E/CP4TftS6Wkjx/D7xHqW"
#         "h+KzAMudFu5AS7AclYnlY+2/NfXVl8Ro76CK903UluLeeNZIJ4nysiMMq6nuCDmvoMBl+CrU3CpBXWvXZ6r9V8jxcbjsVRqKUJaPT5rf8LP5nzR4k/4Ia+HZ"
#         "AD4S/aonQnqNU8Khv1jYVyGq/wDBED4x28hGgfH7wher/Abqwubcn6jnFfatt47mVwWlJz6nrWrafEUgjdOB+NdMsiy9v4X97/zMI5zjUtZL7l/kfn83/BFf"
#         "9ryFilr4w+H8yZ4c65KufwKUV+ikPxGtxGM3H60VS4fy+20vvH/bmL8vuPz0+Kd3dW3hmy1u3Yl7G9JPsCf8R+tc141uYPGXhKV7NhuZPOtnB5RxyR7c123i"
#         "zTRcQXehXGCshYqPevHmvbzwZqMlnOrNbs3K9h7iv07MasoT974WrHLh4przPdv2ftYj1/wHYayD+/dTDdKP4HjO0j+v4132pRBJ4HJ6nvXjf7NOvW8E2qaJ"
#         "bsPLklW8twp/vfK/6gfnXserzborWZ8fM1etgKqq4OEnvt9xlWhy1WkbUUDSQhl5AHSq15pzzQN+4PscVZs7owQK2BjFaNu8N1GMAD1r0mosw1R5drmmyWl3"
#         "vckc+lfYX/BID4v2fhr433Pwu1WfFl4p09oUVjx9oT5kP1IyK+bfG3hpnt2uBEeBnis/4N+Prr4VfE7RfGthO0c2l6jFOpU84Vhn9M152Ioc1OdJ7ST/AOB+"
#         "JrTk4zUux+y+ux654Jvm1DRmZoCx3xmnx3nhL4raVJomrwRxzSJgqQOtX9L8X6Z460DT9eswr2usWMdzbuBwd6g4/OuK8S+GNQ0DVxqmnStEVbPFfOUIKrpP"
#         "3ZrZnrScoq61Rwy+C/Fn7P3jSaH7M994a1JvKvrZhuVoyehHtk814d+y58Prb9mn46/Ez9l+Fh/YLayNb8L+Z91tPv0MiKPVVffF+Ar7g8M6zoXjjSP7G15Y"
#         "/tO3ASXpJ9Pevn/9tD4bQeEfFPgn40afE0L2M7+GdalA4+y3Db7SQn/pnMoAPo1exgcf7bE+wqq0pKzfdrWL9dLfM56lLkhzRd0eU/sKeJ/BuhfGzxj8MdOm"
#         "a2s7y6lOnxzMASVY8Y7EZNfbvh/V7PWdGOkam6m5gGxnJ+9jo1fkVe+M9a+Hf7UGsa5pbPDPaa28hRTjAJyR+ZNfor8M/ijaeNfC2m+OtOlwbmILcqp+64HN"
#         "dud5d7dqvF72+/8A4Jhh63L7jPQvFmnJcwPa6nbLPGFMbh+RJGwwQfwNfEH7T3wc+K/g39k288G+OPEFhrOj/DTxXJd/Di/tmY3cXh+5Y+dZ3SkYVoXcbSOC"
#         "qewr7kGt2t/p2+UAkjkfzrxr44fYvF3hDxL8P73BF9ot3AqkZzmNv6lT+deTgYtYinJrWDT/AEf3ptfM3q/C7dUfI37KXxdk0LVoLNmZlaQY578j869o0j9t"
#         "7wR45/aN1b4Za/fWsFmskFj4f1YygRy3CRgSQSMeBukLBG6ZXaeor87PEvx3b4Z6SfDnhfUw/iCeEJNLE4P9nArgsSP+Wp/hHbqa81fx+NNsVs5LtmeZgAWf"
#         "nOc7s+3XPXPNfnvi3xpQwmYUcDgGpzg71Oq2tyX763fZ263R9fwnwzHH4WpWxd4xlG0O97p834ad7s/cT7FGDiSJlI7Mp4qtcwQAEAA+1fmb8Ev2+/iP9hjs"
#         "rPxvqMEYO1A90ZMqOAfnzX0B4M/bD+JN5Grt4yhuwwGY720Rs/iMGvz2lx7lt7VaU19z/VHfPw6zSceahWhL15l+j/M+orqzRgQIwPXArC13S1MR2oc+1cv8"
#         "Nf2qfBt/eJb/ABX8MXyW5+9eeG3VnX3MUnX8DX0d8M9M/Ys+LqpD4Z+Okkl2450vVXWxuQfTbJgH8DXv4TinJMZZUquvZ6P8f0Pm8w4Sz/L7utRdu6tJfer2"
#         "+dj4T/bF027TwJL5cbAc9K+Q9GE8dxF57EDd3r90fHn/AATs/Z68f6N9k8TaLql1bMM7hfna3vuXj9a8ym/4JZ/sV+G5gIfhF9oK8hri/kf+teq8ZSrNNHgf"
#         "U61O9z8/vB2o2P8Awj8EZuEzt/vitEmCb7kin/dOa/Q3Tv2SP2Z/DkSxab8HdKQJ90PGzfzNbFr8P/hD4fUJp3w60SPbwALBf612xxUXHRHG8HO+rPzD8aeH"
#         "dRvdEkWxsbiUkcCKBm/kK53wT4D+ID2rR2/gbV5iW42afIf6V+reralY2Vv5Xh/wTpJPYC1Qf0qDR/FHjuEbYvAlltz/AMsYwP5Cl7eXNzcv4jWGjbl5vwPz"
#         "Tsvgv8bdUb/QfhPrsgPT/QWH8619N/ZX/alvvn074MawM9N0YX+tfphF4v8AF0UHnyeCJVUdXSIkD8cVUufizrVkcv4dlUdjtNWsTVe0RfUqP2pM/OWT9nn9"
#         "qPw2GOr/AAe8Qxr13R2Zcf8Ajtc74mg8e+F42PiLwxqtnt6m6sZEH5kV+nNv8ftUtJAxsbhfUZOKv337QOi61afZfEXhW0u42GGW7s0fI/EU/b4nrD8SfqeH"
#         "e039x+XPh/4xSfYG0xpUB24zurtPhZ46SCKQyzgZY9a+zPGfgH9kb4gl28R/BXREkfO6a2tPJbP1XFcJN+xB+yzqTO3hjVdT0fechbe/3KPwah17r3lYccNK"
#         "LXLJM8abxzZSOVEyknqAagn8W2TthpVH416vdf8ABOzw8ztL4Y+ObqD91L6zDfqprgvHf/BPj4/2Mpm8HeMfD+qr2R7poGP/AH0MVKr0X1KlRrxWx4p+1/qd"
#         "pr/7LvxB0lZQxfwvcuuD3QBx/KvyubWnZCR0bnGfWv1e+OX7Iv7Vmi/CDxefEXwtuJrJPDF811dWF3HMiRiFizHBzgDmvyNvDFaWkTFzzCh491FfO55JOrCU"
#         "e36nu5KmqUlLuJqupsVZvMOcetVfhxeSSeIb+DJxJAjcHuGx/WsrUtUQgrnj+dXPhheRr4tYHGJLVh+RBr51TvWj6nv8tqUn5H3v+wxqmnat8C9d8JaxDHc2"
#         "h1qWO5tpwCskcsCZVh6HBqp4d8Ta1+yjfnwrr/2jUfh1Jcn+yNYTMk2g7jnyZh1MAJ4b+GvOf2TfFTWFn4l0WO6Eau9rOF8zGT+8U/0r0TUtb1Ce3e0ljFxD"
#         "IpSSORdysp6gjoQe4NfZ4Zc+GhOLtJdf0fkfJYpqGInGSvF2/LdeZ7PaeNtPvLaO7stRimhmjDwzQyBkdSMhlI6g04+LCxyk+a+WPD+uX3wW1kW0Dyr4Su5x"
#         "/o0rknRpWPVSesDHt/Ca9j07XPkEjTBlIBBByCPWvSoV/baNWa3/AK7Hm16Spap3T2/rueix+LLrHyyd/WiuOtvEkAjwzr1oruUY23Ofn8jy/wAdXotdUMuO"
#         "vNeYeP7SG/DTqOvIr0nx5Esku4jqOted+IwdhQHoK+uzC87pnpULaHP/AAd8Y3fw/wDidpr3k3+gXVyLa6DdFWQhdw9MNtNfX+qWIXTLZpMfJPtOK+J/EVnH"
#         "LEy9GIIVl6j3/rX1p8O/Hy+Pvgbofi9iGuJIlivgD924iOyQfmM/jSyOso89CT81+v6G+JhdKa9Dv7XTPMsQ0KHO3pWdctd6fMACcZrW8ManHd20aynaCtau"
#         "r+FZr2zM9qgbjIxX1UY88OaJ57VtzIka51PTDF5ZYbfrXA6/4XlUSXUMDfIfmx2rv/D9zqmkyNFf2oWFTzLJ8qqKh8SQJbXqa/p+oypaXMZV1a1wkx9AW7ej"
#         "VM6ftUioqx9//wDBMz4tp8X/ANkTTtCuL1f7X8MXUumybmG4FPmjznsVOAa95h8Q6b4j0YW+rW0sFyHMDmSMgCUdsnjkV8J/8EyvEfhPw18T/EPw4jtLW2j8"
#         "T6XDfabl2LvPD/rELZ5JU5xjjFfYWu6DPBsu5DPIsEwmEc1xJtlQdQVPUgdO9fO4rB04YpqTs73Xz3/E9OjOUqSsQTQahpGsmxeJ1VjmCYA/oa6jWvAyfHf4"
#         "W6z8MdectNqOnPFa3Bj5WZRvhfOOodRWPNbwWS+YmoyLAZkaNhOTkN90855B4/nW34b1x7bXLpPPcSpcCW1n85h5bAZ2+mMisMXKVSknDSS1T81Y1hHleux+"
#         "Pll4jvPFvxe8UeIPENqYbs6vLBdQOMGOaL91ID/wNGr6z/YV+J9tqeja/wCC5Z9y2UgmtxnoOhr53/4KQ+Dpv2eP22vGUlrb+VpXjSOPxNpLIuFJnGy4UfSZ"
#         "CSP9us//AIJ0ePNSl8e61cGdzHNaEN+dfVwxEMbhIJbyVzzPZyp1H5H6M23jZGsdsVxgAHIB9Aa8f1r4i3F18fLnw4zZjFrbTK4OciVJEYf+Oio9P8bCy068"
#         "uLuc4SNj+PT+tcrM1nH+0RpOps3zT6NbxP7kMSP1NKjhFTU9OjFObktD8Yj4ouNP1q/TziQmo3A3MeTiZxk+p4qY+J5dba4uPN4ii2RjPVm4J/LNRfEPwxd6"
#         "H4g1ywvLCa1u7fWbxLi1uIiksLfaJDtZWAKnnvXPeHLe7tWxKTyeRX8V4uipVpSe92fuGGrzjCMelj1L4e6xLYBY1l2kHjmvZvBvxHurAozTtj614L4fO7Gx"
#         "TnHpXZaTLfIqgKR718/iqMm3Y+nwOIUIo+nvCPx4+wqr3ExcDtmu4sv2kfDUkSrqdtFIB0VwDj6Z6V8gw6lqiDam4mnT3evOMhn59K872NRy1PZWMilex94e"
#         "Bf8AgoH4v+GUqv8AD/4ta7oyqciCHUmkh+hjk3Lj24r1fSP+C2nxE0q3jPjW18J+JY/u77uxa0uH/wCBxEjP4V+VtwNfkBIL/nWfeW/iCUoTJJ8jZHzV7GCx"
#         "uYYaS9nWaXrp9z0PFx+FyrGp+2w8ZN9bWf3qzP2h8Of8FcvBXiWy/tHxB+zlq9vAThrnSNft5l98JKVJ+ldDp3/BSb9kzV7+K0vNP8b2YkxvurjwlI0ER9Gd"
#         "Tjj1FfipB8T/ABloklnYzTymJG4XJxXf6f8AtO6xBZizuJmBC4XLHivdhxXxDhnZOM15r/Kx4E+DOF8Vq1KD/uy/+STP148Yf8FCv2P/AAnZG50jUde16YDK"
#         "waboxjGfQvLgCvmz41f8FsPF/hyWS3+E/wAKtG0W3Gdt74guzdTn3CJhAfbNfDmpeO/i54l0kalo2mvdQSAkNb/vGHuQDkV418UfiraeHxL/AMJfJe/ag2Ps"
#         "rWTRkt/vOMAVFbirP8c+RSUfKK1+/VlUuEOGcth7VxcvOb0+5WT+4+tbz/gqf8X/ABp8TLX4ieJP2jNZt9UtZALP7JOYLS3GfurAv7sj13A19b+Bf+C1Pica"
#         "JAvxG+FfhvxQPLH/ABNdIvDZTv6O8Zyje5Uivwz8SfEubxBIIdL0WGHzGCrszI7kngcdT7Cvpb9lz9hr9sLxrFaa14g8RWPgLSLlA1tJ4hLNcyKejLbLlwD/"
#         "ALWM1zOvmmDTrRxEoN93e/ydzaksmzGosPLCKpFbOMbW+atZfM/W7wR/wVw/Z51bUvsHxm+Dmv8AhRJSPs19ZxLqEEin+I7cMPwzXu6/tN/sEXHhKDxrcfG/"
#         "QPsVycRq8LibdjlTFjcrexr8eLb4U/tqfAzXpfB3i74cWnj7wu7/AC3miEXFvMn94R5EkD47YGK6P4g6fqPwuutB8QfCrSvEraTrVsy+IfDGt6PLcvo9wDwV"
#         "bGZYG9M70xkGu3L+L85oVeXETjUj5WTt5NaX8mvmZZlwNkWIo82GjKlPzvKN/O+tvNN+h+l3iT/goP8A8E8vDm6Oysda8QuP+gXoDqrf8CkIFcN4g/4Kkfsn"
#         "R7k8N/sneIblv4ZLzVYIAT9ASRX5/wDj/wCK3hLwR4FXxpqngXxMXt5QmqabaW/nCGPHFzC7Y8yH1Bw6Z5GOa4nQP24v2UNbRfN8eT6czdF1LTZEx9SARX6T"
#         "luaZPmdJVadX5N2afZrT+tj8mzfJs5yXEuhXpK+6aSaa7p6/5rqj748T/wDBT2O7f/igv2cdK00D7pv9ZlnP5KMVz03/AAUx+PspxpvhTwpaDsfsEkh/Vq+X"
#         "vD3xf+Cfi0A+FPit4evS3RE1SNW/75bBrZM25d9qEmU9HhkVwf8Avkmvdpww0l7rT+dz52rPExfvXXysey/Fb/gob+1Jr/wo8U6FLrmhxQ6j4dvLSWO30VUY"
#         "pJEysAxPBwcZr8gPFVh4W8lbdo9TtJY41TZJtcDAA7V97fEPVNR/4Ry6s4YpAJISrbkIyMV8TfFbw5cLqErLBjk9q8fOYQSXLE9PKpzu7yPHNbsfJmJtrtpF"
#         "zxlMGn+BTL/wlNtGl7FblyymW4fai5U9T2rT1DS5llKPnrVzwnoVtLqab0yfcV8f7CUq6a01PqvbJUWmfY//AASN8UfBbw5+0T4p0P4+x6PeaLqPg3y7e71C"
#         "za4tY7lbqFxyvKEpvAb6iv0Z0v8AZx/4J4/EuHz9As/C0rv0/sbxK9u4/wCAM3H0r80v2V/Da6HZXepraNGZ4gocrtyBz1Nd34q8WeCdFzPr3iPSbVh1M90g"
#         "b9Oa+2wKVHCLml3PlMZL2uJdon2l8Q/+CYH7NfizSrix0TxN4l00TRFF23MV7Fg9iDjIr5t8dfsIfF39m7wve3f/AAk7+KvCelL5kWq6Vp8kl7p1sDlvtFr/"
#         "AKx4kHR4txUdRgV4bqn7WXh3woCnhLx1rdzKv3E0m8mRM/7xbFfQfgH4W/8ABSn4j/CfQfi18OvjHptla63afarPRdT1dzeW8ROEZpJF8sll5wCeGwe9aqtS"
#         "qz/du8l21M3QlGHvKyffQxfh3+yV+0r8Y/Cdt8QPgv4Li8ZeH70E2uueG9Tint5CPvITuBRx3RgGHeivKJP2Cf8AgoF4d1K+Tw/odzYreXj3V2vh7xqtpbyz"
#         "vjdII4pAuTgDOM4UDtRS58f0g/uZqqOCt8S+8Z42m/c+Z3xXners0mdx5rufGNwraer5/hH8q4O+fzASefwr9Nxsk5HFQRzWsWaSISU+teufsY6tHd+HvFfw"
#         "9u3/AOPd4tUtFz0Dfu5QPxAP415TqkuEKEY962/2a9fm8OfG7TFDlYtWim02fHcSrlP/AB9R+defgqsaGPhLzt9+h11IudFo+vvCNrDLZxhZAD0GfX+tegeA"
#         "7XV7u4ltR9m8mFczedL8yj1C9TXAeAdNXSNXtVnuSbrfiTPIhOMDHvnqa6NruXwV4qu9X13UYrLTWiZ5ru4kCRwrjcSWPA5z+dfoFKEXC8nax5rWtlqW57nw"
#         "3PZ6pbSRtJe20jr5krZ4PKsg6KO1cR4l+I3gWw+Gt1f+ONWttLsbdWEl1fShFUjpjPLEn+Ec14F+0H/wUL8E+EdXvrL4E6SNevnBRtavVK2URH/PNBhp8Huc"
#         "L7mvkrxt46+Inxo10+IfiD4rudRndiyLKdscWeyRrhUH0FfAcUeIGWZE3Rwy9rU/8lXz6/L70e5luR4nGe9P3V+P3f5/cfSHjX/go34h0K/sbb9mSS40u/0u"
#         "Qtb+MriMfaQxBBMERGEBH8T5PtWz8PP+Clf/AAVYuB/Znhn9sDxS8czZK6lBaXQGfQyQkr9BxXzHoGgxWJX5MnvXqfw88VtoksapEoweoFfz7xDxnxDmWIdZ"
#         "1mn0UXyxXol+t35n6Rk/D+WU4qNSCa+9/efY3w1/aX/4KT+LoYl+IH7dviRFkxuttN0LTlAH+8YP5CvYdE+Jf7Wmg6i3izSf2x/iDLqEigyG/XT7iCTjvCbZ"
#         "Vx7Aivlr4X/E4maJ5RjA4x296+lfhv8AECw1SzSO5gUkr0OOPevjnxVxJza4mf8A4E/0Z+g4fhvhz2aSw8H6xTOJ/bt+OvxJ+Pfwv0Cf4722l33iXwpqT2+m"
#         "+KdF0r7F9u065/1kF1CGZVkSRUdJEO1huUgEis/9hG+0rwrbXmq3xCCY7Sx9K7n4yeE9G8T+HbvS7iJfLuoipIHQ9j+Bwa8J8AXtz4Ym/wCEUMxjlS42S9uc"
#         "/wBev41/R/g3xRVzrLKmDxk71aTbTe7jLb7ndP1R+P8AiJw9RybM4YjCR5aVRbLZSW6+as18z7inOlajp1rGjgLekMw9t4xT/HFlo2nfFbSLxZguy1U59NjZ"
#         "/pXNaBbm4j0tftZ/d2seR6HIrR+NGkzaZrdvr8kx22+j3Um4nptjZhX7alCK1l0Z+cScrXscT/wUv179jr9tyWTxAP2XvH2n+MoYfKi8c+HrK3gnuAoIAuYW"
#         "YLcr6FsPj+I9K/MTVv2Yv2rNI1uey0b4BeIdUtUlItrqHTyrSJnhigztOOor9FPgT+2Z8Vfh3YWtjr9rpXiqySJN1vrVqFlxjtNGAR+INfW3wb/bq/Y+8ZtF"
#         "Y+PfBd/4NvXwGlmtxdWZPtJGNyj/AHgK/m/MeHsFiLNwafeNvxPqMHneNoXSkvRn4k6X8Ff2tNKwbr9lPxyfXydEd/5Cuk0zwD+0hEn+kfsu/ERcdf8AilJz"
#         "/IV/Rt4D+HXwq+I2lprfw+13S9ZtHG5Z9NulkA+oHI/Guqt/gXolqNwtQCPc185W4YyuTs5yv8j3aPE+a01oos/mxi8M/Hi25l/Zq+IC+7eErn/4mpVtPjJE"
#         "CZv2d/Hi4/6lW5/+Jr+lNPhTpcY2+Xj28xv8asQfCXS5vlWzdyfRmP8AWuKXCWW788vwO6PGGafyx/H/ADP5mdQ1/wCINghF18CfGqEf3/DVwP8A2WuN8U/F"
#         "7X9MYrc/DPxBakdTdaTLGP1Wv6l7z9nfQ7+EyX2ihUxy8zlR+ZNeQ/F34T/sj6BFKnxE+JfgiwIB3wX2swM/02ZJz7YrFcM5RRd51WvWxp/rVnVdcsKab8k3"
#         "/mfzufDmY/FKxS7HxX+H2hXXmELo/irXXsbg46fO6eWue2WrbvPDlvI09hqKRx3FtIY5jbzrPCWH8Uc0eUkU9QwOCK/XH4h/Cr/glv4heWDUI9I1vdnP9leF"
#         "5ZA30YRgfrXyz8bP2A/2CtZ1CS++Cek+P/DtzIc79GvxZ22fUxSEg/Sssdg+GI0UoYiKkuqd7/JXO7LsRxXOteWGlKL6OPL+LsfE6Saj4bjM+maxJGE5JjnK"
#         "EflXoPwh8P8Ax3+OkP8AZOmeF49Y0jO2fUPEdurWUS+vmSDJ+i819CfDb9ij4QeBnGpeJl1HxfeI2bZ/ERjEcI7ARRALIfdifpXqkh2Wkdjb26xwxDEUKII4"
#         "oh6KqgAfhXxOLrYGE2oPnt1tb/gn3+AweYTipVVyeV7/APAPJ/ht+yp8CvhRrFt4ws/AWjX3ia1T93q0GmbIbZu5hiYkAjs7DI7Yrp/Enja0sbkTJZPql8ZA"
#         "6wBywLDkFz3rd1JbOQGG4u5JSOsUPC/pXJ6+mrQKYvDekCMn+IJlj+A6V5FbEObu2fQYfDxoq0Ul3sjsrvxP8U/GujJr2rfDi2XauFbSpmWRB7hOa8r8efFv"
#         "9rzR9SfS/BHwc1zVbNB+7upNWCBvbDnIx710fgbWPjZpC3OpJaSRwQr84mkVWcf7K/xV5X8Z/wDgoj/wrrxDL4VvNAnudRjUGSKHTXkIz0ySAB9BWVB16s7Q"
#         "jzf16jxUsPRpc1SfKu//AA6Y3Xvir+29Lps8+q/suanPAql5zDqCTkADlti8nj/JrhPh94R/Ya+MkV54o+NGk+L9Gu2Plzp4B0K0nlgmyNzXEVy8ZBHPCgVQ"
#         "u/8AgqpJPI2lT6VPYzvgb5rcRtGvcgAZB966mDSfAn7U2hf8Jp4SuY9L8cWkW+x1OzbYNTAwTaXQUYkDjIEmCykjORXvZbia2V4qNWvS5Y9d2reau/v6Hymb"
#         "4bB5zg3RoVueS1V7XT8nZfc9+51Pgv8A4JX/APBN/wCPVpCPg9/wU60HR9TnAEejfFP4ey6TIr8DYZo2ePOTgHPNbuqf8G3f7cGi2h1v4IfEfwL4tsxzFceE"
#         "vHpj3jqCFLDFfNnje5sNSgTVfhvqd/ocdpIy69o/i25tVuIboEK8Tywp5LQoR8iyBJD0AFZHhH4l/GH4f+JYtc8D+M59EubiMCyX4eeI59PlmcBAhSGSUI4L"
#         "Y3sMgdMV+sUFhqlNVILR/wBdLH4viY16NV057o9n8Xf8Evf+CtXwpikW4+G/ja6hjzuGnarBqC49huYmvBviV8Kf2k/CUksfxX+FHi23kT77X/haWMg+5RcV"
#         "9X/Bf/gsT+3/APDDQ7DSvGvxAPi4ZcPZ+PvBfmMVQKW2XtowdwozlipOQetfQPgH/gu98MvFMFrafGv9n27t2u5Y4VvPA/ilLsu77cf6Lc+XKAd3HWu9U4Tj"
#         "8bX4/qefzKMvhT9P+GPx41TSWumVF8Eam0+4798M20j02hMj863/AAZ8J/j3rbK/w++C2uSlvuzWuhv/AOhy8D61+2ekft+/8EzvHPiGbwnqXxobwrrEL7J7"
#         "Dxxos+nlJOPkMxUxE8jo1eseHPhb8FfiNpSeIPBGtaFr9jKoaO90rUo7qMg98oxqKWW0Jyv7X7kkaTxVSMbcn3s/D/wz+xR+3D42ZI9a0kaRA3U674gCbR/1"
#         "yjOfwxXqfgT/AIJR6pebJfiN8cbO2Ykb4tB8PtI3/fyYrzX69t+zz4UjUx2+kwL6bEArI1P9mzSpifK08DPcLXoUcty6LvNOXq/8rHFUxeLatGy9F/nc+DPh"
#         "p/wTD/Y28NTw3PjBfEXiaZGBJ1TVRDET/wBc4R09t1faHwpv/hH4A8L2fg7wpo9nYadZQiK1skDPHEg4AAcnFJqv7KskhJt5ZI899tYt1+yx4otj5lnq4OOz"
#         "AivYw9DBU/gSiebWqYqS967PTI9R+Hd6vntoejy5/jksIyaK8zh+APxJhTy47iNgOh84D+lFego0V9o4FKp1R+U/i+6Memohf5ti9fpXC3V2+Dg10/i2We6A"
#         "UAnCAcfQVyM8NzGSHjPFe/i5XnoepSVjOui8zEuveobfXX8Naha6/ZIRNp9zHdRY9Y3D/rgj8a0vLEw2lcevFV5NDjnY5UkdxivNkqu8WdUXFbn1L8Zv2jfA"
#         "HwT8I2nxC1/dcz61CtzoWkWzAS3rMobdn+CJScM5+gBPFfE3x8/al+L/AO0PqjXXjnxCy6cj5tNDsiUtLcdvl/5aN/tNk/StX4y6fq3jmfR72TWFmfStDg0t"
#         "La4mC+XHDkKUJ4wQckdc5rgJfBmoxv5cj2yH/auk/oa48/zLNcfUdNPlp9l18339P1O7AU8LRgpby8+noYDySEZbipNCv5LfUFtwBtY8H09q3/8AhALlAPt2"
#         "oQoC23EeWOfT0p7eGtH0qQOY3mccq0hwAfXAr4jMMpr42laWlu57FDH06E04m1pMrMAX9OmK3NKuRBOCQetYOk3gjCpNGMkfK2OtaomUkMnavzDH4adCq6c1"
#         "Zo+6wOIjUpqcXoz1/wCHPiW2h8vOOMZ5r6H+GXjCzVI3zj1wf1r4p0rxTPpcgIfAz2r1v4cfELUbqELayjcBnbnrXy+LwlRPmifaZZmFN+5I+5rO80XxRpKQ"
#         "tIu/HJyK57UvhJo73rXqwQM4ORIYxu+ua8E8PfGDW9HUM1zIoBroI/2idRZ/3k7+4J7+tZ4aticJPnpycX3Taf3qx6ld4TER5akU12aT/M940HRteifbF4ju"
#         "MAYx5vQfl0rq7zQtf17TTp2u6rPewvC0ZjuJSwKMMMM9cEdq+Zrf9om+iYkTkZHb+ddJov7T96iqJLtzgcc16n+sGepf73W/8GT/APkjh/s7JpaPD03/ANuR"
#         "/wAj0if9nvw3aR7dN8PCEKOBFPJxj0yTWdP8JrrTJCbWKZT1GTn+lZ1j+0/cSqFUsc/5zXRaZ+0D9pIa/ig2n+91PWnRzzOYK0cVU+c5P82c9TJMhn8WFp/+"
#         "ARX5Iu+BdW+KPw01JNa8C+Jr3S7yNtyXFlI0TZHrtOGHsQa+hPD3/BT79tLRNKi0y+m8K6w0S4F1qnhx/OYerNHKob64FeGaT8afBLgLeJCTnrmtX/hc3wyV"
#         "SA0RPfkda0qZ7nlT48VJ+rMY8O8PLRYWP3Hrmr/8FPP239ThaHTJfB+mO3Say8KF3H082Zh+lc3qH7Y/7cPixSmt/tE67Aj9Y9Kt7azGPYxxZH515tq3x8+G"
#         "+mxb4liZjnGW+tcJ4n/a00OwV0sUiHJww/HkVyVM0x9XSVeT+b/Q66OTZNh9Y4aC9Yp/mex3t/8AELxbIZ/Gvj3xBq7yfeOqa5cTA/8AAWfb+lRWvgrSrN2e"
#         "20+0ifqWjhRW+pIGa+a9Z/bQ1BmxbSgY9DXOap+114vu2b7Ncld3XB61w1JuWru/U74To0lywtFeS/yPre6trDTgZ7u7jIA6b+tcy3xJ8I2etiz8QyLBbbwH"
#         "mhdWKj1x3r5au/jP8Q/EaBI7uUAjrnFc9qtl4r1ec3F/qkgB5I3niuWUpN22N1VgtVqfdVn4k+D+p3rWnh7xiL1JB8jNHtIPof8AGsHxCugWN08kl+JgpJC+"
#         "bgfTHrXx7onifV/CBH2LxCUb/fFQan428ZaneGWDxBM24/8APSsHTrN76G/1qio7an1dd+KdB+yGa1dYDyMHGf8A9Vcf4x+IqW8Oyz14Qtjgw7Rn8K8Ljv8A"
#         "xhdwAXmvSBMZ4frXJeMvj58KPhkZG8T+I5NQvYxn7BZHzpSfcDhfxNaUcFXrStDV+RzYjNMNQhzTtFebPT774gfECLXRdW2q3F7BztjLkA/lVfWP2uZfBkpt"
#         "vFvi7QbGVMDyru5h85R6cgsPxNfIvxW/bw8feOIZNC8A2aeGtOcFTLC2+7lX3kxiP6Lz714o8Ml/M089wrySMWaV2yzE9SSeSa+nwfDdStTvWaXl1/yPjcfx"
#         "nRoT5cNHm83ovkt/yP0K8T+KvhF+0XpoX4h+DdF1+wmG0X1mUjuYM9HjuIwGRh2D5U9xXjvi74Y/Eb9jPxFaeOvA+tT614Iv7kLYauU2m3k6/ZbpR/qZgOh+"
#         "645U9RXzZ4X1TxT4KvBq3hnxI9jKpyfJuQA31Xofxr7G/Zp/bd+E8fh2DTfjTZx3ccoFp4m8MzaZJc2muWZI3KoQHaSORyGRwGUiu+OS4nCR5Yvmh/K/08zh"
#         "/wBYMDmclKpH2dVbSW3z209dujJPjx8Q9I/aPsdD8f8AhD4fWbahbad5Piq602+iju79lI8ppoGXcGTH+sQHdgbq811rx3Pe2cOm32kTXGoRX0B1GC6s4YNQ"
#         "uZhG7EyKismxkK7ZUIBZVUjmvVtS/wCCePxR8efAXTf2gf2MvhN8QL3UbrXL2W90vVRbJBaWAlc2y2MMp+0TFU8sGRuuDgHrXm/hvw/8e7OJfDPjf9mX4haj"
#         "4ghbyng/4RyTywAwZUCGP5MN83HfkGvu8tw0MFhIUIJxVr6pta6/h2+R+c5vjKuNx061SSm720dttPu8zIsL4Ilhe2k04s59OguLS7YhfOMVwfNmiQAxo7Rv"
#         "lo8BjJEwHWp7hVvtHlsNVtxJ8+5Jls8SQHfmTyZSy7UchZMMDtZioGBXqfhz9hz/AIKGfEiEXXhP9ke70OCXlbrxDcwWIGf4tshU+p4A6mt+H/giD+3H4zIl"
#         "8efFHwjo0T8vbQXc1yV9sQx7T/31XptVZL93By+Vl+NjyFUpp3nJL8fyufOMHivw14PuG/sGa3spmXa9xJc/aLhgcZGW+Rc9SAD+NfT/APwSF0z4n6R+09F+"
#         "0N8NPglrHinRdE0i9tdRt9Iv4dNjup7iLyl+edo4pyudxXGQcH0rr/hp/wAEE73QJFfxd+0IZXLhnGneF1yPYNK+f0r6/wD2Xv8Agnn4R+Beu6drWm/Erxnq"
#         "1zpwItLO71UQ2aFhg/6NCNpB9OhPJzXVhcvxUpKdaPKl0VjKrjaMbxpvm+//AID/ABPVx+1/4306Iza3+w58WYWA6WSadeKenRo7k5rgfiB/wVbvvA9xDp1p"
#         "+xz4rtrm6B+yt4x1my06OTGOQsbyyN17LXv+t+BNW8O6KNa17w7MLNiBuFskZlOBhELADJ6fNgc9a/Oz4iX3xC03xlq3jf4mfAjxL4futQvZZZHt/CrvbRxl"
#         "/wB3Gs8CspVU2jg4PJ7172CwtDEV+WrUtFf1Y4K9edOneEdT1qf/AIKL/tZ+NboSQ33hvwjavylloPht72fbxy010VH47AKz9W/bX+Mdppz30/7Q2t3lwPu2"
#         "9tplgEU997eVtX/vo188a78dPA32dtPbxXYWqMczQXG6FpDx/rN3zsP9nFcNqHxN0vxnrCaVoniq1t4VIDXjxGaR+nEUKghR7nmvZqwyrDrlpxi397POi8dV"
#         "96baR9EP+37+2JeOZdH+JN68HRWXw7bTf+PiMA0V4rbWuuW1uiWesfEO6jKgiazsmijb6LgfniioUKTV+RfcilO2jmzytNDF3p0V2Y8h0B6fhVabwdDKu54R"
#         "9cVP4F+Ivh3xH8PINYhdI5LNVi1O2B5t5OgJ/wBhuqt07dRWPr/xUtQGg00Fv9odBX11aWFjTU73TV0TRqTqNpbrfyINX8NWGlxma4ZEUDPNcH4s8b6bp4a0"
#         "09gxHBIrO+IfjbxBq8pt4ZWwfQ9K5vSPCGu6zcDMbMWPUivmMZj3Op7KjB+p6lKilHmnIS7vNS1ucrCXO7sBWzofw9uoYv7U1FPlT5gCK7Pwf8MV0mJbm9jB"
#         "fGcEc1J4zk1C1sJkjhXyUjPmc/MMjjilDKpKn7Wsncp4pN8sGea6rLEqpKWBCl5G47k8Vhxi61S83bDjPArW1GzuHZNPjUkqMykf3j2roPCXhlUdXltyT6kV"
#         "5H1epia3KtEdiqRpwuRWHgl9W0Rrcr5UoG6CXH3H7fgehrm7e51KCWSx1CDyp4XKSoexH9O+a9S17V7PQtN2RoA23pXnd7DqHiLUXu7G2Ms5GSqj74Hb614v"
#         "FnD1HE04zoK9VdO6/wA+x6eSZpPDzcZv3H+BAzOV3Hj0OK3PBPjC+0LVIyJDgH1rljqSPlTuUg4KkYIPcVetJop3Qq+1h3r8fq0XZxaP0LD12mpRZ7vpvxMs"
#         "57cLfQAZ9q0l1rRb6ISwz4buM15Do/iN0VbS+UMuMB81t2+t2kJzE5H4149TCWloj6Klj3KOrPQJdQtoiSrZGMiox4ttbXr1+tcJdeLmUFRJ24rHvfFMkhIL"
#         "8Uo4OT6Dnj4R6nqx+KbWvyRS4xSN8YtRzuF034GvHW8QOxOHOT+lWbW9lnKhpgPxqngLGf8AacnomeoyfGDV1cypevn2NV7j4v64wJW8l5PY1xdpaLKcyTjH"
#         "pmrMv9mWMe55AxFJYSF9UKWNrPW50U3xJ8Q3af8AH1J1zyarya1rN85aWZsHrzXJP4te/vho3hjSbrUrwnC2mm2j3Eh/4DGCRUM0nj9tXOi6vpx0WY9YtYVo"
#         "ZB9Exk13YfJ8RiP4UDz8RntDDu1Wpr2vr9x2ba1bWUe+6uBkdcms+5+M/hrQZB5waRs/KkS7mJ9AB1NJp3wqsb1BNrevXN9IefLjPlR/kOT+ddx8LPgLpFzr"
#         "cN4+lxRRo4I2pz+fWvewvBtetb2rt6Hg4njKnTb9ir+bPafgr+xN/wAFFfjd4atvFfw8/ZgbTdJvYhJa6r4t1u3sUkQjIcRljJjHP3a9o8D/APBEr9sjxBbv"
#         "e/F34kfD2KSQ/Jaw3epTpAPQLAsYc+5eud+G/jj4j/B2aK++FXjzWdCmRRzp96wRv95GyjD2KmvoP4bf8FSf2gfDrx2nxK8LaN4rt1wGuEiNhdEeu6MNGx/4"
#         "AK+wwnB2VYFqcafNL+9r+D0PmcXxfmuMi4yqcsf7un/BPIfFP/Bu/qHiS9j1DXf2n72xZP8Alh4Y8MeRF+c9zIzfU1p+Gf8AggN4O0Qqt7+1N8RXx18iKzXP"
#         "/fStX2f8O/8AgoZ+zZ8QkS18TahqPhK9fGY9btN0GfaeLcuPdgtes2Unh3xTpq6z4U16w1S0cZS6026SdMfVCcfjXVPJssb/AHlBfd/SOCObZitadeX3nwJF"
#         "/wAENf2epLYweKPjD8U9VDD5kbxLb2yn8IrfP61jzf8ABA39h+0dpYdB8RTljljfeI5JC312qua/QS8tY48qSOD1rOu0iAwoya6aGV5dR0p0or5I48TmOYYh"
#         "/vasn6tnwL/w41/Y00/Ih+GSSAdPNv5mz+bVb0z/AIIy/se6bKrH4L6ZKAf+W0krD9Xr7euo1IOFGfpVKWLHzBTXowwmGj/y7j9yPMqYis/tv72fOfgf/gl5"
#         "+yhoM8Y0P9nTwvLIozl9FSYj3/eBq9t8A/sc/Czwo0c+m/CLw9YFMbfsmg28RH4pGMfnXT2N5d2Mnm2tzLEe7RSlc/lXRaX8TPE9gFRr9J1HRLuAP+vBrR0U"
#         "vhijD2km/ekyzb+BIbe0W1tdKQKoAVEixj9KYvw11idyzQ3Cr6Fmrd0/4xOED3vh+ByPvNZXO1h77WH9a3tK+I3hfWlCtqiwuf8AlleqVP5nINRarHoJuDe5"
#         "xEXwlvLk+Rb2CmQnGFXk1saZ+zFDfOG1/XY7cHloraLzX/oAau+L/ixpegx/Y9GUXtwf4I3xEnuxHX6CuJ1L4ieNdeO2/wBYeOHtb237uMfgOv4mtI0MTNXW"
#         "hPtKS31OmvPhh8HvCrtGdDvb+4Q4H9oXqIhPqVjyat2Wr6bp6hdA023sVAAxZ2qow6fxnLfnXn5uLlhlZWB9QansvEOp2JHSZR2bg/nWiw9S1m7lKrDorHaa"
#         "pqT3qt9rzLuXawnw+5fQ5GDXkXir9lj9n7xFdy6hJ8NYbC5nYmS60C+utNkJPU/6NIq5/wCA139p400qYBbxXt2/iHl7h+Yq42qaNcp+5likz3yB+mM0Royi"
#         "+xTqxfU+c/E//BP/AOFOtTCW18d+M7cdo9Q1C21RPyvIGb/x6smw/YP0DwoGk8PfESaIkfei8L2MLn6tGor6Q1K5sYULPLDGPVpAKyba98IzxXHiDxb4pj0z"
#         "w5pp3avqxYcADPkQ/wDPSdhwFGcZ3HAHPZRoVq0vdu/lf5d7voupwY3McFgaDnXkorzaRy3wQ/4JoXPxH8GN4r8U/G+TS1mvpE01NQuUhee3QKvmhf7pkEqg"
#         "99tFfGX7a37eXiX4vfHa81rwlc3OkaDp1nFpvh/SrW4Kra2cO4IpwcFiWZmPdmNFfa0uDc1q04zqY1U21dx5E+XyvfVrq+5+X1uP6brS9hgueF9JOTXMu9ra"
#         "X6Ltufkp4Y8Sa34T1mHW/D+oNbXKOqbgoZXRmAZHVgVdSDyrAg+le8ftTeBvCngPxJpCeEdGjsU1DSobm6jiZijSMoLEKxIQZ7KAB2FFFeTkrcsur31s428r"
#         "3vbtc+zzec6fEeBUHbmjV5rdbKFr97Xdr7XdjzTT9Nsbi7DTWysSepr0TwjomkxRLJHYRhvUCiivXyyEXq0evipSUdze+yW24DyV69xXnfjxiZLlCBg3wUjA"
#         "6AZAoor1cwSWGZlhG3PU5jQLG0mlaSS3UsXJyRXW6faW0cW5IQCOhoorwsBCLWx6FWUr7nD+OWaW8dHOQDwK0/h/Y2iRiZYAGz96iisIxj9eeh1NtYU474wa"
#         "dZWXxBnFpbrGJbWKaQL0LsDlvxwKy7SNAAQO/rRRX4XxXCMOIcSoqy52foeRSlLLqTbv7qNNGby+p4FSrcTgcSn86KK+ZsrntTbUhk9zOEyJD0qus0juAzZo"
#         "ooaRKb5iwsaLGCByevNQT3VxEP3cpFFFJJMqTaiZuo+INZs4N1tqDqfwP86+uf8Agl/+z58IP2hdfdvjL4Q/t0RZKR3F/cRpn3SORVP4iiivUyqnTni0pRT+"
#         "Rx4+c1hnZn6KaX8H/hd8ObGXwx4A8B6ZoljHwLfSrVbcMP8AaKYLfUk14J+0h8JPhv4ks7iy13whaXSbGYGVSWU88hs7gfoaKK/SaSTo26WPz2ukqt+p+fdj"
#         "qWoaJ43vtE0y9ljtbe6ZIYmcvtAJ4y2Sa+nvgw7T2UDynJKjJxRRWGA+OSFi9l6HsNnDG0ILICcCpJIYwuQtFFe2tjhKk8joTtcj8aNH8U+J/Bt0dc8I+I7/"
#         "AEu7TkXGnXjwsT77CM/jRRWq2KSV0fb/AOwd8W/iJ8YPBd1L8SvE0mrSW4xFLPDGr/iyKC34k17BfKI5G2DGM4oory6uldpG6ScDPuGYg5NQIS2M/wAqKK0i"
#         "3YxshXAGMCoizA9aKKuLZnJIsWxIKkdTWto9vBcXkPnRhstzmiinJvlIhGLlsU9QRUaQKuMM386oxyPvxntRRXRBvlM3GPYkjlkPVu9LI7ZPNFFU2xpKxDIS"
#         "8RZjzjqOK83+Imv6zputGzsdRkij2Z2qf69aKK6sLrUszjxSSp3RzltrusXrlbrUpXG0nDPXy78Xfix8RfE3iO90jW/Fl1NaWM7w2doCqRQp6KigAZ7nGT3o"
#         "or9Y4ZpUo0HJRV+9j+dOMa1avn8qdSTlFJWTd0tezPnvxLLLLq8ryOSSepNFFFdNX+Kz1KGlGPoj/9k="
#     ),
# }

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


# def display_pil_image(img, caption=None):
#     """Affiche une image PIL en Base64, sans URL média Streamlit."""
#     if img is None:
#         st.warning("Image indisponible.")
#         return
#     buffer = io.BytesIO()
#     image = img if isinstance(img, Image.Image) else Image.fromarray(np.asarray(img))
#     image.save(buffer, format="PNG", optimize=True)
#     encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
#     st.markdown(
#         f"<img src='data:image/png;base64,{encoded}' "
#         "style='display:block;width:100%;height:auto;object-fit:contain;"
#         "border-radius:10px;background:#020916;margin:0 auto;' "
#         "alt='Image de radiologie'>",
#         unsafe_allow_html=True
#     )
#     if caption:
#         st.caption(caption)

# def img_to_data_uri(path: Path) -> str:
#     """Convertit une image locale en data-URI pour l'intégrer dans le HTML d'une carte."""
#     if not path.exists():
#         return ""
#     suffix = path.suffix.lower()
#     mime = "image/png" if suffix == ".png" else "image/webp" if suffix == ".webp" else "image/jpeg"
#     return f"data:{mime};base64," + base64.b64encode(path.read_bytes()).decode("ascii")

# def role_photo_uri(path: Path, key: str) -> str:
#     """Photo d'un espace professionnel : fichier assets/ en priorité,
#     sinon photo intégrée au code (EMBEDDED_PHOTOS), pour qu'elle soit toujours visible."""
#     uri = img_to_data_uri(path)
#     if uri:
#         return uri
#     encoded = EMBEDDED_PHOTOS.get(key, "")
#     return f"data:image/jpeg;base64,{encoded}" if encoded else ""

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


# @st.cache_resource(show_spinner="Préparation du modèle Grad-CAM multi-échelle...")
# def get_pulmovision_grad_model(model_path: str):
#     """Construit une seule fois le modèle intermédiaire LayerCAM de VGG16."""
#     return V.build_gradcam_model(load_model(model_path))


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
#         resized = pil_image.convert("RGB").resize((width, height))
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
#         "foreground_channel": foreground_channel if pred.ndim == 3 and pred.shape[-1] == 2 else None,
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
#     pil_image, target_class="PNEUMONIA", style="precis",
#     unet_preprocess_mode="zero_one"
# ):
#     """LayerCAM multi-échelle VGG16, sans décalage circulaire ni masque inventé."""
#     import tensorflow as tf

#     model_path = find_model()
#     if model_path is None:
#         raise FileNotFoundError("Modèle VGG16 introuvable.")

#     grad_model = load_multi_grad_model(str(model_path))
#     input_array, original = prepare_vgg_input(pil_image)
#     x = tf.convert_to_tensor(input_array)
#     eps = tf.keras.backend.epsilon()

#     # Une seule passe conserve exactement le repère spatial de l'image.
#     with tf.GradientTape() as tape:
#         c3, c4, c5, out = grad_model(x, training=False)
#         n_outputs = int(out.shape[-1])
#         if n_outputs == 1:
#             p_pneumonia = tf.clip_by_value(out[:, 0], eps, 1.0 - eps)
#             score = (tf.math.log(p_pneumonia) if target_class == "PNEUMONIA"
#                      else tf.math.log(1.0 - p_pneumonia))
#         elif n_outputs == 2:
#             class_index = 1 if target_class == "PNEUMONIA" else 0
#             p_class = tf.clip_by_value(out[:, class_index], eps, 1.0)
#             p_pneumonia = out[:, 1]
#             score = tf.math.log(p_class)
#         else:
#             raise ValueError("Le modèle doit avoir une sortie sigmoid ou softmax à 2 classes.")

#     acts = [c3, c4, c5]
#     grads = tape.gradient(score, acts)
#     if any(g is None for g in grads):
#         raise ValueError("Gradients indisponibles pour une couche convolutionnelle.")

#     cam = np.zeros((224, 224), dtype=np.float32)
#     for act, grad, weight in zip(acts, grads, [0.25, 0.35, 0.40]):
#         local = tf.nn.relu(tf.reduce_sum(tf.nn.relu(grad) * act, axis=-1))[0].numpy()
#         cam += weight * _resize_float(_norm01(local), 224)

#     heat = _norm01(cam)
#     heat_img = Image.fromarray(np.uint8(np.clip(heat, 0, 1) * 255))
#     heat = np.asarray(
#         heat_img.filter(ImageFilter.GaussianBlur(radius=2.2 if style == "precis" else 3.5)),
#         dtype=np.float32
#     ) / 255.0

#     # Restreindre la carte au masque U-Net seulement si le modèle produit
#     # réellement un masque exploitable. Aucun masque elliptique de substitution.
#     segmentation_status = "Grad-CAM non restreint : U-Net indisponible"
#     lung_mask = None
#     lung_path = find_lung_model()
#     if lung_path is not None:
#         try:
#             lung_model = load_lung_unet(str(lung_path))
#             # Prédire le masque dans les coordonnées de l'image source, puis
#             # appliquer exactement le même ImageOps.fit que le prétraitement VGG16.
#             source_mask = predict_lung_mask(
#                 pil_image, lung_model,
#                 output_size=(pil_image.width, pil_image.height),
#                 threshold=0.5, preprocess_mode=unet_preprocess_mode
#             )
#             mask_pil = Image.fromarray((source_mask > 0.5).astype(np.uint8) * 255, mode="L")
#             mask_vgg = ImageOps.fit(
#                 mask_pil, (224, 224), method=Image.Resampling.NEAREST
#             )
#             lung_mask = (np.asarray(mask_vgg, dtype=np.uint8) > 0).astype(np.float32)
#             if float(np.mean(lung_mask)) < 0.01:
#                 raise ValueError("Masque U-Net vide.")
#             segmentation_status = "Grad-CAM limité au masque U-Net prédit, recalé au cadrage VGG16"
#         except Exception as exc:
#             lung_mask = None
#             segmentation_status = f"Grad-CAM non restreint : U-Net non exploitable ({str(exc)[:120]})"

#     inside = lung_mask > 0.5 if lung_mask is not None else np.ones_like(heat, dtype=bool)
#     if lung_mask is not None:
#         heat *= inside.astype(np.float32)
#     vals = heat[inside]
#     if vals.size == 0 or float(vals.max()) <= 1e-8:
#         raise ValueError("Carte d'activation vide pour cette image.")

#     low, high = float(np.percentile(vals, 45)), float(np.percentile(vals, 99.5))
#     heat = np.clip((heat - low) / max(high - low, 1e-6), 0, 1) ** 1.15

#     palette = np.array([
#         [0, 40, 180], [0, 100, 255], [0, 205, 255],
#         [30, 225, 135], [255, 235, 0], [255, 125, 0], [205, 0, 20]
#     ], dtype=np.float32)
#     scaled = heat * (len(palette) - 1)
#     i0 = np.floor(scaled).astype(np.int32)
#     i1 = np.minimum(i0 + 1, len(palette) - 1)
#     frac = (scaled - i0)[..., None]
#     color_map = palette[i0] * (1 - frac) + palette[i1] * frac

#     alpha = (np.clip((heat - 0.12) / 0.55, 0, 1) ** 1.15 * 0.72)[..., None]
#     base = np.asarray(original.convert("RGB"), dtype=np.float32)
#     overlay = base * (1 - alpha) + color_map * alpha

#     hot = (heat >= 0.62) & inside
#     hot_img = Image.fromarray(hot.astype(np.uint8) * 255)
#     edge = (
#         np.asarray(hot_img.filter(ImageFilter.MaxFilter(5)), dtype=np.int16)
#         - np.asarray(hot_img.filter(ImageFilter.MinFilter(3)), dtype=np.int16)
#     ) > 0
#     if style == "precis":
#         overlay[edge] = 0.12 * overlay[edge] + 0.88 * np.array([255, 255, 255], dtype=np.float32)

#     probability = float(p_pneumonia.numpy().reshape(-1)[0])
#     info = None
#     if hot.any():
#         yy, xx = np.nonzero(hot)
#         weights = heat[yy, xx]
#         cy = float(np.average(yy, weights=weights))
#         rows = np.where(inside.any(axis=1))[0]
#         rel_y = ((cy - rows.min()) / max(float(rows.max() - rows.min()), 1.0)) if rows.size else 0.5
#         level = "tiers supérieur" if rel_y < 1/3 else "tiers moyen" if rel_y < 2/3 else "tiers inférieur"
#         info = {
#             "zone": f"Activations principales : {level}",
#             "area": 100.0 * float(hot.sum()) / max(float(inside.sum()), 1.0),
#             "cx": float(np.average(xx, weights=weights)), "cy": cy
#         }
#     st.session_state["cam_info"] = info
#     return original, Image.fromarray(np.clip(overlay, 0, 255).astype(np.uint8)), probability, segmentation_status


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
#         with st.container(border=True):
#             st.subheader("Parcours d’analyse")
#         for n, title, sub in [("1","Importation","Image thoracique"),("2","Prétraitement","224 × 224"),("3","Prédiction","VGG16"),("4","Explication","Grad-CAM"),("5","Validation","Médecin")]:
#             st.markdown(f"<div style='padding:8px 2px;border-bottom:1px solid #173b6c'><span style='color:#42e5a7;font-weight:900'>{n}</span> &nbsp;<b style='color:#f4f8ff;font-size:11px'>{title}</b><br><span style='color:#9dbde8;font-size:10px;margin-left:22px'>{sub}</span></div>", unsafe_allow_html=True)
#         if st.button("▶ Nouvelle analyse", type="primary", use_container_width=True):
#             st.session_state["quick_page"] = "Analyse patient"
#             st.rerun()

#     with center:
#         with st.container(border=True):
#             st.subheader("🩻 Radiographie originale & localisation Grad-CAM")
#         if latest:
#             im = image_from_blob(latest["image_blob"])
#             if im:
#                 try:
#                     cache_key = f"home_{latest['id']}"
#                     report = st.session_state.get(f"pulmovision_result_{cache_key}")
#                     if report is None:
#                         clf_path = find_model()
#                         if clf_path is None:
#                             raise FileNotFoundError("Modèle VGG16 introuvable.")
#                         lung_path = find_lung_model()
#                         unet = load_lung_unet(str(lung_path)) if lung_path else None
#                         report = V.analyze(
#                             im, load_model(str(clf_path)), unet,
#                             get_pulmovision_grad_model(str(clf_path)),
#                         )
#                         st.session_state[f"pulmovision_result_{cache_key}"] = report
#                     st.image(V.figure_hero(report, width_px=1600), use_container_width=True)
#                     if report.get("seg_warn"):
#                         st.caption(report["seg_warn"])
#                 except Exception as exc:
#                     st.warning(f"Grad-CAM indisponible : {exc}")
#                     st.image(im, use_container_width=True)
#                 st.caption(f"Examen RA-{latest['id']:04d} · Patient {latest['patient_code']} · {latest['created_at'][:16].replace('T',' ')}")
#             else:
#                 st.warning("L’image de cet examen ne peut pas être affichée.")
#         else:
#             st.markdown("<div style='padding:42px 8px;text-align:center;border:1px dashed #2867a8;border-radius:12px;background:#071a38;color:#b8d4ff'>🩻<br><br><b>Aucune radiographie enregistrée</b><br><span style='font-size:11px'>L’image et sa carte Grad-CAM apparaîtront après la première analyse.</span></div>", unsafe_allow_html=True)
 
#     with right:
#         with st.container(border=True):
#             st.subheader("Résultat de l’analyse IA")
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
#         if st.button("🩺 Soumettre au médecin", use_container_width=True):
#             st.session_state["quick_page"] = "Validation médicale"
#             st.rerun()

#     # ---------- CARTES DES TROIS ESPACES PROFESSIONNELS (style maquette) ----------
#     # Chaque carte = un st.container Streamlit avec son contenu HTML autonome,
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
#             with st.container():
#                 uri = role_photo_uri(card["image"], card["key"])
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
#                     st.session_state["last_patient_code"] = patient_code.strip()
#                     st.session_state["last_exam_cache_key"] = f"new_{datetime.now().strftime('%Y%m%d%H%M%S%f')}"
#                     st.session_state.pop("unet_diagnostics", None)
#                     st.session_state.pop("pulmovision_last_result", None)
#                     st.session_state.pop("pulmovision_gif_last", None)
#                     st.success("Analyse terminée. L’examen attend une validation médicale.")
#             except Exception as exc:
#                 st.error(f"Impossible de traiter cette image : {exc}")


#     if "last_exam_result" in st.session_state:
#         label, confidence, pil = st.session_state["last_exam_result"]
#         st.markdown("---")
#         st.markdown("### 02 · Laboratoire de visualisation multimodale PULMOVISION")
#         st.caption(
#             "Radiographie originale, segmentation pulmonaire U-Net, LayerCAM multi-échelle "
#             "recalé dans l’image et quantification des six zones anatomiques."
#         )
#         cache_key = st.session_state.get("last_exam_cache_key", "last")
#         meta = {
#             "patient": st.session_state.get("last_patient_code", ""),
#             "exam": "Nouvelle analyse",
#             "date": datetime.now().strftime("%d/%m/%Y %H:%M"),
#         }
#         render_clinical_viz(
#             pil,
#             cache_key=cache_key,
#             meta=meta,
#             with_downloads=True,
#             st_module=st,
#             viz_module=V,
#             find_model_fn=find_model,
#             find_lung_model_fn=find_lung_model,
#             load_model_fn=load_model,
#             load_lung_unet_fn=load_lung_unet,
#             grad_model_fn=get_pulmovision_grad_model,
#         )

#         st.markdown("### 03 · Résultat algorithmique")
#         visual_result = st.session_state.get(f"pulmovision_result_{cache_key}", {})
#         scores = visual_result.get("class_scores", {})
#         r1, r2, r3 = st.columns(3)
#         with r1:
#             st.metric("Classe prédite VGG16", "PNEUMONIE" if label == "PNEUMONIA" else "NORMAL")
#         with r2:
#             st.metric("Score du modèle", f"{confidence * 100:.1f}%")
#         with r3:
#             qc = visual_result.get("segmentation_qc", {})
#             st.metric("Surface segmentée", f"{qc.get('lung_coverage_pct', 0):.1f} %")
#         if scores:
#             st.markdown("#### Comparaison des classes")
#             score_a, score_b = st.columns(2)
#             score_a.metric("NORMAL", f"{scores.get('NORMAL', 0) * 100:.1f} %")
#             score_b.metric("PNEUMONIA", f"{scores.get('PNEUMONIA', 0) * 100:.1f} %")
#         if visual_result:
#             qc = visual_result.get("segmentation_qc", {})
#             st.markdown("#### Contrôle anatomique")
#             q1, q2, q3 = st.columns(3)
#             q1.metric("Ratio surface D/G", f"{qc.get('right_left_ratio', 0):.2f}")
#             q2.metric("Champ analysé", f"{visual_result.get('seen', 0) * 100:.1f} %")
#             q3.metric("Source du masque", visual_result.get("seg_source", "Non disponible"))
#             st.info(
#                 "Dice et IoU ne sont pas calculables sans masque de référence annoté. "
#                 "Les indicateurs ci-dessus contrôlent la géométrie, pas l'exactitude clinique."
#             )

#         st.warning(
#             "AIDE À LA DÉCISION UNIQUEMENT — le score VGG16 n’est pas une probabilité clinique calibrée. "
#             "Grad-CAM/LayerCAM indique les contributions relatives du modèle, pas une lésion confirmée. "
#             "La segmentation U-Net doit être contrôlée. Toute conclusion relève du médecin radiologue."
#         )




# elif page == "Validation médicale":
#     if not can_validate():
#         st.error("Accès réservé au rôle Radiologue / Médecin.")
#         st.stop()

#     st.title("🛡️ Validation médicale")
#     st.caption(
#         "Le radiologue compare la radiographie originale, le masque U-Net "
#         "et la carte d’activation VGG16 avant de consigner sa décision."
#     )
#     rows = get_exams("WHERE status='À valider'")
#     if not rows:
#         st.success("Aucune analyse en attente.")

#     for r in rows:
#         with st.expander(
#             f"RA-{r['id']:04d} · {r['patient_code']} · {r['ai_result']} · {r['created_at'][:16]}",
#             expanded=False
#         ):
#             im = image_from_blob(r["image_blob"])
#             col1, col2 = st.columns([1.55, 1], gap="large")

#             with col1:
#                 st.markdown("#### Imagerie de l’examen")
#                 if im is None:
#                     st.error("Radiographie originale indisponible.")
#                 else:
#                     # Originale et masque sont affichés dans le même repère source.
#                     try:
#                         render_clinical_viz(
#                             im,
#                             cache_key=f"exam_{r['id']}",
#                             meta={
#                                 "exam": f"RA-{r['id']:04d}",
#                                 "patient": r["patient_code"],
#                                 "age": r["patient_age"],
#                                 "sex": r["patient_sex"],
#                                 "date": r["created_at"][:16].replace("T", " "),
#                             },
#                             with_downloads=False,
#                             st_module=st,
#                             viz_module=V,
#                             find_model_fn=find_model,
#                             find_lung_model_fn=find_lung_model,
#                             load_model_fn=load_model,
#                             load_lung_unet_fn=load_lung_unet,
#                             grad_model_fn=get_pulmovision_grad_model,
#                         )
#                     except Exception as viz_error:
#                         st.image(im, caption="Radiographie originale — visualisation IA indisponible", use_container_width=True)
#                         st.warning(f"Visualisation PULMOVISION indisponible : {viz_error}")
#             with col2:
#                 st.markdown("#### Résultat algorithmique")
#                 st.write(f"**Classe prédite VGG16 :** {r['ai_result'] or 'Non disponible'}")
#                 st.write(f"**Score du modèle :** {(r['probability'] or 0)*100:.1f}%")
#                 cached_visual = st.session_state.get(f"pulmovision_result_exam_{r['id']}", {})
#                 class_scores = cached_visual.get("class_scores", {})
#                 if class_scores:
#                     st.write(
#                         f"**NORMAL :** {class_scores.get('NORMAL', 0)*100:.1f}%  ·  "
#                         f"**PNEUMONIA :** {class_scores.get('PNEUMONIA', 0)*100:.1f}%"
#                     )
#                 seg_qc = cached_visual.get("segmentation_qc", {})
#                 if seg_qc:
#                     st.write(
#                         f"**Contrôle segmentation :** surface {seg_qc.get('lung_coverage_pct', 0):.1f}% · "
#                         f"ratio D/G {seg_qc.get('right_left_ratio', 0):.2f} · "
#                         f"champ analysé {cached_visual.get('seen', 0)*100:.1f}%"
#                     )
#                 st.caption(
#                     "Le score n’est pas une probabilité clinique calibrée. "
#                     "La décision médicale doit reposer sur l’examen radiologique."
#                 )
#                 st.markdown("#### Conclusion du médecin")
#                 corrected = st.selectbox(
#                     "Conclusion médicale",
#                     ["— Sélectionner —", "NORMAL", "PNEUMONIA", "Indéterminé"],
#                     index=0, key=f"corr_{r['id']}"
#                 )
#                 observations = st.text_area(
#                     "Observations anatomiques",
#                     key=f"obs_{r['id']}",
#                     placeholder="Décrire les observations radiologiques...",
#                     height=100
#                 )
#                 comment = st.text_area(
#                     "Commentaire du médecin",
#                     key=f"comment_{r['id']}",
#                     placeholder="Commentaire ou justification...",
#                     height=90
#                 )
#                 action = st.radio(
#                     "Décision", ["À revoir", "Valider", "Rejeter"],
#                     horizontal=True, key=f"action_{r['id']}"
#                 )
#                 confirmed = st.checkbox(
#                     "Je confirme avoir examiné personnellement les images.",
#                     key=f"confirm_{r['id']}"
#                 )
#                 if st.button(
#                     "Enregistrer la décision médicale",
#                     key=f"save_{r['id']}", type="primary",
#                     use_container_width=True
#                 ):
#                     if corrected == "— Sélectionner —":
#                         st.error("Sélectionnez une conclusion médicale.")
#                     elif not confirmed:
#                         st.error("Confirmez l’examen personnel des images.")
#                     else:
#                         status = {
#                             "Valider": "Validé",
#                             "À revoir": "À revoir",
#                             "Rejeter": "Rejeté"
#                         }[action]
#                         parts = []
#                         if observations.strip():
#                             parts.append("OBSERVATIONS ANATOMIQUES :\n" + observations.strip())
#                         if comment.strip():
#                             parts.append("COMMENTAIRE DU MÉDECIN :\n" + comment.strip())
#                         stored_comment = "\n\n".join(parts)
#                         with db() as con:
#                             con.execute(
#                                 """UPDATE exams SET status=?,doctor_comment=?,corrected_result=?,
#                                    validated_by=?,validated_at=? WHERE id=?""",
#                                 (
#                                     status, stored_comment, corrected, USER["id"],
#                                     datetime.now().isoformat(timespec="seconds"), r["id"]
#                                 )
#                             )
#                         audit("Validation médicale", f"RA-{r['id']} : {status} / {corrected}")
#                         st.success("Décision médicale enregistrée.")
#                         st.rerun()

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

import pulmovision as V
from integration import render_clinical_viz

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
    APP_DIR / "RadiologyAI_VGG16(3).keras",
]
LUNG_MODEL_CANDIDATES = [
    APP_DIR / "PULMOVISION_UNET_VGG16.keras",
    APP_DIR / "artifacts" / "PULMOVISION_UNET_VGG16.keras",
    APP_DIR / "artifacts" / "lung_unet_vgg16.keras",
    APP_DIR / "lung_unet_vgg16.keras",
    APP_DIR / "artifacts" / "lung_unet.keras",
    APP_DIR / "lung_unet.keras",
    APP_DIR / "PULMOVISION_UNET_VGG16(2).keras",
]
PROFILE_PATH = ASSET_DIR / "profil_medecin.png"
PROFILE_EMBEDDED_B64 = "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"
HERO_PATH = ASSET_DIR / "hero_poumon.jpg"

# Photos des trois espaces professionnels, intégrées au fichier (secours).
# Utilisées automatiquement si assets/admin_workspace.jpg, doctor_workspace.jpg
# ou operator_workspace.jpg sont absents. Si le fichier existe dans assets/,
# c'est lui qui est affiché en priorité.
EMBEDDED_PHOTOS = {
    "role_admin": (
        "/9j/4AAQSkZJRgABAQAAAQABAAD/6xaJSlACEQAAAAEAABZ/anVtYgAAAB5qdW1kYzJwYQARABCAAACqADibcQNjMnBhAAAAFllqdW1iAAAAR2p1bWRjMm1h"
        "ABEAEIAAAKoAOJtxA3VybjpjMnBhOmY0MjgyNzc5LTk4YWMtNDRiZC04Y2I5LWYzMzdjOGU0YjlkMgAAAAOUanVtYgAAAClqdW1kYzJhcwARABCAAACqADib"
        "cQNjMnBhLmFzc2VydGlvbnMAAAAAuWp1bWIAAABEanVtZGNib3IAEQAQgAAAqgA4m3ETYzJwYS5pbmdyZWRpZW50LnYzAAAAABhjMnNoBGOckrQm9PY5Avwp"
        "wGdxHAAAAG1jYm9yo2lkYzpmb3JtYXRqaW1hZ2UvanBlZ2ppbnN0YW5jZUlEeCx4bXA6aWlkOjc1Mzg4NjBlLTUyYjktNDc3Yi05ZmQ0LWI1YzI3NTMzOGQ5"
        "YmxyZWxhdGlvbnNoaXBocGFyZW50T2YAAAHianVtYgAAAEFqdW1kY2JvcgARABCAAACqADibcRNjMnBhLmFjdGlvbnMudjIAAAAAGGMyc2hILUg0oIdmmaJx"
        "ky32DZjNAAABmWNib3KiZ2FjdGlvbnOComZhY3Rpb25rYzJwYS5vcGVuZWRqcGFyYW1ldGVyc6FraW5ncmVkaWVudHOBomN1cmx4LXNlbGYjanVtYmY9YzJw"
        "YS5hc3NlcnRpb25zL2MycGEuaW5ncmVkaWVudC52M2RoYXNoWCDxrvNyMMVjj7yyMAeTZxp/lF067NW2VSiyQ8ijHrytvqRmYWN0aW9ueB1jb20uYW50aHJv"
        "cGljLmNsYXVkZS5wcm92aWRlZGpwYXJhbWV0ZXJzoXgfY29tLmFudGhyb3BpYy5vcmlnaW4tY29uZmlkZW5jZWd1bmtub3dua2Rlc2NyaXB0aW9ueGZDbGF1"
        "ZGUgcHJvdmlkZWQgdGhpcyBmaWxlIGF0IHRoZSByZXF1ZXN0IG9mIGEgdXNlciBhbmQgbWF5IGhhdmUgY3JlYXRlZCBvciBtb2RpZmllZCB0aGUgZmlsZSBj"
        "b250ZW50cy5tc29mdHdhcmVBZ2VudKFkbmFtZWZDbGF1ZGVyYWxsQWN0aW9uc0luY2x1ZGVk9QAAAMhqdW1iAAAAQGp1bWRjYm9yABEAEIAAAKoAOJtxE2My"
        "cGEuaGFzaC5kYXRhAAAAABhjMnNohOnp3t0vhHlmTstoLzkNnwAAAIBjYm9ypWNhbGdmc2hhMjU2Y3BhZE4AAAAAAAAAAAAAAAAAAGRoYXNoWCCkZXfoNXVq"
        "BZIbsxpA3rQXV8OL8qbKakhgmHDZTQcjNGRuYW1lbmp1bWJmIG1hbmlmZXN0amV4Y2x1c2lvbnOBomVzdGFydBRmbGVuZ3RoGRaLAAACPmp1bWIAAAAnanVt"
        "ZGMyY2wAEQAQgAAAqgA4m3EDYzJwYS5jbGFpbS52MgAAAAIPY2JvcqVjYWxnZnNoYTI1NmlzaWduYXR1cmV4TXNlbGYjanVtYmY9L2MycGEvdXJuOmMycGE6"
        "ZjQyODI3NzktOThhYy00NGJkLThjYjktZjMzN2M4ZTRiOWQyL2MycGEuc2lnbmF0dXJlamluc3RhbmNlSUR4LHhtcDppaWQ6ZGQwOTEwMDMtODk5ZS00M2Uz"
        "LWEzYTctZjJmYTg1ZjcyYzUycmNyZWF0ZWRfYXNzZXJ0aW9uc4OiY3VybHgtc2VsZiNqdW1iZj1jMnBhLmFzc2VydGlvbnMvYzJwYS5pbmdyZWRpZW50LnYz"
        "ZGhhc2hYIPGu83IwxWOPvLIwB5NnGn+UXTrs1bZVKLJDyKMevK2+omN1cmx4KnNlbGYjanVtYmY9YzJwYS5hc3NlcnRpb25zL2MycGEuYWN0aW9ucy52MmRo"
        "YXNoWCBVMo1JmjyDgLnWK07XJdgmF1cwZWD7/gNkMqSqzkmo4KJjdXJseClzZWxmI2p1bWJmPWMycGEuYXNzZXJ0aW9ucy9jMnBhLmhhc2guZGF0YWRoYXNo"
        "WCA0y9bXVUHDU/wRxfcajkby9n3/qdW7Yt2Tb3zgxU+l4XRjbGFpbV9nZW5lcmF0b3JfaW5mb6NkbmFtZW9BbnRocm9waWMgRmlsZXNndmVyc2lvbmUxLjAu"
        "MGtzcGVjVmVyc2lvbmUyLjQuMAAAEDhqdW1iAAAAKGp1bWRjMmNzABEAEIAAAKoAOJtxA2MycGEuc2lnbmF0dXJlAAAAEAhjYm9y0oRZAhKiASYYIVkCCjCC"
        "AgYwggGNoAMCAQICFEDloAruwjnQvriD+gZCBT1nVRMAMAoGCCqGSM49BAMDMEkxFzAVBgNVBAoTDkFudGhyb3BpYywgUEJDMS4wLAYDVQQDEyVBbnRocm9w"
        "aWMgQ29udGVudCBDcmVkZW50aWFscyBSb290IENBMB4XDTI2MDgwNzE4NDM1NloXDTI4MDgwNjE5NDM1NlowRDEXMBUGA1UEChMOQW50aHJvcGljLCBQQkMx"
        "KTAnBgNVBAMTIEFudGhyb3BpYyBDbGF1ZGUgQ29udGVudCBTaWduaW5nMFkwEwYHKoZIzj0CAQYIKoZIzj0DAQcDQgAEmHoKa8tQGAUU1TS9QqU5W0Tp2N3X"
        "svlK7BfQt6YWKwEzd2R3/dzKPEUDdCjlLjp9fT+KFjRVnuZ9v0oXvTe3k6NYMFYwDgYDVR0PAQH/BAQDAgeAMBUGA1UdJQQOMAwGCisGAQQBg+heAgEwDAYD"
        "VR0TAQH/BAIwADAfBgNVHSMEGDAWgBTOUeIEgU5kWyP448TPmj6cwddcwjAKBggqhkjOPQQDAwNnADBkAjAxcx0UngF60stVjs5G4T2eiptsBk5mf9oCtfJP"
        "AUBl8qs/PEXa8+gk1/X5QJ2DVcYCMHBfXN31YapiSqYvlIWrDVDJKOvXMl+kkz37Wt0PBI8sw486Mq6JeOhT+lRR4b1HCaFjcGFkWQ2eAAAAAAAAAAAAAAAA"
        "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA"
        "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA"
        "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA"
        "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA"
        "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA"
        "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA"
        "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA"
        "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA"
        "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA"
        "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA"
        "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA"
        "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA"
        "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA"
        "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA"
        "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA"
        "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA"
        "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA"
        "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA"
        "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA"
        "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA"
        "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA"
        "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA"
        "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA"
        "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA"
        "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA"
        "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA"
        "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA"
        "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA"
        "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA"
        "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA"
        "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA"
        "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA"
        "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA"
        "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA"
        "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA"
        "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"
    ),
    "role_doctor": (
        "/9j/4AAQSkZJRgABAQAAAQABAAD/6xaJSlACEQAAAAEAABZ/anVtYgAAAB5qdW1kYzJwYQARABCAAACqADibcQNjMnBhAAAAFllqdW1iAAAAR2p1bWRjMm1h"
        "ABEAEIAAAKoAOJtxA3VybjpjMnBhOjIwZTgwYjg3LTA2ZjQtNGQyZS04NWEwLTEyZmQxOWM0Mjc1MgAAAAOUanVtYgAAAClqdW1kYzJhcwARABCAAACqADib"
        "cQNjMnBhLmFzc2VydGlvbnMAAAAAuWp1bWIAAABEanVtZGNib3IAEQAQgAAAqgA4m3ETYzJwYS5pbmdyZWRpZW50LnYzAAAAABhjMnNofJX0vIif9m3tPEJc"
        "KO3QAwAAAG1jYm9yo2lkYzpmb3JtYXRqaW1hZ2UvanBlZ2ppbnN0YW5jZUlEeCx4bXA6aWlkOjI0ZWUwZWIzLWE1YTQtNDBjMi1iODY5LTA0OWZkNWI2MDgy"
        "NGxyZWxhdGlvbnNoaXBocGFyZW50T2YAAAHianVtYgAAAEFqdW1kY2JvcgARABCAAACqADibcRNjMnBhLmFjdGlvbnMudjIAAAAAGGMyc2jVLZfwwRKyKuPB"
        "bS8/zQULAAABmWNib3KiZ2FjdGlvbnOComZhY3Rpb25rYzJwYS5vcGVuZWRqcGFyYW1ldGVyc6FraW5ncmVkaWVudHOBomN1cmx4LXNlbGYjanVtYmY9YzJw"
        "YS5hc3NlcnRpb25zL2MycGEuaW5ncmVkaWVudC52M2RoYXNoWCDPIMNtcGeQYhQ3ogwVWu+ArQ7NaEUkUbXDKnhX8mP84aRmYWN0aW9ueB1jb20uYW50aHJv"
        "cGljLmNsYXVkZS5wcm92aWRlZGpwYXJhbWV0ZXJzoXgfY29tLmFudGhyb3BpYy5vcmlnaW4tY29uZmlkZW5jZWd1bmtub3dua2Rlc2NyaXB0aW9ueGZDbGF1"
        "ZGUgcHJvdmlkZWQgdGhpcyBmaWxlIGF0IHRoZSByZXF1ZXN0IG9mIGEgdXNlciBhbmQgbWF5IGhhdmUgY3JlYXRlZCBvciBtb2RpZmllZCB0aGUgZmlsZSBj"
        "b250ZW50cy5tc29mdHdhcmVBZ2VudKFkbmFtZWZDbGF1ZGVyYWxsQWN0aW9uc0luY2x1ZGVk9QAAAMhqdW1iAAAAQGp1bWRjYm9yABEAEIAAAKoAOJtxE2My"
        "cGEuaGFzaC5kYXRhAAAAABhjMnNoqCJU0bq1cep6luob4KCbOAAAAIBjYm9ypWNhbGdmc2hhMjU2Y3BhZE4AAAAAAAAAAAAAAAAAAGRoYXNoWCDUufX4aVkQ"
        "j6fFt70NBWFnjPCynpUfaaxgAEYuoWRp4WRuYW1lbmp1bWJmIG1hbmlmZXN0amV4Y2x1c2lvbnOBomVzdGFydBRmbGVuZ3RoGRaLAAACPmp1bWIAAAAnanVt"
        "ZGMyY2wAEQAQgAAAqgA4m3EDYzJwYS5jbGFpbS52MgAAAAIPY2JvcqVjYWxnZnNoYTI1NmlzaWduYXR1cmV4TXNlbGYjanVtYmY9L2MycGEvdXJuOmMycGE6"
        "MjBlODBiODctMDZmNC00ZDJlLTg1YTAtMTJmZDE5YzQyNzUyL2MycGEuc2lnbmF0dXJlamluc3RhbmNlSUR4LHhtcDppaWQ6YWRmZDczYjMtYjdiMC00ODlj"
        "LTgyMDItMGU1NDNlZTc0MWE3cmNyZWF0ZWRfYXNzZXJ0aW9uc4OiY3VybHgtc2VsZiNqdW1iZj1jMnBhLmFzc2VydGlvbnMvYzJwYS5pbmdyZWRpZW50LnYz"
        "ZGhhc2hYIM8gw21wZ5BiFDeiDBVa74CtDs1oRSRRtcMqeFfyY/zhomN1cmx4KnNlbGYjanVtYmY9YzJwYS5hc3NlcnRpb25zL2MycGEuYWN0aW9ucy52MmRo"
        "YXNoWCBzB2lxnCL8W8qg7G15OclmZGpnHjvgs2pp07L9Nsq60KJjdXJseClzZWxmI2p1bWJmPWMycGEuYXNzZXJ0aW9ucy9jMnBhLmhhc2guZGF0YWRoYXNo"
        "WCDsVeNn0R3jKUlKJovGuu1NffzqgPc1TNesbxp5VowfjnRjbGFpbV9nZW5lcmF0b3JfaW5mb6NkbmFtZW9BbnRocm9waWMgRmlsZXNndmVyc2lvbmUxLjAu"
        "MGtzcGVjVmVyc2lvbmUyLjQuMAAAEDhqdW1iAAAAKGp1bWRjMmNzABEAEIAAAKoAOJtxA2MycGEuc2lnbmF0dXJlAAAAEAhjYm9y0oRZAhKiASYYIVkCCjCC"
        "AgYwggGNoAMCAQICFEDloAruwjnQvriD+gZCBT1nVRMAMAoGCCqGSM49BAMDMEkxFzAVBgNVBAoTDkFudGhyb3BpYywgUEJDMS4wLAYDVQQDEyVBbnRocm9w"
        "aWMgQ29udGVudCBDcmVkZW50aWFscyBSb290IENBMB4XDTI2MDgwNzE4NDM1NloXDTI4MDgwNjE5NDM1NlowRDEXMBUGA1UEChMOQW50aHJvcGljLCBQQkMx"
        "KTAnBgNVBAMTIEFudGhyb3BpYyBDbGF1ZGUgQ29udGVudCBTaWduaW5nMFkwEwYHKoZIzj0CAQYIKoZIzj0DAQcDQgAEmHoKa8tQGAUU1TS9QqU5W0Tp2N3X"
        "svlK7BfQt6YWKwEzd2R3/dzKPEUDdCjlLjp9fT+KFjRVnuZ9v0oXvTe3k6NYMFYwDgYDVR0PAQH/BAQDAgeAMBUGA1UdJQQOMAwGCisGAQQBg+heAgEwDAYD"
        "VR0TAQH/BAIwADAfBgNVHSMEGDAWgBTOUeIEgU5kWyP448TPmj6cwddcwjAKBggqhkjOPQQDAwNnADBkAjAxcx0UngF60stVjs5G4T2eiptsBk5mf9oCtfJP"
        "AUBl8qs/PEXa8+gk1/X5QJ2DVcYCMHBfXN31YapiSqYvlIWrDVDJKOvXMl+kkz37Wt0PBI8sw486Mq6JeOhT+lRR4b1HCaFjcGFkWQ2eAAAAAAAAAAAAAAAA"
        "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA"
        "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA"
        "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA"
        "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA"
        "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA"
        "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA"
        "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA"
        "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA"
        "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA"
        "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA"
        "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA"
        "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA"
        "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA"
        "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA"
        "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA"
        "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA"
        "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA"
        "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA"
        "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA"
        "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA"
        "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA"
        "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA"
        "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA"
        "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA"
        "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA"
        "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA"
        "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA"
        "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA"
        "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA"
        "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA"
        "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA"
        "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA"
        "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA"
        "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA"
        "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA"
        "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"
        "ue/vRRRXhrY7VTp22R//2Q=="
    ),
    "role_operator": (
        "/9j/4AAQSkZJRgABAQAAAQABAAD/6xaJSlACEQAAAAEAABZ/anVtYgAAAB5qdW1kYzJwYQARABCAAACqADibcQNjMnBhAAAAFllqdW1iAAAAR2p1bWRjMm1h"
        "ABEAEIAAAKoAOJtxA3VybjpjMnBhOmM0MDcxYTViLTJjNGMtNGE3ZC1iMDg1LWUxYWUxNzhmNTQ3YwAAAAOUanVtYgAAAClqdW1kYzJhcwARABCAAACqADib"
        "cQNjMnBhLmFzc2VydGlvbnMAAAAAuWp1bWIAAABEanVtZGNib3IAEQAQgAAAqgA4m3ETYzJwYS5pbmdyZWRpZW50LnYzAAAAABhjMnNoHJfN3HqgHHAOvsha"
        "kRYcHwAAAG1jYm9yo2lkYzpmb3JtYXRqaW1hZ2UvanBlZ2ppbnN0YW5jZUlEeCx4bXA6aWlkOjc4NWUxOThiLTAwYjAtNGE4ZC05ZWY1LTMyZmMxMDM3MzI2"
        "MmxyZWxhdGlvbnNoaXBocGFyZW50T2YAAAHianVtYgAAAEFqdW1kY2JvcgARABCAAACqADibcRNjMnBhLmFjdGlvbnMudjIAAAAAGGMyc2jUBVxhpPzRza0Q"
        "z08MOuq8AAABmWNib3KiZ2FjdGlvbnOComZhY3Rpb25rYzJwYS5vcGVuZWRqcGFyYW1ldGVyc6FraW5ncmVkaWVudHOBomN1cmx4LXNlbGYjanVtYmY9YzJw"
        "YS5hc3NlcnRpb25zL2MycGEuaW5ncmVkaWVudC52M2RoYXNoWCDhdIEnT76p8JZyVBUM/whEVdMNBguNr+YS8TaYqBXTLqRmYWN0aW9ueB1jb20uYW50aHJv"
        "cGljLmNsYXVkZS5wcm92aWRlZGpwYXJhbWV0ZXJzoXgfY29tLmFudGhyb3BpYy5vcmlnaW4tY29uZmlkZW5jZWd1bmtub3dua2Rlc2NyaXB0aW9ueGZDbGF1"
        "ZGUgcHJvdmlkZWQgdGhpcyBmaWxlIGF0IHRoZSByZXF1ZXN0IG9mIGEgdXNlciBhbmQgbWF5IGhhdmUgY3JlYXRlZCBvciBtb2RpZmllZCB0aGUgZmlsZSBj"
        "b250ZW50cy5tc29mdHdhcmVBZ2VudKFkbmFtZWZDbGF1ZGVyYWxsQWN0aW9uc0luY2x1ZGVk9QAAAMhqdW1iAAAAQGp1bWRjYm9yABEAEIAAAKoAOJtxE2My"
        "cGEuaGFzaC5kYXRhAAAAABhjMnNoHlk+HJ+nxth6Is1/RZ18ugAAAIBjYm9ypWNhbGdmc2hhMjU2Y3BhZE4AAAAAAAAAAAAAAAAAAGRoYXNoWCAN9ORR9E5u"
        "dzPgO5deTfV6wZJnhWDeGESs23r3EB/Xp2RuYW1lbmp1bWJmIG1hbmlmZXN0amV4Y2x1c2lvbnOBomVzdGFydBRmbGVuZ3RoGRaLAAACPmp1bWIAAAAnanVt"
        "ZGMyY2wAEQAQgAAAqgA4m3EDYzJwYS5jbGFpbS52MgAAAAIPY2JvcqVjYWxnZnNoYTI1NmlzaWduYXR1cmV4TXNlbGYjanVtYmY9L2MycGEvdXJuOmMycGE6"
        "YzQwNzFhNWItMmM0Yy00YTdkLWIwODUtZTFhZTE3OGY1NDdjL2MycGEuc2lnbmF0dXJlamluc3RhbmNlSUR4LHhtcDppaWQ6NzQ3ZjdiNTEtNTAzYi00OWQ4"
        "LWE5NGQtYzA3ZDcwNjZkNDg5cmNyZWF0ZWRfYXNzZXJ0aW9uc4OiY3VybHgtc2VsZiNqdW1iZj1jMnBhLmFzc2VydGlvbnMvYzJwYS5pbmdyZWRpZW50LnYz"
        "ZGhhc2hYIOF0gSdPvqnwlnJUFQz/CERV0w0GC42v5hLxNpioFdMuomN1cmx4KnNlbGYjanVtYmY9YzJwYS5hc3NlcnRpb25zL2MycGEuYWN0aW9ucy52MmRo"
        "YXNoWCBvhXuFC5BreXN+wH1J29HmIV5da3faMxKR/tq4imTLKaJjdXJseClzZWxmI2p1bWJmPWMycGEuYXNzZXJ0aW9ucy9jMnBhLmhhc2guZGF0YWRoYXNo"
        "WCCDWO14p2ZJJ9E9pIrMDQ2RA00Jo8Fy11UB9CuCOBuIp3RjbGFpbV9nZW5lcmF0b3JfaW5mb6NkbmFtZW9BbnRocm9waWMgRmlsZXNndmVyc2lvbmUxLjAu"
        "MGtzcGVjVmVyc2lvbmUyLjQuMAAAEDhqdW1iAAAAKGp1bWRjMmNzABEAEIAAAKoAOJtxA2MycGEuc2lnbmF0dXJlAAAAEAhjYm9y0oRZAhKiASYYIVkCCjCC"
        "AgYwggGNoAMCAQICFEDloAruwjnQvriD+gZCBT1nVRMAMAoGCCqGSM49BAMDMEkxFzAVBgNVBAoTDkFudGhyb3BpYywgUEJDMS4wLAYDVQQDEyVBbnRocm9w"
        "aWMgQ29udGVudCBDcmVkZW50aWFscyBSb290IENBMB4XDTI2MDgwNzE4NDM1NloXDTI4MDgwNjE5NDM1NlowRDEXMBUGA1UEChMOQW50aHJvcGljLCBQQkMx"
        "KTAnBgNVBAMTIEFudGhyb3BpYyBDbGF1ZGUgQ29udGVudCBTaWduaW5nMFkwEwYHKoZIzj0CAQYIKoZIzj0DAQcDQgAEmHoKa8tQGAUU1TS9QqU5W0Tp2N3X"
        "svlK7BfQt6YWKwEzd2R3/dzKPEUDdCjlLjp9fT+KFjRVnuZ9v0oXvTe3k6NYMFYwDgYDVR0PAQH/BAQDAgeAMBUGA1UdJQQOMAwGCisGAQQBg+heAgEwDAYD"
        "VR0TAQH/BAIwADAfBgNVHSMEGDAWgBTOUeIEgU5kWyP448TPmj6cwddcwjAKBggqhkjOPQQDAwNnADBkAjAxcx0UngF60stVjs5G4T2eiptsBk5mf9oCtfJP"
        "AUBl8qs/PEXa8+gk1/X5QJ2DVcYCMHBfXN31YapiSqYvlIWrDVDJKOvXMl+kkz37Wt0PBI8sw486Mq6JeOhT+lRR4b1HCaFjcGFkWQ2eAAAAAAAAAAAAAAAA"
        "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA"
        "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA"
        "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA"
        "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA"
        "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA"
        "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA"
        "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA"
        "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA"
        "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA"
        "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA"
        "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA"
        "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA"
        "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA"
        "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA"
        "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA"
        "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA"
        "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA"
        "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA"
        "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA"
        "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA"
        "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA"
        "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA"
        "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA"
        "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA"
        "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA"
        "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA"
        "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA"
        "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA"
        "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA"
        "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA"
        "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA"
        "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA"
        "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA"
        "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA"
        "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA"
        "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA"
        "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA"
        "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA"
        "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA9lhApxJ/xJwiqrr0YSTUbCDEBClHBQ2lqxIUaE3CrBEFo5g3"
        "vfqI8vCqH//k2+Mgq3qtYA00u8nMxPPJbvmGH97Ik//bAEMAAgEBAQEBAgEBAQICAgICBAMCAgICBQQEAwQGBQYGBgUGBgYHCQgGBwkHBgYICwgJCgoKCgoG"
        "CAsMCwoMCQoKCv/bAEMBAgICAgICBQMDBQoHBgcKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCgoKCv/AABEIAUMBZAMB"
        "IgACEQEDEQH/xAAfAAABBQEBAQEBAQAAAAAAAAAAAQIDBAUGBwgJCgv/xAC1EAACAQMDAgQDBQUEBAAAAX0BAgMABBEFEiExQQYTUWEHInEUMoGRoQgjQrHB"
        "FVLR8CQzYnKCCQoWFxgZGiUmJygpKjQ1Njc4OTpDREVGR0hJSlNUVVZXWFlaY2RlZmdoaWpzdHV2d3h5eoOEhYaHiImKkpOUlZaXmJmaoqOkpaanqKmqsrO0"
        "tba3uLm6wsPExcbHyMnK0tPU1dbX2Nna4eLj5OXm5+jp6vHy8/T19vf4+fr/xAAfAQADAQEBAQEBAQEBAAAAAAAAAQIDBAUGBwgJCgv/xAC1EQACAQIEBAME"
        "BwUEBAABAncAAQIDEQQFITEGEkFRB2FxEyIygQgUQpGhscEJIzNS8BVictEKFiQ04SXxFxgZGiYnKCkqNTY3ODk6Q0RFRkdISUpTVFVWV1hZWmNkZWZnaGlq"
        "c3R1dnd4eXqCg4SFhoeIiYqSk5SVlpeYmZqio6Slpqeoqaqys7S1tre4ubrCw8TFxsfIycrS09TV1tfY2dri4+Tl5ufo6ery8/T19vf4+fr/2gAMAwEAAhED"
        "EQA/APze+C/wx0LVLuLxL4yiSWEuDbWLn5XGfvOO4/2fzr6W8ZeL4NJ8GW1pZWoSNIgsSRphVHYADgCvmT4cXV5qGu2tmt4xjEqjbnjGa+0PHPw40s/DPT5v"
        "IG4wqSxHtX63PF1cW5TPzSNCFC0T5O+I3xLv9OclIcknGK4iLxt4g1u6VZXKrnn6V3Xxh8NxW2qGIRDG7piua0vQokkBMY59BXhVfbSq2uelSVJQvY+x/wBg"
        "GJLzw7LmHdzycV7hr3hSK9umCwjOem2vL/8AgnPpcZ8OzFIx989q+kLzSI3kb90M57V9Dh7KjG/Y8etrUfY8gv8A4YW9wCzW/X2rEv8A4L20xyLb9K9vl0Vc"
        "EmKq8+iK/Rf0rV2Zlqj591L4DQyAlYsfhWHqHwFn3HygQPpX0nPoMXXy+h7iqdx4ei53R9faodOL6Fqckj5kuvgpqsBIjDcelVT8LvEltkoz19MXHhu37QD8"
        "qpT+G4ACWgH4Cp9lEaqs+brjwT4tthlWkNUZ9L8ZWh4Vzj2r6Tm8M2zNn7Mv5VmXnhO1lcg24/KpdHsxqpc+exqvjKz+8khxVm18e+KLVR5sUnHXrXst/wCB"
        "rBuDag/8BrLu/h9pzEk2owO2KTpzWzH7SPVHmv8Awt3V7Y4mVse4q1Z/HGRCBMSPrXU6n8MtJnQ4t1Bx0xXL6p8KbAkmNefYUn7dbMFKk9zYsvjfaSAB7lR+"
        "Na1v8XNKuFCm7UZ6815lqXw1eAkxcViaj4V1S0J8mZuPSodWtHdDUacj29viHpzrmO9T65qIePYm+5fp+LV886kfEtiDsmfr61hap4y8U2S7RK+fqah4xx3R"
        "aw0ZbM+n5viDZxRnztRT/vqsrUfi3o9spC3QY/WvnXSvEPiPU8CSdxketb2n6Vf3IBuJ2bPvQsXKWyB4eEd2el6j8aFkYpbNzWXP8R9XvSfLLVj6V4UiZwWQ"
        "n3NdNpnhq2iAzCDx6VpGVWRnJU1sZg1TXL0cufwp0elahdNumZq6qz0O3CgCLr7Veh0JMfImM+orVU29zLnSOVtfCEMmGlXOa2LDwLYHBZQPwroLPQPmHy/p"
        "WxaaEAowP0q1SSD2jPRv+Cc/gW2P7S9msZ6Wx7e9fY/7dvg+O2/soKc5Ydq+af8AgnVpMkX7TllhD/x7H+dfY/7d2mSudKOzgN6VzSm4YyEU+jO6jFTwNSTX"
        "VHymuhmDBxU1raMsoz+prfu9ObPK9vSo7PSx5o+Tmu5u5yWtsQW1kWOdma1LHTtzAFBj3FX9P0tSR8gGfatjT9LUTqNuefSsnJIqMGyXQNBWVF/dY98V12j+"
        "GA2CI8/hUvhvSE2KQoHrxXY6PpsKYwOT3xXHUqtHZSoozLPwsuwYhA+oq/H4biTBaMce1b1tYhcfLVsacD82z865JVpM6lSictPoMYTdsx+FUjokBmG5Cfwr"
        "sbvTmCEgVnDSne4yFHAojUv1B0z4w/4KC6fClo6iHIEROCK/LP45/AnR/Gl3cap4O0+Gx1fBYxxqEiuz/dYDhXPZu/f1H60f8FAtP8yKdAhytuc1+b2sQvB4"
        "gIZe/T8a9SM2qUTzJpe2kfE11BeWVzJZXsLRTQyFJYpFwyMDggj1Bor6g+KX7Kdv8UvFbeMtGvxZtcQIL1FUYkmGQX+pXZn3zRWykhc0TzX9nL7Ze6pBcXIO"
        "43Q/mK/RzxZotxP8K9NlYEDyU5/CvgD9nKyH2+1Kx9bofzFfph4m0aWX4PaYRGf9SnP4V5mXx/dO514p/vD4Z+NuhAa5wuOeRXG2mmATrF5det/HPRnTXiGT"
        "v6VwVtppOoIqjr6VnUp2mKE/dPsn/gm/owbQbhNufmOOK+mrjQlMjFY8c9K8Q/4JsaGP7EuCV/jNfT13pCLKy+Xk5rvi+WKRy8vNdnCXeilV/wBX+VU5tEfH"
        "MR/AV3NzpiAfNH+lV5NMjAwFx7VakyeSxwsuhyEEBTiqk+ik87c+gxXeTaXETtxyemB1+lXdJ+DvxB8VDPh3wTqN0rdJFtSin/gT4FU5WWpm+WPU8rudIIXO"
        "2s+50sEZKCvcNQ/ZK+PJjO3wGOBna2owA/8AoVc1rH7M3x60sl734S6zsH8dvCkw/wDHGP8AKhVKX8y+9GXtIt6M8nuNOxxt6+1ULjTiXOFrstT8P32lXjWG"
        "rafPbTocPBcwtG4/4CwBqjNp0BLHHbFVc0T0OLvNOJOdhP0FZ95pW5SNpHvXbXmmr2H6Vm3+mHnCZA68UxNM4a+0vHRcisXUdLXBUJ+ld1faWAcbetYeq6aV"
        "BCr+NNK5m7o4PUtLY5yB+Vc5qemABs4rvtU08gEkfp1rm9ashtJ2j8qmUUxxk7nneuadEVYbMke1cX4h0WFgWMQ6+lemazaNtZggrkdbscqdwwfXFcVWmmdV"
        "ObMDw/o8adI8e1dfpOmKQMIPxFZ+g2K7AQPzFdfo2nKQFVcn6U6VNWCc2T6Ro4kwAuK6Cy0YEAFc+9P0bS2Uj5K6Sz0whQFWuyMLI5ZSbM600UbcgDNXrbRG"
        "IyIzWvZaWo+8vX0FaVtpgxkLWlhIyLHRmB+dOPetW20kKo+TrWna6WuQdvatCGwC9UxT2CzbPT/+Ce+n7f2mrDKf8up6fWvsf9t7TxImmjy/4q+Vf+CftlH/"
        "AMNLWLAf8ux7e9fYn7Yln9qm0uFVGS3evJxMrZlT9Gexg4t5dU9V+h8u32lZY/Jj61Da6YnmjI784FdXq2kqk7Iw+nFVLfSQJgVXv0rsckcrg7kdlpMZI+Wt"
        "Wz0j51Kp3q1Z2GCAVH1xWrY2W2QZX9KynM2jE0/DmmgIuQRXW6VYNwMZrH0SLKrlAPwrqNKRtoworz6zdztpJWsWray24O2rq2nHAGcdCKdZoMjcK0EgjZQc"
        "4/CuOUmjqjFGRe2n7g8DOPSqmkWatO25c8elbt9DELdsjOKpaBCklwwVOg60Rn7oSj71j4x/b6jP2q9jVeBbtxX5qeJox/wkhAPU1+mv7fNt/wATO/Uf8+71"
        "+Z3iaPb4mJK5+b+te4taEfkeHPSvI1LVZordBGxAK54oqeFSYEI/uUVWojwT9mq1DTWj7eTdj+Yr9ULjRkufgppjGPnyE5/Cvy7/AGZ490trg9LscfjX6xaf"
        "YvdfBPS/l/5YL/KubCK1M6a2sz4f/aH0gw6+2IuM+leX2tk39sxjy+9e8/tH6UE8QMNh4PWvJLfTgNfjXZW9SF3c5Izs2fb/APwTT0iSbQrgBf4z2r6evdBd"
        "ZWynevCv+CZWmodCuVK/8tD29q+ndXs7O2Z5ry5SCFT80sh4+g9T7CrSlKooRWo/aU6OHdSo7JdWcNc6HI8ixpEzsWwqquSTVyTwr4a0KP7b431gW4XB+xWz"
        "Bpj7MTwn05Ncd8ZP2gLfwPBJbeFEMfy4e6cESN9O6g+g5+lfH3xS/a81XWNffRW1K4knJObWzbcVH+03SP6/er6/L+GpzpqpiJWv06n5vm3GVarWlQy+Oi+0"
        "/wBF+rPvDQvjv8KdL8Qw+EfCOnQJfXDbUjtIhPcMQMnfI3Ce57V718JdTv723l1bWJVFkmPJ86UsGbPLkkYAHTHQ9q+Bf2ZtMtPBXhN/HXi+GFb29tvPZpWO"
        "yOHOQpJ52jqx6ytgDgV9Qfs1/tJfC/4iXd58MH8WXn9qTQmVbHUrIpBcoATuhYjGAOcGozzKKdHCy9hB2W73fn/T/wCG8nKs0xFXFp1qnM3td9T0T9oTRvir"
        "pemz+LvhL4cGvKYy8+mwXgjuV4+9Cfuyg9k4IrxT4K/toweINdXwRr+o33hnW45TEYNWVvJkYEgLIpAMTdskYJ716O/iu88O+Irvw3omj3bmEAmC01F43def"
        "mVH4GexBP5Vw/wAYfh/YfGEW9trXgy5PiAXCS6PrWyMThATuErrwyAcbXrkwFClGl7DExTi9paKSXmm2mu+zt3ZpmEqtas6+Gk4y6x1s35NWaZ79eaLo3xBt"
        "h4e+K3gnTdRRoC6G4jEgdecskmNwI6nn6V4/8Vf+Cfen6zZy+IvgLq0jSct/wj+oz58wcnEEx78cK/4EV6/4P0GbRbKx0G5nuJm0yFHTfEfLKFcOFk9z82e1"
        "dFYLJoLS/wBks7Qgs6QtHzGSTlSP7pOMfpXydaTpTfsJW8vsv5een+Z9dgMRi6EI+2u11vq+n5an5z+JfBWv+E9Xn8P+JdEutPvrV9txaXkJjkjPuD+hGQex"
        "NYt3pnBBH41+lHxj+Gnwv/aY8Kx6T4mgNhrVrGwsNXhjBntWH3lb/nrHnqh9Rivg/wCMvwo8X/B3xtceCPGFmgmjXzba5tyTDdwHO2WMnnacYIPKkYPqdsJi"
        "niPdmuWS3X6ryPpI1cPUSdOV0eZahpi9u1c9rGnqCcrz61299Z5B+U81g6lY7shV/Gu7VEys2efatZnDELmuX1ezIB3L+lejatpnykbOa5XW9NfDYHP0pt3R"
        "nqjzjVrBTuDCuV1uw/dnjvXoWs2G3O5QK5XW7MeWcetc9RNmsWY+g6bkZAxz3rsvD+nYIytZXhuxDAAp9K7XQ7ABVO3rVUoim2XtLsQAAF/St6ysl4BU1X0+"
        "1wRgVuafb8jOa6DIfY6eOoHFalvZYAJjNPsrZQo4/StO3tCQMDNBaRXt7MkYA/MVais/lH+FWoLUMTkYq1BakdFGM0lZFJI9X/YBsyP2j7UkjP2X096+xP2p"
        "LET6lpa4JOTXyb+wRahf2i7Viett/Wvsb9pG1E2r6WpXueleHjZWzKH+FnuZfG+Xz/xf5Hz9rOlYu3GwZ+lZjae4mwOPpXaa/p4W9bAHPtWNcW0aShivNdMa"
        "l0YzhZsq2dkVwT+ZrSsoQrAsMiohkj5UP5U4LdMflTHpmlLUlM39LnjTpLj2xXQafeWq43yge9cPDFe5GWx9Kv2ayrgyXR+mawnTTN4VGjv7XUbQyBFmU++a"
        "0/tKbV2AdPWuH0ueyt3WR5C2Md66KHxNpcarhASB3rjqU2nojqhUVtWW9Xu5EtHcRHGOtHgJvtfmySdh0NZev+LYJLF0iUdKu/CQT6nFNKOmTxUuLVFtjUk6"
        "iSPkv9vmNBquoY/59mr8y/E8W/xLhRnn+tfpz+3rZMmtaimM4tm/lX5m+IIWHirB/vf1r3Kavh4ni1navI2bTTy9pGSv8HpRWtZ2xNpHxn5aK3UTDmPnT9mC"
        "0LPAxUjbdD+Yr9dvC1kr/A7TG2Z/cLyfpX5PfsvwAIjAdLofzr9cPBsTS/ArTSoHFsp6e1cdFctNHe9ZM+Pv2mrIprmQg5PpXjCwoPEMQIwa99/aX09ZtYyo"
        "5zXnvwk+COs/GH4p2nhnTp/s1nBCbrWdTb7tlaKfnk/3j91R3Y+xr0Y0pVLJK7Z5NerCjzTk7Jas+yf+CbML6Z4Ovdbmt2aH7V5MJxgSyYyVU9yO/pXsHjrX"
        "NTudWe81G4QKFPlxR42qPRR6+5rN+D+maFonhiytvDmlG00ixiFvpVnEpOxAQPMbHLMxySepJPaovG8WnWt1LfajqaDzV8zBUuAAcZZhwq54Ir6bB4Clhquv"
        "xW1/yR+ZZznOIzGNo6U09F+rPjz9uTx/L4G0ufxZPeQrPho7GNZskuwwNq/3x1LHj0r5t/Y9+GnjD46/EYNaWEk1nBMJb2QE/Nk464xvc5GT2yah/wCCkXxA"
        "l1X4s3HhzSt0ttZuSAGz856qpHqcEDsK9c/Zt8V23wV+CsWh3WsjSbrUrRzbrDaNJNqNyyDzTuH+rVEO0MehyRX2EG1NRj9lL73t9x8xf6vlftWveqt2t2W/"
        "9eZ037Z/x9vfB2jRfD3QmiS5e7RJJYXVhLJEAqMFHAijx5arn5juY1594R/bq+Ouh6novivRPFTadLpN+straACS3mYcSGRCuWU91BxzgV8+/FH4paTfazc4"
        "1GSaG1leLzpLUqFK8HaM544yx69R1rvf2U9E0jxV8RB8UfH80154Y8KSwy3K+Vkahe4zb2cS/wB4nDkdlXB61yV50Zy5E7rt+f8AXyPTwmDqUMNGc42e99fk"
        "vyP1Vf8AaJl+L2i6FqOp/Ba3sNXmMTXi3+sFVsoHUs9xGY/3gQddr4xuAFej+EfHOg6DqE0lvLbXl2qrJLLeq0UCHn5wF5fAIODyByRzXxB4f/aCsZHmtPD+"
        "mxWkl+Wurme9uT508zk7o+PlSUgZWNiUQDjmu28I/EnxJe36z6n4mltXgja6TU2ZJ51jGRudE6sgGDxlgea8OeU05U3BaR10u/XzdvT8T0I5hUpzUrXk7dEj"
        "7v0r4nahqe2aYxWYhYmRLe58+B05w4789164rptK8SQ3d2twurrtZMGNUOCnJIAOCGB75r5O8GfFlLK3to3uLpxf6e8sOolfszbQ5ChV5AduSCevfpXVW3xP"
        "8S6is+kQeKLjVNQspRPb211aBGaFc4Z3HBUj5eO4z3r5+tkPNK0LJf169e7R6f8AbU1G9TV/1/WiPpC61C3uokvLxlSaNz5NzGwCk89B1JOBkd8VzPx6+FGh"
        "/tC+FLfQJruG11myZpNG1VomCK5HzxOcZMb45/ukA9q5rwjqepaheRytES89uZbaynbDFBu3Ox6rEG49elepeG7+81SE2OpTrJNGD+7hXbDgZwVz6DncfTmv"
        "n8bhvqUk09V+H9deh35djZ16t4aN/j6/1c+BviX8I/G/wv1uXw/478OT2E6HCM65inHOGjkHyuD14OfauJ1HTEYFtuPxr6c8ff8ABTn9k/4p/Enxv+xx4daf"
        "xFqmmeG5pbbUprT/AIll5dhtsospTzI1sWV2dPlYhgudpNeEappVlsOGHT86vB4qWJpc7X3bO2j9NejPtFCpF8lRNSVnZpp2aun811PN9XtFG7C/WuS1y0B3"
        "HbkGvSNa0yIbio/MVxmv2eQwQdutd0dTKaZ53rlmjKyqmD9K4/XLAhSSnf0r0LXLJiCMZrldcsy0eMD3qZq4ovUzfDlmQB8vFdpo9mQoyOKw/DlhhQMV2WkW"
        "RCjA5ohZDlqy1YWo4G3Nbun2rdl4qtYWhAGQR+FbNhZ9CD9c1oSkWbG2JODg1pQ2YXBC/rTbK2OMKP0rSgtQQCQc1LZok2RwWy46ZqxFASOB35FTx2wH3fTp"
        "U0UC9x+NSUketfsFQAftGWgKf8uvf619l/tEwRjU9NZ17nHFfH/7BkYP7RNof+nU/wA6+xf2i0xqOmgDo3rXgZg7ZpT/AMLPfy1f7BP/ABf5HkfiCzX7QSUy"
        "PcVzt5bJ5mdn5iuy1+JWfG05x3rnby2+fBFbU52RFWOplHcDgKOKFdzgMwFW30x36Y7e1SR6OcgkD8a15omHLK+hUD4PD/WpY0DDCZz9KvR6UqjJH6VagsI0"
        "HI/SpckUot7lGC1unACirUenXpAJJrVs7dNo4A96txwJ2x164rKVQtUznNTsbiKzYknpzXefs/7Bp84kGeTXPa5BELBgwzx6V0fwLObWZF4HNY4iSlh2a0Iu"
        "NdHy9+3nbrJrOqEKP+PZ/wCVfmL4itCPFmNv8R/nX6i/t0W7vqmqsACBbvk/hX5keI4tni/G3+L+texh0vq0fkeTif8AeJHRWNiy2cXyD7lFadlahrOI4P3B"
        "2orpRzXPnj9liyR7f5l6XI6fWv12+HOmRyfALT2K5/0VSPyr8k/2VIw0Mi9xcD+dfr78I44ZvgJp6N/z6L/KuH4aaPTprmkz5A/aN0+afXltrW3eWWSQJFFG"
        "Ms7k4VQO5JIH41neI/FOn/s9fD9vB+nzLLrOoXUba9cwtkGbIAhU90iBx6FiTXoPxZ1TTPBWs3vxDu4kkmsMwaNGw+9eOCBJ/wBs1Jb6kelfHvxX+IlxeRNe"
        "pciQ2xEwLHIdt+QT7kjke9fpfC+W0lh/rdVf4f1Z+NccZrWq45Zbh3po5289l+p+n3wb1a7j+Hlq2pW7REQKFnBMySKVU4VE+bOPzNcz8T/G8+madqmsa+AI"
        "IYSy3OwDCYAUyJ2U9AD0IzXEfsEfHPwX4/8Ahpb6hpV/dPO+Uuobr95JE643R5U5UA859CAKy/21fidF4Z8B3OiTXErR3kzKS9vxZHK8Mw4kRiehyVzXbTwl"
        "8wkkrpu9/Ly/q35Hx+JxcqeCUXpJaW632sfnN4/u2+I3x+ksrOUraS6rvm3fN5cMbb3A9SMfjmvVviV8XIV+Dk/iK0tHhkXUFg0ea6QCQMw+ecDqEwMbOgz3"
        "rxvwhfx2njXxBfSNsdJ3tIBnlssXYqfUKOvoad+0D8QCnh7SfBsU5As0M9zKF3Ezy4PTuwXAx0716PtFSwlWtJ7t/wCS/U9GeElisfhsLGN4xUfutdvzv7qP"
        "PtU0y48U6jHYaDGZLnUr1VhgDZ3knCL+LHPuBX1aLPw18OfAui/B3SNcgtYbC3YXErW7yC/vnXdcSsV+4yn5Q2c4xivC/wBmTw7b32oSeO7tXeK0LRWMxTks"
        "P9ZIB6/wL6MxPSvT9O1nX9f1KPWPtEX2EMR/ZkhDQpbJnKK3XzEP3pD16CvNwdCPsvbNe9Pb0XX5v8D1syxLeJWHUvcpXv5ya0Wz2X6nqXheDxV4o1qG7lW3"
        "lVIIVtJVkLTQADZ5OSArNjHJHy+pNemeBfD1x4Bu4I9X1G2SS9nZFW6vFWV2GTLcjafmUqcbT1IzivJtE8T6poOqXDDVjd6jLAkkjzJthgO07ZWI4fapG2Hr"
        "3Navhu21O6dJbuETy2MjIySldz27MWSXcx4Qv8xc9Oh616EcJfbRHhVsxjCN3rp6HuXhz4tXk8dvYeFdcu4ruyvbhpxEg8p0lzhk3Z3I4B2j+A816/4F8Y6t"
        "4d1tlsLI3+rNZGa5jvLjZDZrliJp5M/eBP8AqxwcV8m+HPi34ftrnUfDnhpB9v1GJrWPWRlLdDljPBbOxw8vBIb7oHArp/FH7QXw6/Zk+F0fxN+PnxDgh0q1"
        "gNj4f06D95qGusjsY1SMnM0wJ2+bjy1wSSa5MbTwdDCzqVJJRV7t6ef3f168dHEZjisZCjRjJzlblild9vvPvfwf8VfCPhPw7J4y8eaxpFnbaYWu9d8S3d6w"
        "j2ndtkYtgJGeAsYyzcYBrzhP2zbD9qLxjceBtIivfDvw7kQopu1a3v8AxQCT80g4a1sz/DFkPJnLYHFfn94R/bp/4ak8babrfi6NINDtboy6B4QWTfa2Tkki"
        "aUn/AI+bvP8AGw2J0QDGa+ior7SJiurxEwS796GJiys3OfcH17V/M/GHFVHF15U8E/3aer7+nZf1sf1/4Z+HNTA4eGMzVXrW92OjUPN95fgvN6no/wAbvgZ8"
        "PPC3ivRPFnh3SYIotNlZtHngjCNZlkKPECuPkZCV29CDWXcWzOPlORjg5rC8X/GqW58NRabqEpeONuecnI/lWr4D8S6b4q8Om4gcNJbSeXIT16ZH+favG4Dz"
        "yNPN6mXL4Jrnj5SS95L1WvyPu/Enh91clo5m1+8p+5J94t+635p6fMzdW06Qhjya5LXNOdd3y/XNd/qsZO7Iz9K5bXrXcp4r9jTufhM42PNtcsOW4rldZsQV"
        "IIxz6V3+uWRJYVzGqWIPBUnmraujG1mUdB00KgYjNdZpFmCAdtZui2I2qGX8BXUaVZYUAKfyqUrFXLNjY7sHBxWxY2JGMqKjsrYgDjPrWxZ2iqOFPSgpILa2"
        "C8Cr0EJABAp1vBgcqPxqyIj2A6dKi5oojFhJHzDNPihwSNtSKgJ5H5U9VBIGT+VK7HY9c/YQjx+0Ta4H/Lqf519iftEfLqem59TXx7+wwVX9oe0wf+XY/wA6"
        "+vf2iHH9r6aCwHXivAzH/kZ0/wDCz3st0y+f+Jfoeea2gLszHtWHMFzuzW5rsgGcntXOz3OM5AH4VcNUFW1x6LGecZ571YiVO+PwrOW+BPD/AKVbtbpGbP8A"
        "WrdzJFpIV7Ln8aljU9sVFHPGOrfhUiSrnI4qLsq2pYiIVRubv2FTLIgPU/jVRbhBzuH1pwuEzu31D3Hcj125AsmGe3Wt/wCA9zmOdQ/rXKa/Ops2we3Wtn4F"
        "XsaRXBLetOpG9Bjpv98jw79tuMSXGqvj/l3fp9K/MbxXasPGKbVzluOfev0t/bO1e3e51RC+f3Lfyr83PFtxA3jGI4C/MeScd69bDvlw6T8jycTriHY7LTbO"
        "X+z4f3f8FFaGnPG2nwkSJ/qx3FFdSuc1z5s/ZQtQ88qHI/fA9a/X74I6Z5/wOsI2bg2g/lX5E/snIf7TkjA6yiv2O+ANoo+DWnFzwLcZ/KuKbapRt3PUor32"
        "fCH7YniUTeJ7zwTpcikaWp+0v1zPIclR7gYXPtXyJ8TVh8O+G7qC9mRp58ZRGzsXjAJ9fWvp34uQu/ibxR4g1TBL6rM5OfvHeefw4H1r5O+KJXU7W4JfIEoJ"
        "bP3s/wBf8K/cPYRwuXxpw+zFL8NT+asPiauY5tUxFX7c239+iNn9h39o7Ufgx8etMtUvS2maxcol1Zyv+7eVOVOCcZIyPc4zX2r/AMFE9b8M+Nvhba+P/AV7"
        "HdaVd2pQzxzZYMBwHXPyMMlDnkkDsBX5V+JGutDu4dXsJCJrK4WaNlJXJUg4/Svv/wABfEXwv8SvhVBp0zxR23iXS0E1wZfLgmlZFWMSAcCTPKvwDghua5Ml"
        "pvFVXGTtKH/pMtPwf5/dfG1L6g6GLpxvCdub/FBp/jHT/t0+Q/Ad5DrviC2s9u4STzzXDZwcbwn57VNeffF/x3J4p8b3cOnWpMt1f+TZ4b5W3HavHsozXY+F"
        "pv8AhDPGOtadeIVl05L2KRW4w6SnHf3z+NeffDtrLVPF58QXqb4dP3XLqvV5XJWNB7nnFeVmE6tTC08MnZyk7+VrJ/qz7zLaFKljK2LcbxhBcvnzNv8AH3Ue"
        "0J4lHhnwzp/w+8MTSwySW4F99lcLI9uRtEOc/elbc3HOF5rsvB+pa7pSSaNo7GO9aNftErH93YAD77kZBKjgRdSeTXlHhe8j1PUDrN7P5fmzed9oQ5KuflVl"
        "XOWCgbFA6sSa96+E/iHQF060t9P0mGyuPNbzrvJncuBgssXRSOjOxJ3N1r1sLat7zdlsvKPQ+SzW+DhyxjzPd+cnrr3t232v57UiavbywG5iiNzFGJ2khUrk"
        "hSPOZXIAGDl3/izgYxWe2u67r2oPo+heHIbrw/Na+Tc3p1bc+ptg4ZdhP+jh/wCAcnirHxp/4Svwl4cuNR+LfgTUfDnhm4QStPqpaO1uowCRJJcfxf8AXJeD"
        "05r48/aK/wCCjjXFqfA/7NenHRbNIzDL4mS3EFxIhBBS1jH/AB6xkfxHMh/2a4M54lyHJsL7WvXT7Ri05SfbyXdt/wCTnJuFOJM9xCo4fD2fWc04wgns7p3b"
        "7JJ9/T3r4y/tm+GP2Z9Gi8HXb2Xi3x1aRtFFoduQLHTh82w3RXgbd2REnzsMbiBXzILf4z/tMfEe4+LPxW8UTarqd196e7T93BH2ihjHywxgcBVAH1PNeReA"
        "d2ra5C00BmluJtzSSEsWYnJYk8k9yT1r7V+CfhW5k0uOKO1wm0YIGMmv5d4/48zPNXZvlp/ZjfRLu/5n5v5WP688LvDPJsmbmlz1X8U2rN31aivsxv0Xlds1"
        "fg78Pb3RntjDcqrKQM4x+HFfoj+yx8J9Q8d6HHZ3Fw87yxgHL5PHcc/hXxLDot/4dh84AhByM/5612XgT9onxIn/ABSWofFvUPDujHi7TSZNlzcjn5fM6oPX"
        "Ffj1HHSdbmqO6P6Ell8aVDkoxsz66+L3wT0rw/d3GgWvjHS7i+jTMlimoRmZOvVd2c1U+AGjvZ6dqkE5O5Jowyn1GRXwt+1H8Lvgd410C/8AHvwf+Jl9pusW"
        "Ns0gEWpvJJK4B6vu3Ek96+iP+CSs37QGsfAZV+MFnNckl3bVr+U+fy37iEj+I7NzMT0BX1r7bgzD0avEdDFUJbOScWtVeEvwPhuPMZiKXDNfCYiG6i1JPR2n"
        "HTyZ9KajZKVO0Cua1uyUg7q7K/sXiRufxrmdYgfBO3Ir+gI6n83VUjgtcsRltuMZ9K5jVrEntXdazByxK1zep2oY9MVrscjWpU0WxbaCVFdLp1oQAAKp6NaK"
        "EUFePWuj0+yXYGUfShscVcksrUbcKtaVvbN/k0W1oQM4xVxImRegOe9S2bJBDGyjk1OIxgZXJpsThVwSPzqQyAD5QT7KM/yrJvU0Vg2Ec4B+lIrDOdvNHmzM"
        "M/ZZcepjI/nVe58QeG9JiNzr/iPTbGNfvPeahFEB9dzVLfLqy0uZ6Hrv7EdwI/2irQbufsx/nX1z+0XOV1rSSf4ga/P39nP9tX9i74L/AByh8S/FD9qXwLol"
        "lbWp8+4uvEEbAewCZJPsK7b9q3/g4F/4JLx31jJ4Y/aaufEclmxEsPhjwjfXefo+wJ+teFmFWm8whK+nK9eh7WAp1Fgpq2vMfRXiK6wrYbtXFalrEkLFQwPP"
        "rXwJ8Vf+Dmz9jPTJXtfAfwU+J3iBiDsmubW106In6yybh+VeA+PP+DmrXLmVo/h5+xvp8I5xP4j8ZSS/+OQR/wBamOPwVPeX3XZc8HipvRfe0frYmsyEn5h9"
        "TVyx1dy2FcMfQGvw58T/APBxv+2/qcbR+DvAnw08OgtxLB4fnvJQPTM0oH44rzHxp/wXH/4KgeL2YL+1JeaTE3/Lv4e0Gxs1A9AfLdh+dTUzOj9lNocMBV6y"
        "S+//ACP6J4LnVZseVp07j1WBsfnimap4n07w7CbjxBq9hp8ajLPf6lBCAPfe4r+Xj4g/t7/tq/E4Mnjn9rP4iagh5aCTxZPFGfqsJQV5Xr/izWvE9x9p8V+J"
        "L3UZM/f1PUZZz/5Edq5JZsltD72dMctb3l9yP6l/GP7dX7Hfw7JHjz9rH4b6UVOCl14wtyw/BCa8x8W/8FvP+CWvgi3eXUP2wtJ1FkOPI8PaNeX7sfby0wfr"
        "X81lq1oZB9nt4y3YxW4z+grUtNL8War+70rQtVuc8ARWkjf0ohicZiWvYwv6Jy/IbweHo61JffZH71fED/g5C/4Jv6XavB4dj+JWvnb8r2PhEW6sfTNw6n8T"
        "Xl1p/wAHU/wb8C20yfD/APY18U6qzk7G1/xZa2g/EQhyK/HSP4N/GjUmBtPhjrBB/ilttg/8erY0T9k79ovXWxaeAmiHc3F5GuPrzXfRybi7Ge5RwdWV+1Kf"
        "52OaeLyDDe9UrwVu84/5n2/8ff8Ag4s+NHxgvL260X9mTwfoqXOQqXGt3d4yD3O1Qa+WvE3/AAU3/aU1fUDf21l4X051OUaz0Pcy/jI5/lUfhb/gnh+0t4iM"
        "UcWhWmJSAvkNLcMc9sRqeeR+det/Cr/giZ8efinqV5YXnjrRfDi6fYtdX154mgl0+3iQFRjzJRjeS4wvXmvX/wBSPECdB1KlGVOK/mlCFvk5KX4HHHPOFPbK"
        "MZxnJ9lKX4pNfieIy/8ABTb9tTfiD413MCjhYoNKtVVfoNhor6Kf/ghd4x0dzYeLfjL4ctr5MebDF4o05gpxyDmXIIORg88UVcfDzjuaupK3/X6P/wAkZz4r"
        "4SpTcJLVf9Opf/InpH7JcTnWnGTzMOn1r9j/AIDwzf8ACnbAZx/ow7e1fjz+yPc2qaz83Uzj+Yr9i/hDdi3+D1g0Z4NsDx9KVZNUY27mWHs5u5+c37Ys1t4S"
        "8e+JvAgldH+3GbJOMo/zDH5mvk7xILVt9szLIrjnJ4yOn4193/8ABQD4MzfEXVrvxl4cid9ZsLY5touTewqc7Mf3xzj1HFfn5rLXdzOTbWryrkrJETtdD3GD"
        "zxX67l2Z08bl0G/iSSfrb8mfhuY5LUyvNqiWkJNuL6Wbvb1RxvjXS4UjdZJB5ZGA2eVPUZr0j9hv4wxDw/rHwi1mSN30eVriwjm5V7OY4dCM8qHz9MiuKu9B"
        "f7PJFcxXHlOeElQ/L9CK4aKa++DfxI034kaZIXt4Ztl5GG/1lu/EiH145+ornjiKuW5hTxaXurSX+F7/AHaP5HpV8Bh8+yarl03ebXNB/wB+Oq9G1ePzN/46"
        "LJ8M/ilrmgxSP9lu9KlubCV3yTCwAAJzyV5BPfArl/hPpVxqmjwLAGDalJ587KcbIFG1Oc8MecfUmun/AGytT0rXrfQNU0q8Wc3FpPZQXCtnzIZGV0Oc9gT+"
        "VW/BNt4fsdDg0+VlisI4lVojJhrwqMZc9Vi9urdOBXFisOnnlSm5Lkjqtf57PfyV9ex6mExM6fDFGpKL9pPSWm/JeN7d27O3feyudh4H0HR71llfT7Z4LZsQ"
        "XsTkSSdmCEnCheFDjjOcV6R4C+Ingf4c6Qt2LC21HxDcpe3Wn2165+xWlvDnN/cDd88KEfLCQPMYZNeDfFr9pHQvhb4Te8sGjm1a4j8vRbFxgDt5zIPuxJ/C"
        "P4jWX+zpYx/G/RIH8VeJT/aXiTSLnTLaa7ufJhu9RtpRLFZyvnEYmjLBR3Ir878VOMaeS5WsDl9T97L45L7Ka/N7+nqffeEfBC4gzmWNzOF6UPgjL7TTX4Xf"
        "pfpoYejfH74n/FH4yXp8c/ErVvEWjX9vcSavb+IdSaW1khG7DJAzeXEOnlqqjA4rz34h/Avw/Z3smt+EXZ9PkfcIXP8Aqc9vpSeI9K+I3ws+Mlh4m+Knw1v7"
        "DTodcjae1a2YQSRRuCYUf7rAAdM19TftTSfDXxP4uXxJ8NNPghs9a0ZLm6tYIwiRyMOMKPu8dvav50r4yrhcVSnTd1NatarTu++u5/S1DAYXG4OrSqws6ctE"
        "1Zq/ZdtNj57+EvhHTLXUYJLqFFWLByepNfYnwT8QaLb28FpCqNzivj7SI76wk2ksNvGa9T+FfjV9Ouo1kuSMN3avOzqnLFLmbPV4eqU8F7iVrn6QeFP2dbb4"
        "0eC5JNFjRbhYd2O/T/PNfFnx8/Zh/aO8CfHLTfDlto+kR6VfXyQPqGr3hiiiLNhWkGfu9ORX2F+wh+1Bp3hDVbOK+u0eMsAwduCPQ19a/tZ/CX9n39q74XCO"
        "C0tvtUkJKiM7XR8diPftXg5dXw2Gm5ySdnqn1XdH02Z0sTiIKlBtKW0l0fn5H5P6P4q/bY/at+IHgj4YeMfhh4G03RvCnie90aS68M6FFZz+UigSPOyHM0YC"
        "jY7dS1fpz8CIP7M+HaeD/wDhWeq+GotEnaziGqyRMdRKkh7pNjEhHYHG7BxjiuL/AGM/2TrD4RadrGuXFs7Xj3gS2edyzYXBdgSerED8sV7x430S9trt9QtL"
        "fEU+GfYOjdzX6jwfmmFnxBeo0ueHLC2ivdP72lY/KuNsmxdHhnkpXlyT553d3a1tPJN3+85PVII2DDGfpXL6tar8wC/nXUXkE+CWBrA1WIndk1+00z8IqanD"
        "69ajn5cn0rmdUtsEALXZ62E+ZQo+ormtUjywUYroTOSSDRrc+Wox+ldNp1scDjpWNpMAVB649a27bzFAKqfrQ9QRrW1uAMlR9DXxt/wUC/4Kp3/7LvxCX4T/"
        "AAc8B6Nr9/Zx417WNWvmaC3uSM/ZY4ovmLIMbmYgZ4A4zX15HqFzFcQooJzKgwP94V+Lnw2+Evhj9sX/AIKtan8IvH/iybR9E8UePtW/tPVbd1V4Ik86TcC3"
        "A5RRz615mOliOelQofHUkop9r/JnpZdTo1PaVKvwwi5M7zxB/wAFt/21tV3DRW8I6Qp6Gy8OGRh+Mkh/lXD+IP8Agqb+3h4q3JqH7Ruq2iNnMel2dtagfQrG"
        "T+tfoLF/wRP/AOCUHhu0SbxZ+0/fyTL/AK1H1Z3zjPaOM+lZ1t+wF/wRz8BX93JP4qk1SKO522jy2FzMXjA+8QSADnPFe7hPD3iPGP369l/grfh+7S/EivxH"
        "kmFXu07/ADp//JNn5na5+0t8d/GsjHxR8evF1+0n30m8TXAB/wCAoyisOXSPFGvxPez6Zq+oIOXmlhnuFH1Z8iv1gjsf+CSvwzYSaf4evJkiHyra+Ho48/iw"
        "J/Wue+Lf7W37FOofBnxL8NfhJ8NdUOr6pZmHTtQ1S/ijjtm3qd3lq+WIAIAx3r36HhTQlJLE4qV21tTS+fv1E9OulzzZ8ZtJ+xoq3+L/AORi/wAz8y9H8C/E"
        "eQh9D8B6jz91ksfL/XitNvgr8dtcYI/hKVQehudQjH82r7K8KfETw9JPbPoX7H9nqsscCpIZ7q+lWZ8cuVQDBJ5wOK19C0D9oe8vnuvCn7Ml0hlkLRRp4ank"
        "WIE8KMjkD35r6XC+EXCqbVfEVWl5win/AOSyZ49bjfOt6dGC9eZtfc0fFVn+x38atTw050i2z2kvGcj/AL4U1t6b+wN8S7sBrzxZbLu6i30qeT9SAK+79O+E"
        "n/BQvWY1/sb4NXtip+6ToEEOP+/lWLj9jv8A4KO+LlW31hYLSIHOLzWrSAD8I+a9OHhx4aYR/vE5vzrP8o8pyy4r4vxHwNR9Kf8A8lc+J7D/AIJ6akihtS8T"
        "atJxyLfTY4R+bsa0YP2EPBVh82tXF8/qLrWkT9EWvsqH/glv+1vrx/4qH4reFbMH72/Uric/+OJitnRP+CNfjG6cSeLP2j9MjyfmXT9CmlI+hkK12Q4f8NsJ"
        "b2eDi7d+af8A6U5GTx3GOI+PEteiUfySPi2z/ZE+BGmEHUNN01yOvnXssp/9CArb0z4Ofs8eHHD2+j6ZuXoU09W/Vt1fc2jf8Eb/AIRWihvEPx08UXjd/sen"
        "W8A/VmNdNo//AASW/ZGsQv8Aa1z4x1Rh1+0eIEiB/COL+tepQxfCWBV8Ngaa9KcV+PKjmqYPP8Qv3+Lm1/jb/U+Cre6+EGiHdZWsKEdDHAifyUVLL8UPh7ax"
        "GNCoOOpm/pmv0f0T/gmp+w9pCD/iyEV4R/HqWtXUxP5Ooro9K/Yr/ZD8PqP7I/Zr8IKRyHn0wzn85Wau3/XN0ly0aVl8v8zn/wBWo1HepUb+Z+dWkfte/BTw"
        "rDAvh34BeE7q6SAJPPrRudQEzjGX8vcgUnGcZOM1JrX7YPj3xnZ2ej+CfhToulRW0/mrH4Y8IPEZ2yCBIcu0g4+7kDmv0w0/4SfDDw5hPDXwr8M2QXp9m8O2"
        "iY/Hy81rQtq2nKE00w2yjosEYjA/74ArljxHPnVRU05d22/zudX9iUFHlcnb5fokfnY/7U//AAVM8XSyT+BvD/jW3FzAInTQPCCWcbRjbhcJFgD5F5HPvXPW"
        "vw+/4KxeI9fm8RHwP42S9vEZLi/1O4WN5FZVUhjM23kIoztz8o5r9M5dQ8Uzj/SNZdh3DyOR/Oqc41xpUEV/bKu4GQvbFmI7jk1wPMJpt0oQhfR8qtddnoeh"
        "HCU7Lnblbvf/ADPz18Gf8E5/+CgPiuxudcufCektcTXjNcvqHi62855CqkluuScjnNFfpx4Q1yz0qwmhMyR77kuFAH91R/Sisp8XcQUp8kJqy20f+ZnLIspq"
        "PmcNX5/8A/KX9lCxDaySrdLkd/cV+w/wyiaD4L6czP8A8ui/yr8dP2S7uSPWyG73Xr7iv198Cayy/BzToimc2i8A+1fg1XWlGx9tSdps+T/22P2jvA/7NGga"
        "l8T/ABbMshtR5en2XmbWvLpv9XED2yeSeygmvxl8df8ABQv42+MfifrfjvxtaaHqjatemWSyewEUVsAcBIWiIKgDHJyT1NfTP/BdP4q63qv7Rsfw3vJRFpei"
        "aMLm1thID9pnnPMjHPyYAwO/HvX5138G9jMJAUXABzwPavms1z/McHjFHCVHDk7dX5915PQ9fA5Fl2Owrli6anzd1tr07PzWp9KeGP22/BuqKLXxHol9ozt1"
        "eKQ3UA/LDge2Grf1DWvBXxM0W4uND8S2d3GEH2iW1lyYwenmIQCoz0OBXyHGUQ5DfnXRfDz4ja58NvESeItBaNmKGO4t5gTHPGeqMPT+Vejl3iBj5zjRzG0q"
        "b0ckrNedlo/SyPMxvAGBpxdfLm4VFqle6b7Xd2vva8jv/E174j8J6lp/gXxNdf6BbX/2nTLtpcoqEfMoOcen0q3r/wAf9O0DTTp/hi3jvLr+GVgfJQ/3m7yH"
        "/ZHHvXB/En4uz+PbWOyi8NW1hEk3mARTM+DjGBnAUH6VxzXErHlvzrhzHiqrh61SngJ80Xa0mndK2yvbbo2tj08Hw7TxVCnPHwtJXvFWs3fd2b33aT39ToI5"
        "dW8a+I5NZ8Q6q93cTNulmkOSfb2A6ADgCvYvgh8SLb4LX82n+IdAXWvDGqsn9saU5+ZWX7txCf4JV7Eda8W8JXEscu4Z69RXotpDJqVqse3JIr82zNLFJxq6"
        "p733v3v38z9LyRrBcsqKs47W2t2ttbyP0v8AhXrvwF+Ln7MEPw/0r4k6fc+FZr+W419/FEcM0enhseW3zOJY33EAkDPHHFfHXjfUX8O/EPxD4Sj1e01KPSNT"
        "lsor2wYtBMicBoz/AHMEYrwjU/CcmnXsRmJCs6uUzwcHjI7/AI13/hOdXDSSPlpTliT1PrXyNDI6WBcpwqOSlrZ9P8+x93iOIK2YqMJ01FrS6e/y6fiakNs9"
        "67bY85JOM00W2pabMJIgwwc10/hrS4Z2+Vcmupm8HQ3VsG8nkipq4mNOXK0FHCyqx5kyX4KePtb0vUYybphg9Nxr7+/Zj+LWpapb20d7qTkDHBfqK/PzQ9Ib"
        "RdQV/KIweuK+hPgh8QZbW5hWBmDDGADXzWbUY1WpwR9hkmIlTXs6jP0G+OPxv0vwj8OdPjsNfttLuL7Ure1W9uJQiRl2wSx7cZNe+aBouk2vhePxj4o8f6Vr"
        "Xhy6sxbzatYS4WKfB7E89P1r85/2jP2fPi1+1h+ytrI+HGppHrmi3VvqOh2Us2wX0kLZaIMSACUyATxnFeBfs+/AH/gor+0r41uPAXib9pG88AaJ4LS0l1fR"
        "Z5ZpZX88OPkgUlGkKoQWdgBxXs8P5fmGaVIwwzXtemtmrap/12PK4kzHLcqoOWKuqX2mo8yalo15P/PY/TvWtS0mSWT+yrxLmDewiuIzlZACRuFcnrUzsWIH"
        "4GtHw/4Z0bwV4V0/wjpDTPbabZpBDJcPukkCjlnPdickn1NZ+rSxruwK/p/A069LC041neaS5mtm7av7z+SsfPD1MXUlQVqbk+VPflvpf5HH6usrSEDvWDqN"
        "uxlGRXSalKsshxj8Kyr5cuA3SvRTPLaJNJgKoufyroLRYxGAyjFZVkFCJtFasODHg9cVEi47FiO5020ljnnK/u5Fc59FO4/yr8CfhV4l1zVP2qtQ1rwhqkdl"
        "qWoazfeRdyQ+Yq+dMVztAJPDDoK/dH4g3H9k+Ctb1jcR9j0S+uM+my2lb+lfz+/BmD+0/H11cNAZg0UmYg2N+98bc9s9M1w886efYDk39pf7rHq4KMZYDFOW"
        "3Lb77n1/+0R4P+NXwa0DSJvH3xkSXU9VvLmOPQrC6kSaG2jxtum2tsCOxICnDfKeK8emuvFOqNum1rUJyf795I2f1rT+Jfg+/wDC/jK38PS+F7LSnis4zLbW"
        "V/Fcg7vmy8kTFd2Oo6j2rd1N9O0h4ZLLxFZyo8YJt7WxuUER9Pnxn8Div1qn7bFTm69R6Pu/1Z8lOVOjCLpRWq6L/K6OPi8CeJtTw0em3M2emVZs/nXrX/BP"
        "7wEdU/bb+HGi6ppkUqxeJBLNBPAGA8qJ25BBBwcV5xd6xdXUxMt9LJznqw/ma+i/+CTemx6z+3f4PLpu+x2mo3RyOmy3xn/x6oqYfCQanC90118y6OIxE5cs"
        "tmfpf4y+LenfDNrOPVXnR7+SQW0drb/eKjc2SuAox61DaftP6LPsSG01KTc+N8rBQBjry3PPH1r0DVfh94a8SBf7X0yG5ym3ZOoZcHtg8V5p+0R+0P8Ask/s"
        "Zx6Uvxo8T2+l3er5axsNM0c3Nz5KnaZ3SJSY4QeNxxntmvUqY/KqNPmrK1urdkEaWLlPlgdDpnx18I31lHNqOoCC5cZktjGzNGc9Mgc1u2Xi7Rr6JZreSaRX"
        "AKslo/OfwrZ8OJ4c8TeGrHxd4S1K21DTdSs47qwvbYho7iFwGR1I7EH+ea4z4kfE3V/h5NZJY+E7zVn1LVzZRRWkioLcBNxlkZuAvGM+tOFTDYh2oxt81/kJ"
        "+0grzZ0sGoW91II0srzn+JrRwB+JFXI7QtGHIIBGQCOa8xsPjt8ZtRvpLSx/Z01Iogfy57jWIlR9pAHOMDd1Bq9p3xI/af1WALH8CtC098kk33iLzAQACB8q"
        "jknKkngHB6UpwqwXT70NSgd+bMjp396QWrj+EmuJv7n9rfU7Q/2Z4f8AA1hIZtwI1CSYlNykIcqB93cCw74wK9Wm0213Exk4JO0Z6CuaWI5XZspRuYDI6LxT"
        "GdyMc1tvpkHqarzWES8BT+dNVoMlwZkDgnIJyfWkMaHnp9asyxYY4XvULIOpPNdCkmLoMaCMrtIzmq72SMc4q02cZb+VIASOnahzaVyErnDfEfxvH4O1Oz07"
        "IHm2Pm9f+m0q/wDstFfOX/BRj43P8Nvi/oGhJeJH5vhCOcqzAdb69X/2Wivg8wzd0cbUhfZs9vC4Rzw8ZWPm39ma5+y64Of+XkfzFfrZ4EvTJ8H9LIbGbZe/"
        "tX5F/s6Mv9trz/y8j+dfrn8NUST4P6SrJwYFH6V8rOX7tHZTXvs/HH/g4A+Fdxovxl0H4qQaZKItY0o2dzeiYlXmjc7UK54IQjBr84JLWd92DkqMkA1+8n/B"
        "Yf4FWfxo+EI8OWd6La/ibz7GYjKeYvRWH909OOR1r8OviF4O8U/DzxFL4f8AE+iSWd0gyYm+7g9wQcEV8Zn2Fca/tntL8z6rJsRCdD2V9Y/kcwV46cjrzSxl"
        "g2FFLJJK7ZYYx6CtnwR4A8U+Ptft/DfhfT2mvrpgtrBtO6ZiQAqDBLE57V85GLnK0dT2nJRV2a3wa+E3i/43ePrH4eeCNHN5f3b7jGsioFjXl2LMQBgfriui"
        "/ax+BNh+zr+0H4j+DNtqhvI9HuIljnb72HiR9rY43AsQccV+iP7A3/BN7UP2fPh/D8S/izoyWviq6k+0Xcj3G5tLtFUtJHgYCPsUljlsgY4r86f2lPiUfj7+"
        "0t4x+K8KnytZ1+ee2IbI8kNsj/8AHFFexjMBHAZdCVVfvJP7lb/gq552Fx0sZjZRpv3Ir73f/hzJ8K6Jb+UpK8HFekeCNJgluUjxkA9643wtY3HyRspGPXtX"
        "pXgPS3fUExxg818Vj6toM+8yujzTWhS+K+krbTwToDjaKg8Kyx+WMOBj0Ndx8XvC7y6DHeRpu2Dk+1eTRahdaNcFcnbmubATjXopM9HGweHxN7HsHhfWPs0i"
        "gtj0Oa9N8MaxbXMah3Vj796+fPDfjSGbakjj867rQPFzWzqIpuPY1zY7KZSXNE9PL80jBpM9nn0eznVZ124YcYNdr8Ib7QdO1AR3JTcjctmvDB8QZ2tNouMY"
        "HHNO8J+O7+PVcxXTbd3zMDXz7yutOLTZ9HTzWjTqJpH3l4X/AG9Pg94D16H4Zaj430/TmjhL3k15ciOOFcdCe7HsBk16N+y7+0V8Cfil8dtd8P8AwY0S81e5"
        "1LR/tfiXxRFG8dnCsDbYIwH+8zM5A4HGeuK/Ow+Kvgh8PfFkHxK1D4EeGvEUSEtrNt4h8yRr3cMFg2/92w/hI4B7Gv0j/YY+Jfgfxt8Bk1D4W/Bs+DtF+3ML"
        "aN9P+zvekjcWOVDSBCdgk3MCDxjBFfdcF5Nh3mdKpFyTjr5bbO3R+Z8dxtm9VcP4hTcPesrX1s2rNJ7teW2+x7HqttAqk7vpg1yGvMAjkEe1b2o3Tuh3H8Aa"
        "5jWJAd2X/Wv3CKZ/OVSSaOavncSnP6Gs+/aRnUFqu6lMonwDmqN5IGZccV0ROZq7NLTxhF45xWzZhmXpWPY4MY57etamnu6981m9zWByv7Rd+uifs8fEHV5e"
        "PsvgbV3yD0P2ORR+rV+Fv7Leizap4nm+yWQmlY20ccTnh3eThTz3OB+NftX+3zr7eHP2JfitrGdpXwVcxAn1lkii/wDZ6/ID9hj4deIvir45tvhz4MtYZ9W1"
        "/XLDTdPinuPKjaV843Ofur3J7AVzYBRnxVg+Z6R5n+D/AMj0tY5NiGt3yr8f+CewePPhz44H7Qd38PLzwDpela5DdRwf2J4fljlt0fy8gKwkZWJ6n5jySDXe"
        "fEL4UftTazo0VhqfwsEMMCjEkGiWlu3HcspzXlHjHQdd+Hnx8174Z66lpY6jomszWV4tqhvYo5oWKtsK53jI4YVsX+rzXLhdR+IKEAYKnRJgB+GK/ZcJXoOn"
        "Ntt3b1TSPhMTRr+0jotEt03/AJ/mcp4osvFfhXUH0jXA0Fwg/eRedG2PY7M8+1fRP/BHAz3H7ZV7qkan/iXeBr+RTjozuiZr5w1+KzN8y2F99qjPLSpatFz9"
        "D/Ovsb/ghh4Ys9V+P3j/AFloc/Y/BdvCD1wZbo/0FedWf+0Rd/dv6noYWKs7rWx+jem+IdRlv4YCxO5sfpXjPxg8A+EtR/aA8f8Ajbxn8NvD2uy6hYafZ2Fz"
        "4j8qVLKxhtXLiOF8khpDjcu3DHrXqXxu+Lfwk/Zo8ISfFf4r6jLaaXayiKNLW3Ms1zO4+SGJB952xxkgDqSBXyT4d/b/ANB/aPt/G/xJ1+zPhyPw8kiaFpC3"
        "G+T7CYiwklcOA0xcAcDaucDPWvneOaKxmTSVKL6XtvufT8KThQziLqNap77bXPqj9inwX4k+F/7NXgr4aa3pAs7ix09y9mJfMFustw8iRhgxyAjL0Jxmuu1+"
        "LVICZNP0yG4eS5cMs16IFVc9cnOenSvD/wDgmV/wUW8Iftfwn4f+IvDkWi+NdD0xJ7i2t5vMtdStVwpuISTlWA2742zjOQSOB9AaxrVtpWLnV2hhSWZ/JMy5"
        "ySScDg4OK93AS5acYQWyXz/qx4mIfNUlKXVt/eYtofE8PlsfDmlkMf3gTXkJQcdtnJ9u1bbieC3hmj0S7neUfOlrEG8s4BwxJA68ZHWqY8e6DAqsNSRc9ore"
        "T+iVZs/F+mas5jsbl5WUZbdbyD9WArucMRu4/mYc9O1kC6lq0Thf+ET1UA92jjx+Pz1f03WZbhWF7YzWm0gKLooC49Rhj+tQCTzxwhOfXinxaXFO4UWe8+yZ"
        "qHGNve/r8Qu76Fw6zpacS38C+7zAZ/Wq91reiCF5RqtqdiFiPtC84/GnS+HSke+TRPlz/FGKqtpsUakLosIBGPmRamMaL1T/ACE3IY/+kRLOnAkQOBnPUA1V"
        "lhcHJq3uESJC3BSNQR6VFI6ZxnP410QdiXqVc4GATTlBYfepzqME5piEkHjt3p1X7hMNz8mv+C73jo6B+114b0qMtmP4bWZYBu7X+oN/IiivN/8Agv54gNx+"
        "3pHYo2fsXgLSYTz0z5sv/tSivwHiPMZwzzERT2l/kfo+U4SnPLaUmt0ejfs8HOtqEPIuRnn3Ffrj8MWkPwd0n/rivb2r8iP2bZwdfAYj/j5Hf3r9h/hLapN8"
        "HtKAb/linT6V7V17JXPnoJ+0Z8+fts2sj2Nq7sT89fIHiz9mr4UfEzxNaeJvFnhm0uri1t3hEN1AJIJEY5+ZMjkHoQQa+3/21tGVtLtiOMOK+cNL0uI3GGau"
        "2nRo4iglJXXmcFarUo4huLszzH4D/wDBJL9lH4teKNQ8M654anie4/eLeadevCbTB6xqSygexBqT43a98Mf+CYfx/wBD+Cf7NvwY0LxNbeG9Dx4t1TxFK7al"
        "dXFw3mfZ0uU/1ARMZARgT1FfQXwm+JUHwNOreL9N00ahq8sXk6PZAZVpj0d/9hTyfXGK8Sf9kzxt8UfF15438eaqZL7Vrx7q+urkkySyOck46+w9MV62VcMY"
        "fFSdTlUYrZpWbZ1U8biHTtOTlfo3dGT+1p/wU61v42fsreIvhT8Cv2cvEej+KtetVsbm9Op21zFaWDf8fJh8vbI8rKAi/IMAsec4r84/Bfw5eWLYtptZG2Oj"
        "LhkI42kHkEeh5r9eNL/Ya07wpp8d6LfeZ5EiiI7u3Oeuc8ZNYfx6/YB8FeNLE32kT2+l+LkjzY6wBi31HA4huQOoJ4WX7yHGcjivI4y8PsXjsJ9Yy6pzVIp+"
        "49n6Po/XfyPp+Gs4wuBr8mJhaEnuunr3XofmNN4QvNHQPHatx3xXW/D7TrkyRzGLAJ6g16be/DTU7S6v9C8TaLLZahp1w1vfWU6fPDKvVT6+oPQggjrVHwto"
        "9lpdzJbywjAPQ1/NGJxNVOVKrFqSdmnumt0/M/csJgYRcalN3i1dEPji3E/hp7eUAjYcDHTivn7X7dVuGjZR8pIwK+lfEOm/2jCbaD5lwec9a8T8ceCr6z1a"
        "RvJypJIoyypCLauRm1KckmjhrK0l87dASDmup05tWtol3xvXpP7HH7JXib9qv4+aL8ItFmaztZnN1r+qBcjTtOiwZpv97HyoO7sBX6weLf8Aglb+wN4q0W30"
        "i0+DM3h97W2WGLUtA124iuXCjAebzGeOWQ9WYpyc9BgV+iZVldfM8K5wtZaa9T8+zPOcLlOIjTqXu9dOnr6n49aPrWUFvckjI716r8HtJ8L6rcJFqDg7m+YB"
        "utfVHxR/4IZQm4nuvg9+0PCYjk29l4o0Jg4/2TNbOQfr5Y+lcNp//BGb9qnQrmKTS/i54H5b9663l8vl/QfZ/m/SvPzDhLNZ3VKH3Nf5nrZdxnktNp1Ki+af"
        "+R6L+yT+zN8JfFPx50TV9R0iLU4tKt7jUVsbwCWAyRx/u3ZDw212UjPGcV9vXwuwMvITgYAHQD0HoK8j/Y+/ZQH7L/h67uNe8cS+JfE2qxrFf6qYDFBBAp3C"
        "3t0JJClgGZ2O5iq8ADFes393vBDNyK+54UynEZNlKo19Zttv57L5JH57xnneGz3OHWw+lNJRXy3fzbMnUbl1QgtzXM6vdtk5NdBqR3AknP41y+skbjzX1cbH"
        "xtRtGDeXStcHJNRXDlnXn9abdNm5OG70kzAFTnv3NbbGKZtWW4QA9hV+x1BFbAI+lZ1sWa1yh7VWtUuxdklsDPrWLVzRSszx/wD4KveI4tL/AOCfHxIO/a11"
        "Z2NovPXfexHH5Ia/Nr/gmvoUl/8AEHTp7bSLG/kGvGRbTUdcbTYZBFbs2GuVIaP2I5J4HWvu/wD4LUauumfsGapZGTD6n4p0u3UZ64M0hH/jor4H/Yz8AeGv"
        "F/hO70/xP8RLHw3CltqF9Bd39v5q3E8MY8q2Vcj55DwD2wazyaCnxfTvtGm3+LX6npYiTXD07budvwTOp8G+EviT8Q/i9rmufCvTbpNVF7cXSx6bfjNvG0jB"
        "gskrZcdsk5PWuy1H4MftdzsU1jSddcHvcahCf13VwXwZ8L6p4wm1BbLxnomkNbIrO2s6m1sJSSflQqDuxjkdq6LxR4B8V6JIlrJ458PXPmrlWstf3oB7sQAK"
        "/WsJGgqF/e1bej03PkcT7V1NEtLboxtX8M+N9CnnstdhuInhJE4dlOD9QTn86+3f+CDunR2x+LPilV5M2k2Kt7APKR+tfAetLqFhdTadPcJK8fV4JxIjZ54Y"
        "HBr9HP8AghB4cu3+BnxA1llx9s8bwRBiOoitB/jXFiatOeIjGKdlq7m2FpzjGUpbvt6o+sPjz8CPAn7SvhS08IfEWF5LWy1AXtsgXchlCFRvTI3DB6Z4Nefe"
        "Fv8AgnZ8H/Cto+n6Nc2lvBMf30MGhoFk/wB7LHP45Fez6vrP/CPXjWM3hnWLrYqnzrOzDxnIzwSwzj6VVtPHMV9dx2Y8OaxbiQ4Mt1Y7UX6kMcV62HxmLoU+"
        "WhKy9E/zTOavhMPXneqr/N/ozF+DH7Lvwm+C3jG18aeHIYY7u1jkSP7NpkEAYOu0hig3Y9s816NeaitrHGbfTLi73ZDC3dBt9zvYdfbNZdtM85wDnvipbq/s"
        "dM8s6hfQQCQ4j8+YLu+mTzXLiHWxNb2lWXNLb+rW7nRh4UsPS5Kasv67kkl/d3Eqonh6+QN/E1xCMf8AkSlxqAb5dGnIHdrmP/4o0yHW9II/dataHPpdJz+t"
        "X4L1GXcCGHYhs5rFuUOn5/5myuzRsdOsVmt2ub+ARuy+cDIcqOM9O45rvY7X4GQgMNUnfngJFLz+JIrzeO+XHMR/76FMlvEx8oxn1NebiMJPEtXnKNuzS+/R"
        "mtOqqfRP1O+8W6j8J4dHX+wjcfaPNA/fZAK456tXG3Oq6ATuWI/hIP8AGsW9SG7j2zwxuucgOoIFZslhpG/H9n2h/wC2a5rowuXQows5yfqyaldzd7JFvVrp"
        "LnVJDbR/uyq7Tnnp0qmwZeWp9pHb2++O3iSNSwIVRgdqnEYkHJFekrQVjnlrqUnkOPvU1JDsYj0PWrU9uv8AdFV9qRwyH/ZP8qKrTp6BTvzH4P8A/BdjWGvv"
        "+CkXiy1jmz9h0TRbdgP4SNOgYj82ormv+Cymo/2r/wAFLPipMpz5WsQW/X/nnaQR/wDstFfy/wAQVXUz3EyX88vzZ+tZVFQyyiv7sfyR9H/s9TeTr4wf+Xkf"
        "zr9i/ghfPN8GtJOf+WS/yr8cPgCAuuqWz/x8j+dfsh8BoYZvgppBVDzAv8q+5TTpK58dHSqzy/8AbQk3eHYpWfowrwb4Y/DPxj8TLxzoFiy2cL7bi+ZflQ/3"
        "R/eb27d6+pvjN8Grj4vahZaJPfPa6dHIH1G4Q/PsH8Cf7TdM9hz1xXeeC/B3hbwbpFt4f0G0t7OytYwkFvCAAo9fcnuTyTX0WV4dOkpz2/M5Z4WVbEOUtjwj"
        "wp+y7fWyK81u6qB80xI3H1OT/wDWr0Lwt+zrpMOP3cMhJ5NzqrDP/AYwP5161a2XhW4Yfa4Y5znpM2R+Vb9laaTb2Ql0+yskBYRoI4lzuJwMc9a+gqZvWhBQ"
        "grLy0O6lhKcTx7Wfg7rmhWCa3p+jG90uzSQy2mnys8qucfv41c/PtHGM564zXN3Xw80Xxr4YXV9H1GK7spmIjuUH+rkHBVgeUYd1NfUesXAsLIfYIi/kLhUQ"
        "8nA7e/6V4N448JXHhjxRN8SfAFu8cGonHiLQgm2K7B6zIvRZB6jmt8szbEYh2k7Po+j8n2b6Pbo+6qrQhB6Hxn+2F+zFqOrabc+PfDuliXXtItj/AGnbwrl9"
        "RskH3gP4pYhyO7Jkdq+FfEarbX32u2kVo3wwZehB7/Sv2R8S+FjqjJqmn3ztJGPMspW6ug52Ef316YPUZr8+P27P2Xrf4YeKP+Fg+F7AJ4b8QXTERQrldNvj"
        "8zweyPy8f1K+lfi/jBwjzS/t7Bx3sqyS+Sn+kvk+5+p8AcQNx/svEPzpt/jH9Y/Ndj5yi1iAEbg34Gub8a/YZXMr424JZie3XNbt1Y2+nRMZVbAPB9a90/4J"
        "z/sX2f7X3xrj1X4gh7bwJ4ZlSfWJmXA1K6HzQaenruI3SY6Ip7kV+NZJluIzPHRo0Fdv8F1b9D7bOMxo4HCSq1Xovx8vmfUf/BK/9lg/Ar9nv/hZGv6Z5Xib"
        "4grFe3IkXElrpq82sHPTf/rmHfMdfTAglU4cVseI9Cv/AAvdJbXYj8mRAbWaADynQDjZjgADA29gAKzDPGzckV/QOCwtPAYWFCmtIr/h38z+dcwxVXG4ydap"
        "vJ39Oy+RC8a87vzAqN4U254qaaQckHiqc9yfu54rr3OJ2Q24dUUkADisi/uUGScVbvLkgEA8fWsTVboKCQeKpLUzlLQoardDBXdx3rltYusZJOc+9amqXpYN"
        "j+dc3q10pViTXTBWOWbMu4uSLrJPepi4dlB6Vk3F4ouc7+/FWkunJU1oZJ3OptFUWww+OKI0kDEhfoaq2FwzWyknFLcax5AKg/jms7O5q7I+MP8Agu14gNn+"
        "zD4W0GSTBvvGwfbnqIrZj/7Ur49/Zrt/AD/Dtj478R3emoulXM+nG0t/Mae6Lfu4z/dU8kmvon/gvP4nW48IfDbw8X5fUtRumXPYJCg/ka+X/A2nCLwRpkIO"
        "PL09GI+ozU8Pc/8ArTXmvs00vvaZ6ON5VkFKL+1Nv7k0dT4A8D3vijSby5s/HOmaWYZ8PBqF7HCZflzld3J9KrXfg64ZzHL4406YKxyBc8Z/LBqXwp/wgsWn"
        "M3iGG9e685v9QybNvbrzmq2o/wDCORyZs7meQEnh41BH5Gv0jloOhFu1/wDE/wAj5xzn7R2/JESwJplw1rJeJKq/xRPlTX6v/wDBFVLDSv2OrzUoyA2oePNR"
        "kJ9Qiqgr8m4orWaVUhDYJAwR71+vf/BI/wAGnT/2D/Cl2Tg3+qapdkDuGucA/kKxjGMqvvbGtJ9Vue8+Jr74iyavI3h6XRJbJgvlpeCYSLxzkocHnpxVrw+P"
        "EDhh4ggsB02fYjIee+d/aotS0DWYpo50+JUOlrIxIhu9PtZN3PAUvhsCt3w5baLYwOninxTZ6o5I8t0ijt9g9MRnDfU16cqkIU0oq/onf/L8SFBuWpd0tbKM"
        "5KIMjnpTtafWWdBoGn6JOpT95/ak0qMD7bFII+tRSt4ZGW002wb+HbPk/wA+tZ2q3d40saWeqW0PB3xz2/mM/pj51x+tc6p+0lf8/wDgGjlyqxbtpfGSFRd+"
        "GvDYQOPMW2vnBx6gtFj86uXP21rkRwWiuhP3hdJx+FYCSSiXbebAqgESJYn5vUY3EirFvq+kwQm1aaQ88sbWUfyXFX7Bx1Sv8n/mQ5p6G3/Zd7vGZYwD1JnH"
        "+Nd7o2h/BWTT4Bq+ook/lr5wDXGN/foPX0ry2PWtKQbYruReeojkH8xRJq2kt11Ec92kYfzrkxGDrYlJc8o2/l0+/cqnVjTd7J+p6zq/h/4DPpeLHVYRP5i5"
        "3C4J29xzx6VzN14X+DUo/fanEPTYkh9PyrhJL/SGO1dWQ56AXNQTPFIuyG/b2xIDipoZXVpK3t5/N/8AALnilJ/AjpdM8O+GYNQnTTdgjaUlGYfeXgA8njiq"
        "+vWVtb3hitGyu3nB4zWGLq+t4gkWoyDHQ4HNQyXuryHJ1V/xjU13ww9Tn5nO/qYSqJxtYvzZiU5I6Vnyz7o2XGSVxSCfUmP+kXwdc8gxAZ/KnQLHJdRxbQd0"
        "ij8yK3dO0dSU+VXP53v+Cmmrf8JH/wAFBvjHqSyZA8f6hCD/ANc5TH/7LRXLftlav/b/AO198VNa37hdfETWZQc9QbyUiiv5SzJ8+ZVpd5y/Nn6/hY8mFpx7"
        "RX5H2T8BNSQa0Ax6XHP51+z37Oeq6dD8BtLv7yVY4orMPI7dAAK/GD4EaC51olX/AOWwPJ96/SvxT8Rr3wV+zPovha1nMUl1YpNMScER/wAI/Hr9K/UsrwM8"
        "fVjS2119D4V1FCo35HbePf2j9OGoPZ6ZOqRBiFw3v1+tZOmfG5Lo5/tEZ6/e6/SvjjW/H+rPfxzm/P70lgd38OcZre8OfEqLSWju7+diWI2jdk/gP84r9Qo5"
        "dhqVNQitEc6rTe59g6d8WNVuJNkMjBf7xbge+a7nwN411NfGelWOrahJEknmT77jdHAqovLGRyFBBIr5K8G/tfeCptYtvBei2siTzMBLrE0YwnTP2ZHGHYc/"
        "vGGzggA4zXp3w61KDVv2oPD+geKfEV34g07xJpGoaSF8TXAuow0kQMcgi4jTO0AgD1rnr0F7KbUdEnr8jppS95XfY+nbjRNb1i4bS9XvZ9PvLkFrPUbe4Iiu"
        "QeQUcEruHHHRhXgv7Unw/wD2rPhNoc/7Qf7PN9Jfat4aVn8aeAroGS31u0Tl54oySVmCjd8vLD3FR6H4U+JPgCK81D9lbxzPoN9p87R6z8NfEExvNGuZE4Pk"
        "CQlrfOOMHHPUV1Xgr9tLxb8QrSVNK8Evpvjrw6P+J94FvifMurdfvSWrHmQDkgHJAyDkVyUqWOpTvS5ZR6p6fetbRfRptJ2d1sdsnScbO9yb9kX9oz4Fftp/"
        "CpfiD8O3FveRgJr3h64f97ZT46HvtJztcfQ0vxe+DPgDxL4Y1PwB4stjd+HtbhaCUn/WW79Vcf3ZI2wyn2xXwn+0Pf3P7An7U2kf8FA/2Z7Wf/hVXj3UzaeN"
        "fD0KlV0fUWOZ7SWPpGH5kiJ4yGAr9DtO1jw98VfBen/ErwjqKX2i69ZR3EcsbZDxuMhvZlPBqsZgaWsZtujUTTjLWz2lB+a/H8Qo16lNqUNJx1TX4NH5A/tK"
        "/BHxJ8FvFuqfD7xHte6sJN1vdouI7yA5Mdwn+y4/JgRXoX/BJ39qh08SfET9kPU5Db6hpjjxB4YkiO15kWNDcID3dSVlX2Uivsn9sX9lCP4yeBpPstssmt6J"
        "DJcaJOB81xB1ltW9em5fRgPWvzO1vSYP2Uf2vvhR+0zaMYLf/hIk0nxCQcebazfJ83/AWZT/APWr8FwGBhwDx/Tob0KztB+T+y/OL/Tufp2Nry4q4VliI/xK"
        "VnNee115P8NV0P2N+Gvxb0zxx4WfTvFEimJpBHciPrbzModJY/QMCSB/vCk1TTJ9GvXsZ2Vyh+WRPuyKeQw9iOa8lvtPfwX4klt9JuP9E1W2mtYwrfKssbGa"
        "Bh9QWA9jXofgfxtD8Qvh5Bqe8fbdPQrKueTGD8w/4CefpX7TneTwlh3iqC23Xkfks7SWu6Lc0zgHJ7VQuLkYJP480XN0xB5PPoazru5c5x2r41JnO2gvbwAE"
        "BqwdUumOctx9atX1y4Vic1g6leFQSWrSK1MJMztVu3yQpx+Nc1q95uB+bpWlqt8gBH9a5rV70LkD+dbpHNNpoz577bcnL96tw3wJUZ4+tYF3c5kLE459aniu"
        "/kUls/jVKxkdvY6kPI2jPTsar3UvnSZ8w9fWsmx1LEGGfoPWlGsRjJ46+tJWTG2z87f+C5+rPcfE7wD4cjcnyPDdzcFc95Llhn8lryvS7B7bQ7aHcQEtY1xn"
        "0UV1H/BYzxKmvftaaTpMcgb7D4VsoSufumR2k/8AZq5+aYi2EajG1FH6UuGIwnm+OqPpyL8H/ketmfNHK8JBf3n+K/zLWn67/ZOnf2cNGsZVLEmWa3DOc+9U"
        "77Ube6AH2OGIA5/dJioJWmZcF+KhMDscc/jX3ftanKo9D53kje7LFtcxJOhDYwwNftN/wTa0240r9hX4YWkcmDN4dNyR/wBdZnavxReBoYJJjgFYnbj2Umv3"
        "c/ZA0CLwv+yx8NdCICG28DacGX0JjLH/ANCq6Dk5am1NJJ2Ow1u01ae+jJ8JJqEaoMTm4iVlPph1JrsPAfge18Zlor22EEqLnyndWZvoUx0965y61DQoNYM1"
        "5qliXBVPs0+/cPxHFel/D/U/Dl2VtL21EqFfkW21DBB7d84q8wrVqWFvBNPuv+CzWjGDnaTOf8R/Cqx8LAXjQAOZQieYpyOM7gSelchq114b0zUNuo6jZRzq"
        "AVNwhLKO2G2nFdb8Q9bkimktLVpxELrCrPMXKcdMmuSl1uy8z7Nd39skmM7JZkU4+hNaYH6zOip1Xe/9eZFZ01O0UQHXfDwCzNrungP91hegZ/Onf2/obnEG"
        "t2TeyXsZz+TVKV0y6TBltHHb94h/rUf9g6HL85sbRv8AgCH+Vd6dPrcw94la7Z0DRPuB7h8j9DUaG9kDOkRYdz/9akOi6dHgxWcY/wB1f8KY4trblpig6YJN"
        "NKL+ETT6iXENy0YSONNw5+Y1U8m/Eu6WwtsdyWOatLLGuWifIPvSSTb1wTWiuiGhsCRQDKxKhPUIOKmDRvximIoIySM9smlUMvJ4+lJtCSYkqKCMDqfWo4Mx"
        "X8UrdFmVj9Ac/wBKkdyTycVkeLdbXQfDGq62zf8AHjpV3cZz/wA87eR//ZaV7Rdy7Nqx/M78UNYj8SfE/wAS+ISxf7d4gvLgMe++Z2/rRWHI0lzczXBJJeZm"
        "Jz6nNFfyTUbqVHK+7ufsqXKkux+oP7Inw48ReKPifa6DqlhNDZRyG41Kd0IEdvH8z8+p4Ue7V71+1r8Y9UvtM8uxXyIpJhFEkfASNQAFX6KMfia+nf8Agov8"
        "UfA3w0aw+G/gXQbCzuJbc3epyWdsiPtJ2xxkqM8/ex9K/P39orxdczw6ZppYl95eQA55OD/I1/RfD2AWFy328t5beh+c1V++5UyS8vJPtlhal8sunRbhnPJO"
        "fzpnjHWpTeWlpo+sTRC33R6iYUwGJABhDHkkA/PjjnFYtxql8uoRS2agyrbRLCZCNoY8Bmz1AALH6VZklm1K+EUlw0u3hZG4Lf7R9yefxr6Va3Qo6JXH6rcy"
        "W3jDTNXS5IMKRqpDcKo6Aewr6u0zxMukDwd8VbSctLoWtWtzIwPJj3BX7+hNfIXiJpg6gNzHwCRXuHwD8ZS+MPBNx4K1K45e3aNMnvjj9adOXvuD2f8ATG9k"
        "0fo38QbDTfD/AMSP+E50JE8rUkSaZFbO5XAbnB5HNV/jB8B/Bfx30qz8YeEtZOgeM9JxNouvWbbJEkHIRyOqnuDXH6DfazqPwd8E+OsmVJ9GS1vm6/vYvkOf"
        "yr0DwNbxX9stxZSGNsdA3FfOShOjThOM7ShdX9NLNdUerFqTtbfU+dvEfg/Rfijp/ij4UfH7w9DDc+I7I2HxD0i2QLHfxf8ALHWbReizQPtkOOwb1rzj/glN"
        "8UPGP7MvxD8ef8E6P2hNSFxceC7lr3w/ek5W70yQ/wCui9Y2VklGOmW9K+vvj18BX+KWhRa5otwdP8T6Q3n6RqkQ+bcOsbf3kYcFT618O/trS6z4T1P4a/t6"
        "aVops/Enwt8RR+FfinpaDAuNHuWIjlPrHhnUZ4GcV62Gq4fMaDp6e9o1/LJL3WvJ/CvkuiM7Spy1PvLxx4X1q0sZ7jT5mZrbEkMqc5Xqrj1GOtflZ/wWs+A2"
        "pWnwN1L4o+FbRo7D+1Yr14ol/wCPC8VsyL7I4+dD67h6V+nnwF+MWn6/ot58OLrUFu7vw/cR29rM7Za50+eLzrGY+u6JthPqlcN8bfgn4Y+LfhjxL8EvH1kZ"
        "NC8V6ZLbSvtyURwQkq+jxvg+vFfE8R8P/wCsGAeHqaVaTU6cvNa/dJaP18j2cpzWplWIc46wnFxmu6f6p6r0PBP2SfiFqX7Sf7HvgT4t2Evm3Vz4fhNwwbJS"
        "/sj5Uqn3YKD/AMDFdx8HvE974Z1vxNo9qB5ls66haRN0eFuXXHfKswr5r/4Iw3Xjb9nPxN8Wf+Cf/wAYIWTWfAPiVdV0xWBC3FpPiGWaPPWN/wDR5Rjsx96+"
        "gPiDrEHgD4z6N4lSIpZ6kslhdZ4HUhQfwP6V9rw5jKma5NBVYatWkv70dJL70zxcbTjRxMlF6dPR6o9Y1ea30y7e0Vy8ZVZLaQn78LqHjb8VI/HNZV1qUTE/"
        "MBXX/s/6d4Q+Ln2PwB4gvhHrNjbTRWi55mgik+UfXa4x6gH0r12P9kXwzGdzozV+d5tTjlmNlRq6dvNdGcywtaor09UfMOoXiMpCEnPoKxbuxvr07bWzmf0C"
        "xmvsvT/2YfB9qRusFJHqtdDpnwX8J6UoKaOjEf7AryXmFGOxay6tLdnwDdfDrxrfZNn4bvHyeMRGs26+BfxbvW/0fwddnPTIxX6TW/hrQ7BQF0KLj/YFNvZN"
        "Nt4z5WixA44wgqP7TnfSI3lMLayPzD1z9nr4u6ZbG7vPCkqKBnnrXJ3GjeJtPcxXWiXKleD8hxX6V+P5rrULdreHRo2Ug/wV4z4y+G11qFtMsHhpDI2cEJ3r"
        "spYrnV5HJVwCh8LufH0Y8QSwmK00ed29AlV18PfEucMY/B14V6giI19H+GPhR410nV/OuPC7GPfn7ueK9y8KS6Pa6clpqPgseZt2k+V3qqmMjT+HUilgXU+J"
        "2P5uf+Cj1vqF/wDt563pOpQvDNZyadayRSDBQrBHkH9a6W90HRrXwomrJrcb3j3XltZg5ITH3q1f29dd+GfjL/gr18QPE3xSlv7HwivxLeHW5dKjDXENpEfL"
        "cxjuwC8CvR9YT/gjjqHnf2D+1b8V9LwzCFL3wdFOCOcc/lXVwjicDQeLq16kYynPTmlZ6fpqdmdYfEVYYenTjJqMeib7dvQ8KneNVwDVVp1TkDvXvWqfBf8A"
        "4Jx3+k/2l4S/4KVRK/2V5hZ6p4MdZNwViIvlwN5IAHbJ61D4V/Y0+EHjvS/C2p+Dv28vhu8nia2kkksNWElrPpMiLuMV2C21GOcAqSCa+5hUjiJWpSi/SSf9"
        "bf1dHgSw7oq9RNeqa/Q8Ev7uWS0lhSMkvGUUAdS3yj+dfvX8NrPUNI8BeHdIIZRZ+HrCHGP7tulflLqH/BOf4laZd3Vx4Y+K3w68SwaOILu5Ol+KI0M6CVW2"
        "Rbz87kKRgdM1+gGp/wDBSbwV4U8L3PiDxT+zd45sNN0iyjOpahb3VhdR26qqpuOyTOM4/OvXwGAzCPPN0+ZWV9Vp179jkljMFdQ9ok77X16Ht32vxU9/KrWG"
        "nSQeYDC7yuHI9D71rQBYwJEXa3op5z9a+U9N/wCCx/7FmsMBLrviXT93/P14cLAf98SGup0X/gp3+xLqwz/wvi1tfa+0m6ix+SNXZyynG6X3amjdv+GZ9FGS"
        "SdAskjH5s8nNRtBbZzJaxufV0B/nXkmk/t0/sga2gOm/tL+D2LdBNqLwn/yIgrf0/wDaO+A2sqH0r45+DbgN08vxTajP/fTg1kqc+pDnc7ib+znj8uXTLdh6"
        "GFarix0xs50e3jA6bUHNZOn+PfBGrsBpnjrQLj0EHiC0fP5S1s2rfbE8yCSOcHo0MySf+gE07Ritxc/M7DHsdNcbVs09sHFNWzgTPkoFz7mrL21zFybGb6+Q"
        "3+FRNKR95GHPdCKabezLsIlqETEZUZ684ppSRB8qqfxpTcx5wJhn3akSaNzguD9DVaisOUjjLc4p4kfoD+FIhjzxz71KsSuvBNQ3YLELjLc157+1Zq7eHP2Y"
        "viT4kik2NY/D/WpkfPQiwmx+pFd7fg25DM6qD0LuF/ma8K/4KPeI5tA/YO+Lt/vK/wDFC3UO7/rq0cOP/ImK5Mwm6WCqzXSMn+DN8NHnrwj3aX4n89lnbM0O"
        "4jr/AICin2Nw0cO1vX+gor+V1KlY/WpRqc2h+yv7V3xJu/FPi1fE2tai01xf6jbpI7nogA+WvFvjTqlk+vySM/C3rDOegwP6CrX7Ret3Or6RLrltPwmr71we"
        "gDcf0riviTdi7tlvWkz5xikznqGU5/QV/U9ZqjRdNLSKVj85pRbakzqpdehj1IxTW48mOzjjjweWuJADn6KnH1atOzmgi1VVVRworg9Pma4vdMtd5bMKSuSf"
        "vFuc/liu7toAuqAvxlBjFFKo5tvzKlG2hU8X3arISgySO1Xvg/43uPDHiKOdXIUuM81W8T2DSxmUDiuZs7k2d0JMYw1E5uFZMaSsfrR+yJ4+07xh+zXe6PfF"
        "Wh0rWSST/wAs0mXcD7DOa6jRJL7w9fmTTb3zICeFVs4r5r/4JG/E3QfEXjjVPgt4lu08jxRorxRo7f8ALeL5kI98V6z47v8AxH8CPG8ul6pI81nHKRG7/wB3"
        "NcDpwljatFLf3ku6e/4pndTlL2EZdtP6+R794K8ey6jdPo8kY+1RpvjjP/LQDrivMf2hvgJ4X+L1pra2VukmieMNGn0HxVZ7fmiLgmGVh2aOUKQfQ1saF4m0"
        "Dx14etvHHgS/RNW01hIIlP3sdVI9DXM/HX4s6n8Nr+y/aI8D25l0bUCtl4z0R+kEvaTHbPY+oFcNDC1I4z9yuWT0s9Pe3S8r7xfdWN5VU6fvbfp/W58bfs7/"
        "ABZ+Ingj40+G/At5K39v/wDCpb7R5beU4+06jo12xhB9yo2+uGr7Z8BfEbSvj38JtM+LPhaMBbtfNNuSC1rcqP31u39PXivgn9vrxjp/wo/ba+Ef7QngI40v"
        "Wtae8TAwri48sTqcf7SDI/2q9b/ZC+Mb/BL9rPxj+zLqc+3QPE17/aPh0ucLG8w82Ir6A5eM/QV9PiMKsTh/awjaaXNbyTfMvkrfc0csajhLlb0f9I679p/4"
        "Waf4K/aB+Hv7cmkQpbjTU/4Rn4hugwbzw/eHy1nbHV7SZlfJ/gJ9BXVftL/BHUtd8C38kcOL7Tm+0xhOf3sR+fb7HBI9Qa734h6DF4x8Da/8NNe03zrTU9Lu"
        "UiRl6xyRskifVTz9VFcn+zJ8WtU+If7JXgHxr4lX7TfTeGI7XVZXOTPLaySWUjn1LCBWPuTXkYV1cHX5qK+J3+f/AAbO5vNRqU7S6HAeANd1vw58QvBfxG0O"
        "8KNqGiShnVsfv4ZQ36hjX6Y/CLxHYfFfwDZ+MtMC5lUx3kPeGZfvKf5j2Nfkv8QvGdx8KtOv7G3iLL4V8RNNYhu9ndodv4BgV/Cvp79jP9p6+j02WPTNQkWH"
        "UoVleBG48wDOR74OPeuPjTJMRmeXLEQXvQ281vb7rNBga8KVWz2Z92/2JDGMyIKY2n6emTLIoHuRXzHq/wC2T4XCv5nj62XaSGH2pcqRnIIzwc1yGtftsfD2"
        "Lcbn4kRj123Ir8ejgK/VnqSxlGOx9hT2/h4A77qMH3YVnXlr4VbPmXcXP+0K+JdW/bx+EVuDv+I24+izVzOp/wDBRH4SW7FR4tnl/wB1zWqwE/5jF46n2Pum"
        "+0zwS3W6i/76FUZNI8DKuTNEfyr4Rm/4KT/CmAnbdXMvp941Q1D/AIKj+ArZCtnpd0//AGzNX9UqL7Rm8XRPvWW38CxfdaLPsBVG8m8KwMJIkjIVgeg7Gvz3"
        "13/grX4d0aAznw5c7R3MRrmLz/gsxaXKeXp3hSZs8A7MZqlhpJ6sn63StsfLv7dX/BCD9tfx1+1F4/8Ai18G9T8J+IND8U+J7zV9PE2sm1uYknkaTynRlI3L"
        "nbkHBxmvmDxh/wAEdf8Agpl4QlcXP7MeoX6Ifv6TqlvOG9x8wJr9SbP/AIKRfEHxFAL7TfCaKjdDIeakT9vD4uStmPQrSP8AE0p5NRqS5k2m+z/zFHOeRctk"
        "7eX+R+Mviz9in9r7wOXXxl+zB43sgn33Ph6SRR/wKMNXnGteGNQ0C8Njrmk3FjcL963vbRoXH/AXANfvDq/7fXxusNLe5jhswAOVbJB/A187/HLxJ4c/au1m"
        "z1/4teAtDvZ9PY+S32BQTnqCQBn8axeQylpGWvn/AMAv+3qcd4/d/wAE/JtTdxAfZrqYYP8ABKwx+RqeHxH4ss42t7bxHqEcb8PGt3Jtb6jOD+NfpLrX7Ln7"
        "L/iKHZffBLRkIH37RGhP/jprlNU/YD/ZX1NG+zeFdTsW7Naau4x+BzT/ALDzSD/dVfubRK4hy+X8SD+5P9T4S0/x74zsWBj16U4/vYP8614vjP44iiaE6pGw"
        "b726Bea+pdd/4JqfBy4ydE8feJbPJ6O0UoH5iuR1f/gmShuD/YPxvZE7C+0XcR+KMK3h/rfhFanVnbyn/mxfXeG8Q7zUfnD/ACR4Qvxj8VKoDpaSAD+OzQ/z"
        "FTW/xl1iaRYH8O6bM7HCqNNO5vYBOTXudn/wSY+Mus2ZuvC3xZ8LXeOi3cU1uT/MVP4N/wCCXf7d/gnxTZ+Nfh5o3hjUr7SrgS2r2utI43YxykqAEEHoa0jn"
        "XGtBq9Wol8pf5mqo8O1V7ig39x4pafG17dvLl8L2EcgbaQs8kRB9MZBBrWtP2iNTtMfZLC5hPY2niKWM/rXuPjH4E/8ABRa68PX3wz8Ufsj297PqGmS2oudN"
        "0yCWYRs24uhRuXHZuorwrX/2Rf2ovC5Ya9+zb45tivDbvDU7AfigNdUuNOLqFoqu2vOnFfnFihk+UVVdxS9Jt/k0b+j/ALZHxQ0hw2l+K/G1qV6fY/FTHH5s"
        "K7TQP+Ci/wAfdPUBfjV8T7YDps1TzQP/AB+vnjXvA/jnwwf+Kk8B61p2WwP7R0aeDJ9MugGayi00P+sikTHZlYVVPxF4opv35xl6wX6WCXDWVTWkWvST/W59"
        "qeD/APgq38fdM1OH+2P2mfHaWag+YlzoyzseOPvA9+tdNbf8FhfjnbS5T9oy1lXd8v8AafhNA2Pf93XwKupSQjK3jr9JSP61JHrV4TiPUJSPaTNelS8Us3gr"
        "ToUX/wBuSv8A+lnHLhHBt3jUmvnH/wCQP0dX/gsZ8W7LTLW90z49eANUuXP+lWeoeGli8oezALurpNB/4LJ/H1ry3tV1D4Q6j5rAZVpIQOnUiQYr8wTfXcxx"
        "JKHH+2in+lQTRW5H73T7Vv8Aetlroj4o1W71MFTfo5L/AOSMf9UUlaGIkvVRf5cp+t0//BXX4p3kqWfiL4BfDXXBEQ6Na6vcMoPHIKynmuG/bw/4KU+PvjX+"
        "xR468A3/AOzzo+iWutW1lZT6xaa3PJ5ObuGXCxuMMSIiMZ4BJr8x45bWA5hs4UP/AEzDL/I1Ylv/AO0LT+zr2Wd7fcG+zm+lCEjvtzjPvV47xGy3HZdWw/1F"
        "xnOMopqq2k2rXtyq9u3UeG4Zx2HxFOp9ZUlGSbXJa6TTtfm0OfijTBwR1ordg0jw3tONMk69r1hRX5B9V/r+kfa+2XmfoP4mt49W+Hl+sjbv9Llxn1zkV5XJ"
        "rdxqukqslwGbTojFMrt0TBCn3JLfpXf3viS2sNLg8OXMbA6jLK8c2eAwI+X8a8n8SWy6B4mTz32WupK1vJzgBicqfwYYr+mMwnZppeTPgqSTPR/DBSfxHpyh"
        "cj7DD/6AK7xJS+tLycbcYNcP8MLWW4v7K6kBJj0+MMcdwMf0ruHXytSR2J+aunDRtSTfcibTkXtVt/tVqADzXF63pkySsYxjnJIr0F1iktsOvGK57W7QFSU7"
        "d8VtiKfMrkK6NL9mz4max8H/AIsaF490y5dJNM1KKYlT1QMAw/75zX7KfE34c+Ev2jfhta+MdKdHe8skuI2QjOGUEV+H+mXYgvhGeMN1Nfqf/wAE5/jBq3ib"
        "9nOzW0vjcXPhu5axvIy2SYT8yE/hxXi4+jWUIV6LtKD/AAfR/M7cJNXdOS0ZwNsPGf7NnjYTje1kJv3in7pGe9fQQ0TwJ8Y/A134j0d0n0fW7E2niTT15MBY"
        "YWYD1VsHNa/xQ+FehfFnQZL+1hUvKn7yMDlTXz54d0z4p/ss+NV1nTHkuNIlfbcW0oJjkjPVWH0/KtvarMaalCXLVXTv5f5PozTkdB6q8X+B8g/tpeEdUi+B"
        "kvgbxKAda+EfjuJ4pz1l026OwOD/AHQdrZ96tftB+L4YLH4VftQeGXZjJa/Ybq4j7tE4lj59gzr/AMBNfUH7dfwB0H47/BbxR8WfhHGSNZ8G3lhf2u7MlrdR"
        "AXFuj+qlkYI3vivnT9nT4cwfHT/gl2kFkPtN7odzNe2a9WHlvvZR77Hbj2r28NjIVlGb0d9V2b0afz1/4BhOlypry/4b8D9B/D/jTTviR8M9H+JWhgGW4sY7"
        "ptgyCWXbJ+v6VzVp4ftfBui6d4C8KfD3T9M8LWWjj+zLrTpiCtw8sjzxSwnhdzSGRXU4JJB7Vx//AATH8c6XrPwGs9C1OcMdLu2tZdx+6jD5T9P/AK9fRc/h"
        "PSrB30a6jH2WbPkMefKJ/hz/AHT+lfP16kMDi5U2no7r0/4F/wAWdcVKcE+58Tftf+Civhy+1iCA7LzSbixnz2kQGeBv++o2X/gXvWV+xB4+06z02zt2m2tA"
        "V2nPOOo/nX1B8b/hp4d1Lwdqek+IZPLgRBJc3BXOxFOfNx3wucj2r5N/aL+Atp+wp4u8KJ4R+Ib+KvDfivw9HqOjeIlgSOO7KkLL5Ww4aL5o3VjztfnkV7uG"
        "zLCYvlwcnaU78u+tld67bdDmlRnTvUWy3+Z2f7ZX7MmkXniE/GzwCGisNblUa5aW7ELbXpGPNAHRJcc+jg/3q8Nn+B6yDMgdvcsa+q/gD8StL+Jfhx/D+ux+"
        "dY30BguoCeSjenoQQCPQgGqviH4P3HhXXbnw9eASNbviOYDiWMjKOPqpB+ua/Ps/yf8As7FO2zM5NyjzRPlb/hQ8AOVsyf1py/BOOIZFn/47X1APh9GBxBj/"
        "AIDTJPh/CFObYflXz3LEzfMfM8XwmER/48z/AN80y5+HHlKR9m/SvpSbwNbhDmEH6isTV/BVvyfL/SnaApcyPkn40+F20rw4ZfIx1ycV5HpRTzYl2gZYdvev"
        "qn9qPw3BZeCpGCAcnnFfL2n2SrNEVJ+8OlYVY+8ioPufQHw+ggXw7ASo5Xnit0oi8KFFYPgxWj8OwBc42jtWoJyoz/Ou6KVkcEr3M/x3uXw5Owft2rgPCTS+"
        "S5ZyfmrtfHl4T4flXcPfFcp4NETWJJxkt2FNW9oiXfkZqREjJB/M0kofacDr3FTAxr90/pWr4ag0q5lKXrgAjqa6ovU5ZK6OZZplXlD9RTVfgb4z+NemQ+C/"
        "Dt0N8VwpB96ZffD7QY1JEy5+tbcxgqcu5d+GEUMHhppwDuIziu/+D+oT/aJiIgQGPaub8KaRb2Pht44TnC8Vv/CMyL57HH3j0Nc1VxO+gmmkdjrcZvmEqyPF"
        "Kn3JIZCjL9COlZtrf+L9Jj+z23i7UzHn7r3jt/M1eubhdxwT17Gs6+vyDhTwPSsE0tkderPA/wDgqTZ33iX9i7WrjUryeaTTtd0y6ikkk+ZT9oVDz16Ma/KX"
        "Q38UWmtXOk6leXLxjJt2k+YHnsT7V+tn7fzDUv2M/HUJAPk2VvOPbZcRt/Svy81exs9UgKXMlwpgLNALVgD5n8JOewr5TO4f7WpLsvzZ9Lk8/wDZZR83+SML"
        "UIr9kO1o2P8AtwKam+HnhjRfEmkXE+v6bDNNFesm8LsO3AIHH41Zu5oooQJMFggDH1OBmj4aXkCSapaiXAW7R8Z7Ff8A61eSoxdWNz0m5ezdj6A/Ye/Y8/Z+"
        "+NnjnxT8KPjnB4j0/Vf7Lt9d8GX2jasIVutNZmjlUowKuUfAz1+Vwele56n/AMEVf2bb9y2jfHHx1ZeizwWc6j/x0GvMvC3iO98E/CP4TftS6Wkjx/D7xHqW"
        "h+KzAMudFu5AS7AclYnlY+2/NfXVl8Ro76CK903UluLeeNZIJ4nysiMMq6nuCDmvoMBl+CrU3CpBXWvXZ6r9V8jxcbjsVRqKUJaPT5rf8LP5nzR4k/4Ia+HZ"
        "AD4S/aonQnqNU8Khv1jYVyGq/wDBED4x28hGgfH7wher/Abqwubcn6jnFfatt47mVwWlJz6nrWrafEUgjdOB+NdMsiy9v4X97/zMI5zjUtZL7l/kfn83/BFf"
        "9ryFilr4w+H8yZ4c65KufwKUV+ikPxGtxGM3H60VS4fy+20vvH/bmL8vuPz0+Kd3dW3hmy1u3Yl7G9JPsCf8R+tc141uYPGXhKV7NhuZPOtnB5RxyR7c123i"
        "zTRcQXehXGCshYqPevHmvbzwZqMlnOrNbs3K9h7iv07MasoT974WrHLh4przPdv2ftYj1/wHYayD+/dTDdKP4HjO0j+v4132pRBJ4HJ6nvXjf7NOvW8E2qaJ"
        "bsPLklW8twp/vfK/6gfnXserzborWZ8fM1etgKqq4OEnvt9xlWhy1WkbUUDSQhl5AHSq15pzzQN+4PscVZs7owQK2BjFaNu8N1GMAD1r0mosw1R5drmmyWl3"
        "vckc+lfYX/BID4v2fhr433Pwu1WfFl4p09oUVjx9oT5kP1IyK+bfG3hpnt2uBEeBnis/4N+Prr4VfE7RfGthO0c2l6jFOpU84Vhn9M152Ioc1OdJ7ST/AOB+"
        "JrTk4zUux+y+ux654Jvm1DRmZoCx3xmnx3nhL4raVJomrwRxzSJgqQOtX9L8X6Z460DT9eswr2usWMdzbuBwd6g4/OuK8S+GNQ0DVxqmnStEVbPFfOUIKrpP"
        "3ZrZnrScoq61Rwy+C/Fn7P3jSaH7M994a1JvKvrZhuVoyehHtk814d+y58Prb9mn46/Ez9l+Fh/YLayNb8L+Z91tPv0MiKPVVffF+Ar7g8M6zoXjjSP7G15Y"
        "/tO3ASXpJ9Pevn/9tD4bQeEfFPgn40afE0L2M7+GdalA4+y3Db7SQn/pnMoAPo1exgcf7bE+wqq0pKzfdrWL9dLfM56lLkhzRd0eU/sKeJ/BuhfGzxj8MdOm"
        "a2s7y6lOnxzMASVY8Y7EZNfbvh/V7PWdGOkam6m5gGxnJ+9jo1fkVe+M9a+Hf7UGsa5pbPDPaa28hRTjAJyR+ZNfor8M/ijaeNfC2m+OtOlwbmILcqp+64HN"
        "dud5d7dqvF72+/8A4Jhh63L7jPQvFmnJcwPa6nbLPGFMbh+RJGwwQfwNfEH7T3wc+K/g39k288G+OPEFhrOj/DTxXJd/Di/tmY3cXh+5Y+dZ3SkYVoXcbSOC"
        "qewr7kGt2t/p2+UAkjkfzrxr44fYvF3hDxL8P73BF9ot3AqkZzmNv6lT+deTgYtYinJrWDT/AEf3ptfM3q/C7dUfI37KXxdk0LVoLNmZlaQY578j869o0j9t"
        "7wR45/aN1b4Za/fWsFmskFj4f1YygRy3CRgSQSMeBukLBG6ZXaeor87PEvx3b4Z6SfDnhfUw/iCeEJNLE4P9nArgsSP+Wp/hHbqa81fx+NNsVs5LtmeZgAWf"
        "nOc7s+3XPXPNfnvi3xpQwmYUcDgGpzg71Oq2tyX763fZ263R9fwnwzHH4WpWxd4xlG0O97p834ad7s/cT7FGDiSJlI7Mp4qtcwQAEAA+1fmb8Ev2+/iP9hjs"
        "rPxvqMEYO1A90ZMqOAfnzX0B4M/bD+JN5Grt4yhuwwGY720Rs/iMGvz2lx7lt7VaU19z/VHfPw6zSceahWhL15l+j/M+orqzRgQIwPXArC13S1MR2oc+1cv8"
        "Nf2qfBt/eJb/ABX8MXyW5+9eeG3VnX3MUnX8DX0d8M9M/Ys+LqpD4Z+Okkl2450vVXWxuQfTbJgH8DXv4TinJMZZUquvZ6P8f0Pm8w4Sz/L7utRdu6tJfer2"
        "+dj4T/bF027TwJL5cbAc9K+Q9GE8dxF57EDd3r90fHn/AATs/Z68f6N9k8TaLql1bMM7hfna3vuXj9a8ym/4JZ/sV+G5gIfhF9oK8hri/kf+teq8ZSrNNHgf"
        "U61O9z8/vB2o2P8Awj8EZuEzt/vitEmCb7kin/dOa/Q3Tv2SP2Z/DkSxab8HdKQJ90PGzfzNbFr8P/hD4fUJp3w60SPbwALBf612xxUXHRHG8HO+rPzD8aeH"
        "dRvdEkWxsbiUkcCKBm/kK53wT4D+ID2rR2/gbV5iW42afIf6V+reralY2Vv5Xh/wTpJPYC1Qf0qDR/FHjuEbYvAlltz/AMsYwP5Cl7eXNzcv4jWGjbl5vwPz"
        "Tsvgv8bdUb/QfhPrsgPT/QWH8619N/ZX/alvvn074MawM9N0YX+tfphF4v8AF0UHnyeCJVUdXSIkD8cVUufizrVkcv4dlUdjtNWsTVe0RfUqP2pM/OWT9nn9"
        "qPw2GOr/AAe8Qxr13R2Zcf8Ajtc74mg8e+F42PiLwxqtnt6m6sZEH5kV+nNv8ftUtJAxsbhfUZOKv337QOi61afZfEXhW0u42GGW7s0fI/EU/b4nrD8SfqeH"
        "e039x+XPh/4xSfYG0xpUB24zurtPhZ46SCKQyzgZY9a+zPGfgH9kb4gl28R/BXREkfO6a2tPJbP1XFcJN+xB+yzqTO3hjVdT0fechbe/3KPwah17r3lYccNK"
        "LXLJM8abxzZSOVEyknqAagn8W2TthpVH416vdf8ABOzw8ztL4Y+ObqD91L6zDfqprgvHf/BPj4/2Mpm8HeMfD+qr2R7poGP/AH0MVKr0X1KlRrxWx4p+1/qd"
        "pr/7LvxB0lZQxfwvcuuD3QBx/KvyubWnZCR0bnGfWv1e+OX7Iv7Vmi/CDxefEXwtuJrJPDF811dWF3HMiRiFizHBzgDmvyNvDFaWkTFzzCh491FfO55JOrCU"
        "e36nu5KmqUlLuJqupsVZvMOcetVfhxeSSeIb+DJxJAjcHuGx/WsrUtUQgrnj+dXPhheRr4tYHGJLVh+RBr51TvWj6nv8tqUn5H3v+wxqmnat8C9d8JaxDHc2"
        "h1qWO5tpwCskcsCZVh6HBqp4d8Ta1+yjfnwrr/2jUfh1Jcn+yNYTMk2g7jnyZh1MAJ4b+GvOf2TfFTWFn4l0WO6Eau9rOF8zGT+8U/0r0TUtb1Ce3e0ljFxD"
        "IpSSORdysp6gjoQe4NfZ4Zc+GhOLtJdf0fkfJYpqGInGSvF2/LdeZ7PaeNtPvLaO7stRimhmjDwzQyBkdSMhlI6g04+LCxyk+a+WPD+uX3wW1kW0Dyr4Su5x"
        "/o0rknRpWPVSesDHt/Ca9j07XPkEjTBlIBBByCPWvSoV/baNWa3/AK7Hm16Spap3T2/rueix+LLrHyyd/WiuOtvEkAjwzr1oruUY23Ofn8jy/wAdXotdUMuO"
        "vNeYeP7SG/DTqOvIr0nx5Esku4jqOted+IwdhQHoK+uzC87pnpULaHP/AAd8Y3fw/wDidpr3k3+gXVyLa6DdFWQhdw9MNtNfX+qWIXTLZpMfJPtOK+J/EVnH"
        "LEy9GIIVl6j3/rX1p8O/Hy+Pvgbofi9iGuJIlivgD924iOyQfmM/jSyOso89CT81+v6G+JhdKa9Dv7XTPMsQ0KHO3pWdctd6fMACcZrW8ManHd20aynaCtau"
        "r+FZr2zM9qgbjIxX1UY88OaJ57VtzIka51PTDF5ZYbfrXA6/4XlUSXUMDfIfmx2rv/D9zqmkyNFf2oWFTzLJ8qqKh8SQJbXqa/p+oypaXMZV1a1wkx9AW7ej"
        "VM6ftUioqx9//wDBMz4tp8X/ANkTTtCuL1f7X8MXUumybmG4FPmjznsVOAa95h8Q6b4j0YW+rW0sFyHMDmSMgCUdsnjkV8J/8EyvEfhPw18T/EPw4jtLW2j8"
        "T6XDfabl2LvPD/rELZ5JU5xjjFfYWu6DPBsu5DPIsEwmEc1xJtlQdQVPUgdO9fO4rB04YpqTs73Xz3/E9OjOUqSsQTQahpGsmxeJ1VjmCYA/oa6jWvAyfHf4"
        "W6z8MdectNqOnPFa3Bj5WZRvhfOOodRWPNbwWS+YmoyLAZkaNhOTkN90855B4/nW34b1x7bXLpPPcSpcCW1n85h5bAZ2+mMisMXKVSknDSS1T81Y1hHleux+"
        "Pll4jvPFvxe8UeIPENqYbs6vLBdQOMGOaL91ID/wNGr6z/YV+J9tqeja/wCC5Z9y2UgmtxnoOhr53/4KQ+Dpv2eP22vGUlrb+VpXjSOPxNpLIuFJnGy4UfSZ"
        "CSP9us//AIJ0ePNSl8e61cGdzHNaEN+dfVwxEMbhIJbyVzzPZyp1H5H6M23jZGsdsVxgAHIB9Aa8f1r4i3F18fLnw4zZjFrbTK4OciVJEYf+Oio9P8bCy068"
        "uLuc4SNj+PT+tcrM1nH+0RpOps3zT6NbxP7kMSP1NKjhFTU9OjFObktD8Yj4ouNP1q/TziQmo3A3MeTiZxk+p4qY+J5dba4uPN4ii2RjPVm4J/LNRfEPwxd6"
        "H4g1ywvLCa1u7fWbxLi1uIiksLfaJDtZWAKnnvXPeHLe7tWxKTyeRX8V4uipVpSe92fuGGrzjCMelj1L4e6xLYBY1l2kHjmvZvBvxHurAozTtj614L4fO7Gx"
        "TnHpXZaTLfIqgKR718/iqMm3Y+nwOIUIo+nvCPx4+wqr3ExcDtmu4sv2kfDUkSrqdtFIB0VwDj6Z6V8gw6lqiDam4mnT3evOMhn59K872NRy1PZWMilex94e"
        "Bf8AgoH4v+GUqv8AD/4ta7oyqciCHUmkh+hjk3Lj24r1fSP+C2nxE0q3jPjW18J+JY/u77uxa0uH/wCBxEjP4V+VtwNfkBIL/nWfeW/iCUoTJJ8jZHzV7GCx"
        "uYYaS9nWaXrp9z0PFx+FyrGp+2w8ZN9bWf3qzP2h8Of8FcvBXiWy/tHxB+zlq9vAThrnSNft5l98JKVJ+ldDp3/BSb9kzV7+K0vNP8b2YkxvurjwlI0ER9Gd"
        "Tjj1FfipB8T/ABloklnYzTymJG4XJxXf6f8AtO6xBZizuJmBC4XLHivdhxXxDhnZOM15r/Kx4E+DOF8Vq1KD/uy/+STP148Yf8FCv2P/AAnZG50jUde16YDK"
        "waboxjGfQvLgCvmz41f8FsPF/hyWS3+E/wAKtG0W3Gdt74guzdTn3CJhAfbNfDmpeO/i54l0kalo2mvdQSAkNb/vGHuQDkV418UfiraeHxL/AMJfJe/ag2Ps"
        "rWTRkt/vOMAVFbirP8c+RSUfKK1+/VlUuEOGcth7VxcvOb0+5WT+4+tbz/gqf8X/ABp8TLX4ieJP2jNZt9UtZALP7JOYLS3GfurAv7sj13A19b+Bf+C1Pica"
        "JAvxG+FfhvxQPLH/ABNdIvDZTv6O8Zyje5Uivwz8SfEubxBIIdL0WGHzGCrszI7kngcdT7Cvpb9lz9hr9sLxrFaa14g8RWPgLSLlA1tJ4hLNcyKejLbLlwD/"
        "ALWM1zOvmmDTrRxEoN93e/ydzaksmzGosPLCKpFbOMbW+atZfM/W7wR/wVw/Z51bUvsHxm+Dmv8AhRJSPs19ZxLqEEin+I7cMPwzXu6/tN/sEXHhKDxrcfG/"
        "QPsVycRq8LibdjlTFjcrexr8eLb4U/tqfAzXpfB3i74cWnj7wu7/AC3miEXFvMn94R5EkD47YGK6P4g6fqPwuutB8QfCrSvEraTrVsy+IfDGt6PLcvo9wDwV"
        "bGZYG9M70xkGu3L+L85oVeXETjUj5WTt5NaX8mvmZZlwNkWIo82GjKlPzvKN/O+tvNN+h+l3iT/goP8A8E8vDm6Oysda8QuP+gXoDqrf8CkIFcN4g/4Kkfsn"
        "R7k8N/sneIblv4ZLzVYIAT9ASRX5/wDj/wCK3hLwR4FXxpqngXxMXt5QmqabaW/nCGPHFzC7Y8yH1Bw6Z5GOa4nQP24v2UNbRfN8eT6czdF1LTZEx9SARX6T"
        "luaZPmdJVadX5N2afZrT+tj8mzfJs5yXEuhXpK+6aSaa7p6/5rqj748T/wDBT2O7f/igv2cdK00D7pv9ZlnP5KMVz03/AAUx+PspxpvhTwpaDsfsEkh/Vq+X"
        "vD3xf+Cfi0A+FPit4evS3RE1SNW/75bBrZM25d9qEmU9HhkVwf8Avkmvdpww0l7rT+dz52rPExfvXXysey/Fb/gob+1Jr/wo8U6FLrmhxQ6j4dvLSWO30VUY"
        "pJEysAxPBwcZr8gPFVh4W8lbdo9TtJY41TZJtcDAA7V97fEPVNR/4Ry6s4YpAJISrbkIyMV8TfFbw5cLqErLBjk9q8fOYQSXLE9PKpzu7yPHNbsfJmJtrtpF"
        "zxlMGn+BTL/wlNtGl7FblyymW4fai5U9T2rT1DS5llKPnrVzwnoVtLqab0yfcV8f7CUq6a01PqvbJUWmfY//AASN8UfBbw5+0T4p0P4+x6PeaLqPg3y7e71C"
        "za4tY7lbqFxyvKEpvAb6iv0Z0v8AZx/4J4/EuHz9As/C0rv0/sbxK9u4/wCAM3H0r80v2V/Da6HZXepraNGZ4gocrtyBz1Nd34q8WeCdFzPr3iPSbVh1M90g"
        "b9Oa+2wKVHCLml3PlMZL2uJdon2l8Q/+CYH7NfizSrix0TxN4l00TRFF23MV7Fg9iDjIr5t8dfsIfF39m7wve3f/AAk7+KvCelL5kWq6Vp8kl7p1sDlvtFr/"
        "AKx4kHR4txUdRgV4bqn7WXh3woCnhLx1rdzKv3E0m8mRM/7xbFfQfgH4W/8ABSn4j/CfQfi18OvjHptla63afarPRdT1dzeW8ROEZpJF8sll5wCeGwe9aqtS"
        "qz/du8l21M3QlGHvKyffQxfh3+yV+0r8Y/Cdt8QPgv4Li8ZeH70E2uueG9Tint5CPvITuBRx3RgGHeivKJP2Cf8AgoF4d1K+Tw/odzYreXj3V2vh7xqtpbyz"
        "vjdII4pAuTgDOM4UDtRS58f0g/uZqqOCt8S+8Z42m/c+Z3xXners0mdx5rufGNwraer5/hH8q4O+fzASefwr9Nxsk5HFQRzWsWaSISU+teufsY6tHd+HvFfw"
        "9u3/AOPd4tUtFz0Dfu5QPxAP415TqkuEKEY962/2a9fm8OfG7TFDlYtWim02fHcSrlP/AB9R+defgqsaGPhLzt9+h11IudFo+vvCNrDLZxhZAD0GfX+tegeA"
        "7XV7u4ltR9m8mFczedL8yj1C9TXAeAdNXSNXtVnuSbrfiTPIhOMDHvnqa6NruXwV4qu9X13UYrLTWiZ5ru4kCRwrjcSWPA5z+dfoFKEXC8nax5rWtlqW57nw"
        "3PZ6pbSRtJe20jr5krZ4PKsg6KO1cR4l+I3gWw+Gt1f+ONWttLsbdWEl1fShFUjpjPLEn+Ec14F+0H/wUL8E+EdXvrL4E6SNevnBRtavVK2URH/PNBhp8Huc"
        "L7mvkrxt46+Inxo10+IfiD4rudRndiyLKdscWeyRrhUH0FfAcUeIGWZE3Rwy9rU/8lXz6/L70e5luR4nGe9P3V+P3f5/cfSHjX/go34h0K/sbb9mSS40u/0u"
        "Qtb+MriMfaQxBBMERGEBH8T5PtWz8PP+Clf/AAVYuB/Znhn9sDxS8czZK6lBaXQGfQyQkr9BxXzHoGgxWJX5MnvXqfw88VtoksapEoweoFfz7xDxnxDmWIdZ"
        "1mn0UXyxXol+t35n6Rk/D+WU4qNSCa+9/efY3w1/aX/4KT+LoYl+IH7dviRFkxuttN0LTlAH+8YP5CvYdE+Jf7Wmg6i3izSf2x/iDLqEigyG/XT7iCTjvCbZ"
        "Vx7Aivlr4X/E4maJ5RjA4x296+lfhv8AECw1SzSO5gUkr0OOPevjnxVxJza4mf8A4E/0Z+g4fhvhz2aSw8H6xTOJ/bt+OvxJ+Pfwv0Cf4722l33iXwpqT2+m"
        "+KdF0r7F9u065/1kF1CGZVkSRUdJEO1huUgEis/9hG+0rwrbXmq3xCCY7Sx9K7n4yeE9G8T+HbvS7iJfLuoipIHQ9j+Bwa8J8AXtz4Ym/wCEUMxjlS42S9uc"
        "/wBev41/R/g3xRVzrLKmDxk71aTbTe7jLb7ndP1R+P8AiJw9RybM4YjCR5aVRbLZSW6+as18z7inOlajp1rGjgLekMw9t4xT/HFlo2nfFbSLxZguy1U59NjZ"
        "/pXNaBbm4j0tftZ/d2seR6HIrR+NGkzaZrdvr8kx22+j3Um4nptjZhX7alCK1l0Z+cScrXscT/wUv179jr9tyWTxAP2XvH2n+MoYfKi8c+HrK3gnuAoIAuYW"
        "YLcr6FsPj+I9K/MTVv2Yv2rNI1uey0b4BeIdUtUlItrqHTyrSJnhigztOOor9FPgT+2Z8Vfh3YWtjr9rpXiqySJN1vrVqFlxjtNGAR+INfW3wb/bq/Y+8ZtF"
        "Y+PfBd/4NvXwGlmtxdWZPtJGNyj/AHgK/m/MeHsFiLNwafeNvxPqMHneNoXSkvRn4k6X8Ff2tNKwbr9lPxyfXydEd/5Cuk0zwD+0hEn+kfsu/ERcdf8AilJz"
        "/IV/Rt4D+HXwq+I2lprfw+13S9ZtHG5Z9NulkA+oHI/Guqt/gXolqNwtQCPc185W4YyuTs5yv8j3aPE+a01oos/mxi8M/Hi25l/Zq+IC+7eErn/4mpVtPjJE"
        "CZv2d/Hi4/6lW5/+Jr+lNPhTpcY2+Xj28xv8asQfCXS5vlWzdyfRmP8AWuKXCWW788vwO6PGGafyx/H/ADP5mdQ1/wCINghF18CfGqEf3/DVwP8A2WuN8U/F"
        "7X9MYrc/DPxBakdTdaTLGP1Wv6l7z9nfQ7+EyX2ihUxy8zlR+ZNeQ/F34T/sj6BFKnxE+JfgiwIB3wX2swM/02ZJz7YrFcM5RRd51WvWxp/rVnVdcsKab8k3"
        "/mfzufDmY/FKxS7HxX+H2hXXmELo/irXXsbg46fO6eWue2WrbvPDlvI09hqKRx3FtIY5jbzrPCWH8Uc0eUkU9QwOCK/XH4h/Cr/glv4heWDUI9I1vdnP9leF"
        "5ZA30YRgfrXyz8bP2A/2CtZ1CS++Cek+P/DtzIc79GvxZ22fUxSEg/Sssdg+GI0UoYiKkuqd7/JXO7LsRxXOteWGlKL6OPL+LsfE6Saj4bjM+maxJGE5JjnK"
        "EflXoPwh8P8Ax3+OkP8AZOmeF49Y0jO2fUPEdurWUS+vmSDJ+i819CfDb9ij4QeBnGpeJl1HxfeI2bZ/ERjEcI7ARRALIfdifpXqkh2Wkdjb26xwxDEUKII4"
        "oh6KqgAfhXxOLrYGE2oPnt1tb/gn3+AweYTipVVyeV7/APAPJ/ht+yp8CvhRrFt4ws/AWjX3ia1T93q0GmbIbZu5hiYkAjs7DI7Yrp/Enja0sbkTJZPql8ZA"
        "6wBywLDkFz3rd1JbOQGG4u5JSOsUPC/pXJ6+mrQKYvDekCMn+IJlj+A6V5FbEObu2fQYfDxoq0Ul3sjsrvxP8U/GujJr2rfDi2XauFbSpmWRB7hOa8r8efFv"
        "9rzR9SfS/BHwc1zVbNB+7upNWCBvbDnIx710fgbWPjZpC3OpJaSRwQr84mkVWcf7K/xV5X8Z/wDgoj/wrrxDL4VvNAnudRjUGSKHTXkIz0ySAB9BWVB16s7Q"
        "jzf16jxUsPRpc1SfKu//AA6Y3Xvir+29Lps8+q/suanPAql5zDqCTkADlti8nj/JrhPh94R/Ya+MkV54o+NGk+L9Gu2Plzp4B0K0nlgmyNzXEVy8ZBHPCgVQ"
        "u/8AgqpJPI2lT6VPYzvgb5rcRtGvcgAZB966mDSfAn7U2hf8Jp4SuY9L8cWkW+x1OzbYNTAwTaXQUYkDjIEmCykjORXvZbia2V4qNWvS5Y9d2reau/v6Hymb"
        "4bB5zg3RoVueS1V7XT8nZfc9+51Pgv8A4JX/APBN/wCPVpCPg9/wU60HR9TnAEejfFP4ey6TIr8DYZo2ePOTgHPNbuqf8G3f7cGi2h1v4IfEfwL4tsxzFceE"
        "vHpj3jqCFLDFfNnje5sNSgTVfhvqd/ocdpIy69o/i25tVuIboEK8Tywp5LQoR8iyBJD0AFZHhH4l/GH4f+JYtc8D+M59EubiMCyX4eeI59PlmcBAhSGSUI4L"
        "Y3sMgdMV+sUFhqlNVILR/wBdLH4viY16NV057o9n8Xf8Evf+CtXwpikW4+G/ja6hjzuGnarBqC49huYmvBviV8Kf2k/CUksfxX+FHi23kT77X/haWMg+5RcV"
        "9X/Bf/gsT+3/APDDQ7DSvGvxAPi4ZcPZ+PvBfmMVQKW2XtowdwozlipOQetfQPgH/gu98MvFMFrafGv9n27t2u5Y4VvPA/ilLsu77cf6Lc+XKAd3HWu9U4Tj"
        "8bX4/qefzKMvhT9P+GPx41TSWumVF8Eam0+4798M20j02hMj863/AAZ8J/j3rbK/w++C2uSlvuzWuhv/AOhy8D61+2ekft+/8EzvHPiGbwnqXxobwrrEL7J7"
        "Dxxos+nlJOPkMxUxE8jo1eseHPhb8FfiNpSeIPBGtaFr9jKoaO90rUo7qMg98oxqKWW0Jyv7X7kkaTxVSMbcn3s/D/wz+xR+3D42ZI9a0kaRA3U674gCbR/1"
        "yjOfwxXqfgT/AIJR6pebJfiN8cbO2Ykb4tB8PtI3/fyYrzX69t+zz4UjUx2+kwL6bEArI1P9mzSpifK08DPcLXoUcty6LvNOXq/8rHFUxeLatGy9F/nc+DPh"
        "p/wTD/Y28NTw3PjBfEXiaZGBJ1TVRDET/wBc4R09t1faHwpv/hH4A8L2fg7wpo9nYadZQiK1skDPHEg4AAcnFJqv7KskhJt5ZI899tYt1+yx4otj5lnq4OOz"
        "AivYw9DBU/gSiebWqYqS967PTI9R+Hd6vntoejy5/jksIyaK8zh+APxJhTy47iNgOh84D+lFego0V9o4FKp1R+U/i+6Memohf5ti9fpXC3V2+Dg10/i2We6A"
        "UAnCAcfQVyM8NzGSHjPFe/i5XnoepSVjOui8zEuveobfXX8Naha6/ZIRNp9zHdRY9Y3D/rgj8a0vLEw2lcevFV5NDjnY5UkdxivNkqu8WdUXFbn1L8Zv2jfA"
        "HwT8I2nxC1/dcz61CtzoWkWzAS3rMobdn+CJScM5+gBPFfE3x8/al+L/AO0PqjXXjnxCy6cj5tNDsiUtLcdvl/5aN/tNk/StX4y6fq3jmfR72TWFmfStDg0t"
        "La4mC+XHDkKUJ4wQckdc5rgJfBmoxv5cj2yH/auk/oa48/zLNcfUdNPlp9l18339P1O7AU8LRgpby8+noYDySEZbipNCv5LfUFtwBtY8H09q3/8AhALlAPt2"
        "oQoC23EeWOfT0p7eGtH0qQOY3mccq0hwAfXAr4jMMpr42laWlu57FDH06E04m1pMrMAX9OmK3NKuRBOCQetYOk3gjCpNGMkfK2OtaomUkMnavzDH4adCq6c1"
        "Zo+6wOIjUpqcXoz1/wCHPiW2h8vOOMZ5r6H+GXjCzVI3zj1wf1r4p0rxTPpcgIfAz2r1v4cfELUbqELayjcBnbnrXy+LwlRPmifaZZmFN+5I+5rO80XxRpKQ"
        "tIu/HJyK57UvhJo73rXqwQM4ORIYxu+ua8E8PfGDW9HUM1zIoBroI/2idRZ/3k7+4J7+tZ4aticJPnpycX3Taf3qx6ld4TER5akU12aT/M940HRteifbF4ju"
        "MAYx5vQfl0rq7zQtf17TTp2u6rPewvC0ZjuJSwKMMMM9cEdq+Zrf9om+iYkTkZHb+ddJov7T96iqJLtzgcc16n+sGepf73W/8GT/APkjh/s7JpaPD03/ANuR"
        "/wAj0if9nvw3aR7dN8PCEKOBFPJxj0yTWdP8JrrTJCbWKZT1GTn+lZ1j+0/cSqFUsc/5zXRaZ+0D9pIa/ig2n+91PWnRzzOYK0cVU+c5P82c9TJMhn8WFp/+"
        "ARX5Iu+BdW+KPw01JNa8C+Jr3S7yNtyXFlI0TZHrtOGHsQa+hPD3/BT79tLRNKi0y+m8K6w0S4F1qnhx/OYerNHKob64FeGaT8afBLgLeJCTnrmtX/hc3wyV"
        "SA0RPfkda0qZ7nlT48VJ+rMY8O8PLRYWP3Hrmr/8FPP239ThaHTJfB+mO3Say8KF3H082Zh+lc3qH7Y/7cPixSmt/tE67Aj9Y9Kt7azGPYxxZH515tq3x8+G"
        "+mxb4liZjnGW+tcJ4n/a00OwV0sUiHJww/HkVyVM0x9XSVeT+b/Q66OTZNh9Y4aC9Yp/mex3t/8AELxbIZ/Gvj3xBq7yfeOqa5cTA/8AAWfb+lRWvgrSrN2e"
        "20+0ifqWjhRW+pIGa+a9Z/bQ1BmxbSgY9DXOap+114vu2b7Ncld3XB61w1JuWru/U74To0lywtFeS/yPre6trDTgZ7u7jIA6b+tcy3xJ8I2etiz8QyLBbbwH"
        "mhdWKj1x3r5au/jP8Q/EaBI7uUAjrnFc9qtl4r1ec3F/qkgB5I3niuWUpN22N1VgtVqfdVn4k+D+p3rWnh7xiL1JB8jNHtIPof8AGsHxCugWN08kl+JgpJC+"
        "bgfTHrXx7onifV/CBH2LxCUb/fFQan428ZaneGWDxBM24/8APSsHTrN76G/1qio7an1dd+KdB+yGa1dYDyMHGf8A9Vcf4x+IqW8Oyz14Qtjgw7Rn8K8Ljv8A"
        "xhdwAXmvSBMZ4frXJeMvj58KPhkZG8T+I5NQvYxn7BZHzpSfcDhfxNaUcFXrStDV+RzYjNMNQhzTtFebPT774gfECLXRdW2q3F7BztjLkA/lVfWP2uZfBkpt"
        "vFvi7QbGVMDyru5h85R6cgsPxNfIvxW/bw8feOIZNC8A2aeGtOcFTLC2+7lX3kxiP6Lz714o8Ml/M089wrySMWaV2yzE9SSeSa+nwfDdStTvWaXl1/yPjcfx"
        "nRoT5cNHm83ovkt/yP0K8T+KvhF+0XpoX4h+DdF1+wmG0X1mUjuYM9HjuIwGRh2D5U9xXjvi74Y/Eb9jPxFaeOvA+tT614Iv7kLYauU2m3k6/ZbpR/qZgOh+"
        "645U9RXzZ4X1TxT4KvBq3hnxI9jKpyfJuQA31Xofxr7G/Zp/bd+E8fh2DTfjTZx3ccoFp4m8MzaZJc2muWZI3KoQHaSORyGRwGUiu+OS4nCR5Yvmh/K/08zh"
        "/wBYMDmclKpH2dVbSW3z209dujJPjx8Q9I/aPsdD8f8AhD4fWbahbad5Piq602+iju79lI8ppoGXcGTH+sQHdgbq811rx3Pe2cOm32kTXGoRX0B1GC6s4YNQ"
        "uZhG7EyKismxkK7ZUIBZVUjmvVtS/wCCePxR8efAXTf2gf2MvhN8QL3UbrXL2W90vVRbJBaWAlc2y2MMp+0TFU8sGRuuDgHrXm/hvw/8e7OJfDPjf9mX4haj"
        "4ghbyng/4RyTywAwZUCGP5MN83HfkGvu8tw0MFhIUIJxVr6pta6/h2+R+c5vjKuNx061SSm720dttPu8zIsL4Ilhe2k04s59OguLS7YhfOMVwfNmiQAxo7Rv"
        "lo8BjJEwHWp7hVvtHlsNVtxJ8+5Jls8SQHfmTyZSy7UchZMMDtZioGBXqfhz9hz/AIKGfEiEXXhP9ke70OCXlbrxDcwWIGf4tshU+p4A6mt+H/giD+3H4zIl"
        "8efFHwjo0T8vbQXc1yV9sQx7T/31XptVZL93By+Vl+NjyFUpp3nJL8fyufOMHivw14PuG/sGa3spmXa9xJc/aLhgcZGW+Rc9SAD+NfT/APwSF0z4n6R+09F+"
        "0N8NPglrHinRdE0i9tdRt9Iv4dNjup7iLyl+edo4pyudxXGQcH0rr/hp/wAEE73QJFfxd+0IZXLhnGneF1yPYNK+f0r6/wD2Xv8Agnn4R+Beu6drWm/Erxnq"
        "1zpwItLO71UQ2aFhg/6NCNpB9OhPJzXVhcvxUpKdaPKl0VjKrjaMbxpvm+//AID/ABPVx+1/4306Iza3+w58WYWA6WSadeKenRo7k5rgfiB/wVbvvA9xDp1p"
        "+xz4rtrm6B+yt4x1my06OTGOQsbyyN17LXv+t+BNW8O6KNa17w7MLNiBuFskZlOBhELADJ6fNgc9a/Oz4iX3xC03xlq3jf4mfAjxL4futQvZZZHt/CrvbRxl"
        "/wB3Gs8CspVU2jg4PJ7172CwtDEV+WrUtFf1Y4K9edOneEdT1qf/AIKL/tZ+NboSQ33hvwjavylloPht72fbxy010VH47AKz9W/bX+Mdppz30/7Q2t3lwPu2"
        "9tplgEU997eVtX/vo188a78dPA32dtPbxXYWqMczQXG6FpDx/rN3zsP9nFcNqHxN0vxnrCaVoniq1t4VIDXjxGaR+nEUKghR7nmvZqwyrDrlpxi397POi8dV"
        "96baR9EP+37+2JeOZdH+JN68HRWXw7bTf+PiMA0V4rbWuuW1uiWesfEO6jKgiazsmijb6LgfniioUKTV+RfcilO2jmzytNDF3p0V2Y8h0B6fhVabwdDKu54R"
        "9cVP4F+Ivh3xH8PINYhdI5LNVi1O2B5t5OgJ/wBhuqt07dRWPr/xUtQGg00Fv9odBX11aWFjTU73TV0TRqTqNpbrfyINX8NWGlxma4ZEUDPNcH4s8b6bp4a0"
        "09gxHBIrO+IfjbxBq8pt4ZWwfQ9K5vSPCGu6zcDMbMWPUivmMZj3Op7KjB+p6lKilHmnIS7vNS1ucrCXO7sBWzofw9uoYv7U1FPlT5gCK7Pwf8MV0mJbm9jB"
        "fGcEc1J4zk1C1sJkjhXyUjPmc/MMjjilDKpKn7Wsncp4pN8sGea6rLEqpKWBCl5G47k8Vhxi61S83bDjPArW1GzuHZNPjUkqMykf3j2roPCXhlUdXltyT6kV"
        "5H1epia3KtEdiqRpwuRWHgl9W0Rrcr5UoG6CXH3H7fgehrm7e51KCWSx1CDyp4XKSoexH9O+a9S17V7PQtN2RoA23pXnd7DqHiLUXu7G2Ms5GSqj74Hb614v"
        "FnD1HE04zoK9VdO6/wA+x6eSZpPDzcZv3H+BAzOV3Hj0OK3PBPjC+0LVIyJDgH1rljqSPlTuUg4KkYIPcVetJop3Qq+1h3r8fq0XZxaP0LD12mpRZ7vpvxMs"
        "57cLfQAZ9q0l1rRb6ISwz4buM15Do/iN0VbS+UMuMB81t2+t2kJzE5H4149TCWloj6Klj3KOrPQJdQtoiSrZGMiox4ttbXr1+tcJdeLmUFRJ24rHvfFMkhIL"
        "8Uo4OT6Dnj4R6nqx+KbWvyRS4xSN8YtRzuF034GvHW8QOxOHOT+lWbW9lnKhpgPxqngLGf8AacnomeoyfGDV1cypevn2NV7j4v64wJW8l5PY1xdpaLKcyTjH"
        "pmrMv9mWMe55AxFJYSF9UKWNrPW50U3xJ8Q3af8AH1J1zyarya1rN85aWZsHrzXJP4te/vho3hjSbrUrwnC2mm2j3Eh/4DGCRUM0nj9tXOi6vpx0WY9YtYVo"
        "ZB9Exk13YfJ8RiP4UDz8RntDDu1Wpr2vr9x2ba1bWUe+6uBkdcms+5+M/hrQZB5waRs/KkS7mJ9AB1NJp3wqsb1BNrevXN9IefLjPlR/kOT+ddx8LPgLpFzr"
        "cN4+lxRRo4I2pz+fWvewvBtetb2rt6Hg4njKnTb9ir+bPafgr+xN/wAFFfjd4atvFfw8/ZgbTdJvYhJa6r4t1u3sUkQjIcRljJjHP3a9o8D/APBEr9sjxBbv"
        "e/F34kfD2KSQ/Jaw3epTpAPQLAsYc+5eud+G/jj4j/B2aK++FXjzWdCmRRzp96wRv95GyjD2KmvoP4bf8FSf2gfDrx2nxK8LaN4rt1wGuEiNhdEeu6MNGx/4"
        "AK+wwnB2VYFqcafNL+9r+D0PmcXxfmuMi4yqcsf7un/BPIfFP/Bu/qHiS9j1DXf2n72xZP8Alh4Y8MeRF+c9zIzfU1p+Gf8AggN4O0Qqt7+1N8RXx18iKzXP"
        "/fStX2f8O/8AgoZ+zZ8QkS18TahqPhK9fGY9btN0GfaeLcuPdgtes2Unh3xTpq6z4U16w1S0cZS6026SdMfVCcfjXVPJssb/AHlBfd/SOCObZitadeX3nwJF"
        "/wAENf2epLYweKPjD8U9VDD5kbxLb2yn8IrfP61jzf8ABA39h+0dpYdB8RTljljfeI5JC312qua/QS8tY48qSOD1rOu0iAwoya6aGV5dR0p0or5I48TmOYYh"
        "/vasn6tnwL/w41/Y00/Ih+GSSAdPNv5mz+bVb0z/AIIy/se6bKrH4L6ZKAf+W0krD9Xr7euo1IOFGfpVKWLHzBTXowwmGj/y7j9yPMqYis/tv72fOfgf/gl5"
        "+yhoM8Y0P9nTwvLIozl9FSYj3/eBq9t8A/sc/Czwo0c+m/CLw9YFMbfsmg28RH4pGMfnXT2N5d2Mnm2tzLEe7RSlc/lXRaX8TPE9gFRr9J1HRLuAP+vBrR0U"
        "vhijD2km/ekyzb+BIbe0W1tdKQKoAVEixj9KYvw11idyzQ3Cr6Fmrd0/4xOED3vh+ByPvNZXO1h77WH9a3tK+I3hfWlCtqiwuf8AlleqVP5nINRarHoJuDe5"
        "xEXwlvLk+Rb2CmQnGFXk1saZ+zFDfOG1/XY7cHloraLzX/oAau+L/ixpegx/Y9GUXtwf4I3xEnuxHX6CuJ1L4ieNdeO2/wBYeOHtb237uMfgOv4mtI0MTNXW"
        "hPtKS31OmvPhh8HvCrtGdDvb+4Q4H9oXqIhPqVjyat2Wr6bp6hdA023sVAAxZ2qow6fxnLfnXn5uLlhlZWB9QansvEOp2JHSZR2bg/nWiw9S1m7lKrDorHaa"
        "pqT3qt9rzLuXawnw+5fQ5GDXkXir9lj9n7xFdy6hJ8NYbC5nYmS60C+utNkJPU/6NIq5/wCA139p400qYBbxXt2/iHl7h+Yq42qaNcp+5likz3yB+mM0Royi"
        "+xTqxfU+c/E//BP/AOFOtTCW18d+M7cdo9Q1C21RPyvIGb/x6smw/YP0DwoGk8PfESaIkfei8L2MLn6tGor6Q1K5sYULPLDGPVpAKyba98IzxXHiDxb4pj0z"
        "w5pp3avqxYcADPkQ/wDPSdhwFGcZ3HAHPZRoVq0vdu/lf5d7voupwY3McFgaDnXkorzaRy3wQ/4JoXPxH8GN4r8U/G+TS1mvpE01NQuUhee3QKvmhf7pkEqg"
        "99tFfGX7a37eXiX4vfHa81rwlc3OkaDp1nFpvh/SrW4Kra2cO4IpwcFiWZmPdmNFfa0uDc1q04zqY1U21dx5E+XyvfVrq+5+X1uP6brS9hgueF9JOTXMu9ra"
        "X6Ltufkp4Y8Sa34T1mHW/D+oNbXKOqbgoZXRmAZHVgVdSDyrAg+le8ftTeBvCngPxJpCeEdGjsU1DSobm6jiZijSMoLEKxIQZ7KAB2FFFeTkrcsur31s428r"
        "3vbtc+zzec6fEeBUHbmjV5rdbKFr97Xdr7XdjzTT9Nsbi7DTWysSepr0TwjomkxRLJHYRhvUCiivXyyEXq0evipSUdze+yW24DyV69xXnfjxiZLlCBg3wUjA"
        "6AZAoor1cwSWGZlhG3PU5jQLG0mlaSS3UsXJyRXW6faW0cW5IQCOhoorwsBCLWx6FWUr7nD+OWaW8dHOQDwK0/h/Y2iRiZYAGz96iisIxj9eeh1NtYU474wa"
        "dZWXxBnFpbrGJbWKaQL0LsDlvxwKy7SNAAQO/rRRX4XxXCMOIcSoqy52foeRSlLLqTbv7qNNGby+p4FSrcTgcSn86KK+ZsrntTbUhk9zOEyJD0qus0juAzZo"
        "ooaRKb5iwsaLGCByevNQT3VxEP3cpFFFJJMqTaiZuo+INZs4N1tqDqfwP86+uf8Agl/+z58IP2hdfdvjL4Q/t0RZKR3F/cRpn3SORVP4iiivUyqnTni0pRT+"
        "Rx4+c1hnZn6KaX8H/hd8ObGXwx4A8B6ZoljHwLfSrVbcMP8AaKYLfUk14J+0h8JPhv4ks7iy13whaXSbGYGVSWU88hs7gfoaKK/SaSTo26WPz2ukqt+p+fdj"
        "qWoaJ43vtE0y9ljtbe6ZIYmcvtAJ4y2Sa+nvgw7T2UDynJKjJxRRWGA+OSFi9l6HsNnDG0ILICcCpJIYwuQtFFe2tjhKk8joTtcj8aNH8U+J/Bt0dc8I+I7/"
        "AEu7TkXGnXjwsT77CM/jRRWq2KSV0fb/AOwd8W/iJ8YPBd1L8SvE0mrSW4xFLPDGr/iyKC34k17BfKI5G2DGM4oory6uldpG6ScDPuGYg5NQIS2M/wAqKK0i"
        "3YxshXAGMCoizA9aKKuLZnJIsWxIKkdTWto9vBcXkPnRhstzmiinJvlIhGLlsU9QRUaQKuMM386oxyPvxntRRXRBvlM3GPYkjlkPVu9LI7ZPNFFU2xpKxDIS"
        "8RZjzjqOK83+Imv6zputGzsdRkij2Z2qf69aKK6sLrUszjxSSp3RzltrusXrlbrUpXG0nDPXy78Xfix8RfE3iO90jW/Fl1NaWM7w2doCqRQp6KigAZ7nGT3o"
        "or9Y4ZpUo0HJRV+9j+dOMa1avn8qdSTlFJWTd0tezPnvxLLLLq8ryOSSepNFFFdNX+Kz1KGlGPoj/9k="
    ),
}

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
/* Accessibilité : contraste renforcé sur le thème bleu nuit */
:root{color-scheme:dark;--text-main:#f4f8ff;--text-soft:#d8e6ff;--text-muted:#b9cbea}
.stApp,[data-testid="stAppViewContainer"]{color:var(--text-main)}
.stApp p,.stApp li,.stApp label,.stApp [data-testid="stMarkdownContainer"] p{color:var(--text-soft)}
.stApp small,.stApp [data-testid="stCaptionContainer"]{color:var(--text-muted)!important}
.stApp [data-testid="stWidgetLabel"] p,.stApp [data-testid="stWidgetLabel"] label{color:#f0f6ff!important;font-weight:650}
.stApp input,.stApp textarea,.stApp [data-baseweb="select"] *{color:#f7faff!important}
.stApp input::placeholder,.stApp textarea::placeholder{color:#b7c9e5!important;opacity:1}
.stApp [data-testid="stDataFrame"],.stApp [data-testid="stTable"]{border:1px solid #315f98;border-radius:12px;overflow:hidden}
.stApp a{color:#76caff!important;text-decoration:underline;text-underline-offset:2px}
.stApp button:focus-visible,.stApp input:focus-visible,.stApp textarea:focus-visible{outline:3px solid #64d9ff!important;outline-offset:2px!important}
.stApp [data-testid="stAlert"]{border:1px solid #4776ad}
.stApp [data-testid="stAlert"] p{color:#f1f6ff!important}
.stApp [data-testid="stExpander"] summary p{color:#f4f8ff!important;font-weight:700}
.stApp [data-testid="stFileUploader"] small{color:#d5e5fb!important}
@media(max-width:680px){.block-container{padding-left:1rem!important;padding-right:1rem!important}.kpi-value{font-size:23px}.cam-legend{font-size:11px;gap:8px}}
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
.top-avatar{width:43px;height:43px;object-fit:cover;object-position:center 30%;border-radius:50%;border:2px solid #25baff;box-shadow:0 0 13px #078bff88;display:block}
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


/* ===== Correctif global de contraste Streamlit — toutes les pages ===== */
.stApp [data-testid="stTextInput"] input,.stApp [data-testid="stNumberInput"] input,.stApp [data-testid="stTextArea"] textarea,.stApp [data-testid="stDateInput"] input,.stApp [data-testid="stTimeInput"] input{background:#071a38!important;color:#f4f8ff!important;-webkit-text-fill-color:#f4f8ff!important;border:1px solid #4779b8!important;border-radius:10px!important;caret-color:#5ee7ff!important}
.stApp [data-testid="stTextArea"] textarea:focus,.stApp [data-testid="stTextInput"] input:focus,.stApp [data-testid="stNumberInput"] input:focus{border-color:#4ccfff!important;box-shadow:0 0 0 2px rgba(76,207,255,.18)!important}
.stApp [data-testid="stTextArea"] textarea::placeholder,.stApp input::placeholder{color:#b8cbe5!important;-webkit-text-fill-color:#b8cbe5!important;opacity:1!important}
.stApp [data-testid="stSelectbox"] [data-baseweb="select"]>div,.stApp [data-testid="stMultiSelect"] [data-baseweb="select"]>div,.stApp [data-baseweb="select"]>div{background:#071a38!important;border-color:#4779b8!important;color:#f4f8ff!important}
.stApp [data-baseweb="select"] input,.stApp [data-baseweb="select"] [role="combobox"],.stApp [data-baseweb="select"] [class*="singleValue"],.stApp [data-baseweb="select"] [class*="placeholder"],.stApp [data-baseweb="select"] [class*="valueContainer"]{color:#f4f8ff!important;-webkit-text-fill-color:#f4f8ff!important}
.stApp [data-baseweb="popover"],.stApp [data-baseweb="menu"],.stApp [role="listbox"],.stApp [role="option"]{background:#0b2148!important;color:#f4f8ff!important}
.stApp [role="option"]:hover,.stApp [aria-selected="true"]{background:#17477e!important;color:#fff!important}
.stApp [data-testid="stAlert"]{background:#10294b!important;border:1px solid #4776ad!important;border-radius:12px!important;color:#f4f8ff!important}
.stApp [data-testid="stAlert"] p,.stApp [data-testid="stAlert"] span,.stApp [data-testid="stAlert"] div{color:#f4f8ff!important}
.stApp [data-testid="stAlert"]:has(svg[aria-label*="warning"]){background:#3b2b12!important;border-color:#d69a35!important}
.stApp [data-testid="stAlert"]:has(svg[aria-label*="error"]){background:#421b2a!important;border-color:#c84c68!important}
.stApp [data-testid="stAlert"]:has(svg[aria-label*="success"]){background:#103b32!important;border-color:#28b88c!important}
.stApp button:disabled,.stApp [data-testid="stDownloadButton"] button:disabled{background:#172b49!important;color:#9eb3d0!important;-webkit-text-fill-color:#9eb3d0!important;border:1px solid #38577e!important;opacity:1!important;cursor:not-allowed!important;box-shadow:none!important}
.stApp [data-testid="stDownloadButton"] button:not(:disabled){color:#fff!important;-webkit-text-fill-color:#fff!important;background:linear-gradient(100deg,#6535ff,#087dff)!important;border:1px solid #4c9eff!important}
.stApp [data-testid="stCaptionContainer"] p,.stApp [data-testid="stCaptionContainer"]{color:#c0d3ee!important}
.stApp [data-testid="stVerticalBlockBorderWrapper"],.stApp [data-testid="stForm"],.stApp [data-testid="stExpander"]{border-color:#315f98!important}
.stApp [data-testid="stImage"] img{border-radius:10px}



/* ===== THEME GLOBAL RENFORCE : champs lisibles sur toutes les pages ===== */
.stApp [data-testid="stTextInput"] input,
.stApp [data-testid="stNumberInput"] input,
.stApp [data-testid="stTextArea"] textarea,
.stApp [data-testid="stDateInput"] input,
.stApp [data-testid="stTimeInput"] input,
.stApp [data-testid="stDateInput"] [data-baseweb="input"] input,
.stApp [data-baseweb="input"] input,
.stApp [data-baseweb="textarea"] textarea {
  background:#071a38!important;
  background-color:#071a38!important;
  color:#f7fbff!important;
  -webkit-text-fill-color:#f7fbff!important;
  border:1px solid #4779b8!important;
  border-radius:10px!important;
  caret-color:#5ee7ff!important;
  opacity:1!important;
}
.stApp [data-testid="stTextInput"] input:disabled,
.stApp [data-testid="stNumberInput"] input:disabled,
.stApp textarea:disabled,
.stApp input:disabled {
  background:#142b4d!important;
  color:#c5d7ee!important;
  -webkit-text-fill-color:#c5d7ee!important;
  opacity:1!important;
}
.stApp textarea::placeholder,
.stApp input::placeholder {
  color:#b8cbe5!important;
  -webkit-text-fill-color:#b8cbe5!important;
  opacity:1!important;
}
.stApp [data-testid="stSelectbox"] [data-baseweb="select"] > div,
.stApp [data-testid="stMultiSelect"] [data-baseweb="select"] > div,
.stApp [data-baseweb="select"] > div {
  background:#071a38!important;
  background-color:#071a38!important;
  border:1px solid #4779b8!important;
  color:#f7fbff!important;
  opacity:1!important;
}
.stApp [data-baseweb="select"] *,
.stApp [data-baseweb="select"] input,
.stApp [data-baseweb="select"] [role="combobox"] {
  color:#f7fbff!important;
  -webkit-text-fill-color:#f7fbff!important;
}
.stApp [data-baseweb="popover"],
.stApp [data-baseweb="menu"],
.stApp [role="listbox"],
.stApp [role="option"] {
  background:#0b2148!important;
  color:#f7fbff!important;
}
.stApp [role="option"]:hover,
.stApp [role="option"][aria-selected="true"],
.stApp [aria-selected="true"] {
  background:#17477e!important;
  color:#ffffff!important;
  -webkit-text-fill-color:#ffffff!important;
}
/* Radio, checkbox, toggle and slider labels */
.stApp [data-testid="stRadio"] label,
.stApp [data-testid="stCheckbox"] label,
.stApp [data-testid="stToggle"] label,
.stApp [data-testid="stSlider"] label,
.stApp [data-testid="stWidgetLabel"] *,
.stApp [data-testid="stMarkdownContainer"] p {
  color:#eaf2ff!important;
}
/* Alerts including the yellow warning panel seen in the screenshots */
.stApp [data-testid="stAlert"],
.stApp [data-testid="stAlert"] > div {
  background:#10294b!important;
  border:1px solid #4776ad!important;
  border-radius:12px!important;
  color:#f7fbff!important;
}
.stApp [data-testid="stAlert"] p,
.stApp [data-testid="stAlert"] span,
.stApp [data-testid="stAlert"] div {
  color:#f7fbff!important;
  -webkit-text-fill-color:#f7fbff!important;
}
.stApp [data-testid="stAlert"]:has(svg[aria-label*="warning"]),
.stApp [data-testid="stAlert"]:has(svg[data-testid*="Warning"]) {
  background:#3b2b12!important;
  border-color:#d69a35!important;
}
.stApp [data-testid="stAlert"]:has(svg[aria-label*="error"]) {
  background:#421b2a!important;border-color:#c84c68!important;
}
.stApp [data-testid="stAlert"]:has(svg[aria-label*="success"]) {
  background:#103b32!important;border-color:#28b88c!important;
}
/* Form controls and text areas in columns, dialogs, tabs, expanders and forms */
.stApp [data-testid="stForm"],
.stApp [data-testid="stVerticalBlockBorderWrapper"],
.stApp [data-testid="stExpander"] {
  border-color:#315f98!important;
}
.stApp [data-testid="stDownloadButton"] button:disabled,
.stApp button:disabled {
  background:#172b49!important;
  color:#b9cbe3!important;
  -webkit-text-fill-color:#b9cbe3!important;
  border:1px solid #38577e!important;
  opacity:1!important;
  box-shadow:none!important;
}
.stApp [data-testid="stDownloadButton"] button:not(:disabled) {
  color:#ffffff!important;
  -webkit-text-fill-color:#ffffff!important;
  background:linear-gradient(100deg,#6535ff,#087dff)!important;
}
.stApp [data-testid="stCaptionContainer"],
.stApp [data-testid="stCaptionContainer"] p {
  color:#c6d8f0!important;
}
.stApp input:focus,
.stApp textarea:focus,
.stApp [data-baseweb="select"]:focus-within {
  border-color:#4ccfff!important;
  box-shadow:0 0 0 2px rgba(76,207,255,.2)!important;
}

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

def pil_to_b64(img, fmt="JPEG"):
    buf = io.BytesIO()
    img.convert("RGB").save(buf, format=fmt, quality=92)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def display_pil_image(img, caption=None):
    """Affiche une image PIL en Base64, sans URL média Streamlit."""
    if img is None:
        st.warning("Image indisponible.")
        return
    buffer = io.BytesIO()
    image = img if isinstance(img, Image.Image) else Image.fromarray(np.asarray(img))
    image.save(buffer, format="PNG", optimize=True)
    encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
    st.markdown(
        f"<img src='data:image/png;base64,{encoded}' "
        "style='display:block;width:100%;height:auto;object-fit:contain;"
        "border-radius:10px;background:#020916;margin:0 auto;' "
        "alt='Image de radiologie'>",
        unsafe_allow_html=True
    )
    if caption:
        st.caption(caption)

def img_to_data_uri(path: Path) -> str:
    """Convertit une image locale en data-URI pour l'intégrer dans le HTML d'une carte."""
    if not path.exists():
        return ""
    suffix = path.suffix.lower()
    mime = "image/png" if suffix == ".png" else "image/webp" if suffix == ".webp" else "image/jpeg"
    return f"data:{mime};base64," + base64.b64encode(path.read_bytes()).decode("ascii")

def role_photo_uri(path: Path, key: str) -> str:
    """Photo d'un espace professionnel : fichier assets/ en priorité,
    sinon photo intégrée au code (EMBEDDED_PHOTOS), pour qu'elle soit toujours visible."""
    uri = img_to_data_uri(path)
    if uri:
        return uri
    encoded = EMBEDDED_PHOTOS.get(key, "")
    return f"data:image/jpeg;base64,{encoded}" if encoded else ""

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
        f"<img src='data:image/jpeg;base64,{o}' alt='Radiographie originale'>"
        "<div class='cam-expand'>⤢</div>"
        "</div>"
        "<div class='cam-card'>"
        "<div class='cam-pill heat'>Localisation (Grad-CAM)</div>"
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
            "(contour blanc = zone la plus activée). Ce n'est pas une lésion confirmée. "
            "Latéralité D/G : se référer aux marqueurs originaux vérifiés ; aucune lettre n'est ajoutée par l'application.</div></div>"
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


@st.cache_resource(show_spinner="Préparation du modèle Grad-CAM multi-échelle...")
def get_pulmovision_grad_model(model_path: str):
    """Construit une seule fois le modèle intermédiaire LayerCAM de VGG16."""
    return V.build_gradcam_model(load_model(model_path))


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
        resized = pil_image.convert("RGB").resize((width, height))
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
    mask = (probabilities >= float(threshold)).astype(np.uint8)

    try:
        import cv2
        mask = cv2.morphologyEx(
            mask, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8)
        )
    except ImportError:
        pass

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
        "coverage": coverage,
        "activation_interpretation": activation,
        "foreground_channel": foreground_channel if pred.ndim == 3 and pred.shape[-1] == 2 else None,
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
    pil_image, target_class="PNEUMONIA", style="precis",
    unet_preprocess_mode="zero_one"
):
    """LayerCAM multi-échelle VGG16, sans décalage circulaire ni masque inventé."""
    import tensorflow as tf

    model_path = find_model()
    if model_path is None:
        raise FileNotFoundError("Modèle VGG16 introuvable.")

    grad_model = load_multi_grad_model(str(model_path))
    input_array, original = prepare_vgg_input(pil_image)
    x = tf.convert_to_tensor(input_array)
    eps = tf.keras.backend.epsilon()

    # Une seule passe conserve exactement le repère spatial de l'image.
    with tf.GradientTape() as tape:
        c3, c4, c5, out = grad_model(x, training=False)
        n_outputs = int(out.shape[-1])
        if n_outputs == 1:
            p_pneumonia = tf.clip_by_value(out[:, 0], eps, 1.0 - eps)
            score = (tf.math.log(p_pneumonia) if target_class == "PNEUMONIA"
                     else tf.math.log(1.0 - p_pneumonia))
        elif n_outputs == 2:
            class_index = 1 if target_class == "PNEUMONIA" else 0
            p_class = tf.clip_by_value(out[:, class_index], eps, 1.0)
            p_pneumonia = out[:, 1]
            score = tf.math.log(p_class)
        else:
            raise ValueError("Le modèle doit avoir une sortie sigmoid ou softmax à 2 classes.")

    acts = [c3, c4, c5]
    grads = tape.gradient(score, acts)
    if any(g is None for g in grads):
        raise ValueError("Gradients indisponibles pour une couche convolutionnelle.")

    cam = np.zeros((224, 224), dtype=np.float32)
    for act, grad, weight in zip(acts, grads, [0.25, 0.35, 0.40]):
        local = tf.nn.relu(tf.reduce_sum(tf.nn.relu(grad) * act, axis=-1))[0].numpy()
        cam += weight * _resize_float(_norm01(local), 224)

    heat = _norm01(cam)
    heat_img = Image.fromarray(np.uint8(np.clip(heat, 0, 1) * 255))
    heat = np.asarray(
        heat_img.filter(ImageFilter.GaussianBlur(radius=2.2 if style == "precis" else 3.5)),
        dtype=np.float32
    ) / 255.0

    # Restreindre la carte au masque U-Net seulement si le modèle produit
    # réellement un masque exploitable. Aucun masque elliptique de substitution.
    segmentation_status = "Grad-CAM non restreint : U-Net indisponible"
    lung_mask = None
    lung_path = find_lung_model()
    if lung_path is not None:
        try:
            lung_model = load_lung_unet(str(lung_path))
            # Prédire le masque dans les coordonnées de l'image source, puis
            # appliquer exactement le même ImageOps.fit que le prétraitement VGG16.
            source_mask = predict_lung_mask(
                pil_image, lung_model,
                output_size=(pil_image.width, pil_image.height),
                threshold=0.5, preprocess_mode=unet_preprocess_mode
            )
            mask_pil = Image.fromarray((source_mask > 0.5).astype(np.uint8) * 255, mode="L")
            mask_vgg = ImageOps.fit(
                mask_pil, (224, 224), method=Image.Resampling.NEAREST
            )
            lung_mask = (np.asarray(mask_vgg, dtype=np.uint8) > 0).astype(np.float32)
            if float(np.mean(lung_mask)) < 0.01:
                raise ValueError("Masque U-Net vide.")
            segmentation_status = "Grad-CAM limité au masque U-Net prédit, recalé au cadrage VGG16"
        except Exception as exc:
            lung_mask = None
            segmentation_status = f"Grad-CAM non restreint : U-Net non exploitable ({str(exc)[:120]})"

    inside = lung_mask > 0.5 if lung_mask is not None else np.ones_like(heat, dtype=bool)
    if lung_mask is not None:
        heat *= inside.astype(np.float32)
    vals = heat[inside]
    if vals.size == 0 or float(vals.max()) <= 1e-8:
        raise ValueError("Carte d'activation vide pour cette image.")

    low, high = float(np.percentile(vals, 45)), float(np.percentile(vals, 99.5))
    heat = np.clip((heat - low) / max(high - low, 1e-6), 0, 1) ** 1.15

    palette = np.array([
        [0, 40, 180], [0, 100, 255], [0, 205, 255],
        [30, 225, 135], [255, 235, 0], [255, 125, 0], [205, 0, 20]
    ], dtype=np.float32)
    scaled = heat * (len(palette) - 1)
    i0 = np.floor(scaled).astype(np.int32)
    i1 = np.minimum(i0 + 1, len(palette) - 1)
    frac = (scaled - i0)[..., None]
    color_map = palette[i0] * (1 - frac) + palette[i1] * frac

    alpha = (np.clip((heat - 0.12) / 0.55, 0, 1) ** 1.15 * 0.72)[..., None]
    base = np.asarray(original.convert("RGB"), dtype=np.float32)
    overlay = base * (1 - alpha) + color_map * alpha

    hot = (heat >= 0.62) & inside
    hot_img = Image.fromarray(hot.astype(np.uint8) * 255)
    edge = (
        np.asarray(hot_img.filter(ImageFilter.MaxFilter(5)), dtype=np.int16)
        - np.asarray(hot_img.filter(ImageFilter.MinFilter(3)), dtype=np.int16)
    ) > 0
    if style == "precis":
        overlay[edge] = 0.12 * overlay[edge] + 0.88 * np.array([255, 255, 255], dtype=np.float32)

    probability = float(p_pneumonia.numpy().reshape(-1)[0])
    info = None
    if hot.any():
        yy, xx = np.nonzero(hot)
        weights = heat[yy, xx]
        cy = float(np.average(yy, weights=weights))
        rows = np.where(inside.any(axis=1))[0]
        rel_y = ((cy - rows.min()) / max(float(rows.max() - rows.min()), 1.0)) if rows.size else 0.5
        level = "tiers supérieur" if rel_y < 1/3 else "tiers moyen" if rel_y < 2/3 else "tiers inférieur"
        info = {
            "zone": f"Activations principales : {level}",
            "area": 100.0 * float(hot.sum()) / max(float(inside.sum()), 1.0),
            "cx": float(np.average(xx, weights=weights)), "cy": cy
        }
    st.session_state["cam_info"] = info
    return original, Image.fromarray(np.clip(overlay, 0, 255).astype(np.uint8)), probability, segmentation_status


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
        ["Confiance du modèle", f"{(exam_row['probability'] or 0)*100:.1f}%"],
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
            "Confiance du modèle (non calibrée)": f"{(r['probability'] or 0)*100:.1f}%",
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
    # La photo fournie est intégrée au code : aucun fichier assets supplémentaire requis.
    try:
        if PROFILE_PATH.exists():
            avatar_bytes = PROFILE_PATH.read_bytes()
            avatar_b64 = base64.b64encode(avatar_bytes).decode("ascii")
            avatar_ext = PROFILE_PATH.suffix.lower().replace(".", "")
            avatar_mime = "image/png" if avatar_ext == "png" else "image/webp" if avatar_ext == "webp" else "image/jpeg"
        else:
            avatar_b64 = PROFILE_EMBEDDED_B64
            avatar_mime = "image/jpeg"
        avatar_html = f"<img src='data:{avatar_mime};base64,{avatar_b64}' class='top-avatar' alt='Photo de profil'>"
    except Exception:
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
        with st.container(border=True):
            st.subheader("Parcours d’analyse")
        for n, title, sub in [("1","Importation","Image thoracique"),("2","Prétraitement","224 × 224"),("3","Prédiction","VGG16"),("4","Explication","Grad-CAM"),("5","Validation","Médecin")]:
            st.markdown(f"<div style='padding:8px 2px;border-bottom:1px solid #173b6c'><span style='color:#42e5a7;font-weight:900'>{n}</span> &nbsp;<b style='color:#f4f8ff;font-size:11px'>{title}</b><br><span style='color:#9dbde8;font-size:10px;margin-left:22px'>{sub}</span></div>", unsafe_allow_html=True)
        if st.button("▶ Nouvelle analyse", type="primary", use_container_width=True):
            st.session_state["quick_page"] = "Analyse patient"
            st.rerun()

    with center:
        with st.container(border=True):
            st.subheader("🩻 Radiographie originale & localisation Grad-CAM")
        if latest:
            im = image_from_blob(latest["image_blob"])
            if im:
                try:
                    cache_key = f"home_{latest['id']}"
                    report = st.session_state.get(f"pulmovision_result_{cache_key}")
                    if report is None:
                        clf_path = find_model()
                        if clf_path is None:
                            raise FileNotFoundError("Modèle VGG16 introuvable.")
                        lung_path = find_lung_model()
                        unet = load_lung_unet(str(lung_path)) if lung_path else None
                        report = V.analyze(
                            im, load_model(str(clf_path)), unet,
                            get_pulmovision_grad_model(str(clf_path)),
                        )
                        st.session_state[f"pulmovision_result_{cache_key}"] = report
                    st.image(V.figure_hero(report, width_px=1600), use_container_width=True)
                    if report.get("seg_warn"):
                        st.caption(report["seg_warn"])
                except Exception as exc:
                    st.warning(f"Grad-CAM indisponible : {exc}")
                    st.image(im, use_container_width=True)
                st.caption(f"Examen RA-{latest['id']:04d} · Patient {latest['patient_code']} · {latest['created_at'][:16].replace('T',' ')}")
            else:
                st.warning("L’image de cet examen ne peut pas être affichée.")
        else:
            st.markdown("<div style='padding:42px 8px;text-align:center;border:1px dashed #2867a8;border-radius:12px;background:#071a38;color:#b8d4ff'>🩻<br><br><b>Aucune radiographie enregistrée</b><br><span style='font-size:11px'>L’image et sa carte Grad-CAM apparaîtront après la première analyse.</span></div>", unsafe_allow_html=True)
 
    with right:
        with st.container(border=True):
            st.subheader("Résultat de l’analyse IA")
        if latest:
            label = latest["ai_result"] or "Non disponible"
            conf = (latest["probability"] or 0) * 100
            color = "#ff617d" if label == "PNEUMONIA" else "#36e6ad"
            title = "PNEUMONIE DÉTECTÉE" if label == "PNEUMONIA" else label
            badge_class = "result-pneumonia" if label == "PNEUMONIA" else "result-normal"
            st.markdown(f"<div class='{badge_class}'>{'🫁 ' if label == 'PNEUMONIA' else '✓ '}{title}</div>", unsafe_allow_html=True)
            st.markdown(f"<div style='padding:11px 0 4px;color:#dcecff;font-size:11px'>Confiance du modèle (non calibrée) <b style='float:right;color:#43e6ad;font-size:17px'>{conf:.1f}%</b></div><div style='height:8px;background:#18365d;border-radius:10px;overflow:hidden'><div style='width:{conf:.1f}%;height:8px;background:linear-gradient(90deg,#00c98d,#a6ff5d)'></div></div>", unsafe_allow_html=True)
            st.markdown(f"<p style='font-size:11px;margin-top:12px'>Statut : <b>{latest['status']}</b></p>", unsafe_allow_html=True)
            st.caption("Résultat algorithmique à confirmer par un médecin.")
        else:
            st.markdown("<div style='padding:32px 6px;text-align:center;color:#b8d4ff'>En attente d’une radiographie pour afficher le résultat du modèle.</div>", unsafe_allow_html=True)
        if st.button("🩺 Soumettre au médecin", use_container_width=True):
            st.session_state["quick_page"] = "Validation médicale"
            st.rerun()

    # ---------- CARTES DES TROIS ESPACES PROFESSIONNELS (style maquette) ----------
    # Chaque carte = un st.container Streamlit avec son contenu HTML autonome,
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
            with st.container():
                uri = role_photo_uri(card["image"], card["key"])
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
                    st.session_state["last_patient_code"] = patient_code.strip()
                    st.session_state["last_exam_cache_key"] = f"new_{datetime.now().strftime('%Y%m%d%H%M%S%f')}"
                    st.session_state.pop("unet_diagnostics", None)
                    st.session_state.pop("pulmovision_last_result", None)
                    st.session_state.pop("pulmovision_gif_last", None)
                    st.success("Analyse terminée. L’examen attend une validation médicale.")
            except Exception as exc:
                st.error(f"Impossible de traiter cette image : {exc}")


    if "last_exam_result" in st.session_state:
        label, confidence, pil = st.session_state["last_exam_result"]
        st.markdown("---")
        st.markdown("### 02 · Laboratoire de visualisation multimodale PULMOVISION")
        st.caption(
            "Radiographie originale, segmentation pulmonaire U-Net, LayerCAM multi-échelle "
            "recalé dans l’image et quantification des six zones anatomiques."
        )
        cache_key = st.session_state.get("last_exam_cache_key", "last")
        meta = {
            "patient": st.session_state.get("last_patient_code", ""),
            "exam": st.session_state.get("last_exam_id", "") or
                    st.session_state.get("last_exam_cache_key", "Nouvelle analyse"),
            "date": datetime.now().strftime("%d/%m/%Y %H:%M"),
            "vgg_version": "VGG16",
            "unet_version": "U-Net",
        }
        render_clinical_viz(
            pil,
            cache_key=cache_key,
            meta=meta,
            with_downloads=True,
            st_module=st,
            viz_module=V,
            find_model_fn=find_model,
            find_lung_model_fn=find_lung_model,
            load_model_fn=load_model,
            load_lung_unet_fn=load_lung_unet,
            grad_model_fn=get_pulmovision_grad_model,
        )

        st.markdown("### 03 · Résultat algorithmique")
        visual_result = st.session_state.get(f"pulmovision_result_{cache_key}", {})
        scores = visual_result.get("class_scores", {})
        r1, r2, r3 = st.columns(3)
        with r1:
            st.metric("Classe prédite VGG16", "PNEUMONIE" if label == "PNEUMONIA" else "NORMAL")
        with r2:
            st.metric("Score du modèle (non calibré)", f"{confidence:.3f}")
        st.caption("* Score de sortie du modèle pour la classe retenue ; il ne représente pas une probabilité clinique calibrée.")
        with r3:
            qc = visual_result.get("segmentation_qc", {})
            st.metric("Surface segmentée", f"{qc.get('lung_coverage_pct', 0):.1f} %")
        if scores:
            st.markdown("#### Comparaison des classes")
            score_a, score_b = st.columns(2)
            score_a.metric("NORMAL", f"{scores.get('NORMAL', 0) * 100:.1f} %")
            score_b.metric("PNEUMONIA", f"{scores.get('PNEUMONIA', 0) * 100:.1f} %")
        if visual_result:
            qc = visual_result.get("segmentation_qc", {})
            st.markdown("#### Contrôle anatomique")
            q1, q2, q3 = st.columns(3)
            q1.metric("Ratio surface D/G", f"{qc.get('right_left_ratio', 0):.2f}")
            q2.metric("Champ analysé", f"{visual_result.get('seen', 0) * 100:.1f} %")
            q3.metric("Source du masque", visual_result.get("seg_source", "Non disponible"))
            st.info(
                "Dice et IoU ne sont pas calculables sans masque de référence annoté. "
                "Les indicateurs ci-dessus contrôlent la géométrie, pas l'exactitude clinique."
            )

        st.warning(
            "AIDE À LA DÉCISION UNIQUEMENT — la confiance affichée est un score de sortie VGG16, non calibré ; "
            "Grad-CAM/LayerCAM indique les contributions relatives du modèle, pas une lésion confirmée. "
            "La segmentation U-Net doit être contrôlée. Toute conclusion relève du médecin radiologue."
        )




elif page == "Validation médicale":
    if not can_validate():
        st.error("Accès réservé au rôle Radiologue / Médecin.")
        st.stop()

    st.title("🛡️ Validation médicale")
    st.caption(
        "Le radiologue compare la radiographie originale, le masque U-Net "
        "et la carte d’activation VGG16 avant de consigner sa décision."
    )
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
                st.markdown("#### Imagerie de l’examen")
                if im is None:
                    st.error("Radiographie originale indisponible.")
                else:
                    # Originale et masque sont affichés dans le même repère source.
                    try:
                        render_clinical_viz(
                            im,
                            cache_key=f"exam_{r['id']}",
                            meta={
                                "exam": f"RA-{r['id']:04d}",
                                "patient": r["patient_code"],
                                "age": r["patient_age"],
                                "sex": r["patient_sex"],
                                "date": r["created_at"][:16].replace("T", " "),
                            },
                            with_downloads=False,
                            st_module=st,
                            viz_module=V,
                            find_model_fn=find_model,
                            find_lung_model_fn=find_lung_model,
                            load_model_fn=load_model,
                            load_lung_unet_fn=load_lung_unet,
                            grad_model_fn=get_pulmovision_grad_model,
                        )
                    except Exception as viz_error:
                        st.image(im, caption="Radiographie originale — visualisation IA indisponible", use_container_width=True)
                        st.warning(f"Visualisation PULMOVISION indisponible : {viz_error}")
            with col2:
                st.markdown("#### Résultat algorithmique")
                st.write(f"**Classe prédite VGG16 :** {r['ai_result'] or 'Non disponible'}")
                st.write(f"**Confiance du modèle (non calibrée) :** {(r['probability'] or 0)*100:.1f}%")
                cached_visual = st.session_state.get(f"pulmovision_result_exam_{r['id']}", {})
                class_scores = cached_visual.get("class_scores", {})
                if class_scores:
                    st.write(
                        f"**NORMAL :** {class_scores.get('NORMAL', 0)*100:.1f}%  ·  "
                        f"**PNEUMONIA :** {class_scores.get('PNEUMONIA', 0)*100:.1f}%"
                    )
                seg_qc = cached_visual.get("segmentation_qc", {})
                if seg_qc:
                    st.write(
                        f"**Contrôle segmentation :** surface {seg_qc.get('lung_coverage_pct', 0):.1f}% · "
                        f"ratio D/G {seg_qc.get('right_left_ratio', 0):.2f} · "
                        f"champ analysé {cached_visual.get('seen', 0)*100:.1f}%"
                    )
                st.caption(
                    "Le score n’est pas une probabilité clinique calibrée. "
                    "La décision médicale doit reposer sur l’examen radiologique."
                )
                st.markdown("#### Conclusion du médecin")
                corrected = st.selectbox(
                    "Conclusion médicale",
                    ["— Sélectionner —", "NORMAL", "PNEUMONIA", "Indéterminé"],
                    index=0, key=f"corr_{r['id']}"
                )
                observations = st.text_area(
                    "Observations anatomiques",
                    key=f"obs_{r['id']}",
                    placeholder="Décrire les observations radiologiques...",
                    height=100
                )
                comment = st.text_area(
                    "Commentaire du médecin",
                    key=f"comment_{r['id']}",
                    placeholder="Commentaire ou justification...",
                    height=90
                )
                action = st.radio(
                    "Décision", ["À revoir", "Valider", "Rejeter"],
                    horizontal=True, key=f"action_{r['id']}"
                )
                confirmed = st.checkbox(
                    "Je confirme avoir examiné personnellement les images.",
                    key=f"confirm_{r['id']}"
                )
                if st.button(
                    "Enregistrer la décision médicale",
                    key=f"save_{r['id']}", type="primary",
                    use_container_width=True
                ):
                    if corrected == "— Sélectionner —":
                        st.error("Sélectionnez une conclusion médicale.")
                    elif not confirmed:
                        st.error("Confirmez l’examen personnel des images.")
                    else:
                        status = {
                            "Valider": "Validé",
                            "À revoir": "À revoir",
                            "Rejeter": "Rejeté"
                        }[action]
                        parts = []
                        if observations.strip():
                            parts.append("OBSERVATIONS ANATOMIQUES :\n" + observations.strip())
                        if comment.strip():
                            parts.append("COMMENTAIRE DU MÉDECIN :\n" + comment.strip())
                        stored_comment = "\n\n".join(parts)
                        with db() as con:
                            con.execute(
                                """UPDATE exams SET status=?,doctor_comment=?,corrected_result=?,
                                   validated_by=?,validated_at=? WHERE id=?""",
                                (
                                    status, stored_comment, corrected, USER["id"],
                                    datetime.now().isoformat(timespec="seconds"), r["id"]
                                )
                            )
                        audit("Validation médicale", f"RA-{r['id']} : {status} / {corrected}")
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


