# =============================================================================
# INTÉGRATION DANS app.py  (3 modifications)
# Placer pulmovision_viz.py à côté de app.py, puis :
# =============================================================================

# ---------------------------------------------------------------------------
# ÉTAPE 1 — En haut de app.py, avec les autres imports
# ---------------------------------------------------------------------------
import pulmovision_viz as V


# ---------------------------------------------------------------------------
# ÉTAPE 2 — Dans la section HELPERS (après find_lung_model), ajouter :
# ---------------------------------------------------------------------------
@st.cache_resource(show_spinner="Préparation du Grad-CAM...")
def get_viz_grad_model(model_path: str):
    return V.build_gradcam_model(load_model(model_path))


def clinical_analysis(pil_image, cache_key=None):
    """Analyse U-Net + Grad-CAM, mise en cache par examen (évite de recalculer à chaque rerun)."""
    key = f"viz_{cache_key}" if cache_key is not None else None
    if key and key in st.session_state:
        return st.session_state[key]
    clf_path = find_model()
    if clf_path is None:
        raise FileNotFoundError("Modèle VGG16 introuvable.")
    lung_path = find_lung_model()
    unet = load_lung_unet(str(lung_path)) if lung_path else None
    result = V.analyze(
        pil_image,
        load_model(str(clf_path)),
        unet,
        get_viz_grad_model(str(clf_path)),
    )
    if key:
        st.session_state[key] = result
    return result


def show_clinical_viz(pil_image, cache_key=None, meta=None, with_downloads=True):
    """Affiche la visualisation complète + téléchargements (planche PNG et animation)."""
    r = clinical_analysis(pil_image, cache_key)
    st.image(V.figure_report(r, meta or {}, width_px=2400), use_container_width=True)

    if r["seg_warn"]:
        st.warning(r["seg_warn"])
    if r["seen"] < 0.95:
        st.warning(
            f"Seuls {r['seen']*100:.0f} % du champ pulmonaire sont analysés par le classificateur "
            "(recadrage carré centré). Interpréter la carte avec prudence."
        )
    st.caption("Zone la plus activée : " + V.summary_text(r))

    if with_downloads:
        c1, c2 = st.columns(2)
        with c1:
            buf = io.BytesIO()
            V.figure_report(r, meta or {}, width_px=3200).save(buf, format="PNG")
            st.download_button("⬇ Planche HD (PNG, 3200 px)", buf.getvalue(),
                               file_name="pulmovision_planche.png", mime="image/png",
                               use_container_width=True)
        with c2:
            if st.button("🎞 Générer l'animation (GIF)", use_container_width=True,
                         key=f"gif_btn_{cache_key}"):
                import tempfile, os
                with st.spinner("Création de l'animation..."):
                    with tempfile.NamedTemporaryFile(suffix=".gif", delete=False) as tmp:
                        V.save_reveal_gif(r, tmp.name)
                    st.session_state[f"gif_{cache_key}"] = open(tmp.name, "rb").read()
                    os.unlink(tmp.name)
            if st.session_state.get(f"gif_{cache_key}"):
                st.download_button("⬇ Télécharger le GIF", st.session_state[f"gif_{cache_key}"],
                                   file_name="pulmovision_reveal.gif", mime="image/gif",
                                   use_container_width=True)


# ---------------------------------------------------------------------------
# ÉTAPE 3a — Page « Analyse patient » :
# remplacer TOUT le bloc qui va de
#     st.markdown("### 02 · Laboratoire de visualisation multimodale")
# jusqu'à (et y compris) l'appel st.warning("AIDE À LA DÉCISION UNIQUEMENT ...")
# par :
# ---------------------------------------------------------------------------
#     label, confidence, pil = st.session_state["last_exam_result"]
#     st.markdown("---")
#     st.markdown("### 02 · Visualisation clinique U-Net + Grad-CAM")
#     try:
#         show_clinical_viz(
#             pil, cache_key="last",
#             meta={"patient": st.session_state.get("last_patient_code", ""),
#                   "exam": "Nouvelle analyse"},
#         )
#     except Exception as exc:
#         st.error(f"Visualisation indisponible : {exc}")
#
# ET, dans le bloc `if submit:` juste après create_exam(...), ajouter :
#     st.session_state["last_patient_code"] = patient_code.strip()
#     st.session_state.pop("viz_last", None)      # force un nouveau calcul
#     st.session_state.pop("gif_last", None)


# ---------------------------------------------------------------------------
# ÉTAPE 3b — Page « Validation médicale » :
# dans la colonne col1, remplacer le try/except qui appelle create_lung_gradcam
# + render_gradcam_pair par :
# ---------------------------------------------------------------------------
#     with col1:
#         im = image_from_blob(r["image_blob"])
#         if im:
#             try:
#                 show_clinical_viz(
#                     im, cache_key=r["id"], with_downloads=False,
#                     meta={"exam": f"RA-{r['id']:04d}", "patient": r["patient_code"],
#                           "age": r["patient_age"], "sex": r["patient_sex"]},
#                 )
#             except Exception as cam_error:
#                 st.image(im, caption="Radiographie originale", use_container_width=True)
#                 st.warning(f"Visualisation indisponible : {cam_error}")
#
# Facultatif — page Accueil : remplacer create_lung_gradcam + render_gradcam_pair
# par  st.image(V.figure_hero(clinical_analysis(im, latest['id'])), use_container_width=True)


# ---------------------------------------------------------------------------
# requirements.txt — ajouter :  opencv-python-headless  scikit-image  scipy  matplotlib
# ---------------------------------------------------------------------------
