# """Intégration Streamlit robuste de PULMOVISION AI."""
# from __future__ import annotations

# import io
# import os
# import tempfile
# from PIL import Image


# def image_to_png_bytes(image, optimize=True):
#     """Convertit une image PIL en PNG bytes vérifiables pour st.image."""
#     if image is None:
#         raise ValueError("Aucune image à afficher.")
#     if hasattr(image, "save"):
#         buffer = io.BytesIO()
#         image.save(buffer, format="PNG", optimize=optimize)
#         data = buffer.getvalue()
#     elif isinstance(image, (bytes, bytearray)):
#         data = bytes(image)
#         with Image.open(io.BytesIO(data)) as check:
#             check.verify()
#     else:
#         raise TypeError(f"Type d'image non pris en charge : {type(image).__name__}")
#     if not data:
#         raise ValueError("L'image PNG générée est vide.")
#     return data


# def analyze_clinical_exam(
#     pil_image, *, cache_key, st_module, viz_module, find_model_fn,
#     find_lung_model_fn, load_model_fn, load_lung_unet_fn, grad_model_fn,
# ):
#     """Exécute une analyse une seule fois par examen."""
#     state_key = f"pulmovision_result_{cache_key}"
#     cached = st_module.session_state.get(state_key)
#     if cached is not None:
#         return cached

#     clf_path = find_model_fn()
#     if clf_path is None:
#         raise FileNotFoundError(
#             "Modèle VGG16 introuvable. Vérifiez RadiologyAI_VGG16.keras et artifacts/."
#         )

#     lung_path = find_lung_model_fn()
#     unet_model = load_lung_unet_fn(str(lung_path)) if lung_path else None
#     clf_model = load_model_fn(str(clf_path))
#     grad_model = grad_model_fn(str(clf_path))
#     result = viz_module.analyze(pil_image, clf_model, unet_model, grad_model)
#     st_module.session_state[state_key] = result
#     return result


# def _render_quality_metrics(st, result):
#     qc = result.get("segmentation_qc", {}) or {}
#     st.markdown("#### Contrôle qualité de la segmentation")
#     c1, c2, c3 = st.columns(3)
#     c1.metric("Surface segmentée", f"{qc.get('lung_coverage_pct', 0):.1f} %")
#     c2.metric("Ratio surface D/G", f"{qc.get('right_left_ratio', 0):.2f}")
#     c3.metric("Champ analysé", f"{result.get('seen', 0) * 100:.1f} %")
#     st.info(
#         "Dice et IoU ne sont pas calculés : aucun masque de référence annoté n'est "
#         "fourni pour cet examen. Les indicateurs affichés sont des contrôles géométriques, "
#         "pas une mesure de précision clinique."
#     )


# def _render_class_scores(st, result):
#     scores = result.get("class_scores", {}) or {}
#     st.markdown("#### Scores des deux classes")
#     a, b = st.columns(2)
#     a.metric("NORMAL", f"{scores.get('NORMAL', 0.0) * 100:.1f} %")
#     b.metric("PNEUMONIA", f"{scores.get('PNEUMONIA', 0.0) * 100:.1f} %")
#     st.caption(
#         "Scores du modèle non calibrés cliniquement ; ils ne remplacent pas "
#         "l'interprétation radiologique."
#     )


# def render_clinical_viz(
#     pil_image, *, cache_key, meta=None, with_downloads=True, show_metrics=True,
#     st_module, viz_module, find_model_fn, find_lung_model_fn, load_model_fn,
#     load_lung_unet_fn, grad_model_fn,
# ):
#     st = st_module
#     result = analyze_clinical_exam(
#         pil_image, cache_key=cache_key, st_module=st, viz_module=viz_module,
#         find_model_fn=find_model_fn, find_lung_model_fn=find_lung_model_fn,
#         load_model_fn=load_model_fn, load_lung_unet_fn=load_lung_unet_fn,
#         grad_model_fn=grad_model_fn,
#     )
#     meta = meta or {}
#     report_png = image_to_png_bytes(
#         viz_module.figure_report(result, meta, width_px=2400)
#     )
#     st.image(
#         report_png,
#         caption="PULMOVISION AI — planche multimodale de l'examen",
#         use_container_width=True,
#     )

#     if result.get("seg_warn"):
#         st.warning(result["seg_warn"])
#     if result.get("seen", 1.0) < 0.95:
#         st.warning(
#             f"Seulement {result['seen'] * 100:.0f} % du champ pulmonaire segmenté "
#             "est couvert par le recadrage du classificateur. Interpréter la carte "
#             "d'activation avec prudence."
#         )

#     st.caption("Zone d'activation maximale : " + viz_module.summary_text(result))
#     if show_metrics:
#         _render_class_scores(st, result)
#         _render_quality_metrics(st, result)

#     if not with_downloads:
#         return result

#     col_png, col_gif = st.columns(2)
#     with col_png:
#         hd = image_to_png_bytes(
#             viz_module.figure_report(result, meta, width_px=3200)
#         )
#         st.download_button(
#             "⬇ Télécharger la planche HD (PNG)", data=hd,
#             file_name="PULMOVISION_AI_planche_clinique.png",
#             mime="image/png", use_container_width=True,
#         )
#     with col_gif:
#         gif_key = f"pulmovision_gif_{cache_key}"
#         if st.button(
#             "🎞 Préparer l'animation",
#             key=f"pulmovision_gif_btn_{cache_key}",
#             use_container_width=True,
#         ):
#             with st.spinner("Génération de l'animation..."):
#                 with tempfile.NamedTemporaryFile(suffix=".gif", delete=False) as tmp:
#                     tmp_path = tmp.name
#                 try:
#                     viz_module.save_reveal_gif(result, tmp_path)
#                     with open(tmp_path, "rb") as f:
#                         st.session_state[gif_key] = f.read()
#                 finally:
#                     if os.path.exists(tmp_path):
#                         os.unlink(tmp_path)
#         gif_data = st.session_state.get(gif_key)
#         if gif_data:
#             st.download_button(
#                 "⬇ Télécharger l'animation GIF", data=gif_data,
#                 file_name="PULMOVISION_AI_reveal.gif",
#                 mime="image/gif", use_container_width=True,
#             )
#     return result
"""Intégration Streamlit robuste de PULMOVISION AI."""
from __future__ import annotations

import io
import math
import os
import tempfile
from PIL import Image


def image_to_png_bytes(image, optimize=True):
    """Convertit une image PIL en PNG bytes vérifiables pour st.image."""
    if image is None:
        raise ValueError("Aucune image à afficher.")
    if hasattr(image, "save"):
        buffer = io.BytesIO()
        image.save(buffer, format="PNG", optimize=optimize)
        data = buffer.getvalue()
    elif isinstance(image, (bytes, bytearray)):
        data = bytes(image)
        with Image.open(io.BytesIO(data)) as check:
            check.verify()
    else:
        raise TypeError(f"Type d'image non pris en charge : {type(image).__name__}")
    if not data:
        raise ValueError("L'image PNG générée est vide.")
    return data


def analyze_clinical_exam(
    pil_image, *, cache_key, st_module, viz_module, find_model_fn,
    find_lung_model_fn, load_model_fn, load_lung_unet_fn, grad_model_fn,
):
    """Exécute une analyse une seule fois par examen."""
    state_key = f"pulmovision_result_{cache_key}"
    cached = st_module.session_state.get(state_key)
    if cached is not None:
        return cached

    clf_path = find_model_fn()
    if clf_path is None:
        raise FileNotFoundError(
            "Modèle VGG16 introuvable. Vérifiez RadiologyAI_VGG16.keras et artifacts/."
        )

    lung_path = find_lung_model_fn()
    unet_model = load_lung_unet_fn(str(lung_path)) if lung_path else None
    clf_model = load_model_fn(str(clf_path))
    grad_model = grad_model_fn(str(clf_path))
    result = viz_module.analyze(pil_image, clf_model, unet_model, grad_model)
    st_module.session_state[state_key] = result
    return result


def _safe_number(value, default=0.0):
    """Convertit une valeur en nombre fini pour éviter les erreurs d'affichage."""
    try:
        number = float(value)
        return number if math.isfinite(number) else default
    except (TypeError, ValueError):
        return default


def _render_quality_metrics(st, result):
    qc = result.get("segmentation_qc", {}) or {}
    st.markdown("#### Contrôle géométrique de la segmentation")
    c1, c2, c3 = st.columns(3)
    c1.metric(
        "Surface segmentée",
        f"{_safe_number(qc.get('lung_coverage_pct')):.1f} %",
    )
    c2.metric(
        "Ratio géométrique D/G",
        f"{_safe_number(qc.get('right_left_ratio')):.2f}",
    )
    c3.metric(
        "Champ analysé",
        f"{_safe_number(result.get('seen', 0)) * 100:.1f} %",
    )
    st.info(
        "Dice et IoU ne sont pas calculés : aucun masque de référence annoté "
        "n'est fourni pour cet examen. Ces indicateurs décrivent uniquement "
        "la géométrie de la segmentation ; ils ne mesurent pas sa précision "
        "clinique et ne permettent pas, à eux seuls, de confirmer la latéralité "
        "radiologique du patient."
    )


def _render_class_scores(st, result):
    scores = result.get("class_scores", {}) or {}
    st.markdown("#### Scores de sortie du modèle")
    a, b = st.columns(2)
    a.metric("NORMAL — score modèle", f"{_safe_number(scores.get('NORMAL')):.3f}")
    b.metric(
        "PNEUMONIA — score modèle",
        f"{_safe_number(scores.get('PNEUMONIA')):.3f}",
    )
    st.caption(
        "Valeurs numériques de sortie du classificateur (échelle attendue : "
        "0 à 1). Elles ne sont pas calibrées comme des probabilités cliniques, "
        "ne représentent pas un risque individuel et ne remplacent pas "
        "l'interprétation d'un radiologue."
    )



def _inject_streamlit_contrast_theme(st):
    """Uniformise le contraste des widgets et alertes sur les vues intégrées."""
    st.markdown("""
    <style>
    [data-testid="stTextArea"] textarea,[data-testid="stTextInput"] input,[data-testid="stNumberInput"] input{background:#071a38!important;color:#f4f8ff!important;-webkit-text-fill-color:#f4f8ff!important;border:1px solid #4779b8!important}
    [data-baseweb="select"]>div{background:#071a38!important;color:#f4f8ff!important;border-color:#4779b8!important}
    [data-baseweb="select"] *{color:#f4f8ff!important}
    [data-baseweb="popover"],[data-baseweb="menu"],[role="listbox"],[role="option"]{background:#0b2148!important;color:#f4f8ff!important}
    [data-testid="stAlert"]{background:#10294b!important;border:1px solid #4779b8!important;border-radius:12px!important}
    [data-testid="stAlert"] p,[data-testid="stAlert"] span,[data-testid="stAlert"] div{color:#f4f8ff!important}
    button:disabled{background:#172b49!important;color:#9eb3d0!important;-webkit-text-fill-color:#9eb3d0!important;border:1px solid #38577e!important;opacity:1!important}
    </style>
    """,unsafe_allow_html=True)

def render_clinical_viz(
    pil_image, *, cache_key, meta=None, with_downloads=True, show_metrics=True,
    st_module, viz_module, find_model_fn, find_lung_model_fn, load_model_fn,
    load_lung_unet_fn, grad_model_fn,
):
    st = st_module
    _inject_streamlit_contrast_theme(st)
    result = analyze_clinical_exam(
        pil_image, cache_key=cache_key, st_module=st, viz_module=viz_module,
        find_model_fn=find_model_fn, find_lung_model_fn=find_lung_model_fn,
        load_model_fn=load_model_fn, load_lung_unet_fn=load_lung_unet_fn,
        grad_model_fn=grad_model_fn,
    )
    meta = meta or {}
    report_png = image_to_png_bytes(
        viz_module.figure_report(result, meta, width_px=2400)
    )
    st.image(
        report_png,
        caption="PULMOVISION AI — planche multimodale de l'examen",
        use_container_width=True,
    )

    if result.get("seg_warn"):
        st.warning(result["seg_warn"])
    seen = _safe_number(result.get("seen", 1.0), default=1.0)
    if seen < 0.95:
        st.warning(
            f"Seulement {seen * 100:.0f} % du champ pulmonaire segmenté "
            "est couvert par le recadrage du classificateur. Interpréter la "
            "carte d'activation avec prudence."
        )

    st.caption(
        "Zone d'activation maximale : " + str(viz_module.summary_text(result))
    )
    st.caption(
        "Les six parts sont calculées sur l’activation située à l’intérieur des masques pulmonaires. "
        "Leur somme est normalisée à 100 % ; de légers écarts visuels viennent des arrondis. "
        "Cette répartition ne mesure pas une lésion."
    )
    if meta:
        trace = []
        for label, key in (("Examen", "exam"), ("Date", "date"),
                           ("VGG16", "vgg_version"), ("U-Net", "unet_version")):
            if meta.get(key):
                trace.append(f"**{label} :** {meta[key]}")
        if trace:
            st.markdown(" · ".join(trace))
    if show_metrics:
        _render_class_scores(st, result)
        _render_quality_metrics(st, result)

    if not with_downloads:
        return result

    col_png, col_gif = st.columns(2)
    with col_png:
        hd = image_to_png_bytes(
            viz_module.figure_report(result, meta, width_px=3200)
        )
        st.download_button(
            "⬇ Télécharger la planche HD (PNG)", data=hd,
            file_name="PULMOVISION_AI_planche_clinique.png",
            mime="image/png", use_container_width=True,
        )
    with col_gif:
        gif_key = f"pulmovision_gif_{cache_key}"
        if st.button(
            "🎞 Préparer l'animation",
            key=f"pulmovision_gif_btn_{cache_key}",
            use_container_width=True,
        ):
            with st.spinner("Génération de l'animation..."):
                with tempfile.NamedTemporaryFile(suffix=".gif", delete=False) as tmp:
                    tmp_path = tmp.name
                try:
                    viz_module.save_reveal_gif(result, tmp_path)
                    with open(tmp_path, "rb") as f:
                        st.session_state[gif_key] = f.read()
                finally:
                    if os.path.exists(tmp_path):
                        os.unlink(tmp_path)
        gif_data = st.session_state.get(gif_key)
        if gif_data:
            st.download_button(
                "⬇ Télécharger l'animation GIF", data=gif_data,
                file_name="PULMOVISION_AI_reveal.gif",
                mime="image/gif", use_container_width=True,
            )
    return result
