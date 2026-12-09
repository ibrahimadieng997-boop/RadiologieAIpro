"""Pont Streamlit entre apps.py et pulmovision.py.

Les modèles sont chargés par l'application et injectés ici afin d'éviter
les imports circulaires et de conserver la gestion des chemins existante.
"""
from __future__ import annotations

import io
import os
import tempfile
from PIL import Image


def pil_to_png_bytes(image, *, optimize=False):
    """Convertit une image PIL en PNG autonome pour un affichage Streamlit fiable."""
    if image is None:
        raise ValueError("Image vide : aucune visualisation à afficher.")
    if not isinstance(image, Image.Image):
        raise TypeError(f"Image PIL attendue, reçu : {type(image).__name__}")
    image.load()
    output = io.BytesIO()
    image.convert("RGB").save(output, format="PNG", optimize=optimize)
    return output.getvalue()



def analyze_clinical_exam(
    pil_image,
    *,
    cache_key,
    st_module,
    viz_module,
    find_model_fn,
    find_lung_model_fn,
    load_model_fn,
    load_lung_unet_fn,
    grad_model_fn,
):
    """Retourne le dictionnaire d'analyse; le résultat est conservé en session."""
    state_key = f"pulmovision_result_{cache_key}"
    cached = st_module.session_state.get(state_key)
    if cached is not None:
        return cached

    clf_path = find_model_fn()
    if clf_path is None:
        raise FileNotFoundError(
            "Modèle VGG16 introuvable. Vérifiez RadiologyAI_VGG16.keras et le dossier artifacts/."
        )

    lung_path = find_lung_model_fn()
    unet_model = load_lung_unet_fn(str(lung_path)) if lung_path else None
    clf_model = load_model_fn(str(clf_path))
    grad_model = grad_model_fn(str(clf_path))

    result = viz_module.analyze(
        pil_image,
        clf_model,
        unet_model,
        grad_model,
    )
    st_module.session_state[state_key] = result
    return result


def render_clinical_viz(
    pil_image,
    *,
    cache_key,
    meta=None,
    with_downloads=True,
    st_module,
    viz_module,
    find_model_fn,
    find_lung_model_fn,
    load_model_fn,
    load_lung_unet_fn,
    grad_model_fn,
):
    """Affiche la planche haute résolution et les exports PNG/GIF."""
    st = st_module
    result = analyze_clinical_exam(
        pil_image,
        cache_key=cache_key,
        st_module=st,
        viz_module=viz_module,
        find_model_fn=find_model_fn,
        find_lung_model_fn=find_lung_model_fn,
        load_model_fn=load_model_fn,
        load_lung_unet_fn=load_lung_unet_fn,
        grad_model_fn=grad_model_fn,
    )
    meta = meta or {}
    # Convertir en PNG autonome et afficher explicitement la planche.
    report_image = viz_module.figure_report(result, meta, width_px=2000)
    report_png = pil_to_png_bytes(report_image, optimize=True)
    if not report_png:
        raise ValueError("La planche PULMOVISION a été générée vide.")
    st.image(
        report_png,
        caption="Planche multimodale PULMOVISION — radiographie, U-Net et LayerCAM",
        use_container_width=True,
    )

    if result.get("seg_warn"):
        st.warning(result["seg_warn"])
    if result.get("seen", 1.0) < 0.95:
        st.warning(
            f"Seulement {result['seen'] * 100:.0f} % du champ pulmonaire segmenté "
            "se trouve dans le recadrage carré utilisé par VGG16. La carte d'activation "
            "ne couvre donc pas nécessairement tout le champ pulmonaire."
        )
    st.caption("Zone d'activation maximale : " + viz_module.summary_text(result))
    st.caption(
        f"Classe du module visuel : {result['label']} · confiance indicative : "
        f"{result['conf'] * 100:.1f} % · segmentation : {result['seg_source']}"
    )

    if not with_downloads:
        return result

    col_png, col_gif = st.columns(2)
    with col_png:
        hd_image = viz_module.figure_report(result, meta, width_px=2800)
        hd_png = pil_to_png_bytes(hd_image, optimize=True)
        st.download_button(
            "⬇ Télécharger la planche HD (PNG)",
            data=hd_png,
            file_name="PULMOVISION_AI_planche_clinique.png",
            mime="image/png",
            use_container_width=True,
        )
    with col_gif:
        gif_key = f"pulmovision_gif_{cache_key}"
        if st.button("🎞 Préparer l’animation", key=f"pulmovision_gif_btn_{cache_key}", use_container_width=True):
            with st.spinner("Génération de l’animation de révélation..."):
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
                "⬇ Télécharger l’animation GIF",
                data=gif_data,
                file_name="PULMOVISION_AI_reveal.gif",
                mime="image/gif",
                use_container_width=True,
            )
    return result
