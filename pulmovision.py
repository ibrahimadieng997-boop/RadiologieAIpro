# """
# PULMOVISION AI — Module de visualisation clinique (U-Net + Grad-CAM)
# =====================================================================

# Objectif : donner au médecin une lecture EXACTE et lisible de la radiographie :
#   1. contours pulmonaires précis issus du U-Net (sub-pixel, poumon droit / gauche séparés) ;
#   2. Grad-CAM (LayerCAM multi-échelle) recalé dans le repère de l'image d'origine
#      et restreint aux poumons segmentés ;
#   3. quantification par zone pulmonaire (3 hauteurs x 2 poumons) ;
#   4. rapport visuel haute résolution + animation de révélation.

# Correction importante par rapport à la version précédente
# ---------------------------------------------------------
# Le classificateur VGG16 reçoit un recadrage CARRÉ CENTRÉ (ImageOps.fit) alors que
# le U-Net reçoit l'image ENTIÈRE. Superposer les deux sans recalage décale la carte
# d'activation par rapport aux poumons dès que l'image n'est pas carrée. Ici, la carte
# Grad-CAM est replacée à sa position réelle dans l'image, et la part du champ
# pulmonaire hors du recadrage est mesurée et signalée.

# Ce module ne dépend pas de Streamlit : il reçoit des modèles déjà chargés.
# """
# from __future__ import annotations

# import io
# from datetime import datetime

# import cv2
# import numpy as np
# from PIL import Image, ImageOps
# from scipy import ndimage as ndi
# from skimage import measure

# import matplotlib
# matplotlib.use("Agg")
# import matplotlib.pyplot as plt
# import matplotlib.patheffects as pe
# from matplotlib.colors import LinearSegmentedColormap

# # ----------------------------------------------------------------------------
# # Identité visuelle
# # ----------------------------------------------------------------------------
# BG = "#04101f"
# PANEL = "#08203a"
# INK = "#eef5ff"
# MUTED = "#8fb0d6"
# CYAN = "#19d3ff"
# VIOLET = "#9b6bff"
# GREEN = "#22e6a4"
# ALERT = "#ff4d6d"
# GOLD = "#ffd24a"

# from matplotlib import font_manager as _fm
# _avail = {f.name for f in _fm.fontManager.ttflist}
# plt.rcParams["font.family"] = [f for f in ("Inter", "DM Sans", "Segoe UI", "Arial", "DejaVu Sans") if f in _avail] or ["sans-serif"]
# plt.rcParams["axes.unicode_minus"] = False

# # Palette thermique : bleu profond -> cyan -> vert -> jaune -> orange -> rouge
# _PALETTE = np.array([
#     [8, 20, 120], [0, 90, 255], [0, 205, 255], [60, 235, 130],
#     [255, 235, 40], [255, 130, 0], [225, 20, 40],
# ], dtype=np.float32) / 255.0
# HEAT_CMAP = LinearSegmentedColormap.from_list("pulmo_heat", _PALETTE, N=256)

# ZONE_NAMES = ["supérieure", "moyenne", "inférieure"]
# LUNG_NAMES = {"D": "Poumon droit", "G": "Poumon gauche"}   # côté du PATIENT
# SHIFTS = [(0, 0), (8, 0), (-8, 0), (0, 8), (0, -8)]        # TTA
# LAYER_WEIGHTS = [0.25, 0.35, 0.40]                          # block3 / block4 / block5


# # ----------------------------------------------------------------------------
# # Modèles
# # ----------------------------------------------------------------------------
# def build_gradcam_model(clf_model):
#     """Modèle renvoyant block3/4/5_conv3 + sortie finale (à mettre en cache côté app)."""
#     import tensorflow as tf
#     from tensorflow.keras import Model, Input

#     try:
#         vgg = clf_model.get_layer("vgg16")
#     except ValueError:
#         nested = [l for l in clf_model.layers if isinstance(l, tf.keras.Model)]
#         if not nested:
#             raise ValueError("Base VGG16 imbriquée introuvable dans le classificateur.")
#         vgg = nested[0]
#     convs = [vgg.get_layer(n).output for n in ("block3_conv3", "block4_conv3", "block5_conv3")]
#     pos = clf_model.layers.index(vgg)
#     head_in = Input(shape=tuple(vgg.output.shape[1:]))
#     x = head_in
#     for layer in clf_model.layers[pos + 1:]:
#         x = layer(x, training=False)
#     head = Model(head_in, x)
#     return Model(vgg.input, convs + [head(vgg.output)], name="pulmovision_layercam")


# # ----------------------------------------------------------------------------
# # Utilitaires image
# # ----------------------------------------------------------------------------
# def _to_display_gray(pil: Image.Image, long_side: int):
#     """Image de travail : niveaux de gris, CLAHE doux (affichage uniquement)."""
#     rgb = pil.convert("RGB")
#     w, h = rgb.size
#     scale = long_side / max(w, h)
#     size = (max(1, round(w * scale)), max(1, round(h * scale)))
#     rgb = rgb.resize(size, Image.Resampling.LANCZOS)
#     gray = cv2.cvtColor(np.asarray(rgb), cv2.COLOR_RGB2GRAY)
#     clahe = cv2.createCLAHE(clipLimit=2.2, tileGridSize=(8, 8))
#     return clahe.apply(gray).astype(np.float32) / 255.0, scale


# def _crop_box_of_fit(w: int, h: int):
#     """Zone réellement vue par le classificateur (ImageOps.fit = carré centré)."""
#     s = min(w, h)
#     x0, y0 = (w - s) // 2, (h - s) // 2
#     return x0, y0, x0 + s, y0 + s


# def _smoothstep(x):
#     x = np.clip(x, 0.0, 1.0)
#     return x * x * (3 - 2 * x)


# # ----------------------------------------------------------------------------
# # Segmentation pulmonaire exacte
# # ----------------------------------------------------------------------------
# def _unet_probability(pil: Image.Image, unet_model):
#     """Reproduit le pipeline d'entraînement : RGB, resize direct, /255."""
#     shp = unet_model.input_shape
#     if isinstance(shp, list):
#         shp = shp[0]
#     h_in, w_in, c_in = int(shp[1] or 256), int(shp[2] or 256), int(shp[3] or 3)
#     if c_in == 1:
#         arr = np.asarray(pil.convert("L").resize((w_in, h_in), Image.Resampling.BILINEAR), np.float32)[..., None]
#     else:
#         arr = np.asarray(pil.convert("RGB").resize((w_in, h_in), Image.Resampling.BILINEAR), np.float32)
#     raw = unet_model.predict((arr / 255.0)[None], verbose=0)
#     if isinstance(raw, dict):
#         raw = next(iter(raw.values()))
#     if isinstance(raw, (list, tuple)):
#         raw = raw[0]
#     p = np.asarray(raw, np.float32)[0]
#     p = p[..., -1] if p.ndim == 3 and p.shape[-1] > 1 else p[..., 0] if p.ndim == 3 else p
#     if not np.isfinite(p).all():
#         raise ValueError("Sortie U-Net invalide (NaN/inf).")
#     if p.min() < 0 or p.max() > 1:
#         p = 1.0 / (1.0 + np.exp(-np.clip(p, -50, 50)))
#     return p


# def _split_lungs(mask: np.ndarray):
#     """Sépare le masque en poumon droit (gauche de l'image) et gauche (droite de l'image)."""
#     lab, n = ndi.label(mask)
#     if n == 0:
#         raise ValueError("Aucun poumon détecté.")
#     areas = ndi.sum(mask, lab, range(1, n + 1))
#     order = np.argsort(areas)[::-1]
#     keep = [order[0]]
#     if len(order) > 1 and areas[order[1]] >= 0.15 * areas[order[0]]:
#         keep.append(order[1])

#     if len(keep) == 2:
#         comps = [(lab == k + 1) for k in keep]
#         comps.sort(key=lambda m: np.nonzero(m)[1].mean())
#         return comps[0], comps[1]

#     # Un seul bloc : les poumons se touchent -> coupe au creux médiastinal
#     m = lab == keep[0] + 1
#     cols = m.sum(0).astype(np.float32)
#     cols = ndi.gaussian_filter1d(cols, max(2, mask.shape[1] * 0.01))
#     w = mask.shape[1]
#     lo, hi = int(w * 0.35), int(w * 0.65)
#     cut = lo + int(np.argmin(cols[lo:hi]))
#     left_img, right_img = m.copy(), m.copy()
#     left_img[:, cut:] = False
#     right_img[:, :cut] = False
#     return left_img, right_img


# def _approx_masks(h: int, w: int):
#     """Masque thoracique géométrique — dernier recours, toujours signalé comme tel."""
#     yy, xx = np.mgrid[0:h, 0:w]
#     x, y = (xx + .5) / w, (yy + .5) / h
#     spread = 0.06 * (y - .5)
#     rx = 0.175 + 0.04 * (y - .5)
#     right = ((x - (0.34 - spread)) / rx) ** 2 + ((y - .53) / .345) ** 2 <= 1
#     left = ((x - (0.66 + spread)) / rx) ** 2 + ((y - .53) / .345) ** 2 <= 1
#     return right, left


# def segment_lungs(pil: Image.Image, unet_model, out_hw, threshold=0.5):
#     """
#     Retourne (masque_D, masque_G, probabilité_pleine_résolution, source, avertissement).
#     Le masque D = poumon DROIT DU PATIENT = côté GAUCHE de l'image (convention radiologique).
#     """
#     h, w = out_hw
#     warn = None
#     if unet_model is not None:
#         try:
#             p256 = _unet_probability(pil, unet_model)
#             prob = cv2.resize(p256, (w, h), interpolation=cv2.INTER_CUBIC).clip(0, 1)
#             prob = cv2.GaussianBlur(prob, (0, 0), max(1.0, w * 0.0035))
#             m = prob >= threshold
#             k = max(3, int(w * 0.006)) | 1
#             m = cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_OPEN,
#                                  cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))).astype(bool)
#             r, l = _split_lungs(m)
#             r, l = ndi.binary_fill_holes(r), ndi.binary_fill_holes(l)
#             cov = (r | l).mean()
#             if not (0.05 <= cov <= 0.70):
#                 raise ValueError(f"couverture pulmonaire improbable ({cov:.1%})")
#             return r, l, prob, "U-Net", None
#         except Exception as exc:  # noqa: BLE001
#             warn = f"U-Net inexploitable ({str(exc)[:140]}) — masque approximatif utilisé"
#     else:
#         warn = "Modèle U-Net absent — masque approximatif utilisé"
#     r, l = _approx_masks(h, w)
#     prob = (r | l).astype(np.float32)
#     return r, l, prob, "Approximation géométrique", warn


# def mask_contours(mask: np.ndarray, sigma: float):
#     """Contour sub-pixel lissé (marching squares) — (x, y) par polyligne."""
#     soft = ndi.gaussian_filter(mask.astype(np.float32), sigma)
#     out = []
#     for c in measure.find_contours(soft, 0.5):
#         if len(c) > 30:
#             out.append(np.column_stack([c[:, 1], c[:, 0]]))
#     return out


# # ----------------------------------------------------------------------------
# # Grad-CAM (LayerCAM multi-échelle, gradient sur le logit, TTA)
# # ----------------------------------------------------------------------------
# def _resize_f(a, size):
#     return cv2.resize(a.astype(np.float32), size, interpolation=cv2.INTER_CUBIC)


# def _norm01(a):
#     a = np.maximum(a, 0)
#     return a / (a.max() + 1e-8)


# def compute_layercam(pil: Image.Image, grad_model, target="PNEUMONIA"):
#     """
#     Calcule LayerCAM pour la classe demandée.

#     Convention attendue :
#       - sigmoid : 0 = NORMAL, 1 = PNEUMONIA ;
#       - softmax à 2 sorties : [NORMAL, PNEUMONIA].

#     La carte représente les contributions du modèle à la classe cible,
#     et non une localisation médicale de lésions.
#     """
#     import tensorflow as tf
#     from tensorflow.keras.applications.vgg16 import preprocess_input

#     target = str(target).strip().upper()
#     if target not in {"NORMAL", "PNEUMONIA"}:
#         raise ValueError(f"Classe Grad-CAM inconnue : {target}")

#     fitted = ImageOps.fit(pil.convert("RGB"), (224, 224))
#     arr = preprocess_input(np.asarray(fitted, np.float32)[None])
#     eps = tf.keras.backend.epsilon()
#     fused = np.zeros((224, 224), np.float32)
#     pneumonia_probability = None

#     for dy, dx in SHIFTS:
#         # Translation avec remplissage neutre, sans effet de bord circulaire.
#         shifted = cv2.warpAffine(
#             arr[0],
#             np.float32([[1, 0, dx], [0, 1, dy]]),
#             (224, 224),
#             flags=cv2.INTER_LINEAR,
#             borderMode=cv2.BORDER_CONSTANT,
#             borderValue=(0, 0, 0),
#         )[None, ...]
#         x = tf.convert_to_tensor(shifted)

#         with tf.GradientTape() as tape:
#             c3, c4, c5, out = grad_model(x, training=False)
#             n_outputs = int(out.shape[-1])

#             if n_outputs == 1:
#                 # Sigmoid : la sortie représente P(PNEUMONIA).
#                 p_pneu = tf.clip_by_value(out[:, 0], eps, 1.0 - eps)
#                 p_target = p_pneu if target == "PNEUMONIA" else (1.0 - p_pneu)
#                 pneumonia_tensor = p_pneu
#             elif n_outputs == 2:
#                 # Softmax : ordre supposé [NORMAL, PNEUMONIA].
#                 tf.debugging.assert_greater_equal(
#                     out, tf.cast(-1e-5, out.dtype),
#                     message="La sortie à deux classes doit être une probabilité softmax."
#                 )
#                 tf.debugging.assert_less_equal(
#                     out, tf.cast(1.00001, out.dtype),
#                     message="La sortie à deux classes doit être une probabilité softmax."
#                 )
#                 idx = 0 if target == "NORMAL" else 1
#                 p_target = tf.clip_by_value(out[:, idx], eps, 1.0 - eps)
#                 pneumonia_tensor = tf.clip_by_value(out[:, 1], eps, 1.0 - eps)
#             else:
#                 raise ValueError(
#                     f"Sortie du classificateur non prise en charge : {n_outputs} neurones."
#                 )

#             # Le log-odds de la classe cible donne le gradient de la classe expliquée.
#             target_log_odds = tf.math.log(p_target) - tf.math.log(1.0 - p_target)

#         grads = tape.gradient(target_log_odds, [c3, c4, c5])
#         if any(g is None for g in grads):
#             raise ValueError(
#                 f"Gradients indisponibles pour {target}. "
#                 "Vérifier la connexion entre VGG16 et la tête de classification."
#             )

#         if pneumonia_probability is None:
#             pneumonia_probability = float(pneumonia_tensor.numpy().reshape(-1)[0])

#         acc = np.zeros((224, 224), np.float32)
#         for act, grad, weight in zip((c3, c4, c5), grads, LAYER_WEIGHTS):
#             layer_cam = tf.nn.relu(
#                 tf.reduce_sum(tf.nn.relu(grad) * act, axis=-1)
#             )[0].numpy()
#             acc += weight * _resize_f(_norm01(layer_cam), (224, 224))

#         # Replacer la carte dans le repère non translaté.
#         restored = cv2.warpAffine(
#             acc,
#             np.float32([[1, 0, -dx], [0, 1, -dy]]),
#             (224, 224),
#             flags=cv2.INTER_LINEAR,
#             borderMode=cv2.BORDER_CONSTANT,
#             borderValue=0,
#         )
#         fused += restored / len(SHIFTS)

#     return _norm01(fused), pneumonia_probability


# # ----------------------------------------------------------------------------
# # Analyse complète
# # ----------------------------------------------------------------------------
# def analyze(pil: Image.Image, clf_model, unet_model, grad_model=None,
#             long_side: int = 1100, unet_threshold: float = 0.5) -> dict:
#     """Calcule tout ce qui est nécessaire à l'affichage. Aucun dessin ici."""
#     pil = pil.convert("RGB")
#     if grad_model is None:
#         grad_model = build_gradcam_model(clf_model)

#     base, scale = _to_display_gray(pil, long_side)
#     H, W = base.shape

#     # --- Classification (identique à l'app : recadrage carré centré) ---
#     from tensorflow.keras.applications.vgg16 import preprocess_input
#     fitted = ImageOps.fit(pil, (224, 224))
#     raw_prediction = np.asarray(
#         clf_model.predict(
#             preprocess_input(np.asarray(fitted, np.float32)[None]),
#             verbose=0,
#         ),
#         dtype=np.float32,
#     ).reshape(-1)

#     # Modèle de référence : sigmoid, 0=NORMAL et 1=PNEUMONIA.
#     # Compatibilité également avec une sortie softmax [NORMAL, PNEUMONIA].
#     if raw_prediction.size == 1:
#         p_pneumonia = float(np.clip(raw_prediction[0], 0.0, 1.0))
#         p_normal = 1.0 - p_pneumonia
#     elif raw_prediction.size == 2:
#         scores = np.clip(raw_prediction, 0.0, None)
#         total_score = float(scores.sum())
#         if total_score <= 1e-8:
#             raise ValueError("La sortie VGG16 est invalide : scores nuls.")
#         scores = scores / total_score
#         p_normal, p_pneumonia = float(scores[0]), float(scores[1])
#     else:
#         raise ValueError(
#             f"Sortie VGG16 non prise en charge : {raw_prediction.size} valeurs. "
#             "Le modèle doit produire un score sigmoid ou deux scores softmax."
#         )

#     label = "PNEUMONIA" if p_pneumonia >= 0.5 else "NORMAL"
#     conf = p_pneumonia if label == "PNEUMONIA" else p_normal

#     # --- Segmentation ---
#     mR, mL, uprob, seg_source, seg_warn = segment_lungs(pil, unet_model, (H, W), unet_threshold)
#     lungs = mR | mL
#     if seg_source_ok := (seg_source == "U-Net"):
#         aR, aL = float(mR.sum()), float(mL.sum())
#         ratio = aR / max(aL, 1.0)
#         if min(aR, aL) / lungs.size < 0.02 or not (0.45 <= ratio <= 2.2):
#             seg_warn = (f"Asymétrie pulmonaire anormale (D/G = {ratio:.2f}) : segmentation à vérifier visuellement")
#     sigma_c = max(1.5, W * 0.0025)
#     contours = {"D": mask_contours(mR, sigma_c), "G": mask_contours(mL, sigma_c)}

#     # --- Grad-CAM recalé dans le repère de l'image ---
#     cam224, p_pneu = compute_layercam(pil, grad_model, label)
#     x0, y0, x1, y1 = _crop_box_of_fit(W, H)
#     cam = np.zeros((H, W), np.float32)
#     cam[y0:y1, x0:x1] = _resize_f(cam224, (x1 - x0, y1 - y0))
#     cam = cv2.GaussianBlur(cam, (0, 0), max(2.0, W * 0.006))
#     crop_mask = np.zeros((H, W), bool)
#     crop_mask[y0:y1, x0:x1] = True

#     inside = lungs & crop_mask
#     seen = float(inside.sum()) / max(1, int(lungs.sum()))
#     if not inside.any():
#         raise ValueError("Aucune partie des poumons n'est dans la zone analysée par le classificateur.")
#     vals = cam[inside]
#     lo, hi = np.percentile(vals, 10), np.percentile(vals, 99.5)
#     heat = np.clip((cam - lo) / max(hi - lo, 1e-6), 0, 1) ** 1.15
#     soft_lungs = cv2.GaussianBlur(lungs.astype(np.float32), (0, 0), 1.2)
#     heat = heat * soft_lungs * crop_mask

#     # --- Zones : 2 poumons x 3 hauteurs ---
#     zones, share = {}, np.zeros((2, 3), np.float32)
#     area = np.zeros((2, 3), np.float32)
#     total = float(heat.sum()) + 1e-8
#     yy = np.arange(H)[:, None] * np.ones((1, W))
#     for i, (key, m) in enumerate((("D", mR), ("G", mL))):
#         rows = np.nonzero(m.any(1))[0]
#         top, bot = rows.min(), rows.max() + 1
#         bounds = np.linspace(top, bot, 4)
#         for j in range(3):
#             z = m & (yy >= bounds[j]) & (yy < bounds[j + 1] + (1 if j == 2 else 0))
#             zones[(key, j)] = z
#             share[i, j] = 100.0 * float(heat[z].sum()) / total
#             area[i, j] = 100.0 * z.sum() / max(1, lungs.sum())
#     bi, bj = np.unravel_index(int(np.argmax(share)), share.shape)

#     # --- Pic d'activation ---
#     sm = cv2.GaussianBlur(heat, (0, 0), max(3.0, W * 0.012))
#     py, px = np.unravel_index(int(np.argmax(sm)), sm.shape)
#     extent = {k: 100.0 * float(((heat > 0.5) & m).sum()) / max(1, int(m.sum()))
#               for k, m in (("D", mR), ("G", mL))}

#     return dict(
#         base=base, H=H, W=W, scale=scale,
#         label=label, explained_class=label, conf=conf, p_pneu=p_pneu,
#         class_scores={"NORMAL": p_normal, "PNEUMONIA": p_pneumonia},
#         masks={"D": mR, "G": mL, "all": lungs}, contours=contours, unet_prob=uprob,
#         segmentation_qc={
#             "source": seg_source,
#             "lung_coverage_pct": 100.0 * float(lungs.mean()),
#             "right_area_pct": 100.0 * float(mR.mean()),
#             "left_area_pct": 100.0 * float(mL.mean()),
#             "right_left_ratio": float(mR.sum()) / max(float(mL.sum()), 1.0),
#             "dice": None,
#             "iou": None,
#             "reference_mask_available": False,
#         },
#         seg_source=seg_source, seg_warn=seg_warn,
#         heat=heat, crop_box=(x0, y0, x1, y1), seen=seen,
#         zones=zones, share=share, zone_area=area, best=(("D", "G")[bi], int(bj), float(share[bi, bj])),
#         peak=(int(px), int(py)), extent=extent,
#         lung_area_pct={"D": 100.0 * mR.mean(), "G": 100.0 * mL.mean()},
#     )


# def summary_text(r: dict) -> str:
#     side, j, s = r["best"]
#     return f"{LUNG_NAMES[side]} · zone {ZONE_NAMES[j]} — {s:.0f} % de l'activation"


# # ----------------------------------------------------------------------------
# # Dessin
# # ----------------------------------------------------------------------------
# def _heat_rgba(h, a_max=0.9, floor=0.16, ramp=0.34):
#     rgba = HEAT_CMAP(np.clip(h, 0, 1))
#     rgba[..., 3] = _smoothstep((h - floor) / ramp) * a_max
#     return rgba


# def _glow(ax, xy, color, lw=1.6, progress=1.0, z=6):
#     n = max(2, int(len(xy) * progress))
#     xy = xy[:n]
#     ax.plot(xy[:, 0], xy[:, 1], color=color, lw=lw * 3.2, alpha=0.16, solid_capstyle="round", zorder=z)
#     ax.plot(xy[:, 0], xy[:, 1], color=color, lw=lw * 1.9, alpha=0.30, solid_capstyle="round", zorder=z)
#     ax.plot(xy[:, 0], xy[:, 1], color=color, lw=lw, alpha=1.0, solid_capstyle="round", zorder=z + 1)


# def _prep_axes(ax, r):
#     ax.set_facecolor("#000000")
#     ax.set_xlim(0, r["W"])
#     ax.set_ylim(r["H"], 0)
#     ax.set_aspect("equal")
#     ax.set_xticks([]); ax.set_yticks([])
#     for s in ax.spines.values():
#         s.set_color("#1d4d7a"); s.set_linewidth(1.2)


# def _side_tags(ax, r, size=13):
#     """D / G = côté du patient (convention radiologique)."""
#     kw = dict(color="white", fontsize=size, fontweight="bold", va="top",
#               path_effects=[pe.withStroke(linewidth=3, foreground="#000000")], zorder=12)
#     ax.text(r["W"] * 0.025, r["H"] * 0.03, "D", ha="left", **kw)
#     ax.text(r["W"] * 0.975, r["H"] * 0.03, "G", ha="right", **kw)


# def _gray(ax, r, dim=1.0):
#     ax.imshow(np.clip(r["base"] * dim, 0, 1), cmap="gray", vmin=0, vmax=1, interpolation="lanczos", zorder=1)


# def draw_original(ax, r):
#     _prep_axes(ax, r); _gray(ax, r); _side_tags(ax, r)


# def draw_segmentation(ax, r, progress=1.0):
#     _prep_axes(ax, r); _gray(ax, r, 0.92)
#     for key, col in (("D", CYAN), ("G", VIOLET)):
#         tint = np.zeros((r["H"], r["W"], 4), np.float32)
#         tint[..., :3] = matplotlib.colors.to_rgb(col)
#         tint[..., 3] = r["masks"][key] * 0.22 * progress
#         ax.imshow(tint, zorder=3, interpolation="nearest")
#         for c in r["contours"][key]:
#             _glow(ax, c, col, 1.5, progress)
#     _side_tags(ax, r)


# def draw_heat_only(ax, r, alpha=1.0):
#     _prep_axes(ax, r); _gray(ax, r, 0.45)
#     rgba = _heat_rgba(r["heat"], 0.95, 0.08, 0.30)
#     rgba[..., 3] *= alpha
#     ax.imshow(rgba, zorder=3, interpolation="bilinear")
#     for key in ("D", "G"):
#         for c in r["contours"][key]:
#             ax.plot(c[:, 0], c[:, 1], color="white", lw=0.8, alpha=0.5, zorder=6)
#     _side_tags(ax, r)


# def draw_hero(ax, r, seg_progress=1.0, heat_alpha=1.0, show_peak=True, label_size=1.0):
#     """Fusion : radiographie + contours exacts des poumons + zones d'activation."""
#     _prep_axes(ax, r); _gray(ax, r)
#     if heat_alpha > 0:
#         rgba = _heat_rgba(r["heat"])
#         rgba[..., 3] *= heat_alpha
#         ax.imshow(rgba, zorder=3, interpolation="bilinear")
#         if heat_alpha > 0.6:
#             for lvl, lw, a in ((0.55, 0.9, 0.55), (0.80, 1.5, 0.95)):
#                 cs = measure.find_contours(cv2.GaussianBlur(r["heat"], (0, 0), 2.0), lvl)
#                 for c in cs:
#                     if len(c) > 25:
#                         ax.plot(c[:, 1], c[:, 0], color="white", lw=lw, alpha=a * heat_alpha, zorder=5,
#                                 solid_capstyle="round")
#     for key, col in (("D", CYAN), ("G", CYAN)):
#         for c in r["contours"][key]:
#             _glow(ax, c, col, 1.7, seg_progress)
#     if show_peak and heat_alpha > 0.85 and r["label"] == "PNEUMONIA":
#         px, py = r["peak"]
#         rad = r["W"] * 0.028
#         ax.add_patch(plt.Circle((px, py), rad, fill=False, ec="white", lw=2.2, zorder=9))
#         ax.add_patch(plt.Circle((px, py), rad * 1.9, fill=False, ec="white", lw=1.0, ls=(0, (3, 3)), alpha=.8, zorder=9))
#         for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
#             ax.plot([px + dx * rad * 1.2, px + dx * rad * 2.4], [py + dy * rad * 1.2, py + dy * rad * 2.4],
#                     color="white", lw=1.6, zorder=9)
#         side, j, s = r["best"]
#         ax.text(px, py + rad * 3.3, "pic d'activation", color="white", fontsize=10.5 * label_size,
#                 fontweight="bold", ha="center", va="top", zorder=12,
#                 path_effects=[pe.withStroke(linewidth=3.2, foreground="#000000")])
#     _side_tags(ax, r, 15 * label_size)


# def draw_zone_map(ax, r, alpha=1.0):
#     """Carte des 6 zones pulmonaires, teintées selon la part d'activation."""
#     _prep_axes(ax, r); _gray(ax, r, 0.38)
#     share = r["share"]
#     vmax = max(float(share.max()), 1e-6)
#     for i, key in enumerate(("D", "G")):
#         for j in range(3):
#             z = r["zones"][(key, j)]
#             v = share[i, j] / vmax
#             tint = np.zeros((r["H"], r["W"], 4), np.float32)
#             tint[..., :3] = HEAT_CMAP(0.12 + 0.88 * v)[:3]
#             tint[..., 3] = z * (0.30 + 0.52 * v) * alpha
#             ax.imshow(tint, zorder=3, interpolation="nearest")
#             ys, xs = np.nonzero(z)
#             if len(xs):
#                 is_best = (key, j) == r["best"][:2]
#                 fs = float(np.clip((xs.max() - xs.min()) / r["W"] * 70, 8, 15)) + (2 if is_best else 0)
#                 ax.text(xs.mean(), ys.mean(), f"{share[i, j]:.0f}%", color="white",
#                         fontsize=fs, fontweight="bold", ha="center", va="center",
#                         zorder=10, alpha=alpha,
#                         path_effects=[pe.withStroke(linewidth=3.4, foreground="#000000")])
#     for key in ("D", "G"):
#         for c in r["contours"][key]:
#             _glow(ax, c, "white", 1.0, 1.0, z=8)
#     for key in ("D", "G"):
#         for j in (1, 2):
#             z = r["zones"][(key, j)]
#             ys, xs = np.nonzero(z)
#             if len(ys):
#                 y = ys.min()
#                 row = np.nonzero(z[y])[0]
#                 ax.plot([row.min(), row.max()], [y, y], color="white", lw=0.9, ls=(0, (4, 3)), alpha=.7, zorder=9)
#     _side_tags(ax, r)


# # ----------------------------------------------------------------------------
# # Figures prêtes à l'emploi
# # ----------------------------------------------------------------------------
# def _fig_to_pil(fig, dpi):
#     buf = io.BytesIO()
#     fig.savefig(buf, format="png", dpi=dpi, facecolor=fig.get_facecolor())
#     plt.close(fig)
#     buf.seek(0)
#     return Image.open(buf).convert("RGB")


# def figure_hero(r: dict, width_px: int = 1400) -> Image.Image:
#     """Une seule image (fusion) — idéale pour la page de validation médicale."""
#     ar = r["W"] / r["H"]
#     w_in = 9.0
#     fig = plt.figure(figsize=(w_in, w_in / ar + 0.9), facecolor=BG)
#     ax = fig.add_axes([0.01, 0.01, 0.98, 0.88 * (w_in / ar) / (w_in / ar + 0.9)])
#     draw_hero(ax, r, label_size=0.9)
#     fig.text(0.015, 0.975, "Fusion U-Net + Grad-CAM", color=INK, fontsize=13, fontweight="bold", va="top")
#     fig.text(0.015, 0.945, summary_text(r), color=GOLD, fontsize=10.5, va="top")
#     return _fig_to_pil(fig, dpi=width_px / w_in)


# def _gradient_bar(fig, rect):
#     ax = fig.add_axes(rect)
#     ax.imshow(np.linspace(0, 1, 256)[None, :], aspect="auto", cmap=HEAT_CMAP)
#     ax.set_xticks([]); ax.set_yticks([])
#     for s in ax.spines.values():
#         s.set_visible(False)
#     return ax


# def figure_report(r: dict, meta: dict | None = None, width_px: int = 3200) -> Image.Image:
#     """
#     Planche de présentation 16:9 (hero + 4 vues + quantification).
#     meta : {"patient": "...", "exam": "RA-0001", "date": "...", "age": .., "sex": ..}
#     """
#     meta = meta or {}
#     W_IN, H_IN = 20.0, 11.25
#     fig = plt.figure(figsize=(W_IN, H_IN), facecolor=BG)

#     # ---------- En-tête ----------
#     fig.text(0.03, 0.955, "PULMOVISION", color=INK, fontsize=31, fontweight="heavy", va="center")
#     fig.text(0.187, 0.955, "AI", color=CYAN, fontsize=31, fontweight="heavy", va="center")
#     fig.text(0.03, 0.918, "Segmentation anatomique U-Net  ·  Explication Grad-CAM  ·  Aide à la validation médicale",
#              color=MUTED, fontsize=12.5, va="center")
#     is_p = r["label"] == "PNEUMONIA"
#     col = ALERT if is_p else GREEN
#     fig.patches.append(matplotlib.patches.FancyBboxPatch(
#         (0.665, 0.925), 0.305, 0.052, boxstyle="round,pad=0,rounding_size=0.012",
#         transform=fig.transFigure, fc=col, ec="none", alpha=0.18))
#     fig.patches.append(matplotlib.patches.FancyBboxPatch(
#         (0.665, 0.925), 0.305, 0.052, boxstyle="round,pad=0,rounding_size=0.012",
#         transform=fig.transFigure, fc="none", ec=col, lw=1.6))
#     fig.text(0.68, 0.951, "Classe prédite : PNEUMONIA" if is_p else "Classe prédite : NORMAL", color="white",
#              fontsize=17, fontweight="bold", va="center")
#     fig.text(0.958, 0.951, f"{r['conf'] * 100:.1f} %", color=col, fontsize=22, fontweight="heavy",
#              va="center", ha="right")
#     ref = " · ".join(x for x in (meta.get("exam"), meta.get("patient"),
#                                  (f"{meta['age']} ans" if meta.get("age") else None), meta.get("sex")) if x)
#     fig.text(0.97, 0.905, ref or datetime.now().strftime("%d/%m/%Y %H:%M"), color=MUTED, fontsize=11.5,
#              ha="right", va="center")
#     fig.add_artist(plt.Line2D([0.03, 0.97], [0.893, 0.893], color="#1d4d7a", lw=1.1, transform=fig.transFigure))

#     # ---------- Hero ----------
#     hero_w, hero_h = 0.46, 0.745
#     ax = fig.add_axes([0.03, 0.105, hero_w, hero_h])
#     ax.set_anchor("NW")
#     draw_hero(ax, r)
#     fig.text(0.03, 0.858, "Fusion : contours pulmonaires exacts + zones d'activation du modèle",
#              color=INK, fontsize=14, fontweight="bold", va="bottom")

#     # ---------- Vues secondaires ----------
#     pw, ph = 0.215, 0.29
#     xs = (0.515, 0.755)
#     ys_ = (0.555, 0.19)
#     titles = [
#         ("Radiographie originale", "contraste adapté (CLAHE), affichage seul"),
#         ("Segmentation U-Net", f"D {r['lung_area_pct']['D']:.1f} %  ·  G {r['lung_area_pct']['G']:.1f} % de l'image"),
#         (f"Grad-CAM — contribution à {r['label']}", "intensité relative, hors poumons masquée"),
#         ("Répartition par zone", "part de l'activation totale, 6 zones"),
#     ]
#     drawers = [draw_original, draw_segmentation, draw_heat_only, draw_zone_map]
#     for k in range(4):
#         x, y = xs[k % 2], ys_[k // 2]
#         a = fig.add_axes([x, y, pw, ph])
#         a.set_anchor("N")
#         drawers[k](a, r)
#         fig.text(x, y + ph + 0.008, titles[k][0], color=INK, fontsize=13, fontweight="bold", va="bottom")
#         fig.text(x, y - 0.010, titles[k][1], color=MUTED, fontsize=9.8, va="top")

#     # ---------- Bandeau bas ----------
#     _gradient_bar(fig, [0.03, 0.075, 0.18, 0.012])
#     for t, xx in (("faible", 0.03), ("modérée", 0.105), ("forte", 0.185)):
#         fig.text(xx, 0.060, t, color=MUTED, fontsize=9.5, va="top")
#     fig.text(0.03, 0.107, "Activation du modèle (relative à cet examen)", color=INK, fontsize=10.5, va="center")

#     side, j, s = r["best"]
#     fig.text(0.245, 0.107, "Zone la plus activée", color=MUTED, fontsize=10.5, va="center")
#     fig.text(0.245, 0.074, f"{LUNG_NAMES[side]} · {ZONE_NAMES[j]}", color=GOLD, fontsize=15, fontweight="bold", va="center")
#     fig.text(0.245, 0.046, f"{s:.0f} % de l'activation  ·  étendue forte D {r['extent']['D']:.0f} % / G {r['extent']['G']:.0f} %",
#              color=INK, fontsize=10.5, va="center")

#     if r["seg_source"] != "U-Net":
#         seg_txt, seg_col = "⚠ masque approximatif (U-Net indisponible)", GOLD
#     elif r["seg_warn"]:
#         seg_txt, seg_col = "⚠ segmentation à vérifier (asymétrie D/G)", GOLD
#     else:
#         seg_txt, seg_col = "Segmentation U-Net cohérente (2 poumons)", GREEN
#     fig.text(0.515, 0.107, "Qualité de l'analyse", color=MUTED, fontsize=10.5, va="center")
#     fig.text(0.515, 0.074, seg_txt, color=seg_col, fontsize=13,
#              fontweight="bold", va="center")
#     seen_txt = f"{r['seen'] * 100:.0f} % du champ pulmonaire analysé par le classificateur"
#     fig.text(0.515, 0.046, seen_txt, color=INK if r["seen"] >= 0.95 else GOLD, fontsize=10.5, va="center")

#     fig.text(0.755, 0.075,
#              "Aide à la décision uniquement. Cette image n'est pas un diagnostic :\n"
#              "l'activation indique où le modèle a regardé, pas une lésion confirmée.\n"
#              "Interprétation et validation par un médecin radiologue obligatoires.",
#              color=MUTED, fontsize=9.6, va="center", linespacing=1.5)
#     return _fig_to_pil(fig, dpi=width_px / W_IN)


# # ----------------------------------------------------------------------------
# # Animation de révélation (LinkedIn / présentation)
# # ----------------------------------------------------------------------------
# def reveal_frames(r: dict, size=(1280, 720)) -> list[Image.Image]:
#     """
#     Séquence : radiographie -> contours qui se tracent -> Grad-CAM qui apparaît -> zones.
#     Retourne des images PIL 16:9.
#     """
#     frames = []
#     w_in, h_in = 12.8, 7.2
#     dpi = size[0] / w_in

#     def build(stage, t):
#         fig = plt.figure(figsize=(w_in, h_in), facecolor=BG)
#         ax = fig.add_axes([0.03, 0.06, 0.52, 0.80])
#         seg_p = {0: 0.0, 1: t, 2: 1.0, 3: 1.0}[stage]
#         heat_a = {0: 0.0, 1: 0.0, 2: t, 3: 1.0}[stage]
#         draw_hero(ax, r, seg_progress=seg_p, heat_alpha=heat_a, label_size=0.85)
#         fig.text(0.03, 0.945, "PULMOVISION", color=INK, fontsize=22, fontweight="heavy", va="center")
#         fig.text(0.215, 0.945, "AI", color=CYAN, fontsize=22, fontweight="heavy", va="center")
#         steps = [("1", "Radiographie importée"), ("2", "Poumons segmentés (U-Net)"),
#                  ("3", "Zones d'activation (Grad-CAM)"), ("4", "Quantification par zone")]
#         for k, (n, txt) in enumerate(steps):
#             on = k <= stage
#             y = 0.74 - k * 0.12
#             fig.text(0.60, y, n, color=CYAN if on else "#31506f", fontsize=22, fontweight="heavy", va="center")
#             fig.text(0.635, y, txt, color=INK if on else "#31506f", fontsize=14.5, va="center")
#         if stage >= 3:
#             fig.text(0.60, 0.22, summary_text(r), color=GOLD, fontsize=13, fontweight="bold", va="center", wrap=True)
#             fig.text(0.60, 0.15, "Aide à la décision — validation médicale obligatoire", color=MUTED, fontsize=10.5, va="center")
#         return _fig_to_pil(fig, dpi=dpi)

#     plan = [(0, 1.0, 6), (1, None, 14), (2, None, 12), (3, 1.0, 16)]
#     for stage, t, n in plan:
#         for k in range(n):
#             tt = 1.0 if t is not None else (k + 1) / n
#             frames.append(build(stage, tt))
#     return frames


# def save_reveal_gif(r: dict, path: str, size=(960, 540), ms=90):
#     fr = [f.resize(size, Image.Resampling.LANCZOS) for f in reveal_frames(r, (1280, 720))]
#     fr[0].save(path, save_all=True, append_images=fr[1:], duration=ms, loop=0, optimize=True)
#     return path


# def save_reveal_mp4(r: dict, path: str, fps=10):
#     """MP4 H.264 (nécessite ffmpeg) — format recommandé pour LinkedIn."""
#     import subprocess, tempfile, os
#     frames = reveal_frames(r, (1920, 1080))
#     with tempfile.TemporaryDirectory() as d:
#         for i, f in enumerate(frames):
#             f.save(os.path.join(d, f"f{i:04d}.png"))
#         subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", str(fps), "-i",
#                         os.path.join(d, "f%04d.png"), "-c:v", "libx264", "-pix_fmt", "yuv420p",
#                         "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2", path], check=True)
#     return path
"""
PULMOVISION AI — Module de visualisation clinique (U-Net + Grad-CAM)
=====================================================================

Objectif : donner au médecin une lecture EXACTE et lisible de la radiographie :
  1. contours pulmonaires précis issus du U-Net (sub-pixel, poumon droit / gauche séparés) ;
  2. Grad-CAM (LayerCAM multi-échelle) recalé dans le repère de l'image d'origine
     et restreint aux poumons segmentés ;
  3. quantification par zone pulmonaire (3 hauteurs x 2 poumons) ;
  4. rapport visuel haute résolution + animation de révélation.

Correction importante par rapport à la version précédente
---------------------------------------------------------
Le classificateur VGG16 reçoit un recadrage CARRÉ CENTRÉ (ImageOps.fit) alors que
le U-Net reçoit l'image ENTIÈRE. Superposer les deux sans recalage décale la carte
d'activation par rapport aux poumons dès que l'image n'est pas carrée. Ici, la carte
Grad-CAM est replacée à sa position réelle dans l'image, et la part du champ
pulmonaire hors du recadrage est mesurée et signalée.

Ce module ne dépend pas de Streamlit : il reçoit des modèles déjà chargés.
"""
from __future__ import annotations

import io
from datetime import datetime

import cv2
import numpy as np
from PIL import Image, ImageOps
from scipy import ndimage as ndi
from skimage import measure

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patheffects as pe
from matplotlib.colors import LinearSegmentedColormap

# ----------------------------------------------------------------------------
# Identité visuelle
# ----------------------------------------------------------------------------
BG = "#04101f"
PANEL = "#08203a"
INK = "#eef5ff"
MUTED = "#8fb0d6"
CYAN = "#19d3ff"
VIOLET = "#9b6bff"
GREEN = "#22e6a4"
ALERT = "#ff4d6d"
GOLD = "#ffd24a"

from matplotlib import font_manager as _fm
_avail = {f.name for f in _fm.fontManager.ttflist}
plt.rcParams["font.family"] = [f for f in ("Inter", "DM Sans", "Segoe UI", "Arial", "DejaVu Sans") if f in _avail] or ["sans-serif"]
plt.rcParams["axes.unicode_minus"] = False

# Palette thermique : bleu profond -> cyan -> vert -> jaune -> orange -> rouge
_PALETTE = np.array([
    [8, 20, 120], [0, 90, 255], [0, 205, 255], [60, 235, 130],
    [255, 235, 40], [255, 130, 0], [225, 20, 40],
], dtype=np.float32) / 255.0
HEAT_CMAP = LinearSegmentedColormap.from_list("pulmo_heat", _PALETTE, N=256)

ZONE_NAMES = ["supérieure", "moyenne", "inférieure"]
LUNG_NAMES = {"D": "Poumon droit", "G": "Poumon gauche"}   # côté du PATIENT
SHIFTS = [(0, 0), (8, 0), (-8, 0), (0, 8), (0, -8)]        # TTA
LAYER_WEIGHTS = [0.25, 0.35, 0.40]                          # block3 / block4 / block5


# ----------------------------------------------------------------------------
# Modèles
# ----------------------------------------------------------------------------
def build_gradcam_model(clf_model):
    """Modèle renvoyant block3/4/5_conv3 + sortie finale (à mettre en cache côté app)."""
    import tensorflow as tf
    from tensorflow.keras import Model, Input

    try:
        vgg = clf_model.get_layer("vgg16")
    except ValueError:
        nested = [l for l in clf_model.layers if isinstance(l, tf.keras.Model)]
        if not nested:
            raise ValueError("Base VGG16 imbriquée introuvable dans le classificateur.")
        vgg = nested[0]
    convs = [vgg.get_layer(n).output for n in ("block3_conv3", "block4_conv3", "block5_conv3")]
    pos = clf_model.layers.index(vgg)
    head_in = Input(shape=tuple(vgg.output.shape[1:]))
    x = head_in
    for layer in clf_model.layers[pos + 1:]:
        x = layer(x, training=False)
    head = Model(head_in, x)
    return Model(vgg.input, convs + [head(vgg.output)], name="pulmovision_layercam")


# ----------------------------------------------------------------------------
# Utilitaires image
# ----------------------------------------------------------------------------
def _to_display_gray(pil: Image.Image, long_side: int):
    """Image de travail : niveaux de gris, CLAHE doux (affichage uniquement)."""
    rgb = pil.convert("RGB")
    w, h = rgb.size
    scale = long_side / max(w, h)
    size = (max(1, round(w * scale)), max(1, round(h * scale)))
    rgb = rgb.resize(size, Image.Resampling.LANCZOS)
    gray = cv2.cvtColor(np.asarray(rgb), cv2.COLOR_RGB2GRAY)
    clahe = cv2.createCLAHE(clipLimit=2.2, tileGridSize=(8, 8))
    return clahe.apply(gray).astype(np.float32) / 255.0, scale


def _crop_box_of_fit(w: int, h: int):
    """Zone réellement vue par le classificateur (ImageOps.fit = carré centré)."""
    s = min(w, h)
    x0, y0 = (w - s) // 2, (h - s) // 2
    return x0, y0, x0 + s, y0 + s


def _smoothstep(x):
    x = np.clip(x, 0.0, 1.0)
    return x * x * (3 - 2 * x)


# ----------------------------------------------------------------------------
# Segmentation pulmonaire exacte
# ----------------------------------------------------------------------------
def _unet_probability(pil: Image.Image, unet_model):
    """Reproduit le pipeline d'entraînement : RGB, resize direct, /255."""
    shp = unet_model.input_shape
    if isinstance(shp, list):
        shp = shp[0]
    h_in, w_in, c_in = int(shp[1] or 256), int(shp[2] or 256), int(shp[3] or 3)
    if c_in == 1:
        arr = np.asarray(pil.convert("L").resize((w_in, h_in), Image.Resampling.BILINEAR), np.float32)[..., None]
    else:
        arr = np.asarray(pil.convert("RGB").resize((w_in, h_in), Image.Resampling.BILINEAR), np.float32)
    raw = unet_model.predict((arr / 255.0)[None], verbose=0)
    if isinstance(raw, dict):
        raw = next(iter(raw.values()))
    if isinstance(raw, (list, tuple)):
        raw = raw[0]
    p = np.asarray(raw, np.float32)[0]
    p = p[..., -1] if p.ndim == 3 and p.shape[-1] > 1 else p[..., 0] if p.ndim == 3 else p
    if not np.isfinite(p).all():
        raise ValueError("Sortie U-Net invalide (NaN/inf).")
    if p.min() < 0 or p.max() > 1:
        p = 1.0 / (1.0 + np.exp(-np.clip(p, -50, 50)))
    return p


def _split_lungs(mask: np.ndarray):
    """Sépare le masque en poumon droit (gauche de l'image) et gauche (droite de l'image)."""
    lab, n = ndi.label(mask)
    if n == 0:
        raise ValueError("Aucun poumon détecté.")
    areas = ndi.sum(mask, lab, range(1, n + 1))
    order = np.argsort(areas)[::-1]
    keep = [order[0]]
    if len(order) > 1 and areas[order[1]] >= 0.15 * areas[order[0]]:
        keep.append(order[1])

    if len(keep) == 2:
        comps = [(lab == k + 1) for k in keep]
        comps.sort(key=lambda m: np.nonzero(m)[1].mean())
        return comps[0], comps[1]

    # Un seul bloc : les poumons se touchent -> coupe au creux médiastinal
    m = lab == keep[0] + 1
    cols = m.sum(0).astype(np.float32)
    cols = ndi.gaussian_filter1d(cols, max(2, mask.shape[1] * 0.01))
    w = mask.shape[1]
    lo, hi = int(w * 0.35), int(w * 0.65)
    cut = lo + int(np.argmin(cols[lo:hi]))
    left_img, right_img = m.copy(), m.copy()
    left_img[:, cut:] = False
    right_img[:, :cut] = False
    return left_img, right_img


def _approx_masks(h: int, w: int):
    """Masque thoracique géométrique — dernier recours, toujours signalé comme tel."""
    yy, xx = np.mgrid[0:h, 0:w]
    x, y = (xx + .5) / w, (yy + .5) / h
    spread = 0.06 * (y - .5)
    rx = 0.175 + 0.04 * (y - .5)
    right = ((x - (0.34 - spread)) / rx) ** 2 + ((y - .53) / .345) ** 2 <= 1
    left = ((x - (0.66 + spread)) / rx) ** 2 + ((y - .53) / .345) ** 2 <= 1
    return right, left


def segment_lungs(pil: Image.Image, unet_model, out_hw, threshold=0.5):
    """
    Retourne (masque_D, masque_G, probabilité_pleine_résolution, source, avertissement).
    Le masque D = poumon DROIT DU PATIENT = côté GAUCHE de l'image (convention radiologique).
    """
    h, w = out_hw
    warn = None
    if unet_model is not None:
        try:
            p256 = _unet_probability(pil, unet_model)
            prob = cv2.resize(p256, (w, h), interpolation=cv2.INTER_CUBIC).clip(0, 1)
            prob = cv2.GaussianBlur(prob, (0, 0), max(1.0, w * 0.0035))
            m = prob >= threshold
            k = max(3, int(w * 0.006)) | 1
            m = cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_OPEN,
                                 cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))).astype(bool)
            r, l = _split_lungs(m)
            r, l = ndi.binary_fill_holes(r), ndi.binary_fill_holes(l)
            cov = (r | l).mean()
            if not (0.05 <= cov <= 0.70):
                raise ValueError(f"couverture pulmonaire improbable ({cov:.1%})")
            return r, l, prob, "U-Net", None
        except Exception as exc:  # noqa: BLE001
            warn = f"U-Net inexploitable ({str(exc)[:140]}) — masque approximatif utilisé"
    else:
        warn = "Modèle U-Net absent — masque approximatif utilisé"
    r, l = _approx_masks(h, w)
    prob = (r | l).astype(np.float32)
    return r, l, prob, "Approximation géométrique", warn


def mask_contours(mask: np.ndarray, sigma: float):
    """Contour sub-pixel lissé (marching squares) — (x, y) par polyligne."""
    soft = ndi.gaussian_filter(mask.astype(np.float32), sigma)
    out = []
    for c in measure.find_contours(soft, 0.5):
        if len(c) > 30:
            out.append(np.column_stack([c[:, 1], c[:, 0]]))
    return out


# ----------------------------------------------------------------------------
# Grad-CAM (LayerCAM multi-échelle, gradient sur le logit, TTA)
# ----------------------------------------------------------------------------
def _resize_f(a, size):
    return cv2.resize(a.astype(np.float32), size, interpolation=cv2.INTER_CUBIC)


def _norm01(a):
    a = np.maximum(a, 0)
    return a / (a.max() + 1e-8)


def compute_layercam(pil: Image.Image, grad_model, target="PNEUMONIA"):
    """
    Calcule LayerCAM pour la classe demandée.

    Convention attendue :
      - sigmoid : 0 = NORMAL, 1 = PNEUMONIA ;
      - softmax à 2 sorties : [NORMAL, PNEUMONIA].

    La carte représente les contributions du modèle à la classe cible,
    et non une localisation médicale de lésions.
    """
    import tensorflow as tf
    from tensorflow.keras.applications.vgg16 import preprocess_input

    target = str(target).strip().upper()
    if target not in {"NORMAL", "PNEUMONIA"}:
        raise ValueError(f"Classe Grad-CAM inconnue : {target}")

    fitted = ImageOps.fit(pil.convert("RGB"), (224, 224))
    arr = preprocess_input(np.asarray(fitted, np.float32)[None])
    eps = tf.keras.backend.epsilon()
    fused = np.zeros((224, 224), np.float32)
    pneumonia_probability = None

    for dy, dx in SHIFTS:
        # Translation avec remplissage neutre, sans effet de bord circulaire.
        shifted = cv2.warpAffine(
            arr[0],
            np.float32([[1, 0, dx], [0, 1, dy]]),
            (224, 224),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=(0, 0, 0),
        )[None, ...]
        x = tf.convert_to_tensor(shifted)

        with tf.GradientTape() as tape:
            c3, c4, c5, out = grad_model(x, training=False)
            n_outputs = int(out.shape[-1])

            if n_outputs == 1:
                # Sigmoid : la sortie représente P(PNEUMONIA).
                p_pneu = tf.clip_by_value(out[:, 0], eps, 1.0 - eps)
                p_target = p_pneu if target == "PNEUMONIA" else (1.0 - p_pneu)
                pneumonia_tensor = p_pneu
            elif n_outputs == 2:
                # Softmax : ordre supposé [NORMAL, PNEUMONIA].
                tf.debugging.assert_greater_equal(
                    out, tf.cast(-1e-5, out.dtype),
                    message="La sortie à deux classes doit être une probabilité softmax."
                )
                tf.debugging.assert_less_equal(
                    out, tf.cast(1.00001, out.dtype),
                    message="La sortie à deux classes doit être une probabilité softmax."
                )
                idx = 0 if target == "NORMAL" else 1
                p_target = tf.clip_by_value(out[:, idx], eps, 1.0 - eps)
                pneumonia_tensor = tf.clip_by_value(out[:, 1], eps, 1.0 - eps)
            else:
                raise ValueError(
                    f"Sortie du classificateur non prise en charge : {n_outputs} neurones."
                )

            # Le log-odds de la classe cible donne le gradient de la classe expliquée.
            target_log_odds = tf.math.log(p_target) - tf.math.log(1.0 - p_target)

        grads = tape.gradient(target_log_odds, [c3, c4, c5])
        if any(g is None for g in grads):
            raise ValueError(
                f"Gradients indisponibles pour {target}. "
                "Vérifier la connexion entre VGG16 et la tête de classification."
            )

        if pneumonia_probability is None:
            pneumonia_probability = float(pneumonia_tensor.numpy().reshape(-1)[0])

        acc = np.zeros((224, 224), np.float32)
        for act, grad, weight in zip((c3, c4, c5), grads, LAYER_WEIGHTS):
            layer_cam = tf.nn.relu(
                tf.reduce_sum(tf.nn.relu(grad) * act, axis=-1)
            )[0].numpy()
            acc += weight * _resize_f(_norm01(layer_cam), (224, 224))

        # Replacer la carte dans le repère non translaté.
        restored = cv2.warpAffine(
            acc,
            np.float32([[1, 0, -dx], [0, 1, -dy]]),
            (224, 224),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=0,
        )
        fused += restored / len(SHIFTS)

    return _norm01(fused), pneumonia_probability


# ----------------------------------------------------------------------------
# Analyse complète
# ----------------------------------------------------------------------------
def analyze(pil: Image.Image, clf_model, unet_model, grad_model=None,
            long_side: int = 1100, unet_threshold: float = 0.5) -> dict:
    """Calcule tout ce qui est nécessaire à l'affichage. Aucun dessin ici."""
    pil = pil.convert("RGB")
    if grad_model is None:
        grad_model = build_gradcam_model(clf_model)

    base, scale = _to_display_gray(pil, long_side)
    H, W = base.shape

    # --- Classification (identique à l'app : recadrage carré centré) ---
    from tensorflow.keras.applications.vgg16 import preprocess_input
    fitted = ImageOps.fit(pil, (224, 224))
    raw_prediction = np.asarray(
        clf_model.predict(
            preprocess_input(np.asarray(fitted, np.float32)[None]),
            verbose=0,
        ),
        dtype=np.float32,
    ).reshape(-1)

    # Modèle de référence : sigmoid, 0=NORMAL et 1=PNEUMONIA.
    # Compatibilité également avec une sortie softmax [NORMAL, PNEUMONIA].
    if raw_prediction.size == 1:
        p_pneumonia = float(np.clip(raw_prediction[0], 0.0, 1.0))
        p_normal = 1.0 - p_pneumonia
    elif raw_prediction.size == 2:
        scores = np.clip(raw_prediction, 0.0, None)
        total_score = float(scores.sum())
        if total_score <= 1e-8:
            raise ValueError("La sortie VGG16 est invalide : scores nuls.")
        scores = scores / total_score
        p_normal, p_pneumonia = float(scores[0]), float(scores[1])
    else:
        raise ValueError(
            f"Sortie VGG16 non prise en charge : {raw_prediction.size} valeurs. "
            "Le modèle doit produire un score sigmoid ou deux scores softmax."
        )

    label = "PNEUMONIA" if p_pneumonia >= 0.5 else "NORMAL"
    conf = p_pneumonia if label == "PNEUMONIA" else p_normal

    # --- Segmentation ---
    mR, mL, uprob, seg_source, seg_warn = segment_lungs(pil, unet_model, (H, W), unet_threshold)
    lungs = mR | mL
    if seg_source_ok := (seg_source == "U-Net"):
        aR, aL = float(mR.sum()), float(mL.sum())
        ratio = aR / max(aL, 1.0)
        if min(aR, aL) / lungs.size < 0.02 or not (0.45 <= ratio <= 2.2):
            seg_warn = (f"Asymétrie pulmonaire anormale (D/G = {ratio:.2f}) : segmentation à vérifier visuellement")
    sigma_c = max(1.5, W * 0.0025)
    contours = {"D": mask_contours(mR, sigma_c), "G": mask_contours(mL, sigma_c)}

    # --- Grad-CAM recalé dans le repère de l'image ---
    cam224, p_pneu = compute_layercam(pil, grad_model, label)
    x0, y0, x1, y1 = _crop_box_of_fit(W, H)
    cam = np.zeros((H, W), np.float32)
    cam[y0:y1, x0:x1] = _resize_f(cam224, (x1 - x0, y1 - y0))
    cam = cv2.GaussianBlur(cam, (0, 0), max(2.0, W * 0.006))
    crop_mask = np.zeros((H, W), bool)
    crop_mask[y0:y1, x0:x1] = True

    inside = lungs & crop_mask
    seen = float(inside.sum()) / max(1, int(lungs.sum()))
    if not inside.any():
        raise ValueError("Aucune partie des poumons n'est dans la zone analysée par le classificateur.")
    vals = cam[inside]
    lo, hi = np.percentile(vals, 10), np.percentile(vals, 99.5)
    heat = np.clip((cam - lo) / max(hi - lo, 1e-6), 0, 1) ** 1.15
    soft_lungs = cv2.GaussianBlur(lungs.astype(np.float32), (0, 0), 1.2)
    heat = heat * soft_lungs * crop_mask

    # --- Zones : 2 poumons x 3 hauteurs ---
    zones, share = {}, np.zeros((2, 3), np.float32)
    area = np.zeros((2, 3), np.float32)
    total_lung_activation = float(heat[lungs].sum())
    for i, (key, m) in enumerate((("D", mR), ("G", mL))):
        rows = np.nonzero(m.any(1))[0]
        if rows.size:
            top, bot = int(rows.min()), int(rows.max()) + 1
            edges = np.linspace(top, bot, 4).round().astype(int)
        else:
            edges = np.array([0, 0, 0, 0], dtype=int)
        for j in range(3):
            y0, y1 = int(edges[j]), int(edges[j + 1])
            row_mask = np.zeros(H, dtype=bool)
            row_mask[y0:y1] = True
            z = m & row_mask[:, None]
            zones[(key, j)] = z
            zone_activation = float(heat[z].sum())
            share[i, j] = (100.0 * zone_activation / total_lung_activation
                           if total_lung_activation > 1e-8 else 0.0)
            area[i, j] = 100.0 * float(z.sum()) / max(1, int(lungs.sum()))
    zone_share_sum = float(share.sum())
    if total_lung_activation > 1e-8 and zone_share_sum > 0:
        share *= (100.0 / zone_share_sum)
    bi, bj = np.unravel_index(int(np.argmax(share)), share.shape)

    # --- Pic d'activation ---
    sm = cv2.GaussianBlur(heat, (0, 0), max(3.0, W * 0.012))
    py, px = np.unravel_index(int(np.argmax(sm)), sm.shape)
    extent = {k: 100.0 * float(((heat > 0.5) & m).sum()) / max(1, int(m.sum()))
              for k, m in (("D", mR), ("G", mL))}

    return dict(
        base=base, H=H, W=W, scale=scale,
        label=label, explained_class=label, conf=conf, p_pneu=p_pneu,
        class_scores={"NORMAL": p_normal, "PNEUMONIA": p_pneumonia},
        masks={"D": mR, "G": mL, "all": lungs}, contours=contours, unet_prob=uprob,
        segmentation_qc={
            "source": seg_source,
            "lung_coverage_pct": 100.0 * float(lungs.mean()),
            "right_area_pct": 100.0 * float(mR.mean()),
            "left_area_pct": 100.0 * float(mL.mean()),
            "right_left_ratio": float(mR.sum()) / max(float(mL.sum()), 1.0),
            "dice": None,
            "iou": None,
            "reference_mask_available": False,
        },
        seg_source=seg_source, seg_warn=seg_warn,
        heat=heat, crop_box=(x0, y0, x1, y1), seen=seen,
        zones=zones, share=share, zone_area=area, best=(("D", "G")[bi], int(bj), float(share[bi, bj])),
        peak=(int(px), int(py)), extent=extent,
        lung_area_pct={"D": 100.0 * mR.mean(), "G": 100.0 * mL.mean()},
    )


def summary_text(r: dict) -> str:
    side, j, s = r["best"]
    return f"{LUNG_NAMES[side]} · zone {ZONE_NAMES[j]} — {s:.1f} % de l’activation pulmonaire totale"


# ----------------------------------------------------------------------------
# Dessin
# ----------------------------------------------------------------------------
def _heat_rgba(h, a_max=0.9, floor=0.16, ramp=0.34):
    rgba = HEAT_CMAP(np.clip(h, 0, 1))
    rgba[..., 3] = _smoothstep((h - floor) / ramp) * a_max
    return rgba


def _glow(ax, xy, color, lw=1.6, progress=1.0, z=6):
    n = max(2, int(len(xy) * progress))
    xy = xy[:n]
    ax.plot(xy[:, 0], xy[:, 1], color=color, lw=lw * 3.2, alpha=0.16, solid_capstyle="round", zorder=z)
    ax.plot(xy[:, 0], xy[:, 1], color=color, lw=lw * 1.9, alpha=0.30, solid_capstyle="round", zorder=z)
    ax.plot(xy[:, 0], xy[:, 1], color=color, lw=lw, alpha=1.0, solid_capstyle="round", zorder=z + 1)


def _prep_axes(ax, r):
    ax.set_facecolor("#000000")
    ax.set_xlim(0, r["W"])
    ax.set_ylim(r["H"], 0)
    ax.set_aspect("equal")
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_color("#1d4d7a"); s.set_linewidth(1.2)


def _side_tags(ax, r, size=13):
    """D / G = côté du patient (convention radiologique)."""
    kw = dict(color="white", fontsize=size, fontweight="bold", va="top",
              path_effects=[pe.withStroke(linewidth=3, foreground="#000000")], zorder=12)
    ax.text(r["W"] * 0.025, r["H"] * 0.03, "D", ha="left", **kw)
    ax.text(r["W"] * 0.975, r["H"] * 0.03, "G", ha="right", **kw)


def _gray(ax, r, dim=1.0):
    ax.imshow(np.clip(r["base"] * dim, 0, 1), cmap="gray", vmin=0, vmax=1, interpolation="lanczos", zorder=1)


def draw_original(ax, r):
    _prep_axes(ax, r); _gray(ax, r); _side_tags(ax, r)


def draw_segmentation(ax, r, progress=1.0):
    _prep_axes(ax, r); _gray(ax, r, 0.92)
    for key, col in (("D", CYAN), ("G", VIOLET)):
        tint = np.zeros((r["H"], r["W"], 4), np.float32)
        tint[..., :3] = matplotlib.colors.to_rgb(col)
        tint[..., 3] = r["masks"][key] * 0.22 * progress
        ax.imshow(tint, zorder=3, interpolation="nearest")
        for c in r["contours"][key]:
            _glow(ax, c, col, 1.5, progress)
    _side_tags(ax, r)


def draw_heat_only(ax, r, alpha=1.0):
    _prep_axes(ax, r); _gray(ax, r, 0.45)
    rgba = _heat_rgba(r["heat"], 0.95, 0.08, 0.30)
    rgba[..., 3] *= alpha
    ax.imshow(rgba, zorder=3, interpolation="bilinear")
    for key in ("D", "G"):
        for c in r["contours"][key]:
            ax.plot(c[:, 0], c[:, 1], color="white", lw=0.8, alpha=0.5, zorder=6)
    _side_tags(ax, r)


def draw_hero(ax, r, seg_progress=1.0, heat_alpha=1.0, show_peak=True, label_size=1.0):
    """Fusion : radiographie + contours exacts des poumons + zones d'activation."""
    _prep_axes(ax, r); _gray(ax, r)
    if heat_alpha > 0:
        rgba = _heat_rgba(r["heat"])
        rgba[..., 3] *= heat_alpha
        ax.imshow(rgba, zorder=3, interpolation="bilinear")
        if heat_alpha > 0.6:
            for lvl, lw, a in ((0.55, 0.9, 0.55), (0.80, 1.5, 0.95)):
                cs = measure.find_contours(cv2.GaussianBlur(r["heat"], (0, 0), 2.0), lvl)
                for c in cs:
                    if len(c) > 25:
                        ax.plot(c[:, 1], c[:, 0], color="white", lw=lw, alpha=a * heat_alpha, zorder=5,
                                solid_capstyle="round")
    for key, col in (("D", CYAN), ("G", CYAN)):
        for c in r["contours"][key]:
            _glow(ax, c, col, 1.7, seg_progress)
    if show_peak and heat_alpha > 0.85 and r["label"] == "PNEUMONIA":
        px, py = r["peak"]
        rad = r["W"] * 0.028
        ax.add_patch(plt.Circle((px, py), rad, fill=False, ec="white", lw=2.2, zorder=9))
        ax.add_patch(plt.Circle((px, py), rad * 1.9, fill=False, ec="white", lw=1.0, ls=(0, (3, 3)), alpha=.8, zorder=9))
        for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            ax.plot([px + dx * rad * 1.2, px + dx * rad * 2.4], [py + dy * rad * 1.2, py + dy * rad * 2.4],
                    color="white", lw=1.6, zorder=9)
        side, j, s = r["best"]
        ax.text(px, py + rad * 3.3, "pic d'activation", color="white", fontsize=10.5 * label_size,
                fontweight="bold", ha="center", va="top", zorder=12,
                path_effects=[pe.withStroke(linewidth=3.2, foreground="#000000")])
    _side_tags(ax, r, 15 * label_size)


def draw_zone_map(ax, r, alpha=1.0):
    """Carte des 6 zones pulmonaires, teintées selon la part d'activation."""
    _prep_axes(ax, r); _gray(ax, r, 0.38)
    share = r["share"]
    vmax = max(float(share.max()), 1e-6)
    for i, key in enumerate(("D", "G")):
        for j in range(3):
            z = r["zones"][(key, j)]
            v = share[i, j] / vmax
            tint = np.zeros((r["H"], r["W"], 4), np.float32)
            tint[..., :3] = HEAT_CMAP(0.12 + 0.88 * v)[:3]
            tint[..., 3] = z * (0.30 + 0.52 * v) * alpha
            ax.imshow(tint, zorder=3, interpolation="nearest")
            ys, xs = np.nonzero(z)
            if len(xs):
                is_best = (key, j) == r["best"][:2]
                fs = float(np.clip((xs.max() - xs.min()) / r["W"] * 70, 8, 15)) + (2 if is_best else 0)
                ax.text(xs.mean(), ys.mean(), f"{share[i, j]:.0f}%", color="white",
                        fontsize=fs, fontweight="bold", ha="center", va="center",
                        zorder=10, alpha=alpha,
                        path_effects=[pe.withStroke(linewidth=3.4, foreground="#000000")])
    for key in ("D", "G"):
        for c in r["contours"][key]:
            _glow(ax, c, "white", 1.0, 1.0, z=8)
    for key in ("D", "G"):
        for j in (1, 2):
            z = r["zones"][(key, j)]
            ys, xs = np.nonzero(z)
            if len(ys):
                y = ys.min()
                row = np.nonzero(z[y])[0]
                ax.plot([row.min(), row.max()], [y, y], color="white", lw=0.9, ls=(0, (4, 3)), alpha=.7, zorder=9)
    _side_tags(ax, r)


# ----------------------------------------------------------------------------
# Figures prêtes à l'emploi
# ----------------------------------------------------------------------------
def _fig_to_pil(fig, dpi):
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=dpi, facecolor=fig.get_facecolor())
    plt.close(fig)
    buf.seek(0)
    return Image.open(buf).convert("RGB")


def figure_hero(r: dict, width_px: int = 1400) -> Image.Image:
    """Une seule image (fusion) — idéale pour la page de validation médicale."""
    ar = r["W"] / r["H"]
    w_in = 9.0
    fig = plt.figure(figsize=(w_in, w_in / ar + 0.9), facecolor=BG)
    ax = fig.add_axes([0.01, 0.01, 0.98, 0.88 * (w_in / ar) / (w_in / ar + 0.9)])
    draw_hero(ax, r, label_size=0.9)
    fig.text(0.015, 0.975, "Fusion U-Net + Grad-CAM", color=INK, fontsize=13, fontweight="bold", va="top")
    fig.text(0.015, 0.945, summary_text(r), color=GOLD, fontsize=10.5, va="top")
    return _fig_to_pil(fig, dpi=width_px / w_in)


def _gradient_bar(fig, rect):
    ax = fig.add_axes(rect)
    ax.imshow(np.linspace(0, 1, 256)[None, :], aspect="auto", cmap=HEAT_CMAP)
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)
    return ax


def figure_report(r: dict, meta: dict | None = None, width_px: int = 3200) -> Image.Image:
    """
    Planche de présentation 16:9 (hero + 4 vues + quantification).
    meta : {"patient": "...", "exam": "RA-0001", "date": "...", "age": .., "sex": ..}
    """
    meta = meta or {}
    W_IN, H_IN = 20.0, 11.25
    fig = plt.figure(figsize=(W_IN, H_IN), facecolor=BG)

    # ---------- En-tête ----------
    fig.text(0.03, 0.955, "PULMOVISION", color=INK, fontsize=31, fontweight="heavy", va="center")
    fig.text(0.187, 0.955, "AI", color=CYAN, fontsize=31, fontweight="heavy", va="center")
    fig.text(0.03, 0.918, "U-Net · LayerCAM / Grad-CAM · Aide expérimentale à la validation médicale",
             color=MUTED, fontsize=12.5, va="center")
    is_p = r["label"] == "PNEUMONIA"
    col = ALERT if is_p else GREEN
    fig.patches.append(matplotlib.patches.FancyBboxPatch(
        (0.665, 0.925), 0.305, 0.052, boxstyle="round,pad=0,rounding_size=0.012",
        transform=fig.transFigure, fc=col, ec="none", alpha=0.18))
    fig.patches.append(matplotlib.patches.FancyBboxPatch(
        (0.665, 0.925), 0.305, 0.052, boxstyle="round,pad=0,rounding_size=0.012",
        transform=fig.transFigure, fc="none", ec=col, lw=1.6))
    fig.text(0.68, 0.951, "Classe prédite : PNEUMONIA" if is_p else "Classe prédite : NORMAL", color="white",
             fontsize=16, fontweight="bold", va="center")
    fig.text(0.958, 0.951, f"Score {r['conf']:.3f}", color=col, fontsize=20, fontweight="heavy",
             va="center", ha="right")
    ref_parts = [
        f"Examen : {meta.get('exam')}" if meta.get("exam") else None,
        f"Patient : {meta.get('patient')}" if meta.get("patient") else None,
        f"{meta['age']} ans" if meta.get("age") else None,
        meta.get("sex") if meta.get("sex") else None,
        f"Date : {meta.get('date')}" if meta.get("date") else None,
    ]
    ref = " · ".join(x for x in ref_parts if x)
    fig.text(0.97, 0.905, ref or datetime.now().strftime("%d/%m/%Y %H:%M"),
             color=MUTED, fontsize=9.5, ha="right", va="center")
    fig.add_artist(plt.Line2D([0.03, 0.97], [0.893, 0.893], color="#1d4d7a", lw=1.1, transform=fig.transFigure))

    # ---------- Hero ----------
    hero_w, hero_h = 0.46, 0.745
    ax = fig.add_axes([0.03, 0.105, hero_w, hero_h])
    ax.set_anchor("NW")
    draw_hero(ax, r)
    fig.text(0.03, 0.858, "Fusion : contours pulmonaires exacts + zones d'activation du modèle",
             color=INK, fontsize=14, fontweight="bold", va="bottom")

    # ---------- Vues secondaires ----------
    pw, ph = 0.215, 0.29
    xs = (0.515, 0.755)
    ys_ = (0.555, 0.19)
    titles = [
        ("Radiographie originale", "contraste adapté (CLAHE), affichage seul"),
        ("Segmentation U-Net", f"D {r['lung_area_pct']['D']:.1f} %  ·  G {r['lung_area_pct']['G']:.1f} % de l'image"),
        (f"Grad-CAM — contribution à {r['label']}", "intensité relative, hors poumons masquée"),
        ("Répartition par zone", "part de l’activation intrapulmonaire, 6 zones · total 100 %"),
    ]
    drawers = [draw_original, draw_segmentation, draw_heat_only, draw_zone_map]
    for k in range(4):
        x, y = xs[k % 2], ys_[k // 2]
        a = fig.add_axes([x, y, pw, ph])
        a.set_anchor("N")
        drawers[k](a, r)
        fig.text(x, y + ph + 0.008, titles[k][0], color=INK, fontsize=13, fontweight="bold", va="bottom")
        fig.text(x, y - 0.010, titles[k][1], color=MUTED, fontsize=9.8, va="top")

    # ---------- Bandeau bas ----------
    _gradient_bar(fig, [0.03, 0.075, 0.18, 0.012])
    for t, xx in (("faible", 0.03), ("modérée", 0.105), ("forte", 0.185)):
        fig.text(xx, 0.060, t, color=MUTED, fontsize=9.5, va="top")
    fig.text(0.03, 0.107, "Activation du modèle (relative à cet examen)", color=INK, fontsize=10.5, va="center")

    side, j, s = r["best"]
    fig.text(0.245, 0.107, "Zone la plus activée", color=MUTED, fontsize=10.5, va="center")
    fig.text(0.245, 0.074, f"{LUNG_NAMES[side]} · {ZONE_NAMES[j]}", color=GOLD, fontsize=15, fontweight="bold", va="center")
    fig.text(0.245, 0.046, f"{s:.0f} % de l'activation  ·  étendue forte D {r['extent']['D']:.0f} % / G {r['extent']['G']:.0f} %",
             color=INK, fontsize=10.5, va="center")

    if r["seg_source"] != "U-Net":
        seg_txt, seg_col = "⚠ masque approximatif (U-Net indisponible)", GOLD
    elif r["seg_warn"]:
        seg_txt, seg_col = "⚠ segmentation à vérifier (asymétrie D/G)", GOLD
    else:
        seg_txt, seg_col = "Segmentation U-Net cohérente (2 poumons)", GREEN
    fig.text(0.515, 0.107, "Qualité de l'analyse", color=MUTED, fontsize=10.5, va="center")
    fig.text(0.515, 0.074, seg_txt, color=seg_col, fontsize=13,
             fontweight="bold", va="center")
    seen_txt = f"{r['seen'] * 100:.0f} % du champ pulmonaire analysé par le classificateur"
    fig.text(0.515, 0.046, seen_txt, color=INK if r["seen"] >= 0.95 else GOLD, fontsize=10.5, va="center")

    fig.text(0.755, 0.075,
             "Score du modèle non calibré — pas une probabilité clinique.\n"
             "Grad-CAM indique une contribution du modèle, pas une lésion.\n"
             "Latéralité à confirmer sur le marqueur original / DICOM.\n"
             "Validation par un radiologue indispensable.",
             color=MUTED, fontsize=9.0, va="center", linespacing=1.35)
    model_versions = " · ".join(
        f"{name} {meta[key]}" for name, key in
        (("VGG16", "vgg_version"), ("U-Net", "unet_version"))
        if meta.get(key)
    )
    if model_versions:
        fig.text(0.515, 0.018, f"Versions : {model_versions}",
                 color=MUTED, fontsize=8.5, va="center")
    return _fig_to_pil(fig, dpi=width_px / W_IN)


# ----------------------------------------------------------------------------
# Animation de révélation (LinkedIn / présentation)
# ----------------------------------------------------------------------------
def reveal_frames(r: dict, size=(1280, 720)) -> list[Image.Image]:
    """
    Séquence : radiographie -> contours qui se tracent -> Grad-CAM qui apparaît -> zones.
    Retourne des images PIL 16:9.
    """
    frames = []
    w_in, h_in = 12.8, 7.2
    dpi = size[0] / w_in

    def build(stage, t):
        fig = plt.figure(figsize=(w_in, h_in), facecolor=BG)
        ax = fig.add_axes([0.03, 0.06, 0.52, 0.80])
        seg_p = {0: 0.0, 1: t, 2: 1.0, 3: 1.0}[stage]
        heat_a = {0: 0.0, 1: 0.0, 2: t, 3: 1.0}[stage]
        draw_hero(ax, r, seg_progress=seg_p, heat_alpha=heat_a, label_size=0.85)
        fig.text(0.03, 0.945, "PULMOVISION", color=INK, fontsize=22, fontweight="heavy", va="center")
        fig.text(0.215, 0.945, "AI", color=CYAN, fontsize=22, fontweight="heavy", va="center")
        steps = [("1", "Radiographie importée"), ("2", "Poumons segmentés (U-Net)"),
                 ("3", "Zones d'activation (Grad-CAM)"), ("4", "Quantification par zone")]
        for k, (n, txt) in enumerate(steps):
            on = k <= stage
            y = 0.74 - k * 0.12
            fig.text(0.60, y, n, color=CYAN if on else "#31506f", fontsize=22, fontweight="heavy", va="center")
            fig.text(0.635, y, txt, color=INK if on else "#31506f", fontsize=14.5, va="center")
        if stage >= 3:
            fig.text(0.60, 0.22, summary_text(r), color=GOLD, fontsize=13, fontweight="bold", va="center", wrap=True)
            fig.text(0.60, 0.15, "Aide à la décision — validation médicale obligatoire", color=MUTED, fontsize=10.5, va="center")
        return _fig_to_pil(fig, dpi=dpi)

    plan = [(0, 1.0, 6), (1, None, 14), (2, None, 12), (3, 1.0, 16)]
    for stage, t, n in plan:
        for k in range(n):
            tt = 1.0 if t is not None else (k + 1) / n
            frames.append(build(stage, tt))
    return frames


def save_reveal_gif(r: dict, path: str, size=(960, 540), ms=90):
    fr = [f.resize(size, Image.Resampling.LANCZOS) for f in reveal_frames(r, (1280, 720))]
    fr[0].save(path, save_all=True, append_images=fr[1:], duration=ms, loop=0, optimize=True)
    return path


def save_reveal_mp4(r: dict, path: str, fps=10):
    """MP4 H.264 (nécessite ffmpeg) — format recommandé pour LinkedIn."""
    import subprocess, tempfile, os
    frames = reveal_frames(r, (1920, 1080))
    with tempfile.TemporaryDirectory() as d:
        for i, f in enumerate(frames):
            f.save(os.path.join(d, f"f{i:04d}.png"))
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", str(fps), "-i",
                        os.path.join(d, "f%04d.png"), "-c:v", "libx264", "-pix_fmt", "yuv420p",
                        "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2", path], check=True)
    return path

