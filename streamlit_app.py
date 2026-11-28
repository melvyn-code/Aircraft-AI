import base64
import io
import json
from pathlib import Path

import streamlit as st
import torch
from PIL import Image, ImageDraw, ImageFont, ImageOps
from torchvision import models, transforms
from ultralytics import YOLO


# ============================================================
# CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parent
MODELS_DIR = ROOT / "models"
YOLO_PATH = MODELS_DIR / "modele_detection_avions.pt"
CLASSIFIER_PATH = MODELS_DIR / "modele_classification_avions.pth"
CSS_PATH = ROOT / "static" / "style.css"

IMAGE_SIZE_DEFAULT = 224
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ============================================================
# PAGE ET STYLE
# ============================================================

st.set_page_config(
    page_title="Aircraft AI",
    page_icon="✈️",
    layout="wide",
    initial_sidebar_state="expanded",
)


def charger_css():
    """Charge le CSS local s'il est présent."""
    if CSS_PATH.exists():
        css = CSS_PATH.read_text(encoding="utf-8")
        st.markdown(f"<style>{css}</style>", unsafe_allow_html=True)


charger_css()


# ============================================================
# CHARGEMENT DES MODELES
# ============================================================

def extraire_categories(checkpoint):
    """Lit les noms de classes depuis les clés courantes du checkpoint."""
    for cle in ("categories", "classes", "class_names", "names"):
        categories = checkpoint.get(cle) if isinstance(checkpoint, dict) else None
        if categories:
            if isinstance(categories, dict):
                try:
                    return [categories[k] for k in sorted(categories, key=lambda x: int(x))]
                except (ValueError, TypeError):
                    return list(categories.values())
            return list(categories)

    raise ValueError(
        "Le checkpoint de classification ne contient pas les noms des classes "
        "(clé attendue : 'categories', 'classes', 'class_names' ou 'names')."
    )


def extraire_state_dict(checkpoint):
    """Récupère les poids du classifieur dans les formats de checkpoint usuels."""
    if not isinstance(checkpoint, dict):
        raise ValueError("Le fichier de classification doit contenir un checkpoint PyTorch.")

    for cle in ("model_state", "state_dict", "model_state_dict", "weights"):
        valeur = checkpoint.get(cle)
        if isinstance(valeur, dict):
            state_dict = valeur
            break
    else:
        # Si le checkpoint est directement un state_dict.
        state_dict = checkpoint

    # Retire le préfixe 'module.' si le modèle a été entraîné avec DataParallel.
    state_dict = {
        (cle[7:] if cle.startswith("module.") else cle): valeur
        for cle, valeur in state_dict.items()
        if isinstance(cle, str)
    }
    return state_dict


@st.cache_resource(show_spinner=False)
def charger_modeles():
    """Charge YOLO et le ResNet50 entraîné."""
    if not YOLO_PATH.exists():
        raise FileNotFoundError(f"Modèle YOLO introuvable : {YOLO_PATH}")
    if not CLASSIFIER_PATH.exists():
        raise FileNotFoundError(f"Modèle de classification introuvable : {CLASSIFIER_PATH}")

    modele_detection = YOLO(str(YOLO_PATH))

    # weights_only=False est nécessaire pour les checkpoints contenant des métadonnées.
    # N'utiliser que des fichiers .pth provenant d'une source de confiance.
    checkpoint = torch.load(
        CLASSIFIER_PATH,
        map_location="cpu",
        weights_only=False,
    )

    categories = extraire_categories(checkpoint)
    taille_image = int(
        checkpoint.get("taille_image", checkpoint.get("image_size", IMAGE_SIZE_DEFAULT))
    ) if isinstance(checkpoint, dict) else IMAGE_SIZE_DEFAULT

    modele_classification = models.resnet50(weights=None)
    modele_classification.fc = torch.nn.Linear(
        modele_classification.fc.in_features,
        len(categories),
    )

    state_dict = extraire_state_dict(checkpoint)
    modele_classification.load_state_dict(state_dict, strict=True)
    modele_classification.to(DEVICE)
    modele_classification.eval()

    preprocessing = transforms.Compose([
        transforms.Resize((taille_image, taille_image)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225],
        ),
    ])

    return modele_detection, modele_classification, categories, preprocessing


# ============================================================
# OUTILS IMAGE
# ============================================================

def obtenir_police(taille=18):
    try:
        return ImageFont.truetype("DejaVuSans.ttf", taille)
    except OSError:
        return ImageFont.load_default()


def analyser_image(
    image_pil,
    modele_detection,
    modele_classification,
    categories,
    preprocessing,
    seuil_detection,
):
    """Détecte les avions puis classe chaque boîte détectée."""
    image_originale = ImageOps.exif_transpose(image_pil).convert("RGB")
    image_annotee = image_originale.copy()
    dessin = ImageDraw.Draw(image_annotee)
    police = obtenir_police(18)

    largeur, hauteur = image_originale.size
    detections_json = []

    resultats = modele_detection.predict(
        source=image_originale,
        conf=seuil_detection,
        verbose=False,
    )

    for resultat in resultats:
        if resultat.boxes is None:
            continue

        for boite in resultat.boxes:
            coords = boite.xyxy[0].detach().cpu().tolist()
            x1, y1, x2, y2 = [int(round(v)) for v in coords]

            x1 = max(0, min(x1, largeur - 1))
            y1 = max(0, min(y1, hauteur - 1))
            x2 = max(x1 + 1, min(x2, largeur))
            y2 = max(y1 + 1, min(y2, hauteur))

            crop = image_originale.crop((x1, y1, x2, y2))
            if crop.width < 1 or crop.height < 1:
                continue

            entree = preprocessing(crop).unsqueeze(0).to(DEVICE)

            with torch.inference_mode():
                logits = modele_classification(entree)
                probabilites = torch.softmax(logits, dim=1)
                indice = int(torch.argmax(probabilites, dim=1).item())
                confiance_classification = float(probabilites[0, indice].item())

            classe = str(categories[indice])

            # Format JSON : class + coordinates, conservé comme demandé.
            detections_json.append({
                "class": classe,
                "coordinates": {
                    "xmin": x1,
                    "ymin": y1,
                    "xmax": x2,
                    "ymax": y2,
                },
            })

            couleur = (56, 248, 165)
            dessin.rectangle((x1, y1, x2, y2), outline=couleur, width=3)

            texte = f"{classe} ({confiance_classification:.0%})"
            bbox_texte = dessin.textbbox((x1, y1), texte, font=police)
            largeur_texte = bbox_texte[2] - bbox_texte[0]
            hauteur_texte = bbox_texte[3] - bbox_texte[1]
            haut_texte = max(0, y1 - hauteur_texte - 8)

            dessin.rectangle(
                (x1, haut_texte, x1 + largeur_texte + 10, y1),
                fill=couleur,
            )
            dessin.text(
                (x1 + 5, haut_texte + 2),
                texte,
                fill=(7, 20, 38),
                font=police,
            )

    return image_annotee, detections_json


def encoder_image_base64(image_pil):
    """Encode l'image annotée en JPEG Base64 pour l'export JSON."""
    buffer = io.BytesIO()
    image_pil.save(buffer, format="JPEG", quality=95, optimize=True)
    return base64.b64encode(buffer.getvalue()).decode("utf-8")


def encoder_image_png(image_pil):
    buffer = io.BytesIO()
    image_pil.save(buffer, format="PNG")
    return buffer.getvalue()


# ============================================================
# SESSION STREAMLIT
# ============================================================

if "resultats_json" not in st.session_state:
    st.session_state.resultats_json = {}

if "images_analysees" not in st.session_state:
    st.session_state.images_analysees = {}

if "images_originales" not in st.session_state:
    st.session_state.images_originales = {}


# ============================================================
# ENTETE
# ============================================================

st.markdown(
    """
    <div class="hero">
        <div class="hero-tag">INTELLIGENCE ARTIFICIELLE · AÉRONAUTIQUE</div>
        <h1>Aircraft <span>AI</span></h1>
        <p>Détection et classification intelligente d'aéronefs</p>
    </div>
    """,
    unsafe_allow_html=True,
)

st.markdown(
    """
    <div class="info-card">
        Importez vos images, détectez les avions et exportez les résultats
        avec l'image annotée directement intégrée au fichier JSON.
    </div>
    """,
    unsafe_allow_html=True,
)


# ============================================================
# PARAMETRES ET CHARGEMENT
# ============================================================

with st.sidebar:
    st.markdown("## ⚙️ Paramètres")
    seuil = st.slider(
        "Seuil de détection YOLO",
        min_value=0.05,
        max_value=0.95,
        value=0.25,
        step=0.05,
    )
    st.caption("Un seuil plus élevé réduit les détections moins sûres.")

    st.markdown("---")
    st.markdown("### 📦 Modèles")
    st.caption("YOLO : détection des avions")
    st.caption("ResNet50 : classification des aéronefs")
    st.caption(f"Appareil : {DEVICE}")

try:
    with st.spinner("Chargement des modèles IA..."):
        (
            modele_detection,
            modele_classification,
            categories,
            preprocessing,
        ) = charger_modeles()
    modeles_ok = True
except Exception as erreur:
    modeles_ok = False
    st.error("Impossible de charger les modèles IA.")
    st.code(f"{type(erreur).__name__}: {erreur}")
    st.info(
        "Vérifiez que les deux poids sont présents dans le dossier 'models' "
        "et que le checkpoint de classification contient les catégories et les poids ResNet50."
    )


# ============================================================
# IMPORT ET ANALYSE DES IMAGES
# ============================================================

st.markdown(
    '<div class="section-heading">01 · Importer des images</div>',
    unsafe_allow_html=True,
)

fichiers_images = st.file_uploader(
    "Sélectionnez une ou plusieurs images",
    type=["jpg", "jpeg", "png", "webp"],
    accept_multiple_files=True,
    help="Formats acceptés : JPG, JPEG, PNG et WEBP.",
)

if fichiers_images:
    st.success(f"{len(fichiers_images)} image(s) sélectionnée(s).")

    for fichier in fichiers_images:
        # Identifiant stable pour éviter les collisions de noms identiques.
        contenu = fichier.getvalue()
        identifiant = f"{fichier.name}_{base64.b16encode(contenu[:64]).decode('ascii')}_{len(contenu)}"

        try:
            image_originale = ImageOps.exif_transpose(
                Image.open(io.BytesIO(contenu))
            ).convert("RGB")
        except Exception:
            st.warning(f"Le fichier {fichier.name} n'est pas une image valide.")
            continue

        st.markdown(f"### 🖼️ {fichier.name}")
        col1, col2 = st.columns(2)

        with col1:
            st.image(
                image_originale,
                caption="Image originale",
                use_container_width=True,
            )

        with col2:
            image_bytes = st.session_state.images_analysees.get(identifiant)
            if image_bytes:
                st.image(
                    Image.open(io.BytesIO(image_bytes)),
                    caption="Dernière image analysée",
                    use_container_width=True,
                )
            else:
                st.info("Cette image n'a pas encore été analysée.")

        if modeles_ok and st.button(
            f"🔍 Analyser {fichier.name}",
            key=f"analyse_{identifiant}",
            use_container_width=True,
        ):
            try:
                with st.spinner(f"Analyse de {fichier.name}..."):
                    image_annotee, detections = analyser_image(
                        image_originale,
                        modele_detection,
                        modele_classification,
                        categories,
                        preprocessing,
                        seuil,
                    )

                    image_base64 = encoder_image_base64(image_annotee)

                    # Export demandé : nom d'image -> liste.
                    # Premier élément = image annotée en Base64.
                    st.session_state.resultats_json[fichier.name] = [
                        {"image": image_base64},
                        *detections,
                    ]

                    st.session_state.images_analysees[identifiant] = (
                        encoder_image_png(image_annotee)
                    )
                    st.session_state.images_originales[identifiant] = (
                        encoder_image_png(image_originale)
                    )

                st.success(
                    f"Analyse terminée : {len(detections)} avion(s) détecté(s)."
                )
                st.rerun()
            except Exception as erreur:
                st.error(f"Erreur pendant l'analyse de {fichier.name}")
                st.code(f"{type(erreur).__name__}: {erreur}")


# ============================================================
# RESULTATS ET TELECHARGEMENTS
# ============================================================

if st.session_state.resultats_json:
    st.markdown(
        '<div class="section-heading">02 · Résultats analysés</div>',
        unsafe_allow_html=True,
    )

    for nom_fichier, elements in st.session_state.resultats_json.items():
        detections = [
            element for element in elements
            if isinstance(element, dict)
            and "class" in element
            and "coordinates" in element
        ]

        with st.expander(
            f"✈️ {nom_fichier} — {len(detections)} avion(s)",
            expanded=True,
        ):
            # On recherche l'image de la session correspondant au nom.
            image_bytes = None
            for identifiant, contenu_image in st.session_state.images_analysees.items():
                if identifiant.startswith(f"{nom_fichier}_"):
                    image_bytes = contenu_image
                    break

            if image_bytes:
                image_annotee = Image.open(io.BytesIO(image_bytes)).convert("RGB")
                st.image(
                    image_annotee,
                    caption="Image analysée avec annotations",
                    use_container_width=True,
                )

                nom_sans_extension = Path(nom_fichier).stem
                col_png, col_jpg = st.columns(2)

                with col_png:
                    st.download_button(
                        "📷 Télécharger en PNG",
                        data=image_bytes,
                        file_name=f"{nom_sans_extension}_analyse.png",
                        mime="image/png",
                        key=f"png_{nom_fichier}",
                        use_container_width=True,
                    )

                with col_jpg:
                    buffer_jpg = io.BytesIO()
                    image_annotee.save(buffer_jpg, format="JPEG", quality=95)
                    st.download_button(
                        "📷 Télécharger en JPG",
                        data=buffer_jpg.getvalue(),
                        file_name=f"{nom_sans_extension}_analyse.jpg",
                        mime="image/jpeg",
                        key=f"jpg_{nom_fichier}",
                        use_container_width=True,
                    )

            st.json(detections)


# ============================================================
# EXPORT JSON
# ============================================================

if st.session_state.resultats_json:
    st.markdown(
        '<div class="section-heading">03 · Exporter les données</div>',
        unsafe_allow_html=True,
    )

    json_bytes = json.dumps(
        st.session_state.resultats_json,
        indent=2,
        ensure_ascii=False,
    ).encode("utf-8")

    st.download_button(
        label="📄 Télécharger tous les résultats JSON",
        data=json_bytes,
        file_name="resultats_aircraft_ai.json",
        mime="application/json",
        use_container_width=True,
    )

    st.caption(
        "Le JSON contient l'image annotée encodée en Base64, suivie des "
        "détections avec leurs classes et coordonnées."
    )

    if st.button("🗑️ Effacer les résultats de cette session"):
        st.session_state.resultats_json = {}
        st.session_state.images_analysees = {}
        st.session_state.images_originales = {}
        st.rerun()


# ============================================================
# FOOTER
# ============================================================

st.markdown("---")
st.markdown("Aircraft **AI** · Détection intelligente d'aéronefs")
st.caption("Powered by Python · YOLO · ResNet50 · Streamlit")
