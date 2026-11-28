
import base64
import io
import json
import zipfile
from pathlib import Path, PurePosixPath

import streamlit as st
import torch
from PIL import Image, ImageDraw, ImageFont, UnidentifiedImageError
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

# Limite demandée : 9 000 images par archive ZIP
MAX_IMAGES_PAR_ZIP = 9000

# Limite de sécurité pour chaque image extraite du ZIP
MAX_IMAGE_BYTES = 25 * 1024 * 1024

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

EXTENSIONS_IMAGES = {".jpg", ".jpeg", ".png", ".webp"}


# ============================================================
# CONFIGURATION STREAMLIT
# ============================================================

st.set_page_config(
    page_title="Aircraft AI",
    page_icon="✈️",
    layout="wide",
    initial_sidebar_state="expanded"
)


def charger_css():
    if CSS_PATH.exists():
        st.markdown(
            f"<style>{CSS_PATH.read_text(encoding='utf-8')}</style>",
            unsafe_allow_html=True
        )


charger_css()


# ============================================================
# CHARGEMENT DES MODELES
# ============================================================

@st.cache_resource
def charger_modeles():
    if not YOLO_PATH.exists():
        raise FileNotFoundError(
            f"Modèle YOLO introuvable : {YOLO_PATH}"
        )

    if not CLASSIFIER_PATH.exists():
        raise FileNotFoundError(
            f"Modèle de classification introuvable : {CLASSIFIER_PATH}"
        )

    modele_detection = YOLO(str(YOLO_PATH))

    checkpoint = torch.load(
        CLASSIFIER_PATH,
        map_location=DEVICE,
        weights_only=False
    )

    categories = checkpoint.get("categories")

    if not categories:
        raise ValueError(
            "Le checkpoint ne contient pas la clé 'categories'."
        )

    taille_image = int(
        checkpoint.get("taille_image", IMAGE_SIZE_DEFAULT)
    )

    if isinstance(categories, dict):
        try:
            categories = [
                categories[k]
                for k in sorted(categories, key=lambda x: int(x))
            ]
        except (ValueError, TypeError):
            categories = list(categories.values())
    else:
        categories = list(categories)

    modele_classification = models.resnet50(weights=None)

    modele_classification.fc = torch.nn.Linear(
        modele_classification.fc.in_features,
        len(categories)
    )

    state_dict = checkpoint.get("model_state", checkpoint)

    modele_classification.load_state_dict(state_dict)
    modele_classification.to(DEVICE)
    modele_classification.eval()

    preprocessing = transforms.Compose([
        transforms.Resize((taille_image, taille_image)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        )
    ])

    return (
        modele_detection,
        modele_classification,
        categories,
        preprocessing
    )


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
    seuil_detection
):
    image_originale = image_pil.convert("RGB")
    image_annotee = image_originale.copy()

    dessin = ImageDraw.Draw(image_annotee)
    police = obtenir_police(18)

    largeur, hauteur = image_originale.size
    detections_json = []

    resultats = modele_detection.predict(
        source=image_originale,
        conf=seuil_detection,
        verbose=False
    )

    for resultat in resultats:
        if resultat.boxes is None:
            continue

        for boite in resultat.boxes:
            coords = boite.xyxy[0].tolist()

            x1, y1, x2, y2 = [
                int(round(v)) for v in coords
            ]

            x1 = max(0, min(x1, largeur - 1))
            y1 = max(0, min(y1, hauteur - 1))
            x2 = max(x1 + 1, min(x2, largeur))
            y2 = max(y1 + 1, min(y2, hauteur))

            crop = image_originale.crop(
                (x1, y1, x2, y2)
            )

            if crop.width == 0 or crop.height == 0:
                continue

            entree = preprocessing(crop).unsqueeze(0).to(DEVICE)

            with torch.no_grad():
                logits = modele_classification(entree)
                indice = int(
                    torch.argmax(logits, dim=1).item()
                )

            classe = str(categories[indice])

            detections_json.append({
                "class": classe,
                "coordinates": {
                    "xmin": x1,
                    "ymin": y1,
                    "xmax": x2,
                    "ymax": y2
                }
            })

            couleur = (56, 248, 165)

            dessin.rectangle(
                (x1, y1, x2, y2),
                outline=couleur,
                width=3
            )

            bbox_texte = dessin.textbbox(
                (x1, y1),
                classe,
                font=police
            )

            largeur_texte = bbox_texte[2] - bbox_texte[0]
            hauteur_texte = bbox_texte[3] - bbox_texte[1]

            haut_texte = max(
                0,
                y1 - hauteur_texte - 8
            )

            dessin.rectangle(
                (
                    x1,
                    haut_texte,
                    x1 + largeur_texte + 10,
                    y1
                ),
                fill=couleur
            )

            dessin.text(
                (x1 + 5, haut_texte + 2),
                classe,
                fill=(7, 20, 38),
                font=police
            )

    return image_annotee, detections_json


# ============================================================
# IMPORT DES IMAGES DEPUIS UN ZIP
# ============================================================

def extraire_images_zip(fichier_zip):
    images = []

    try:
        archive = zipfile.ZipFile(
            io.BytesIO(fichier_zip.getvalue())
        )
    except zipfile.BadZipFile:
        raise ValueError(
            f"Le fichier {fichier_zip.name} n'est pas un ZIP valide."
        )

    with archive:
        fichiers = [
            info for info in archive.infolist()
            if not info.is_dir()
            and PurePosixPath(info.filename).suffix.lower()
            in EXTENSIONS_IMAGES
        ]

        if len(fichiers) > MAX_IMAGES_PAR_ZIP:
            raise ValueError(
                f"{fichier_zip.name} contient {len(fichiers)} images. "
                f"La limite est de {MAX_IMAGES_PAR_ZIP} images par ZIP."
            )

        for info in fichiers:
            if info.file_size > MAX_IMAGE_BYTES:
                st.warning(
                    f"Image ignorée : {info.filename} "
                    f"(plus de 25 Mo décompressés)."
                )
                continue

            try:
                contenu = archive.read(info)
            except Exception:
                st.warning(
                    f"Impossible de lire : {info.filename}"
                )
                continue

            if not contenu:
                continue

            # Préserver le chemin interne pour éviter les noms identiques.
            nom_image = (
                f"{Path(fichier_zip.name).stem}/"
                f"{info.filename}"
            )

            images.append({
                "name": nom_image,
                "data": contenu
            })

    return images


# ============================================================
# IMPORT DES IMAGES INDIVIDUELLES
# ============================================================

def charger_images_selectionnees(
    fichiers_images,
    fichiers_zip
):
    images = []

    # Images importées individuellement
    for fichier in fichiers_images or []:
        images.append({
            "name": fichier.name,
            "data": fichier.getvalue()
        })

    # Images contenues dans les ZIP
    for fichier_zip in fichiers_zip or []:
        try:
            images_zip = extraire_images_zip(fichier_zip)
            images.extend(images_zip)

            st.success(
                f"{fichier_zip.name} : "
                f"{len(images_zip)} image(s) importée(s)."
            )

        except ValueError as erreur:
            st.error(str(erreur))

    return images


# ============================================================
# SESSION STREAMLIT
# ============================================================

if "resultats_json" not in st.session_state:
    st.session_state.resultats_json = {}

if "zip_resultats" not in st.session_state:
    st.session_state.zip_resultats = None

if "images_analysees" not in st.session_state:
    st.session_state.images_analysees = {}


# ============================================================
# ENTETE
# ============================================================

st.markdown("""
<div class="hero">
    <div class="hero-tag">
        INTELLIGENCE ARTIFICIELLE · AÉRONAUTIQUE
    </div>
    <h1>Aircraft <span>AI</span></h1>
    <p>Détection et classification intelligente d'aéronefs</p>
</div>
""", unsafe_allow_html=True)

st.markdown("""
<div class="info-card">
    Importez vos images individuellement ou dans un fichier ZIP.
    Aircraft AI détecte les avions, les classe et prépare
    les images annotées pour le téléchargement.
</div>
""", unsafe_allow_html=True)


# ============================================================
# PARAMETRES
# ============================================================

with st.sidebar:
    st.markdown("## ⚙️ Paramètres")

    seuil = st.slider(
        "Seuil de détection YOLO",
        min_value=0.05,
        max_value=0.95,
        value=0.25,
        step=0.05
    )

    st.caption(
        "Un seuil plus élevé réduit les détections moins sûres."
    )

    st.markdown("---")
    st.markdown("### 📦 Modèles")
    st.caption("YOLO : détection des avions")
    st.caption("ResNet50 : classification des aéronefs")

    st.markdown("---")
    st.markdown("### ZIP")
    st.caption(
        f"Maximum : {MAX_IMAGES_PAR_ZIP:,} images par ZIP."
        .replace(",", " ")
    )


# ============================================================
# CHARGEMENT DES MODELES
# ============================================================

try:
    with st.spinner("Chargement des modèles IA..."):
        (
            modele_detection,
            modele_classification,
            categories,
            preprocessing
        ) = charger_modeles()

    modeles_ok = True

except Exception as erreur:
    modeles_ok = False

    st.error("Impossible de charger les modèles IA.")
    st.code(str(erreur))

    st.info(
        "Vérifiez que les deux fichiers de poids sont présents "
        "dans le dossier models."
    )


# ============================================================
# IMPORT DES FICHIERS
# ============================================================

st.markdown(
    '<div class="section-heading">01 · Importer des images</div>',
    unsafe_allow_html=True
)

col_images, col_zip = st.columns(2)

with col_images:
    fichiers_images = st.file_uploader(
        "Images individuelles",
        type=["jpg", "jpeg", "png", "webp"],
        accept_multiple_files=True,
        key="upload_images",
        help="JPG, JPEG, PNG ou WEBP."
    )

with col_zip:
    fichiers_zip = st.file_uploader(
        "Fichiers ZIP contenant des images",
        type=["zip"],
        accept_multiple_files=True,
        key="upload_zip",
        help=(
            "Chaque ZIP peut contenir jusqu'à "
            "9 000 images JPG, JPEG, PNG ou WEBP."
        )
    )


# ============================================================
# PREPARATION DES IMAGES
# ============================================================

images_a_analyser = charger_images_selectionnees(
    fichiers_images,
    fichiers_zip
)

if images_a_analyser:
    st.success(
        f"{len(images_a_analyser):,} image(s) prête(s) à analyser."
        .replace(",", " ")
    )

    if len(images_a_analyser) > MAX_IMAGES_PAR_ZIP:
        st.warning(
            "Tu as importé plus de 9 000 images au total. "
            "La limite de 9 000 s'applique à chaque ZIP séparément."
        )

    st.caption(
        "Les fichiers non reconnus comme images seront ignorés "
        "pendant l'analyse."
    )


# ============================================================
# ANALYSE EN LOT
# ============================================================

if images_a_analyser and modeles_ok:
    st.markdown(
        '<div class="section-heading">02 · Lancer l’analyse</div>',
        unsafe_allow_html=True
    )

    if st.button(
        "🚀 Analyser toutes les images",
        type="primary",
        use_container_width=True
    ):
        resultats_json = {}
        images_analysees = {}

        buffer_zip = io.BytesIO()

        nombre_total = len(images_a_analyser)
        nombre_reussi = 0
        nombre_erreur = 0

        barre = st.progress(0)
        texte_progression = st.empty()

        with zipfile.ZipFile(
            buffer_zip,
            mode="w",
            compression=zipfile.ZIP_DEFLATED
        ) as zip_sortie:

            for index, fichier in enumerate(
                images_a_analyser,
                start=1
            ):
                nom_fichier = fichier["name"]
                contenu = fichier["data"]

                texte_progression.text(
                    f"Analyse {index}/{nombre_total} : "
                    f"{nom_fichier}"
                )

                try:
                    image_originale = Image.open(
                        io.BytesIO(contenu)
                    ).convert("RGB")

                    image_annotee, detections = analyser_image(
                        image_originale,
                        modele_detection,
                        modele_classification,
                        categories,
                        preprocessing,
                        seuil
                    )

                    # Image annotée en JPEG pour le JSON
                    buffer_jpg = io.BytesIO()

                    image_annotee.save(
                        buffer_jpg,
                        format="JPEG",
                        quality=90
                    )

                    image_jpg = buffer_jpg.getvalue()

                    image_base64 = base64.b64encode(
                        image_jpg
                    ).decode("utf-8")

                    # Format JSON compatible avec l'ancien projet
                    resultats_json[nom_fichier] = [
                        {"image": image_base64},
                        *detections
                    ]

                    # Image annotée en PNG dans le ZIP de résultats
                    buffer_png = io.BytesIO()

                    image_annotee.save(
                        buffer_png,
                        format="PNG"
                    )

                    image_png = buffer_png.getvalue()

                    nom_sortie = (
                        Path(nom_fichier).stem
                        + "_analyse.png"
                    )

                    zip_sortie.writestr(
                        nom_sortie,
                        image_png
                    )

                    images_analysees[nom_fichier] = image_png

                    nombre_reussi += 1

                except (
                    UnidentifiedImageError,
                    OSError,
                    ValueError
                ) as erreur:
                    nombre_erreur += 1

                    st.warning(
                        f"Image ignorée : {nom_fichier} "
                        f"({erreur})"
                    )

                except Exception as erreur:
                    nombre_erreur += 1

                    st.warning(
                        f"Erreur avec {nom_fichier} : {erreur}"
                    )

                barre.progress(index / nombre_total)

            # Ajouter le JSON global au ZIP de sortie
            json_bytes = json.dumps(
                resultats_json,
                indent=2,
                ensure_ascii=False
            ).encode("utf-8")

            zip_sortie.writestr(
                "resultats_aircraft_ai.json",
                json_bytes
            )

        st.session_state.resultats_json = resultats_json
        st.session_state.images_analysees = images_analysees
        st.session_state.zip_resultats = buffer_zip.getvalue()

        barre.progress(1.0)

        texte_progression.text(
            f"Terminé : {nombre_reussi} image(s) analysée(s), "
            f"{nombre_erreur} erreur(s)."
        )

        st.success(
            f"Analyse terminée ! {nombre_reussi} image(s) traitée(s)."
        )


# ============================================================
# AFFICHAGE DES RESULTATS
# ============================================================

if st.session_state.resultats_json:
    st.markdown(
        '<div class="section-heading">03 · Résultats analysés</div>',
        unsafe_allow_html=True
    )

    st.write(
        f"Nombre d'images analysées : "
        f"{len(st.session_state.resultats_json)}"
    )

    for nom_fichier, elements in (
        st.session_state.resultats_json.items()
    ):
        detections = [
            element
            for element in elements
            if "class" in element and "coordinates" in element
        ]

        with st.expander(
            f"✈️ {nom_fichier} — "
            f"{len(detections)} avion(s)",
            expanded=False
        ):
            image_bytes = (
                st.session_state.images_analysees.get(
                    nom_fichier
                )
            )

            if image_bytes:
                st.image(
                    image_bytes,
                    caption="Image annotée",
                    use_container_width=True
                )

            st.json(detections)


# ============================================================
# TELECHARGEMENTS
# ============================================================

if st.session_state.resultats_json:
    st.markdown(
        '<div class="section-heading">04 · Télécharger les résultats</div>',
        unsafe_allow_html=True
    )

    col_zip_resultat, col_json_resultat = st.columns(2)

    with col_zip_resultat:
        if st.session_state.zip_resultats:
            st.download_button(
                label="📦 Télécharger les images annotées (ZIP)",
                data=st.session_state.zip_resultats,
                file_name="Aircraft_AI_images_analysees.zip",
                mime="application/zip",
                use_container_width=True
            )

    with col_json_resultat:
        json_bytes = json.dumps(
            st.session_state.resultats_json,
            indent=2,
            ensure_ascii=False
        ).encode("utf-8")

        st.download_button(
            label="📄 Télécharger les résultats JSON",
            data=json_bytes,
            file_name="resultats_aircraft_ai.json",
            mime="application/json",
            use_container_width=True
        )

    st.caption(
        "Le JSON contient l'image annotée encodée en Base64, "
        "suivie des classes et coordonnées des avions détectés."
    )


# ============================================================
# FOOTER
# ============================================================

st.markdown("---")
st.markdown(
    "Aircraft **AI** · Détection intelligente d'aéronefs"
)
st.caption(
    "Powered by Python · YOLO · ResNet50 · Streamlit"
)
