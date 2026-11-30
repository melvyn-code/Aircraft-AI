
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

# Limite de 9 000 images par archive ZIP
MAX_IMAGES_PAR_ZIP = 9000

# Extensions d'images prises en charge
EXTENSIONS_IMAGES = {
    ".jpg",
    ".jpeg",
    ".png",
    ".webp"
}

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


# ============================================================
# CONFIGURATION STREAMLIT
# ============================================================

st.set_page_config(
    page_title="Aircraft AI",
    page_icon="✈️",
    layout="wide",
    initial_sidebar_state="expanded"
)


# ============================================================
# CSS
# ============================================================

def charger_css():
    if CSS_PATH.exists():
        css = CSS_PATH.read_text(encoding="utf-8")

        st.markdown(
            f"<style>{css}</style>",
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
            f"Modèle de classification introuvable : "
            f"{CLASSIFIER_PATH}"
        )

    # Chargement du modèle de détection
    modele_detection = YOLO(str(YOLO_PATH))

    # Chargement du modèle de classification
    checkpoint = torch.load(
        CLASSIFIER_PATH,
        map_location=DEVICE,
        weights_only=False
    )

    categories = checkpoint.get("categories")

    if not categories:
        raise ValueError(
            "Le checkpoint ne contient pas la clé "
            "'categories'."
        )

    taille_image = int(
        checkpoint.get(
            "taille_image",
            IMAGE_SIZE_DEFAULT
        )
    )

    # Conversion des catégories si elles sont stockées
    # sous forme de dictionnaire
    if isinstance(categories, dict):

        try:
            categories = [
                categories[k]
                for k in sorted(
                    categories,
                    key=lambda x: int(x)
                )
            ]

        except (ValueError, TypeError):
            categories = list(categories.values())

    else:
        categories = list(categories)

    # Création du ResNet50
    modele_classification = models.resnet50(
        weights=None
    )

    modele_classification.fc = torch.nn.Linear(
        modele_classification.fc.in_features,
        len(categories)
    )

    # Chargement des poids
    state_dict = checkpoint.get(
        "model_state",
        checkpoint
    )

    modele_classification.load_state_dict(
        state_dict
    )

    modele_classification.to(DEVICE)
    modele_classification.eval()

    # Prétraitement des images
    preprocessing = transforms.Compose([
        transforms.Resize(
            (taille_image, taille_image)
        ),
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
# POLICE
# ============================================================

def obtenir_police(taille=18):

    try:
        return ImageFont.truetype(
            "DejaVuSans.ttf",
            taille
        )

    except OSError:
        return ImageFont.load_default()


# ============================================================
# DETECTION ET CLASSIFICATION
# ============================================================

def analyser_image(
    image_pil,
    modele_detection,
    modele_classification,
    categories,
    preprocessing,
    seuil_detection
):
    """
    Détecte les avions avec YOLO puis les classe avec ResNet50.

    Le label affiché contient :
    - la classe prédite ;
    - la confiance de classification ResNet50 ;
    - la confiance de détection YOLO.

    Les scores sont des confiances du modèle, pas des garanties
    de probabilité de justesse.
    """
    image_originale = image_pil.convert("RGB")
    image_annotee = image_originale.copy()

    dessin = ImageDraw.Draw(image_annotee)
    police = obtenir_police(18)

    largeur, hauteur = image_originale.size
    detections_json = []

    # Détection YOLO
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

            # Sécuriser les coordonnées dans l'image
            x1 = max(0, min(x1, largeur - 1))
            y1 = max(0, min(y1, hauteur - 1))
            x2 = max(x1 + 1, min(x2, largeur))
            y2 = max(y1 + 1, min(y2, hauteur))

            # Confiance de détection YOLO (0 à 1)
            confiance_detection = float(
                boite.conf[0].item()
            )

            # Découper l'avion détecté
            crop = image_originale.crop(
                (x1, y1, x2, y2)
            )

            if crop.width <= 0 or crop.height <= 0:
                continue

            # Préparation pour ResNet50
            entree = preprocessing(
                crop
            ).unsqueeze(0).to(DEVICE)

            # Classification et calcul des probabilités
            with torch.no_grad():
                logits = modele_classification(entree)
                probabilites = torch.softmax(logits, dim=1)

                confiance_tensor, indice_tensor = torch.max(
                    probabilites,
                    dim=1
                )

                indice = int(indice_tensor.item())
                confiance_classification = float(
                    confiance_tensor.item()
                )

            classe = str(categories[indice])

            pourcentage_classification = (
                confiance_classification * 100
            )
            pourcentage_detection = (
                confiance_detection * 100
            )

            # Étiquette visible au-dessus du rectangle
            label = (
                f"{classe} | "
                f"Classe {pourcentage_classification:.1f}% | "
                f"Détection {pourcentage_detection:.1f}%"
            )

            # Enregistrer les scores et les coordonnées dans le JSON
            detections_json.append({
                "class": classe,
                "confidence_classification": round(
                    confiance_classification, 6
                ),
                "confidence_detection": round(
                    confiance_detection, 6
                ),
                "coordinates": {
                    "xmin": x1,
                    "ymin": y1,
                    "xmax": x2,
                    "ymax": y2
                }
            })

            couleur = (56, 248, 165)

            # Rectangle de détection
            dessin.rectangle(
                (x1, y1, x2, y2),
                outline=couleur,
                width=3
            )

            # Dimensions réelles du texte
            bbox_texte = dessin.textbbox(
                (0, 0),
                label,
                font=police
            )
            largeur_texte = bbox_texte[2] - bbox_texte[0]
            hauteur_texte = bbox_texte[3] - bbox_texte[1]

            marge = 5
            hauteur_fond = hauteur_texte + marge * 2
            largeur_fond = largeur_texte + marge * 2

            # Positionner le label au-dessus de la boîte,
            # ou à l'intérieur si le haut de l'image est atteint.
            haut_texte = y1 - hauteur_fond
            if haut_texte < 0:
                haut_texte = y1

            dessin.rectangle(
                (
                    x1,
                    haut_texte,
                    min(largeur, x1 + largeur_fond),
                    min(hauteur, haut_texte + hauteur_fond)
                ),
                fill=couleur
            )

            dessin.text(
                (x1 + marge, haut_texte + marge),
                label,
                fill=(7, 20, 38),
                font=police
            )

    return image_annotee, detections_json


# ============================================================
# OUVERTURE D'UNE IMAGE
# ============================================================

def ouvrir_image(contenu):

    with Image.open(
        io.BytesIO(contenu)
    ) as image:

        image.load()

        return image.convert("RGB")


# ============================================================
# NOM DE FICHIER UNIQUE
# ============================================================

def nom_unique(nom, noms_utilises):

    candidat = nom
    compteur = 2

    while candidat in noms_utilises:

        chemin = Path(nom)

        candidat = (
            f"{chemin.stem}_{compteur}"
            f"{chemin.suffix}"
        )

        compteur += 1

    noms_utilises.add(candidat)

    return candidat


# ============================================================
# TRAITEMENT D'UNE IMAGE
# ============================================================

def traiter_image(
    contenu,
    nom_image,
    modele_detection,
    modele_classification,
    categories,
    preprocessing,
    seuil,
    zip_sortie,
    resultats_json,
    apercus,
    noms_utilises
):

    try:

        image_originale = ouvrir_image(
            contenu
        )

        image_annotee, detections = analyser_image(
            image_originale,
            modele_detection,
            modele_classification,
            categories,
            preprocessing,
            seuil
        )

        # Image annotée en PNG
        buffer_png = io.BytesIO()

        image_annotee.save(
            buffer_png,
            format="PNG"
        )

        image_png = buffer_png.getvalue()

        # Nom de sortie unique
        nom_sortie = nom_unique(
            f"{Path(nom_image).stem}_analyse.png",
            noms_utilises
        )

        # Ajouter l'image annotée au ZIP
        zip_sortie.writestr(
            nom_sortie,
            image_png
        )

        # JSON : référence à l'image dans le ZIP
        resultats_json[nom_image] = [
            {
                "image": nom_sortie
            },
            *detections
        ]

        # Garder seulement les 12 premières images
        # en mémoire pour l'aperçu Streamlit
        if len(apercus) < 12:
            apercus[nom_image] = image_png

        return True, None

    except (
        UnidentifiedImageError,
        OSError,
        ValueError
    ) as erreur:

        return False, (
            f"{nom_image} : {erreur}"
        )

    except Exception as erreur:

        return False, (
            f"{nom_image} : erreur d'analyse "
            f"({erreur})"
        )


# ============================================================
# ANALYSE DES IMAGES ET DES ZIP
# ============================================================

def analyser_fichiers(
    fichiers_images,
    fichiers_zip,
    seuil
):

    (
        modele_detection,
        modele_classification,
        categories,
        preprocessing
    ) = charger_modeles()

    resultats_json = {}
    apercus = {}
    erreurs = []

    noms_utilises = set()

    # --------------------------------------------------------
    # Préparer les archives et compter les images
    # --------------------------------------------------------

    archives = []
    nombre_total = len(fichiers_images or [])

    for fichier_zip in fichiers_zip or []:

        try:

            fichier_zip.seek(0)

            archive = zipfile.ZipFile(
                io.BytesIO(
                    fichier_zip.getvalue()
                )
            )

            fichiers_archive = [
                info
                for info in archive.infolist()
                if not info.is_dir()
                and PurePosixPath(
                    info.filename
                ).suffix.lower() in EXTENSIONS_IMAGES
            ]

            # Limite de 9 000 images par ZIP
            if len(fichiers_archive) > MAX_IMAGES_PAR_ZIP:

                archive.close()

                erreurs.append(
                    f"{fichier_zip.name} contient "
                    f"{len(fichiers_archive)} images. "
                    f"La limite est de "
                    f"{MAX_IMAGES_PAR_ZIP} images par ZIP."
                )

                continue

            nombre_total += len(
                fichiers_archive
            )

            archives.append((
                fichier_zip,
                archive,
                fichiers_archive
            ))

        except zipfile.BadZipFile:

            erreurs.append(
                f"{fichier_zip.name} "
                "n'est pas un ZIP valide."
            )

    if nombre_total == 0:

        return (
            resultats_json,
            apercus,
            erreurs,
            None
        )

    # --------------------------------------------------------
    # Création du ZIP de sortie
    # --------------------------------------------------------

    buffer_sortie = io.BytesIO()

    barre = st.progress(0)

    statut = st.empty()

    nombre_traite = 0
    nombre_reussi = 0
    nombre_erreur = 0

    with zipfile.ZipFile(
        buffer_sortie,
        mode="w",
        compression=zipfile.ZIP_DEFLATED
    ) as zip_sortie:

        # ----------------------------------------------------
        # Images individuelles
        # ----------------------------------------------------

        for fichier in fichiers_images or []:

            nombre_traite += 1

            pourcentage = nombre_traite / nombre_total * 100
            statut.text(
                f"Analyse {nombre_traite}/{nombre_total} "
                f"({pourcentage:.1f} %) : {fichier.name}"
            )

            ok, erreur = traiter_image(
                fichier.getvalue(),
                fichier.name,
                modele_detection,
                modele_classification,
                categories,
                preprocessing,
                seuil,
                zip_sortie,
                resultats_json,
                apercus,
                noms_utilises
            )

            if ok:
                nombre_reussi += 1

            else:
                nombre_erreur += 1
                erreurs.append(erreur)

            barre.progress(
                min(
                    nombre_traite / nombre_total,
                    1.0
                )
            )

        # ----------------------------------------------------
        # Images contenues dans les ZIP
        # ----------------------------------------------------

        for fichier_zip, archive, fichiers_archive in archives:

            try:

                for info in fichiers_archive:

                    nombre_traite += 1

                    pourcentage = nombre_traite / nombre_total * 100
                    statut.text(
                        f"ZIP {fichier_zip.name} : "
                        f"{nombre_traite}/{nombre_total} "
                        f"({pourcentage:.1f} %) — "
                        f"{info.filename}"
                    )

                    try:

                        # Lecture d'une seule image à la fois
                        contenu = archive.read(info)

                        nom_image = (
                            f"{Path(fichier_zip.name).stem}/"
                            f"{info.filename}"
                        )

                        ok, erreur = traiter_image(
                            contenu,
                            nom_image,
                            modele_detection,
                            modele_classification,
                            categories,
                            preprocessing,
                            seuil,
                            zip_sortie,
                            resultats_json,
                            apercus,
                            noms_utilises
                        )

                        if ok:
                            nombre_reussi += 1

                        else:
                            nombre_erreur += 1
                            erreurs.append(erreur)

                        # Libérer la référence à l'image
                        del contenu

                    except Exception as erreur:

                        nombre_erreur += 1

                        erreurs.append(
                            f"{fichier_zip.name}/"
                            f"{info.filename} : "
                            f"lecture impossible ({erreur})"
                        )

                    barre.progress(
                        min(
                            nombre_traite / nombre_total,
                            1.0
                        )
                    )

            finally:
                archive.close()

        # ----------------------------------------------------
        # JSON dans le ZIP de résultats
        # ----------------------------------------------------

        json_bytes = json.dumps(
            resultats_json,
            indent=2,
            ensure_ascii=False
        ).encode("utf-8")

        zip_sortie.writestr(
            "resultats_aircraft_ai.json",
            json_bytes
        )

    barre.progress(1.0)

    statut.text(
        f"Terminé : 100 % — {nombre_reussi} image(s) analysée(s), "
        f"{nombre_erreur} erreur(s)."
    )

    return (
        resultats_json,
        apercus,
        erreurs,
        buffer_sortie.getvalue()
    )


# ============================================================
# SESSION STREAMLIT
# ============================================================

if "resultats_json" not in st.session_state:
    st.session_state.resultats_json = {}

if "images_analysees" not in st.session_state:
    st.session_state.images_analysees = {}

if "zip_resultats" not in st.session_state:
    st.session_state.zip_resultats = None

if "erreurs_analyse" not in st.session_state:
    st.session_state.erreurs_analyse = []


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
        "Un seuil plus élevé réduit les détections "
        "moins sûres."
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

    st.caption(
        "Aucune limite de taille d'image "
        "n'est imposée par ce code."
    )


# ============================================================
# CHARGEMENT DES MODELES
# ============================================================

try:

    with st.spinner(
        "Chargement des modèles IA..."
    ):

        charger_modeles()

    modeles_ok = True

except Exception as erreur:

    modeles_ok = False

    st.error(
        "Impossible de charger les modèles IA."
    )

    st.code(str(erreur))

    st.info(
        "Vérifiez que les deux fichiers de poids "
        "sont présents dans le dossier models."
    )


# ============================================================
# IMPORT DES FICHIERS
# ============================================================

st.markdown(
    '<div class="section-heading">'
    '01 · Importer des images'
    '</div>',
    unsafe_allow_html=True
)

col_images, col_zip = st.columns(2)

with col_images:

    fichiers_images = st.file_uploader(
        "Images individuelles",
        type=[
            "jpg",
            "jpeg",
            "png",
            "webp"
        ],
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
            "9 000 images."
        )
    )


# ============================================================
# COMPTEUR D'IMAGES
# ============================================================

nombre_images = len(
    fichiers_images or []
)

for fichier_zip in fichiers_zip or []:

    try:

        archive = zipfile.ZipFile(
            io.BytesIO(
                fichier_zip.getvalue()
            )
        )

        with archive:

            nombre_images += sum(
                1
                for info in archive.infolist()
                if not info.is_dir()
                and PurePosixPath(
                    info.filename
                ).suffix.lower() in EXTENSIONS_IMAGES
            )

    except zipfile.BadZipFile:

        st.error(
            f"{fichier_zip.name} n'est pas un ZIP valide."
        )


if nombre_images > 0:

    st.success(
        f"{nombre_images:,} image(s) détectée(s) dans les fichiers."
        .replace(",", " ")
    )


# ============================================================
# LANCER L'ANALYSE
# ============================================================

if st.button(
    "🚀 Analyser toutes les images",
    type="primary",
    use_container_width=True,
    disabled=(
        not modeles_ok
        or not (
            fichiers_images
            or fichiers_zip
        )
    )
):

    try:

        (
            resultats,
            apercus,
            erreurs,
            zip_resultats
        ) = analyser_fichiers(
            fichiers_images or [],
            fichiers_zip or [],
            seuil
        )

        st.session_state.resultats_json = resultats
        st.session_state.images_analysees = apercus
        st.session_state.zip_resultats = zip_resultats
        st.session_state.erreurs_analyse = erreurs

        if resultats:

            st.success(
                f"Analyse terminée : "
                f"{len(resultats)} image(s) traitée(s)."
            )

        else:

            st.warning(
                "Aucune image compatible n'a été analysée."
            )

    except Exception as erreur:

        st.error(
            "Une erreur est survenue pendant l'analyse."
        )

        st.exception(erreur)


# ============================================================
# AFFICHAGE DES RESULTATS
# ============================================================

if st.session_state.resultats_json:

    st.markdown(
        '<div class="section-heading">'
        '02 · Résultats analysés'
        '</div>',
        unsafe_allow_html=True
    )

    st.write(
        f"Images analysées : "
        f"{len(st.session_state.resultats_json)}"
    )

    st.caption(
        "Pour éviter de saturer la mémoire, "
        "seules les 12 premières images annotées "
        "sont affichées dans l'application. "
        "Toutes les images sont disponibles dans le ZIP."
    )

    for nom_fichier, elements in (
        st.session_state.resultats_json.items()
    ):

        detections = [
            element
            for element in elements
            if isinstance(element, dict)
            and "class" in element
            and "coordinates" in element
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
# TELECHARGEMENT DES RESULTATS
# ============================================================

if st.session_state.resultats_json:

    st.markdown(
        '<div class="section-heading">'
        '03 · Télécharger les résultats'
        '</div>',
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


# ============================================================
# ERREURS
# ============================================================

if st.session_state.erreurs_analyse:

    with st.expander(
        f"⚠️ {len(st.session_state.erreurs_analyse)} "
        "erreur(s) pendant l'analyse"
    ):

        for erreur in st.session_state.erreurs_analyse:
            st.warning(erreur)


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
