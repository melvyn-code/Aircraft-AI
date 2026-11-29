import os

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import random
import shutil
import xml.etree.ElementTree as ET
from pathlib import Path

import yaml
from PIL import Image
from ultralytics import YOLO


# ============================================================
# 1. PARAMETRES
# ============================================================

DOSSIER_PROJET = Path(__file__).resolve().parent

DOSSIER_IMAGES = DOSSIER_PROJET / "images"
DOSSIER_XML = DOSSIER_PROJET / "annotations"

DOSSIER_DATASET = DOSSIER_PROJET / "dataset_yolo"

FICHIER_MODELE = DOSSIER_PROJET / "modele_detection_avions.pt"

# Nombre maximum d'images utilisées.
# Mettre 0 pour utiliser toutes les images.
NOMBRE_IMAGES_TOTAL = 0

# Pourcentage des images utilisées pour la validation.
POURCENTAGE_VALIDATION = 20

# Paramètres d'entraînement.
EPOCHS = 15
TAILLE_IMAGE = 640
BATCH_SIZE = 16
PATIENCE = 100

SEED = 42

EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp"}


# ============================================================
# 2. VERIFICATION DES DOSSIERS
# ============================================================

if not DOSSIER_IMAGES.is_dir():
    raise FileNotFoundError(
        f"Dossier images introuvable : {DOSSIER_IMAGES}"
    )

if not DOSSIER_XML.is_dir():
    raise FileNotFoundError(
        f"Dossier annotations introuvable : {DOSSIER_XML}"
    )

random.seed(SEED)


# ============================================================
# 3. INDEXATION DES IMAGES
# ============================================================

images_par_nom = {}
images_par_stem = {}

for chemin in DOSSIER_IMAGES.rglob("*"):

    if chemin.is_file() and chemin.suffix.lower() in EXTENSIONS:

        images_par_nom.setdefault(
            chemin.name.lower(), chemin
        )

        images_par_stem.setdefault(
            chemin.stem.lower(), chemin
        )

print("Images trouvées :", len(images_par_nom))


# ============================================================
# 4. LECTURE DES ANNOTATIONS XML
# ============================================================

annotations = []

for chemin_xml in DOSSIER_XML.rglob("*.xml"):

    try:
        racine = ET.parse(chemin_xml).getroot()

        nom_image = racine.findtext("filename")

        chemin_image = None

        if nom_image:

            nom_image = Path(
                nom_image.replace("\\", "/")
            ).name

            chemin_image = images_par_nom.get(
                nom_image.lower()
            )

            if chemin_image is None:
                chemin_image = images_par_stem.get(
                    Path(nom_image).stem.lower()
                )

        if chemin_image is None:
            chemin_image = images_par_stem.get(
                chemin_xml.stem.lower()
            )

        if chemin_image is None:
            continue

        with Image.open(chemin_image) as image:
            largeur, hauteur = image.size

        objets = []

        for objet in racine.findall("object"):

            categorie = objet.findtext("name")
            boite = objet.find("bndbox")

            if not categorie or boite is None:
                continue

            try:
                xmin = int(float(boite.findtext("xmin")))
                ymin = int(float(boite.findtext("ymin")))
                xmax = int(float(boite.findtext("xmax")))
                ymax = int(float(boite.findtext("ymax")))

            except (TypeError, ValueError):
                continue

            # Correction des coordonnées.
            xmin = max(0, min(xmin, largeur))
            xmax = max(0, min(xmax, largeur))

            ymin = max(0, min(ymin, hauteur))
            ymax = max(0, min(ymax, hauteur))

            if xmax <= xmin or ymax <= ymin:
                continue

            objets.append({
                "categorie": categorie.strip(),
                "xmin": xmin,
                "ymin": ymin,
                "xmax": xmax,
                "ymax": ymax
            })

        if objets:

            annotations.append({
                "image": chemin_image,
                "largeur": largeur,
                "hauteur": hauteur,
                "objets": objets
            })

    except (ET.ParseError, OSError, ValueError) as erreur:
        print("XML ignoré :", chemin_xml.name, erreur)


if not annotations:
    raise RuntimeError(
        "Aucune annotation exploitable trouvée."
    )

print("Images annotées :", len(annotations))


# ============================================================
# 5. CREATION DES CLASSES
# ============================================================

categories = sorted({
    objet["categorie"]
    for element in annotations
    for objet in element["objets"]
})

categorie_vers_id = {
    categorie: indice
    for indice, categorie in enumerate(categories)
}

print("\nClasses détectées :")

for indice, categorie in enumerate(categories):
    print(indice, ":", categorie)


# ============================================================
# 6. SELECTION DES IMAGES
# ============================================================

random.shuffle(annotations)

if NOMBRE_IMAGES_TOTAL > 0:
    annotations = annotations[:NOMBRE_IMAGES_TOTAL]

if len(annotations) < 2:
    raise RuntimeError(
        "Il faut au moins deux images annotées."
    )

nombre_validation = max(
    1,
    int(len(annotations) * POURCENTAGE_VALIDATION / 100)
)

donnees_validation = annotations[:nombre_validation]
donnees_train = annotations[nombre_validation:]

if not donnees_train:
    raise RuntimeError(
        "Le dataset d'entraînement est vide."
    )

print("\nImages entraînement :", len(donnees_train))
print("Images validation :", len(donnees_validation))


# ============================================================
# 7. CREATION DES DOSSIERS YOLO
# ============================================================

for dossier in [
    "images/train",
    "images/val",
    "labels/train",
    "labels/val"
]:

    chemin = DOSSIER_DATASET / dossier

    if chemin.exists():
        shutil.rmtree(chemin)

    chemin.mkdir(parents=True, exist_ok=True)


# ============================================================
# 8. CONVERSION XML VERS YOLO
# ============================================================

def convertir_annotations(elements, partie):
        
    for numero, element in enumerate(elements):

        image_source = element["image"]

        largeur = element["largeur"]
        hauteur = element["hauteur"]

        nom_unique = (
            f"{numero:06d}_{image_source.stem}"
            + image_source.suffix.lower()
        )

        chemin_image_destination = (
            DOSSIER_DATASET
            / "images"
            / partie
            / nom_unique
        )

        chemin_label = (
            DOSSIER_DATASET
            / "labels"
            / partie
            / f"{Path(nom_unique).stem}.txt"
        )

        shutil.copy2(
            image_source,
            chemin_image_destination
        )

        lignes = []

        for objet in element["objets"]:

            classe_id = categorie_vers_id[
                objet["categorie"]
            ]

            xmin = objet["xmin"]
            ymin = objet["ymin"]
            xmax = objet["xmax"]
            ymax = objet["ymax"]

            # Conversion des coordonnées en format YOLO.
            centre_x = ((xmin + xmax) / 2) / largeur
            centre_y = ((ymin + ymax) / 2) / hauteur

            largeur_boite = (xmax - xmin) / largeur
            hauteur_boite = (ymax - ymin) / hauteur

            lignes.append(
                f"{classe_id} "
                f"{centre_x:.6f} "
                f"{centre_y:.6f} "
                f"{largeur_boite:.6f} "
                f"{hauteur_boite:.6f}"
            )

        chemin_label.write_text(
            "\n".join(lignes),
            encoding="utf-8"
        )


print("\nConversion des annotations...")

convertir_annotations(donnees_train, "train")
convertir_annotations(donnees_validation, "val")


# ============================================================
# 9. CREATION DU FICHIER YAML
# ============================================================

configuration = {
    "path": str(DOSSIER_DATASET.resolve()),
    "train": "images/train",
    "val": "images/val",
    "names": categories
}

fichier_yaml = DOSSIER_DATASET / "avions.yaml"

with open(fichier_yaml, "w", encoding="utf-8") as fichier:

    yaml.safe_dump(
        configuration,
        fichier,
        allow_unicode=True,
        sort_keys=False
    )

print("Configuration YOLO créée :", fichier_yaml)


# ============================================================
# 10. ENTRAINEMENT DU MODELE YOLO
# ============================================================

print("\n========== DEBUT DE L'ENTRAINEMENT ==========")

# Chargement du modèle YOLO pré-entraîné.
modele = YOLO("yolo11n.pt")

# Lancement de l'apprentissage.
resultats = modele.train(
    data=str(fichier_yaml),
    epochs=EPOCHS,
    imgsz=TAILLE_IMAGE,
    batch=BATCH_SIZE,
    patience=PATIENCE,
    seed=SEED,
    workers=4,
    project=str(DOSSIER_PROJET / "entrainement"),
    name="detection_avions",
    exist_ok=True,
    plots=True
)


# ============================================================
# 11. RECUPERATION DU MEILLEUR MODELE
# ============================================================

meilleur_modele = (
    DOSSIER_PROJET
    / "entrainement"
    / "detection_avions"
    / "weights"
    / "best.pt"
)

if not meilleur_modele.is_file():
    raise FileNotFoundError(
        "Le meilleur modèle entraîné est introuvable."
    )

shutil.copy2(
    meilleur_modele,
    FICHIER_MODELE
)

print("\n========== ENTRAINEMENT TERMINE ==========")

print("Meilleur modèle enregistré :")
print(FICHIER_MODELE)


# ============================================================
# 12. EVALUATION DU MODELE
# ============================================================

print("\n========== EVALUATION DU MODELE ==========")

modele_final = YOLO(str(FICHIER_MODELE))

metriques = modele_final.val(
    data=str(fichier_yaml),
    imgsz=TAILLE_IMAGE
)

print("\nRésultats de validation :")

print("Précision :", metriques.box.mp)

print("Rappel :", metriques.box.mr)

print("mAP50 :", metriques.box.map50)

print("mAP50-95 :", metriques.box.map)

print("\nModèle prêt à être utilisé avec detection.py !")
