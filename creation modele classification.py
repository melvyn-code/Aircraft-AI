
import os
import random
import time
import xml.etree.ElementTree as ET

from pathlib import Path
from collections import defaultdict, Counter

import torch
import torch.nn as nn
import matplotlib.pyplot as plt

from tqdm import tqdm
from torch.utils.data import Dataset, DataLoader
from torchvision import models, transforms
from PIL import Image, ImageOps


# =====================================================
# 1. PARAMETRES GENERAUX
# =====================================================

TAILLE_IMAGE = 224
BATCH_SIZE = 16
EPOCHS = 10
LEARNING_RATE = 0.0001

SEUIL_CONFIANCE = 0.60
TAUX_VALIDATION = 0.20

FICHIER_MODELE = "modele_classification_avions.pth"

SEED = 42

random.seed(SEED)
torch.manual_seed(SEED)

if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("Appareil utilisé :", device)


# =====================================================
# 2. RECHERCHE DES DOSSIERS
# =====================================================

script_dir = Path(__file__).resolve().parent

DOSSIER_PROJET = None

for dossier in [script_dir, *script_dir.parents]:

    if (
        (dossier / "images").is_dir()
        and (dossier / "annotations").is_dir()
    ):
        DOSSIER_PROJET = dossier
        break

if DOSSIER_PROJET is None:
    raise FileNotFoundError(
        "Impossible de trouver les dossiers images et annotations."
    )

DOSSIER_IMAGES = DOSSIER_PROJET / "images"
DOSSIER_XML = DOSSIER_PROJET / "annotations"

CHEMIN_MODELE = DOSSIER_PROJET / FICHIER_MODELE

print("Dossier du projet :", DOSSIER_PROJET)


# =====================================================
# 3. INDEXATION DES IMAGES
# =====================================================

extensions = {".jpg", ".jpeg", ".png", ".bmp"}

images_par_nom = {}
images_par_stem = {}

for chemin in DOSSIER_IMAGES.rglob("*"):

    if chemin.is_file() and chemin.suffix.lower() in extensions:

        images_par_nom.setdefault(
            chemin.name.lower(), chemin
        )

        images_par_stem.setdefault(
            chemin.stem.lower(), chemin
        )

print("Nombre d'images trouvées :", len(images_par_nom))

if not images_par_nom:
    raise ValueError(
        "Aucune image trouvée dans le dossier images."
    )


# =====================================================
# 4. LECTURE DES ANNOTATIONS XML
# =====================================================

donnees = []

nombre_xml = 0
erreurs_xml = 0
xml_sans_image = 0

for chemin_xml in DOSSIER_XML.rglob("*.xml"):

    nombre_xml += 1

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

        # Recherche alternative
        if chemin_image is None:

            chemin_image = images_par_stem.get(
                chemin_xml.stem.lower()
            )

        if chemin_image is None:

            xml_sans_image += 1
            continue

        with Image.open(chemin_image) as image:

            largeur, hauteur = image.size

        for objet in racine.findall("object"):

            categorie = objet.findtext("name")

            boite = objet.find("bndbox")

            if categorie is None or boite is None:
                continue

            categorie = categorie.strip()

            if not categorie:
                continue

            try:

                xmin = int(float(boite.findtext("xmin")))
                ymin = int(float(boite.findtext("ymin")))
                xmax = int(float(boite.findtext("xmax")))
                ymax = int(float(boite.findtext("ymax")))

            except (TypeError, ValueError):
                continue

            # Correction des coordonnées
            xmin = max(0, min(xmin, largeur))
            xmax = max(0, min(xmax, largeur))

            ymin = max(0, min(ymin, hauteur))
            ymax = max(0, min(ymax, hauteur))

            if xmax <= xmin or ymax <= ymin:
                continue

            donnees.append({
                "image": str(chemin_image),
                "categorie": categorie,
                "boite": (xmin, ymin, xmax, ymax)
            })

    except Exception as erreur:

        erreurs_xml += 1

        print(
            "XML ignoré :",
            chemin_xml.name,
            erreur
        )


print("\nNombre de fichiers XML :", nombre_xml)
print("Erreurs XML :", erreurs_xml)
print("XML sans image :", xml_sans_image)
print("Nombre d'avions exploitables :", len(donnees))

if not donnees:

    raise ValueError(
        "Aucun avion exploitable. Vérifie les annotations XML."
    )


# =====================================================
# 5. SEPARATION ENTRAINEMENT / VALIDATION
#    PAR IMAGE POUR EVITER LES FUITES DE DONNEES
# =====================================================

images_par_categorie = defaultdict(set)

for element in donnees:

    images_par_categorie[
        element["categorie"]
    ].add(element["image"])


images_uniques = list(set(
    element["image"] for element in donnees
))

if len(images_uniques) < 2:

    raise ValueError(
        "Il faut au moins deux images annotées."
    )

random.shuffle(images_uniques)

nombre_validation = max(
    1,
    int(len(images_uniques) * TAUX_VALIDATION)
)

nombre_validation = min(
    nombre_validation,
    len(images_uniques) - 1
)

images_validation = set(
    images_uniques[:nombre_validation]
)

images_train = set(
    images_uniques[nombre_validation:]
)

# Chaque catégorie doit être présente
# dans l'ensemble d'entraînement.

for categorie, images in images_par_categorie.items():

    if not images.intersection(images_train):

        image_a_ajouter = sorted(images)[0]

        images_train.add(image_a_ajouter)

        images_validation.discard(image_a_ajouter)


train_records = [
    element for element in donnees
    if element["image"] in images_train
]

validation_records = [
    element for element in donnees
    if element["image"] in images_validation
]

categories = sorted(set(
    element["categorie"] for element in train_records
))

validation_records = [
    element for element in validation_records
    if element["categorie"] in categories
]

if not train_records:

    raise ValueError(
        "Aucune donnée d'entraînement disponible."
    )

if not validation_records:

    raise ValueError(
        "Aucune donnée de validation disponible. "
        "Ajoute davantage d'images annotées par catégorie."
    )

print("\nImages d'entraînement :", len(images_train))
print("Images de validation :", len(images_validation))

print("\nCatégories :", categories)
print("Nombre de catégories :", len(categories))

print("\nRépartition entraînement :")

for categorie, nombre in Counter(
    element["categorie"] for element in train_records
).items():

    print(categorie, ":", nombre)

print("\nRépartition validation :")

for categorie, nombre in Counter(
    element["categorie"] for element in validation_records
).items():

    print(categorie, ":", nombre)


# =====================================================
# 6. TRANSFORMATIONS DES IMAGES
# =====================================================

transformation_train = transforms.Compose([

    transforms.Resize((TAILLE_IMAGE, TAILLE_IMAGE)),

    transforms.RandomHorizontalFlip(p=0.5),

    transforms.RandomRotation(10),

    transforms.ToTensor(),

    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])


transformation_validation = transforms.Compose([

    transforms.Resize((TAILLE_IMAGE, TAILLE_IMAGE)),

    transforms.ToTensor(),

    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])


# =====================================================
# 7. DATASET PERSONNALISE
# =====================================================

class AvionDataset(Dataset):

    def __init__(self, donnees, transformation, categories):

        self.donnees = donnees

        self.transformation = transformation

        self.index_categories = {
            categorie: index
            for index, categorie in enumerate(categories)
        }

    def __len__(self):

        return len(self.donnees)

    def __getitem__(self, index):

        element = self.donnees[index]

        with Image.open(element["image"]) as image:

            image = ImageOps.exif_transpose(image)
            image = image.convert("RGB")

            xmin, ymin, xmax, ymax = element["boite"]

            # Découpage de l'avion
            avion = image.crop(
                (xmin, ymin, xmax, ymax)
            )

            avion = avion.copy()

        avion = self.transformation(avion)

        label = self.index_categories[
            element["categorie"]
        ]

        return avion, label


train_dataset = AvionDataset(
    train_records,
    transformation_train,
    categories
)

validation_dataset = AvionDataset(
    validation_records,
    transformation_validation,
    categories
)


train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=0,
    pin_memory=(device.type == "cuda")
)

validation_loader = DataLoader(
    validation_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0,
    pin_memory=(device.type == "cuda")
)


# =====================================================
# 8. CREATION DU MODELE RESNET50
# =====================================================

print("\nChargement du modèle ResNet50...")

try:

    model = models.resnet50(
        weights=models.ResNet50_Weights.DEFAULT
    )

except Exception as erreur:

    raise RuntimeError(
        "Impossible de charger les poids pré-entraînés ResNet50. "
        "Vérifie ta connexion Internet ou le cache Torch."
    ) from erreur


# Gel des couches pré-entraînées
for parametre in model.parameters():

    parametre.requires_grad = False


# Déblocage de la dernière couche convolutive
for parametre in model.layer4.parameters():

    parametre.requires_grad = True


# Remplacement de la couche de classification
model.fc = nn.Linear(
    model.fc.in_features,
    len(categories)
)

model = model.to(device)

criterion = nn.CrossEntropyLoss()

optimizer = torch.optim.Adam(
    filter(
        lambda p: p.requires_grad,
        model.parameters()
    ),
    lr=LEARNING_RATE
)


# =====================================================
# 9. ENTRAINEMENT ET VALIDATION
# =====================================================

historique_loss = []
historique_accuracy = []

historique_val_loss = []
historique_val_accuracy = []

meilleure_accuracy = -1

debut_total = time.time()

print("\nDEBUT DE L'ENTRAINEMENT")

for epoch in range(EPOCHS):

    debut_epoch = time.time()

    # =========================================
    # ENTRAINEMENT
    # =========================================

    model.train()

    total = 0
    correct = 0
    perte_totale = 0

    barre = tqdm(
        train_loader,
        desc=f"Epoque {epoch + 1}/{EPOCHS}",
        unit="batch"
    )

    for images, labels in barre:

        images = images.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()

        sorties = model(images)

        loss = criterion(sorties, labels)

        loss.backward()

        optimizer.step()

        perte_totale += loss.item()

        predictions = sorties.argmax(dim=1)

        total += labels.size(0)

        correct += (
            predictions == labels
        ).sum().item()

        accuracy = 100 * correct / total

        barre.set_postfix(
            loss=f"{loss.item():.4f}",
            accuracy=f"{accuracy:.2f}%"
        )

    loss_train = perte_totale / len(train_loader)

    accuracy_train = 100 * correct / total

    historique_loss.append(loss_train)

    historique_accuracy.append(accuracy_train)

    # =========================================
    # VALIDATION
    # =========================================

    model.eval()

    val_total = 0
    val_correct = 0
    val_perte = 0

    with torch.no_grad():

        for images, labels in validation_loader:

            images = images.to(device)
            labels = labels.to(device)

            sorties = model(images)

            loss = criterion(sorties, labels)

            val_perte += loss.item()

            predictions = sorties.argmax(dim=1)

            val_total += labels.size(0)

            val_correct += (
                predictions == labels
            ).sum().item()

    loss_validation = (
        val_perte / len(validation_loader)
    )

    accuracy_validation = (
        100 * val_correct / val_total
    )

    historique_val_loss.append(loss_validation)

    historique_val_accuracy.append(
        accuracy_validation
    )

    temps_epoch = time.time() - debut_epoch

    temps_total = time.time() - debut_total

    # =========================================
    # AFFICHAGE
    # =========================================

    print("\n-----------------------------------")

    print(f"EPOQUE {epoch + 1}/{EPOCHS}")

    print(f"Loss entraînement : {loss_train:.4f}")

    print(
        f"Accuracy entraînement : "
        f"{accuracy_train:.2f}%"
    )

    print(
        f"Loss validation : "
        f"{loss_validation:.4f}"
    )

    print(
        f"Accuracy validation : "
        f"{accuracy_validation:.2f}%"
    )

    print(
        f"Temps époque : "
        f"{temps_epoch:.1f} secondes"
    )

    print(
        f"Temps total : "
        f"{temps_total / 60:.1f} minutes"
    )

    print("-----------------------------------")

    # =========================================
    # SAUVEGARDE DU MEILLEUR MODELE
    # =========================================

    if accuracy_validation > meilleure_accuracy:

        meilleure_accuracy = accuracy_validation

        torch.save({

            "model_state": model.state_dict(),

            "categories": categories,

            "taille_image": TAILLE_IMAGE,

            "epoch": epoch + 1,

            "accuracy_validation": accuracy_validation

        }, CHEMIN_MODELE)

        print("Meilleur modèle sauvegardé !")


print("\nENTRAINEMENT TERMINE !")

print(
    f"Durée totale : "
    f"{(time.time() - debut_total) / 60:.2f} minutes"
)

print(
    f"Meilleure accuracy validation : "
    f"{meilleure_accuracy:.2f}%"
)


# =====================================================
# 10. GRAPHIQUES DE SUIVI
# =====================================================

epoques = range(1, len(historique_loss) + 1)

# Graphique de la perte

plt.figure(figsize=(10, 5))

plt.plot(
    epoques,
    historique_loss,
    marker="o",
    label="Entraînement"
)

plt.plot(
    epoques,
    historique_val_loss,
    marker="o",
    label="Validation"
)

plt.title("Evolution de la perte")

plt.xlabel("Epoques")
plt.ylabel("Loss")

plt.legend()
plt.grid(True)

plt.savefig(
    DOSSIER_PROJET / "suivi_loss.png",
    dpi=150,
    bbox_inches="tight"
)

plt.show()


# Graphique de précision

plt.figure(figsize=(10, 5))

plt.plot(
    epoques,
    historique_accuracy,
    marker="o",
    label="Entraînement"
)

plt.plot(
    epoques,
    historique_val_accuracy,
    marker="o",
    label="Validation"
)

plt.title("Evolution de la précision")

plt.xlabel("Epoques")
plt.ylabel("Accuracy (%)")

plt.legend()
plt.grid(True)

plt.savefig(
    DOSSIER_PROJET / "suivi_accuracy.png",
    dpi=150,
    bbox_inches="tight"
)

plt.show()


# =====================================================
# 11. RECHARGEMENT DU MEILLEUR MODELE
# =====================================================

checkpoint = torch.load(
    CHEMIN_MODELE,
    map_location=device,
    weights_only=True
)

model.load_state_dict(
    checkpoint["model_state"]
)

categories = checkpoint["categories"]

model.eval()

print("\nMeilleur modèle rechargé.")
print("Epoque :", checkpoint["epoch"])


# =====================================================
# 12. CLASSIFICATION D'UN AVION
# =====================================================

def classifier_avion(chemin_image, boite=None):

    chemin_image = Path(chemin_image)

    if not chemin_image.is_file():

        print("Erreur : image introuvable.")
        return None

    try:

        with Image.open(chemin_image) as image:

            image = ImageOps.exif_transpose(image)
            image = image.convert("RGB")

            # Si les coordonnées sont fournies,
            # on découpe l'avion dans l'image.

            if boite is not None:

                xmin, ymin, xmax, ymax = boite

                largeur, hauteur = image.size

                if not (
                    0 <= xmin < xmax <= largeur
                    and 0 <= ymin < ymax <= hauteur
                ):

                    print("Erreur : coordonnées incorrectes.")
                    return None

                image = image.crop(
                    (xmin, ymin, xmax, ymax)
                )

            # Sans coordonnées, l'image doit déjà
            # contenir un avion correctement cadré.

            image = transformation_validation(image)

            image = image.unsqueeze(0).to(device)

    except Exception as erreur:

        print(
            "Impossible de lire l'image :",
            erreur
        )

        return None

    model.eval()

    with torch.no_grad():

        sorties = model(image)

        probabilites = torch.softmax(
            sorties,
            dim=1
        )[0]

    resultats = sorted(

        zip(
            categories,
            probabilites.tolist()
        ),

        key=lambda resultat: resultat[1],

        reverse=True
    )

    print("\n================================")
    print("RESULTATS DE CLASSIFICATION")
    print("================================")

    for categorie, probabilite in resultats:

        print(
            f"{categorie} : "
            f"{probabilite * 100:.2f}%"
        )

    meilleure_categorie, confiance = resultats[0]

    print("\n================================")
    print("CATEGORIE ATTRIBUEE")
    print("================================")

    if confiance >= SEUIL_CONFIANCE:

        print("Catégorie :", meilleure_categorie)

    else:

        print("Classification incertaine.")

        print(
            "Catégorie la plus probable :",
            meilleure_categorie
        )

    print(
        "Confiance :",
        f"{confiance * 100:.2f}%"
    )

    return resultats


# =====================================================
# 13. TEST D'UNE NOUVELLE IMAGE
# =====================================================

print("\nLe modèle est prêt à classifier un avion.")

print(
    "\nIMPORTANT : fournir une image contenant "
    "un avion déjà cadré, ou les coordonnées "
    "de son rectangle dans l'image."
)

chemin_test = input(
    "\nChemin de l'image à classifier "
    "(laisser vide pour terminer) : "
).strip().strip('"')

if chemin_test:

    classifier_avion(chemin_test)

else:

    print("Fin du programme.")
