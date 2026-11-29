# ✈️ Aircraft-AI

## Présentation du projet

Aircraft-AI est un projet réalisé dans le cadre du cours d'introduction à l'intelligence artificielle. Son objectif est de développer un programme capable de détecter et d'identifier automatiquement des avions militaires à partir d'images.

Le projet repose sur l'utilisation de deux intelligences artificielles complémentaires, permettant de réaliser deux tâches différentes : la détection et la classification des avions.

## Fonctionnement des intelligences artificielles

La première intelligence artificielle utilise le modèle **YOLO**. Son rôle est d'analyser une image afin de détecter les avions présents et de déterminer leur position. Pour cela, elle dessine un rectangle autour de chaque avion détecté et récupère ses coordonnées.

La deuxième intelligence artificielle utilise le modèle **ResNet50**. Elle intervient après la détection afin d'analyser individuellement chaque avion. Elle étudie ses caractéristiques visuelles pour déterminer à quelle catégorie il appartient.

L'association de ces deux modèles permet donc de localiser les avions dans une image puis de les identifier automatiquement.

## Application

Le projet dispose de deux interfaces permettant d'utiliser les intelligences artificielles.

La première est développée avec Flask et propose une interface web pour importer des images et consulter les résultats de l'analyse.

La deuxième utilise Streamlit et permet notamment d'importer plusieurs images ou des archives ZIP afin de réaliser des analyses en série.

À la fin du traitement, le programme génère des images annotées permettant de visualiser les avions détectés ainsi que leurs classifications. Les informations obtenues peuvent également être enregistrées dans des fichiers JSON contenant notamment les coordonnées et les catégories prédites.

## Technologies utilisées

Le projet a été développé principalement en Python. Il utilise PyTorch pour faire fonctionner les réseaux de neurones, YOLO pour la détection et ResNet50 pour la classification.

Flask et Streamlit sont utilisés pour les interfaces, tandis que différentes bibliothèques de traitement d'images permettent de manipuler les photographies et de générer les résultats.

## Auteurs

Projet réalisé par **Melvyn THIERY et Valentine GARCIA**, dans le cadre du cours d'introduction à l'intelligence artificielle.
