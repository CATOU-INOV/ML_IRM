"""
Script d'exploration du dataset d'IRM cerebrales
"""
import os
from PIL import Image
import random
import numpy as np

# Noms réels des dossiers dans dataset/Training
CLASSES = ["no_tumor", "pituitary_tumor", "glioma_tumor", "meningioma_tumor"]

def count_images_per_class(base_path='dataset/Training'):
    """
    Compte le nombre d'images par classe
    """
    classes_count = {}
    for class_name in CLASSES:
        class_path = os.path.join(base_path, class_name)
        if os.path.isdir(class_path):
            image_files = [f for f in os.listdir(class_path) if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
            classes_count[class_name] = len(image_files)
        else:
            classes_count[class_name] = 0
            print(f"[WARNING] Classe manquante : {class_name}")
    return classes_count

def visualize_samples(base_path='dataset/Training', samples_per_class=3):
    """
    Affiche quelques exemples d'images par classe (texte seulement)
    """
    for class_name in CLASSES:
        class_path = os.path.join(base_path, class_name)
        if not os.path.isdir(class_path):
            print(f"[WARNING] Classe manquante : {class_name}")
            continue
        image_files = [f for f in os.listdir(class_path) if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
        samples = random.sample(image_files, min(samples_per_class, len(image_files)))
        print(f"\n{class_name} : {samples}")

def analyze_image_sizes(base_path='dataset/Training'):
    """
    Analyse simple des dimensions des images
    """
    widths = []
    heights = []

    for class_name in CLASSES:
        class_path = os.path.join(base_path, class_name)
        if not os.path.isdir(class_path):
            print(f"[WARNING] Classe manquante : {class_name}")
            continue

        for img_name in os.listdir(class_path):
            if not img_name.lower().endswith(('.jpg', '.jpeg', '.png')):
                continue
            img_path = os.path.join(class_path, img_name)
            try:
                img = Image.open(img_path)
                w, h = img.size
                widths.append(w)
                heights.append(h)
            except:
                continue

    if widths and heights:
        print(f"\nLargeur moyenne: {np.mean(widths):.0f}px, Hauteur moyenne: {np.mean(heights):.0f}px")
        print(f"Largeur min-max: {np.min(widths)}-{np.max(widths)}px")
        print(f"Hauteur min-max: {np.min(heights)}-{np.max(heights)}px")

    return {'widths': widths, 'heights': heights}

if __name__ == "__main__":
    print("Nombre d'images par classe:")
    counts = count_images_per_class()
    for c, n in counts.items():
        print(f"   {c}: {n} images")

    analyze_image_sizes()
    visualize_samples()
