"""
model.py
Ce script gère toute la logique de l'Intelligence Artificielle.
"""
import os
import numpy as np
import cv2  # OpenCV pour le traitement d'image
import tensorflow as tf
from tensorflow.keras import layers, models, optimizers
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping

# Masquer les messages techniques inutiles de TensorFlow
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

# Paramètres globaux
IMG_SIZE = 224    # Taille standard pour MobileNetV2
BATCH_SIZE = 32   # Nombre d'images traitées en une seule fois
CLASSES = ['glioma', 'meningioma', 'notumor', 'pituitary']

# 💡 PARTIE 1 : LE PRÉTRAITEMENT OPENCV
# C'est ici qu'on applique la technique de "lissage" vue dans l'article.
def apply_gaussian_blur(img):
    """
    Applique un flou gaussien pour réduire le 'bruit' (grain) des IRM.
    L'IA se concentrera mieux sur les formes globales (tumeurs).
    """
    try:
        # On convertit l'image en format compatible OpenCV (entiers 8 bits)
        img_uint8 = np.array(img, dtype=np.uint8)
        
        # Application du filtre (Kernel 5x5)
        blurred = cv2.GaussianBlur(img_uint8, (5, 5), 0)
        
        # On renvoie l'image nettoyée au format float (nécessaire pour l'IA)
        return blurred.astype('float32')
    except Exception:
        return img

class BrainTumorClassifier:
    def __init__(self, img_size=IMG_SIZE, num_classes=4):
        self.img_size = img_size
        self.num_classes = num_classes
        self.model = None
        self.class_names = CLASSES

    # 💡 PARTIE 2 : L'ARCHITECTURE (TRANSFER LEARNING)
    def build_model(self):
        """Construction du réseau de neurones"""
        
        # A. On télécharge le "cerveau" pré-entraîné (MobileNetV2)
        # include_top=False : On enlève la dernière couche (qui servait à classer des chats/chiens)
        # weights='imagenet' : On garde les connaissances acquises sur des millions d'images
        base_model = MobileNetV2(
            input_shape=(self.img_size, self.img_size, 3),
            include_top=False,
            weights='imagenet'
        )
        
        # B. On "gèle" ce cerveau pour ne pas détruire ses connaissances
        base_model.trainable = False 

        # C. On ajoute notre propre "tête" de classification spécialisée IRM
        self.model = models.Sequential([
            base_model,                         # 1. Le modèle expert (MobileNet)
            layers.GlobalAveragePooling2D(),    # 2. Résumé des caractéristiques trouvées
            layers.Dense(128, activation='relu'), # 3. Une couche de réflexion (128 neurones)
            layers.Dropout(0.5),                # 4. Oubli volontaire (50%) pour éviter le par cœur (Overfitting)
            layers.Dense(self.num_classes, activation='softmax') # 5. Verdict final (Probabilités pour les 4 classes)
        ])

        # D. Compilation (Préparation à l'entraînement)
        # Adam : L'algorithme d'optimisation standard
        # Categorical Crossentropy : La méthode de calcul de l'erreur pour la classification multiple
        self.model.compile(
            optimizer=optimizers.Adam(learning_rate=0.001),
            loss='categorical_crossentropy',
            metrics=['accuracy']
        )
        print("✅ Architecture MobileNetV2 construite.")

    # 💡 PARTIE 3 : L'ENTRAÎNEMENT
    def train(self, train_dir, epochs=15):
        """Lancement de l'apprentissage"""
        
        # A. Création du générateur de données
        # C'est l'usine qui fournit les images au modèle par paquets (batchs)
        train_datagen = ImageDataGenerator(
            rescale=1./255,                 # Mise à l'échelle (pixels entre 0 et 1)
            rotation_range=15,              # Rotation aléatoire (Data Augmentation)
            width_shift_range=0.1,          # Décalage horizontal
            height_shift_range=0.1,         # Décalage vertical
            horizontal_flip=True,           # Effet miroir
            zoom_range=0.1,                 # Zoom léger
            validation_split=0.2,           # 20% des images réservées pour le test
            preprocessing_function=apply_gaussian_blur # <--- On injecte notre fonction OpenCV ici !
        )

        print(f"📂 Chargement des images depuis : {train_dir}")
        
        # Préparation des données d'entraînement (80%)
        train_generator = train_datagen.flow_from_directory(
            train_dir,
            target_size=(self.img_size, self.img_size),
            batch_size=BATCH_SIZE,
            class_mode='categorical',
            subset='training'
        )

        # Préparation des données de validation (20%)
        val_generator = train_datagen.flow_from_directory(
            train_dir,
            target_size=(self.img_size, self.img_size),
            batch_size=BATCH_SIZE,
            class_mode='categorical',
            subset='validation'
        )

        # B. Sécurité : Early Stopping
        # Si l'IA ne progresse plus pendant 5 tours, on arrête tout pour ne pas perdre de temps.
        callbacks = [
            EarlyStopping(monitor='val_accuracy', patience=5, restore_best_weights=True)
        ]

        print(f"🔥 Démarrage de l'entraînement...")
        self.history = self.model.fit(
            train_generator,
            epochs=epochs,
            validation_data=val_generator,
            callbacks=callbacks
        )
        return self.history

    def save_model(self, filepath):
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        self.model.save(filepath)
        print(f"💾 Modèle sauvegardé : {filepath}")
        
    def load_model(self, filepath):
        if os.path.exists(filepath):
            self.model = models.load_model(filepath)
        else:
            print("Erreur : Modèle introuvable")

    def predict(self, img_array):
        if self.model is None: raise Exception("Modèle non chargé")
        # L'IA renvoie 4 probabilités (ex: [0.1, 0.8, 0.05, 0.05])
        preds = self.model.predict(img_array)
        # On prend l'index le plus élevé (ex: index 1 = Meningioma)
        idx = np.argmax(preds[0])
        return {'class_name': self.class_names[idx], 'confidence': float(preds[0][idx])}

# Bloc pour lancer l'entraînement via "python model.py"
if __name__ == "__main__":
    TRAIN_DIR = 'archive copie/Training'  
    MODEL_PATH = 'models/brain_tumor_classifier.h5'

    # Vérification auto du chemin (Colab vs Local)
    if not os.path.exists(TRAIN_DIR):
        if os.path.exists("/content/drive/MyDrive/TP3/archive copie/Training"):
            TRAIN_DIR = "/content/drive/MyDrive/TP3/archive copie/Training"
    
    if os.path.exists(TRAIN_DIR):
        classifier = BrainTumorClassifier()
        classifier.build_model()
        classifier.train(train_dir=TRAIN_DIR, epochs=15)
        classifier.save_model(MODEL_PATH)
        print("🚀 Modèle généré avec succès !")