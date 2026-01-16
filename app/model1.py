import os
import numpy as np
import cv2
import tensorflow as tf
from tensorflow.keras import layers, models, optimizers
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping

# Configuration
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'
IMG_SIZE = 224
BATCH_SIZE = 32
CLASSES = ['glioma', 'meningioma', 'notumor', 'pituitary']

def apply_gaussian_blur(img):
    """Applique un flou gaussien pour réduire le bruit (OpenCV)."""
    try:
        img_uint8 = np.array(img, dtype=np.uint8)
        blurred = cv2.GaussianBlur(img_uint8, (5, 5), 0)
        return blurred.astype('float32')
    except Exception:
        return img

class BrainTumorClassifier:
    def __init__(self, img_size=IMG_SIZE, num_classes=4):
        self.img_size = img_size
        self.num_classes = num_classes
        self.model = None
        self.class_names = CLASSES

    def build_model(self):
        """Construit l'architecture MobileNetV2 (Transfer Learning)."""
        base_model = MobileNetV2(
            input_shape=(self.img_size, self.img_size, 3),
            include_top=False,
            weights='imagenet'
        )
        base_model.trainable = False

        self.model = models.Sequential([
            base_model,
            layers.GlobalAveragePooling2D(),
            layers.Dense(128, activation='relu'),
            layers.Dropout(0.5),
            layers.Dense(self.num_classes, activation='softmax')
        ])

        self.model.compile(
            optimizer=optimizers.Adam(learning_rate=0.001),
            loss='categorical_crossentropy',
            metrics=['accuracy']
        )

    def train(self, train_dir, epochs=15):
        """Lance l'entraînement avec Data Augmentation et prétraitement."""
        train_datagen = ImageDataGenerator(
            rescale=1./255,
            rotation_range=15,
            width_shift_range=0.1,
            height_shift_range=0.1,
            horizontal_flip=True,
            zoom_range=0.1,
            validation_split=0.2,
            preprocessing_function=apply_gaussian_blur
        )

        train_generator = train_datagen.flow_from_directory(
            train_dir,
            target_size=(self.img_size, self.img_size),
            batch_size=BATCH_SIZE,
            class_mode='categorical',
            subset='training'
        )

        val_generator = train_datagen.flow_from_directory(
            train_dir,
            target_size=(self.img_size, self.img_size),
            batch_size=BATCH_SIZE,
            class_mode='categorical',
            subset='validation'
        )

        callbacks = [
            EarlyStopping(monitor='val_accuracy', patience=5, restore_best_weights=True)
        ]

        self.history = self.model.fit(
            train_generator,
            epochs=epochs,
            validation_data=val_generator,
            callbacks=callbacks
        )
        return self.history

    def save_model(self, filepath='models/brain_tumor_classifier.h5'):
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        self.model.save(filepath)
        print(f"Modèle sauvegardé : {filepath}")

    def load_model(self, filepath='models/brain_tumor_classifier.h5'):
        if os.path.exists(filepath):
            self.model = models.load_model(filepath)
            print(f"Modèle chargé : {filepath}")
        else:
            raise FileNotFoundError(f"Fichier modèle introuvable : {filepath}")

    def predict(self, img_array):
        if self.model is None:
            raise Exception("Le modèle n'est pas chargé.")
        
        predictions = self.model.predict(img_array)
        class_index = np.argmax(predictions[0])
        confidence = float(np.max(predictions[0]))
        
        return {
            'class_name': self.class_names[class_index],
            'confidence': confidence,
            'probabilities': {
                self.class_names[i]: float(predictions[0][i]) 
                for i in range(len(self.class_names))
            }
        }

if __name__ == "__main__":
    # Configuration pour exécution directe (Entraînement)
    TRAIN_DIR = 'archive copie/Training'
    MODEL_PATH = 'models/brain_tumor_classifier.h5'

    # Support Google Colab / Drive
    if not os.path.exists(TRAIN_DIR) and os.path.exists("/content/drive/MyDrive/TP3/archive copie/Training"):
        TRAIN_DIR = "/content/drive/MyDrive/TP3/archive copie/Training"

    if os.path.exists(TRAIN_DIR):
        print("Démarrage de l'entraînement...")
        classifier = BrainTumorClassifier()
        classifier.build_model()
        classifier.train(train_dir=TRAIN_DIR, epochs=15)
        classifier.save_model(MODEL_PATH)
        print("Terminé.")
    else:
        print(f"Erreur : Dossier {TRAIN_DIR} introuvable.")