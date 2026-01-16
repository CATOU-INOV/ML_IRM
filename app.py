from flask import Flask, render_template_string, request, jsonify
import os
from werkzeug.utils import secure_filename
import numpy as np
from app.model import BrainTumorClassifier
from app.utils import preprocess_image, get_class_description

# --- CONFIGURATION ---
UPLOAD_FOLDER = 'uploads'
ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg'}
MAX_FILE_SIZE = 16 * 1024 * 1024

app = Flask(__name__, template_folder='.')

app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
app.config['MAX_CONTENT_LENGTH'] = MAX_FILE_SIZE
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

# Charger le modèle
classifier = BrainTumorClassifier()
model_path = 'models/model_cerveau_final.h5' # <--- Vérifie que c'est le bon nom

try:
    classifier.load_model(model_path)
    print(f"✅ Modèle chargé : {model_path}")
except Exception as e:
    print(f"❌ Erreur chargement modèle : {e}")

def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

# --- ROUTES ---

@app.route("/", methods=["GET"])
def home():
    # On lit ton fichier interface.html (Le bleu que tu as sauvegardé)
    try:
        with open("interface.html", "r", encoding="utf-8") as f:
            return render_template_string(f.read())
    except Exception as e:
        return f"Erreur de lecture de interface.html : {e}"

@app.route("/predict", methods=["POST"])
def predict():
    if 'image' not in request.files:
        return jsonify({'error': 'Aucun fichier envoyé'}), 400

    image_file = request.files['image']

    if image_file.filename == '':
        return jsonify({'error': 'Aucun fichier sélectionné'}), 400

    if not allowed_file(image_file.filename):
        return jsonify({'error': 'Format non autorisé'}), 400

    filename = secure_filename(image_file.filename)
    filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
    image_file.save(filepath)

    try:
        # Prétraitement
        img_array = preprocess_image(filepath)

        if classifier.model is None:
            return jsonify({'error': 'Modèle non chargé'}), 500

        # Prédiction
        preds = classifier.model.predict(img_array)
        
        result_index = np.argmax(preds)
        confidence_score = float(np.max(preds))
        predicted_class = classifier.class_names[result_index]
        
        # Le dictionnaire attendu par ton interface bleue
        probas_dict = {cls: float(score) for cls, score in zip(classifier.class_names, preds[0])}

        # Réponse JSON formatée pour ton HTML
        response = {
            'class_name': predicted_class,  # Clé attendue par le JS
            'confidence': confidence_score, # Clé attendue par le JS
            'probabilities': probas_dict,   # Clé attendue par le JS
            'description': get_class_description(predicted_class)
        }

        os.remove(filepath)
        return jsonify(response)

    except Exception as e:
        return jsonify({'error': f'Erreur : {str(e)}'}), 500

# API Routes supplémentaires
@app.route("/classes", methods=["GET"])
def get_classes():
    return jsonify({cls: get_class_description(cls) for cls in classifier.class_names}), 200

if __name__ == "__main__":
    app.run(debug=True, host="0.0.0.0", port=8000)