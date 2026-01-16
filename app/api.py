"""
API Flask pour la classification de tumeurs cerebrales
"""
from flask import Flask, request, jsonify, render_template_string
import os
from werkzeug.utils import secure_filename
from app.model import BrainTumorClassifier
from app.utils import preprocess_image_from_upload, get_class_description

# Configuration
UPLOAD_FOLDER = 'uploads'
ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg'}
MAX_FILE_SIZE = 16 * 1024 * 1024  # 16MB

# Initialisation de l'application Flask
app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
app.config['MAX_CONTENT_LENGTH'] = MAX_FILE_SIZE

# Creer le dossier uploads s'il n'existe pas
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

# Chargement du modele
classifier = BrainTumorClassifier()
model_path = 'models/brain_tumor_classifier.h5'

try:
    classifier.load_model(model_path)
    print("Modele charge avec succes")
except Exception as e:
    print(f"Erreur lors du chargement du modele : {e}")

def allowed_file(filename):
    """Verifie si l'extension du fichier est autorisee"""
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

# Route GET "/" - Page d'accueil
@app.route('/')
def home():
    """Page d'accueil avec le formulaire d'upload"""
    from app.api import HTML_TEMPLATE  # On suppose que le template HTML est dans le même module
    return render_template_string(HTML_TEMPLATE)

# Route POST "/predict" - Upload et prediction
@app.route('/predict', methods=['POST'])
def predict():
    """Endpoint pour upload d'image et prediction"""
    try:
        if 'image' not in request.files:
            return jsonify({'error': 'No image file provided'}), 400

        file = request.files['image']

        if file.filename == '':
            return jsonify({'error': 'No selected file'}), 400

        if not allowed_file(file.filename):
            return jsonify({'error': 'Invalid file type. Allowed: JPG, PNG'}), 400

        # Pretraitement
        img_array = preprocess_image_from_upload(file)  # numpy array avec batch dimension

        # Prediction
        prediction = classifier.predict(img_array)

        return jsonify(prediction), 200

    except Exception as e:
        return jsonify({'error': str(e)}), 500

# Route GET "/health" - Health check
@app.route('/health', methods=['GET'])
def health():
    """Health check endpoint"""
    model_loaded = classifier.model is not None
    return jsonify({
        'status': 'healthy' if model_loaded else 'degraded',
        'model_loaded': model_loaded
    }), 200

# Route GET "/model/info" - Informations sur le modele
@app.route('/model/info', methods=['GET'])
def model_info():
    """Retourne des informations sur le modele"""
    return jsonify({
        'model_type': 'CNN (MobileNetV2)',
        'classes': classifier.class_names,
        'input_size': [classifier.img_size, classifier.img_size, 3]
    }), 200

# Route GET "/classes" - Liste des classes
@app.route('/classes', methods=['GET'])
def get_classes():
    """Retourne la liste des classes avec descriptions"""
    classes_info = {cls: get_class_description(cls) for cls in classifier.class_names}
    return jsonify(classes_info), 200

# Gestion des erreurs
@app.errorhandler(404)
def not_found(error):
    return jsonify({'error': 'Endpoint not found'}), 404

@app.errorhandler(413)
def file_too_large(error):
    return jsonify({'error': 'File too large. Maximum size is 16MB'}), 413

@app.errorhandler(500)
def internal_error(error):
    return jsonify({'error': 'Internal server error'}), 500

if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=8000)
