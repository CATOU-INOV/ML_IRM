# 1. Utiliser une image de base Python légère
FROM python:3.9-slim
 
# 2. Définir le dossier de travail dans le conteneur
WORKDIR /app
 
# 3. Copier le fichier requirements
COPY requirements.txt .
 
# 4. Installer les dépendances avec un timeout augmenté (1000 secondes)
# On met aussi à jour pip avant, car les nouvelles versions gèrent mieux les téléchargements
RUN pip install --upgrade pip && \
    pip install --default-timeout=1000 --no-cache-dir -r requirements.txt
 
# 5. Copier tout le reste du projet
COPY . .
 
# 6. Exposer le port
EXPOSE 8000
 
# 7. Démarrage
CMD ["python", "app.py"]