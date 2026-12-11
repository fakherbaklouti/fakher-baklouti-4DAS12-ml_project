# Atelier 5 - commandes du projet (à lancer dans WSL, venv activé)
PYTHON = python
PIPELINE = $(PYTHON) pipeline_prefect.py --flow

.PHONY: mlflow mlflow-stop prefect train runs register all code api ui clean

# Étape 06 : démarrer / arrêter MLflow (via le flow Prefect « mlflow »)
mlflow:
	$(PIPELINE) mlflow

mlflow-stop:
	$(PIPELINE) mlflow-stop

# Serveur Prefect (port 4200), s'il ne tourne pas déjà
prefect:
	@curl -s http://127.0.0.1:4200/api/health >/dev/null 2>&1 && echo "Prefect tourne déjà" || \
	( nohup prefect server start > prefect.log 2>&1 & sleep 15; echo "Prefect : http://127.0.0.1:4200" )

# Étape 03 : un entraînement = un run MLflow
train:
	$(PIPELINE) train

# Étape 04 : trois entraînements avec des hyperparamètres différents
runs:
	$(PIPELINE) train --n-estimators 50 --max-depth 5
	$(PIPELINE) train --n-estimators 100 --max-depth 10
	$(PIPELINE) train --n-estimators 200 --max-depth 10 --min-samples-split 5

# Étape 05 : meilleur run -> @champion, 2e -> @challenger
register:
	$(PIPELINE) register

all:
	$(PIPELINE) all

code:
	$(PIPELINE) code

api:
	$(PIPELINE) api

ui:
	$(PIPELINE) ui

clean:
	$(PIPELINE) clean
