"""Streamlit interface for the Customer Churn Prediction API."""

import pandas as pd
import requests
import streamlit as st

API_URL = "http://127.0.0.1:8000"

st.set_page_config(
    page_title="Customer Churn Prediction",
    page_icon="📊",
    layout="centered",
)

st.title("📊 Customer Churn Prediction")
st.write("Estimez le risque de départ d'un client.")

# API status
st.sidebar.title("État de l'API")

try:
    api_status = requests.get(f"{API_URL}/docs", timeout=3)

    if api_status.status_code == 200:
        st.sidebar.success("API connectée")
    else:
        st.sidebar.warning(f"API disponible : {api_status.status_code}")

except requests.exceptions.RequestException:
    st.sidebar.error("API inaccessible")

st.sidebar.caption(f"Adresse : {API_URL}")

# Application tabs
tab_prediction, tab_retrain, tab_csv = st.tabs(
    ["Prédiction", "Réentraînement", "Prédiction CSV"]
)

# TAB 1: CUSTOMER PREDICTION
with tab_prediction:
    st.header("Informations du client")

    with st.form("customer_form"):
        credit_score = st.number_input(
            "Credit Score",
            min_value=350,
            max_value=850,
            value=650,
            step=1,
        )

        gender = st.selectbox(
            "Genre",
            options=["Femme", "Homme"],
        )

        age = st.number_input(
            "Âge",
            min_value=1,
            max_value=100,
            value=35,
        )

        tenure = st.number_input(
            "Ancienneté (années)",
            min_value=0,
            max_value=10,
            value=5,
        )

        balance = st.number_input(
            "Solde du compte",
            min_value=0.0,
            max_value=250000.0,
            value=50000.0,
            step=1000.0,
        )

        num_products = st.selectbox(
            "Nombre de produits",
            options=[1, 2, 3, 4],
            index=0,
        )

        has_cr_card = st.selectbox(
            "Carte de crédit ?",
            options=["Oui", "Non"],
        )

        is_active_member = st.selectbox(
            "Client actif ?",
            options=["Oui", "Non"],
        )

        estimated_salary = st.number_input(
            "Salaire estimé",
            min_value=0.0,
            max_value=200000.0,
            value=50000.0,
            step=1000.0,
        )

        submitted = st.form_submit_button(
            "Prédire le risque de départ",
            use_container_width=True,
        )

    if submitted:
        payload = {
            "CreditScore": int(credit_score),
            "Gender": 0 if gender == "Femme" else 1,
            "Age": int(age),
            "Tenure": int(tenure),
            "Balance": float(balance),
            "NumOfProducts": int(num_products),
            "HasCrCard": 1 if has_cr_card == "Oui" else 0,
            "IsActiveMember": (1 if is_active_member == "Oui" else 0),
            "EstimatedSalary": float(estimated_salary),
        }

        try:
            with st.spinner("Analyse en cours..."):
                response = requests.post(
                    f"{API_URL}/predict",
                    json=payload,
                    timeout=15,
                )

            if response.status_code == 200:
                result = response.json()
                prediction = int(result["prediction"])

                st.subheader("Résultat de la prédiction")

                if prediction == 1:
                    st.error("⚠️ Risque de départ détecté.")
                else:
                    st.success("✅ Aucun risque de départ détecté.")

                st.metric("Prédiction du modèle", prediction)

            elif response.status_code == 422:
                st.error("Données invalides.")
                st.json(response.json())

            elif response.status_code == 500:
                st.error("Erreur interne de prédiction.")
                st.json(response.json())

            else:
                st.error(f"Erreur API : HTTP {response.status_code}")
                st.write(response.text)

        except requests.exceptions.ConnectionError:
            st.error("API inaccessible. Vérifiez son démarrage.")

        except requests.exceptions.Timeout:
            st.error("Délai dépassé. Réessayez.")

        except requests.exceptions.RequestException as exc:
            st.error(f"Erreur de communication : {exc}")

        except (KeyError, ValueError):
            st.error("Réponse API invalide.")

# TAB 2: MODEL RETRAINING
with tab_retrain:
    st.header("Réentraînement du modèle")

    st.write("Choisissez les hyperparamètres du Random Forest.")

    with st.form("retrain_form"):
        n_estimators = st.slider(
            "Nombre d'arbres",
            min_value=10,
            max_value=500,
            value=100,
            step=10,
        )

        max_depth = st.slider(
            "Profondeur maximale",
            min_value=1,
            max_value=50,
            value=10,
        )

        min_samples_split = st.slider(
            "Nombre minimal d'échantillons pour diviser un nœud",
            min_value=2,
            max_value=20,
            value=2,
        )

        retrain_submitted = st.form_submit_button(
            "Réentraîner le modèle",
            use_container_width=True,
        )

    if retrain_submitted:
        retrain_payload = {
            "n_estimators": n_estimators,
            "max_depth": max_depth,
            "min_samples_split": min_samples_split,
        }

        try:
            with st.spinner("Réentraînement en cours..."):
                response = requests.post(
                    f"{API_URL}/retrain",
                    json=retrain_payload,
                    timeout=120,
                )

            if response.status_code == 200:
                result = response.json()

                st.success("Modèle réentraîné avec succès !")
                st.json(result)

            elif response.status_code == 422:
                st.error("Paramètres invalides.")
                st.json(response.json())

            else:
                st.error(f"Erreur API : HTTP {response.status_code}")
                st.write(response.text)

        except requests.exceptions.ConnectionError:
            st.error("API inaccessible.")

        except requests.exceptions.Timeout:
            st.error("Le réentraînement a dépassé le délai.")

        except requests.exceptions.RequestException as exc:
            st.error(f"Erreur de communication : {exc}")

# TAB 3: CSV BATCH PREDICTION
with tab_csv:
    st.header("Prédiction en masse avec CSV")

    st.write("Importez un fichier CSV contenant les informations des clients.")

    uploaded_file = st.file_uploader(
        "Choisir un fichier CSV",
        type=["csv"],
    )

    if uploaded_file is not None:
        try:
            data = pd.read_csv(uploaded_file)

            st.subheader("Données importées")
            st.dataframe(data.head())

            required_columns = [
                "CreditScore",
                "Gender",
                "Age",
                "Tenure",
                "Balance",
                "NumOfProducts",
                "HasCrCard",
                "IsActiveMember",
                "EstimatedSalary",
            ]
            missing_columns = []

            for column in required_columns:
                if column not in data.columns:
                    missing_columns.append(column)

            if missing_columns:
                st.error(f"Colonnes manquantes : {missing_columns}")

            elif data.empty:
                st.warning("Le fichier CSV est vide.")

            elif data[required_columns].isnull().any().any():
                st.error("Le CSV contient des valeurs manquantes.")

            elif st.button("Prédire tous les clients"):
                predictions = []

                with st.spinner("Prédictions en cours..."):
                    for _, row in data.iterrows():
                        payload = {
                            "CreditScore": int(row["CreditScore"]),
                            "Gender": int(row["Gender"]),
                            "Age": int(row["Age"]),
                            "Tenure": int(row["Tenure"]),
                            "Balance": float(row["Balance"]),
                            "NumOfProducts": int(row["NumOfProducts"]),
                            "HasCrCard": int(row["HasCrCard"]),
                            "IsActiveMember": int(row["IsActiveMember"]),
                            "EstimatedSalary": float(row["EstimatedSalary"]),
                        }

                        response = requests.post(
                            f"{API_URL}/predict",
                            json=payload,
                            timeout=15,
                        )
                        response.raise_for_status()

                        predictions.append(int(response.json()["prediction"]))

                data["Prediction"] = predictions

                st.success("Prédictions terminées !")
                st.subheader("Résultats")
                st.dataframe(data)

        except pd.errors.ParserError:
            st.error("Format CSV invalide.")

        except UnicodeDecodeError:
            st.error("Encodage du fichier CSV non reconnu.")

        except requests.exceptions.RequestException as exc:
            st.error(f"Erreur API : {exc}")

        except (ValueError, KeyError, TypeError) as exc:
            st.error(f"Erreur dans les données CSV : {exc}")
