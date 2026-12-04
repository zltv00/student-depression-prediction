
import streamlit as st
import pandas as pd
import joblib
import tensorflow as tf

model = tf.keras.models.load_model(
    "depression_model.keras",
    compile=False
)

preprocessor = joblib.load("preprocessor.pkl")

num_cols = list(preprocessor.transformers_[0][2])
cat_cols = list(preprocessor.transformers_[1][2])

encoder = preprocessor.named_transformers_["cat"]
categories = encoder.categories_

st.title("Prédiction de la dépression étudiante")
st.write("Renseignez les informations de l'étudiant.")

with st.form("student_form"):

    inputs = {}

    st.subheader("Informations numériques")

    for col in num_cols:
        inputs[col] = st.number_input(
            col,
            value=0.0
        )

    st.subheader("Informations catégorielles")

    for col, values in zip(cat_cols, categories):
        inputs[col] = st.selectbox(
            col,
            options=list(values)
        )

    submitted = st.form_submit_button("Prédire")

if submitted:

    input_df = pd.DataFrame([inputs])

    X_input = preprocessor.transform(input_df)

    probability = float(
        model.predict(X_input, verbose=0)[0][0]
    )

    st.subheader("Résultat")

    if probability >= 0.5:
        st.warning("Prédiction du modèle : Yes")
    else:
        st.success("Prédiction du modèle : No")

    st.write(
        f"Probabilité estimée de la classe Yes : {probability:.2%}"
    )

    st.caption(
        "Cette prédiction est un résultat statistique du modèle, "
        "pas un diagnostic médical."
    )
