from __future__ import annotations
import os
import streamlit as st
import joblib
import pandas as pd
import numpy as np
from huggingface_hub import hf_hub_download
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.pipeline import Pipeline

st.set_page_config(page_title="Spaceship Titanic")
st.title("Spaceship Titanic Classifier")
st.write("Predict whether a passenger was transported to another dimension.")

REPO_ID = "selimyildirim18/spaceship_titanic"
FILENAME = "model.pkl"

class TitanicFeatureBuilder(BaseEstimator, TransformerMixin):
    def __init__(self, drop_first: bool = True):
        self.drop_first = drop_first
        self.columns_ = None

    def _fe(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()
        spend_cols = ["RoomService", "FoodCourt", "ShoppingMall", "Spa", "VRDeck"]

        cabin = df.get("Cabin", "")
        df["Deck"] = cabin.astype(str).str.split("/").str[0]
        df["CabinNum"] = cabin.astype(str).str.split("/").str[1]
        df["Side"] = cabin.astype(str).str.split("/").str[2]
        df["CabinNum"] = pd.to_numeric(df["CabinNum"], errors="coerce")

        for c in spend_cols:
            if c not in df.columns:
                df[c] = 0
            df[c] = pd.to_numeric(df[c], errors="coerce")

        df["TotalSpend"] = df[spend_cols].sum(axis=1)
        df["NoSpend"] = (df["TotalSpend"].fillna(0) == 0).astype(int)

        if "CryoSleep" in df.columns:
            df["CryoSleep"] = df["CryoSleep"].map(
                {True: True, False: False, "True": True, "False": False, 1: True, 0: False}
            ).fillna(False)
            mask = df["CryoSleep"] == True
            for c in spend_cols:
                df.loc[mask, c] = 0

        for col in ["PassengerId", "Name"]:
            if col in df.columns:
                df = df.drop(columns=[col])

        df = df.fillna(0)
        df = pd.get_dummies(df, drop_first=self.drop_first)
        return df

    def fit(self, X: pd.DataFrame, y=None):
        X_fe = self._fe(X)
        self.columns_ = X_fe.columns.tolist()
        return self

    def transform(self, X: pd.DataFrame):
        if self.columns_ is None:
            raise RuntimeError("TitanicFeatureBuilder is not fitted.")
        X_fe = self._fe(X)
        return X_fe.reindex(columns=self.columns_, fill_value=0)

@st.cache_resource
def load_models():
    try:
        model_path = hf_hub_download(repo_id=REPO_ID, filename=FILENAME)
        exported = joblib.load(model_path)

        if isinstance(exported, dict) and "models" in exported:
            models = exported["models"]
        elif isinstance(exported, dict) and "model" in exported:
            models = {exported.get("model_name", "model"): exported["model"]}
        else:
            models = {"model": exported}

        return models
    except Exception as e:
        st.error(f"Model yuklenemedi: {e}")
        return None

with st.spinner("Loading models..."):
    models = load_models()

if models is not None:
    model_choices = list(models.keys())
    model_choice = st.selectbox("Model", model_choices)

    st.subheader("Passenger Features")
    col1, col2 = st.columns(2)

    with col1:
        planet = st.selectbox("Home Planet", ["Earth", "Europa", "Mars"])
        cryo = st.checkbox("CryoSleep")
        cabin = st.text_input("Cabin (e.g. B/0/P)", value="B/0/P")
        dest = st.selectbox("Destination", ["TRAPPIST-1e", "55 Cancri e", "PSO J318.5-22"])
        age = st.number_input("Age", 0, 120, 27)
        vip = st.checkbox("VIP")

    with col2:
        room_svc = st.number_input("Room Service ($)", 0.0, 20000.0, 0.0, 10.0)
        food = st.number_input("Food Court ($)", 0.0, 20000.0, 0.0, 10.0)
        mall = st.number_input("Shopping Mall ($)", 0.0, 20000.0, 0.0, 10.0)
        spa = st.number_input("Spa ($)", 0.0, 20000.0, 0.0, 10.0)
        vr = st.number_input("VR Deck ($)", 0.0, 20000.0, 0.0, 10.0)

    if st.button("Predict"):
        X = pd.DataFrame([{
            "HomePlanet": planet,
            "CryoSleep": cryo,
            "Cabin": cabin,
            "Destination": dest,
            "Age": age,
            "VIP": vip,
            "RoomService": room_svc,
            "FoodCourt": food,
            "ShoppingMall": mall,
            "Spa": spa,
            "VRDeck": vr
        }])

        pipe = models[model_choice]

        if hasattr(pipe, "predict_proba"):
            p = float(pipe.predict_proba(X)[0][1])
        else:
            p = float(pipe.predict(X)[0])

        label = "Transported" if p >= 0.5 else "Not Transported"

        st.divider()
        st.subheader("Prediction")
        if p >= 0.5:
            st.success(f"**{label}**")
        else:
            st.error(f"**{label}**")

        col1, col2 = st.columns(2)
        col1.metric("P(Transported)", f"{p:.6f}")
        col2.metric("P(Transported) %", f"{p*100:.4f}%")
