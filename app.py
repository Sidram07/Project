import joblib
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Titanic Survival Predictor", page_icon="🚢")

FEATURES = ["pclass", "sex", "age", "fare"]


@st.cache_resource
def load_model():
    return joblib.load("model.joblib")


st.title("🚢 Would this passenger have survived?")
st.write("An educational decision-tree model trained on the Titanic passenger list.")

col1, col2 = st.columns(2)
with col1:
    pclass = st.selectbox("Ticket class", [1, 2, 3], index=2)
    sex = st.radio("Sex", ["female", "male"], horizontal=True)
with col2:
    age = st.slider("Age", 1, 80, 30)
    fare = st.slider("Fare paid (£)", 0, 500, 30)

if st.button("Predict", type="primary"):
    try:
        model = load_model()
    except FileNotFoundError:
        st.error("The model file is missing. Run train_and_save.py first.")
        st.stop()
    except Exception:
        st.error("The model could not be loaded. Check your scikit-learn version.")
        st.stop()

    try:
        row = pd.DataFrame(
            [[pclass, 1 if sex == "female" else 0, age, fare]], columns=FEATURES
        )
        chance = model.predict_proba(row)[0][1]
    except Exception:
        st.error("Something is wrong with the inputs. Please adjust them and retry.")
        st.stop()

    st.metric("Estimated chance of survival", f"{chance:.0%}")
    st.progress(float(chance))

st.caption(
    "A learning exercise. It describes a historical dataset and is not advice. "
    "No personal data is collected."
)
