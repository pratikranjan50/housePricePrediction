"""
HOUSE PRICE PREDICTOR - WEB APP (beginner version)
==================================================
Before using this app:
    1. Run   python house_price_beginner.py   once.
       It creates a folder called 'model_files' (the trained model).
    2. Install Streamlit:   pip install streamlit
    3. Start the app:       streamlit run app.py
       Your browser opens the app automatically.

Keep app.py, the 'model_files' folder and house_price_beginner.py in the same folder.
"""

import json

import joblib
import numpy as np
import pandas as pd
import streamlit as st

# -------------------------------------------------------------------------------------
# 1. Page title
# -------------------------------------------------------------------------------------
st.set_page_config(page_title="House Price Predictor", page_icon="🏠")
st.title("🏠 House Price Predictor")
st.write("Enter the details of a house and the model will estimate its price.")


# -------------------------------------------------------------------------------------
# 2. Load the files saved by house_price_beginner.py
#    @st.cache_resource means "load only once", so the app stays fast.
# -------------------------------------------------------------------------------------
@st.cache_resource
def load_files():
    model = joblib.load("model_files/model.joblib")
    encoder = joblib.load("model_files/encoder.joblib")
    with open("model_files/columns.json") as f:
        columns = json.load(f)
    lookup = pd.read_csv("model_files/locality_lookup.csv")
    return model, encoder, columns, lookup


try:
    model, encoder, columns, lookup = load_files()
except FileNotFoundError:
    st.error("Model files not found. Please run `python house_price_beginner.py` first.")
    st.stop()


# -------------------------------------------------------------------------------------
# 3. Input boxes
# -------------------------------------------------------------------------------------
st.subheader("House details")

col1, col2 = st.columns(2)
with col1:
    area = st.number_input("Area (sq ft)", min_value=150, max_value=10000, value=1200, step=50)
    bhk = st.number_input("Number of bedrooms (BHK)", min_value=1, max_value=10, value=2)
    posted_by = st.selectbox("Posted by", ["Owner", "Dealer", "Builder"])
with col2:
    city = st.selectbox("City", sorted(lookup["CITY"].unique()),
                        index=sorted(lookup["CITY"].unique()).index("Bangalore")
                        if "Bangalore" in set(lookup["CITY"]) else 0)
    # Only show the localities that belong to the chosen city
    localities = sorted(lookup.loc[lookup["CITY"] == city, "ADDRESS"])
    address = st.selectbox("Locality", localities)

st.write("**More details**")
c1, c2, c3, c4 = st.columns(4)
rera = c1.checkbox("RERA approved")
resale = c2.checkbox("Resale", value=True)
under_construction = c3.checkbox("Under construction")
is_rk = c4.checkbox("RK (1 room + kitchen)")


# -------------------------------------------------------------------------------------
# 4. Predict when the button is clicked
# -------------------------------------------------------------------------------------
if st.button("Predict price", type="primary"):

    # Latitude / longitude: use the typical coordinates of the chosen locality
    place = lookup[lookup["ADDRESS"] == address].iloc[0]

    # Build one row with ALL the columns the model expects (start with zeros)
    house = pd.DataFrame(0.0, index=[0], columns=columns)
    house["LOG_SQFT"] = np.log(area)
    house["BHK"] = bhk
    house["SQFT_PER_BHK"] = area / bhk
    house["IS_RK"] = int(is_rk)
    house["RERA"] = int(rera)
    house["RESALE"] = int(resale)
    house["UNDER_CONSTRUCTION"] = int(under_construction)
    house["LAT"] = place["LAT"]
    house["LON"] = place["LON"]
    house["LOCALITY_PRICE"] = encoder.transform(pd.DataFrame({"ADDRESS": [address]}))[0, 0]

    # Switch on the 0/1 columns for the chosen poster type and city
    if f"POSTED_BY_{posted_by}" in house.columns:
        house[f"POSTED_BY_{posted_by}"] = 1
    if f"CITY_{city}" in house.columns:
        house[f"CITY_{city}"] = 1

    # The model predicts log(price), so convert back to lacs
    price_lacs = float(np.expm1(model.predict(house))[0])

    st.success(f"Estimated price: **₹ {price_lacs:,.1f} lacs**  (≈ ₹ {price_lacs / 100:,.2f} crore)")
    st.caption("A typical prediction is within about 13% of the real asking price, "
               "but this is only an estimate.")
