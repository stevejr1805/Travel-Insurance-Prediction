import streamlit as st    #import ibraries
import pandas as pd     

import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, classification_report
from sklearn import tree
import matplotlib.pyplot as plt
#train_test_split → splits dataset into training/testing sets
#DecisionTreeClassifier → machine learning algorithm
#accuracy_score, classification_report → evaluation metrics
#tree → for visualizing the decision tree
#matplotlib → for plotting


# Streamlit Page Config
st.set_page_config(page_title="Travel Insurance Prediction", layout="centered")
st.title("🧳 Travel Insurance Prediction using Decision Tree")

# ---------------------- Load and Prepare Data ----------------------
@st.cache_data
def load_data():
    data = pd.read_csv("TravelInsurancePrediction.csv")
    data.drop(columns=["Unnamed: 0"], inplace=True)
    data["TravelInsurance"] = data["TravelInsurance"].map({0: "Not Purchased", 1: "Purchased"})
    data["GraduateOrNot"] = data["GraduateOrNot"].map({"No": 0, "Yes": 1})
    data["FrequentFlyer"] = data["FrequentFlyer"].map({"No": 0, "Yes": 1})
    data["EverTravelledAbroad"] = data["EverTravelledAbroad"].map({"No": 0, "Yes": 1})
    return data

data = load_data()
st.subheader("📊 Dataset Preview")
st.dataframe(data.head())

# ---------------------- Train Model ----------------------
x = np.array(data[["Age", "GraduateOrNot", "AnnualIncome", "FamilyMembers",
                   "ChronicDiseases", "FrequentFlyer", "EverTravelledAbroad"]])
y = np.array(data["TravelInsurance"])
xtrain, xtest, ytrain, ytest = train_test_split(x, y, test_size=0.10, random_state=42)
model = DecisionTreeClassifier(criterion="entropy", max_depth=5, random_state=42)
model.fit(xtrain, ytrain)
predictions = model.predict(xtest)
acc = accuracy_score(ytest, predictions)

st.markdown(f"### ✅ Model Accuracy: **{acc:.2f}**")
st.text(classification_report(ytest, predictions))

# ---------------------- User Input Section ----------------------
st.sidebar.header("🔍 Enter Customer Details for Prediction")

age = st.sidebar.slider("Age", 18, 80, 30)
graduate = st.sidebar.selectbox("Graduate or Not", ("Yes", "No"))
income = st.sidebar.number_input("Annual Income (in ₹)", min_value=10000, max_value=2000000, value=500000, step=10000)
family = st.sidebar.slider("Number of Family Members", 1, 10, 3)
chronic = st.sidebar.selectbox("Chronic Diseases", ("Yes", "No"))
frequent = st.sidebar.selectbox("Frequent Flyer", ("Yes", "No"))
travelled = st.sidebar.selectbox("Ever Travelled Abroad", ("Yes", "No"))

# Convert to numeric format
input_data = np.array([[
    age,
    1 if graduate == "Yes" else 0,
    income,
    family,
    1 if chronic == "Yes" else 0,
    1 if frequent == "Yes" else 0,
    1 if travelled == "Yes" else 0
]])

# ---------------------- Prediction ----------------------
if st.sidebar.button("🔮 Predict Travel Insurance"):
    prediction = model.predict(input_data)[0]
    st.subheader("🎯 Prediction Result")
    if prediction == "Purchased":
        st.success("✅ The customer is **likely to purchase** travel insurance.")
    else:
        st.error("❌ The customer is **not likely to purchase** travel insurance.")

# ---------------------- Decision Tree Visualization ----------------------
st.subheader("🌳 Decision Tree Visualization")

fig, ax = plt.subplots(figsize=(15, 8))
tree.plot_tree(
    model,
    filled=True,
    feature_names=[
        "Age", "GraduateOrNot", "AnnualIncome",
        "FamilyMembers", "ChronicDiseases",
        "FrequentFlyer", "EverTravelledAbroad"
    ],
    class_names=["Not Purchased", "Purchased"],
    ax=ax
)
st.pyplot(fig)

# ---------------------- Footer ----------------------
st.write("---")
st.caption("Developed by Steve James | Salvias | Luminar Technolab")
