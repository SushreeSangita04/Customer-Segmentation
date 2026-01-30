import streamlit as st
import pandas as pd
import numpy as np
from sklearn.cluster import KMeans
import matplotlib.pyplot as plt
import seaborn as sns

st.set_page_config(page_title="Customer Segmentation", layout="centered")

st.title("Customer Segmentation App")
st.write("Enter customer details to predict their segment based on Income and Spending Score.")

# Load dataset
@st.cache_data
def load_data():
    return pd.read_csv('Mall_Customers.csv')

customer_data = load_data()

# Select features
X = customer_data.iloc[:, [3, 4]].values
X = pd.DataFrame(X, columns=['annual_income', 'spending_score'])

# Train model
kmeans = KMeans(n_clusters=5, init='k-means++', random_state=0)
X['segment'] = kmeans.fit_predict(X)

# User input
st.sidebar.header("Customer Input")
annual_income = st.sidebar.number_input("Annual Income ((1-200)$)", min_value=0, max_value=200, value=50)
spending_score = st.sidebar.number_input("Spending Score (1-100)", min_value=0, max_value=100, value=50)

if st.sidebar.button("Predict Segment"):
    input_data = np.array([[annual_income, spending_score]])
    prediction = kmeans.predict(input_data)[0]

    # Map cluster numbers to labels
    segment_labels = {
        0: "Average Customers",
        1: "High Income - High Spenders",
        2: "High Income - Low Spenders",
        3: "Low Income - Low Spenders",
        4: "Low Income - High Spenders"
    }

    label = segment_labels.get(prediction, "Unknown Segment")
    st.success(f"Predicted Customer Segment: {label}")

# Plot clusters
st.subheader("Customer Segments Visualization")
fig, ax = plt.subplots()
sns.scatterplot(data=X, x='annual_income', y='spending_score', hue='segment', palette='deep', ax=ax)
centroids = kmeans.cluster_centers_
ax.scatter(centroids[:, 0], centroids[:, 1], c='black', s=100, marker='X')
ax.set_xlabel("Annual Income")
ax.set_ylabel("Spending Score")
st.pyplot(fig)
