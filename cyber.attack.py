import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression

# Practice data
data = {
    'Year': [2020, 2021, 2022, 2023, 2024, 2025],
    'Attacks': [1000, 1300, 1700, 2200, 2800, 3500]
}

df = pd.DataFrame(data)

# Input and output
X = df[['Year']]
y = df['Attacks']

# Model
model = LinearRegression()
model.fit(X, y)

# Prediction for 2075
future = pd.DataFrame({'Year': [2075]})
prediction = model.predict(future)

print("Predicted Cyber Attacks in 2075:", round(prediction[0]))

# Add prediction to graph data
graph_data = pd.DataFrame({
    'Year': [2020, 2021, 2022, 2023, 2024, 2025, 2075],
    'Attacks': list(y) + [prediction[0]]
})

# Bar Graph
plt.bar(
    graph_data['Year'].astype(str),
    graph_data['Attacks']
)

plt.xlabel("Year")
plt.ylabel("Cyber Attacks")
plt.title("Cyber Attack Prediction")

plt.xticks(rotation=45)
plt.show()