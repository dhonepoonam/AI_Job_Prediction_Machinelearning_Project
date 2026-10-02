import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression

# Dataset
data = {
    "Experience": [1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
    "Salary": [3000, 4000, 5000, 6000, 7000, 8000, 9000, 10000, 11000, 12000]
}

df = pd.DataFrame(data)

# Input and Target
X = df[["Experience"]]
y = df["Salary"]

# Create model
model = LinearRegression()

# Train model
model.fit(X, y)

# Prediction
experience = [[15]]
prediction = model.predict(experience)

print("Predicted Salary for 15 years experience:", prediction[0])

# Graph
plt.scatter(X, y)
plt.plot(X, model.predict(X))
plt.xlabel("Experience (Years)")
plt.ylabel("Salary")
plt.title("Experience vs Salary")
plt.show()
