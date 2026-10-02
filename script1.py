import pandas as pd
from sklearn.linear_model import LinearRegression

# Dataset
data = {
    'Experience': [1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
    'Salary': [25000, 30000, 38000, 42000, 50000, 58000, 65000, 70000, 80000, 90000]
}

df = pd.DataFrame(data)

# Input and Target
X = df[['Experience']]
y = df['Salary']

# Create model
model = LinearRegression()

# Train model
model.fit(X, y)

# Predict salary for 11 years experience
prediction = model.predict([[11]])

print("Predicted Salary:", prediction[0])
