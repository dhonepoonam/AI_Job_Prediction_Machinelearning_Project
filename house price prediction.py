import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression

# Dataset
data = {
    'Years': [1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
    'Price': [25, 27, 30, 33, 36, 40, 43, 47, 51, 55]
}

df = pd.DataFrame(data)

# Input and Target
X = df[['Years']]
y = df['Price']

# Create model
model = LinearRegression()

# Train model
model.fit(X, y)

# Predict price after 5 years
prediction = model.predict(
    pd.DataFrame([[5]], columns=['Years'])
)

print("Predicted Plot Price after 5 years:", prediction[0], "Lakh")

# Graph
plt.scatter(X, y, label='Actual Price')
plt.plot(X, model.predict(X), label='Regression Line')

plt.xlabel("Years")
plt.ylabel("Plot Price (Lakh)")
plt.title("Plot Price Prediction")
plt.legend()
plt.show()