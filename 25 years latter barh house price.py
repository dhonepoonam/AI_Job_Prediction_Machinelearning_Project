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

# Predict price for 1 to 25 years
future_years = pd.DataFrame({'Years': range(1, 26)})
future_years['Predicted_Price'] = model.predict(future_years[['Years']])

# Print predictions
print(future_years)

# Horizontal Bar Chart
plt.barh(
    future_years['Years'],
    future_years['Predicted_Price']
)

plt.xlabel("Predicted Plot Price (Lakh)")
plt.ylabel("Years")
plt.title("Plot Price Prediction for 25 Years")

plt.show()