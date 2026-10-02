import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression

# Dataset
data = {
    'Year': [2026, 2027, 2028, 2029, 2030],
    'Data_Sci': [70, 75, 80, 86, 92],
    'AI_ML': [65, 72, 80, 88, 96],
    'Cyber_Sec': [60, 66, 73, 80, 88],
    'Software_Dev': [75, 77, 79, 81, 83],
    'Data_Analyst': [68, 70, 72, 74, 76]
}

df = pd.DataFrame(data)

# Future years
future_years = pd.DataFrame({
    'Year': [2031, 2032, 2033, 2034, 2035]
})

jobs = [
    'Data_Sci',
    'AI_ML',
    'Cyber_Sec',
    'Software_Dev',
    'Data_Analyst'
]

# Prediction
for job in jobs:
    X = df[['Year']]
    y = df[job]

    model = LinearRegression()
    model.fit(X, y)

    future_years[job] = model.predict(
        future_years[['Year']]
    )

# Show prediction
print(future_years)

# Horizontal bar chart for 2035
plt.barh(
    jobs,
    future_years.iloc[-1][jobs]
)

plt.xlabel("Job Demand Index")
plt.ylabel("Jobs")
plt.title("IT Job Demand Prediction - 2035")

plt.show()