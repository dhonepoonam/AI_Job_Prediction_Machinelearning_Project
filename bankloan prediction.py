
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

# Training Dataset
np.random.seed(42)
n = 500

data = pd.DataFrame({
    'Salary': np.random.randint(20000, 150000, n),
    'Age': np.random.randint(21, 60, n),
    'Credit_Score': np.random.randint(300, 850, n),
    'Current_Loan': np.random.randint(50000, 500000, n)
})

# Target: High Future Loan Demand
score = (
    data['Salary']/1000 * 0.3
    + data['Credit_Score'] * 0.1
    + data['Current_Loan']/10000 * 0.2
    - data['Age'] * 0.1
)

data['High_Demand'] = (score > 65).astype(int)

# Train Model
X = data[['Salary', 'Age', 'Credit_Score', 'Current_Loan']]
y = data['High_Demand']

model = make_pipeline(StandardScaler(), LogisticRegression())
model.fit(X, y)

# Five Customers
customers = pd.DataFrame({
    'Name': ['Rahul', 'Amit', 'Neha', 'Pooja', 'Rohan'],
    'Profile': ['IT Employee', 'Businessman', 'Doctor',
                'Teacher', 'Businessman'],
    'Salary': [50000, 120000, 90000, 30000, 140000],
    'Age': [28, 40, 35, 30, 45],
    'Credit_Score': [650, 800, 750, 600, 820],
    'Current_Loan': [200000, 300000, 250000, 150000, 350000]
})

# Predict Probability
features = customers[['Salary', 'Age', 'Credit_Score',
                      'Current_Loan']]

customers['Prediction_%'] = (
    model.predict_proba(features)[:, 1] * 100
)

customers['Prediction'] = model.predict(features)

# Increasing Order
customers = customers.sort_values('Prediction_%')

print(customers[['Name', 'Profile', 'Prediction_%', 'Prediction']])

# Column Graph
plt.figure(figsize=(10, 5))

bars = plt.bar(
    customers['Name'] + '\n' + customers['Profile'],
    customers['Prediction_%'],
    color='seagreen'
)

plt.bar_label(bars, fmt='%.1f%%', padding=3)
plt.xlabel('Customer Name and Work Profile')
plt.ylabel('High Future Loan Demand Probability (%)')
plt.title('Bank Customer Future Loan Demand Prediction')
plt.ylim(0, 110)
plt.tight_layout()
plt.show()
