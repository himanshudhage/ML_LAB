# Import required libraries
import pandas as pd                   # For reading and handling CSV data
import matplotlib.pyplot as plt        # For plotting graphs
from sklearn.linear_model import LogisticRegression  # For creating logistic regression model

# Read the dataset from CSV file
data = pd.read_csv('/content/Logistic Regression - Sheet1.csv')

# Separate independent variable (input) and dependent variable (output)
x = data.drop(['Target'], axis=1)   # Input features (example: marks, hours, etc.)
y = data['Target']                  # Output (0 or 1)

# Create and train the Logistic Regression model
model = LogisticRegression()
model.fit(x, y)

# Print the coefficients and intercept
print("Coefficient:", model.coef_)
print("Intercept:", model.intercept_)

# Predict output for given inputs
print("Predict(10):", model.predict([[10]]))
print("Predict(30):", model.predict([[30]]))

# Plot data points (for binary classification)
plt.scatter(x, y, color='blue', label='Actual Data')

# Plot logistic curve
import numpy as np
x_range = np.linspace(min(x.values), max(x.values), 100)
y_prob = model.predict_proba(x_range.reshape(-1, 1))[:, 1]   # Probability of class 1
plt.plot(x_range, y_prob, color='red', label='Logistic Curve')

# Add labels, title, and legend
plt.xlabel("Input Feature (e.g., Marks)")
plt.ylabel("Target (0 or 1)")
plt.title("Logistic Regression Plot")
plt.legend()
plt.show()