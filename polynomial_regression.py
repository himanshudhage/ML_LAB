import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import PolynomialFeatures

# Read dataset
data = pd.read_csv('/content/Polynomial Regression - Sheet1.csv')

# Split data
x = data[['X']]    # Independent variable
y = data['Y']      # Dependent variable

# Convert X to polynomial features (degree 2)
poly = PolynomialFeatures(degree=2)
x_poly = poly.fit_transform(x)

# Train model
model = LinearRegression()
model.fit(x_poly, y)

# Predict and show results
print("Coefficients:", model.coef_)
print("Intercept:", model.intercept_)

# Plot
plt.scatter(x, y, color='blue', label='Actual Data')
plt.plot(x, model.predict(x_poly), color='red', label='Polynomial Fit')
plt.xlabel("X")
plt.ylabel("Y")
plt.title("Polynomial Regression")
plt.legend()
plt.show()
