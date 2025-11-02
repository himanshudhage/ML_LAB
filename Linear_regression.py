# Import required libraries
import pandas as pd                   # For reading and handling CSV data
import matplotlib.pyplot as plt        # For plotting graphs
from sklearn.linear_model import LinearRegression  # For creating linear regression model

# Read the dataset from CSV file
data = pd.read_csv('/content/Linear Regression - Sheet1.csv')

# Separate the independent variable (Y) and dependent variable (X)
# 'x' → input/features | 'y' → target/output
x = data.drop(['X'], axis=1)   # Drop column 'X' → only 'Y' remains as input
y = data['X']                  # Use 'X' column as output

# Create and train the Linear Regression model
model = LinearRegression()
model.fit(x, y)

# Print the slope (coefficient) and intercept of the line
print("Slope:", model.coef_)
print("Intercept:", model.intercept_)

# Predict output for given inputs
print("Predict(10):", model.predict([[10]]))                # For Y = 10
print("Predict(30, 4.5):", model.predict([[30], [4.5]]))    # For Y = 30 and 4.5

# Plot actual data points
plt.scatter(x, y, color='blue', label='Actual Data')

# Plot the regression line
plt.plot(x, model.predict(x), color='red', label='Regression Line')

# Add axis labels, title, and legend
plt.ylabel("Y (Input Feature)")        # Label for X-axis
plt.xlabel("X (Target Variable)")      # Label for Y-axis
plt.title("Linear Regression Plot")    # Title of the graph
plt.legend()                           # Display the legend

# Show the plot
plt.show()
