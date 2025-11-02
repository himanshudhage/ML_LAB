# Import required libraries
import pandas as pd
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
import matplotlib.pyplot as plt

# Read dataset
data = pd.read_csv('/content/KNN Dataset - Sheet1.csv')

# Split data into features (x) and target (y)
x = data[['Feature1', 'Feature2']]
y = data['Class']

# Split data into training and testing sets
x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.3, random_state=1)

# Create and train KNN model (k=3)
model = KNeighborsClassifier(n_neighbors=3)
model.fit(x_train, y_train)

# Predict on test data
y_pred = model.predict(x_test)

# Print accuracy
print("Accuracy:", accuracy_score(y_test, y_pred))

# Plot data
plt.scatter(data['Feature1'], data['Feature2'], c=data['Class'], cmap='coolwarm')
plt.xlabel("Feature1")
plt.ylabel("Feature2")
plt.title("KNN Classification")
plt.show()
