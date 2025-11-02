# Import required libraries
import pandas as pd
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix, accuracy_score, ConfusionMatrixDisplay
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

# Calculate accuracy
print("Accuracy:", accuracy_score(y_test, y_pred))

# Create confusion matrix
cm = confusion_matrix(y_test, y_pred)
print("\nConfusion Matrix:\n", cm)

# Display confusion matrix visually
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=[0, 1])
disp.plot(cmap='Blues')
plt.title("Confusion Matrix for KNN Classifier")
plt.show()
