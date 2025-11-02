import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
import matplotlib.pyplot as plt

# Load dataset
data = pd.read_csv('/content/SVM Dataset - Sheet1.csv')

# Features and target
x = data[['Feature1', 'Feature2']]
y = data['Class']

# Split data
x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.3)

# Train SVM model
model = SVC(kernel='linear')
model.fit(x_train, y_train)

# Predict and show confusion matrix
cm = confusion_matrix(y_test, model.predict(x_test))
ConfusionMatrixDisplay(cm).plot(cmap='Blues')
plt.title("SVM Confusion Matrix")
plt.show()
