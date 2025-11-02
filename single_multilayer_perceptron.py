import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import Perceptron
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score

# Read dataset
data = pd.read_csv('/content/Perceptron Dataset - Sheet1.csv')

# Split features and target
x = data[['Input1', 'Input2']]
y = data['Output']

# Train-test split
x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.3, random_state=1)

# --- Single Layer Perceptron ---
slp = Perceptron()
slp.fit(x_train, y_train)
y_pred_slp = slp.predict(x_test)
print("SLP Accuracy:", accuracy_score(y_test, y_pred_slp))

# --- Multilayer Perceptron ---
mlp = MLPClassifier(hidden_layer_sizes=(5,), max_iter=1000, random_state=1)
mlp.fit(x_train, y_train)
y_pred_mlp = mlp.predict(x_test)
print("MLP Accuracy:", accuracy_score(y_test, y_pred_mlp))

# --- Visualization ---
plt.figure(figsize=(6,5))
plt.scatter(data['Input1'], data['Input2'], c=data['Output'], cmap='coolwarm', s=100, edgecolor='k')
plt.title('Single & Multilayer Perceptron Data')
plt.xlabel('Input1')
plt.ylabel('Input2')
plt.show()
