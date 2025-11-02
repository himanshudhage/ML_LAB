# Import libraries
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.ensemble import IsolationForest

# Read dataset
data = pd.read_csv('/content/Anomaly Dataset - Sheet1.csv')

# Select feature columns
x = data[['Value1', 'Value2']]

# Create Isolation Forest model
model = IsolationForest(contamination=0.1, random_state=1)
data['Anomaly'] = model.fit_predict(x)

# Show results
print(data)

# Plot normal vs anomaly points
plt.scatter(data['Value1'], data['Value2'], c=data['Anomaly'], cmap='coolwarm')
plt.xlabel('Value1')
plt.ylabel('Value2')
plt.title('Anomaly Detection')
plt.show()
