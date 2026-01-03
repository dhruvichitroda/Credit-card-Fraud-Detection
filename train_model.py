import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
import joblib

# Load dataset
# Using the existing file in the directory
dataset_path = 'creditcard.csv'
try:
    credit_card_data = pd.read_csv(dataset_path)
    print("Dataset loaded successfully.")
except FileNotFoundError:
    print(f"Error: {dataset_path} not found.")
    exit()

# Separate legitimate and fraudulent transactions
legit = credit_card_data[credit_card_data.Class == 0]
fraud = credit_card_data[credit_card_data.Class == 1]

print(f"Legit transactions: {legit.shape[0]}")
print(f"Fraud transactions: {fraud.shape[0]}")

# Undersample legitimate transactions to balance the dataset
legit_sample = legit.sample(n=492, random_state=2)
new_dataset = pd.concat([legit_sample, fraud], axis=0)

print(f"New dataset shape: {new_dataset.shape}")

# Split features and target
X = new_dataset.drop(columns='Class', axis=1)
Y = new_dataset['Class']

# Split data into training and testing sets
X_train, X_test, Y_train, Y_test = train_test_split(X, Y, test_size=0.2, stratify=Y, random_state=2)

# Train the model
model = LogisticRegression(max_iter=1000) # Increased max_iter to ensure convergence
model.fit(X_train, Y_train)

# Evaluate the model
train_prediction = model.predict(X_train)
train_accuracy = accuracy_score(train_prediction, Y_train)
print(f"Training Accuracy: {train_accuracy}")

test_prediction = model.predict(X_test)
test_accuracy = accuracy_score(test_prediction, Y_test)
print(f"Test Accuracy: {test_accuracy}")

# Save the model
model_filename = 'credit_card_model.pkl'
joblib.dump(model, model_filename)
print(f"Model saved to {model_filename}")
