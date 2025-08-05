import pandas as pd
import torch
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split
from fraud_detection import FraudModel
from client import Client
from server import Server

# Load dataset
data = pd.read_csv('fraud_sheild_dataset.csv')
3
# Handle missing values (if any)
data = data.dropna()

# Encode categorical variables (transaction type)
le = LabelEncoder()
data['type'] = le.fit_transform(data['type'])

# Create new features like balance changes
data['org_balance_change'] = data['oldbalanceOrg'] - data['newbalanceOrig']
data['dest_balance_change'] = data['oldbalanceDest'] - data['newbalanceDest']

# Drop columns that are not useful for the model
data = data.drop(columns=['nameOrig', 'nameDest', 'isFlaggedFraud', 'step'])

# Define features (X) and target (y)
X = data.drop('isFraud', axis=1)
y = data['isFraud']

# Standardize the features (scale them)
scaler = StandardScaler()
X = scaler.fit_transform(X)

# Split the data for federated learning (here we split it into two clients, you can split it differently)
X_train_client1, X_train_client2, y_train_client1, y_train_client2 = train_test_split(X, y, test_size=0.5, random_state=42)

# Convert to tensors for PyTorch
X_train_client1 = torch.tensor(X_train_client1, dtype=torch.float32)
y_train_client1 = torch.tensor(y_train_client1.values.reshape(-1, 1), dtype=torch.float32)

X_train_client2 = torch.tensor(X_train_client2, dtype=torch.float32)
y_train_client2 = torch.tensor(y_train_client2.values.reshape(-1, 1), dtype=torch.float32)

# Initialize model and server
global_model = FraudModel(input_size=X_train_client1.shape[1])
server = Server(global_model)

# Create clients
clients = [
    Client(FraudModel(input_size=X_train_client1.shape[1]), X_train_client1, y_train_client1),
    Client(FraudModel(input_size=X_train_client2.shape[1]), X_train_client2, y_train_client2),
]

# Federated learning loop
communication_rounds = 5
for round in range(communication_rounds):
    print(f"Communication round {round+1}")

    client_models = []
    for client in clients:
        # Send the global model to clients
        client.model.load_state_dict(server.get_global_model().state_dict())
        # Train locally
        client.train(epochs=1)
        # Collect the updated model
        client_models.append(client.get_model())

    # Aggregate the client models on the server
    server.aggregate(client_models)

print("Training Complete!")

# Evaluate the model on a test dataset (dummy test data here for illustration)
X_test = torch.tensor(X, dtype=torch.float32)  # Assuming X_test is the test data
y_test = torch.tensor(y.values.reshape(-1, 1), dtype=torch.float32)

global_model.eval()
with torch.no_grad():
    outputs = global_model(X_test)
    predicted = (outputs > 0.5).float()  # Threshold to classify as fraud (1) or not (0)
    accuracy = (predicted == y_test).float().mean()

print(f"Test Accuracy: {accuracy.item():.4f}")

# Save the model if needed
torch.save(global_model.state_dict(), "fraud_model.pth")
