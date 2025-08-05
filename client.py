import torch
import torch.optim as optim
import torch.nn as nn

class Client:
    def __init__(self, model, data, labels):
        self.model = model
        self.data = data
        self.labels = labels

    def train(self, epochs=5, lr=0.001):
        criterion = nn.BCELoss()
        optimizer = optim.Adam(self.model.parameters(), lr=lr)

        for epoch in range(epochs):
            optimizer.zero_grad()
            outputs = self.model(self.data)
            loss = criterion(outputs, self.labels)
            loss.backward()
            optimizer.step()

    def get_model(self):
        return self.model
