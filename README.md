# DL- Developing a Recurrent Neural Network Model for Stock Prediction

## AIM
To develop a Recurrent Neural Network (RNN) model for predicting stock prices using historical closing price data.

## Problem Statement and Dataset
Recurrent Neural Network (RNN) model for predicting stock prices using historical closing price data. Google stock prices are given in trainset.csv and testset.csv files. The dataset is available in the GitHub repository.


## DESIGN STEPS
1.Start the program and import the required libraries.



2.Load the training and testing datasets and extract closing prices.



3.Normalize the stock prices using MinMaxScaler.



4.Create input sequences with 60 days of stock prices.



5.Convert the data into PyTorch tensors and create DataLoader.



6.Define the RNN model with 64 hidden units and 2 layers.



7.Initialize the loss function (MSE) and Adam optimizer.



8.Train the model for 50 epochs using forward propagation and backpropagation.



9.Evaluate the model using test data and predict stock prices.



10.Convert predicted values into original stock prices.



11.Plot actual and predicted stock prices.



12.Display the predicted and actual prices.





## PROGRAM

### Name:MARIMUTHU MATHAVAN

### Register Number:212224230153

```python

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import MinMaxScaler
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

# Step 1: Load and Preprocess Data

df_train = pd.read_csv('trainset.csv')
df_test = pd.read_csv('testset.csv')

# Use closing prices
train_prices = df_train['Close'].values.reshape(-1, 1)
test_prices = df_test['Close'].values.reshape(-1, 1)

# Normalize the data
scaler = MinMaxScaler()
scaled_train = scaler.fit_transform(train_prices)
scaled_test = scaler.transform(test_prices)

# Create sequences
def create_sequences(data, seq_length):
    x = []
    y = []

    for i in range(len(data) - seq_length):
        x.append(data[i:i+seq_length])
        y.append(data[i+seq_length])

    return np.array(x), np.array(y)

seq_length = 60

x_train, y_train = create_sequences(scaled_train, seq_length)
x_test, y_test = create_sequences(scaled_test, seq_length)

# Convert to PyTorch tensors
x_train_tensor = torch.tensor(x_train, dtype=torch.float32)
y_train_tensor = torch.tensor(y_train, dtype=torch.float32)
x_test_tensor = torch.tensor(x_test, dtype=torch.float32)
y_test_tensor = torch.tensor(y_test, dtype=torch.float32)

# Create dataset and dataloader
train_dataset = TensorDataset(x_train_tensor, y_train_tensor)
train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True)

# Step 2: Define RNN Model

class RNNModel(nn.Module):

    def __init__(self, input_size=1, hidden_size=64,
                 num_layers=2, output_size=1):

        super(RNNModel, self).__init__()

        self.rnn = nn.RNN(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True
        )

        self.fc = nn.Linear(hidden_size, output_size)

    def forward(self, x):

        out, hidden = self.rnn(x)

        out = out[:, -1, :]

        out = self.fc(out)

        return out

model = RNNModel()

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = model.to(device)

# Step 3: Define Loss and Optimizer

criterion = nn.MSELoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

# Step 4: Train the Model

epochs = 50
train_losses = []

for epoch in range(epochs):

    model.train()
    running_loss = 0.0

    for inputs, targets in train_loader:

        inputs = inputs.to(device)
        targets = targets.to(device)

        # Forward propagation
        outputs = model(inputs)

        # Calculate loss
        loss = criterion(outputs, targets)

        # Backpropagation
        optimizer.zero_grad()
        loss.backward()

        # Update weights
        optimizer.step()

        running_loss += loss.item()

    epoch_loss = running_loss / len(train_loader)
    train_losses.append(epoch_loss)

    print(f"Epoch [{epoch+1}/{epochs}], Loss: {epoch_loss:.6f}")

# Plot Training Loss

print('Name:MARIMUTHU MATHAVAN ')
print('Register Number:212224230153')

plt.plot(train_losses, label='Training Loss')
plt.xlabel('Epoch')
plt.ylabel('MSE Loss')
plt.title('Training Loss Over Epochs')
plt.legend()
plt.show()

# Step 5: Make Predictions on Test Set

model.eval()

with torch.no_grad():

    predicted = model(x_test_tensor.to(device)).cpu().numpy()
    actual = y_test_tensor.cpu().numpy()

# Inverse transform the predictions and actual values

predicted_prices = scaler.inverse_transform(predicted)
actual_prices = scaler.inverse_transform(actual)

# Plot Predictions vs Actual Prices

print('Name:MARIMUTHU MATHAVAN')
print('Register Number:212224230153')

plt.figure(figsize=(10, 6))

plt.plot(actual_prices, label='Actual Price')
plt.plot(predicted_prices, label='Predicted Price')

plt.xlabel('Time')
plt.ylabel('Price')
plt.title('Stock Price Prediction using RNN')
plt.legend()
plt.show()

print(f'Predicted Price: {predicted_prices[-1]}')
print(f'Actual Price: {actual_prices[-1]}')


```

### OUTPUT

## Training Loss Over Epochs Plot
<img width="215" height="438" alt="Screenshot 2026-12-01 141527" src="https://github.com/user-attachments/assets/b70ed578-46b5-48ae-8ab9-426330d36e40" />


## True Stock Price, Predicted Stock Price vs time

<img width="740" height="631" alt="image" src="https://github.com/user-attachments/assets/e6ad13af-f6dd-470d-9d6a-761182f6f4bc" />


### Predictions
<img width="1137" height="780" alt="Screenshot 2026-12-01 143535" src="https://github.com/user-attachments/assets/5fc694f9-3a1d-4ea4-8757-bdb99befc062" />

## RESULT
Thus, the development a Recurrent Neural Network (RNN) model for predicting stock prices using historical closing price data is executed successfully.

