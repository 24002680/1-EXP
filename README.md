# 1-EXP

Developing a Neural Network Regression Model


AIM

To develop a neural network regression model for the given dataset.

THEORY

Explain the problem statement

Neural Network Model

Include the neural network model diagram.

DESIGN STEPS

STEP 1:

Create your dataset in a Google sheet with one numeric input and one numeric output.

STEP 2:

Split the dataset into training and testing

STEP 3:

Create MinMaxScalar objects ,fit the model and transform the data.

STEP 4:

Build the Neural Network Model and compile the model.

STEP 5:

Train the model with the training data.

STEP 6:

Plot the performance plot

STEP 7:

Evaluate the model with the testing data.

STEP 8:

Use the trained model to predict for a new input value .



PROGRAM

    from google.colab import drive
    drive.mount('/content/drive')

    import torch
    import torch.nn as nn
    import torch.optim as optim
    import pandas as pd
    from sklearn.model_selection import train_test_split
    from sklearn.preprocessing import MinMaxScaler

    dataset1 = pd.read_csv('/content/drive/MyDrive/exp1/deep learning - Sheet1.csv')
    X = dataset1[['input']].values
    y = dataset1[['output']].values


<img width="264" height="246" alt="image" src="https://github.com/user-attachments/assets/0228a1d8-10d5-4af1-aea6-95b450031a24" />


    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.33, random_state=33)

    scaler = MinMaxScaler()
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)

    X_train_tensor = torch.tensor(X_train, dtype=torch.float32)
    y_train_tensor = torch.tensor(y_train, dtype=torch.float32).view(-1, 1)
    X_test_tensor = torch.tensor(X_test, dtype=torch.float32)
    y_test_tensor = torch.tensor(y_test, dtype=torch.float32).view(-1, 1)

    # Name:Gunasundari B
    # Register Number:212224040093
    class NeuralNet(nn.Module):
      def __init__(self):
            super().__init__()
            self.fc1 = nn.Linear(1, 8)
            self.fc2 = nn.Linear(8, 10)
            self.fc3 = nn.Linear(10, 1)
            self.relu = nn.ReLU()
            self.history = {'loss': []}
    
      def forward(self,x):
           x = self.relu(self.fc1(x))
           x = self.relu(self.fc2(x))
           x = self.fc3(x)
           return x

    lig = NeuralNet ()
    criterion = nn.MSELoss ()
    optimizer = optim.RMSprop(lig.parameters(),lr=0.001)


    # Name:GUNASUNDARI B
    # Register Number:
    def train_model(ai_brain, X_train, y_train, criterion, optimizer, epochs=2000):
        for epoch in range(epochs):
          optimizer.zero_grad()
          outputs=ai_brain(X_train)
          loss= criterion(outputs,y_train)
          loss.backward()
          optimizer.step()
          ai_brain.history['loss'].append(loss.item())
          if epoch % 200 == 0:
            print(f'Epoch [{epoch}/{epochs}], Loss: {loss.item():.6f}')


<img width="720" height="285" alt="image" src="https://github.com/user-attachments/assets/f6275b4e-d3ea-409b-a6ca-2603fcb7354a" />


<img width="690" height="127" alt="image" src="https://github.com/user-attachments/assets/a3315722-abfc-4f42-97e8-925ff80447e7" />

    loss_df = pd.DataFrame(lig.history)

    import matplotlib.pyplot as plt
    loss_df.plot()
    plt.xlabel("Epochs")
    plt.ylabel("Loss")
    plt.title("Loss during Training")
    plt.show()

<img width="789" height="611" alt="image" src="https://github.com/user-attachments/assets/7094944b-9341-4fa4-ba51-cc769891f968" />



    X_n1_1 = torch.tensor([[9]], dtype=torch.float32)
    prediction = lig(torch.tensor(scaler.transform(X_n1_1), dtype=torch.float32)).item()
    print(f'Prediction: {prediction}')





RESULT


Thus, a neural network regression model was successfully developed and trained using PyTorch.
