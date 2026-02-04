from core.tensors.tensor import Tensor
from core.nn.activ import relu
from core.nn.conv import Conv2d
from core.nn.module import Module
from core.nn.pooling import MaxPool2d
from core.nn.linear import Linear
from core.nn.dropout import Dropout
from core.losses.loss import CrossEntropyLoss
from core.optim.adam import Adam
from core.optim.sgd import SGD
from PIL import Image
from core.image_loader import ImageFolderDataset, DataLoader
import numpy as np
import time
import matplotlib.pyplot as plt

class CNN(Module):
    def __init__(self, num_classes):
        super().__init__()
       
        self.conv1 = Conv2d(3, 16, 3, stride=1, padding=1)
        self.pool1 = MaxPool2d(2, 2)
        
        self.conv2 = Conv2d(16, 32, 3, stride=1, padding=1)
        self.pool2 = MaxPool2d(2, 2)

        self.dropout1 = Dropout(0.5)
        self.dropout2 = Dropout(0.25)

        self.fc1 = Linear(32 * 16 * 16, 128)
        self.fc2 = Linear(128, num_classes)

    def forward(self, x):
        x = relu(self.conv1(x))
        x = self.pool1(x)

        x = relu(self.conv2(x))
        x = self.pool2(x)

        x = x.flatten(0, -1)

        x = relu(self.fc1(x))
        x = self.dropout2(x)
        x = self.fc2(x)

        return x

train_ds = ImageFolderDataset(r"C:\Users\ashwa\OneDrive\Documents\animal_dataset\animal", image_size=(64, 64))
train_loader = DataLoader(train_ds)

model = CNN(num_classes=len(train_ds.classes)).train()

model.class_to_idx = train_ds.class_to_idx
model.idx_to_class = {v: k for k, v in train_ds.class_to_idx.items()}

criterion = CrossEntropyLoss()
optimizer = SGD(model.parameters(), lr=0.001)

ep=20

start_time=time.time()

loss_history = []

correct=0
total=0


for epoch in range(ep):
    epoch_loss = 0

    for images, labels in train_loader:
        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)

        loss.backward()
        optimizer.step()
        ploat_loss=float(loss.data)

        loss_history.append(ploat_loss)
        epoch_loss += loss.data

        data_idx=int(outputs.data.argmax())
        lbl=int(labels.data)

        if data_idx==lbl:
            correct+=1

        total+=1

        accuracy=(correct/total)*100

    print(f"Epoch {epoch+1} | Loss: {epoch_loss / len(train_loader):.4f} |accuracy={accuracy:.2f}")

end_time=time.time()

model.save("weight.core")

print(f"Total training time: {end_time - start_time:.4f} seconds")



#learning curve graph

"""Note:Currently the ploted graph may look zig zagy like curve shape because this 
   framework currently supports batch size of 1.Will change this to handle different batch size :)"""

plt.figure()
plt.plot(loss_history)
plt.xlabel("Epoch")
plt.ylabel("Loss")

plt.title("Training Loss Curve")
plt.grid(True)
plt.show()
