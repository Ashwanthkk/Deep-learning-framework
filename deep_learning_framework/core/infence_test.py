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
import cv2 as cv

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
    

def preprocess_image(image_path, image_size=(64, 64), normalize=True):
    img = Image.open(image_path).convert("RGB")
    img = img.resize(image_size)

    img = np.asarray(img, dtype=np.float32)

    if normalize:
        img /= 255.0

    img = np.transpose(img, (2, 0, 1))  # CHW
    return Tensor(img)


path=r"C:\Users\ashwa\Downloads\dog.jpg"
model=CNN(num_classes=1)

model.load(r"C:\Users\ashwa\OneDrive\Documents\deep_learning_framework\weight.core")

model.eval()

tens_img=preprocess_image(path)



output=model(tens_img)

predicted_index=output.argmax()

result_object=model.idx_to_class[predicted_index]

print(f"predicted result={result_object}")

offset=30
image=cv.imread(path)
x,y=60,80
const=100

cv.rectangle(image,(x,y-offset),(x+const,y+const-offset),(0,255,0),4)
cv.putText(image,result_object,(x,y-offset),cv.FONT_HERSHEY_SIMPLEX,0.8,(0,255,0),2)
cv.imshow("Result",image)
cv.waitKey(0)


