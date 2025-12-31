import torch
from torch import nn
import torch.nn.init as init
from torch.nn import functional as F
from torch import optim
from torchvision import transforms
from torchmetrics import Accuracy, Precision, Recall, F1
from torchvision.datasets import ImageFolder
from torch.utils.data import DataLoader

class Net(nn.Module):
    def __init__(self, num_classes):
        super(Net, self).__init__()

class Net(nn.Module):
    def __init__(self, num_classes):
        super().__init__()
        self.features_extractor = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.ELU(),
            nn.MaxPool2d(kernel_size=2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ELU(),
            nn.MaxPool2d(kernel_size=2),
            nn.Flatten(),
        )
        self.classifier = nn.Linear(64*64*16, num_classes)

    def forward(self, x):
        x = self.features_extractor(x)
        x = self.classifier(x)
        return x

train_transform = transforms.Compose([transforms.RandomHorizontalFlip(),
                                      transforms.RandomRotation(45),
                                      transforms.RandomAutocontrast(),
                                      transforms.ToTensor(),
                                      transforms.Resize((128, 128))])
dataset_train = ImageFolder(root='./data', transform=train_transform)
dataloader_train = DataLoader(dataset_train, batch_size=10, shuffle=True)

test_transform = transforms.Compose([transforms.ToTensor(), transforms.Resize((128, 128))])
dataset_test = ImageFolder(root='./data', transform=test_transform)
dataloader_test = DataLoader(dataset_test, batch_size=10, shuffle=True)

criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(net.parameters(), lr=0.001, momentum=0.9)

net.train()
for epoch in range(100):
    for images, labels in dataloader_train:
        optimizer.zero_grad()
        outputs = net(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

metric_recall = Recall(task='multiclass', num_classes=7, average='macro')
metric_f1 = F1(task='multiclass', num_classes=7, average='macro')
net.eval()
with torch.no_grad():
    for images, labels in dataloader_test:
        outputs = net(images)
        _, predicted = torch.max(outputs, 1)
        metric_recall(predicted, labels)
        metric_f1(predicted, labels)
recall = metric_recall.compute()
f1 = metric_f1.compute()



