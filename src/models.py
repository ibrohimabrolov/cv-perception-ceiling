"""Network definitions shared by training and closed-loop evaluation."""
import torch
import torch.nn as nn


class CNN(nn.Module):
    def __init__(self, cin, hw):
        super().__init__()
        self.f = nn.Sequential(nn.Conv2d(cin, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
                               nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
                               nn.Conv2d(64, 64, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2), nn.Flatten())
        n = self.f(torch.zeros(1, cin, hw, hw)).shape[1]
        self.h = nn.Sequential(nn.Linear(n, 128), nn.ReLU(), nn.Linear(128, 3))

    def forward(self, x):
        return self.h(self.f(x))


class SymCNN(nn.Module):
    def __init__(self, cin, hw):
        super().__init__()
        self.f = nn.Sequential(nn.Conv2d(cin, 64, 3, padding=1), nn.ReLU(), nn.Conv2d(64, 64, 3, padding=1), nn.ReLU(), nn.Flatten())
        self.h = nn.Sequential(nn.Linear(64 * hw * hw, 128), nn.ReLU(), nn.Linear(128, 3))

    def forward(self, x):
        return self.h(self.f(x))
