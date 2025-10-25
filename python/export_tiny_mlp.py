import torch
import torch.nn as nn


class TinyMLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(4, 16)   
        self.relu = nn.ReLU()
        self.fc2 = nn.Linear(16, 3)   
        self.softmax = nn.Softmax(dim=1)

    def forward(self, x):
        x = self.relu(self.fc1(x))
        x = self.softmax(self.fc2(x))
        return x


model = TinyMLP()
dummy_input = torch.randn(1, 4)  


torch.onnx.export(
    model,
    dummy_input,
    "../models/tiny_mlp.onnx",        
    input_names=["input"],
    output_names=["output"],
    opset_version=12
)
model = TinyMLP()
with torch.no_grad():
    x = torch.tensor([[0.5, 0.2, 0.1, 0.7]])
    y = model(x)
    print(y)


print("✅ Exported tiny_mlp.onnx to ../models/")
