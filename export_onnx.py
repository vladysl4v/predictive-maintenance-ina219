import torch
from model.model import TinyConv1D

ckpt = torch.load("trained_models/tiny_conv1d.pt", map_location="cpu", weights_only=False)
sd = ckpt.get("model_state_dict") or ckpt.get("state_dict")
win = int(ckpt.get("window_size", 80))

model = TinyConv1D(2)
model.load_state_dict(sd)
model.eval()

x = torch.rand(1, 1, win)
torch.onnx.export(model, x, "model.onnx", input_names=["input"], output_names=["output"])
print("saved model.onnx", win, ckpt["mean"], ckpt["std"])
