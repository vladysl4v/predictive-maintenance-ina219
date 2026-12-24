import numpy as np
import torch
import tensorflow as tf
from model.model import TinyConv1D

# tf to tflite (keep float32)
conv = tf.lite.TFLiteConverter.from_saved_model("model_tf")
tflite_model = conv.convert()

with open("model.tflite", "wb") as f:
    f.write(tflite_model)
print("saved model.tflite", len(tflite_model), "bytes")

# check pytorch vs tflite
ckpt = torch.load("trained_models/tiny_conv1d.pt", map_location="cpu", weights_only=False)
sd = ckpt.get("model_state_dict") or ckpt.get("state_dict")
mean = float(ckpt["mean"])
std = float(ckpt["std"])
win = int(ckpt.get("window_size", 80))

pt_model = TinyConv1D(2).eval()
pt_model.load_state_dict(sd)

x = np.random.randn(1, 1, win).astype(np.float32)
with torch.no_grad():
    pt_out = pt_model(torch.from_numpy(x)).numpy()

interp = tf.lite.Interpreter(model_path="model.tflite")
interp.allocate_tensors()
in_d = interp.get_input_details()[0]
out_d = interp.get_output_details()[0]
interp.set_tensor(in_d["index"], x.reshape(in_d["shape"]))
interp.invoke()
tfl_out = interp.get_tensor(out_d["index"])

print("ops:", sorted({op["op_name"] for op in interp._get_ops_details()}))
print("max diff:", float(np.max(np.abs(pt_out - tfl_out))))

# write model.h and model.cc
with open("model.h", "w") as f:
    f.write(
        "#ifndef SERVO_FAULT_MODEL_H_\n"
        "#define SERVO_FAULT_MODEL_H_\n\n"
        "extern const unsigned char g_model[];\n"
        "extern const int g_model_len;\n"
        "extern const float g_norm_mean;\n"
        "extern const float g_norm_std;\n\n"
        "#endif\n"
    )

hex_bytes = [f"0x{b:02x}" for b in tflite_model]
rows = [", ".join(hex_bytes[i:i + 12]) for i in range(0, len(hex_bytes), 12)]
with open("model.cc", "w") as f:
    f.write('#include "model.h"\n\n')
    f.write("alignas(8) const unsigned char g_model[] = {\n  ")
    f.write(",\n  ".join(rows))
    f.write("\n};\n")
    f.write(f"const int g_model_len = {len(tflite_model)};\n")
    f.write(f"const float g_norm_mean = {mean:.7g}f;\n")
    f.write(f"const float g_norm_std = {std:.7g}f;\n")

print("done")
