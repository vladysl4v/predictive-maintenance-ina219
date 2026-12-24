# Predictive Maintenance via Current Curve Analysis

Binary fault detection (`OK` vs `Not OK`) for an SG90 motor cutter simulator using an ESP32-S3, an INA219 current sensor (`40 Hz`), and a compact 1D CNN (`TinyConv1D`).

---

## 1. Setup

### Main Environment (Data Recording & Training)

```bash
py -m venv .venv
source .venv/Scripts/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

### Conversion Environment (Python 3.10, ONNX / TFLite)

Deactivate `.venv` first if active:

```bash
deactivate
py -3.10 -m venv .venv_onnx
source .venv_onnx/Scripts/activate
python -m pip install --upgrade pip
python -m pip install -r requirements-onnx.txt
```

---

## 2. Record Data

1. Flash `record_data/record_data.ino` to the ESP32-S3.
2. Activate `.venv` and run:
   - Nominal runs (`data/{train,val,test}/ok_*.csv`):
     ```bash
     python ok_data_record.py
     ```
   - Fault runs (update `OUT_FILE` inside the script per run):
     ```bash
     python not_ok_data_record.py
     ```

---

## 3. Train Model

Run inside `(.venv)`:

```bash
python train.py
```

Saves the best checkpoint to `trained_models/tiny_conv1d.pt` and metrics/plots to `results/`.

---

## 4. Convert Model (`PyTorch -> ONNX -> TF -> TFLite -> C Array`)

Run inside `(.venv_onnx)`:

```bash
python export_onnx.py
onnx-tf convert -i model.onnx -o model_tf
python export_tflite.py
```

Outputs `monitor/model.h` and `monitor/model.cc`.

---

## 5. Deploy to ESP32-S3 (Arduino IDE)

1. Install **`Chirale_TensorFlowLite`** via **Sketch -> Include Library -> Manage Libraries**.
2. Open `monitor/monitor.ino` (`model.h` and `model.cc` load automatically as tabs).
3. Select **Tools -> Board -> ESP32S3 Dev Module**, your **COM port**, and **USB CDC On Boot -> Enabled**.
4. Click **Verify** and **Upload**.
5. Open **Serial Monitor (`115200`)** to confirm `Model ready` and live `OK` / `FAULT` predictions.
