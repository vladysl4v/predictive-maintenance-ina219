import os, time, serial

PORT = "COM3"
BAUD = 115200
DURATION = 30
PAUSE = 3

plan = (
    [("train", f"data/train/ok_{i}.csv") for i in range(1, 5)]
    + [("val", f"data/val/ok_{i}.csv") for i in range(1, 3)]
    + [("test", f"data/test/ok_{i}.csv") for i in range(1, 3)]
)

with serial.Serial(PORT, BAUD, timeout=2) as ser:
    ser.reset_input_buffer()
    for i, (split, out) in enumerate(plan, 1):
        os.makedirs(os.path.dirname(out), exist_ok=True)
        print(f"\n[{i}/{len(plan)}] recording {out}")
        rows = 0
        t0 = time.time()
        with open(out, "w", newline="") as f:
            f.write("ms,current_mA\n")
            try:
                while time.time() - t0 < DURATION:
                    line = ser.readline().decode("utf-8", errors="ignore").strip()
                    if line and line[0].isdigit() and "," in line:
                        f.write(line + "\n")
                        rows += 1
            except KeyboardInterrupt:
                print("stopped early")
        print("saved", rows, "rows")
        if i < len(plan):
            time.sleep(PAUSE)
