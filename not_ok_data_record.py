import os, time, serial

PORT = "COM3"
BAUD = 115200
DURATION = 30
OUT_FILE = "data/test/not_ok_1.csv"  # change this each run

os.makedirs(os.path.dirname(OUT_FILE), exist_ok=True)

with serial.Serial(PORT, BAUD, timeout=2) as ser, open(OUT_FILE, "w") as f:
    ser.reset_input_buffer()
    f.write("ms,current_mA\n")
    print("recording", OUT_FILE)
    t0 = time.time()
    rows = 0
    try:
        while time.time() - t0 < DURATION:
            line = ser.readline().decode("utf-8", errors="ignore").strip()
            if line and line[0].isdigit() and "," in line:
                print(line)
                f.write(line + "\n")
                rows += 1
    except KeyboardInterrupt:
        print("stopped")

print("saved", rows, "rows to", OUT_FILE)
