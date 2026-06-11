"""Shared serial helpers for the seated activity classifier."""
import sys
import time

FIELDS = ["millis", "ax", "ay", "az", "gx", "gy", "gz"]
BAUD = 115200


def parse_line(line):
    """Parse one firmware CSV line into a dict, or None if malformed."""
    parts = line.strip().split(",")
    if len(parts) != len(FIELDS):
        return None
    try:
        return {
            "millis": int(parts[0]),
            "ax": float(parts[1]),
            "ay": float(parts[2]),
            "az": float(parts[3]),
            "gx": float(parts[4]),
            "gy": float(parts[5]),
            "gz": float(parts[6]),
        }
    except ValueError:
        return None


def find_port():
    """Best-effort auto-detect of the ESP32 serial port."""
    from serial.tools import list_ports
    hints = ("usbserial", "SLAB", "CP210", "CH340", "wchusb", "ttyUSB", "ttyACM")
    candidates = []
    for p in list_ports.comports():
        text = f"{p.device} {p.description}".lower()
        if any(h.lower() in text for h in hints):
            candidates.append(p.device)
    if len(candidates) == 1:
        return candidates[0]
    if not candidates:
        sys.exit("No ESP32 serial port found. Pass --port explicitly "
                 "(check Arduino IDE > Tools > Port).")
    sys.exit(f"Multiple candidate ports: {candidates}. Pass --port explicitly.")


def open_serial(port, retries=None):
    """Open the port, retrying every 2 s. retries=None means forever."""
    import serial
    attempt = 0
    while True:
        try:
            conn = serial.Serial(port, BAUD, timeout=1)
            conn.reset_input_buffer()
            return conn
        except serial.SerialException as e:
            attempt += 1
            if retries is not None and attempt > retries:
                raise
            print(f"Serial open failed ({e}); retrying in 2 s...")
            time.sleep(2)
