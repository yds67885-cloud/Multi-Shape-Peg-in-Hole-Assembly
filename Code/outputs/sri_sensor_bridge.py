import argparse
import json
import math
import socket
import struct
import time

HEADER = b"\xaa\x55\x00\x1b"
AXES = ("Fx", "Fy", "Fz", "Mx", "My", "Mz")


def frames(sensor, pending):
    while True:
        start = pending.find(HEADER)
        if start < 0:
            pending[:] = pending[-3:]
        else:
            del pending[:start]
            if len(pending) >= 31:
                packet = bytes(pending[:31])
                payload = packet[6:30]
                if sum(payload) % 256 != packet[30]:
                    del pending[0]
                    continue
                del pending[:31]
                values = struct.unpack("<6f", payload)
                if all(map(math.isfinite, values)):
                    yield int.from_bytes(packet[4:6], "big"), values
                continue
        data = sensor.recv(4096)
        if not data:
            raise ConnectionError("SRI closed the connection")
        pending.extend(data)


def configure(sensor, command):
    sensor.sendall(f"AT+{command}\r\n".encode("ascii"))
    if command in ("GSD=STOP", "GSD="):
        return
    deadline = time.monotonic() + 2
    reply = bytearray()
    expected = b"ACK+" + command.encode("ascii") + b"$OK\r\n"
    while time.monotonic() < deadline:
        chunk = sensor.recv(4096)
        if not chunk:
            break
        reply.extend(chunk)
        if expected in reply:
            return
    raise RuntimeError(f"No SRI acknowledgment for {command}: {bytes(reply)!r}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("receiver")
    parser.add_argument("--sensor", required=True, help="SRI sensor IPv4 address")
    parser.add_argument("--sensor-port", type=int, default=4008)
    parser.add_argument("--port", type=int, default=5006)
    parser.add_argument("--seconds", type=float, default=10)
    args = parser.parse_args()
    with socket.create_connection((args.receiver, args.port), timeout=2) as receiver:
        receiver.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        with socket.create_connection((args.sensor, args.sensor_port), timeout=2) as sensor:
            try:
                configure(sensor, "GSD=STOP")
                time.sleep(0.1)
                configure(sensor, "SMPF=200")
                configure(sensor, "DCKMD=SUM")
                configure(sensor, "GSD=")
                start = time.monotonic()
                count = 0
                for sequence, values in frames(sensor, bytearray()):
                    message = {"seq": sequence, **dict(zip(AXES, values))}
                    receiver.sendall((json.dumps(message) + "\n").encode("ascii"))
                    count += 1
                    if time.monotonic() - start >= args.seconds:
                        break
                print(f"Sent {count} validated frames")
            finally:
                configure(sensor, "GSD=STOP")


if __name__ == "__main__":
    main()
