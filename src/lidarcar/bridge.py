"""Serial link to the Arduino motor controller.

Protocol: one ASCII line per command, e.g. "F180\n", "L090\n", "R090\n", "S000\n".
The firmware stops the motors if no command arrives for 500 ms.
"""
from __future__ import annotations

from .planner import Command

CODES = {"FORWARD": "F", "LEFT": "L", "RIGHT": "R", "STOP": "S"}


def encode(command: Command) -> bytes:
    speed = max(0, min(255, command.speed))
    return f"{CODES[command.action]}{speed:03d}\n".encode("ascii")


class MotorBridge:
    def __init__(self, port: str | None = None, baud: int = 115200):
        self.serial = None
        self.sent: list[bytes] = []
        if port:
            import serial  # pyserial

            self.serial = serial.Serial(port, baud, timeout=0.1)

    def send(self, command: Command) -> None:
        frame = encode(command)
        self.sent.append(frame)
        if self.serial:
            self.serial.write(frame)

    def stop(self) -> None:
        self.send(Command("STOP", 0, "shutdown"))
