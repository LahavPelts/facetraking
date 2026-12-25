__author__ = 'lahav pelts'

# The text sent to Arduino_Code.ino over the serial port.


def servo_message(x: int, y: int, z: int) -> bytes:
    """
    One position for the three servos, for example b'X400Y200Z0\\n'.

    The line end matters. Without it the Arduino can't tell that the last number is finished, so it
    waits for the next message, and then throws the rest of that message away: every second one was lost.
    """
    return f"X{x:d}Y{y:d}Z{z:d}\n".encode("ascii")
