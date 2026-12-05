import numpy as np

def calculate_angle(a, b, c):

    a = np.array(a, dtype=float)
    b = np.array(b, dtype=float)
    c = np.array(c, dtype=float)

    ba = a - b
    bc = c - b

    dot_product = np.dot(ba, bc)

    magnitude = (
        np.linalg.norm(ba)
        * np.linalg.norm(bc)
    )

    if magnitude == 0:
        return 0.0

    cosine = dot_product / magnitude

    cosine = np.clip(cosine, -1.0, 1.0)

    angle = np.degrees(np.arccos(cosine))

    return angle


def recognize_gesture(fingers):

    if fingers == [0, 0, 0, 0]:
        return "FIST"

    elif fingers == [1, 1, 1, 1]:
        return "OPEN PALM"

    elif fingers == [1, 1, 0, 0]:
        return "PEACE"

    elif fingers == [1, 0, 0, 0]:
        return "POINTING"

    elif fingers == [1, 0, 0, 1]:
        return "ROCK"

    elif fingers == [1, 1, 1, 0]:
        return "THREE FINGERS"

    elif fingers == [0, 0, 0, 1]:
        return "PINKY"

    else:
        return "UNKNOWN"


