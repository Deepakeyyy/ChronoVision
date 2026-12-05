
import cv2

cap = cv2.VideoCapture(0)

mode = "Original"

while True:
    ret, frame = cap.read()

    if not ret:
        break

    frame = cv2.flip(frame, 1)

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    if mode == "Grayscale":
        output = gray

    elif mode == "Blur":
        output = cv2.GaussianBlur(frame, (15, 15), 0)

    elif mode == "Edges":
        output = cv2.Canny(gray, 10, 50)

    elif mode == "Negative":
        output = 255 - frame

    elif mode == "Binary":
        _, output = cv2.threshold(
            gray, 127, 255, cv2.THRESH_BINARY
        )

    else:
        output = frame.copy()

    cv2.putText(
        output, mode, (20, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        1, (255, 255, 255), 2
    )

    cv2.imshow("ChronoVision - Live Filters", output)

    key = cv2.waitKey(1) & 0xFF

    if key == ord('1'):
        mode = "Original"

    elif key == ord('2'):
        mode = "Grayscale"

    elif key == ord('3'):
        mode = "Blur"

    elif key == ord('4'):
        mode = "Edges"

    elif key == ord('5'):
        mode = "Negative"

    elif key == ord('6'):
        mode = "Binary"

    elif key == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
