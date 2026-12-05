
import cv2

video = cv2.VideoCapture(r"C:\Users\Biddu\Downloads\video.mp4")

frames = []

while True:
    ret, frame = video.read()

    if not ret:
        break

    frame = cv2.resize(frame, (640, 360))
    frames.append(frame)

video.release()

if not frames:
    raise RuntimeError("Could not load video.mp4")

print("Total frames:", len(frames))

frame_index = 0

while True:

    output = frames[frame_index].copy()

    cv2.putText(
        output,
        f"Frame: {frame_index}/{len(frames)-1}",
        (20, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7, (255, 255, 255), 2
    )

    cv2.imshow("ChronoVision - Time Control", output)

    key = cv2.waitKey(20) & 0xFF

    if key == ord('d'):
        frame_index += 1

    elif key == ord('a'):
        frame_index -= 1

    elif key == ord('r'):
        frame_index = 0

    elif key == ord('q'):
        break

    frame_index = max(
        0, min(frame_index, len(frames) - 1)
    )

cv2.destroyAllWindows()
