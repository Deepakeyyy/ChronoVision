
import cv2

video = cv2.VideoCapture("video.mp4")

frames = []

while True:
    ret, frame = video.read()

    if not ret:
        break

    frame = cv2.resize(frame, (640, 360))

    frames.append(frame)

video.release()

print("Loaded frames:", len(frames))
