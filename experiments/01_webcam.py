
import cv2

cap = cv2.VideoCapture(0) #access webcam

while True:
    ret, frame = cap.read() #read frame from webcam

    if not ret:
        break
    cv2.imshow("ChronoVision - Day 1", frame) 

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
