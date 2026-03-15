import cv2
from vision import VisionProcessor

vision = VisionProcessor()
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("Camera not accessible")
    exit()

while True:
    ret, frame = cap.read()
    if not ret:
        break

    annotated_frame, hand_data = vision.process_frame(frame)

    if hand_data:
        print(hand_data)

    cv2.imshow("AI Hand Tracking", annotated_frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
vision.release()
cv2.destroyAllWindows()