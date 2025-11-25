import cv2
from ultralytics import YOLO

model = YOLO('best.pt')

# cap = cv2.VideoCapture(0)   # For laptop camera
cap = cv2.VideoCapture("http://10.186.140.145:8080/video")   # Phone camera stream

while cap.isOpened():
  
    success, frame = cap.read()

    if success:
      
        results = model(frame)

        annotated_frame = results[0].plot()

        cv2.imshow("YOLOv8 Phone Camera", annotated_frame)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break
    else:
        break

cap.release()
cv2.destroyAllWindows()
