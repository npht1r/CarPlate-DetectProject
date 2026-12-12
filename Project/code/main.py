import cv2 as cv
from ultralytics import YOLO
import pytesseract

pytesseract.pytesseract.tesseract_cmd = r"E:\tesseract\tesseract.exe"
model = YOLO('E:/Project/AI/runs/detect/train6/weights/best.pt')

cap = cv.VideoCapture(0)
plate_text = ""
owner_plate = "กอ 2957"

cnt = 1
while True:
    ret, frame = cap.read()
    if not ret:
        break
    res = model(frame) 
    if cv.waitKey(1) == ord('c'):
        for r in res:
            for box in r.boxes:
                cls = int(box.cls[0])
                conf = float(box.conf[0])
                if conf > 0.8:
                    x1, y1, x2, y2 = map(int,box.xyxy[0])
                    pic_plate = frame[y1:y2,x1:x2]
                    #cv.imwrite(f"E:/Project/save_plate/test_{int(cnt)}.jpg", pic_plate)
                    #cnt += 1
                    plate_text = pytesseract.image_to_string(pic_plate, config='--psm 7', lang='tha+eng')
                    plate_text = plate_text.strip().replace(" ", "").upper()
                    break
    cv.imshow("webcam",frame)
    if cv.waitKey(1) == ord(' '):
        break

print(plate_text)
cap.release()
cv.destroyAllWindows()