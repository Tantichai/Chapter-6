import cv2
import torch
from transformers import AutoImageProcessor, AutoModelForObjectDetection

# โหลดโมเดล
processor = AutoImageProcessor.from_pretrained("valentinafeve/yolos-fashionpedia")
model = AutoModelForObjectDetection.from_pretrained("valentinafeve/yolos-fashionpedia")

# เปิดกล้อง
cap = cv2.VideoCapture(0)

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    # แปลงรูปภาพจาก OpenCV (BGR) เป็น RGB
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    # เตรียม input สำหรับโมเดล
    inputs = processor(images=rgb_frame, return_tensors="pt")

    # ทำการพยากรณ์
    outputs = model(**inputs)

    # แปลงผลลัพธ์
    results = processor.post_process_object_detection(
        outputs, threshold=0.7, target_sizes=[(frame.shape[0], frame.shape[1])]
    )[0]

    # วาดกรอบรอบวัตถุ
    for box, score, label in zip(results["boxes"], results["scores"], results["labels"]):
        box = box.int().numpy()  # แปลง bounding box เป็น array
        label_name = model.config.id2label[label.item()]  # ชื่อ label
        score_text = f"{label_name}: {score:.2f}"

        # วาดกรอบ
        cv2.rectangle(frame, (box[0], box[1]), (box[2], box[3]), (0, 255, 0), 2)
        cv2.putText(
            frame,
            score_text,
            (box[0], box[1] - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (0, 255, 0),
            2,
        )

    # แสดงผล
    cv2.imshow("YOLOS Object Detection", frame)

    # ออกจาก loop หากกด 'q'
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

# ปิดกล้องและหน้าต่าง
cap.release()
cv2.destroyAllWindows()