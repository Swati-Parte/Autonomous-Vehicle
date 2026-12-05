import cv2
from ultralytics import YOLO
from pathlib import Path


ROOT = Path(__file__).resolve().parent.parent


pretrained_model = YOLO(ROOT / "yolo11n.pt")


custom_model = YOLO(ROOT / "trained_models" / "best.pt")

print("Both models loaded successfully!")

print("\nPretrained Model Classes:")
print(pretrained_model.names)

print("\nCustom Model Classes:")
print(custom_model.names)





# COMBINED DETECTION USING BOTH MODELS

image_path = ROOT / "tree__klen_2_jpg.rf.GhRXhM7a0RxDCwjFnYRZ.jpg"

image = cv2.imread(str(image_path))

if image is None:
    print("Image not found!")

else:
    
    pretrained_results = pretrained_model.predict(
        source=image,
        conf=0.25,
        verbose=False
    )

    custom_results = custom_model.predict(
        source=image,
        conf=0.25,
        verbose=False
    )

    
    for result in pretrained_results:
        for box in result.boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            class_id = int(box.cls[0])
            confidence = float(box.conf[0])

            label = pretrained_model.names[class_id]
            label = f"{label} {confidence:.2f}"

            cv2.rectangle(
                image, (x1, y1), (x2, y2),
                (255, 0, 0), 2
            )

            cv2.putText(
                image, label, (x1, y1 - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6, (255, 0, 0), 2
            )

    
    for result in custom_results:
        for box in result.boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            class_id = int(box.cls[0])
            confidence = float(box.conf[0])

            label = custom_model.names[class_id]
            label = f"{label} {confidence:.2f}"

            cv2.rectangle(
                image, (x1, y1), (x2, y2),
                (0, 255, 0), 2
            )

            cv2.putText(
                image, label, (x1, y1 - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6, (0, 255, 0), 2
            )

    
    output_path = ROOT / "combined_detection.jpg"
    cv2.imwrite(str(output_path), image)

    print("Combined detection completed!")
    print("Output saved at:", output_path)

    cv2.imshow("Combined Object Detection", image)
    cv2.waitKey(0)
    cv2.destroyAllWindows()

















