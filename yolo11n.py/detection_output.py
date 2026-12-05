
from model_router import select_models, run_selected_detection


def get_detections(frame, frame_number, pretrained_model, custom_model, scene_type="unknown"):

    detections = []

    # Select models through router
    selected_names = select_models(scene_type)

    # Run selected models
    model_results = run_selected_detection(
        frame,
        scene_type,
        pretrained_model,
        custom_model
    )

    # Process detection results
    for model_name, results in zip(selected_names, model_results):

        for result in results:

            if result.boxes is None:
                continue

            for box in result.boxes:

                class_id = int(box.cls[0])

                if model_name == "pretrained":
                    object_name = pretrained_model.names[class_id]
                else:
                    object_name = custom_model.names[class_id]

                confidence = float(box.conf[0])

                x1, y1, x2, y2 = box.xyxy[0].tolist()

                detection = {
                    "model": model_name,
                    "class": object_name,
                    "confidence": round(confidence, 2),
                    "bbox": [
                        round(x1, 2),
                        round(y1, 2),
                        round(x2, 2),
                        round(y2, 2)
                    ]
                }

                detections.append(detection)

    output = {
        "frame": frame_number,
        "detections": detections
    }

    return output
