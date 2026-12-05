
def select_models(scene_type):

    # COCO objects ke liye pretrained model
    if scene_type == "coco":
        return ["pretrained"]

    # Custom objects ke liye custom model
    elif scene_type == "custom":
        return ["custom"]

    # Mixed ya unknown scene ke liye both models
    else:
        return ["pretrained", "custom"]


# Testing the router
print("COCO scene:", select_models("coco"))

print("Custom scene:", select_models("custom"))

print("Mixed scene:", select_models("both"))

print("Unknown scene:", select_models("unknown"))






def get_selected_models(scene_type, pretrained_model, custom_model):

    selected_names = select_models(scene_type)

    selected_models = []

    if "pretrained" in selected_names:
        selected_models.append(pretrained_model)

    if "custom" in selected_names:
        selected_models.append(custom_model)

    return selected_models







def run_selected_detection(frame, scene_type, pretrained_model, custom_model):

    selected_models = get_selected_models(
        scene_type,
        pretrained_model,
        custom_model
    )

    results = []

    for model in selected_models:

        prediction = model.predict(
            source=frame,
            conf=0.5,
            verbose=False
        )

        results.append(prediction)

    return results
