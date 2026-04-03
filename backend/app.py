# from flask import Flask, request, jsonify
# from flask_cors import CORS
# from PIL import Image
# import io
# import torch
# import logging

# from config.config import MODEL_PATHS, EPSILON
# from models.model_loader import load_model
# from models.predictor import predict
# from utils.preprocessing import get_transform
# from utils.image_utils import tensor_to_base64
# from adversarial.attacks import fgsm_attack, get_clipping_bounds
# from adversarial.detection import detect_adversarial

# app = Flask(__name__)
# CORS(app)

# # Logging
# logging.basicConfig(filename='logs/app.log', level=logging.INFO)

# device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# # Load model
# model, ckpt = load_model(MODEL_PATHS["resnet"], device)
# idx_to_class = {v: k for k, v in ckpt["class_to_idx"].items()}

# @app.route("/")
# def home():
#     return "API is running successfully!"


# @app.route("/api/predict", methods=["POST"])
# def predict_api():
#     try:
#         file = request.files["image"]
#         img = Image.open(io.BytesIO(file.read())).convert("RGB")

#         transform = get_transform(ckpt)
#         tensor = transform(img).unsqueeze(0).to(device)

#         pred, conf = predict(model, tensor)

#         return jsonify({
#             "class": idx_to_class[pred],
#             "confidence": conf
#         })

#     except Exception as e:
#         logging.error(str(e))
#         return jsonify({"error": str(e)}), 500


# @app.route("/api/adversarial", methods=["POST"])
# def adversarial_api():
#     try:
#         file = request.files["image"]
#         img = Image.open(io.BytesIO(file.read())).convert("RGB")

#         transform = get_transform(ckpt)
#         tensor = transform(img).unsqueeze(0).to(device)

#         pred, conf = predict(model, tensor)
#         label = torch.tensor([pred]).to(device)

#         min_clip, max_clip = get_clipping_bounds(
#             ckpt["mean"], ckpt["std"], device
#         )

#         adv = fgsm_attack(model, tensor, label, EPSILON, min_clip, max_clip)

#         adv_pred, adv_conf = predict(model, adv)

#         detection = detect_adversarial(conf, adv_conf)

#         return jsonify({
#             "original": {
#                 "class": idx_to_class[pred],
#                 "confidence": conf
#             },
#             "adversarial": {
#                 "class": idx_to_class[adv_pred],
#                 "confidence": adv_conf,
#                 # "image": tensor_to_base64(adv, ckpt["mean"], ckpt["std"])
#             },
#             "detection": detection
#         })

#     except Exception as e:
#         logging.error(str(e))
#         return jsonify({"error": str(e)}), 500


# if __name__ == "__main__":
#     app.run(debug=True)

from flask import Flask, request, jsonify
from flask_cors import CORS
from PIL import Image
import io
import torch
import logging
import os

from config.config import MODEL_PATHS, EPSILON
from models.model_loader import load_model
from models.predictor import predict
from utils.preprocessing import get_transform
from adversarial.attacks import fgsm_attack, get_clipping_bounds

app = Flask(__name__)
CORS(app)

# Logging
os.makedirs("logs", exist_ok=True)
logging.basicConfig(filename='logs/app.log', level=logging.INFO)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

#LOAD ALL MODELS
models_dict = {}

for name, path in MODEL_PATHS.items():
    try:
        model, ckpt = load_model(path, device)
        models_dict[name] = {
            "model": model,
            "ckpt": ckpt,
            "idx_to_class": {v: k for k, v in ckpt["class_to_idx"].items()}
        }
        print(f"Loaded model: {name}")
    except Exception as e:
        print(f"Error loading {name}: {e}")

@app.route("/")
def home():
    return {
        "message": "API running",
        "available_models": list(models_dict.keys())
    }


#CLEAN PREDICTION
@app.route("/api/predict", methods=["POST"])
def predict_api():
    try:
        file = request.files["image"]
        model_name = request.form.get("model", list(models_dict.keys())[0])

        if model_name not in models_dict:
            return jsonify({"error": "Invalid model name"}), 400

        selected = models_dict[model_name]
        model = selected["model"]
        ckpt = selected["ckpt"]
        idx_to_class = selected["idx_to_class"]

        img = Image.open(io.BytesIO(file.read())).convert("RGB")
        transform = get_transform(ckpt)
        tensor = transform(img).unsqueeze(0).to(device)

        pred, conf = predict(model, tensor)

        return jsonify({
            "model": model_name,
            "prediction": idx_to_class[pred],
            "confidence": float(conf)
        })

    except Exception as e:
        logging.error(str(e))
        return jsonify({"error": str(e)}), 500


@app.route("/api/adversarial", methods=["POST"])
def adversarial_api():
    try:
        file = request.files["image"]
        model_name = request.form.get("model", list(models_dict.keys())[0])

        if model_name not in models_dict:
            return jsonify({"error": "Invalid model name"}), 400

        selected = models_dict[model_name]
        model = selected["model"]
        ckpt = selected["ckpt"]
        idx_to_class = selected["idx_to_class"]

        img = Image.open(io.BytesIO(file.read())).convert("RGB")
        transform = get_transform(ckpt)
        tensor = transform(img).unsqueeze(0).to(device)

        #CLEAN prediction
        pred, conf = predict(model, tensor)
        label = torch.tensor([pred]).to(device)

        #FGSM attack
        min_clip, max_clip = get_clipping_bounds(
            ckpt["mean"], ckpt["std"], device
        )

        adv_tensor = fgsm_attack(model, tensor, label, EPSILON, min_clip, max_clip)

        #ADV prediction
        adv_pred, adv_conf = predict(model, adv_tensor)

        return jsonify({
            "model": model_name,
            "clean": {
                "class": idx_to_class[pred],
                "confidence": float(conf)
            },
            "adversarial": {
                "class": idx_to_class[adv_pred],
                "confidence": float(adv_conf)
            },
            "robustness": {
                "confidence_drop": float(abs(conf - adv_conf))
            }
        })

    except Exception as e:
        logging.error(str(e))
        return jsonify({"error": str(e)}), 500

@app.route("/api/compare", methods=["POST"])
def compare_models():
    try:
        file = request.files["image"]
        img = Image.open(io.BytesIO(file.read())).convert("RGB")

        results = {}

        for model_name, selected in models_dict.items():
            model = selected["model"]
            ckpt = selected["ckpt"]
            idx_to_class = selected["idx_to_class"]

            transform = get_transform(ckpt)
            tensor = transform(img).unsqueeze(0).to(device)

            pred, conf = predict(model, tensor)

            results[model_name] = {
                "class": idx_to_class[pred],
                "confidence": float(conf)
            }

        best_model = max(results, key=lambda x: results[x]["confidence"])
        best_model = max(results, key=lambda x: results[x]["confidence"])

        return jsonify({
            "results": results,
            "best_model": best_model
        })

        return jsonify(results)

    except Exception as e:
        logging.error(str(e))
        return jsonify({"error": str(e)}), 500

if __name__ == "__main__":
    app.run(debug=True)