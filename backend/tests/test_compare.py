import requests
import json

url = "http://127.0.0.1:5000/api/compare"

files = {
    "image": open("tests/test.jpg", "rb")
}

response = requests.post(url, files=files)

data = response.json()

print("\nMODEL COMPARISON\n")

for model, result in data["results"].items():
    print(f"{model}")
    print(f"  → Prediction: {result['class']}")
    print(f"  → Confidence: {result['confidence']:.4f}\n")

print(f"Best Model: {data['best_model']}")