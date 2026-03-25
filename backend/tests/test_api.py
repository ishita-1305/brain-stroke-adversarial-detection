import requests

url = "http://127.0.0.1:5000/api/predict"

files = {
    "image": open("tests/test.jpg", "rb")
}

response = requests.post(url, files=files)
print(response.json())
