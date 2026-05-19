import requests

url = "http://localhost:5000/api/predict"
file_path = r"c:\Users\tanvi\OneDrive\Desktop\3.2\ml-project\data\train\Pneumonia\Pneumonia_train_0.jpeg"

with open(file_path, "rb") as f:
    files = {"image": f}
    response = requests.post(url, files=files)
    
if response.ok:
    data = response.json()
    heatmap = data.get("heatmap")
    print(f"Success! Heatmap present: {bool(heatmap)}")
    if heatmap:
        print(f"Heatmap starts with: {heatmap[:30]}...")
else:
    print(f"Error {response.status_code}: {response.text}")
