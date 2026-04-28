from flask import Flask, request, jsonify
from flask_cors import CORS
import torch
import torch.nn as nn
import numpy as np
from PIL import Image
import base64
import io

app = Flask(__name__)
CORS(app)

# ===== CNN МОДЕЛЬ =====
class CNN(nn.Module):
    def __init__(self):
        super().__init__()
        
        self.conv = nn.Sequential(
            nn.Conv2d(1, 32, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(32, 64, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2)
        )

        self.fc = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64*7*7, 128),
            nn.ReLU(),
            nn.Linear(128, 10)
        )

    def forward(self, x):
        x = x.unsqueeze(1)
        x = self.conv(x)
        x = self.fc(x)
        return x

# ===== ЗАГРУЗКА МОДЕЛИ =====
model = CNN()
model.load_state_dict(torch.load("mnist_cnn.pth", map_location="cpu"))
model.eval()

print("✅ MODEL LOADED")

# ===== PREDICT =====
@app.route("/predict", methods=["POST"])
def predict():
    try:
        data = request.json["image"]

        # decode
        img_data = base64.b64decode(data.split(",")[1])
        img = Image.open(io.BytesIO(img_data)).convert("L")

        arr = np.array(img)

        # инверсия
        arr = 255 - arr

        # обрезка
        coords = np.argwhere(arr > 20)
        if coords.size > 0:
            y0, x0 = coords.min(axis=0)
            y1, x1 = coords.max(axis=0)
            arr = arr[y0:y1+1, x0:x1+1]

        # квадрат
        h, w = arr.shape
        size = max(h, w)
        square = np.zeros((size, size))

        y_offset = (size - h) // 2
        x_offset = (size - w) // 2

        square[y_offset:y_offset+h, x_offset:x_offset+w] = arr

        # resize
        img = Image.fromarray(square).resize((28, 28))
        arr = np.array(img) / 255.0

        tensor = torch.tensor(arr, dtype=torch.float32).unsqueeze(0)

        # ===== ПРЕДСКАЗАНИЕ С ВЕРОЯТНОСТЬЮ =====
        with torch.no_grad():
            output = model(tensor)

            probs = torch.softmax(output, dim=1)
            pred = torch.argmax(probs).item()
            confidence = probs[0][pred].item()

        return jsonify({
            "result": int(pred),
            "confidence": float(confidence)
        })

    except Exception as e:
        print("❌ ERROR:", e)
        return jsonify({"result": "error"})

# ===== RUN =====
if __name__ == "__main__":
    app.run(debug=True)