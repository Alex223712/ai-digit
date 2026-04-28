import tkinter as tk
import numpy as np
from PIL import Image, ImageDraw
import torch
import torch.nn as nn

# ===== МОДЕЛЬ (простая CNN-заглушка) =====
class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(28*28, 128)
        self.relu = nn.ReLU()
        self.fc2 = nn.Linear(128, 10)

    def forward(self, x):
        x = x.view(-1, 28*28)
        x = self.relu(self.fc1(x))
        x = self.fc2(x)
        return x

model = Net()

# ⚠️ если потом обучишь модель — сюда загрузим:
# model.load_state_dict(torch.load("mnist_cnn.pth"))

model.eval()

# ===== ОКНО =====
window = tk.Tk()
window.title("AI Digit Drawer")

canvas = tk.Canvas(window, width=280, height=280, bg="white")
canvas.pack()

img = Image.new("L", (280, 280), 255)
draw = ImageDraw.Draw(img)

# ===== РИСОВАНИЕ =====
def paint(event):
    x, y = event.x, event.y
    r = 10
    canvas.create_oval(x-r, y-r, x+r, y+r, fill="black")
    draw.ellipse([x-r, y-r, x+r, y+r], fill=0)

canvas.bind("<B1-Motion>", paint)

# ===== ПРЕДСКАЗАНИЕ =====
def predict():
    small = img.resize((28, 28))
    arr = np.array(small)

    arr = arr / 255.0
    tensor = torch.tensor(arr, dtype=torch.float32).unsqueeze(0)

    with torch.no_grad():
        output = model(tensor)
        prediction = torch.argmax(output).item()

    label.config(text=f"Я думаю это: {prediction}")

# ===== ОЧИСТКА =====
def clear():
    canvas.delete("all")
    draw.rectangle([0, 0, 280, 280], fill=255)

btn_predict = tk.Button(window, text="Угадать", command=predict)
btn_predict.pack()

btn_clear = tk.Button(window, text="Очистить", command=clear)
btn_clear.pack()

label = tk.Label(window, text="Нарисуй цифру")
label.pack()

window.mainloop()
