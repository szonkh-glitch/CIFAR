from fastapi import FastAPI, UploadFile, File, HTTPException
import io
import uvicorn
import torch
import torch.nn as nn
from torchvision import transforms
from PIL import Image

# 🧠 МОДЕЛЬ (твоя, без изменений)
class CIFARClassifaction(nn.Module):
    def __init__(self):
        super().__init__()
        self.first = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2)
        )
        self.second = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128 * 4 * 4, 256),
            nn.ReLU(),
            nn.Linear(256, 10)
        )

    def forward(self, x):
        x = self.first(x)
        x = self.second(x)
        return x


# 🔧 ПРАВИЛЬНЫЙ transform (БЕЗ Grayscale!)
transform = transforms.Compose([
    transforms.Resize((32, 32)),
    transforms.ToTensor(),
])

# 🚀 APP
app = FastAPI()

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

model = CIFARClassifaction()
model.load_state_dict(torch.load("model.pth", map_location=device))
model.to(device)
model.eval()


# 🎯 endpoint
@app.post("/predict")
async def predict(image: UploadFile = File(...)):
    try:
        image_data = await image.read()
        if not image_data:
            raise HTTPException(status_code=400, detail="No image")

        # 🔥 ВСЕГДА RGB
        image = Image.open(io.BytesIO(image_data)).convert("RGB")

        # подготовка
        image_tensor = transform(image).unsqueeze(0).to(device)

        with torch.no_grad():
            outputs = model(image_tensor)
            probs = torch.softmax(outputs, dim=1)

            predicted_class = torch.argmax(outputs, 1).item()
            confidence = probs[0][predicted_class].item()

        return {
            "Answer": predicted_class,
            "confidence": confidence
        }

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


# ▶ запуск
if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=8000)