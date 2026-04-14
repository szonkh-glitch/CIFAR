import streamlit as st
import torch
import torch.nn as nn
from torchvision import transforms
from PIL import Image

classes = [
    "airplane", "automobile", "bird", "cat", "deer",
    "dog", "frog", "horse", "ship", "truck"
]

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

model = CIFARClassifaction()
model.load_state_dict(torch.load("model.pth", map_location="cpu"))
model.eval()

transform = transforms.Compose([
    transforms.Resize((32, 32)),
    transforms.ToTensor(),
])

st.set_page_config(page_title="CIFAR-10 классификатор")
st.title("Распознавание изображений (CIFAR-10)")

uploaded_file = st.file_uploader(
    "Загрузите изображение",
    type=["png", "jpg", "jpeg"]
)

if uploaded_file is not None:
    image = Image.open(uploaded_file).convert("RGB")

    st.image(image, caption="Загруженное изображение", use_container_width=True)

    if st.button("Определить"):
        with st.spinner("Модель думает..."):
            img = transform(image).unsqueeze(0)

            with torch.no_grad():
                outputs = model(img)
                probs = torch.softmax(outputs, dim=1)

                _, predicted = torch.max(outputs, 1)
                predicted_class = predicted.item()
                confidence = probs[0][predicted_class].item()

            st.success(f"Это: {classes[predicted_class]}")
