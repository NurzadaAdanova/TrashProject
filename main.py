from fastapi import FastAPI, UploadFile, File, HTTPException
import io
import uvicorn
import torch
from torchvision import transforms
import torch.nn as nn
from PIL import Image


image_app = FastAPI()


class_names = [
    'cardboard',
    'glass',
    'metal',
    'paper',
    'plastic',
    'trash'
]

transform_data = transforms.Compose([
    transforms.Resize((128, 128)),
    transforms.ToTensor()

])


class Trash_dataset(nn.Module):
    def __init__(self, num_classes=6):
        super().__init__()
        self.first = nn.Sequential(
            nn.Conv2d(3, 16, kernel_size=3, padding=1),  #128
            nn.ReLU(),
            nn.MaxPool2d(2),


            nn.Conv2d(16, 32, kernel_size=3, padding=1),  #64
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(32, 64, kernel_size=3, padding=1),  #32
            nn.ReLU(),
            nn.MaxPool2d(2),
        )
        self.second = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64*16*16, 128),
            nn.ReLU(),
            nn.Linear(128, num_classes)
        )

    def forward(self, x):
        x = self.first(x)
        x = self.second(x)
        return x

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model = Trash_dataset()
model.load_state_dict(torch.load('model.pth', map_location=device))
model.to(device)
model.eval()

@image_app.post('/predict/')
async def check_image(file: UploadFile = File(...)):
    try:
        image_data = await file.read()

        if not image_data:
            raise HTTPException(status_code=400, detail='Файл кошулган жок')

        img = Image.open(io.BytesIO(image_data))
        img_tensor = transform_data(img).unsqueeze(0).to(device)

        with torch.no_grad():
            y_pred = model(img_tensor)
            pred = y_pred.argmax(dim=1).item()

        return {
            "class_id": pred,
            "class_name": class_names[pred]
        }

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


if __name__ == '__main__':
    uvicorn.run(image_app, host='127.0.0.1', port=8000)

