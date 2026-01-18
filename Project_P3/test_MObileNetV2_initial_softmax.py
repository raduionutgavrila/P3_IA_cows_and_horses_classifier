import torch
from torchvision import datasets, transforms, models
from torch.utils.data import DataLoader
from sklearn.metrics import classification_report
import os

# 1. Configurare Cale
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
test_dir = os.path.join(BASE_DIR, 'dataset', 'test')

# 2. Transformări (Redimensionarea la 224x224 pentru MobileNetV2)
transform = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])

# 3. Încărcare Date
test_dataset = datasets.ImageFolder(test_dir, transform=transform)
test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False)

# 4. Model NEMODIFICAT (Original 1000 clase)
model = models.mobilenet_v2(weights='DEFAULT')
model.eval()

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model.to(device)

# Indecșii ImageNet pentru Cai (339, 340, 341) și Vaci (345, 346, 347)
# Modelul original dă un număr între 0 și 999
relevant_indices = [339, 340, 341, 345, 346, 347]
horse_indices = [339, 340, 341]

all_preds = []
all_labels = []

print(f"Evaluare model original pe {len(test_dataset)} imagini...")

with torch.no_grad():
    for inputs, labels in test_loader:
        inputs = inputs.to(device)
        outputs = model(inputs)  # Obținem 1000 de ieșiri

        # Filtrăm: Ne uităm doar la cele 6 coloane pe care le considerăm noi "corecte"
        relevant_outputs = outputs[:, relevant_indices]

        # Luăm indexul maxim doar din cele 6 opțiuni
        _, sub_preds = torch.max(relevant_outputs, 1)

        for i in range(len(sub_preds)):
            final_idx = relevant_indices[sub_preds[i].item()]

            # Mapăm la clasele tale: 0 pentru Cal, 1 pentru Vacă
            if final_idx in horse_indices:
                all_preds.append(0)
            else:
                all_preds.append(1)

            all_labels.append(labels[i].item())

# 5. Afișare Raport
print("\n" + "=" * 45)
print("METRICI MODEL NEMODIFICAT ")
print("=" * 45)
print(classification_report(all_labels, all_preds, target_names=test_dataset.classes))