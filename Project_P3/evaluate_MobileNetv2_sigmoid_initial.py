import torch
import torch.nn as nn
from torchvision import datasets, transforms, models
from torch.utils.data import DataLoader
from sklearn.metrics import classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns
import os

# 1. Configurare Căi Relatve
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
TEST_DIR = os.path.join(BASE_DIR, 'dataset', 'test')

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# 2. Transformări (Standard pentru MobileNet)
transform = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])

# 3. Încărcare Date de Test
if not os.path.exists(TEST_DIR):
    raise FileNotFoundError(f"Nu s-a găsit folderul de test la: {TEST_DIR}")

test_dataset = datasets.ImageFolder(TEST_DIR, transform=transform)
test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False)

# 4. Construire Model (FĂRĂ ANTRENARE)
# Luăm baza, dar stratul final va fi pur aleatoriu
model = models.mobilenet_v2(weights='DEFAULT')

# Înlocuim clasificatorul cu unul nou, neantrenat (ponderi random)
num_ftrs = model.classifier[1].in_features
model.classifier[1] = nn.Sequential(
    nn.Linear(num_ftrs, 1),
    nn.Sigmoid()
)

model.to(device)
model.eval()  # Punem în mod evaluare, dar ponderile rămân cele inițiale (random)

# 5. Evaluare
all_preds = []
all_labels = []

print("Evaluăm modelul neantrenat (Sigmoid Random)...")

with torch.no_grad():
    for inputs, labels in test_loader:
        inputs = inputs.to(device)
        outputs = model(inputs)

        preds = (outputs > 0.5).float()
        all_preds.extend(preds.cpu().numpy())
        all_labels.extend(labels.numpy())

# 6. Afișare Raport
print("\n" + "=" * 45)
print("METRICI MODEL NEANTRENAT ")
print("=" * 45)
print(classification_report(all_labels, all_preds, target_names=test_dataset.classes))

# 7. Grafic: Matricea de Confuzie
cm = confusion_matrix(all_labels, all_preds)
plt.figure(figsize=(8, 6))
sns.heatmap(cm, annot=True, fmt='d', cmap='Reds',
            xticklabels=test_dataset.classes,
            yticklabels=test_dataset.classes)

plt.xlabel('Predicție (Random)')
plt.ylabel('Adevăr (Real)')
plt.title('Matricea de Confuzie - Model Neantrenat (Baseline)')
plt.show()