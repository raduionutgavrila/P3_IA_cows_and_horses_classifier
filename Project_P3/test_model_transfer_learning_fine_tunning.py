import torch
import torch.nn as nn
from torchvision import datasets, transforms, models
from torch.utils.data import DataLoader
from sklearn.metrics import classification_report
import os

# 1. CĂI DINAMICE (Identice cu cele de la antrenare)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
TEST_DIR = os.path.join(BASE_DIR, 'dataset', 'test')
MODEL_LOAD_PATH = os.path.join(BASE_DIR, 'model_vaci_cai.pth')

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

print(f"Directorul Proiectului: {BASE_DIR}")
print(f"Căutăm datele de test în: {TEST_DIR}")


# 2. TRANSFORMĂRI (Doar prelucrare, fără augmentare)

test_transform = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])

# Verificăm dacă folderul de test există
if not os.path.exists(TEST_DIR):
    raise FileNotFoundError(f"EROARE: Nu am găsit folderul {TEST_DIR}")

test_dataset = datasets.ImageFolder(TEST_DIR, transform=test_transform)
test_loader = DataLoader(test_dataset, batch_size=16, shuffle=False)


# 3. RECONSTRUIRE ARHITECTURĂ MODEL

# Trebuie să recreăm exact aceeași structură ca la antrenare
model = models.mobilenet_v2(weights=None)  # Nu descărcăm weights din nou

num_ftrs = model.classifier[1].in_features
model.classifier[1] = nn.Sequential(
    nn.Dropout(p=0.5),  # Dropout trebuie să fie prezent în structură
    nn.Linear(num_ftrs, 1),
    nn.Sigmoid()
)


# 4. ÎNCĂRCARE GREUTĂȚI SALVATE (.pth)

if os.path.exists(MODEL_LOAD_PATH):
    # Încărcăm "creierul" modelului salvat anterior
    model.load_state_dict(torch.load(MODEL_LOAD_PATH, map_location=device))
    model.to(device)
    model.eval()  # MOD EVALUARE: Dezactivează Dropout-ul pentru testare
    print(f"Modelul a fost încărcat cu succes de la: {MODEL_LOAD_PATH}")
else:
    print(f"EROARE: Nu am găsit fișierul {MODEL_LOAD_PATH}!")
    print("Trebuie să rulezi mai întâi 'train_model.py'.")
    exit()


# 5. EVALUARE FINALĂ

all_preds = []
all_labels = []

print("\nSe rulează testarea pe imagini...")

with torch.no_grad():  # Dezactivăm calculul gradienților (economisește memorie)
    for inputs, labels in test_loader:
        inputs = inputs.to(device)
        outputs = model(inputs)

        # Aplicăm pragul de 0.5 pentru clasificarea binară
        preds = (outputs > 0.5).float()

        all_preds.extend(preds.cpu().numpy())
        all_labels.extend(labels.numpy())


# 6. AFIȘARE RAPORT

print("\n" + "=" * 45)
print("     RAPORT FINAL DE TESTARE (FINE-TUNING)")
print("=" * 45)
print(classification_report(all_labels, all_preds, target_names=test_dataset.classes))