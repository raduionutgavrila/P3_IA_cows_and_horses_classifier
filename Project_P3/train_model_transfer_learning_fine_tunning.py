import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms, models
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt
import os


# 1. SETUP ȘI CĂI DINAMICE

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
TRAIN_DIR = os.path.join(BASE_DIR, 'dataset', 'train')
MODEL_SAVE_PATH = os.path.join(BASE_DIR, 'model_vaci_cai.pth')

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# 2. DATE (Augmentare pentru Fine-Tuning)

train_transform = transforms.Compose([
    transforms.Resize(256),
    transforms.RandomResizedCrop(224),
    transforms.RandomHorizontalFlip(),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])

train_dataset = datasets.ImageFolder(TRAIN_DIR, transform=train_transform)
train_loader = DataLoader(train_dataset, batch_size=16, shuffle=True)


# 3. DEFINIRE MODEL

model = models.mobilenet_v2(weights='DEFAULT')

# Înghețăm baza pentru Etapa 1
for param in model.parameters():
    param.requires_grad = False

# Adăugăm clasificatorul nou cu Dropout
num_ftrs = model.classifier[1].in_features
model.classifier[1] = nn.Sequential(
    nn.Dropout(p=0.3),
    nn.Linear(num_ftrs, 1),
    nn.Sigmoid()
)
model.to(device)

criterion = nn.BCELoss()
history_loss = []
history_acc = []


# 4. ETAPA 1: TRANSFER LEARNING (5 Epoci)

print("\n--- ETAPA 1: Antrenare Clasificator (LR=0.001) ---")
optimizer = optim.Adam(model.classifier[1].parameters(), lr=0.001)


def run_epoch(epoch_idx, is_fine_tuning=False):
    model.train()
    running_loss, correct, total = 0.0, 0, 0
    for inputs, labels in train_loader:
        inputs, labels = inputs.to(device), labels.to(device).float().unsqueeze(1)
        optimizer.zero_grad()
        outputs = model(inputs)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        running_loss += loss.item()
        preds = (outputs > 0.5).float()
        correct += (preds == labels).sum().item()
        total += labels.size(0)

    epoch_loss = running_loss / len(train_loader)
    epoch_acc = correct / total
    history_loss.append(epoch_loss)
    history_acc.append(epoch_acc)
    prefix = "FT" if is_fine_tuning else "TL"
    print(f"[{prefix}] Epoca {epoch_idx + 1} | Loss: {epoch_loss:.4f} | Acc: {epoch_acc:.4f}")


for epoch in range(5):
    run_epoch(epoch)


# 5. ETAPA 2: FINE-TUNING (10 Epoci)

print("\n--- ETAPA 2: Fine-Tuning (LR=0.0001) ---")
# Dezghețăm ultimele 4 straturi ale MobileNet
for param in model.features[-4:].parameters():
    param.requires_grad = True

# LR mai mic pentru a nu distruge ponderile pre-antrenate
optimizer = optim.Adam(filter(lambda p: p.requires_grad, model.parameters()), lr=0.0001)

for epoch in range(10):
    run_epoch(epoch + 5, is_fine_tuning=True)


# 6. SALVARE ȘI PLOTARE

torch.save(model.state_dict(), MODEL_SAVE_PATH)
print(f"\nModel salvat la: {MODEL_SAVE_PATH}")

# Creare Grafice
plt.figure(figsize=(12, 5))

# Plot Loss
plt.subplot(1, 2, 1)
plt.plot(history_loss, label='Training Loss', color='blue', marker='o')
plt.axvline(x=4.5, color='red', linestyle='--', label='Start Fine-Tuning')
plt.title('Evoluție Loss')
plt.xlabel('Epoca')
plt.ylabel('Eroare (Loss)')
plt.legend()

# Plot Accuracy
plt.subplot(1, 2, 2)
plt.plot(history_acc, label='Training Accuracy', color='green', marker='s')
plt.axvline(x=4.5, color='red', linestyle='--', label='Start Fine-Tuning')
plt.title('Evoluție Acuratețe')
plt.xlabel('Epoca')
plt.ylabel('Acuratețe (%)')
plt.legend()

plt.tight_layout()
plt.savefig(os.path.join(BASE_DIR, 'grafic_antrenare.png'))  # Salvează graficul ca imagine
plt.show()