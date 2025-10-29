import kagglehub
import os, time, copy, joblib
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
import torch
from torch import nn, optim
from torch.utils.data import DataLoader, random_split
from torchvision import transforms
from torchvision.datasets import ImageFolder
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import classification_report, accuracy_score, confusion_matrix, ConfusionMatrixDisplay, roc_curve, auc
from sklearn.preprocessing import label_binarize

# import zbioru z danymi
path = kagglehub.dataset_download("orvile/brain-cancer-mri-dataset")

# tworzenie/wybór folderu do zapisu metryk i wykresów
save_path_dir = "brain_with_mlp_v2"
os.makedirs(save_path_dir, exist_ok=True)

# ustawianie cuda lub cpu
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"device: {device}")

torch.manual_seed(42)
torch.cuda.manual_seed(42)

transform = transforms.Compose([
    transforms.Grayscale(num_output_channels=1),
    transforms.Resize((256, 256)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomVerticalFlip(),
    transforms.ToTensor(),
])

# wczytywanie danych
train_data = ImageFolder(root=f"{path}/Brain_Cancer raw MRI data/Brain_Cancer", transform=transform)

# zapisanie nazw klas
class_names = train_data.classes

# dzielenie danych
train_size = int(0.8 * len(train_data))
valid_size = int(0.1 * len(train_data))
test_size = len(train_data) - train_size - valid_size

# tworzenie data setów
train_data, valid_data, test_data = random_split(train_data, [train_size, valid_size, test_size], generator=torch.Generator().manual_seed(42))

BATCH_SIZE = 32
EPOCHS = 20

# tworzenie dataloaderów
train_dataloader = DataLoader(train_data, batch_size=BATCH_SIZE, shuffle=True)
valid_dataloader = DataLoader(valid_data, batch_size=BATCH_SIZE, shuffle=False)
test_dataloader = DataLoader(test_data, batch_size=BATCH_SIZE, shuffle=False)

print(f"Długość train dataloader: {len(train_dataloader)} paczek o {BATCH_SIZE} próbkach")
print(f"Długość valid dataloader: {len(valid_dataloader)} paczek o {BATCH_SIZE} próbkach")
print(f"Długość test dataloader: {len(test_dataloader)} paczek o {BATCH_SIZE} próbkach")

class ConvNet(nn.Module):
    def __init__(self):
        super(ConvNet, self).__init__()
        self.block1 = nn.Sequential(
            nn.Conv2d(in_channels=1, out_channels=64, kernel_size=3, stride=1, padding=0),
            nn.BatchNorm2d(num_features=64),
            nn.ReLU(),
            nn.Conv2d(in_channels=64, out_channels=64, kernel_size=3, stride=1, padding=0),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )
        self.block2 = nn.Sequential(
            nn.Conv2d(in_channels=64, out_channels=128, kernel_size=3, stride=1, padding=0),
            nn.BatchNorm2d(num_features=128),
            nn.ReLU(),
            nn.Conv2d(in_channels=128, out_channels=128, kernel_size=3, stride=1, padding=0),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )
        self.flatten = nn.Flatten()
        self.fc1 = nn.Sequential(
            nn.Linear(in_features=128 * 61 * 61, out_features=256),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(in_features=256, out_features=512),
            nn.ReLU(),
        )
        self.fc2 = nn.Linear(in_features=512, out_features=3)

    def get_features(self, x):
        x = self.block1(x)
        x = self.block2(x)
        x = self.flatten(x)
        feats = self.fc1(x)
        return feats

    def forward(self, x):
        feats = self.get_features(x)
        x = self.fc2(feats)
        return x

def extract_features(model, loader):
    model.eval()
    features, labels = [], []
    with torch.no_grad():
        for X, y in loader:
            X = X.to(device)
            y = y.to(device)
            feats = model.get_features(X)
            features.append(feats.cpu())
            labels.append(y.cpu())
    return torch.cat(features).numpy(), torch.cat(labels).numpy()

model = ConvNet().to(device)
optimizer = optim.Adam(model.parameters(), lr=1e-4)
loss_fn = nn.CrossEntropyLoss()

best_valid_loss = np.inf
train_losses = []
valid_losses = []
train_accs = []
valid_accs = []

# dane do early stoppingu
patience = 3
counter = 0
best_weights = copy.deepcopy(model.state_dict())

trained_epochs = 0  # na wypadek zastosowania early stoppingu będziemy ręcznie zliczać odbyte epoki

start_cnn = time.time()

for epoch in range(EPOCHS):
    print(f"[Epoch {epoch + 1}/{EPOCHS}]")
    trained_epochs += 1
    # uczenie
    model.train()
    train_loss = 0
    train_corrects = 0
    train_samples = 0

    for batch, (X, y) in enumerate(train_dataloader):
        X, y = X.to(device), y.to(device)
        optimizer.zero_grad()
        out = model(X)
        loss = loss_fn(out, y)
        loss.backward()
        optimizer.step()
        train_loss += loss.item()

        _, preds = torch.max(out, 1)
        train_corrects += (preds == y).sum().item()
        train_samples += y.size(0)


        if batch % 40 == 0:
            print(f"    Model widział {batch * len(X)}/{len(train_dataloader.dataset)} próbek uczących")

    train_loss = train_loss / len(train_dataloader)
    print(f"    Train Loss: {train_loss:.4f}")

    train_acc = train_corrects / train_samples
    print(f"    Train  Acc: {train_acc:.4f}")

    # zbieranie strat i celności uczenia
    train_losses.append(train_loss)
    train_accs.append(train_acc)

    # walidacja
    model.eval()
    valid_loss = 0
    valid_corrects = 0
    valid_samples = 0

    with torch.no_grad():
        for batch, (X, y) in enumerate(valid_dataloader):
            X, y = X.to(device), y.to(device)
            out = model(X)
            loss = loss_fn(out, y)
            valid_loss += loss.item()

            _, preds = torch.max(out, 1)
            valid_corrects += (preds == y).sum().item()
            valid_samples += y.size(0)

            if batch % 5 == 0:
                print(f"    Model widział {batch * len(X)}/{len(valid_dataloader.dataset)} próbek walidacyjnych")

    valid_loss = valid_loss / len(valid_dataloader)
    print(f"    Valid Loss: {valid_loss:.4f}")

    valid_acc = valid_corrects / valid_samples
    print(f"    Valid  Acc: {valid_acc:.4f}")

    # zbieranie strat i celności walidacji
    valid_losses.append(valid_loss)
    valid_accs.append(valid_acc)

    # sprawdzanie straty zbioru walidacyjnego do early stoppingu
    if valid_loss < best_valid_loss:
        best_valid_loss = valid_loss
        best_weights = copy.deepcopy(model.state_dict())
        torch.save(model.state_dict(), f"{save_path_dir}/best_model.pth")
        counter = 0
    else:
        counter += 1

    if counter >= patience:
        print(f"Early stopping at epoch {epoch + 1}")
        break

# wczytanie najlepszego modelu
model.load_state_dict(torch.load(f"{save_path_dir}/best_model.pth"))

end_cnn = time.time()
print(f"Trenowanie modelu zajęło: {(end_cnn - start_cnn) // 60:.0f} minut {(end_cnn - start_cnn) % 60:.2f} sekund.")

print("Ekstrakcja cech i klas uczących...")
X_train, y_train = extract_features(model, train_dataloader)
print("Ekstrakcja cech i klas testowych...")
X_test, y_test = extract_features(model, test_dataloader)

#
# klasyfikator zewnętrzny MLP
#
print("\n[MLP fitting]\n")
mlp = MLPClassifier(hidden_layer_sizes=(512, 256,), activation="relu", solver="adam", alpha=1e-4, batch_size=64, max_iter=1000, early_stopping=True, verbose=True, random_state=42)
start_mlp = time.time()
mlp.fit(X_train, y_train)
end_mlp = time.time()
print(f"Trenowanie klasyfikatora zajęło: {(end_mlp - start_mlp) // 60:.0f} minut {(end_mlp - start_mlp) % 60:.2f} sekund")

full_time = end_cnn - start_cnn + end_mlp - start_mlp
print(f"Cały trening zajął łącznie {full_time // 60:.0f} minut {full_time % 60:.2f} sekund")

print("Zapisywanie klasyfikatora...")
joblib.dump(mlp, f"{save_path_dir}/mlp_classifier.pkl")

# wizualizacja i zapis funkcji straty modelu CNN
xvals = list(range(1, trained_epochs + 1))
# plot
fig, ax = plt.subplots()
ax.plot(xvals, train_losses, "o-", label="Train losses")
ax.plot(xvals, valid_losses, "o-", label="Valid losses")
plt.legend()
plt.xlabel("Epochs")
plt.xticks(xvals)
plt.ylabel("Loss")
plt.title("Train and Valid Losses")
plt.tight_layout()
plt.savefig(f"{save_path_dir}/cnn_losses.png")
plt.show()

# wizualizacja i zapis celności modelu CNN
# plot
fig, ax = plt.subplots()
ax.plot(xvals, train_accs, "o-", label="Train accuracies")
ax.plot(xvals, valid_accs, "o-", label="Valid accuracies")
plt.legend()
plt.xlabel("Epochs")
plt.xticks(xvals)
plt.ylabel("Accuracy")
plt.title("Train and Valid Accuracies")
plt.tight_layout()
plt.savefig(f"{save_path_dir}/cnn_accs.png")
plt.show()

# zapis do .csv i .json
loss_df = pd.DataFrame({"epoch": xvals, "train_loss": train_losses, "train_acc": train_accs, "valid_loss": valid_losses, "valid_acc": valid_accs})
loss_df.to_csv(f"{save_path_dir}/cnn_metrics.csv", index=False)
loss_df.to_json(f"{save_path_dir}/cnn_metrics.json", index=False)

# wizualizacja i zapis funkcji straty i celności klasyfikatora
class_losses = mlp.loss_curve_      # zbiór strat klasyfikatora
class_accs = mlp.validation_scores_ # zbiór celności walidacji dla epok
class_epochs = mlp.n_iter_          # liczba epok klasyfikatora

xvals = list(range(1, class_epochs + 1))
# plot
fig, ax = plt.subplots()
ax.plot(xvals, class_losses, "o-", label="Class losses")
plt.legend()
plt.xlabel("Epochs")
plt.ylabel("Loss")
plt.title("Class Losses")
plt.savefig(f"{save_path_dir}/class_losses.png")
plt.show()

# plot
fig, ax = plt.subplots()
ax.plot(xvals, class_accs, "o-", label="Class validation scores")
plt.legend()
plt.xlabel("Epochs")
plt.ylabel("Validation Scores")
plt.title("Class Validation Scores")
plt.savefig(f"{save_path_dir}/class_val_scores.png")
plt.show()

# zapis do .csv i .json
class_df = pd.DataFrame({"epoch": xvals, "class_loss": class_losses, "val_score": class_accs})
class_df.to_csv(f"{save_path_dir}/class_metrics.csv", index=False)
class_df.to_json(f"{save_path_dir}/class_metrics.json", index=False)

# predykcja klas po trenowaniu klasyfikatora
y_pred = mlp.predict(X_test)

#
# raport klasyfikacji modelu po przetrenowaniu klasyfikatora
#
print("Raport klasyfikacji:")
report = classification_report(y_test, y_pred, target_names=class_names, output_dict=True)
df = pd.DataFrame(report).transpose()
print(df)
df.to_csv(f"{save_path_dir}/report.csv")
df.to_json(f"{save_path_dir}/report.json")

print(f"Accuracy: {accuracy_score(y_test, y_pred)*100:.2f}%")

#
# macierz pomyłek
#
print("Macierz pomyłek:")
cm = confusion_matrix(y_test, y_pred)
print(cm)

cm_disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=class_names)

fig, ax = plt.subplots()
cm_disp.plot(xticks_rotation="horizontal", cmap="Blues", ax=ax, colorbar=True)

cm_disp.ax_.set_title("Confusion Matrix")
plt.tight_layout()

# zapisywanie i wyświetlenie macierzy pomyłek
plt.savefig(f"{save_path_dir}/confusion_matrix.png")
plt.show()

#
# krzywa ROC
#
y_test_bin = label_binarize(y_test, classes=np.arange(len(class_names)))
y_score = mlp.predict_proba(X_test)

# plot
plt.figure(figsize=(5,5))
for i in range(len(class_names)):
    fpr, tpr, _ = roc_curve(y_test_bin[:, i], y_score[:, i])
    roc_auc = auc(fpr, tpr)
    plt.plot(fpr, tpr, lw=2, label=f'{class_names[i]} (AUC = {roc_auc:.2f})')

plt.plot([0, 1], [0, 1], color='gray', linestyle='--')
plt.xlim([-0.01, 1.01])
plt.ylim([-0.01, 1.01])
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('ROC Curves')
plt.legend(loc="lower right")
plt.tight_layout()

# zapisywanie i wyświetlanie krzywej ROC
plt.savefig(f"{save_path_dir}/roc_curve.png")
plt.show()
