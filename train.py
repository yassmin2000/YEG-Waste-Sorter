import argparse
import os
import torch
import mlflow
from sklearn.metrics import ConfusionMatrixDisplay, classification_report, f1_score
from sklearn.model_selection import train_test_split
from torch import nn
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, models, transforms as T

parser = argparse.ArgumentParser()
parser.add_argument("--name", default="baseline")
parser.add_argument("--lr", type=float, default=3e-4)
parser.add_argument("--epochs", type=int, default=8)
parser.add_argument("--freeze", action="store_true", help="train only the last layers")
args = parser.parse_args()

SIZE, MEAN, STD = 224, [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]
train_tf = T.Compose([T.RandomResizedCrop(SIZE, scale=(0.6, 1.0)), T.RandomHorizontalFlip(),
                      T.ColorJitter(0.2, 0.2, 0.2), T.ToTensor(), T.Normalize(MEAN, STD)])
test_tf = T.Compose([T.Resize((SIZE, SIZE)), T.ToTensor(), T.Normalize(MEAN, STD)])

# Two views of the same photos: one with random changes, one without
train_view = datasets.ImageFolder("data/realwaste", transform=train_tf)
test_view = datasets.ImageFolder("data/realwaste", transform=test_tf)
classes, y = train_view.classes, train_view.targets
train_ids, rest = train_test_split(range(len(y)), test_size=0.3, stratify=y, random_state=42)
val_ids, test_ids = train_test_split(rest, test_size=0.5, stratify=[y[i] for i in rest], random_state=42)

train_dl = DataLoader(Subset(train_view, train_ids), batch_size=32, shuffle=True)
val_dl = DataLoader(Subset(test_view, val_ids), batch_size=32)
test_dl = DataLoader(Subset(test_view, test_ids), batch_size=32)

device = "cuda" if torch.cuda.is_available() else "cpu"
model = models.mobilenet_v3_small(weights="DEFAULT")
if args.freeze:
    for p in model.features.parameters():
        p.requires_grad = False
model.classifier[3] = nn.Linear(model.classifier[3].in_features, len(classes))
model.to(device)
optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr)

def predict(loader):
    model.eval()
    truth, preds = [], []
    with torch.no_grad():
        for x, t in loader:
            preds += model(x.to(device)).argmax(1).tolist()
            truth += t.tolist()
    return truth, preds

os.makedirs("models", exist_ok=True)
os.makedirs("reports", exist_ok=True)
path = f"models/{args.name}.pt"
mlflow.set_tracking_uri("sqlite:///mlflow.db")
mlflow.set_experiment("waste-classifier")
mlflow.start_run(run_name=args.name)
mlflow.log_params(vars(args))
best = -1
for epoch in range(args.epochs):
    model.train()
    total = 0
    for x, t in train_dl:
        loss = nn.functional.cross_entropy(model(x.to(device)), t.to(device))
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        total += loss.item()
    f1 = f1_score(*predict(val_dl), average="macro")
    print(f"epoch {epoch}: loss {total / len(train_dl):.3f}, val macro F1 {f1:.3f}")
    mlflow.log_metrics({"train_loss": total / len(train_dl), "val_macro_f1": f1}, step=epoch)
    if f1 > best:
        best = f1
        torch.save({"state": model.state_dict(), "classes": classes}, path)


# Use the test photos once, at the very end
model.load_state_dict(torch.load(path)["state"])
truth, preds = predict(test_dl)
report = classification_report(truth, preds, target_names=classes, zero_division=0)
print(report)
open(f"reports/{args.name}.txt", "w").write(report)
ConfusionMatrixDisplay.from_predictions(truth, preds, display_labels=classes, xticks_rotation=90)\
    .figure_.savefig(f"reports/{args.name}_confusion.png", bbox_inches="tight")
mlflow.log_metric("best_val_macro_f1", best)
mlflow.log_artifact(path)
mlflow.log_artifact(f"reports/{args.name}_confusion.png")