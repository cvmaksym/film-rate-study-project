import json
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split

from core.config import MODEL_FILE, VECTORIZED_REVIEWS, VOCAB_SIZE
from core.model import RatingMLP

BATCH_SIZE = 128
EPOCHS = 20
LR = 1e-3

# Fix the seed for reproducibility
torch.manual_seed(42)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# 1. Load compact indices and ratings from JSONL
indices_list, ratings = [], []
with open(VECTORIZED_REVIEWS, "r", encoding="utf-8") as f:
    for line in f:
        if line.strip():
            item = json.loads(line)
            indices_list.append(item["idx"])
            ratings.append(float(item["rating"]))

# 2. Shuffle and split into training (85%) and validation (15%)
X_train, X_val, y_train, y_val = train_test_split(
    indices_list, ratings, test_size=0.15, random_state=42, stratify=ratings
)


# 3. The Dataset builds a vector of 10,000 zeros and ones on the fly for each batch
class ReviewDataset(Dataset):
    def __init__(self, idx_data, targets):
        self.idx_data = idx_data
        self.targets = targets

    def __len__(self):
        return len(self.targets)

    def __getitem__(self, i):
        x = torch.zeros(VOCAB_SIZE, dtype=torch.float32)
        x[self.idx_data[i]] = 1.0
        y = torch.tensor(self.targets[i], dtype=torch.float32)
        return x, y


train_loader = DataLoader(ReviewDataset(X_train, y_train), batch_size=BATCH_SIZE, shuffle=True)
val_loader = DataLoader(ReviewDataset(X_val, y_val), batch_size=BATCH_SIZE)


# 4. Model (the architecture is defined in core/model.py)
model = RatingMLP().to(device)
criterion = nn.MSELoss()
optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-3)

best_val_mae = float("inf")
print(f"Device: {device} | Training: {len(X_train)} | Validation: {len(X_val)}")

# 5. Training loop
for epoch in range(1, EPOCHS + 1):
    model.train()
    train_loss = 0.0

    for x_batch, y_batch in train_loader:
        x_batch, y_batch = x_batch.to(device), y_batch.to(device)

        optimizer.zero_grad()
        preds = model(x_batch)
        loss = criterion(preds, y_batch)
        loss.backward()
        optimizer.step()

        train_loss += loss.item() * len(y_batch)

    train_loss /= len(X_train)

    # Evaluate on the validation set
    model.eval()
    val_loss = 0.0
    val_mae = 0.0

    with torch.no_grad():
        for x_batch, y_batch in val_loader:
            x_batch, y_batch = x_batch.to(device), y_batch.to(device)
            preds = model(x_batch)
            val_loss += criterion(preds, y_batch).item() * len(y_batch)

            # Clamp predictions to 1..10 for a fair error measurement
            clamped = torch.clamp(preds, 1.0, 10.0)
            val_mae += torch.abs(clamped - y_batch).sum().item()

    val_loss /= len(X_val)
    val_mae /= len(X_val)

    print(
        f"Epoch {epoch:02d}/{EPOCHS} | "
        f"Train MSE: {train_loss:.3f} | "
        f"Val MSE: {val_loss:.3f} | "
        f"Mean absolute error (MAE): {val_mae:.3f} points"
    )

    if val_mae < best_val_mae:
        best_val_mae = val_mae
        torch.save(model.state_dict(), MODEL_FILE)

print(f"Done! Best validation MAE: {best_val_mae:.3f} points (saved to models/best_model.pth)")