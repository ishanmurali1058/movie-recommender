import numpy as np
import torch
from torch import nn

SPLITS_FILE = "splits.npz"
VECTORS_FILE = "text_vectors.npy"
MODEL_FILE = "model.pt"
EMB_DIM = 32
HIDDEN_DIM = 128
BATCH_SIZE = 1024
LEARNING_RATE = 1e-3
WEIGHT_DECAY = 0.05
DROPOUT = 0.3
INPUT_NOISE = 0.02
MAX_EPOCHS = 100
PATIENCE = 5
SEED = 42


class Recommender(nn.Module):
    def __init__(self, num_users, num_people, text_dim, global_mean):
        super().__init__()
        self.user_emb = nn.Embedding(num_users, EMB_DIM)
        self.user_bias = nn.Embedding(num_users, 1)
        self.movie_encoder = nn.Sequential(
            nn.Linear(text_dim, HIDDEN_DIM),
            nn.ReLU(),
            nn.Dropout(DROPOUT),
            nn.Linear(HIDDEN_DIM, EMB_DIM),
        )
        self.movie_bias = nn.Linear(text_dim, 1)
        self.people_emb = nn.EmbeddingBag(num_people, EMB_DIM, mode="mean",
                                          padding_idx=0)
        self.people_bias = nn.EmbeddingBag(num_people, 1, mode="mean",
                                           padding_idx=0)
        self.global_bias = nn.Parameter(torch.tensor(global_mean))
        nn.init.normal_(self.user_emb.weight, std=0.1)
        nn.init.zeros_(self.user_bias.weight)
        nn.init.normal_(self.people_emb.weight, std=0.01)
        nn.init.zeros_(self.people_bias.weight)

    def forward(self, users, movie_text, people):
        u = self.user_emb(users)
        m = self.movie_encoder(movie_text) + self.people_emb(people)
        dot = (u * m).sum(dim=1)
        return (dot
                + self.user_bias(users).squeeze(1)
                + self.movie_bias(movie_text).squeeze(1)
                + self.people_bias(people).squeeze(1)
                + self.global_bias)


def load_split(data, name):
    users = torch.from_numpy(data[f"{name}_users"])
    movies = torch.from_numpy(data[f"{name}_movies"])
    ratings = torch.from_numpy(data[f"{name}_ratings"])
    return users, movies, ratings


def rmse(model, split, text_vectors, movie_people):
    users, movies, ratings = split
    model.eval()
    with torch.no_grad():
        preds = model(users, text_vectors[movies], movie_people[movies])
    model.train()
    return torch.sqrt(((preds - ratings) ** 2).mean()).item()


def main():
    torch.manual_seed(SEED)
    data = np.load(SPLITS_FILE)
    text_vectors = torch.from_numpy(np.load(VECTORS_FILE))
    train = load_split(data, "train")
    test = load_split(data, "test")
    cold_val = load_split(data, "cold_val")
    cold_test = load_split(data, "cold_test")
    num_users = int(data["num_users"])
    movie_people = torch.from_numpy(data["movie_people"])
    num_people = int(data["num_people"])

    global_mean = train[2].mean().item()
    for name, split in [("test", test), ("cold-val", cold_val),
                        ("cold-test", cold_test)]:
        baseline = torch.sqrt(((split[2] - global_mean) ** 2).mean()).item()
        print(f"Baseline RMSE on {name} (always guessing {global_mean:.2f}): {baseline:.4f}")

    model = Recommender(num_users, num_people, text_vectors.shape[1], global_mean)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE,
                                  weight_decay=WEIGHT_DECAY)
    loss_fn = nn.MSELoss()

    best_val = float("inf")
    bad_epochs = 0
    n = len(train[2])

    for epoch in range(1, MAX_EPOCHS + 1):
        order = torch.randperm(n)
        total_loss = 0.0
        for start in range(0, n, BATCH_SIZE):
            idx = order[start:start + BATCH_SIZE]
            users, movies, ratings = train[0][idx], train[1][idx], train[2][idx]

            movie_text = text_vectors[movies]
            movie_text = movie_text + torch.randn_like(movie_text) * INPUT_NOISE

            preds = model(users, movie_text, movie_people[movies])
            loss = loss_fn(preds, ratings)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            total_loss += loss.item() * len(idx)

        train_rmse = (total_loss / n) ** 0.5
        test_rmse = rmse(model, test, text_vectors, movie_people)
        val_rmse = rmse(model, cold_val, text_vectors, movie_people)
        print(f"Epoch {epoch:2d}   train {train_rmse:.4f}   "
              f"test {test_rmse:.4f}   cold-val {val_rmse:.4f}")

        if val_rmse < best_val:
            best_val = val_rmse
            bad_epochs = 0
            torch.save(model.state_dict(), MODEL_FILE)
        else:
            bad_epochs += 1
            if bad_epochs >= PATIENCE:
                print("Cold-val RMSE stopped improving, so training stopped early.")
                break

    model.load_state_dict(torch.load(MODEL_FILE))
    print(f"\nBest model (saved to {MODEL_FILE}):")
    print(f"  test RMSE:      {rmse(model, test, text_vectors, movie_people):.4f}")
    print(f"  cold-val RMSE:  {best_val:.4f}")
    print(f"  cold-test RMSE: {rmse(model, cold_test, text_vectors, movie_people):.4f}")


if __name__ == "__main__":
    main()