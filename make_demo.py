"""Создаёт синтетический demo_transactions.csv для engine_part.py."""
import numpy as np
import pandas as pd

rng = np.random.default_rng(17)
accounts = [f"ACC{i:03d}" for i in range(30)]
n = 1000

df = pd.DataFrame({
    "transaction_id": [f"TX{i:05d}" for i in range(n)],
    "timestamp": pd.date_range(
        "2026-01-01", periods=n, freq="h", tz="UTC"
    ).astype(str),
    "sender_account": rng.choice(accounts, size=n),
    "receiver_account": rng.choice(accounts, size=n),
    "amount": rng.lognormal(mean=5, sigma=1, size=n).round(2),
})

# Демо цепочка ACC001 → ACC002 → ACC003.
df.loc[0, ["timestamp", "sender_account", "receiver_account", "amount"]] = [
    "2026-01-01T02:00:00Z", "ACC001", "ACC002", 8000
]
df.loc[1, ["timestamp", "sender_account", "receiver_account", "amount"]] = [
    "2026-01-01T02:20:00Z", "ACC002", "ACC003", 7800
]

df.to_csv("demo_transactions.csv", index=False)
print("Создан demo_transactions.csv")