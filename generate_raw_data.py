

The raw file contains the typical problems found in real data:
missing values, duplicate rows, outliers, inconsistent text, mixed date
formats, invalid values and numbers stored as text.
"""
import numpy as np
import pandas as pd

rng = np.random.default_rng(42)
N = 5000

categories = {
    "Electronics": (["Headphones", "Smartwatch", "Bluetooth Speaker", "Power Bank"], (800, 6000)),
    "Clothing": (["T-Shirt", "Jeans", "Jacket", "Sneakers"], (300, 3500)),
    "Home & Kitchen": (["Mixer Grinder", "Cookware Set", "Water Bottle", "Lamp"], (250, 4500)),
    "Beauty": (["Face Wash", "Moisturizer", "Perfume", "Lipstick"], (150, 2500)),
    "Books": (["Novel", "Textbook", "Comics", "Self-Help"], (100, 1200)),
}
regions = {
    "North": ["Delhi", "Jaipur", "Lucknow"],
    "South": ["Chennai", "Coimbatore", "Bengaluru"],
    "East": ["Kolkata", "Patna", "Bhubaneswar"],
    "West": ["Mumbai", "Pune", "Ahmedabad"],
}
payments = ["UPI", "Credit Card", "Debit Card", "Cash on Delivery", "Net Banking"]
segments = ["Regular", "Premium", "New"]

cat_list = rng.choice(list(categories), N, p=[.25, .25, .2, .15, .15])
dates = pd.to_datetime("2025-01-01") + pd.to_timedelta(rng.integers(0, 365, N), unit="D")

rows = []
for i in range(N):
    cat = cat_list[i]
    prods, (lo, hi) = categories[cat]
    reg = str(rng.choice(list(regions), p=[.25, .3, .2, .25]))
    qty = int(rng.choice([1, 2, 3, 4, 5], p=[.4, .25, .15, .12, .08]))
    price = round(float(rng.uniform(lo, hi)), 2)
    disc = float(rng.choice([0, 5, 10, 15, 20, 25], p=[.3, .2, .2, .15, .1, .05]))
    rows.append({
        "order_id": f"ORD{10000 + i}",
        "order_date": dates[i],
        "customer_id": f"CUST{rng.integers(1000, 3200)}",
        "customer_age": int(np.clip(rng.normal(34, 11), 18, 70)),
        "customer_segment": str(rng.choice(segments, p=[.6, .2, .2])),
        "region": reg,
        "city": str(rng.choice(regions[reg])),
        "category": cat,
        "product": str(rng.choice(prods)),
        "quantity": qty,
        "unit_price": price,
        "discount_pct": disc,
        "payment_method": str(rng.choice(payments, p=[.4, .2, .15, .15, .1])),
        "delivery_days": int(np.clip(rng.normal(4, 1.5), 1, 10)),
        "rating": int(rng.choice([1, 2, 3, 4, 5], p=[.05, .08, .17, .38, .32])),
    })
df = pd.DataFrame(rows)
df["total_amount"] = (df.quantity * df.unit_price * (1 - df.discount_pct / 100)).round(2)


def idx(frac):
    return rng.choice(df.index, int(N * frac), replace=False)


# 1. mixed date formats (stored as text) + invalid dates
fmts = rng.choice(["%Y-%m-%d", "%d/%m/%Y", "%d-%b-%Y", "%m-%d-%Y"], N, p=[.5, .25, .15, .1])
df["order_date"] = [d.strftime(f) for d, f in zip(df["order_date"], fmts)]
bad = idx(0.01)
df.loc[bad, "order_date"] = rng.choice(["N/A", "unknown", "32/13/2025"], len(bad))

# 2. inconsistent text (case, whitespace, spelling variants, synonyms)
i = idx(.08); df.loc[i, "region"] = df.loc[i, "region"].str.upper()
for col in ["category", "payment_method", "customer_segment", "city"]:
    i = idx(.07); df.loc[i, col] = df.loc[i, col].str.lower()
    i = idx(.05); df.loc[i, col] = " " + df.loc[i, col] + "  "
i = idx(.03); df.loc[i, "payment_method"] = "Gpay/PhonePe"
i = idx(.02); df.loc[i, "category"] = df.loc[i, "category"].replace({"Electronics": "Electronic", "Clothing": "Clothes"})
i = idx(.02); df.loc[i, "city"] = df.loc[i, "city"].replace({"Bengaluru": "Bangalore", "Kolkata": "Calcutta"})

# 3. numbers stored as text
df["unit_price"] = df["unit_price"].astype(object)
i = idx(.05); df.loc[i, "unit_price"] = "Rs. " + df.loc[i, "unit_price"].astype(str)
i = idx(.03); df.loc[i, "unit_price"] = "₹" + df.loc[i, "unit_price"].astype(str)
df["discount_pct"] = df["discount_pct"].astype(object)
i = idx(.05); df.loc[i, "discount_pct"] = df.loc[i, "discount_pct"].astype(str) + "%"

# 4. invalid values
i = idx(.01); df.loc[i, "quantity"] = -df.loc[i, "quantity"]
i = idx(.01); df.loc[i, "customer_age"] = rng.choice([-5, 0, 150, 999], len(i))
i = idx(.01); df.loc[i, "rating"] = rng.choice([0, 6, 10], len(i))
i = idx(.01); df.loc[i, "delivery_days"] = rng.choice([-2, 45, 90], len(i))

# 5. outliers in total amount (data-entry errors)
i = idx(.01); df.loc[i, "total_amount"] = df.loc[i, "total_amount"] * 20

# 6. missing values
for col, frac in {"customer_age": .08, "rating": .10, "delivery_days": .06, "payment_method": .04,
                  "customer_segment": .05, "city": .03, "unit_price": .02, "discount_pct": .06,
                  "total_amount": .02, "region": .02, "order_date": .01}.items():
    df.loc[idx(frac), col] = np.nan

# 7. duplicates
df = pd.concat([df, df.sample(int(N * .04), random_state=1)], ignore_index=True)
df = df.sample(frac=1, random_state=7).reset_index(drop=True)

df.to_csv("data/raw/raw_sales_data.csv", index=False)
print("Raw data written:", df.shape)
