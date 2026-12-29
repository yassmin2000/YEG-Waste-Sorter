import csv
from collections import Counter

CARTS = {"garbage", "food scraps", "recycling", "eco station"}
rows = list(csv.DictReader(open("data/rules.csv", encoding="utf-8")))
problems = []
for n, r in enumerate(rows, start=2):
    if r["cart"] not in CARTS:
        problems.append(f"line {n}: unknown cart '{r['cart']}'")
    if not r["source_url"].startswith("https://"):
        problems.append(f"line {n}: missing link")
for item, count in Counter(r["item"].strip().lower() for r in rows).items():
    if count > 1:
        problems.append(f"'{item}' appears {count} times")
print(len(rows), "rules |", Counter(r["cart"] for r in rows))
print("\n".join(problems) or "No problems found")