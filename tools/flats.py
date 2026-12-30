"""Writes examples/demo/flats.csv: 600 invented flats with the usual faults of real files. Development only."""
import csv, math, random
r = random.Random(11)
rows = []
for i in range(600):
    town = r.choices(["Mahmutlar", "Oba", "Kestel", "Avsallar"], [4, 3, 2, 2])[0]
    area = max(35, r.gauss(95, 32)); age = r.expovariate(1 / 9); sea = r.lognormvariate(6.3, .8)
    view = r.random() < 1 / (1 + sea / 400)
    fair = area * {"Mahmutlar": 1500, "Oba": 1900, "Kestel": 1750, "Avsallar": 1250}[town] * (1.18 if view else 1) * math.exp(-.012 * age - sea / 9000)
    ask = fair * r.lognormvariate(.05, .16)
    day = f"2025-{r.randint(1,12):02}-{r.randint(1,28):02}"
    z = 1.0 - 9 * (ask / fair - 1.05) + (.8 if view else -.2) - .03 * age + r.gauss(0, .7)
    sold = "yes" if r.random() < 1 / (1 + math.exp(-z)) else "no"
    if r.random() < .05: town = f" {town}  "
    rows.append([town, f"{area:.0f}", "" if r.random() < .08 else f"{age:.0f}", f"{sea:.0f}", "" if r.random() < .03 else str(view).lower(), f"{ask:.0f}", day, sold])
rows += [list(r.choice(rows)) for _ in range(7)]
with open("examples/demo/flats.csv", "w", newline="") as f:
    w = csv.writer(f, lineterminator="\n")
    w.writerow(["town", "area", "age", "sea_m", "sea_view", "price", "listed", "sold_in_90_days"])
    w.writerows(rows)
