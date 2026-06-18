import math
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt


OUT = Path("square_sum_results_v2")
OUT.mkdir(exist_ok=True)


def factorize(n):
    f = {}
    x = n
    p = 2
    while p * p <= x:
        while x % p == 0:
            f[p] = f.get(p, 0) + 1
            x //= p
        p += 1 if p == 2 else 2
    if x > 1:
        f[x] = f.get(x, 0) + 1
    return f


def two_square(n):
    return all(not (p % 4 == 3 and e % 2 == 1) for p, e in factorize(n).items())


def three_square(n):
    x = n
    while x % 4 == 0:
        x //= 4
    return x % 8 != 7


def find_rep(n, k):
    r = math.isqrt(n)
    if k == 2:
        sq = {i * i: i for i in range(r + 1)}
        for a in range(r + 1):
            b2 = n - a * a
            if b2 in sq:
                return (a, sq[b2])
        return None

    if k == 3:
        sq = {i * i: i for i in range(r + 1)}
        for a in range(r + 1):
            for b in range(a, r + 1):
                c2 = n - a * a - b * b
                if c2 < 0:
                    break
                if c2 in sq:
                    return (a, b, sq[c2])
        return None

    pair = {}
    for a in range(r + 1):
        for b in range(a, r + 1):
            s = a * a + b * b
            if s <= n and s not in pair:
                pair[s] = (a, b)
    for s, ab in pair.items():
        if n - s in pair:
            return ab + pair[n - s]
    return None


def r2(n):
    r = math.isqrt(n)
    cnt = 0
    for a in range(-r, r + 1):
        b2 = n - a * a
        if b2 < 0:
            continue
        b = math.isqrt(b2)
        if b * b == b2:
            cnt += 1 if b == 0 else 2
    return cnt


def repstr(rep):
    if rep is None:
        return "-"
    return " + ".join(f"{x}^2" for x in rep)


def make_data(N=1000):
    rows = []
    for n in range(1, N + 1):
        t2 = two_square(n)
        t3 = three_square(n)
        rows.append({
            "n": n,
            "two_square": t2,
            "three_square": t3,
            "four_square": True,
            "two_rep": repstr(find_rep(n, 2)) if t2 else "-",
            "three_rep": repstr(find_rep(n, 3)) if t3 else "-",
            "four_rep": repstr(find_rep(n, 4)),
            "r2": r2(n),
        })
    return pd.DataFrame(rows)


def make_ratio_data(N=1000000):
    rows = []
    for n in range(1, N + 1):
        rows.append({
            "n": n,
            "two_square": two_square(n),
            "three_square": three_square(n),
            "four_square": True,
        })
    return pd.DataFrame(rows)


def save_tables(df):
    df.to_csv(OUT / "square_sum_data.csv", index=False, encoding="utf-8-sig")

    summary = pd.DataFrame([
        ["two squares", int(df.two_square.sum()), df.two_square.mean()],
        ["three squares", int(df.three_square.sum()), df.three_square.mean()],
        ["four squares", int(df.four_square.sum()), df.four_square.mean()],
    ], columns=["type", "count", "ratio"])
    summary.to_csv(OUT / "summary.csv", index=False, encoding="utf-8-sig")

    examples = df[df.n.isin([5, 13, 21, 45, 50, 87, 112, 180, 325])]
    examples.to_csv(OUT / "examples.csv", index=False, encoding="utf-8-sig")

    bad3 = df[~df.three_square].head(30)[["n"]]
    bad3.to_csv(OUT / "three_square_impossible_first30.csv", index=False, encoding="utf-8-sig")

    return summary, examples, bad3


def plot_cumulative_ratio(df):
    x = df.n
    y2 = df.two_square.cumsum() / x
    y3 = df.three_square.cumsum() / x
    y4 = df.four_square.cumsum() / x

    plt.figure(figsize=(7.2, 4.4))
    plt.plot(x, y2, label="two squares")
    plt.plot(x, y3, label="three squares")
    plt.plot(x, y4, label="four squares")
    plt.xlabel("N")
    plt.ylabel("proportion among 1 <= n <= N")
    plt.title("Cumulative proportion of representable integers")
    plt.xscale("log")
    plt.xlim(1, 1000000)
    plt.ylim(0, 1.05)
    plt.grid(True, linewidth=0.5, alpha=0.35)
    plt.legend(frameon=False)
    plt.tight_layout()
    plt.savefig(OUT / "fig1_cumulative_ratio.png", dpi=300)
    plt.close()


def plot_two_square_grid(df, width=50):
    vals = df.two_square.astype(int).to_numpy()
    height = math.ceil(len(vals) / width)
    padded = list(vals) + [0] * (height * width - len(vals))
    grid = [padded[i * width:(i + 1) * width] for i in range(height)]

    plt.figure(figsize=(9.0, 4.4))
    plt.imshow(grid, aspect="auto", interpolation="nearest")
    plt.xlabel("n mod 50")
    plt.ylabel("block of 50 integers")
    plt.title("Integers expressible as a^2 + b^2, 1 <= n <= 1000")
    plt.xticks([0, 9, 19, 29, 39, 49], [1, 10, 20, 30, 40, 50])
    yticks = [0, 4, 9, 14, 19]
    plt.yticks(yticks, [f"{50*y+1}-{50*y+50}" for y in yticks])
    plt.tight_layout()
    plt.savefig(OUT / "fig2_two_square_grid.png", dpi=300)
    plt.close()


def plot_three_square_obstruction_grid(df, width=50):
    vals = (~df.three_square).astype(int).to_numpy()
    height = math.ceil(len(vals) / width)
    padded = list(vals) + [0] * (height * width - len(vals))
    grid = [padded[i * width:(i + 1) * width] for i in range(height)]

    plt.figure(figsize=(9.0, 4.4))
    plt.imshow(grid, aspect="auto", interpolation="nearest")
    plt.xlabel("n mod 50")
    plt.ylabel("block of 50 integers")
    plt.title("Obstructions to three-square representation: n = 4^a(8b+7)")
    plt.xticks([0, 9, 19, 29, 39, 49], [1, 10, 20, 30, 40, 50])
    yticks = [0, 4, 9, 14, 19]
    plt.yticks(yticks, [f"{50*y+1}-{50*y+50}" for y in yticks])
    plt.tight_layout()
    plt.savefig(OUT / "fig3_three_square_obstruction_grid.png", dpi=300)
    plt.close()


def plot_r2(df, M=200):
    d = df[df.n <= M]
    nz = d[d.r2 > 0]

    plt.figure(figsize=(8.0, 4.2))
    plt.vlines(nz.n, 0, nz.r2, linewidth=1.0)
    plt.scatter(nz.n, nz.r2, s=14)
    plt.xlabel("n")
    plt.ylabel("r_2(n)")
    plt.title("Number of ordered signed representations r_2(n)")
    plt.grid(True, linewidth=0.5, alpha=0.35)
    plt.xlim(1, M)
    plt.ylim(0, max(nz.r2) + 4)
    plt.tight_layout()
    plt.savefig(OUT / "fig4_r2_lollipop.png", dpi=300)
    plt.close()


def main():
    df = make_data(1000)
    ratio_df = make_ratio_data(1000000)
    summary, examples, bad3 = save_tables(df)

    plot_cumulative_ratio(ratio_df)
    plot_two_square_grid(df)
    plot_three_square_obstruction_grid(df)
    plot_r2(df)

    print(summary.to_string(index=False))
    print()
    print(examples[["n", "two_rep", "three_rep", "four_rep", "r2"]].to_string(index=False))
    print()
    print("first 30 obstructions to three-square representation:")
    print(bad3.n.tolist())


if __name__ == "__main__":
    main()