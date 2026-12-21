import os
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from run_spambase import (
    load,
    stratified_split,
    fit_discretizer,
    transform,
    metrics,
    GaussianNaiveBayes,
)
from id3 import build_id3, predict, tree_size, tree_depth


def main(path=None):
    df = load(path)
    train, test = stratified_split(df, test_size=0.2, seed=42)
    rules = fit_discretizer(train)
    Xtr = transform(train, rules).to_dict("records")
    Xte = transform(test, rules).to_dict("records")
    ytr, yte = train["is_spam"].tolist(), test["is_spam"].tolist()

    print(f"Train={len(ytr)}  Test={len(yte)}  Spam(train)={sum(ytr)}  Spam(test)={sum(yte)}")
    base = metrics(yte, [0] * len(yte))
    print("KB0 (luon doan Not Spam):", base)

    depths = [3, 5, 8, 12, None]
    rows = []
    print("\nBang 4.1: max_depth | so nut | do sau | Acc(train) | Acc(test) | Precision | Recall | F1")
    for d in depths:
        tree = build_id3(Xtr, ytr, list(rules.keys()), max_depth=d)
        tr = metrics(ytr, [predict(tree, r) for r in Xtr])
        te = metrics(yte, [predict(tree, r) for r in Xte])
        sz, dp = tree_size(tree), tree_depth(tree)
        rows.append((d, sz, dp, tr, te, tree))
        print(
            f"{str(d):>5} | {sz:>5} | {dp:>3} | {tr['Accuracy']:.4f} | "
            f"{te['Accuracy']:.4f} | {te['Precision']:.4f} | {te['Recall']:.4f} | {te['F1']:.4f}"
        )

    best = max(rows, key=lambda r: r[4]["F1"])
    m = best[4]
    print(
        f"\nBang 4.2 (cau hinh tot nhat theo F1: max_depth={best[0]}): "
        f"TP={m['TP']} FN={m['FN']} FP={m['FP']} TN={m['TN']}"
    )

    gnb = GaussianNaiveBayes().fit(train.iloc[:, :-1].values, ytr)
    nb_m = metrics(yte, gnb.predict(test.iloc[:, :-1].values))
    print(
        "\nBang 4.3:"
        f"\n  KB0 (Not Spam)       : Acc={base['Accuracy']:.4f} P=N/A    R={base['Recall']:.4f} F1={base['F1']:.4f}"
        f"\n  ID3 (max_depth=12)   : Acc={m['Accuracy']:.4f} P={m['Precision']:.4f} R={m['Recall']:.4f} F1={m['F1']:.4f}"
        f"\n  ID3 (max_depth=None) : Acc={rows[-1][4]['Accuracy']:.4f} P={rows[-1][4]['Precision']:.4f} "
        f"R={rows[-1][4]['Recall']:.4f} F1={rows[-1][4]['F1']:.4f}"
        f"\n  Naive Bayes (tu viet): Acc={nb_m['Accuracy']:.4f} P={nb_m['Precision']:.4f} "
        f"R={nb_m['Recall']:.4f} F1={nb_m['F1']:.4f} (FP={nb_m['FP']})"
    )

    out_dir = os.path.join(os.path.dirname(__file__), "hinh")
    os.makedirs(out_dir, exist_ok=True)

    labels = [f"None\n(độ sâu {r[2]})" if r[0] is None else str(r[0]) for r in rows]
    tr_accs = [r[3]["Accuracy"] for r in rows]
    te_accs = [r[4]["Accuracy"] for r in rows]

    fig, ax = plt.subplots(figsize=(6.8, 4.1), dpi=220)
    x = np.arange(len(labels))
    ax.plot(x, tr_accs, "o-", color="#2563eb", linewidth=2.2, markersize=7, label="Huấn luyện (Train)")
    ax.plot(x, te_accs, "s-", color="#ea580c", linewidth=2.2, markersize=7, label="Kiểm tra (Test)")
    for i, (tr_v, te_v) in enumerate(zip(tr_accs, te_accs)):
        ax.annotate(f"{tr_v*100:.2f}%", (x[i], tr_v), textcoords="offset points", xytext=(0, 8),
                    ha="center", fontsize=8.5, color="#1d4ed8", fontweight="bold")
        ax.annotate(f"{te_v*100:.2f}%", (x[i], te_v), textcoords="offset points", xytext=(0, -14),
                    ha="center", fontsize=8.5, color="#c2410c", fontweight="bold")
    ax.set_xticks(x, labels)
    ax.set_xlim(-0.35, len(labels) - 0.65)
    ax.set_ylim(0.835, 1.02)
    ax.set_xlabel("Giới hạn độ sâu (max_depth)", fontsize=10.5)
    ax.set_ylabel("Accuracy", fontsize=10.5)
    ax.set_title("So sánh Accuracy tập Huấn luyện và Kiểm tra theo max_depth", fontsize=11.5, fontweight="bold", pad=10)
    ax.grid(alpha=0.3, linestyle="--")
    ax.legend(loc="lower right", frameon=True)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "h4_3.png"), bbox_inches="tight", pad_inches=0.15)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(5.3, 4.3), dpi=220)
    cm = np.array([[m["TP"], m["FN"]], [m["FP"], m["TN"]]])
    tags = [["TP (Spam đúng)", "FN (Bỏ sót Spam)"], ["FP (Chặn nhầm Ham)", "TN (Ham đúng)"]]
    ax.imshow(cm, cmap="Blues", vmin=0, vmax=cm.max() * 1.08)
    for i in range(2):
        for j in range(2):
            color = "white" if cm[i, j] > cm.max() * 0.55 else "#1e293b"
            ax.text(j, i - 0.08, f"{cm[i, j]}", ha="center", va="center",
                    fontsize=18, fontweight="bold", color=color)
            ax.text(j, i + 0.22, tags[i][j], ha="center", va="center",
                    fontsize=8.5, color=color, alpha=0.92)
    ax.set_xticks([0, 1], ["Spam", "Not Spam"], fontsize=10.5)
    ax.set_yticks([0, 1], ["Spam", "Not Spam"], fontsize=10.5)
    ax.set_xlabel("Nhãn dự đoán", fontsize=11, fontweight="bold")
    ax.set_ylabel("Nhãn thực tế", fontsize=11, fontweight="bold")
    ax.set_title(f"Ma trận nhầm lẫn trên tập kiểm tra (max_depth = {best[0]})", fontsize=10.5, fontweight="bold", pad=12)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "h4_4.png"), bbox_inches="tight", pad_inches=0.18)
    plt.close(fig)

    print(f"\nDa luu Hinh 4.3 va Hinh 4.4 tai: {out_dir}")


if __name__ == "__main__":
    main(*sys.argv[1:])
