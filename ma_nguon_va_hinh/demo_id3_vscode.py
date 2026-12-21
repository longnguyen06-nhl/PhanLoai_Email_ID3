import math
from collections import Counter


def entropy(labels):
    n = len(labels)
    if n == 0:
        return 0.0
    return -sum((c / n) * math.log2(c / n) for c in Counter(labels).values())


def information_gain(rows, labels, attr):
    n = len(labels)
    if n == 0:
        return 0.0
    groups = {}
    for row, y in zip(rows, labels):
        groups.setdefault(row[attr], []).append(y)
    remainder = sum(len(ys) / n * entropy(ys) for ys in groups.values())
    return entropy(labels) - remainder


def majority(labels):
    counts = Counter(labels)
    most_common_pair = counts.most_common(1)[0]
    return most_common_pair[0]


class Node:
    def __init__(self, label=None, attr=None, default=None, samples=0, counts=None, gain=0.0):
        self.label = label
        self.attr = attr
        self.default = default
        self.samples = samples
        self.counts = counts or {}
        self.gain = gain
        self.children = {}


def build_id3(rows, labels, attrs, max_depth=None, depth=0):
    counts = dict(Counter(labels))
    n = len(labels)

    if len(counts) == 1:
        return Node(label=labels[0], samples=n, counts=counts)

    if len(attrs) == 0:
        return Node(label=majority(labels), samples=n, counts=counts)
    if max_depth is not None and depth >= max_depth:
        return Node(label=majority(labels), samples=n, counts=counts)

    best_attr = None
    best_gain = -1.0
    for attr in attrs:
        g = information_gain(rows, labels, attr)
        if g > best_gain:
            best_gain = g
            best_attr = attr

    if best_gain <= 0:
        return Node(label=majority(labels), samples=n, counts=counts)

    node = Node(
        attr=best_attr,
        default=majority(labels),
        samples=n,
        counts=counts,
        gain=best_gain,
    )

    rest_attrs = []
    for attr in attrs:
        if attr != best_attr:
            rest_attrs.append(attr)

    unique_values = set()
    for row in rows:
        unique_values.add(row[best_attr])
    sorted_values = sorted(unique_values, key=str)

    for v in sorted_values:
        sub_rows = []
        sub_labels = []
        for i in range(n):
            if rows[i][best_attr] == v:
                sub_rows.append(rows[i])
                sub_labels.append(labels[i])

        node.children[v] = build_id3(
            sub_rows,
            sub_labels,
            rest_attrs,
            max_depth,
            depth + 1,
        )

    return node


def predict(node, row):
    while node.label is None:
        val = row.get(node.attr)
        if val not in node.children:
            return node.default
        node = node.children[val]
    return node.label


if __name__ == "__main__":
    import os
    import sys
    import pandas as pd

    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    if hasattr(sys.stdin, "reconfigure"):
        sys.stdin.reconfigure(encoding="utf-8", errors="replace")

    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from run_spambase import (
        load_text_emails_and_convert,
        stratified_split,
        fit_discretizer,
        transform,
        extract_vi_email_features,
        metrics,
        VI_TEXT_SHORT_MAP,
    )

    def ten_cot(col):
        return VI_TEXT_SHORT_MAP.get(col, col)

    def ten_gt(val):
        return {"co": "Co", "khong": "Khong", "0": "Thap", "1": "Trung binh", "2": "Cao"}.get(str(val), str(val))

    raw_df, num_df = load_text_emails_and_convert()
    train, test = stratified_split(num_df, test_size=0.2, seed=42)
    rules = fit_discretizer(train)
    Xtr = transform(train, rules).to_dict("records")
    Xte = transform(test, rules).to_dict("records")
    ytr, yte = train["is_spam"].tolist(), test["is_spam"].tolist()

    tree = build_id3(Xtr, ytr, list(rules.keys()), max_depth=12)
    m = metrics(yte, [predict(tree, r) for r in Xte])

    print(f"Du lieu : {len(num_df)} email tieng Viet | Train={len(train)} (80%) | Test={len(test)} (20%)")
    print(f"Nut goc : {ten_cot(tree.attr)} (Gain = {tree.gain:.4f})")
    print(f"Ket qua : Acc={m['Accuracy']*100:.2f}% | P={m['Precision']*100:.2f}% | R={m['Recall']*100:.2f}% | F1={m['F1']*100:.2f}%")
    print(f"Ma tran : TP={m['TP']} | FN={m['FN']} | FP={m['FP']} | TN={m['TN']}")

    print("\n--- NHAP EMAIL DE TEST (Bam Enter de trong Tieu de neu muon thoat) ---")
    while True:
        td = input("\nTieu de : ").strip()
        if not td:
            break
        nd = input("Noi dung: ").strip()

        feats = extract_vi_email_features(td, nd)
        row = transform(pd.DataFrame([feats]), rules).to_dict("records")[0]

        print("  1) Dac trung tach duoc:")
        co_mat = [(k, v) for k, v in feats.items() if v > 0]
        if co_mat:
            for k, v in co_mat:
                print(f"     - {ten_cot(k)}: {v}  ->  {ten_gt(row[k])}")
        else:
            print("     (khong phat hien tu khoa nao)")

        cur, buoc = tree, []
        while cur.label is None:
            val = row.get(cur.attr)
            buoc.append(f"{ten_cot(cur.attr)} = {ten_gt(val)}")
            if val not in cur.children:
                break
            cur = cur.children[val]
        kq = predict(tree, row)
        print("  2) Duong di cay ID3:", "  ->  ".join(buoc))
        print("  3) Ket qua ID3     :", "EMAIL RAC (Spam)" if kq == 1 else "EMAIL HOP LE (Ham)")
