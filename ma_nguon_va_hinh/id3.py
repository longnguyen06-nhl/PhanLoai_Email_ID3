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


def predict_with_path(node, row):
    path = []
    cur = node
    while cur.label is None:
        val = row.get(cur.attr)
        child = cur.children.get(val)
        siblings = []
        for k, ch in cur.children.items():
            if str(k) == str(val):
                continue
            siblings.append({
                "value": str(k),
                "is_leaf": ch.label is not None,
                "label": int(ch.label) if ch.label is not None and isinstance(ch.label, (int, bool)) else ch.label,
                "attr": ch.attr,
                "samples": int(ch.samples),
                "subtree_nodes": tree_size(ch),
            })
        step = {
            "attr": cur.attr,
            "value": str(val),
            "gain": round(cur.gain, 4),
            "samples": cur.samples,
            "counts": {str(k): int(v) for k, v in cur.counts.items()},
            "fallback": child is None,
            "siblings": siblings,
        }
        path.append(step)
        if child is None:
            return cur.default, path, {
                "samples": cur.samples,
                "counts": {str(k): int(v) for k, v in cur.counts.items()},
                "fallback": True,
            }
        cur = child
    return cur.label, path, {
        "samples": cur.samples,
        "counts": {str(k): int(v) for k, v in cur.counts.items()},
        "fallback": False,
    }


def tree_size(node):
    if node.label is not None:
        return 1
    total = 1
    for child in node.children.values():
        total += tree_size(child)
    return total


def tree_depth(node):
    if node.label is not None:
        return 0
    max_child_depth = 0
    for child in node.children.values():
        d = tree_depth(child)
        if d > max_child_depth:
            max_child_depth = d
    return 1 + max_child_depth


def tree_leaves(node):
    if node.label is not None:
        return 1
    total = 0
    for child in node.children.values():
        total += tree_leaves(child)
    return total


def print_tree(node, indent="", max_levels=None, level=0):
    lines = []
    if node.label is not None:
        lbl = "Spam" if node.label == 1 else ("Not Spam" if node.label == 0 else str(node.label))
        lines.append(f"{indent}-> {lbl} (n={node.samples})")
        return "\n".join(lines)
    if max_levels is not None and level >= max_levels:
        lbl = "Spam" if node.default == 1 else ("Not Spam" if node.default == 0 else str(node.default))
        lines.append(f"{indent}[{node.attr} ...] -> (da so: {lbl}, n={node.samples})")
        return "\n".join(lines)
    for val, child in node.children.items():
        lines.append(f"{indent}[{node.attr} = {val}] (IG={node.gain:.4f}, n={child.samples})")
        lines.append(print_tree(child, indent + "    ", max_levels=max_levels, level=level + 1))
    return "\n".join(lines)


def tree_to_dict(node, max_levels=4, level=0):
    counts = {str(k): int(v) for k, v in node.counts.items()}
    if node.label is not None:
        return {
            "type": "leaf",
            "label": int(node.label) if isinstance(node.label, (int, bool)) else node.label,
            "samples": int(node.samples),
            "counts": counts,
        }
    if max_levels is not None and level >= max_levels:
        return {
            "type": "truncated",
            "attr": node.attr,
            "default": int(node.default) if isinstance(node.default, (int, bool)) else node.default,
            "samples": int(node.samples),
            "counts": counts,
            "gain": round(float(node.gain), 4),
            "subtree_nodes": tree_size(node),
        }
    return {
        "type": "node",
        "attr": node.attr,
        "default": int(node.default) if isinstance(node.default, (int, bool)) else node.default,
        "samples": int(node.samples),
        "counts": counts,
        "gain": round(float(node.gain), 4),
        "children": {
            str(val): tree_to_dict(child, max_levels=max_levels, level=level + 1)
            for val, child in node.children.items()
        },
    }


def top_root_gains(rows, labels, attrs, top_k=10):
    gains = [(a, information_gain(rows, labels, a)) for a in attrs]
    gains.sort(key=lambda x: x[1], reverse=True)
    return [{"attr": a, "gain": round(g, 4)} for a, g in gains[:top_k]]


def detailed_gain_table(rows, labels, attrs, top_k=12):
    n = len(labels)
    h_s = entropy(labels)
    pos_total = sum(1 for y in labels if y == 1)
    neg_total = n - pos_total

    results = []
    for a in attrs:
        groups = {}
        for r, y in zip(rows, labels):
            groups.setdefault(r[a], []).append(y)
        branches = []
        info_sa = 0.0
        for v in sorted(groups.keys(), key=str):
            ys = groups[v]
            nv = len(ys)
            pv = sum(1 for y in ys if y == 1)
            qv = nv - pv
            ev = entropy(ys)
            info_sa += (nv / n) * ev if n else 0.0
            branches.append({
                "value": str(v),
                "count": nv,
                "pos": pv,
                "neg": qv,
                "entropy": round(ev, 4),
            })
        gain_sa = h_s - info_sa
        results.append({
            "attr": a,
            "branches": branches,
            "info": round(info_sa, 4),
            "gain": round(gain_sa, 4),
        })

    results.sort(key=lambda x: x["gain"], reverse=True)
    return {
        "total": n,
        "pos": pos_total,
        "neg": neg_total,
        "entropy_s": round(h_s, 4),
        "rows": results[:top_k] if top_k else results,
        "total_attrs": len(attrs),
    }


def extract_rules(node):
    rules = []

    def dfs(cur, conds):
        if cur.label is not None:
            c1 = int(cur.counts.get(1, 0))
            c0 = int(cur.counts.get(0, 0))
            rules.append({
                "conditions": list(conds),
                "label": int(cur.label) if isinstance(cur.label, (int, bool)) else cur.label,
                "samples": int(cur.samples),
                "pos": c1,
                "neg": c0,
            })
            return
        for val, child in cur.children.items():
            dfs(child, conds + [(cur.attr, str(val))])

    dfs(node, [])
    rules.sort(key=lambda r: r["samples"], reverse=True)
    for idx, r in enumerate(rules, start=1):
        r["rule_id"] = idx
    return rules
