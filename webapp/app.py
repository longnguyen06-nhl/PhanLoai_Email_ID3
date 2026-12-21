import base64
import csv
import io
import os
import sys
import threading
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "ma_nguon_va_hinh"))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from flask import Flask, Response, jsonify, render_template, request
from werkzeug.utils import secure_filename

from id3 import (
    build_id3,
    detailed_gain_table,
    entropy,
    extract_rules,
    predict,
    predict_with_path,
    top_root_gains,
    tree_depth,
    tree_leaves,
    tree_size,
)
from run_spambase import (
    GaussianNaiveBayes,
    VI_TEXT_COLS,
    classification_report_dict,
    default_data_path,
    default_vi_email_path,
    extract_email_features,
    extract_vi_email_features,
    fit_discretizer,
    is_text_email_csv,
    load,
    load_text_emails_and_convert,
    metrics,
    stratified_split,
    transform,
    vi_col_name,
    vi_col_short,
    vi_feature_specs_dict,
    vi_val_name,
)

app = Flask(__name__)
app.config["UPLOAD_FOLDER"] = os.path.join(os.path.dirname(__file__), "uploads")
app.config["TEMPLATES_AUTO_RELOAD"] = True
app.config["SEND_FILE_MAX_AGE_DEFAULT"] = 0
os.makedirs(app.config["UPLOAD_FOLDER"], exist_ok=True)


@app.after_request
def _no_cache(response):
    response.headers["Cache-Control"] = "no-store, no-cache, must-revalidate, max-age=0"
    response.headers["Pragma"] = "no-cache"
    response.headers["Expires"] = "0"
    return response


_lock = threading.Lock()
_state = {
    "dataset_mode": None,
    "dataset_name": None,
    "dataset_path": None,
    "raw_text_df": None,
    "df": None,
    "disc_df": None,
    "train_df": None,
    "test_df": None,
    "test_size": 0.2,
    "seed": 42,
    "rules": None,
    "Xtr": None,
    "ytr": None,
    "Xte": None,
    "yte": None,
    "tree": None,
    "model_info": None,
    "rules_list": None,
    "last_test_results": None,
}

PREVIEW_COLS_SPAMBASE = [
    "word_freq_make",
    "word_freq_free",
    "word_freq_remove",
    "word_freq_money",
    "word_freq_hp",
    "char_freq_!",
    "char_freq_$",
    "capital_run_length_average",
    "capital_run_length_total",
    "is_spam",
]

PREVIEW_COLS_VI = [
    "vi_url_la",
    "vi_sender_la",
    "vi_kw_mien_phi",
    "vi_kw_trung_thuong",
    "vi_kw_vay_von",
    "vi_kw_bam_ngay",
    "vi_kw_dinh_kem",
    "vi_kw_bai_tap_lon",
    "vi_char_cham_than",
    "vi_cap_longest",
    "is_spam",
]


def tree_to_vi_dict(node, max_levels=2, level=0, path_prefix=None):
    path_prefix = path_prefix or []
    c0 = int(node.counts.get(0, 0))
    c1 = int(node.counts.get(1, 0))
    if node.label is not None:
        return {
            "type": "leaf",
            "label": int(node.label),
            "label_vi": "EMAIL RÁC" if int(node.label) == 1 else "EMAIL HỢP LỆ",
            "samples": int(node.samples),
            "spam": c1,
            "ham": c0,
            "path": path_prefix,
        }
    if max_levels is not None and level >= max_levels:
        return {
            "type": "truncated",
            "attr": node.attr,
            "attr_vi": vi_col_name(node.attr),
            "attr_short": vi_col_short(node.attr),
            "default": int(node.default),
            "default_vi": "Email rác" if int(node.default) == 1 else "Hợp lệ",
            "samples": int(node.samples),
            "spam": c1,
            "ham": c0,
            "gain": round(float(node.gain), 4),
            "subtree_nodes": tree_size(node),
            "path": path_prefix,
        }
    return {
        "type": "node",
        "attr": node.attr,
        "attr_vi": vi_col_name(node.attr),
        "attr_short": vi_col_short(node.attr),
        "default": int(node.default),
        "samples": int(node.samples),
        "spam": c1,
        "ham": c0,
        "gain": round(float(node.gain), 4),
        "path": path_prefix,
        "children": [
            {
                "edge": str(val),
                "edge_vi": vi_val_name(val),
                "node": tree_to_vi_dict(
                    child,
                    max_levels=max_levels,
                    level=level + 1,
                    path_prefix=path_prefix + [str(val)],
                ),
            }
            for val, child in node.children.items()
        ],
    }


def print_tree_vi(node, indent="", max_levels=3, level=0):
    lines = []
    if node.label is not None:
        lbl = "Email rác" if int(node.label) == 1 else "Email hợp lệ"
        c1 = int(node.counts.get(1, 0))
        c0 = int(node.counts.get(0, 0))
        return f"{indent}➜ Kết luận: {lbl} ({node.samples} mẫu: {c1} rác / {c0} hợp lệ)"
    if max_levels is not None and level >= max_levels:
        lbl = "Email rác" if int(node.default) == 1 else "Email hợp lệ"
        return f"{indent}▸ [{vi_col_name(node.attr)} ...] (còn {tree_size(node)} nút con, đa số: {lbl})"
    for val, child in node.children.items():
        lines.append(
            f"{indent}├─ Nếu {vi_col_name(node.attr)} = {vi_val_name(val)} "
            f"(Độ lợi = {node.gain:.4f}, {child.samples} mẫu)"
        )
        lines.append(print_tree_vi(child, indent + "│   ", max_levels=max_levels, level=level + 1))
    return "\n".join(lines)


def localize_gain_table(gt):
    out_rows = []
    for idx, r in enumerate(gt["rows"], start=1):
        branches_vi = []
        for b in r["branches"]:
            branches_vi.append({
                "value": b["value"],
                "value_vi": vi_val_name(b["value"]),
                "count": b["count"],
                "pos": b["pos"],
                "neg": b["neg"],
                "entropy": b["entropy"],
            })
        out_rows.append({
            "rank": idx,
            "attr": r["attr"],
            "attr_vi": vi_col_name(r["attr"]),
            "attr_short": vi_col_short(r["attr"]),
            "branches": branches_vi,
            "info": r["info"],
            "gain": r["gain"],
        })
    return {
        "total": gt["total"],
        "pos": gt["pos"],
        "neg": gt["neg"],
        "entropy_s": gt["entropy_s"],
        "total_attrs": gt["total_attrs"],
        "rows": out_rows,
    }


def localize_rules(raw_rules):
    out = []
    for r in raw_rules:
        conds_vi = [
            {"attr": a, "attr_vi": vi_col_name(a), "attr_short": vi_col_short(a), "value": v, "value_vi": vi_val_name(v)}
            for a, v in r["conditions"]
        ]
        lbl_vi = "Email rác" if r["label"] == 1 else "Email hợp lệ"
        cond_str = " VÀ ".join(f"{c['attr_short']} = {c['value_vi']}" for c in conds_vi)
        rule_text = f"NẾU {cond_str} THÌ Phân loại = {lbl_vi}" if cond_str else f"THÌ Phân loại = {lbl_vi}"
        out.append({
            "rule_id": r["rule_id"],
            "conditions": conds_vi,
            "cond_key": tuple((a, str(v)) for a, v in r["conditions"]),
            "label": r["label"],
            "label_vi": lbl_vi,
            "samples": r["samples"],
            "pos": r["pos"],
            "neg": r["neg"],
            "text": rule_text,
        })
    return out


def localize_path(path_steps):
    out = []
    for s in path_steps:
        sibs = []
        for sb in s.get("siblings", []):
            sibs.append({
                "edge_vi": vi_val_name(sb["value"]),
                "is_leaf": sb["is_leaf"],
                "label": sb["label"],
                "label_vi": ("Email rác" if sb["label"] == 1 else "Email hợp lệ") if sb["is_leaf"] else vi_col_short(sb["attr"]),
                "samples": sb["samples"],
                "subtree_nodes": sb["subtree_nodes"],
            })
        out.append({
            "attr": s["attr"],
            "attr_vi": vi_col_name(s["attr"]),
            "attr_short": vi_col_short(s["attr"]),
            "value": s["value"],
            "value_vi": vi_val_name(s["value"]),
            "gain": s["gain"],
            "samples": s["samples"],
            "counts": s["counts"],
            "fallback": s["fallback"],
            "siblings": sibs,
        })
    return out


def make_accuracy_chart_b64(rows):
    labels = [
        f"Không giới hạn\n(sâu {r['tree_depth']})" if r["max_depth"] == "None" else f"Sâu {r['max_depth']}"
        for r in rows
    ]
    tr_accs = [r["train_acc"] for r in rows]
    te_accs = [r["test_acc"] for r in rows]

    fig, ax = plt.subplots(figsize=(6.8, 4.0), dpi=150)
    x = np.arange(len(labels))
    ax.plot(x, tr_accs, "o-", color="#2563eb", linewidth=2.2, markersize=7, label="Tập Huấn luyện")
    ax.plot(x, te_accs, "s-", color="#ea580c", linewidth=2.2, markersize=7, label="Tập Kiểm thử")
    for i, (tr_v, te_v) in enumerate(zip(tr_accs, te_accs)):
        ax.annotate(
            f"{tr_v*100:.2f}%", (x[i], tr_v),
            textcoords="offset points", xytext=(0, 8),
            ha="center", fontsize=8.5, color="#1d4ed8", fontweight="bold",
        )
        ax.annotate(
            f"{te_v*100:.2f}%", (x[i], te_v),
            textcoords="offset points", xytext=(0, -14),
            ha="center", fontsize=8.5, color="#c2410c", fontweight="bold",
        )
    ax.set_xticks(x, labels)
    ax.set_xlim(-0.35, len(labels) - 0.65)
    min_y = max(0.5, min(te_accs) - 0.04)
    ax.set_ylim(min_y, 1.03)
    ax.set_xlabel("Giới hạn độ sâu của cây quyết định", fontsize=10.5)
    ax.set_ylabel("Độ chính xác", fontsize=10.5)
    ax.set_title("So sánh Độ chính xác Huấn luyện và Kiểm thử theo độ sâu cây", fontsize=11.2, fontweight="bold", pad=10)
    ax.grid(alpha=0.28, linestyle="--")
    ax.legend(loc="lower right", frameon=True)
    fig.tight_layout()
    buf = io.BytesIO()
    fig.savefig(buf, format="png", bbox_inches="tight", pad_inches=0.14)
    plt.close(fig)
    buf.seek(0)
    return base64.b64encode(buf.read()).decode()


def make_confusion_b64(tp, fn, fp, tn, title="Ma trận nhầm lẫn trên tập Kiểm thử"):
    cm = np.array([[tp, fn], [fp, tn]])
    tags = [
        ["Đúng Email rác", "Bỏ sót Email rác"],
        ["Chặn nhầm thư hợp lệ", "Đúng thư hợp lệ"],
    ]
    fig, ax = plt.subplots(figsize=(5.3, 4.2), dpi=150)
    vmax = max(int(cm.max()), 1) * 1.08
    ax.imshow(cm, cmap="Blues", vmin=0, vmax=vmax)
    for i in range(2):
        for j in range(2):
            color = "white" if cm[i, j] > cm.max() * 0.55 else "#1e293b"
            ax.text(j, i - 0.08, str(cm[i, j]), ha="center", va="center",
                    fontsize=18, fontweight="bold", color=color)
            ax.text(j, i + 0.22, tags[i][j], ha="center", va="center",
                    fontsize=8.5, color=color, alpha=0.92)
    ax.set_xticks([0, 1], ["Email rác", "Email hợp lệ"], fontsize=10.5)
    ax.set_yticks([0, 1], ["Email rác", "Email hợp lệ"], fontsize=10.5)
    ax.set_xlabel("Nhãn dự đoán", fontsize=10.5, fontweight="bold")
    ax.set_ylabel("Nhãn thực tế", fontsize=10.5, fontweight="bold")
    ax.set_title(title, fontsize=10.8, fontweight="bold", pad=10)
    fig.tight_layout()
    buf = io.BytesIO()
    fig.savefig(buf, format="png", bbox_inches="tight", pad_inches=0.16)
    plt.close(fig)
    buf.seek(0)
    return base64.b64encode(buf.read()).decode()


def _serialize_thresholds_vi(rules):
    items = []
    for k, (kind, p) in rules.items():
        if kind == "bins":
            vals = [round(float(v), 3) for v in p]
            items.append({
                "name_vi": vi_col_name(k),
                "q1": vals[0] if len(vals) > 0 else 0,
                "q2": vals[1] if len(vals) > 1 else vals[0],
            })
    return items


@app.route("/")
def index():
    vi_csv = default_vi_email_path()
    sp_csv = default_data_path()
    return render_template(
        "index.html",
        has_vi_default=os.path.exists(vi_csv),
        vi_default_name=os.path.basename(vi_csv),
        has_default=os.path.exists(sp_csv),
        default_name=os.path.basename(sp_csv),
    )


@app.route("/api/load_split", methods=["POST"])
def api_load_split():
    try:
        test_ratio = float(request.form.get("test_size", 0.2))
        if not (0.05 <= test_ratio <= 0.5):
            return jsonify({"error": "Tỷ lệ tập Kiểm thử phải nằm trong khoảng 5% – 50%."}), 400
        seed = int(request.form.get("seed", 42))

        preset = request.form.get("preset", "").strip().lower()
        use_default = request.form.get("use_default", "false").lower() == "true"

        if preset == "vi_text":
            data_path = default_vi_email_path()
            if not os.path.exists(data_path):
                return jsonify({"error": "Không tìm thấy tệp data/emails_tieng_viet.csv."}), 400
            dataset_name = os.path.basename(data_path)
        elif preset == "spambase":
            data_path = default_data_path()
            if not os.path.exists(data_path):
                return jsonify({"error": "Không tìm thấy tệp data/spambase.csv."}), 400
            dataset_name = os.path.basename(data_path)
        elif not use_default and "file" in request.files and request.files["file"].filename:
            f = request.files["file"]
            fname = secure_filename(f.filename)
            data_path = os.path.join(app.config["UPLOAD_FOLDER"], fname)
            f.save(data_path)
            dataset_name = f.filename
        else:
            if os.path.exists(default_vi_email_path()):
                data_path = default_vi_email_path()
            else:
                data_path = default_data_path()
            if not os.path.exists(data_path):
                return jsonify({"error": "Không tìm thấy tệp dữ liệu mặc định trong thư mục data/."}), 400
            dataset_name = os.path.basename(data_path)

        t0 = time.time()
        text_mode = is_text_email_csv(data_path)
        convert_elapsed = 0.0

        if text_mode:
            t_conv = time.time()
            raw_text_df, df = load_text_emails_and_convert(data_path)
            convert_elapsed = round(time.time() - t_conv, 3)
            dataset_mode = "vi_text"
        else:
            raw_text_df = None
            df = load(data_path)
            dataset_mode = "spambase"

        if "is_spam" not in df.columns:
            return jsonify({"error": "Tệp CSV cần có cột nhãn phân loại (is_spam / nhan: 0 hoặc 1)."}), 400

        train_df, test_df = stratified_split(df, test_size=test_ratio, seed=seed)
        rules = fit_discretizer(train_df)
        disc_all_df = transform(df, rules)
        Xtr = disc_all_df.loc[train_df.index].to_dict("records")
        Xte = disc_all_df.loc[test_df.index].to_dict("records")
        ytr = train_df["is_spam"].tolist()
        yte = test_df["is_spam"].tolist()

        with _lock:
            _state.update({
                "dataset_mode": dataset_mode,
                "dataset_name": dataset_name,
                "dataset_path": data_path,
                "raw_text_df": raw_text_df,
                "df": df,
                "disc_df": disc_all_df,
                "train_df": train_df,
                "test_df": test_df,
                "test_size": test_ratio,
                "seed": seed,
                "rules": rules,
                "Xtr": Xtr,
                "ytr": ytr,
                "Xte": Xte,
                "yte": yte,
                "tree": None,
                "model_info": None,
                "rules_list": None,
                "last_test_results": None,
            })

        total = len(df)
        total_spam = int(df["is_spam"].sum())
        spam_tr = sum(ytr)
        spam_te = sum(yte)

        return jsonify({
            "ok": True,
            "dataset_mode": dataset_mode,
            "dataset_name": dataset_name,
            "total_rows": total,
            "num_features": df.shape[1] - 1,
            "total_spam": total_spam,
            "total_ham": total - total_spam,
            "train_size": len(ytr),
            "test_size": len(yte),
            "spam_train": spam_tr,
            "ham_train": len(ytr) - spam_tr,
            "spam_test": spam_te,
            "ham_test": len(yte) - spam_te,
            "test_ratio": test_ratio,
            "seed": seed,
            "root_entropy": round(entropy(ytr), 4),
            "thresholds": _serialize_thresholds_vi(rules),
            "feature_specs": vi_feature_specs_dict() if dataset_mode == "vi_text" else [],
            "convert_elapsed": convert_elapsed,
            "elapsed": round(time.time() - t0, 3),
        })
    except Exception as e:
        import traceback
        return jsonify({"error": str(e), "trace": traceback.format_exc()}), 500


@app.route("/api/dataset_rows", methods=["GET"])
def api_dataset_rows():
    with _lock:
        if _state["df"] is None:
            return jsonify({"error": "Chưa nạp tệp dữ liệu nào!"}), 400
        dataset_mode = _state["dataset_mode"]
        raw_text_df = _state["raw_text_df"]
        num_df = _state["df"]
        disc_df = _state["disc_df"]
        train_idx = _state["train_df"].index
        test_idx = _state["test_df"].index

    split_mode = request.args.get("split", "all")
    if split_mode == "train":
        sel_idx = train_idx
    elif split_mode == "test":
        sel_idx = test_idx
    else:
        sel_idx = num_df.index

    label_filter = request.args.get("label", "all")
    sub_num = num_df.loc[sel_idx]
    if label_filter == "spam":
        sub_num = sub_num[sub_num["is_spam"] == 1]
    elif label_filter == "ham":
        sub_num = sub_num[sub_num["is_spam"] == 0]

    q = request.args.get("q", "").strip().lower()
    if dataset_mode == "vi_text" and raw_text_df is not None and q:
        sub_txt_all = raw_text_df.loc[sub_num.index]
        mask = (
            sub_txt_all["ma_email"].str.lower().str.contains(q, regex=False)
            | sub_txt_all["nguoi_gui"].str.lower().str.contains(q, regex=False)
            | sub_txt_all["tieu_de"].str.lower().str.contains(q, regex=False)
            | sub_txt_all["noi_dung"].str.lower().str.contains(q, regex=False)
        )
        sub_num = sub_num[mask]

    view_mode = request.args.get("view", "text" if dataset_mode == "vi_text" else "numeric")
    if dataset_mode != "vi_text" and view_mode == "text":
        view_mode = "numeric"

    total_matched = len(sub_num)
    page = max(1, int(request.args.get("page", 1)))
    raw_per = request.args.get("per_page", "50").strip().lower()
    if raw_per == "all":
        per_page = max(1, total_matched)
        page = 1
    else:
        per_page = max(10, min(5000, int(raw_per)))

    total_pages = max(1, (total_matched + per_page - 1) // per_page)
    if page > total_pages:
        page = total_pages
    start = (page - 1) * per_page
    end = start + per_page

    sliced_idx = sub_num.index[start:end]

    if view_mode == "text" and raw_text_df is not None:
        sliced_txt = raw_text_df.loc[sliced_idx]
        rows = []
        for k, (orig_i, r_item) in enumerate(sliced_txt.iterrows()):
            rows.append({
                "_stt": start + k + 1,
                "_orig": int(orig_i),
                "ma_email": r_item["ma_email"],
                "nguoi_gui": r_item["nguoi_gui"],
                "tieu_de": r_item["tieu_de"],
                "noi_dung": r_item["noi_dung"],
                "is_spam": int(r_item["is_spam"]),
            })
        headers = [
            {"key": "ma_email", "vi": "Mã", "full_vi": "Mã định danh email"},
            {"key": "nguoi_gui", "vi": "Người gửi", "full_vi": "Địa chỉ người gửi"},
            {"key": "tieu_de", "vi": "Tiêu đề email", "full_vi": "Tiêu đề thư điện tử"},
            {"key": "noi_dung", "vi": "Nội dung tiếng Việt gốc", "full_vi": "Nội dung văn bản gốc trước khi Convert sang số"},
            {"key": "is_spam", "vi": "Nhãn", "full_vi": "Nhãn phân loại thực tế"},
        ]
        return jsonify({
            "ok": True,
            "dataset_mode": dataset_mode,
            "view_mode": "text",
            "headers": headers,
            "rows": rows,
            "total": total_matched,
            "page": page,
            "per_page": per_page,
            "total_pages": total_pages,
            "num_cols": len(headers),
        })

    cols_mode = request.args.get("cols", "compact")
    if cols_mode == "all":
        cols = list(sub_num.columns)
    else:
        default_preview = PREVIEW_COLS_VI if dataset_mode == "vi_text" else PREVIEW_COLS_SPAMBASE
        cols = [c for c in default_preview if c in sub_num.columns]

    if view_mode == "discrete" and disc_df is not None:
        feat_cols = [c for c in cols if c != "is_spam"]
        sliced_disc = disc_df.loc[sliced_idx, feat_cols]
        sliced_lbl = num_df.loc[sliced_idx, "is_spam"]
        rows = []
        for k, orig_i in enumerate(sliced_idx):
            rec = {"_stt": start + k + 1, "_orig": int(orig_i)}
            if dataset_mode == "vi_text" and raw_text_df is not None:
                rec["ma_email"] = raw_text_df.at[orig_i, "ma_email"]
            for c in feat_cols:
                rec[c] = vi_val_name(sliced_disc.at[orig_i, c])
            if "is_spam" in cols:
                rec["is_spam"] = int(sliced_lbl.at[orig_i])
            rows.append(rec)
    else:
        sliced_num = num_df.loc[sliced_idx, cols].round(3)
        rows = sliced_num.to_dict("records")
        for k, orig_i in enumerate(sliced_idx):
            rows[k]["_stt"] = start + k + 1
            rows[k]["_orig"] = int(orig_i)
            if dataset_mode == "vi_text" and raw_text_df is not None:
                rows[k]["ma_email"] = raw_text_df.at[orig_i, "ma_email"]

    headers = []
    if dataset_mode == "vi_text" and raw_text_df is not None:
        headers.append({"key": "ma_email", "vi": "Mã", "full_vi": "Mã email tiếng Việt"})
    for c in cols:
        headers.append({"key": c, "vi": vi_col_short(c), "full_vi": vi_col_name(c)})

    return jsonify({
        "ok": True,
        "dataset_mode": dataset_mode,
        "view_mode": view_mode,
        "headers": headers,
        "rows": rows,
        "total": total_matched,
        "page": page,
        "per_page": per_page,
        "total_pages": total_pages,
        "cols_mode": cols_mode,
        "num_cols": len(headers),
    })


@app.route("/api/inspect_email/<int:orig_idx>", methods=["GET"])
def api_inspect_email(orig_idx):
    with _lock:
        if _state["dataset_mode"] != "vi_text" or _state["raw_text_df"] is None:
            return jsonify({"error": "Chức năng này chỉ áp dụng cho bộ dữ liệu Email văn bản tiếng Việt."}), 400
        raw_df = _state["raw_text_df"]
        num_df = _state["df"]
        disc_df = _state["disc_df"]

    if orig_idx not in raw_df.index:
        return jsonify({"error": "Không tìm thấy mã dòng email này."}), 404

    raw_row = raw_df.loc[orig_idx]
    num_row = num_df.loc[orig_idx]
    disc_row = disc_df.loc[orig_idx]

    specs = vi_feature_specs_dict()
    breakdown = []
    for sp in specs:
        k = sp["key"]
        raw_val = round(float(num_row[k]), 4)
        disc_raw = str(disc_row[k])
        breakdown.append({
            "key": k,
            "name_vi": sp["name_vi"],
            "group": sp["group"],
            "formula": sp["formula"],
            "numeric": raw_val,
            "discrete": disc_raw,
            "discrete_vi": vi_val_name(disc_raw),
        })

    return jsonify({
        "ok": True,
        "ma_email": raw_row["ma_email"],
        "nguoi_gui": raw_row["nguoi_gui"],
        "tieu_de": raw_row["tieu_de"],
        "noi_dung": raw_row["noi_dung"],
        "is_spam": int(raw_row["is_spam"]),
        "label_vi": "Email rác" if int(raw_row["is_spam"]) == 1 else "Email hợp lệ",
        "breakdown": breakdown,
    })


@app.route("/api/download_converted_csv", methods=["GET"])
def api_download_converted_csv():
    with _lock:
        df = _state.get("df")
        raw_df = _state.get("raw_text_df")
        mode = _state.get("dataset_mode")
    if df is None:
        return jsonify({"error": "Chưa nạp dữ liệu nào!"}), 400

    out_df = df.copy()
    if mode == "vi_text" and raw_df is not None:
        out_df.insert(0, "ma_email", raw_df["ma_email"].values)
    buf = io.StringIO()
    out_df.to_csv(buf, index=False)
    output = "\ufeff" + buf.getvalue()
    fname = "emails_tieng_viet_da_convert_so.csv" if mode == "vi_text" else "spambase_so.csv"
    return Response(
        output,
        mimetype="text/csv; charset=utf-8",
        headers={"Content-Disposition": f"attachment; filename={fname}"},
    )


@app.route("/api/train", methods=["POST"])
def api_train():
    with _lock:
        if _state["Xtr"] is None:
            return jsonify({"error": "Chưa nạp dữ liệu! Hãy hoàn thành Bước 1 trước."}), 400
        Xtr = _state["Xtr"]
        ytr = _state["ytr"]
        rules = _state["rules"]
        dataset_mode = _state["dataset_mode"]

    try:
        body = request.get_json(silent=True) or {}
        raw_depth = str(body.get("max_depth", "12")).strip()
        max_depth = None if raw_depth.lower() in ("none", "", "unlimited") else int(raw_depth)
        if max_depth is not None and max_depth < 1:
            return jsonify({"error": "Độ sâu tối đa phải lớn hơn hoặc bằng 1 (hoặc không giới hạn)."}), 400
        requested_levels = body.get("draw_levels", None)

        t0 = time.time()
        attrs = list(rules.keys())
        tree = build_id3(Xtr, ytr, attrs, max_depth=max_depth)
        train_preds = [predict(tree, r) for r in Xtr]
        tr_m = metrics(ytr, train_preds)
        elapsed = round(time.time() - t0, 3)

        actual_depth = tree_depth(tree)
        if requested_levels is not None:
            draw_levels = max(2, min(4, int(requested_levels)))
        else:
            draw_levels = actual_depth if actual_depth <= 3 else 2

        info = {
            "dataset_mode": dataset_mode,
            "max_depth": "Không giới hạn" if max_depth is None else max_depth,
            "max_depth_raw": "None" if max_depth is None else max_depth,
            "num_nodes": tree_size(tree),
            "num_leaves": tree_leaves(tree),
            "tree_depth": actual_depth,
            "root_attr": tree.attr if tree.attr else "(Nút lá)",
            "root_attr_vi": vi_col_name(tree.attr) if tree.attr else "(Nút lá)",
            "root_gain": round(tree.gain, 4),
            "train_acc": round(tr_m["Accuracy"], 4),
            "train_f1": round(tr_m["F1"], 4),
            "elapsed": elapsed,
        }

        with _lock:
            _state["tree"] = tree
            _state["model_info"] = info
            _state["last_test_results"] = None

        gains = [
            {"attr": g["attr"], "attr_vi": vi_col_name(g["attr"]), "gain": g["gain"]}
            for g in top_root_gains(Xtr, ytr, attrs, top_k=10)
        ]
        gain_table = localize_gain_table(detailed_gain_table(Xtr, ytr, attrs, top_k=None))
        raw_rules = extract_rules(tree)
        loc_rules = localize_rules(raw_rules)

        with _lock:
            _state["rules_list"] = loc_rules

        rules_json = [{k: v for k, v in r.items() if k != "cond_key"} for r in loc_rules]

        return jsonify({
            "ok": True,
            "model_info": info,
            "root_gains": gains,
            "gain_table": gain_table,
            "rules_list": rules_json,
            "tree_struct": tree_to_vi_dict(tree, max_levels=draw_levels),
            "tree_text": print_tree_vi(tree, max_levels=draw_levels),
            "draw_levels": draw_levels,
            "breadcrumbs": [],
        })
    except Exception as e:
        import traceback
        return jsonify({"error": str(e), "trace": traceback.format_exc()}), 500


@app.route("/api/tree_view", methods=["GET"])
def api_tree_view():
    with _lock:
        tree = _state["tree"]
        Xtr = _state["Xtr"]
        ytr = _state["ytr"]
        rules = _state["rules"]
    if tree is None:
        return jsonify({"error": "Chưa có mô hình nào được huấn luyện."}), 400

    levels = max(2, min(4, int(request.args.get("levels", 2))))
    raw_path = request.args.get("path", "").strip()
    steps = [s for s in raw_path.split(",") if s] if raw_path else []

    cur = tree
    breadcrumbs = []
    traversed = []
    sub_X = Xtr
    sub_y = ytr
    used_attrs = set()

    for val in steps:
        if cur.label is not None or val not in cur.children:
            break
        attr = cur.attr
        used_attrs.add(attr)
        breadcrumbs.append({
            "attr_short": vi_col_short(attr),
            "edge_vi": vi_val_name(val),
            "path": list(traversed),
        })
        idx = [i for i, r in enumerate(sub_X) if str(r.get(attr)) == str(val)]
        sub_X = [sub_X[i] for i in idx]
        sub_y = [sub_y[i] for i in idx]
        traversed.append(val)
        cur = cur.children[val]

    rem_attrs = [a for a in rules.keys() if a not in used_attrs]
    branch_gain_table = localize_gain_table(detailed_gain_table(sub_X, sub_y, rem_attrs, top_k=None)) if sub_y and rem_attrs else None

    return jsonify({
        "ok": True,
        "draw_levels": levels,
        "tree_struct": tree_to_vi_dict(cur, max_levels=levels, path_prefix=traversed),
        "tree_text": print_tree_vi(cur, max_levels=levels),
        "breadcrumbs": breadcrumbs,
        "current_path": traversed,
        "gain_table": branch_gain_table,
    })


@app.route("/api/evaluate", methods=["POST"])
def api_evaluate():
    with _lock:
        if _state["tree"] is None:
            return jsonify({"error": "Chưa huấn luyện mô hình! Hãy hoàn thành Bước 2 trước."}), 400
        tree = _state["tree"]
        rules = _state["rules"]
        dataset_mode = _state["dataset_mode"]
        model_info = dict(_state["model_info"])
        default_test_df = _state["test_df"]
        default_raw_text_df = _state["raw_text_df"]
        default_Xte = _state["Xte"]
        default_yte = _state["yte"]

    try:
        source_label = f"Tập Kiểm thử đã tách ({len(default_yte)} email)"
        test_df = default_test_df
        test_raw_df = default_raw_text_df.loc[default_test_df.index] if (dataset_mode == "vi_text" and default_raw_text_df is not None) else None
        Xte = default_Xte
        yte = default_yte

        if "file" in request.files and request.files["file"].filename:
            f = request.files["file"]
            fname = secure_filename(f.filename)
            fpath = os.path.join(app.config["UPLOAD_FOLDER"], "test_" + fname)
            f.save(fpath)
            uploaded_is_text = is_text_email_csv(fpath)
            if dataset_mode == "vi_text" and uploaded_is_text:
                test_raw_df, test_df = load_text_emails_and_convert(fpath)
            elif dataset_mode == "spambase" and not uploaded_is_text:
                test_df = load(fpath)
                test_raw_df = None
            else:
                return jsonify({
                    "error": "Định dạng tệp CSV Kiểm thử không khớp với bộ dữ liệu đã huấn luyện (văn bản tiếng Việt vs ma trận số Spambase)."
                }), 400
            Xte = transform(test_df, rules).to_dict("records")
            yte = test_df["is_spam"].tolist() if "is_spam" in test_df.columns else None
            source_label = f"Tệp CSV Kiểm thử tải lên: {f.filename} ({len(test_df)} email)"

        t0 = time.time()
        detailed_rows = []
        y_pred = []

        for idx, (row_disc, (orig_idx, raw_row)) in enumerate(zip(Xte, test_df.iterrows()), start=1):
            pred_label, path_steps, leaf_info = predict_with_path(tree, row_disc)
            pred_int = int(pred_label)
            y_pred.append(pred_int)
            true_int = int(yte[idx - 1]) if yte is not None else None

            if true_int is None:
                status, status_vi = "PRED", "Dự đoán"
            elif true_int == 1 and pred_int == 1:
                status, status_vi = "TP", "Đúng email rác"
            elif true_int == 0 and pred_int == 0:
                status, status_vi = "TN", "Đúng hợp lệ"
            elif true_int == 0 and pred_int == 1:
                status, status_vi = "FP", "Chặn nhầm"
            else:
                status, status_vi = "FN", "Bỏ sót rác"

            item = {
                "stt": idx,
                "orig_index": int(orig_idx),
                "true": true_int,
                "pred": pred_int,
                "status": status,
                "status_vi": status_vi,
                "path_len": len(path_steps),
                "path": localize_path(path_steps),
                "leaf": leaf_info,
            }
            if test_raw_df is not None and orig_idx in test_raw_df.index:
                tr_row = test_raw_df.loc[orig_idx]
                item["ma_email"] = tr_row["ma_email"]
                item["nguoi_gui"] = tr_row["nguoi_gui"]
                item["tieu_de"] = tr_row["tieu_de"]
                item["noi_dung"] = tr_row["noi_dung"]
            else:
                item["char_excl"] = round(float(raw_row.get("char_freq_!", 0.0)), 3)
                item["word_free"] = round(float(raw_row.get("word_freq_free", 0.0)), 3)
            detailed_rows.append(item)

        elapsed = round(time.time() - t0, 3)

        resp = {
            "ok": True,
            "dataset_mode": dataset_mode,
            "source": source_label,
            "total": len(y_pred),
            "pred_spam": sum(y_pred),
            "pred_ham": len(y_pred) - sum(y_pred),
            "has_labels": yte is not None,
            "model_info": model_info,
            "elapsed": elapsed,
            "samples": detailed_rows,
        }

        if yte is not None:
            m = metrics(yte, y_pred)
            base_m = metrics(yte, [0] * len(yte))
            resp["metrics"] = {
                "accuracy": round(m["Accuracy"], 4),
                "precision": round(m["Precision"], 4),
                "recall": round(m["Recall"], 4),
                "f1": round(m["F1"], 4),
                "tp": m["TP"],
                "tn": m["TN"],
                "fp": m["FP"],
                "fn": m["FN"],
            }
            resp["class_report"] = classification_report_dict(yte, y_pred)
            resp["baseline_acc"] = round(base_m["Accuracy"], 4)
            resp["confusion_img"] = make_confusion_b64(
                m["TP"], m["FN"], m["FP"], m["TN"],
                title=f"Ma trận nhầm lẫn trên tập Kiểm thử (Độ sâu = {model_info['max_depth']})",
            )

        with _lock:
            _state["last_test_results"] = detailed_rows

        return jsonify(resp)
    except Exception as e:
        import traceback
        return jsonify({"error": str(e), "trace": traceback.format_exc()}), 500


@app.route("/api/download_test_csv", methods=["GET"])
def api_download_test_csv():
    with _lock:
        rows = _state.get("last_test_results")
        mode = _state.get("dataset_mode")
    if not rows:
        return jsonify({"error": "Chưa có kết quả Kiểm thử để tải."}), 400

    buf = io.StringIO()
    writer = csv.writer(buf)
    if mode == "vi_text":
        writer.writerow(["STT", "Ma_Email", "Tieu_De", "Nhan_Thuc_Te", "Nhan_Du_Doan", "Ket_Qua", "So_Buoc_Duyet_Cay"])
        for r in rows:
            t_str = "" if r["true"] is None else ("Email rác" if r["true"] == 1 else "Email hợp lệ")
            p_str = "Email rác" if r["pred"] == 1 else "Email hợp lệ"
            writer.writerow([r["stt"], r.get("ma_email", ""), r.get("tieu_de", ""), t_str, p_str, r["status_vi"], r["path_len"]])
    else:
        writer.writerow(["STT", "Dong_Goc", "Nhan_Thuc_Te", "Nhan_Du_Doan", "Ket_Qua", "So_Buoc_Duyet_Cay"])
        for r in rows:
            t_str = "" if r["true"] is None else ("Email rác" if r["true"] == 1 else "Email hợp lệ")
            p_str = "Email rác" if r["pred"] == 1 else "Email hợp lệ"
            writer.writerow([r["stt"], r["orig_index"], t_str, p_str, r["status_vi"], r["path_len"]])

    output = "\ufeff" + buf.getvalue()
    return Response(
        output,
        mimetype="text/csv; charset=utf-8",
        headers={"Content-Disposition": "attachment; filename=ket_qua_kiem_thu_id3.csv"},
    )


@app.route("/api/benchmark", methods=["POST"])
def api_benchmark():
    with _lock:
        if _state["Xtr"] is None:
            return jsonify({"error": "Chưa nạp dữ liệu! Hãy hoàn thành Bước 1 trước."}), 400
        Xtr, ytr = _state["Xtr"], _state["ytr"]
        Xte, yte = _state["Xte"], _state["yte"]
        train_df, test_df = _state["train_df"], _state["test_df"]
        rules = _state["rules"]

    try:
        body = request.get_json(silent=True) or {}
        depths_str = body.get("depths", "3,5,8,12,None")
        depth_list = []
        for d in str(depths_str).split(","):
            d = d.strip()
            if not d:
                continue
            if d.lower() in ("none", "khong gioi han", "không giới hạn"):
                depth_list.append(None)
            else:
                depth_list.append(int(d))
        numeric_d = sorted(set(d for d in depth_list if d is not None))
        ordered_depths = numeric_d + ([None] if None in depth_list else [])

        t0 = time.time()
        attrs = list(rules.keys())
        rows = []
        for d in ordered_depths:
            tree = build_id3(Xtr, ytr, attrs, max_depth=d)
            tr = metrics(ytr, [predict(tree, r) for r in Xtr])
            te = metrics(yte, [predict(tree, r) for r in Xte])
            rows.append({
                "max_depth": "None" if d is None else d,
                "max_depth_vi": "Không giới hạn" if d is None else str(d),
                "num_nodes": tree_size(tree),
                "tree_depth": tree_depth(tree),
                "train_acc": round(tr["Accuracy"], 4),
                "test_acc": round(te["Accuracy"], 4),
                "precision": round(te["Precision"], 4),
                "recall": round(te["Recall"], 4),
                "f1": round(te["F1"], 4),
                "tp": te["TP"], "tn": te["TN"], "fp": te["FP"], "fn": te["FN"],
            })

        base_m = metrics(yte, [0] * len(yte))
        gnb = GaussianNaiveBayes().fit(train_df.iloc[:, :-1].values, ytr)
        nb_m = metrics(yte, gnb.predict(test_df.iloc[:, :-1].values))

        best = max(rows, key=lambda r: r["f1"])
        chart_b64 = make_accuracy_chart_b64(rows)
        cm_b64 = make_confusion_b64(
            best["tp"], best["fn"], best["fp"], best["tn"],
            title=f"Ma trận nhầm lẫn cấu hình tốt nhất (Độ sâu = {best['max_depth_vi']})",
        )

        return jsonify({
            "ok": True,
            "rows": rows,
            "best": best,
            "baseline": {
                "acc": round(base_m["Accuracy"], 4),
                "recall": round(base_m["Recall"], 4),
                "f1": round(base_m["F1"], 4),
            },
            "naive_bayes": {
                "acc": round(nb_m["Accuracy"], 4),
                "precision": round(nb_m["Precision"], 4),
                "recall": round(nb_m["Recall"], 4),
                "f1": round(nb_m["F1"], 4),
                "fp": nb_m["FP"],
            },
            "chart": chart_b64,
            "confusion": cm_b64,
            "elapsed": round(time.time() - t0, 2),
        })
    except Exception as e:
        import traceback
        return jsonify({"error": str(e), "trace": traceback.format_exc()}), 500


@app.route("/api/predict_realtime", methods=["POST"])
def api_predict_realtime():
    with _lock:
        if _state["tree"] is None:
            return jsonify({"error": "Chưa huấn luyện mô hình! Hãy hoàn thành Bước 1 và Bước 2 trước."}), 400
        tree = _state["tree"]
        rules = _state["rules"]
        dataset_mode = _state["dataset_mode"]
        model_info = dict(_state["model_info"])

    try:
        body = request.get_json(silent=True) or {}
        mode = body.get("mode", "text")
        feature_cols = list(rules.keys())

        if mode == "text":
            email_text = body.get("text", "")
            email_title = body.get("title", "").strip()
            email_sender = body.get("sender", "").strip()
            if not email_text.strip() and not email_title:
                return jsonify({"error": "Vui lòng nhập nội dung email để kiểm tra!"}), 400

            if dataset_mode == "vi_text":
                if not email_title and "\n" in email_text.strip():
                    lines = [ln.strip() for ln in email_text.strip().splitlines() if ln.strip()]
                    email_title = lines[0]
                    email_body = " ".join(lines[1:])
                else:
                    email_body = email_text
                raw_feats = extract_vi_email_features(email_title, email_body, email_sender)
            else:
                combined = (email_title + "\n" + email_text).strip()
                raw_feats = extract_email_features(combined)
        else:
            raw_feats = {col: float(body.get(col, 0.0)) for col in feature_cols}

        sample_df = pd.DataFrame([{col: raw_feats.get(col, 0.0) for col in feature_cols}])
        sample_disc = transform(sample_df, rules).to_dict("records")[0]
        pred, path_steps, leaf_info = predict_with_path(tree, sample_disc)
        loc_path = localize_path(path_steps)

        path_key = tuple((s["attr"], str(s["value"])) for s in path_steps)
        matched_rule_id = None
        with _lock:
            for r_item in (_state.get("rules_list") or []):
                if r_item["cond_key"] == path_key:
                    matched_rule_id = r_item["rule_id"]
                    break
        lbl_short = "Email rác" if int(pred) == 1 else "Email hợp lệ"
        cond_text = " VÀ ".join(f'{s["attr_short"]} = {s["value_vi"]}' for s in loc_path)
        matched_rule_text = f"NẾU {cond_text} THÌ Phân loại = {lbl_short}" if cond_text else f"THÌ Phân loại = {lbl_short}"

        active_feats = []
        for col in feature_cols:
            val = float(raw_feats.get(col, 0.0))
            if val > 0 or col.startswith("capital_run") or col.startswith("vi_cap"):
                active_feats.append({
                    "name": col,
                    "name_vi": vi_col_name(col),
                    "raw": round(val, 4),
                    "discrete": sample_disc[col],
                    "discrete_vi": vi_val_name(sample_disc[col]),
                })

        return jsonify({
            "ok": True,
            "dataset_mode": dataset_mode,
            "prediction": int(pred),
            "label": "KẾT QUẢ: EMAIL RÁC" if int(pred) == 1 else "KẾT QUẢ: EMAIL HỢP LỆ",
            "label_short": lbl_short,
            "matched_rule_id": matched_rule_id,
            "matched_rule_text": matched_rule_text,
            "path": loc_path,
            "leaf": leaf_info,
            "active_features": active_feats,
            "model_info": model_info,
        })
    except Exception as e:
        import traceback
        return jsonify({"error": str(e), "trace": traceback.format_exc()}), 500


if __name__ == "__main__":
    print("=" * 64)
    print("  HE THONG PHAN LOAI EMAIL RAC - CAY QUYET DINH ID3 (TIENG VIET)")
    print("  Mo trinh duyet tai: http://127.0.0.1:5000")
    print("=" * 64)
    app.run(debug=False, host="127.0.0.1", port=5000)
