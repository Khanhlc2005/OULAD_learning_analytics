"""Read-only OULAD dashboard for saved Test metrics and benchmark results."""
from hashlib import sha256
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from dash import Dash, dcc, html

PROJECT_DIR = Path(__file__).resolve().parents[2]
RESULTS_DIR = PROJECT_DIR / "results"
MODEL_METRICS_PATH = RESULTS_DIR / "model_comparison_test.csv"
BENCHMARK_SUMMARY_PATH = RESULTS_DIR / "benchmark_summary.csv"

COLORS = {
    "navy": "#17365D",
    "blue": "#2F75B5",
    "teal": "#159895",
    "orange": "#E59A28",
    "red": "#C65353",
    "ink": "#263445",
    "muted": "#667085",
    "page": "#F3F6FA",
    "line": "#E4EAF1",
    "white": "#FFFFFF",
}
MODEL_LABELS = {
    "logistic_regression": "Logistic Regression",
    "random_forest": "Random Forest",
    "xgboost": "XGBoost",
    "kmeans": "K-Means",
    "pca": "PCA",
}
METRIC_LABELS = {
    "accuracy": "Accuracy",
    "precision": "Precision",
    "recall": "Recall",
    "f1": "F1-score",
    "roc_auc": "ROC-AUC",
    "pr_auc": "PR-AUC",
}

app = Dash(__name__)
app.title = "OULAD Learning Analytics"


def load_results(path: Path):
    if not path.exists():
        return pd.DataFrame(), f"Không tìm thấy {path.name}."
    try:
        return pd.read_csv(path), None
    except Exception as exc:
        return pd.DataFrame(), f"Không đọc được {path.name}: {exc}"


def file_sha256(path: Path):
    if not path.exists():
        return None
    digest = sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def get_lock_warnings(metrics):
    warnings = []
    if metrics.empty or "lock_sha256" not in metrics.columns:
        return warnings
    lock_paths = {
        "logistic_regression": RESULTS_DIR / "lr_model_lock_current.json",
        "random_forest": RESULTS_DIR / "rf_xgb_model_lock.json",
        "xgboost": RESULTS_DIR / "rf_xgb_model_lock.json",
    }
    for model, path in lock_paths.items():
        rows = metrics.loc[metrics["model"].astype(str).str.lower() == model]
        if rows.empty:
            continue
        recorded = set(rows["lock_sha256"].dropna().astype(str))
        actual = file_sha256(path)
        if actual is None or recorded != {actual}:
            warnings.append(
                f"{MODEL_LABELS.get(model, model)}: fingerprint lưu trong kết quả "
                f"khác file {path.name} hiện tại."
            )
    return warnings


model_metrics, model_error = load_results(MODEL_METRICS_PATH)
benchmark_summary, benchmark_error = load_results(BENCHMARK_SUMMARY_PATH)
lock_warnings = get_lock_warnings(model_metrics)


def model_name(value):
    return MODEL_LABELS.get(str(value).lower(), str(value).replace("_", " ").title())


def prepare_test_metrics():
    if model_metrics.empty:
        return pd.DataFrame()
    frame = model_metrics.copy()
    if "split" in frame.columns:
        frame = frame[frame["split"].astype(str).str.lower() == "test"].copy()
    numeric = [
        "threshold", "precision", "recall", "f1", "roc_auc", "pr_auc",
        "tn", "fp", "fn", "tp", "n_train", "n_test", "n_features",
    ]
    for col in numeric:
        if col in frame.columns:
            frame[col] = pd.to_numeric(frame[col], errors="coerce")
    if {"tn", "fp", "fn", "tp"}.issubset(frame.columns):
        denom = frame[["tn", "fp", "fn", "tp"]].sum(axis=1)
        frame["accuracy"] = (frame["tn"] + frame["tp"]) / denom.where(denom != 0)
    frame["model_label"] = frame["model"].map(model_name)
    return frame


test_metrics = prepare_test_metrics()


def card(label, value, note="", accent=COLORS["blue"]):
    return html.Div(
        [
            html.Div(label, style={"fontSize": "13px", "color": COLORS["muted"]}),
            html.Div(value, style={
                "fontSize": "27px", "fontWeight": "750", "color": accent,
                "margin": "7px 0 3px",
            }),
            html.Div(note, style={"fontSize": "12px", "color": COLORS["muted"]}),
        ],
        style={
            "background": COLORS["white"], "padding": "19px 20px",
            "border": f"1px solid {COLORS['line']}", "borderRadius": "12px",
            "boxShadow": "0 2px 8px rgba(24, 46, 76, .04)",
            "flex": "1 1 190px", "minWidth": "175px",
        },
    )


def panel(children, title=None, subtitle=None):
    content = []
    if title:
        content.append(html.H3(title, style={
            "fontSize": "17px", "color": COLORS["ink"], "margin": "0 0 5px",
        }))
    if subtitle:
        content.append(html.P(subtitle, style={
            "fontSize": "13px", "color": COLORS["muted"], "margin": "0 0 14px",
        }))
    if isinstance(children, list):
        content.extend(children)
    else:
        content.append(children)
    return html.Div(content, style={
        "background": COLORS["white"], "border": f"1px solid {COLORS['line']}",
        "borderRadius": "12px", "padding": "19px", "marginBottom": "16px",
    })


def notice(title, body, warning=False):
    bg = "#FFF7E8" if warning else "#EDF7F5"
    border = "#E8B85C" if warning else "#91CFC5"
    return html.Div(
        [
            html.Div(title, style={"fontWeight": "700", "marginBottom": "5px"}),
            html.Div(body, style={"fontSize": "13px", "lineHeight": "1.6"}),
        ],
        style={
            "background": bg, "border": f"1px solid {border}",
            "borderRadius": "10px", "padding": "14px 16px", "marginBottom": "12px",
            "color": COLORS["ink"],
        },
    )


def chart_layout(fig, height=350):
    fig.update_layout(
        template="plotly_white", height=height,
        margin=dict(l=25, r=20, t=55, b=45),
        font=dict(family="Arial", color=COLORS["ink"]),
        legend_title_text="",
        paper_bgcolor="white", plot_bgcolor="white",
    )
    fig.update_xaxes(showgrid=False)
    fig.update_yaxes(gridcolor="#EDF1F5")
    return fig


def make_table(frame, columns, percent_columns=()):
    headers = [html.Th(c, style={
        "textAlign": "left", "padding": "11px 12px",
        "background": "#F5F7FA", "color": COLORS["muted"],
        "fontSize": "12px", "whiteSpace": "nowrap",
    }) for c in columns]
    rows = []
    for _, row in frame.iterrows():
        cells = []
        for col in columns:
            value = row.get(col, "")
            if pd.isna(value):
                text = "—"
            elif col in percent_columns:
                text = f"{float(value):.2%}"
            elif isinstance(value, float):
                text = f"{value:.4f}" if abs(value) < 1 else f"{value:,.2f}"
            else:
                text = str(value)
            cells.append(html.Td(text, style={
                "padding": "10px 12px", "borderTop": f"1px solid {COLORS['line']}",
                "fontSize": "13px", "whiteSpace": "nowrap",
            }))
        rows.append(html.Tr(cells))
    return html.Div(
        html.Table(
            [html.Thead(html.Tr(headers)), html.Tbody(rows)],
            style={"borderCollapse": "collapse", "width": "100%"},
        ),
        style={"overflowX": "auto"},
    )


def create_lock_section():
    if not lock_warnings:
        return notice(
            "Trạng thái model lock",
            "Fingerprint của kết quả Test khớp với các file lock hiện tại.",
        )
    items = [html.Li(w, style={"marginBottom": "4px"}) for w in lock_warnings]
    return html.Div(
        [
            notice(
                "Cảnh báo: fingerprint model lock chưa khớp",
                [
                    html.P(
                        "Các file CSV đang lưu fingerprint của lock tại thời điểm "
                        "ghi kết quả Test. Fingerprint đó khác với nội dung file lock "
                        "hiện tại.",
                        style={"margin": "0 0 7px"},
                    ),
                    html.Ul(items, style={"margin": "5px 0 8px", "paddingLeft": "22px"}),
                    html.P(
                        "Điều này không tự chứng minh chỉ số Test sai, nhưng chưa "
                        "xác minh được đầy đủ tính nhất quán lịch sử giữa kết quả và "
                        "cấu hình lock hiện tại. Dashboard giữ nguyên kết quả đã lưu; "
                        "không huấn luyện hoặc đánh giá lại mô hình.",
                        style={"margin": 0},
                    ),
                ],
                warning=True,
            )
        ]
    )


def create_overview():
    if test_metrics.empty:
        return html.Div(notice(
            "Chưa có kết quả Test", model_error or
            "Không có dòng split='test' trong model_comparison_test.csv.", True
        ))

    required = {"model", "roc_auc", "f1"}
    if not required.issubset(test_metrics.columns):
        return notice(
            "Thiếu dữ liệu", f"Thiếu các cột: {sorted(required - set(test_metrics.columns))}", True
        )

    best_auc = test_metrics.loc[test_metrics["roc_auc"].idxmax()]
    best_f1 = test_metrics.loc[test_metrics["f1"].idxmax()]
    best_acc = (
        test_metrics.loc[test_metrics["accuracy"].idxmax()]
        if "accuracy" in test_metrics and test_metrics["accuracy"].notna().any()
        else None
    )
    cards = [
        card("Số mô hình trên Test", str(test_metrics["model"].nunique()),
             "Nguồn: model_comparison_test.csv", COLORS["navy"]),
        card("ROC-AUC cao nhất", f"{best_auc['roc_auc']:.3f}",
             model_name(best_auc["model"]), COLORS["teal"]),
        card("F1-score cao nhất", f"{best_f1['f1']:.3f}",
             model_name(best_f1["model"]), COLORS["teal"]),
    ]
    if best_acc is not None:
        cards.append(card("Accuracy cao nhất", f"{best_acc['accuracy']:.2%}",
                          model_name(best_acc["model"]), COLORS["blue"]))

    metric_cols = [c for c in ["accuracy", "precision", "recall", "f1", "roc_auc", "pr_auc"]
                   if c in test_metrics.columns]
    long = test_metrics.melt(
        id_vars=["model_label"], value_vars=metric_cols,
        var_name="metric", value_name="score",
    )
    long["Chỉ số"] = long["metric"].map(METRIC_LABELS).fillna(long["metric"])
    fig_metrics = px.bar(
        long, x="Chỉ số", y="score", color="model_label", barmode="group",
        title="So sánh các chỉ số phân loại trên tập Test",
        labels={"score": "Giá trị", "model_label": "Mô hình"},
        category_orders={"Chỉ số": [METRIC_LABELS[c] for c in metric_cols]},
    )
    fig_metrics.update_yaxes(range=[0, 1], tickformat=".0%")
    fig_metrics = chart_layout(fig_metrics, 390)

    scatter = px.scatter(
        test_metrics, x="recall", y="precision", color="model_label",
        text="model_label", size="f1",
        title="Đánh đổi giữa Precision và Recall",
        labels={"recall": "Recall", "precision": "Precision", "model_label": "Mô hình"},
    )
    scatter.update_xaxes(tickformat=".0%", range=[0, 1])
    scatter.update_yaxes(tickformat=".0%", range=[0, 1])
    scatter = chart_layout(scatter, 350)

    summary = [
        html.P(
            "Random Forest đạt Accuracy cao nhất (73,18%), cho thấy tỷ lệ dự đoán "
            "đúng tổng thể cao nhất trong ba mô hình.",
        ),
        html.P(
            "XGBoost đạt Recall cao nhất (59,92%) và F1-score cao nhất (42,08%), "
            "phù hợp hơn nếu ưu tiên phát hiện nhiều sinh viên có nguy cơ rút học.",
        ),
        html.P(
            "XGBoost cũng có ROC-AUC (0,706) và PR-AUC (0,377) cao nhất. Tuy nhiên, "
            "Precision chỉ đạt 32,42%, nên số cảnh báo nhầm còn đáng kể.",
        ),
        html.P(
            "Các chỉ số cần được cân nhắc theo mục tiêu sử dụng; không có một mô hình "
            "tốt nhất trên tất cả tiêu chí.",
        ),
    ]
    return html.Div([
        html.H2("Tổng quan kết quả mô hình", style={"color": COLORS["navy"]}),
        html.P(
            "Kết quả Test đã lưu · 19.264 mẫu Train · 4.158 mẫu Test · "
            "tỷ lệ lớp Withdrawn trên Test khoảng 19,02%.",
            style={"color": COLORS["muted"]},
        ),
        html.Div(cards, style={"display": "flex", "flexWrap": "wrap", "gap": "13px",
                               "margin": "18px 0"}),
        panel(dcc.Graph(figure=fig_metrics, config={"displayModeBar": False}),
              "Hiệu quả phân loại", "Các chỉ số được tính từ kết quả Test đã lưu."),
        panel(dcc.Graph(figure=scatter, config={"displayModeBar": False}),
              "Precision và Recall", "Điểm càng cao ở cả hai trục càng tốt."),
        panel(summary, "Nhận xét tổng quan"),
        html.P(
            "Lưu ý: Accuracy được tính lại từ TN, FP, FN, TP trong CSV. "
            "Các chỉ số khác được đọc trực tiếp từ kết quả Test đã lưu.",
            style={"fontSize": "12px", "color": COLORS["muted"]},
        ),
    ])


def create_models_tab():
    if test_metrics.empty:
        return notice("Chưa có dữ liệu", model_error or "Không có kết quả Test.", True)

    columns = [
        ("model_label", "Mô hình"), ("config", "Cấu hình"),
        ("threshold", "Threshold"), ("accuracy", "Accuracy"),
        ("precision", "Precision"), ("recall", "Recall"),
        ("f1", "F1"), ("roc_auc", "ROC-AUC"), ("pr_auc", "PR-AUC"),
    ]
    chosen = [c for c, _ in columns if c in test_metrics.columns]
    table = test_metrics.copy()
    display = table[chosen].rename(columns={c: label for c, label in columns})
    percent_cols = [c for c in ["Accuracy", "Precision", "Recall", "F1", "ROC-AUC", "PR-AUC"]
                    if c in display.columns]

    confusion = []
    for _, row in test_metrics.iterrows():
        if {"tn", "fp", "fn", "tp"}.issubset(test_metrics.columns):
            confusion.append({
                "Mô hình": row["model_label"],
                "TN": int(row["tn"]), "FP": int(row["fp"]),
                "FN": int(row["fn"]), "TP": int(row["tp"]),
            })

    explanations = []
    descriptions = {
        "logistic_regression": (
            "Mô hình tuyến tính, dễ giải thích và có thời gian chạy thấp. "
            "F1 đạt khoảng 40,97%, thấp hơn nhẹ RF và XGBoost."
        ),
        "random_forest": (
            "Đạt Accuracy cao nhất (73,18%) và Precision cao nhất (35,59%). "
            "Đây là lựa chọn cân bằng hơn nếu cần hạn chế cảnh báo nhầm."
        ),
        "xgboost": (
            "Đạt Recall (59,92%), F1 (42,08%), ROC-AUC (0,706) và PR-AUC (0,377) "
            "cao nhất. Đổi lại, mô hình có 988 False Positive."
        ),
    }
    for model in ["logistic_regression", "random_forest", "xgboost"]:
        if model in set(test_metrics["model"].astype(str)):
            explanations.append(html.Div([
                html.H4(model_name(model), style={"margin": "0 0 5px", "color": COLORS["navy"]}),
                html.P(descriptions[model], style={"margin": 0, "lineHeight": "1.6"}),
            ], style={"padding": "12px 0", "borderBottom": f"1px solid {COLORS['line']}"}))

    return html.Div([
        html.H2("So sánh mô hình", style={"color": COLORS["navy"]}),
        panel(make_table(display, list(display.columns), percent_cols),
              "Bảng chỉ số trên tập Test",
              "Threshold là ngưỡng phân loại được lưu cho từng mô hình."),
        panel(make_table(pd.DataFrame(confusion), ["Mô hình", "TN", "FP", "FN", "TP"]),
              "Confusion matrix",
              "TN: dự đoán đúng không rút học · FP: cảnh báo nhầm · FN: bỏ sót · TP: phát hiện đúng."),
        panel(explanations, "Diễn giải từng mô hình"),
        notice(
            "Kết luận lựa chọn",
            "Nếu ưu tiên phát hiện sớm nhiều trường hợp Withdrawn, XGBoost là ứng viên "
            "đáng cân nhắc. Nếu ưu tiên Accuracy và Precision cao hơn, Random Forest "
            "có lợi thế. Cần cân nhắc chi phí của cảnh báo nhầm và bỏ sót trong bối cảnh "
            "hỗ trợ sinh viên.",
        ),
    ])


def prepare_benchmark():
    if benchmark_summary.empty:
        return pd.DataFrame()
    frame = benchmark_summary.copy()
    for col in ["wall_median_s", "wall_min_s", "wall_max_s", "runs", "rows", "calls"]:
        if col in frame.columns:
            frame[col] = pd.to_numeric(frame[col], errors="coerce")
    frame["model_label"] = frame["model"].map(model_name)
    return frame


bench = prepare_benchmark()


def create_benchmark_tab():
    if bench.empty:
        return notice("Chưa có benchmark", benchmark_error or
                      "Không có benchmark_summary.csv.", True)
    required = {"model", "stage", "wall_median_s"}
    if not required.issubset(bench.columns):
        return notice("Schema benchmark không hợp lệ",
                      f"Thiếu cột: {sorted(required - set(bench.columns))}", True)

    fit = bench[bench["stage"] == "fit"].sort_values("wall_median_s")
    infer = bench[bench["stage"] == "infer"].sort_values("wall_median_s")
    stages_order = ["read_validate", "transform", "fit", "infer", "predict"]
    stage_data = bench.copy()
    stage_data["stage"] = pd.Categorical(stage_data["stage"], stages_order, ordered=True)
    stage_data = stage_data.sort_values(["stage", "model"])
    fig = px.bar(
        stage_data, x="model_label", y="wall_median_s", color="stage",
        barmode="group", title="Thời gian median theo mô hình và công đoạn",
        labels={"model_label": "Mô hình", "wall_median_s": "Thời gian (giây)",
                "stage": "Công đoạn"},
        hover_data=[c for c in ["runs", "rows", "calls", "wall_min_s", "wall_max_s"]
                    if c in stage_data.columns],
    )
    fig = chart_layout(fig, 430)

    detail_cols = [c for c in [
        "model_label", "config", "stage", "runs", "rows", "calls",
        "wall_median_s", "wall_min_s", "wall_max_s",
    ] if c in bench.columns]
    detail = bench[detail_cols].rename(columns={
        "model_label": "Mô hình", "config": "Cấu hình", "stage": "Công đoạn",
        "runs": "Số lần đo", "rows": "Số dòng", "calls": "Số lượt gọi",
        "wall_median_s": "Median (s)", "wall_min_s": "Min (s)", "wall_max_s": "Max (s)",
    })

    observations = []
    if not fit.empty:
        fastest_fit = fit.iloc[0]
        observations.append(html.P(
            f"Trong các mô hình có công đoạn Fit, {fastest_fit['model_label']} có "
            f"median Fit thấp nhất: {fastest_fit['wall_median_s']:.3f} giây."
        ))
    if not infer.empty:
        fastest_infer = infer.iloc[0]
        observations.append(html.P(
            f"Trong các dòng Inference được benchmark, {fastest_infer['model_label']} "
            f"có median thấp nhất: {fastest_infer['wall_median_s']:.3f} giây."
        ))
    rf_fit = bench[(bench["model"] == "random_forest") & (bench["stage"] == "fit")]
    xgb_fit = bench[(bench["model"] == "xgboost") & (bench["stage"] == "fit")]
    if not rf_fit.empty and not xgb_fit.empty:
        rf_t, xgb_t = float(rf_fit.iloc[0]["wall_median_s"]), float(xgb_fit.iloc[0]["wall_median_s"])
        if xgb_t > 0:
            observations.append(html.P(
                f"Ở công đoạn Fit, XGBoost mất {xgb_t:.3f}s so với Random Forest "
                f"{rf_t:.3f}s (khoảng {rf_t / xgb_t:.1f} lần nhanh hơn trong lần benchmark này)."
            ))
    rf_inf = bench[(bench["model"] == "random_forest") & (bench["stage"] == "infer")]
    xgb_inf = bench[(bench["model"] == "xgboost") & (bench["stage"] == "infer")]
    if not rf_inf.empty and not xgb_inf.empty:
        rf_t, xgb_t = float(rf_inf.iloc[0]["wall_median_s"]), float(xgb_inf.iloc[0]["wall_median_s"])
        if xgb_t > 0:
            observations.append(html.P(
                f"Ở công đoạn Inference, XGBoost có median {xgb_t:.3f}s, "
                f"Random Forest {rf_t:.3f}s. Hai phép đo dùng cùng 20 calls trong file benchmark."
            ))
    observations.append(html.P(
        "Mỗi dòng benchmark có 3 lần đo. So sánh thời gian chỉ có ý nghĩa trong cùng "
        "công đoạn và cần lưu ý số dòng/số lượt gọi khác nhau giữa các công đoạn."
    ))
    observations.append(html.P(
        "File benchmark_summary.csv không chứa số liệu RAM và CPU; Dashboard không "
        "đưa ra kết luận về hai tài nguyên này."
    ))

    return html.Div([
        html.H2("Benchmark hiệu năng", style={"color": COLORS["navy"]}),
        html.P("Số liệu median/min/max được đọc trực tiếp từ benchmark_summary.csv.",
               style={"color": COLORS["muted"]}),
        panel(dcc.Graph(figure=fig, config={"displayModeBar": False}),
              "Thời gian thực thi",
              "Không so sánh trực tiếp các công đoạn có số dòng hoặc số lượt gọi khác nhau."),
        panel(make_table(detail, list(detail.columns)),
              "Chi tiết benchmark",
              "Mỗi cấu hình được đo 3 lần; đơn vị thời gian là giây."),
        panel(observations, "Nhận xét và kết luận benchmark"),
    ])


def create_methodology():
    return panel([
        html.P("Bài toán: dự đoán khả năng sinh viên rút học (Withdrawn) dựa trên dữ liệu đến hết ngày 27; mốc dự đoán là ngày 28."),
        html.P("Dữ liệu đánh giá: 19.264 mẫu Train và 4.158 mẫu Test; tỷ lệ Withdrawn trên Test khoảng 19,02%."),
        html.P("Các chỉ số Test được đọc từ kết quả đã lưu. Dashboard không chạy ETL, không huấn luyện mô hình và không đánh giá lại Test."),
        html.P("Cảnh báo lock thể hiện khác biệt fingerprint giữa kết quả lưu và file lock hiện tại; đây là giới hạn xác minh nguồn gốc cấu hình, không tự nó chứng minh chỉ số sai."),
    ], "Phương pháp và giới hạn")


app.layout = html.Div(
    [
        html.Div([
            html.Div("OULAD · LEARNING ANALYTICS", style={
                "fontSize": "11px", "letterSpacing": "1.8px",
                "fontWeight": "700", "color": "#C7D9EF",
            }),
            html.H1("Learning Analytics Dashboard", style={
                "margin": "8px 0 5px", "fontSize": "30px", "color": "white",
            }),
            html.P("Phân tích kết quả dự đoán rút học và hiệu năng mô hình",
                   style={"margin": 0, "color": "#DCE7F3"}),
        ], style={
            "background": f"linear-gradient(115deg, {COLORS['navy']}, #245A83)",
            "padding": "27px 30px", "borderRadius": "14px", "marginBottom": "18px",
        }),
        dcc.Tabs(
            [
                dcc.Tab(label="Overview · Tổng quan", children=[
                    html.Div([create_overview(), create_methodology()],
                             style={"padding": "20px 4px"})
                ]),
                dcc.Tab(label="Models · So sánh mô hình", children=[
                    html.Div(create_models_tab(), style={"padding": "20px 4px"})
                ]),
                dcc.Tab(label="Benchmark · Hiệu năng", children=[
                    html.Div(create_benchmark_tab(), style={"padding": "20px 4px"})
                ]),
            ],
            colors={"border": COLORS["line"], "primary": COLORS["blue"],
                    "background": "#F8FAFC"},
        ),
        html.Div(
            "OULAD Learning Analytics · Hiển thị dữ liệu thực nghiệm đã lưu",
            style={"textAlign": "center", "fontSize": "11px",
                   "color": COLORS["muted"], "padding": "22px 0 8px"},
        ),
    ],
    style={
        "maxWidth": "1440px", "margin": "0 auto", "padding": "22px",
        "background": COLORS["page"], "minHeight": "100vh",
        "fontFamily": "Arial, sans-serif", "color": COLORS["ink"],
    },
)

if __name__ == "__main__":
    app.run(debug=False)
