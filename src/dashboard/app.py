"""Dash dashboard driven only by precomputed results CSV files.

Expected files:
- results/model_metrics.csv (written by src/models/evaluate.py)
- results/benchmark_summary_v2.csv (written by src/benchmark/aggregate.py)
The dashboard intentionally does not read feature_28d or split.csv.
"""
from pathlib import Path

import pandas as pd
import plotly.express as px
from dash import Dash, dcc, html

PROJECT_DIR = Path(__file__).resolve().parents[2]
RESULTS_DIR = PROJECT_DIR / "results"
MODEL_METRICS_PATH = RESULTS_DIR / "model_metrics.csv"
BENCHMARK_SUMMARY_PATH = RESULTS_DIR / "benchmark_summary_v2.csv"
app = Dash(__name__)


def load_results(path: Path) -> tuple[pd.DataFrame, str | None]:
    if not path.exists():
        return pd.DataFrame(), f"Chưa có file {path.name}."
    try:
        return pd.read_csv(path), None
    except Exception as exc:
        return pd.DataFrame(), f"Không đọc được {path.name}: {exc}"


model_metrics, model_error = load_results(MODEL_METRICS_PATH)
benchmark_summary, benchmark_error = load_results(BENCHMARK_SUMMARY_PATH)


def create_card(title: str, value: str, description: str) -> html.Div:
    return html.Div(
        [
            html.P(title, style={"color": "#666"}),
            html.H2(value, style={"margin": "5px 0"}),
            html.P(description, style={"fontSize": "13px", "color": "#888"}),
        ],
        style={
            "backgroundColor": "white",
            "padding": "18px",
            "borderRadius": "8px",
            "boxShadow": "0 1px 5px #ddd",
            "minWidth": "180px",
            "flex": "1",
        },
    )


def message(text: str) -> html.Div:
    return html.Div(
        text,
        style={"padding": "18px", "backgroundColor": "white", "borderRadius": "8px"},
    )


def create_overview() -> html.Div:
    if model_metrics.empty:
        return html.Div(
            [
                html.H2("Tổng quan kết quả mô hình"),
                message(model_error or "Chưa có kết quả mô hình."),
                html.P("Khi các thành viên ghi kết quả vào results/model_metrics.csv, dashboard sẽ tự hiển thị."),
            ]
        )

    test_metrics = model_metrics.copy()
    if "split" in test_metrics.columns:
        test_metrics = test_metrics[test_metrics["split"].astype(str).str.lower() == "test"]

    model_count = int(test_metrics["model"].nunique()) if "model" in test_metrics else 0
    mean_auc = (
        pd.to_numeric(test_metrics["roc_auc"], errors="coerce").mean()
        if "roc_auc" in test_metrics
        else float("nan")
    )
    mean_f1 = (
        pd.to_numeric(test_metrics["f1"], errors="coerce").mean()
        if "f1" in test_metrics
        else float("nan")
    )

    cards = html.Div(
        [
            create_card("Số mô hình có kết quả Test", str(model_count), "Đọc từ model_metrics.csv"),
            create_card("ROC-AUC trung bình", f"{mean_auc:.3f}" if pd.notna(mean_auc) else "N/A", "Chỉ tính trên split Test"),
            create_card("F1 trung bình", f"{mean_f1:.3f}" if pd.notna(mean_f1) else "N/A", "Chỉ tính trên split Test"),
        ],
        style={"display": "flex", "flexWrap": "wrap", "gap": "15px", "margin": "20px 0"},
    )

    charts = []
    if not test_metrics.empty and {"model", "roc_auc"}.issubset(test_metrics.columns):
        fig_auc = px.bar(
            test_metrics, x="model", y="roc_auc",
            title="ROC-AUC theo mô hình (Test)",
        )
        charts.append(dcc.Graph(figure=fig_auc))
    if not test_metrics.empty and {"model", "f1"}.issubset(test_metrics.columns):
        fig_f1 = px.bar(
            test_metrics, x="model", y="f1",
            title="F1 theo mô hình (Test)",
        )
        charts.append(dcc.Graph(figure=fig_f1))

    return html.Div(
        [
            html.H2("Tổng quan kết quả mô hình"),
            html.P("Các chỉ số được đọc từ CSV kết quả đã tính sẵn, không đọc dữ liệu feature."),
            cards,
            *charts,
            dcc.Graph(
                figure=px.scatter(
                    test_metrics, x="recall", y="precision", color="model",
                    title="Precision và Recall (Test)",
                )
            ) if {"model", "precision", "recall"}.issubset(test_metrics.columns) and not test_metrics.empty else html.Div(),
        ]
    )


def create_models_tab() -> html.Div:
    if model_metrics.empty:
        return html.Div([html.H2("Models"), message(model_error or "Chưa có model_metrics.csv.")])

    display_columns = [
        col for col in [
            "model", "split", "threshold", "precision", "recall", "f1",
            "roc_auc", "pr_auc", "tn", "fp", "fn", "tp",
        ] if col in model_metrics.columns
    ]
    table = model_metrics[display_columns].to_dict("records")
    return html.Div(
        [
            html.H2("Model metrics"),
            html.P(f"Nguồn: {MODEL_METRICS_PATH.relative_to(PROJECT_DIR)}"),
            html.Pre(pd.DataFrame(table).to_string(index=False)),
        ]
    )


def create_benchmark_tab() -> html.Div:
    if benchmark_summary.empty:
        return html.Div(
            [
                html.H2("Benchmark"),
                message(benchmark_error or "Chưa có benchmark_summary_v2.csv."),
                html.P("Không sử dụng benchmark_summary_test.csv vì file đó chỉ chứa số liệu giả lập."),
            ]
        )

    required = {"model", "stage", "time_seconds_median"}
    missing = required - set(benchmark_summary.columns)
    if missing:
        return html.Div(
            [
                html.H2("Benchmark"),
                message(f"Schema benchmark_summary_v2.csv chưa đúng. Thiếu: {sorted(missing)}"),
            ]
        )

    charts = [
        dcc.Graph(
            figure=px.bar(
                benchmark_summary,
                x="model", y="time_seconds_median", color="stage",
                barmode="group", title="Thời gian chạy median theo model/stage",
            )
        )
    ]
    if "ram_delta_mb_median" in benchmark_summary.columns:
        charts.append(
            dcc.Graph(
                figure=px.bar(
                    benchmark_summary, x="model", y="ram_delta_mb_median",
                    color="stage", barmode="group",
                    title="RAM tăng thêm median (MB)",
                )
            )
        )
    if "cpu_percent_median" in benchmark_summary.columns:
        charts.append(
            dcc.Graph(
                figure=px.bar(
                    benchmark_summary, x="model", y="cpu_percent_median",
                    color="stage", barmode="group",
                    title="CPU sử dụng median (%)",
                )
            )
        )
    return html.Div([html.H2("Benchmark"), *charts])


app.layout = html.Div(
    [
        html.H1("OULAD Learning Analytics Dashboard", style={"color": "#17365D"}),
        html.P("So sánh kết quả mô hình và hiệu năng thực nghiệm."),
        dcc.Tabs(
            [
                dcc.Tab(label="Overview", children=[create_overview()]),
                dcc.Tab(label="Models", children=[create_models_tab()]),
                dcc.Tab(label="Benchmark", children=[create_benchmark_tab()]),
            ]
        ),
    ],
    style={"padding": "25px", "backgroundColor": "#F4F6F9", "fontFamily": "Arial"},
)

if __name__ == "__main__":
    app.run(debug=True)
