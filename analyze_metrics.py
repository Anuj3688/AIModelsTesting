"""Analyze LLM, tool, and embedding metric CSVs and save PNG dashboards."""

import csv
import os
import sys
from pathlib import Path
from statistics import mean

import matplotlib.pyplot as plt
from dotenv import load_dotenv

DEFAULT_METRICS_CSV_FILE = "logs/metrics.csv"
DEFAULT_TOOL_METRICS_CSV_FILE = "logs/tool_metrics.csv"
DEFAULT_EMBEDDING_METRICS_CSV_FILE = "logs/embedding_metrics.csv"
DEFAULT_OUTPUT_PNG = "logs/metrics_dashboard.png"
DEFAULT_EXTRA_PNG = "logs/tool_embedding_dashboard.png"


def _parse_float(value: str) -> float | None:
    """Convert a CSV string to float, or None if blank."""
    cleaned = value.strip()
    if cleaned == "":
        return None
    return float(cleaned)


def _parse_int(value: str) -> int:
    """Convert a CSV string to int, or 0 if blank."""
    cleaned = value.strip()
    if cleaned == "":
        return 0
    return int(cleaned)


def load_rows(csv_path: Path) -> list[dict[str, str]]:
    """Read all rows from a CSV file, returning [] if the file does not exist."""
    if not csv_path.exists():
        return []

    rows: list[dict[str, str]] = []
    with open(csv_path, encoding="utf-8", newline="") as file_handle:
        reader = csv.DictReader(file_handle)
        for row in reader:
            rows.append(row)
    return rows


def print_summary(rows: list[dict[str, str]]) -> None:
    """Print key LLM chat metrics to the terminal."""
    elapsed_values: list[float] = []
    ttft_values: list[float] = []
    tps_values: list[float] = []
    prompt_values: list[int] = []
    completion_values: list[int] = []
    reasoning_values: list[int] = []
    tool_time_values: list[float] = []
    turn_total_values: list[float] = []

    for row in rows:
        elapsed = _parse_float(row["elapsed_s"])
        if elapsed is not None:
            elapsed_values.append(elapsed)

        ttft = _parse_float(row["ttft_s"])
        if ttft is not None:
            ttft_values.append(ttft)

        tps = _parse_float(row["tokens_per_s"])
        if tps is not None:
            tps_values.append(tps)

        prompt_values.append(_parse_int(row["prompt_tokens"]))
        completion_values.append(_parse_int(row["completion_tokens"]))
        reasoning_values.append(_parse_int(row["reasoning_chars"]))

        tool_time = _parse_float(row["tool_time_s"])
        if tool_time is not None:
            tool_time_values.append(tool_time)

        turn_total = _parse_float(row["turn_total_s"])
        if turn_total is not None:
            turn_total_values.append(turn_total)

    print("=== LLM Metrics Summary ===")
    print(f"Total LLM calls   : {len(rows)}")
    if len(elapsed_values) > 0:
        print(
            f"Call latency (s)  : avg={mean(elapsed_values):.2f} | "
            f"min={min(elapsed_values):.2f} | max={max(elapsed_values):.2f}"
        )
    if len(ttft_values) > 0:
        print(
            f"TTFT (s)          : avg={mean(ttft_values):.2f} | "
            f"min={min(ttft_values):.2f} | max={max(ttft_values):.2f}"
        )
    if len(tps_values) > 0:
        print(
            f"Throughput (tok/s): avg={mean(tps_values):.2f} | "
            f"min={min(tps_values):.2f} | max={max(tps_values):.2f}"
        )
    print(
        f"Avg tokens        : prompt={mean(prompt_values):.0f} | "
        f"completion={mean(completion_values):.0f}"
    )
    print(f"Avg reasoning     : {mean(reasoning_values):.0f} chars")
    if len(tool_time_values) > 0:
        print(f"Total tool time   : {sum(tool_time_values):.2f}s")
    if len(turn_total_values) > 0:
        print(
            f"Turn total (s)    : avg={mean(turn_total_values):.2f} | "
            f"max={max(turn_total_values):.2f}"
        )


def print_tool_summary(rows: list[dict[str, str]]) -> None:
    """Print per-tool call counts, error counts, and average latency."""
    print("\n=== Tool Metrics Summary ===")
    if len(rows) == 0:
        print("No tool metrics recorded yet (run an assistant with tool calls).")
        return

    times_by_tool: dict[str, list[float]] = {}
    error_count = 0
    for row in rows:
        name = row["tool_name"]
        elapsed = _parse_float(row["elapsed_s"]) or 0.0
        if name not in times_by_tool:
            times_by_tool[name] = []
        times_by_tool[name].append(elapsed)
        if row["status"] == "error":
            error_count += 1

    print(f"Total tool calls  : {len(rows)} | errors={error_count}")
    for name in sorted(times_by_tool):
        durations = times_by_tool[name]
        print(
            f"  {name}: calls={len(durations)} | "
            f"avg={mean(durations):.4f}s | max={max(durations):.4f}s"
        )


def print_embedding_summary(rows: list[dict[str, str]]) -> None:
    """Print summary stats for embed_docs and search operations."""
    print("\n=== Embedding & Search Metrics Summary ===")
    if len(rows) == 0:
        print("No embedding metrics recorded yet (run build/search scripts).")
        return

    embed_times: list[float] = []
    total_docs_embedded = 0
    search_times: list[float] = []
    search_scores: list[float] = []

    for row in rows:
        elapsed = _parse_float(row["elapsed_s"]) or 0.0
        count = _parse_int(row["count"])
        if row["action"] == "embed_docs":
            embed_times.append(elapsed)
            total_docs_embedded += count
        elif row["action"] == "search":
            search_times.append(elapsed)
            score = _parse_float(row["top_score"])
            if score is not None:
                search_scores.append(score)

    if len(embed_times) > 0:
        print(
            f"embed_docs runs   : {len(embed_times)} | "
            f"total_items={total_docs_embedded} | avg={mean(embed_times):.3f}s"
        )
    if len(search_times) > 0:
        score_text = ""
        if len(search_scores) > 0:
            score_text = f" | avg_top_score={mean(search_scores):.4f}"
        print(
            f"search calls      : {len(search_times)} | "
            f"avg={mean(search_times):.3f}s{score_text}"
        )


def build_dashboard(rows: list[dict[str, str]], output_path: Path) -> None:
    """Create and save the 2x2 LLM metrics PNG dashboard."""
    labels: list[str] = []
    positions: list[int] = []
    elapsed_values: list[float] = []
    ttft_values: list[float] = []
    tps_values: list[float] = []
    prompt_values: list[int] = []
    completion_values: list[int] = []
    reasoning_values: list[int] = []
    bar_colors: list[str] = []

    index = 0
    for row in rows:
        index += 1
        positions.append(index)
        short_session = row["session_id"][:6]
        labels.append(f"{index}\n{short_session}\nT{row['turn_id']}.{row['call_num']}")

        elapsed = _parse_float(row["elapsed_s"]) or 0.0
        elapsed_values.append(elapsed)

        ttft = _parse_float(row["ttft_s"])
        ttft_values.append(ttft if ttft is not None else 0.0)

        tps = _parse_float(row["tokens_per_s"]) or 0.0
        tps_values.append(tps)

        prompt_values.append(_parse_int(row["prompt_tokens"]))
        completion_values.append(_parse_int(row["completion_tokens"]))
        reasoning_values.append(_parse_int(row["reasoning_chars"]))

        if row["call_type"] == "tool_call":
            bar_colors.append("#e67e22")
        else:
            bar_colors.append("#2e86c1")

    fig, axes = plt.subplots(2, 2, figsize=(14, 9))
    fig.suptitle("LLM Performance Metrics Dashboard (logs/metrics.csv)", fontsize=14)

    ax_lat = axes[0, 0]
    ax_lat.bar(positions, elapsed_values, color=bar_colors, alpha=0.85, label="Total")
    ax_lat.plot(
        positions,
        ttft_values,
        color="#c0392b",
        marker="o",
        linewidth=1.8,
        label="TTFT (0 = tool call)",
    )
    ax_lat.set_title("Latency per LLM Call (blue=final, orange=tool_call)")
    ax_lat.set_ylabel("Seconds")
    ax_lat.set_xticks(positions)
    ax_lat.set_xticklabels(labels, fontsize=7)
    ax_lat.grid(axis="y", linestyle="--", alpha=0.4)
    ax_lat.legend()

    ax_tps = axes[0, 1]
    avg_tps = mean(tps_values)
    ax_tps.plot(positions, tps_values, color="#27ae60", marker="o", linewidth=2)
    ax_tps.axhline(
        avg_tps,
        color="#555555",
        linestyle="--",
        label=f"Avg: {avg_tps:.1f} tok/s",
    )
    ax_tps.set_title("Generation Throughput (tokens/sec)")
    ax_tps.set_ylabel("Tokens / sec")
    ax_tps.set_xticks(positions)
    ax_tps.set_xticklabels(labels, fontsize=7)
    ax_tps.grid(axis="y", linestyle="--", alpha=0.4)
    ax_tps.legend()

    ax_tok = axes[1, 0]
    width = 0.38
    left_positions = [pos - width / 2 for pos in positions]
    right_positions = [pos + width / 2 for pos in positions]
    ax_tok.bar(left_positions, prompt_values, width=width, label="Prompt tokens")
    ax_tok.bar(
        right_positions,
        completion_values,
        width=width,
        label="Completion tokens",
    )
    ax_tok.set_title("Prompt vs Completion Tokens per Call")
    ax_tok.set_ylabel("Tokens")
    ax_tok.set_xticks(positions)
    ax_tok.set_xticklabels(labels, fontsize=7)
    ax_tok.grid(axis="y", linestyle="--", alpha=0.4)
    ax_tok.legend()

    ax_sc = axes[1, 1]
    ax_sc.scatter(reasoning_values, elapsed_values, c=bar_colors, s=75, alpha=0.9)
    ax_sc.set_title("Hidden Reasoning Length vs Call Latency")
    ax_sc.set_xlabel("Reasoning characters")
    ax_sc.set_ylabel("Elapsed seconds")
    ax_sc.grid(True, linestyle="--", alpha=0.4)

    plt.tight_layout(rect=(0, 0, 1, 0.96))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150)
    print(f"\nSaved LLM dashboard to {output_path}")

    if "--show" in sys.argv:
        plt.show()
    plt.close(fig)


def build_tool_embedding_dashboard(
    tool_rows: list[dict[str, str]],
    embedding_rows: list[dict[str, str]],
    output_path: Path,
) -> None:
    """Create and save a 1x2 PNG dashboard for tool and embedding metrics."""
    if len(tool_rows) == 0 and len(embedding_rows) == 0:
        return

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle("Tool & Embedding Metrics Dashboard", fontsize=14)

    # Left chart: average latency per tool name
    ax_tool = axes[0]
    if len(tool_rows) > 0:
        times_by_tool: dict[str, list[float]] = {}
        for row in tool_rows:
            name = row["tool_name"]
            elapsed = _parse_float(row["elapsed_s"]) or 0.0
            if name not in times_by_tool:
                times_by_tool[name] = []
            times_by_tool[name].append(elapsed)

        tool_names = sorted(times_by_tool)
        avg_times = [mean(times_by_tool[name]) for name in tool_names]
        ax_tool.barh(tool_names, avg_times, color="#8e44ad", alpha=0.85)
        ax_tool.set_title("Average Latency by Tool")
        ax_tool.set_xlabel("Seconds")
        ax_tool.grid(axis="x", linestyle="--", alpha=0.4)
    else:
        ax_tool.text(0.5, 0.5, "No tool metrics yet", ha="center", va="center")
        ax_tool.set_title("Average Latency by Tool")
        ax_tool.set_axis_off()

    # Right chart: embedding / search latency per operation
    ax_emb = axes[1]
    if len(embedding_rows) > 0:
        positions: list[int] = []
        labels: list[str] = []
        durations: list[float] = []
        colors: list[str] = []
        idx = 0
        for row in embedding_rows:
            idx += 1
            positions.append(idx)
            labels.append(f"{idx}\n{row['action']}")
            durations.append(_parse_float(row["elapsed_s"]) or 0.0)
            if row["action"] == "embed_docs":
                colors.append("#16a085")
            else:
                colors.append("#2980b9")

        ax_emb.bar(positions, durations, color=colors, alpha=0.85)
        ax_emb.set_title("Embedding & Search Latency")
        ax_emb.set_ylabel("Seconds")
        ax_emb.set_xticks(positions)
        ax_emb.set_xticklabels(labels, fontsize=8)
        ax_emb.grid(axis="y", linestyle="--", alpha=0.4)
    else:
        ax_emb.text(0.5, 0.5, "No embedding metrics yet", ha="center", va="center")
        ax_emb.set_title("Embedding & Search Latency")
        ax_emb.set_axis_off()

    plt.tight_layout(rect=(0, 0, 1, 0.94))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150)
    print(f"Saved tool & embedding dashboard to {output_path}")

    if "--show" in sys.argv:
        plt.show()
    plt.close(fig)


def main() -> None:
    """Load metric CSVs, print summaries, and generate PNG dashboards."""
    load_dotenv()
    llm_csv = Path(os.getenv("METRICS_CSV_FILE", DEFAULT_METRICS_CSV_FILE))
    tool_csv = Path(os.getenv("TOOL_METRICS_CSV_FILE", DEFAULT_TOOL_METRICS_CSV_FILE))
    emb_csv = Path(
        os.getenv("EMBEDDING_METRICS_CSV_FILE", DEFAULT_EMBEDDING_METRICS_CSV_FILE)
    )
    llm_png = Path(os.getenv("METRICS_DASHBOARD_FILE", DEFAULT_OUTPUT_PNG))
    extra_png = Path(os.getenv("EXTRA_DASHBOARD_FILE", DEFAULT_EXTRA_PNG))

    llm_rows = load_rows(llm_csv)
    tool_rows = load_rows(tool_csv)
    emb_rows = load_rows(emb_csv)

    if len(llm_rows) > 0:
        print_summary(llm_rows)
        build_dashboard(llm_rows, llm_png)
    else:
        print(f"No LLM rows found in {llm_csv}.")

    print_tool_summary(tool_rows)
    print_embedding_summary(emb_rows)
    build_tool_embedding_dashboard(tool_rows, emb_rows, extra_png)


if __name__ == "__main__":
    main()
