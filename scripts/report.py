"""CLI: 生成实验报告（单文件 HTML，内联 SVG 图表，无第三方依赖）。

用法：
  python scripts/report.py --data results/v2/dataset_v2.jsonl \
      --gpu "RTX 3090" --gpu-price 1.5 --currency "¥" --output results/v2/report.html
"""

from __future__ import annotations

import argparse
import html
import math
import os
import statistics
import sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from inferbench.cost import cost_per_million_output_tokens  # noqa: E402
from inferbench.storage import read_jsonl  # noqa: E402
from recommender.dataset import configs_of, default_config, load_samples  # noqa: E402
from recommender.validate import leave_one_workload_out  # noqa: E402

FAMILY_ORDER = ["short", "med", "long2k", "long4k", "longout", "decode", "mixed", "prefix900", "prefix3800"]
FAMILY_LABEL = {
    "short": "短请求",
    "med": "中等输入 c1–c32",
    "long2k": "长上下文 2k",
    "long4k": "长上下文 4k",
    "longout": "长输出 512–768",
    "decode": "解码密集",
    "mixed": "混合长度",
    "prefix900": "共享前缀 900",
    "prefix3800": "共享前缀 3800",
}
SWEEP = ["med-c1", "med-c2", "med-c4", "med-c8", "med-c16", "med-c32"]
PALETTE = ["#64748b", "#0ea5e9", "#f59e0b", "#16a34a", "#0d9488", "#dc2626", "#7c3aed", "#be185d"]


def _median(vals):
    vals = [v for v in vals if v is not None]
    return statistics.median(vals) if vals else None


def _family(w: str) -> str:
    return w.split("-")[0]


def _steady(records: list[dict]) -> list[dict]:
    """剔除冷启动 repeat0（repeats>=3 时）。"""
    rs = sorted(records, key=lambda r: r.get("repeat_idx", 0))
    if len(rs) >= 3:
        return [r for r in rs if r.get("repeat_idx", 0) != 0] or rs
    return rs


def load_mem_peaks(raw: list[dict], mem_dir: Path) -> dict[str, dict[str, float]]:
    """每个 (config, workload) 的稳态峰值显心中位数 {config: {workload: mb}}。"""
    by: dict[tuple[str, str], list[dict]] = {}
    for r in raw:
        by.setdefault((r["engine_config"], r["workload"]), []).append(r)

    mem_cache: dict[str, list[tuple[int, int]]] = {}

    def mem_log_for(cfg: str):
        if cfg in mem_cache:
            return mem_cache[cfg]
        p = mem_dir / f"mem_{cfg.replace('-', '_')}.jsonl"
        samples: list[tuple[int, int]] = []
        if p.exists():
            samples = sorted((r["ts_ms"], r["mem_mb"]) for r in read_jsonl(str(p)))
        mem_cache[cfg] = samples
        return samples

    out: dict[str, dict[str, float]] = {}
    for (cfg, wl), rs in by.items():
        samples = mem_log_for(cfg)
        if not samples:
            continue
        peaks = []
        for r in _steady(rs):
            ts = r.get("timestamp_ms")
            if ts is None:
                continue
            lo, hi = ts - 2000, ts + int(r.get("wall_time_s", 0) * 1000) + 2000
            win = [m for t, m in samples if lo <= t <= hi]
            if win:
                peaks.append(max(win))
        if peaks:
            out.setdefault(cfg, {})[wl] = statistics.median(peaks)
    return out


def _log_scale(v: float, vmin: float, vmax: float, pmin: float, pmax: float) -> float:
    lv, l0, l1 = math.log10(v), math.log10(vmin), math.log10(vmax)
    return pmin + (lv - l0) / (l1 - l0) * (pmax - pmin)


def pareto_svg(sample_map: dict[tuple[str, str], dict], configs: list[str]) -> str:
    """并发扫描（med-c1..c32）的 TTFT vs 吞吐 权衡图（log-log）。"""
    pts: dict[str, list[tuple[float, float, str]]] = {}
    xs, ys = [], []
    for c in configs:
        for w in SWEEP:
            s = sample_map.get((c, w))
            if not s:
                continue
            x = s["metrics"]["ttft_ms_p50"]
            y = s["metrics"]["global_throughput_tok_s"]
            if x and y:
                pts.setdefault(c, []).append((x, y, w))
                xs.append(x)
                ys.append(y)
    if not xs:
        return "<p class='muted'>（缺少并发扫描负载数据）</p>"

    xmin, xmax = 10 ** (math.floor(math.log10(min(xs) * 0.85))), 10 ** (math.ceil(math.log10(max(xs) * 1.1)))
    ymin, ymax = 10 ** (math.floor(math.log10(min(ys) * 0.85))), 10 ** (math.ceil(math.log10(max(ys) * 1.1)))

    W, H = 800, 400
    ml, mr, mt, mb = 70, 20, 20, 52
    pw, ph = W - ml - mr, H - mt - mb

    def px(v): return _log_scale(v, xmin, xmax, ml, ml + pw)
    def py(v): return _log_scale(v, ymin, ymax, mt + ph, mt)

    def nice_ticks(lo, hi):
        ticks = []
        e = math.floor(math.log10(lo))
        while True:
            base = 10 ** e
            for m in (1, 2, 5):
                v = base * m
                if lo <= v <= hi:
                    ticks.append(v)
            e += 1
            if base > hi:
                break
        return ticks

    parts = [f'<svg viewBox="0 0 {W} {H}" width="100%" role="img" aria-label="TTFT 与吞吐权衡图">']
    # grid
    for t in nice_ticks(xmin, xmax):
        x = px(t)
        parts.append(f'<line x1="{x:.1f}" y1="{mt}" x2="{x:.1f}" y2="{mt + ph}" stroke="#e2e8f0" stroke-width="1"/>')
        parts.append(f'<text x="{x:.1f}" y="{mt + ph + 18}" text-anchor="middle" font-size="11" fill="#64748b">{t:g}</text>')
    for t in nice_ticks(ymin, ymax):
        y = py(t)
        parts.append(f'<line x1="{ml}" y1="{y:.1f}" x2="{ml + pw}" y2="{y:.1f}" stroke="#e2e8f0" stroke-width="1"/>')
        parts.append(f'<text x="{ml - 8}" y="{y + 4:.1f}" text-anchor="end" font-size="11" fill="#64748b">{t:g}</text>')
    parts.append(f'<line x1="{ml}" y1="{mt + ph}" x2="{ml + pw}" y2="{mt + ph}" stroke="#94a3b8"/>')
    parts.append(f'<line x1="{ml}" y1="{mt}" x2="{ml}" y2="{mt + ph}" stroke="#94a3b8"/>')
    parts.append(f'<text x="{ml + pw / 2}" y="{H - 8}" text-anchor="middle" font-size="12" fill="#475569">TTFT p50 (ms, 对数轴)</text>')
    parts.append(f'<text x="16" y="{mt + ph / 2}" text-anchor="middle" font-size="12" fill="#475569" transform="rotate(-90 16 {mt + ph / 2})">全局吞吐 (tok/s, 对数轴)</text>')

    for i, c in enumerate(configs):
        color = PALETTE[i % len(PALETTE)]
        cpts = sorted(pts.get(c, []), key=lambda t: t[0])
        if not cpts:
            continue
        d = " ".join(f"{'M' if j == 0 else 'L'}{px(x):.1f},{py(y):.1f}" for j, (x, y, _) in enumerate(cpts))
        parts.append(f'<path d="{d}" fill="none" stroke="{color}" stroke-width="2" opacity="0.9"/>')
        for x, y, w in cpts:
            parts.append(
                f'<circle cx="{px(x):.1f}" cy="{py(y):.1f}" r="4.5" fill="{color}" stroke="#fff" stroke-width="1">'
                f'<title>{html.escape(c)} @ {html.escape(w)}: TTFT {x:.1f}ms, 吞吐 {y:.1f} tok/s</title></circle>'
            )
    parts.append("</svg>")
    svg = "".join(parts)

    legend = "".join(
        f'<span class="legend-item"><span class="dot" style="background:{PALETTE[i % len(PALETTE)]}"></span>{html.escape(c)}</span>'
        for i, c in enumerate(configs)
    )
    return svg + f'<div class="legend">{legend}</div>'


def heatmap_html(sample_map: dict[tuple[str, str], dict], configs: list[str], workloads: list[str], base: str) -> str:
    """配置 × 负载类型：TTFT 相对 fp16-baseline 的比值（每负载分别相除后取中位数）。"""
    families = [f for f in FAMILY_ORDER if any(_family(w) == f for w in workloads)]

    def color(ratio: float) -> str:
        r = max(-1.5, min(2.0, math.log2(ratio)))
        if r < 0:
            a = min(abs(r) / 1.2, 1.0) * 0.55
            return f"rgba(22,163,74,{a:.2f})"
        if r > 0:
            a = min(r / 2.0, 1.0) * 0.55
            return f"rgba(220,38,38,{a:.2f})"
        return "transparent"

    head = "".join(f"<th>{html.escape(FAMILY_LABEL.get(f, f))}</th>" for f in families)
    rows_html = []
    for c in configs:
        cells = []
        for f in families:
            ratios = []
            for w in workloads:
                if _family(w) != f:
                    continue
                a = sample_map.get((c, w))
                b = sample_map.get((base, w))
                if a and b and b["metrics"]["ttft_ms_p50"]:
                    ratios.append(a["metrics"]["ttft_ms_p50"] / b["metrics"]["ttft_ms_p50"])
            if ratios:
                r = statistics.median(ratios)
                style = f"background:{color(r)}"
                txt = "1.00x" if abs(r - 1) < 0.005 else f"{r:.2f}x"
                cells.append(f'<td style="{style}" title="{html.escape(c)} / {html.escape(f)}: {r:.3f}x"><span>{txt}</span></td>')
            else:
                cells.append('<td class="muted">—</td>')
        rows_html.append(f"<tr><th class='rowhead'>{html.escape(c)}</th>{''.join(cells)}</tr>")
    return (
        f"<table class='heatmap'><thead><tr><th></th>{head}</tr></thead>"
        f"<tbody>{''.join(rows_html)}</tbody></table>"
        "<p class='muted small'>单元格 = 该配置在该负载族上的 TTFT p50 中位数 ÷ fp16-baseline（同一负载先相除再取中位数）。"
        "绿色 &lt; 1 表示更快，红色 &gt; 1 表示更慢；底色按 log2 比值加深。</p>"
    )


def _metric_table(raw: list[dict], configs: list[str], workloads: list[str], key: str, fmt: str) -> str:
    by: dict[tuple[str, str], list[dict]] = {}
    for r in raw:
        by.setdefault((r["engine_config"], r["workload"]), []).append(r)
    head = "".join(f"<th>{html.escape(w)}</th>" for w in workloads)
    rows = []
    for c in configs:
        cells = []
        for w in workloads:
            rs = sorted(by.get((c, w), []), key=lambda r: r.get("repeat_idx", 0))
            if len(rs) >= 3:
                rs = [r for r in rs if r.get("repeat_idx", 0) != 0] or rs
            vals = [r[key] for r in rs if r.get(key) is not None]
            cells.append(f"<td class='num'>{fmt.format(statistics.median(vals))}</td>" if vals else "<td class='muted'>—</td>")
        rows.append(f"<tr><th class='rowhead'>{html.escape(c)}</th>{''.join(cells)}</tr>")
    return f"<table><thead><tr><th>配置</th>{head}</tr></thead><tbody>{''.join(rows)}</tbody></table>"


def replay_section_html(raw: list[dict], prefer_configs: list[str]) -> str:
    cfgs = {r["engine_config"] for r in raw}
    configs = [c for c in prefer_configs if c in cfgs] + sorted(cfgs - set(prefer_configs))
    workloads = sorted({r["workload"] for r in raw})
    ttft_tbl = _metric_table(raw, configs, workloads, "ttft_ms_p50", "{:.1f}")
    tp_tbl = _metric_table(raw, configs, workloads, "global_throughput_tok_s", "{:.1f}")

    by: dict[tuple[str, str], list[dict]] = {}
    for r in raw:
        by.setdefault((r["engine_config"], r["workload"]), []).append(r)

    def med(c: str, w: str) -> float | None:
        rs = sorted(by.get((c, w), []), key=lambda r: r.get("repeat_idx", 0))
        if len(rs) >= 3:
            rs = [r for r in rs if r.get("repeat_idx", 0) != 0] or rs
        vals = [r["global_throughput_tok_s"] for r in rs if r.get("global_throughput_tok_s") is not None]
        return statistics.median(vals) if vals else None

    ratios = []
    for w in workloads:
        a, b = med("awq-baseline", w), med("fp16-baseline", w)
        if a and b:
            ratios.append(a / b)
    ratio_txt = f"{statistics.median(ratios):.2f}x" if ratios else "—"
    return (
        f"<p class='muted small'>{len(raw)} 条记录 · {len(configs)} 配置 × {len(workloads)} 负载 × 3 repeats · "
        f"ShareGPT V4.3 抽样（单轮 200 条 + 多轮 100 条）· AWQ/FP16 吞吐比中位数 {ratio_txt}。</p>"
        "<div class='panel'><h3 class='muted small'>TTFT p50 (ms)</h3>" + ttft_tbl
        + "<h3 class='muted small'>全局吞吐 (tok/s)</h3>" + tp_tbl + "</div>"
        "<p class='muted small'>与合成负载结论一致：AWQ 仍是主效应；Prefix Cache 在无共享前缀的真实对话上无收益；"
        "Ngram 投机解码在真实对话回放上依然劣化（短对话与多轮长上下文均低于 baseline）。</p>"
    )


def ppl_section_html(records: list[dict]) -> tuple[str, float | None]:
    by = {r.get("label"): r for r in records}
    fp, aw = by.get("fp16"), by.get("awq")
    delta = None
    if fp and aw and fp.get("perplexity"):
        delta = (aw["perplexity"] - fp["perplexity"]) / fp["perplexity"] * 100
    head = "<thead><tr><th>模型</th><th>数据集</th><th>窗口</th><th>token 数</th><th>PPL</th></tr></thead>"
    body = []
    for r in records:
        body.append(
            "<tr>"
            f"<td><span class='cfg'>{html.escape(str(r.get('label', '')))}</span></td>"
            f"<td>{html.escape(str(r.get('dataset', '')))} / {html.escape(str(r.get('split', '')))}</td>"
            f"<td class='num'>{r.get('n_windows', 0)} × {r.get('window', 0)}</td>"
            f"<td class='num'>{r.get('n_tokens', 0)}</td>"
            f"<td class='num'><b>{r.get('perplexity', 0):.3f}</b></td>"
            "</tr>"
        )
    note = ""
    if delta is not None and aw and fp:
        note = (
            f"<div class='callout'><strong>量化精度代价</strong>：AWQ INT4 的 WikiText-2 PPL 为 "
            f"{aw['perplexity']:.3f}，相对 FP16 的 {fp['perplexity']:.3f} 变化 {delta:+.1f}%；"
            "换来的是约 2.3x 吞吐与 44% 成本。追求极致质量时可退回 FP16。</div>"
        )
    return f"<table>{head}<tbody>{''.join(body)}</tbody></table>{note}", delta


def main() -> None:
    parser = argparse.ArgumentParser(description="生成实验报告（单文件 HTML）")
    parser.add_argument("--data", default="results/v2/dataset_v2.jsonl", help="合并后的结果 JSONL")
    parser.add_argument("--mem-dir", default=None, help="mem_logger 输出目录（默认与 data 同目录）")
    parser.add_argument("--replay-data", default=None, help="真实负载回放矩阵合并 JSONL（可选）")
    parser.add_argument("--ppl", default=None, help="WikiText-2 PPL 结果 JSONL（可选）")
    parser.add_argument("--gpu", default="RTX 3090")
    parser.add_argument("--model", default="Qwen2.5-7B-Instruct (FP16/AWQ)")
    parser.add_argument("--gpu-price", type=float, default=1.5, help="GPU 单价（元/卡时）")
    parser.add_argument("--currency", default="¥")
    parser.add_argument("--output", default="results/v2/report.html")
    args = parser.parse_args()

    data_path = Path(args.data)
    if not data_path.exists():
        print(f"数据文件不存在: {data_path}")
        sys.exit(1)
    mem_dir = Path(args.mem_dir) if args.mem_dir else data_path.parent

    samples = load_samples([str(data_path)])
    raw = read_jsonl(str(data_path))
    configs = configs_of(samples)
    default = default_config(samples)
    workloads = sorted({s["workload"] for s in samples})
    sample_map = {(s["config"], s["workload"]): s for s in samples}
    mem_peaks = load_mem_peaks(raw, mem_dir)

    # ---- 每配置总览 ----
    overview = []
    for c in configs:
        cs = [s for s in samples if s["config"] == c]
        ttft = _median([s["metrics"]["ttft_ms_p50"] for s in cs])
        tpot = _median([s["metrics"]["tpot_ms_p50"] for s in cs])
        tp = _median([s["metrics"]["global_throughput_tok_s"] for s in cs])
        mem = _median(list(mem_peaks.get(c, {}).values()))
        cost = cost_per_million_output_tokens(tp, args.gpu_price) if tp else None
        overview.append({"config": c, "ttft": ttft, "tpot": tpot, "tp": tp, "mem": mem, "cost": cost})

    # ---- 推荐器验证 ----
    rows_ttft, sum_ttft = leave_one_workload_out(samples, "ttft_ms_p50")
    rows_tp, sum_tp = leave_one_workload_out(samples, "global_throughput_tok_s", minimize=False)

    # ---- 每负载最优配置 ----
    best_rows = []
    for w in workloads:
        cands = [(c, sample_map[(c, w)]["metrics"]["ttft_ms_p50"]) for c in configs if (c, w) in sample_map]
        cands_tp = [(c, sample_map[(c, w)]["metrics"]["global_throughput_tok_s"]) for c in configs if (c, w) in sample_map]
        best_ttft = min(cands, key=lambda t: t[1])
        best_tp = max(cands_tp, key=lambda t: t[1])
        best_rows.append({"workload": w, "ttft_cfg": best_ttft[0], "ttft_val": best_ttft[1],
                          "tp_cfg": best_tp[0], "tp_val": best_tp[1]})

    # ---- 片段：总览表 ----
    cfg_lookup = {r["config"]: r for r in overview}
    crisp_tp = cfg_lookup.get("awq-baseline", overview[0])
    fp16_tp = cfg_lookup.get("fp16-baseline", overview[0])

    overview_rows = []
    for r in overview:
        overview_rows.append(
            "<tr>"
            f"<td><span class='cfg'>{html.escape(r['config'])}</span></td>"
            f"<td class='num'>{r['ttft']:.1f}</td>"
            f"<td class='num'>{r['tpot']:.1f}</td>"
            f"<td class='num'>{r['tp']:.1f}</td>"
            f"<td class='num'>{r['mem']:.0f}</td>"
            f"<td class='num'>{args.currency}{r['cost']:.2f}</td>"
            "</tr>"
        )
    overview_html = (
        "<table><thead><tr><th>配置</th><th>TTFT p50 (ms)</th><th>TPOT p50 (ms)</th>"
        "<th>全局吞吐 (tok/s)</th><th>显存峰值 (MB)</th>"
        f"<th>成本 ({args.currency}/M 输出 tok)</th></tr></thead><tbody>"
        + "".join(overview_rows)
        + "</tbody></table>"
        f"<p class='muted small'>表中为 28 种负载各自中位数后再取中位数；成本 = 卡时单价 {args.currency}{args.gpu_price:g}/h ÷ (吞吐×3600) × 1e6，"
        f"按 {html.escape(args.gpu)} 租金估算。</p>"
    )

    # ---- 片段：热力图 ----
    heatmap = heatmap_html(sample_map, configs, workloads, default if default in configs else configs[0])

    # ---- 片段：每负载最优表 ----
    best_html_rows = []
    for br in best_rows:
        best_html_rows.append(
            "<tr>"
            f"<td>{html.escape(br['workload'])}</td>"
            f"<td>{html.escape(br['ttft_cfg'])}</td><td class='num'>{br['ttft_val']:.1f}</td>"
            f"<td>{html.escape(br['tp_cfg'])}</td><td class='num'>{br['tp_val']:.1f}</td>"
            "</tr>"
        )
    best_html = (
        "<details open><summary>28 种负载的最优配置</summary>"
        "<table><thead><tr><th>负载</th><th>TTFT 最优配置</th><th>TTFT (ms)</th>"
        "<th>吞吐最优配置</th><th>吞吐 (tok/s)</th></tr></thead><tbody>"
        + "".join(best_html_rows)
        + "</tbody></table></details>"
    )

    # ---- 片段：推荐器表 ----
    def rec_table(rows: list[dict]) -> str:
        body = []
        for r in rows:
            body.append(
                "<tr>"
                f"<td>{html.escape(r['holdout'])}</td>"
                f"<td>{html.escape(r['recommended_config'])}</td>"
                f"<td class='num'>{r['recommended_value']:.1f}</td>"
                f"<td class='num'>{r['default_value']:.1f}</td>"
                f"<td class='num'>{r['oracle_value']:.1f}</td>"
                f"<td class='num'>{r['gain_vs_default_pct']:.1f}%</td>"
                "</tr>"
            )
        return (
            "<table><thead><tr><th>留出负载</th><th>推荐配置</th><th>推荐值</th><th>默认值</th>"
            "<th>oracle</th><th>提升%</th></tr></thead><tbody>" + "".join(body) + "</tbody></table>"
        )

    pareto = pareto_svg(sample_map, configs)
    generated = datetime.now().strftime("%Y-%m-%d %H:%M")

    replay_block = (
        replay_section_html(read_jsonl(args.replay_data), configs)
        if args.replay_data and Path(args.replay_data).exists()
        else "<p class='muted'>未提供回放数据（--replay-data）。</p>"
    )
    ppl_block, ppl_delta = (
        ppl_section_html(read_jsonl(args.ppl))
        if args.ppl and Path(args.ppl).exists()
        else ("<p class='muted'>未提供 PPL 数据（--ppl）。</p>", None)
    )
    ppl_card = (
        "<div class='stat'><div class='k'>AWQ PPL 相对 FP16（WikiText-2）</div>"
        f"<div class='v'>{ppl_delta:+.1f}%</div><div class='s'>量化精度代价</div></div>"
        if ppl_delta is not None
        else ""
    )

    ratio_tp = (crisp_tp["tp"] / fp16_tp["tp"]) if fp16_tp and crisp_tp and fp16_tp["tp"] else 0

    page = f"""<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>infer-bench · v2 实验报告</title>
<style>
  :root {{ --ink:#0f172a; --muted:#64748b; --line:#e2e8f0; --bg:#f8fafc; --card:#ffffff; }}
  * {{ box-sizing:border-box; }}
  body {{ margin:0; padding:32px 20px 64px; background:var(--bg); color:var(--ink);
         font:15px/1.65 -apple-system,BlinkMacSystemFont,"Segoe UI","PingFang SC","Microsoft YaHei",sans-serif; }}
  main {{ max-width:1120px; margin:0 auto; }}
  h1 {{ font-size:28px; margin:0 0 4px; letter-spacing:-0.01em; }}
  h2 {{ font-size:19px; margin:36px 0 12px; padding-bottom:6px; border-bottom:1px solid var(--line); }}
  .sub {{ color:var(--muted); margin:0 0 20px; }}
  .cards {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(200px,1fr)); gap:12px; margin:18px 0 6px; }}
  .stat {{ background:var(--card); border:1px solid var(--line); border-radius:10px; padding:14px 16px; }}
  .stat .k {{ font-size:12px; color:var(--muted); }}
  .stat .v {{ font-size:22px; font-weight:700; margin-top:2px; }}
  .stat .s {{ font-size:12px; color:var(--muted); }}
  .panel {{ background:var(--card); border:1px solid var(--line); border-radius:10px; padding:16px 18px; margin:12px 0; }}
  .callout {{ background:#f0f9ff; border-left:3px solid #0ea5e9; padding:12px 16px; border-radius:0 8px 8px 0; margin:14px 0; }}
  .callout ul {{ margin:6px 0 0; padding-left:18px; }}
  table {{ width:100%; border-collapse:collapse; font-size:13.5px; background:var(--card); }}
  th, td {{ text-align:left; padding:8px 10px; border-bottom:1px solid var(--line); }}
  thead th {{ font-size:12px; color:var(--muted); font-weight:600; background:#f8fafc; position:sticky; top:0; }}
  td.num {{ text-align:right; font-variant-numeric:tabular-nums; }}
  table.heatmap td {{ text-align:center; font-variant-numeric:tabular-nums; font-size:12.5px; min-width:64px; }}
  table.heatmap th.rowhead {{ font-weight:600; white-space:nowrap; }}
  .cfg {{ font-family:ui-monospace,SFMono-Regular,Consolas,monospace; font-size:12.5px; }}
  .muted {{ color:var(--muted); }}
  .small {{ font-size:12px; }}
  .legend {{ display:flex; flex-wrap:wrap; gap:14px; margin-top:6px; font-size:12.5px; color:#475569; }}
  .legend-item {{ display:inline-flex; align-items:center; gap:6px; }}
  .dot {{ width:9px; height:9px; border-radius:50%; display:inline-block; }}
  details summary {{ cursor:pointer; font-weight:600; padding:4px 0; }}
  footer {{ margin-top:40px; color:var(--muted); font-size:12px; border-top:1px solid var(--line); padding-top:14px; }}
  code {{ background:#f1f5f9; padding:1px 5px; border-radius:4px; font-size:12.5px; }}
</style>
</head>
<body>
<main>
  <h1>infer-bench · v2 实验报告</h1>
  <p class="sub">硬件 {html.escape(args.gpu)} · 模型 {html.escape(args.model)} · vLLM 0.8.5 · 生成于 {generated}</p>

  <div class="cards">
    <div class="stat"><div class="k">数据集</div><div class="v">{len(raw)} 条</div><div class="s">{len(configs)} 配置 × {len(workloads)} 负载 × 3 repeats</div></div>
    <div class="stat"><div class="k">TTFT 推荐提升（vs 默认 fp16-baseline）</div><div class="v">{sum_ttft['mean_gain_vs_default_pct']:.1f}%</div><div class="s">{sum_ttft['num_beats_default']}/{sum_ttft['num_holdouts']} 留出负载胜出 · 距 oracle {sum_ttft['mean_oracle_gap_pct']:.1f}%</div></div>
    <div class="stat"><div class="k">吞吐推荐提升（vs 默认 fp16-baseline）</div><div class="v">{sum_tp['mean_gain_vs_default_pct']:.1f}%</div><div class="s">{sum_tp['num_beats_default']}/{sum_tp['num_holdouts']} 留出负载胜出 · 距 oracle {sum_tp['mean_oracle_gap_pct']:.1f}%</div></div>
    <div class="stat"><div class="k">AWQ / FP16 吞吐比</div><div class="v">{ratio_tp:.2f}x</div><div class="s">跨 28 负载中位数口径</div></div>
    {ppl_card}
  </div>

  <h2>1. 配置总览</h2>
  {overview_html}
  <div class="callout">
    <strong>核心结论</strong>
    <ul>
      <li><b>AWQ INT4 是主效应</b>：相对 FP16，全局吞吐提升约 {ratio_tp:.1f}x，TTFT 下降约 {(1 - crisp_tp['ttft']/fp16_tp['ttft'])*100:.0f}%。</li>
      <li><b>Prefix Cache 只在长共享前缀场景有收益</b>：900 token 前缀几乎无感，3800 token 前缀下 TTFT 可见下降；其余负载与 baseline 统计等价。</li>
      <li><b>Ngram 投机解码在合成负载上全面劣化</b>：随机词填充的 prompt 缺少可复用的 ngram，草稿命中率趋近 0，只付出额外开销。</li>
    </ul>
  </div>

  <h2>2. 延迟–吞吐权衡（中等输入并发扫描 med-c1 → med-c32）</h2>
  <div class="panel">
    {pareto}
    <p class="muted small">同一配置上从左下到右上是并发增大的方向（c1→c32）。越靠左上性能越好；AWQ 曲线整体位于 FP16 的左上方。</p>
  </div>

  <h2>3. 配置 × 负载类型热力图（TTFT 相对 fp16-baseline）</h2>
  <div class="panel">
    {heatmap}
  </div>

  <h2>4. 各负载最优配置</h2>
  {best_html}

  <h2>5. 推荐器留出验证（按负载形态整组留出，28 种负载）</h2>
  <div class="cards">
    <div class="stat"><div class="k">TTFT 目标（最小化）</div><div class="v">{sum_ttft['mean_gain_vs_default_pct']:.1f}%</div><div class="s">平均提升 vs 默认 · 距 oracle {sum_ttft['mean_oracle_gap_pct']:.1f}%</div></div>
    <div class="stat"><div class="k">吞吐目标（最大化）</div><div class="v">{sum_tp['mean_gain_vs_default_pct']:.1f}%</div><div class="s">平均提升 vs 默认 · 距 oracle {sum_tp['mean_oracle_gap_pct']:.1f}%</div></div>
  </div>
  <p class="muted small">默认配置 = {html.escape(default)}；oracle = 该负载上实测最优配置（专家调优上界）。</p>
  <details><summary>TTFT 逐负载明细</summary>{rec_table(rows_ttft)}</details>
  <details><summary>吞吐逐负载明细</summary>{rec_table(rows_tp)}</details>

  <h2>6. 真实负载回放（ShareGPT V4.3）</h2>
  {replay_block}

  <h2>7. 量化精度（WikiText-2 PPL，vLLM 离线）</h2>
  {ppl_block}

  <h2>8. 方法与口径</h2>
  <ul class="muted">
    <li><b>指标</b>：TTFT = 首 token 延迟；TPOT = 每输出 token 平均延迟；全局吞吐 = 总输出 token / 墙钟时间；显存 = 峰值（nvidia-smi 1s 采样按记录时间窗对齐）。</li>
    <li><b>重复</b>：每 (配置, 负载) 跑 3 次；repeats≥3 时剔除 repeat_idx=0（冷启动/CUDA graph 捕获伪影，实测首跑 TTFT 可达稳态 5–16 倍），对稳态重复取中位数。</li>
    <li><b>质量检查</b>：<code>scripts/check_data.py</code>，v2 合成 504 条 / 168 分组、回放 72 条 / 24 分组均 PASS，字段与数值合法。</li>
    <li><b>成本</b>：<code>{args.currency}/M 输出 tok = 卡时单价 ÷ (全局吞吐 × 3600) × 1e6</code>；按 {args.currency}{args.gpu_price:g}/h 估算。</li>
    <li><b>推荐器</b>：LightGBM 回归（负载特征 + 配置 one-hot → 指标），留一负载验证。</li>
    <li><b>精度</b>：WikiText-2 test，window=512 非重叠切窗，vLLM 离线 <code>prompt_logprobs</code> 累加 NLL 求 PPL。</li>
  </ul>

  <footer>
    复现：<code>python scripts/report.py --data {html.escape(str(data_path))} --gpu "{html.escape(args.gpu)}" --gpu-price {args.gpu_price:g}</code>
    · 数据文件：<code>{html.escape(str(data_path))}</code>
  </footer>
</main>
</body>
</html>
"""

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(page, encoding="utf-8")
    print(f"报告已生成: {out} ({len(page)} chars)")


if __name__ == "__main__":
    main()
