#!/usr/bin/env python3
"""聚合「控制变量评测（开销 vs 成效）」结果（修正版）。
- LB_avg_15：标准 LongBench 平均（16 数据集排除 passage_count，15 个英文数据集）。
- LB_avg_13：公平对比平均（再排除 topk 因 OOM 缺失的 narrativeqa/gov_report）。
- 开销：峰值显存 max_peak_gb、总延迟 total_latency_s、decode 吞吐 tok/s、压缩率 ratio。
"""
import os, json, csv

OUT_ROOT = "/workspace/rocketkv/output_ablation"
DATASETS = ["narrativeqa", "qasper", "multifieldqa_en", "hotpotqa", "2wikimqa", "musique",
            "gov_report", "qmsum", "multi_news", "trec", "triviaqa", "samsum",
            "passage_retrieval_en", "passage_count", "lcc", "repobench-p"]
SCORED_15 = [d for d in DATASETS if d != "passage_count"]
SCORED_13 = [d for d in SCORED_15 if d not in ("narrativeqa", "gov_report")]

METHODS = [("baseline", "full")] + [(m, str(b)) for m in ["topk", "rocket"] for b in [512, 1024, 2048, 4096]]


def dataset_dir(method, budget, ds):
    if method == "baseline":
        return f"{OUT_ROOT}/longbench/baseline/llama3.1-8b-instruct/{ds}"
    return f"{OUT_ROOT}/longbench/{method}/{budget}/llama3.1-8b-instruct/{ds}"


def metrics_path(method, budget, ds):
    d = dataset_dir(method, budget, ds)
    if method == "baseline":
        return f"{d}/metrics_baseline_{ds}.json"
    return f"{d}/metrics_{method}_{ds}_budget_{budget}.json"


def load_score(ds_dir):
    p = os.path.join(ds_dir, "output_config.json")
    if not os.path.isfile(p):
        return None, None
    try:
        with open(p) as f:
            cfg = json.load(f)
    except Exception:
        return None, None
    pr = cfg.get("eval_results", {}).get("processed_results", {})
    score = list(pr.values())[0] if pr and isinstance(pr, dict) else None
    peak = cfg.get("management", {}).get("peak_mem_gb")
    return score, peak


def load_metrics(path):
    if not os.path.isfile(path):
        return {}
    try:
        with open(path) as f:
            rows = json.load(f)
    except Exception:
        return {}
    if not rows:
        return {}
    def s(k):
        return sum(r.get(k) or 0.0 for r in rows)
    def avg(k):
        vals = [r.get(k) for r in rows if r.get(k) is not None]
        return sum(vals) / len(vals) if vals else 0.0
    return {
        "prefill_s": s("prefill_time_s"),
        "decode_s": s("decode_time_s"),
        "total_s": s("total_time_s"),
        "n_decode_tokens": s("n_decode_tokens"),
        "avg_input_len": avg("input_len"),
        "max_peak_gb": max(r.get("peak_mem_gb") or 0.0 for r in rows),
    }


def main():
    detail = []
    overview = []
    for method, budget in METHODS:
        scores = {}
        prefill = decode = total = n_tok = 0.0
        max_peak = 0.0
        input_len_sum = 0.0
        for ds in DATASETS:
            d = dataset_dir(method, budget, ds)
            score, cfg_peak = load_score(d)
            m = load_metrics(metrics_path(method, budget, ds))
            scores[ds] = score
            prefill += m.get("prefill_s", 0.0)
            decode += m.get("decode_s", 0.0)
            total += m.get("total_s", 0.0)
            n_tok += m.get("n_decode_tokens", 0)
            input_len_sum += m.get("avg_input_len", 0.0)
            max_peak = max(max_peak, m.get("max_peak_gb", 0.0), cfg_peak or 0.0)
            detail.append({
                "method": method, "budget": budget, "dataset": ds,
                "score": score, "prefill_s": round(m.get("prefill_s", 0.0), 1),
                "decode_s": round(m.get("decode_s", 0.0), 1),
                "total_s": round(m.get("total_s", 0.0), 1),
                "avg_input_len": round(m.get("avg_input_len", 0.0), 0),
                "cfg_peak_gb": cfg_peak,
            })

        def avg_over(dslist):
            vals = [scores[d] for d in dslist if scores.get(d) is not None]
            return round(sum(vals) / len(vals), 2) if vals else None

        budget_num = None if budget == "full" else int(budget)
        ratio = 1.0 if budget_num is None else round(input_len_sum / len(DATASETS) / budget_num, 2)
        lat = total if method == "baseline" else prefill + decode
        overview.append({
            "method": method, "budget": budget,
            "LB_avg_15": avg_over(SCORED_15), "n_15": len([d for d in SCORED_15 if scores.get(d) is not None]),
            "LB_avg_13": avg_over(SCORED_13), "n_13": len([d for d in SCORED_13 if scores.get(d) is not None]),
            "max_peak_gb": round(max_peak, 2),
            "total_latency_s": round(lat, 1),
            "decode_tok_per_s": round(n_tok / decode, 1) if decode > 0 else None,
            "ratio": ratio,
        })

    with open(f"{OUT_ROOT}/ablation_detail.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(detail[0].keys()))
        w.writeheader(); w.writerows(detail)
    with open(f"{OUT_ROOT}/ablation_overview.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(overview[0].keys()))
        w.writeheader(); w.writerows(overview)

    print("========== 开销 vs 成效 总览 ==========")
    print(f"{'method':8}{'budget':7}{'LB15':>7}{'LB13':>7}{'peakGB':>8}{'latency_s':>11}{'tok/s':>7}{'ratio':>6}")
    for r in overview:
        print(f"{r['method']:8}{r['budget']:7}{str(r['LB_avg_15']):>7}{str(r['LB_avg_13']):>7}"
              f"{r['max_peak_gb']:>8}{r['total_latency_s']:>11}{str(r['decode_tok_per_s']):>7}{r['ratio']:>6}")
    print("\nLB15=标准15数据集平均(除passage_count)；LB13=公平13数据集(再除topk OOM的narrativeqa/gov_report)")
    print(f"已写 {OUT_ROOT}/ablation_overview.csv 和 ablation_detail.csv")


if __name__ == "__main__":
    main()
