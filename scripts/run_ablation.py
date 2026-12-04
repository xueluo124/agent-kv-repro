#!/usr/bin/env python3
"""控制变量评测（开销 vs 成效）调度器 —— 在服务器容器内运行。
8 张卡并行跑 (method, budget, dataset) 组合，动态槽位调度，断点续跑。
"""
import subprocess, os, time, json, sys

ROCKET = "/workspace/rocketkv"
PY = "/workspace/venv_rocketkv/bin/python"
OUT_ROOT = "/workspace/rocketkv/output_ablation"
LOG_DIR = "/workspace/rocketkv/ablation_logs"
MANIFEST = "/workspace/rocketkv/ablation_manifest.json"
NGPU = 8

DATASETS = ["narrativeqa", "qasper", "multifieldqa_en", "hotpotqa", "2wikimqa", "musique",
            "gov_report", "qmsum", "multi_news", "trec", "triviaqa", "samsum",
            "passage_retrieval_en", "passage_count", "lcc", "repobench-p"]

# 方法 × budget 矩阵：baseline(full) + topk/rocket 各 4 档 budget
METHODS = [("baseline", None)]
for m in ["topk", "rocket"]:
    for b in [512, 1024, 2048, 4096]:
        METHODS.append((m, b))


def build_jobs():
    jobs = []
    for m, b in METHODS:
        for ds in DATASETS:
            jobs.append({"method": m, "budget": b, "ds": ds})
    return jobs


def make_cmd(job):
    ds, m, b = job["ds"], job["method"], job["budget"]
    bkey = b if b else "full"
    desc = f"ablation_{m}_{bkey}_{ds}"
    common = ["--exp_desc", desc,
              "--pipeline_config_dir", "config/pipeline_config/longbench/llama3.1-8b-instruct.json",
              "--eval_config_dir", f"config/eval_config/longbench/{ds}.json"]
    if m == "baseline":
        out = f"{OUT_ROOT}/longbench/baseline/llama3.1-8b-instruct/{ds}/"
        argv = [PY, "pipeline/baseline/main.py", "--method", "baseline"] + common + ["--output_folder_dir", out]
        env = {"PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"}
    else:
        out = f"{OUT_ROOT}/longbench/{m}/{b}/llama3.1-8b-instruct/{ds}/"
        argv = [PY, "pipeline/inf_stream_llm/main.py", "--method", m, "--token_budget", str(b)] + common + ["--output_folder_dir", out]
        env = {}
    log = f"{LOG_DIR}/{m}_{bkey}_{ds}.log"
    return argv, env, log


def main():
    os.makedirs(LOG_DIR, exist_ok=True)
    jobs = build_jobs()

    results = {}
    if os.path.exists(MANIFEST):
        try:
            with open(MANIFEST) as f:
                results = json.load(f).get("results", {})
        except Exception:
            results = {}

    def key_of(j):
        return f"{j['method']}_{j['budget']}_{j['ds']}"

    todo = [j for j in jobs if key_of(j) not in results]
    print(f"total={len(jobs)} done={len(results)} todo={len(todo)}", flush=True)

    running = {}
    free_gpus = list(range(NGPU))
    idx = 0

    def save():
        with open(MANIFEST, "w") as f:
            json.dump({"results": results}, f)

    while idx < len(todo) or running:
        while idx < len(todo) and free_gpus:
            job = todo[idx]; idx += 1
            gpu = free_gpus.pop(0)
            key = key_of(job)
            argv, env, log = make_cmd(job)
            full_env = os.environ.copy()
            full_env.update(env)
            full_env["CUDA_VISIBLE_DEVICES"] = str(gpu)
            full_env["HF_ENDPOINT"] = "https://hf-mirror.com"
            lf = open(log, "w")
            proc = subprocess.Popen(argv, cwd=ROCKET, env=full_env, stdout=lf, stderr=subprocess.STDOUT)
            running[key] = (proc, gpu, lf)
            print(f"[launch] gpu{gpu} {key}", flush=True)

        time.sleep(10)
        finished = []
        for key, (proc, gpu, lf) in running.items():
            rc = proc.poll()
            if rc is not None:
                lf.close()
                results[key] = "ok" if rc == 0 else f"fail_{rc}"
                finished.append(key)
                free_gpus.append(gpu)
                print(f"[done] gpu{gpu} {key} rc={rc}", flush=True)
        for key in finished:
            del running[key]
        if finished:
            save()

    save()
    print("ALL_DONE", flush=True)


if __name__ == "__main__":
    main()
