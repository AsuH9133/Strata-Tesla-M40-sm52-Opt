"""Long-context A/B for the Swift-Heretic config.

The short-prompt ab_test.py cannot see KV streaming cost. This sends one long
prompt (AB_REPEAT segments) so the context passes --kv-resident, then reports
the median decode speed of the runs after the first (the first pays the prefill).

Usage: python ab_long.py trial_name key=val [key=val ...]
"""
import csv
import json
import os
import pathlib
import statistics
import subprocess
import sys
import time
import urllib.request

ROOT = pathlib.Path(r"D:\VibeCoding\Strata-Tesla-M40-sm52")
CFG = ROOT / (os.environ.get("AB_CONFIG") or
              "M40-optimization/configs/strata-swift-heretic-iq3_s-speedopt.json")
LOG = ROOT / "ab_long_server.log"
CTL = pathlib.Path(r"D:\Program Files\Strata-M40\control")
PY = CTL / "python" / "python.exe"
SERVER = CTL / "serve" / "server.py"
RESULTS = ROOT / "M40-optimization" / "bench-results" / "ab_long_results.csv"
MODEL = "qwen4-35b-a3b-swift-heretic-iq3_s"

_SEG = (
    "人工智能正在深刻重塑软件开发的每一个环节。在需求分析阶段，智能助手能够快速梳理用户故事、"
    "识别隐含需求并生成结构化的规格说明，让产品经理与工程师之间的沟通成本大幅降低。"
    "在代码生成方面，基于大规模语料训练的模型可以根据自然语言描述直接产出函数、类乃至完整模块，"
    "同时遵循项目既有的编码规范与设计模式，使开发者得以把精力集中在架构决策和业务本质上。"
    "调试环节同样受益显著：模型能够阅读堆栈轨迹、定位异常根因，甚至给出可执行的修复补丁，"
    "从而将平均故障恢复时间压缩到原来的几分之一。在测试领域，智能系统可以自动推导边界条件、"
    "生成高覆盖率的单元测试与属性测试，并针对历史缺陷回归构造专门的测试用例。"
    "此外在文档撰写、代码审查、性能优化和跨平台迁移中，人机协作都展现出前所未有的效率提升。"
)
REPEAT = int(os.environ.get("AB_REPEAT", "400"))
PROMPT = _SEG * REPEAT + "\n\n请用三句话总结上文的核心观点。"


def build_config(overrides):
    cfg = json.loads(CFG.read_text(encoding="utf-8"))
    env = dict(cfg.get("env", {}))
    args = list(cfg["args"])
    for k, v in overrides.items():
        if k.startswith("STRATA_"):
            if v in (None, "DEL"):
                env.pop(k, None)
            else:
                env[k] = str(v)
        elif k.startswith("cfg:"):
            # serve reads qwen4_mtp_spec with isinstance(..., int): a string falls back to the default
            cfg[k[4:]] = int(v) if str(v).lstrip("-").isdigit() else v
        elif k.startswith("flag:"):
            if k[5:] not in args:
                args.append(k[5:])
        elif k.startswith("arg:"):
            flag = k[4:]
            if flag in args:
                args[args.index(flag) + 1] = str(v)
            else:
                args += [flag, str(v)]
    cfg["env"] = env
    cfg["args"] = args
    tmp = ROOT / "ab_long_config_active.json"
    tmp.write_text(json.dumps(cfg, ensure_ascii=False, indent=2), encoding="utf-8")
    return tmp


def wait_ready(log, proc, timeout=300):
    end = time.time() + timeout
    while time.time() < end:
        if proc.poll() is not None:
            return False, "proc exited"
        try:
            txt = log.read_text(encoding="utf-8", errors="ignore")
        except Exception:
            txt = ""
        if "ready: http" in txt:
            return True, ""
        if "Traceback" in txt or "no GPU kernels" in txt.lower():
            return False, txt[-800:]
        time.sleep(1)
    return False, "timeout"


def one():
    body = json.dumps({
        "model": MODEL,
        "messages": [{"role": "user", "content": PROMPT}],
        "max_tokens": 200, "reasoning_effort": "none", "temperature": 0,
    }).encode()
    req = urllib.request.Request("http://127.0.0.1:8080/v1/chat/completions",
                                 data=body, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=1200) as r:
        t = json.load(r)["timings"]
    return (t["predicted_per_second"], t["prompt_per_second"],
            t.get("draft_n_accepted", 0), t.get("draft_n", 0), t["prompt_n"])


def main():
    name = sys.argv[1]
    overrides = {}
    for a in sys.argv[2:]:
        if "=" in a:
            k, v = a.split("=", 1)
            overrides[k] = v
        else:
            overrides[a] = "1"
    cfg_path = build_config(overrides)
    if LOG.exists():
        LOG.unlink()
    cmd = [str(PY), str(SERVER), "--engine", "strata", "--config", str(cfg_path), "--port", "8080"]
    with LOG.open("w", encoding="utf-8") as lf:
        proc = subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT, cwd=str(CTL))
        try:
            ok, why = wait_ready(LOG, proc)
            if not ok:
                print(f"{name}: FAILED to start: {why}")
                return
            rows = []
            for i in range(4):
                try:
                    r = one()
                    rows.append(r)
                    print(f"  run {i+1}: decode={r[0]:.1f} prompt={r[1]:.1f} n={r[4]} draft={r[2]}/{r[3]}", flush=True)
                except Exception as e:
                    print(f"  run {i+1}: ERROR {e}", flush=True)
            if len(rows) < 2:
                print(f"{name}: not enough runs")
                return
            steady = rows[1:]
            decode = round(statistics.median(x[0] for x in steady), 2)
            prompt = round(statistics.median(x[1] for x in steady), 2)
            acc = sum(x[2] for x in steady)
            draft = sum(x[3] for x in steady)
            rate = round(acc / draft * 100, 1) if draft else 0
            pn = int(statistics.median(x[4] for x in steady))
            print(f"{name}: prompt_n={pn} decode={decode} prompt={prompt} draft={acc}/{draft} ({rate}%)")
            with RESULTS.open("a", newline="", encoding="utf-8") as f:
                w = csv.writer(f)
                if RESULTS.stat().st_size == 0:
                    w.writerow(["name", "prompt_n", "decode_tps", "prompt_tps",
                                "draft_acc", "draft_n", "draft_rate", "overrides"])
                w.writerow([name, pn, decode, prompt, acc, draft, rate, json.dumps(overrides)])
        finally:
            subprocess.run(["taskkill", "/F", "/T", "/PID", str(proc.pid)], capture_output=True)
            time.sleep(3)


if __name__ == "__main__":
    main()
