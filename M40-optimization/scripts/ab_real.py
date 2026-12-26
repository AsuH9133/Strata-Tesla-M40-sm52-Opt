"""A/B with realistic (non-degenerate) long-context text.

ab_long.py repeats one segment, which drops the draft acceptance rate to ~60%
while real conversations hold 90%+. This feeds varied prose at a similar length.

Usage: python ab_real.py trial_name key=val [key=val ...]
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
LOG = ROOT / "ab_real_server.log"
CTL = pathlib.Path(r"D:\Program Files\Strata-M40\control")
PY = CTL / "python" / "python.exe"
SERVER = CTL / "serve" / "server.py"
RESULTS = ROOT / "M40-optimization" / "bench-results" / "ab_real_results.csv"
MODEL = "qwen4-35b-a3b-swift-heretic-iq3_s"

_TOPICS = [
    "在编译器设计中，寄存器分配把无限多的虚拟寄存器映射到有限的物理寄存器上，图着色是经典解法，"
    "但现代编译器更常用线性扫描，因为它能在一次遍历里给出接近最优的结果，并且容易与指令调度融合。",
    "分布式数据库的一致性模型决定了系统在网络分区期间如何取舍。强一致会让写操作在少数派分区上直接失败，"
    "而最终一致则允许继续写入，代价是读到的可能是旧值，需要应用层自己处理冲突合并。",
    "操作系统的页面回收在内存紧张时按照近似最近最少使用算法挑选冷页。时钟算法用引用位近似访问时间，"
    "以很低的开销逼近 LRU 的效果，因此被主流内核采用，再配合分层回收避免全局扫描。",
    "神经网络的量化把权重从浮点压缩到低位宽整数。训练后量化直接统计激活分布来定标，"
    "量化感知训练则在反向传播里模拟舍入误差，通常能在更低的位宽下保住精度。",
    "网络协议栈的拥塞控制通过丢包或延迟信号判断链路容量。慢启动阶段指数增长窗口，"
    "进入拥塞避免后改为线性增长，一旦检测到丢包就乘性减小窗口，从而在吞吐与排队延迟之间取平衡。",
    "垃圾回收器的分代假说认为大多数对象朝生夕死。因此新生代用复制算法，只扫描存活对象，"
    "老年代用标记整理或标记清除，配合写屏障记录跨代引用，避免每次都做全堆扫描。",
    "存储引擎的预写日志保证崩溃后的一致性。修改先顺序追加到日志并落盘，再应用到数据页，"
    "恢复时重放日志即可重建状态。组提交把多次刷盘合并成一次，显著提升高并发下的写入吞吐。",
    "梯度下降的动量项累积历史梯度的指数移动平均，在峡谷地形上能抑制震荡并加速沿平坦方向前进，"
    "而自适应学习率方法进一步按参数维度缩放步长，让稀疏特征获得更大的更新。",
    "微服务架构把单体拆成独立部署的单元，带来团队自治和弹性伸缩，但也引入了网络调用、"
    "分布式事务和观测性上的复杂度。服务网格把重试、熔断和加密下沉到代理层，减轻业务代码负担。",
    "缓存穿透指查询一个数据库里不存在的键，导致每次都打到存储层。布隆过滤器用极少的内存"
    "判断元素是否可能存在，能拦下绝大多数无效查询，误判率随位数组大小和哈希函数数量可调。",
]
QUESTION = "\n\n以上是若干技术笔记。请用三句话概括其中关于性能优化的共同思路。"
PROMPT = "\n".join(f"【第 {i+1} 条】{t}" for i, t in enumerate(_TOPICS * int(os.environ.get("AB_REPEAT", "9")))) + QUESTION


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
    tmp = ROOT / "ab_real_config_active.json"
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
