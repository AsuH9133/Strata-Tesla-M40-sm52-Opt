import copy
import ctypes
import json
import os
import pathlib
import re
import socket
import statistics
import subprocess
import sys
import time
import urllib.request

HERE = pathlib.Path(__file__).resolve().parent
M40 = HERE.parent
BASE_CFG = M40 / "configs" / "strata-swift-heretic-iq3_s-speedopt.json"
RESULTS = M40 / "bench-results" / "tune_results.jsonl"
TMP_DIR = M40 / "bench-results" / "ab_tune_tmp"
LOG_DIR = M40 / "logs"
CTL = pathlib.Path(r"D:\Program Files\Strata-M40\control")
PY = CTL / "python" / "python.exe"
SERVER = CTL / "serve" / "server.py"

_TOPICS = [
    "在编译器设计中，寄存器分配把无限多的虚拟寄存器映射到有限的物理寄存器上，图着色是经典解法，但现代编译器更常用线性扫描，因为它能在一次遍历里给出接近最优的结果，并且容易与指令调度融合。例如当活跃变量超过可用寄存器数量时，溢出代码的放置位置会显著影响循环展开后的最终性能。",
    "分布式数据库的一致性模型决定了系统在网络分区期间如何取舍。强一致会让写操作在少数派分区上直接失败，而最终一致则允许继续写入，代价是读到的可能是旧值，需要应用层自己处理冲突合并。工程实践里常用向量时钟或者混合逻辑时钟来追踪因果顺序，减少不必要的回滚。",
    "操作系统的页面回收在内存紧张时按照近似最近最少使用算法挑选冷页。时钟算法用引用位近似访问时间，以很低的开销逼近 LRU 的效果，因此被主流内核采用，再配合分层回收避免全局扫描。如果匿名页与文件映射页比例失衡，回收器还需要调整扫描优先级防止抖动。",
    "神经网络的量化把权重从浮点压缩到低位宽整数。训练后量化直接统计激活分布来定标，量化感知训练则在反向传播里模拟舍入误差，通常能在更低的位宽下保住精度。分组量化通过减小每组共享缩放因子的元素数量来降低异常值带来的截断误差，代价是额外的元数据开销。",
    "网络协议栈的拥塞控制通过丢包或延迟信号判断链路容量。慢启动阶段指数增长窗口，进入拥塞避免后改为线性增长，一旦检测到丢包就乘性减小窗口，从而在吞吐与排队延迟之间取平衡。基于时延的算法如 BBR 会主动测量瓶颈带宽和往返传播时延，避免填满缓冲区造成排队。",
    "垃圾回收器的分代假说认为大多数对象朝生夕死。因此新生代用复制算法，只扫描存活对象，老年代用标记整理或标记清除，配合写屏障记录跨代引用，避免每次都做全堆扫描。并发标记阶段需要处理浮动垃圾，通常依靠下一次回收周期清理，而不是强行阻塞所有应用线程。",
    "存储引擎的预写日志保证崩溃后的一致性。修改先顺序追加到日志并落盘，再应用到数据页，恢复时重放日志即可重建状态。组提交把多次刷盘合并成一次，显著提升高并发下的写入吞吐。Checkpoint 则定期把脏页刷回磁盘并截断旧日志，控制崩溃恢复需要重放的数据量。",
    "梯度下降的动量项累积历史梯度的指数移动平均，在峡谷地形上能抑制震荡并加速沿平坦方向前进，而自适应学习率方法进一步按参数维度缩放步长，让稀疏特征获得更大的更新。实践中常把一阶和二阶矩估计结合偏差校正，这就是 Adam 优化器的核心形式。",
    "微服务架构把单体拆成独立部署的单元，带来团队自治和弹性伸缩，但也引入了网络调用、分布式事务和观测性上的复杂度。服务网格把重试、熔断和加密下沉到代理层，减轻业务代码负担。链路追踪通过传播上下文标识把一次请求经过的所有服务节点串联起来，便于定位长尾延迟。",
    "缓存穿透指查询一个数据库里不存在的键，导致每次都打到存储层。布隆过滤器用极少的内存判断元素是否可能存在，能拦下绝大多数无效查询，误判率随位数组大小和哈希函数数量可调。另一种常见问题是缓存击穿，热点键过期瞬间大量请求同时回源，可以用单飞锁或逻辑过期来缓解。",
    "现代 CPU 的乱序执行依赖分支预测来保持指令流水线的满载。一旦预测错误，处理器必须冲刷流水线并恢复寄存器状态，造成十几个周期的性能损失。因此紧凑的循环和无分支选择指令往往比看起来优雅但分支密集的判断更快，尤其是在数据分布随机不可预测的时候。",
    "向量数据库的近似最近邻检索需要在召回率和查询延迟之间权衡。HNSW 图索引通过多层小世界图快速导航到目标邻域，内存占用较高但查询极快；IVF 倒排索引先聚类分桶再搜索少数桶，适合内存受限的海量数据。量化压缩向量可以进一步把索引装进内存并提升缓存命中率。",
]

SHORT_BODY = "\n".join(f"【资料 {i+1}】{_TOPICS[i % len(_TOPICS)]}" for i in range(len(_TOPICS) * 3)) + "\n\n请结合以上资料，分四点总结提升系统性能的主要方法，并说明各自的适用边界。"
LONG_BODY = "\n".join(f"【第 {i+1} 段】{_TOPICS[(i * 7) % len(_TOPICS)]}（本段编号 {1000 + i}，采样权重 {round(0.3 + (i % 13) * 0.05, 2)}）" for i in range(360)) + "\n\n以上是长篇技术笔记。请详细分析其中关于内存、量化、调度和一致性的内容，并给出一份有条理的综合评述。"


class MEMORYSTATUSEX(ctypes.Structure):
    _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]


def avail_ram_gib():
    m = MEMORYSTATUSEX()
    m.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
    ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m))
    return round(m.ullAvailPhys / (1024 ** 3), 2)


def gpu_free_mib():
    try:
        out = subprocess.check_output(["nvidia-smi", "--query-gpu=memory.used,memory.free", "--format=csv,noheader,nounits"], timeout=10).decode()
        u, f = [x.strip() for x in out.strip().splitlines()[0].split(",")]
        return int(u), int(f)
    except Exception:
        return None, None


def port_busy(port=8080):
    with socket.socket() as s:
        s.settimeout(1)
        return s.connect_ex(("127.0.0.1", port)) == 0


def set_arg(args, flag, val):
    args = list(args)
    for i in range(len(args) - 1):
        if args[i] == flag:
            args[i + 1] = str(val)
            return args
    return args + [flag, str(val)]


def del_arg(args, flag, takes_val=True):
    out = []
    skip = False
    for i, a in enumerate(args):
        if skip:
            skip = False
            continue
        if a == flag:
            if takes_val:
                skip = True
            continue
        out.append(a)
    return out


TRIALS = {
    "base_fixed": {},
    "clean_env": {
        "env_clear_keep": ["STRATA_SPEC_COST"],
    },
    "q4_ple_direct_keep3": {
        "arg:--kv": "q4_0",
        "arg:--ple-io": "direct",
        "env:STRATA_RAM_KEEP_GIB": "3",
        "env:STRATA_ARENA_RAM_WAIT_S": "2",
    },
    "k8v4_ple_direct_keep3": {
        "arg:--kv": "k8v4",
        "arg:--ple-io": "direct",
        "env:STRATA_RAM_KEEP_GIB": "3",
        "env:STRATA_ARENA_RAM_WAIT_S": "2",
    },
    "ple_ram_resident_kv_int8": {
        "arg:--ple-io": "ram",
        "flag:--resident-experts": "1",
        "env:STRATA_RESIDENT_HEADROOM_GIB": "4",
    },
    "ple_ram_resident_kv_q4": {
        "arg:--kv": "q4_0",
        "arg:--ple-io": "ram",
        "flag:--resident-experts": "1",
        "env:STRATA_RESIDENT_HEADROOM_GIB": "4",
    },
    "kv_q4_clean_env": {
        "arg:--kv": "q4_0",
        "env:STRATA_RAM_KEEP_GIB": "4",
        "env:STRATA_ARENA_RAM_WAIT_S": "2",
        "env_clear_all": True,
    },
    "ple_ram_res_int8_kvres65536": {
        "arg:--kv-resident": "65536",
        "arg:--ple-io": "ram",
        "flag:--resident-experts": "1",
        "env:STRATA_RESIDENT_HEADROOM_GIB": "4",
    },
    "ple_ram_res_int8_clean_env": {
        "arg:--ple-io": "ram",
        "flag:--resident-experts": "1",
        "env:STRATA_RESIDENT_HEADROOM_GIB": "4",
        "env_clear_keep": ["STRATA_SPEC_COST"],
    },
    "ple_ram_res_int8_kvres131072": {
        "arg:--kv-resident": "131072",
        "arg:--ple-io": "ram",
        "flag:--resident-experts": "1",
        "env:STRATA_RESIDENT_HEADROOM_GIB": "4",
    },
    "ple_ram_res_k8v4": {
        "arg:--kv": "k8v4",
        "arg:--ple-io": "ram",
        "flag:--resident-experts": "1",
        "env:STRATA_RESIDENT_HEADROOM_GIB": "4",
    },
    "winner_no_spec_cost": {
        "arg:--ple-io": "ram",
        "flag:--resident-experts": "1",
        "env:STRATA_RESIDENT_HEADROOM_GIB": "4",
        "env:STRATA_SPEC_COST": None,
    },
    "winner_mtp_spec4": {
        "arg:--ple-io": "ram",
        "flag:--resident-experts": "1",
        "env:STRATA_RESIDENT_HEADROOM_GIB": "4",
        "cfg:qwen4_mtp_spec": 4,
    },
}


def build_config(name, overrides, engine_log):
    cfg = json.loads(BASE_CFG.read_text(encoding="utf-8"))
    args = list(cfg["args"])
    env = dict(cfg.get("env", {}))
    if overrides.get("env_clear_all"):
        env = {}
    elif overrides.get("env_clear_keep") is not None:
        keep = set(overrides["env_clear_keep"])
        env = {k: v for k, v in env.items() if k in keep}
    for k, v in overrides.items():
        if k.startswith("arg:"):
            args = set_arg(args, k[4:], v)
        elif k.startswith("delarg:"):
            args = del_arg(args, k[7:], takes_val=True)
        elif k.startswith("flag:"):
            if v in ("1", "on", "yes"):
                if k[5:] not in args:
                    args.append(k[5:])
            else:
                args = del_arg(args, k[5:], takes_val=False)
        elif k.startswith("env:"):
            if v is None or v == "DEL":
                env.pop(k[4:], None)
            else:
                env[k[4:]] = str(v)
        elif k.startswith("cfg:"):
            cfg[k[4:]] = v
    cfg["args"] = args
    cfg["args_written"] = list(args)
    cfg["env"] = env
    cfg["log"] = str(engine_log)
    TMP_DIR.mkdir(parents=True, exist_ok=True)
    tmp = TMP_DIR / f"ab_tune_tmp_{name}_{os.getpid()}.json"
    tmp.write_text(json.dumps(cfg, ensure_ascii=False, indent=2), encoding="utf-8")
    return tmp


def ask(model, prompt, max_tokens, effort="none", timeout=1200):
    body = json.dumps({
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "reasoning_effort": effort,
        "temperature": 0,
    }).encode("utf-8")
    req = urllib.request.Request("http://127.0.0.1:8080/v1/chat/completions",
                                 data=body, headers={"Content-Type": "application/json"})
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=timeout) as r:
        resp = json.load(r)
    dt = time.time() - t0
    t = resp.get("timings") or {}
    txt = ((resp.get("choices") or [{}])[0].get("message") or {}).get("content") or ""
    return {
        "wall_s": round(dt, 3),
        "decode_tps": round(float(t.get("predicted_per_second") or 0), 2),
        "prefill_tps": round(float(t.get("prompt_per_second") or 0), 2),
        "prompt_n": t.get("prompt_n"),
        "predicted_n": t.get("predicted_n"),
        "prompt_ms": t.get("prompt_ms"),
        "predicted_ms": t.get("predicted_ms"),
        "draft_acc": t.get("draft_n_accepted", 0),
        "draft_n": t.get("draft_n", 0),
        "text": txt,
    }


def draft_rate(rows):
    a = sum(r["draft_acc"] for r in rows)
    d = sum(r["draft_n"] for r in rows)
    return round(a / d * 100, 1) if d else 0.0


def cleanup_server(proc, tmp_cfg):
    try:
        subprocess.run(["taskkill", "/F", "/T", "/PID", str(proc.pid)], capture_output=True, timeout=30)
    except Exception:
        pass
    if port_busy(8080):
        try:
            out = subprocess.check_output(["netstat", "-ano"], capture_output=True, text=True, timeout=15)
            for line in out.splitlines():
                if ":8080" in line and "LISTENING" in line:
                    pid = line.split()[-1]
                    if pid.isdigit():
                        subprocess.run(["taskkill", "/F", "/T", "/PID", pid], capture_output=True)
        except Exception:
            pass
    for _ in range(30):
        if not port_busy(8080):
            break
        time.sleep(1)
    time.sleep(4)


def run_trial(name, long_ctx=True, effort="none"):
    overrides = TRIALS[name]
    stamp = time.strftime("%H%M%S")
    server_log = LOG_DIR / f"tune_{name}_{stamp}_server.log"
    engine_log = LOG_DIR / f"tune_{name}_{stamp}_engine.log"
    LOG_DIR.mkdir(exist_ok=True)
    tmp_cfg = build_config(name, overrides, engine_log)
    model = json.loads(tmp_cfg.read_text(encoding="utf-8"))["model_name"]
    if port_busy(8080):
        print(f"[{name}] ABORT: port 8080 already in use", flush=True)
        return None
    cmd = [str(PY), str(SERVER), "--engine", "strata", "--config", str(tmp_cfg), "--port", "8080"]
    t_start = time.time()
    result = {"name": name, "overrides": overrides, "ts": stamp, "ram_before_gib": avail_ram_gib()}
    proc = None
    try:
        with server_log.open("w", encoding="utf-8") as lf:
            proc = subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT, cwd=str(CTL))
            end = time.time() + 240
            ready = False
            while time.time() < end:
                if proc.poll() is not None:
                    break
                txt = server_log.read_text(encoding="utf-8", errors="ignore") if server_log.exists() else ""
                if "ready: http" in txt:
                    ready = True
                    break
                time.sleep(1)
            result["startup_s"] = round(time.time() - t_start, 1)
            txt = server_log.read_text(encoding="utf-8", errors="ignore")
            txt_eng = engine_log.read_text(encoding="utf-8", errors="ignore") if engine_log.exists() else ""
            if not ready:
                result["error"] = "not ready: " + txt[-1500:]
                print(f"[{name}] FAILED to become ready ({result['startup_s']}s): {txt[-500:]}", flush=True)
                return result
            both = txt + "\n" + txt_eng
            result["arena_fail"] = "not enough RAM for the expert arena" in both
            m = re.search(r"the expert arena needs ([\d.]+) GiB", both)
            result["arena_need_gib"] = float(m.group(1)) if m else None
            m = re.search(r"KV streaming: (\d+) of (\d+) cells.*?([\d.]+) GiB of pinned RAM", both)
            if m:
                result["kv_resident"], result["kv_max"], result["kv_pinned_gib"] = int(m.group(1)), int(m.group(2)), float(m.group(3))
            m = re.search(r"conversation cache sized from the free RAM: (\d+) MiB", both)
            result["conv_cache_mib"] = int(m.group(1)) if m else None
            m = re.search(r"window warm-up: ms per width (.*)", both)
            result["warmup"] = m.group(1).strip() if m else None
            m = re.search(r"strata mtp: draft layer loaded.*", both)
            result["mtp_line"] = m.group(0) if m else None
            result["ple_ram_locked"] = ("PLE table locked in RAM" in both) and not result["arena_fail"]
            result["ple_direct"] = "--ple-io direct" in both and "PLE table locked in RAM" not in both
            result["ram_after_load_gib"] = avail_ram_gib()
            used, free = gpu_free_mib()
            result["gpu_used_mib"] = used
            result["gpu_free_mib"] = free
            print(f"[{name}] ready in {result['startup_s']}s | arena_fail={result['arena_fail']} ple_ram={result['ple_ram_locked']} ple_direct={result['ple_direct']} | KVpin={result.get('kv_pinned_gib')}GiB convCache={result['conv_cache_mib']}MiB | RAMfree={result['ram_after_load_gib']}GiB VRAMfree={result['gpu_free_mib']}MiB", flush=True)

            ask(model, "你好，请用一句话介绍自己。", 32, effort)
            nonce1 = f"[测试批次 {stamp}-{int(time.time())}] "
            cold_short = ask(model, nonce1 + SHORT_BODY, 300, effort)
            warm_short = [ask(model, nonce1 + SHORT_BODY, 300, effort) for _ in range(3)]
            result["short_cold"] = {k: cold_short[k] for k in ("prefill_tps", "decode_tps", "prompt_n", "prompt_ms", "predicted_ms", "wall_s")}
            result["short_warm_decode"] = round(statistics.median(r["decode_tps"] for r in warm_short), 2)
            result["short_warm_all"] = [r["decode_tps"] for r in warm_short]
            result["short_warm_draft"] = draft_rate(warm_short)
            print(f"[{name}] short({cold_short['prompt_n']}) cold_prefill={cold_short['prefill_tps']} ({cold_short['prompt_ms']}ms) | warm_decode={result['short_warm_decode']} {result['short_warm_all']} draft={result['short_warm_draft']}%", flush=True)

            if long_ctx:
                nonce2 = f"[长文批次 {stamp}-{int(time.time())}] "
                long_prompt = nonce2 + LONG_BODY
                cold_long = ask(model, long_prompt, 200, effort)
                warm_long = [ask(model, long_prompt, 200, effort) for _ in range(2)]
                result["long_cold"] = {k: cold_long[k] for k in ("prefill_tps", "decode_tps", "prompt_n", "prompt_ms", "wall_s")}
                result["long_warm_decode"] = round(statistics.median(r["decode_tps"] for r in warm_long), 2)
                result["long_warm_all"] = [r["decode_tps"] for r in warm_long]
                result["long_warm_draft"] = draft_rate(warm_long)
                txt = engine_log.read_text(encoding="utf-8", errors="ignore") if engine_log.exists() else ""
                totals = [int(x) for x in re.findall(r"strata serve: prompt (\d+) tokens", txt)]
                result["max_prompt_tokens"] = max(totals) if totals else None
                print(f"[{name}] long total_prompt={result['max_prompt_tokens']} cold_prefill={cold_long['prefill_tps']} ({cold_long['wall_s']}s) | long_decode={result['long_warm_decode']} (cold {cold_long['decode_tps']}, warm {result['long_warm_all']}) draft={result['long_warm_draft']}%", flush=True)
            result["sample_text"] = warm_short[0]["text"][:300]
            return result
    except Exception as e:
        result["error"] = repr(e)
        print(f"[{name}] EXCEPTION: {e!r}", flush=True)
        return result
    finally:
        if proc is not None:
            cleanup_server(proc, tmp_cfg)
        try:
            tmp_cfg.unlink(missing_ok=True)
        except Exception:
            pass
        with RESULTS.open("a", encoding="utf-8") as f:
            f.write(json.dumps(result, ensure_ascii=False) + "\n")
        print(f"[{name}] cleaned up; port8080_busy={port_busy(8080)} gpu={gpu_free_mib()}", flush=True)


if __name__ == "__main__":
    names = sys.argv[1:] or ["base_fixed"]
    for n in names:
        if n not in TRIALS:
            print(f"unknown trial {n}; choices: {list(TRIALS)}")
            sys.exit(2)
    for n in names:
        run_trial(n)
