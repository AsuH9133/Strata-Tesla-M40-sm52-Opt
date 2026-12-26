import json
import pathlib
import re
import statistics
import subprocess
import sys
import time

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import ab_tune as bt
import ab_next_round as r1

M40 = HERE.parent
NEW_EXE = r1.NEW_EXE
OUT_FILE = M40 / "bench-results" / "ab_next_round3.jsonl"

BASE = {
    "delarg:--rope-scaling": "1",
    "delarg:--rope-scale": "1",
    "flag:--no-prefill-borrow": "1",
    "cfg:drafting": "manual",
}

PROMPTS = [
    ("story", "请以一座海边灯塔的守夜人为主角，写一个温暖而略带悬疑色彩的短篇故事开头，约400字。"),
    ("code", "请用 Python 实现一个支持并发去重、超时控制和指数退避重试的异步任务队列，只输出完整代码。"),
    ("sql", "有一张订单表 orders(user_id, amount, created_at, status)，请写出查询每个用户最近30天消费总额排名前10的 SQL，并解释窗口函数用法。"),
    ("math", "一个袋子里有3个红球、4个蓝球、5个绿球，不放回地摸出3个球，求恰好三种颜色各一个的概率。请逐步推导。"),
    ("json", "请把以下信息整理成严格的 JSON 数组（字段 name, role, skills）：张伟是后端工程师，会 Go 和 Kubernetes；李娜是算法工程师，擅长 PyTorch 和强化学习。"),
    ("tech", "请解释 NVMe SSD 与 SATA SSD 在队列深度、中断处理和协议开销上的核心差异，面向有 Linux 基础的工程师。"),
]

NEEDLE_PF_SUFFIX = "\n\n请只回答两个问题（不要写其他分析）：松林观测站的通行暗号是什么？鹭岛气象站的通行暗号是什么？直接给出两个暗号即可。"


def with_needles(text):
    seg = len(text) // 2
    return (
        text[: seg // 2]
        + "\n【重要密码记录】松林观测站的通行暗号是「赤松-3091」。\n"
        + text[seg // 2 : seg + seg // 2]
        + "\n【重要密码记录】鹭岛气象站的通行暗号是「白鹭-7742」。\n"
        + text[seg + seg // 2 :]
    )


LEGS = [
    ("base3", {}, True),
    ("mmvq1", {"env:STRATA_NO_MMVQ_ROWS2": "1"}, True),
    ("mmvq1_qfuse", {"env:STRATA_NO_MMVQ_ROWS2": "1", "env:STRATA_QFUSE": "1"}, False),
    ("q4all", {"arg:--mtp-q4": "all"}, False),
    ("mmvq1_q4all", {"env:STRATA_NO_MMVQ_ROWS2": "1", "arg:--mtp-q4": "all"}, False),
    ("mmvq1_rep", {"env:STRATA_NO_MMVQ_ROWS2": "1"}, False),
]


def run_leg(tag, over, do_pf):
    overrides = dict(BASE)
    overrides.update(over)
    overrides["cfg:exe"] = str(NEW_EXE)
    overrides["cfg:cwd"] = str(NEW_EXE.parent)
    overrides["cfg:lib_dirs"] = [str(NEW_EXE.parent)]
    stamp = time.strftime("%H%M%S")
    name = f"r3_{tag}_{stamp}"
    server_log = bt.LOG_DIR / f"{name}_server.log"
    engine_log = bt.LOG_DIR / f"{name}_engine.log"
    tmp_cfg = bt.build_config(name, overrides, engine_log)
    model = json.loads(tmp_cfg.read_text(encoding="utf-8"))["model_name"]
    if bt.port_busy(8080):
        raise RuntimeError("port 8080 busy before " + tag)

    cmd = [str(bt.PY), str(bt.SERVER), "--engine", "strata", "--config", str(tmp_cfg), "--port", "8080"]
    t0 = time.time()
    proc = None
    out = {"tag": tag, "ts": stamp, "overrides": over}
    try:
        with server_log.open("w", encoding="utf-8") as lf:
            proc = subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT, cwd=str(bt.CTL))
            end = time.time() + 300
            ready = False
            while time.time() < end:
                txt = server_log.read_text(encoding="utf-8", errors="ignore") if server_log.exists() else ""
                if "ready: http" in txt:
                    ready = True
                    break
                if proc.poll() is not None:
                    raise RuntimeError(f"early exit {proc.returncode}: {txt[-1000:]}")
                time.sleep(0.5)
            out["startup_s"] = round(time.time() - t0, 2)
            if not ready:
                raise RuntimeError("not ready in 300s")
            time.sleep(1)
            out["gpu_used_mib"], out["gpu_free_mib"] = bt.gpu_free_mib()

            nonce = f"[R3 {tag} {stamp}] "
            ask_model = lambda p, mt: bt.ask(model, p, mt, "none")

            # warm up once
            ask_model(nonce + bt.SHORT_BODY, 100, )

            # 1) fixed warmup microbench is in engine log; measure multi-prompt decode AFTER prefill for clean state
            pf_tps = None
            if do_pf:
                nprompt = f"[COLD-PF3 {tag} {time.time():.3f}] " + with_needles(r1.PF16K_BODY) + NEEDLE_PF_SUFFIX
                p1 = ask_model(nprompt, 100)
                out["pf_prompt_n"] = p1["prompt_n"]
                out["pf_cold_tps"] = p1["prefill_tps"]
                out["pf_ms"] = p1["prompt_ms"]
                out["needle_hits"] = ["赤松-3091" in p1["text"], "白鹭-7742" in p1["text"]]
                out["needle_text"] = p1["text"][-200:]
                time.sleep(2)

            rows = []
            detail = []
            for pname, ptext in PROMPTS:
                r = ask_model(f"{nonce}（{pname}）\n{ptext}", 220)
                rows.append(r)
                detail.append({"p": pname, "tps": r["decode_tps"], "acc": r["draft_acc"], "n": r["draft_n"], "gen_n": r["predicted_n"]})
            out["mp_mean_tps"] = round(statistics.mean(r["decode_tps"] for r in rows), 2)
            out["mp_median_tps"] = round(statistics.median(r["decode_tps"] for r in rows), 2)
            out["mp_draft_acc_pct"] = bt.draft_rate(rows)
            out["mp_draft_total"] = [sum(r["draft_acc"] for r in rows), sum(r["draft_n"] for r in rows)]
            out["mp_detail"] = detail
            out["code_text_head"] = rows[1]["text"][:80]

            print(
                f"[{tag}] mp_mean={out['mp_mean_tps']} mp_med={out['mp_median_tps']} acc={out['mp_draft_acc_pct']}% "
                f"detail={[d['tps'] for d in detail]}"
                + (f" coldPF={pf_tps} pf_n={out.get('pf_prompt_n')} needles={out.get('needle_hits')}" if do_pf else "")
                + f" VRAMfree={out['gpu_free_mib']}",
                flush=True,
            )
    finally:
        if proc is not None:
            bt.cleanup_server(proc, tmp_cfg)
        txt = engine_log.read_text(encoding="utf-8", errors="ignore") if engine_log.exists() else ""
        m = re.findall(r"window warm-up: ms per width [^\r\n]+", txt)
        out["eng_warmup"] = m[-1] if m else ""
        m4 = re.findall(r"[^\r\n]*mtp-q4: draft head[^\r\n]+", txt)
        out["eng_mtp_q4"] = m4[-1] if m4 else ""
        me = re.findall(r"[^\r\n]*(?:CUDA error|launch failed|refuses the start|out of memory)[^\r\n]+", txt)
        out["eng_errors"] = me
        ram_m = re.findall(r"expert tiers:[^\r\n]+", txt)
        out["eng_last_expert_tiers"] = ram_m[-1] if ram_m else ""
        tmp_cfg.unlink(missing_ok=True)
        with OUT_FILE.open("a", encoding="utf-8") as f:
            f.write(json.dumps(out, ensure_ascii=False) + "\n")
        print(f"[{tag}] done. port_busy={bt.port_busy(8080)} gpu={bt.gpu_free_mib()}", flush=True)
    return out


if __name__ == "__main__":
    only = sys.argv[1:]
    for tag, over, do_pf in LEGS:
        if only and tag not in only:
            continue
        try:
            run_leg(tag, over, do_pf)
        except Exception as e:
            print(f"[{tag}] EXCEPTION: {e}", flush=True)
            with OUT_FILE.open("a", encoding="utf-8") as f:
                f.write(json.dumps({"tag": tag, "error": str(e)}, ensure_ascii=False) + "\n")
            time.sleep(5)
