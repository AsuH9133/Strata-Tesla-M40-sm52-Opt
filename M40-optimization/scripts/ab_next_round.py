import json
import pathlib
import re
import statistics
import subprocess
import sys
import threading
import time

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import ab_tune as bt

M40 = HERE.parent
NEW_EXE = pathlib.Path(r"D:\VibeCoding\Strata-Tesla-M40-sm52\Strata-v0241-sm52\build-sm52\strata.exe")
OUT_FILE = M40 / "bench-results" / "ab_next_round.jsonl"

CODE_BODY = (
    "请用 Python 实现一个完整的异步任务调度器，要求支持优先级队列、失败重试（指数退避）、超时取消、"
    "并发数限制、任务依赖关系（DAG）以及运行指标统计。只输出完整可运行的代码和简短的类说明。"
)
PF16K_BODY = "\n".join(
    f"【笔记 {i + 1}】{bt._TOPICS[(i * 5 + 3) % len(bt._TOPICS)]}（编号 {2000 + i}，系数 {round(0.4 + (i % 11) * 0.07, 2)}）"
    for i in range(150)
) + "\n\n请通读以上笔记，指出其中反复出现的核心工程权衡，并给出结构化分析。"

LEGS = {
    "base": {},
    "noyarn": {"delarg:--rope-scaling": "1", "delarg:--rope-scale": "1"},
    "no_borrow": {"flag:--no-prefill-borrow": "1"},
    "q4_mtp": {"arg:--mtp-q4": "all"},
    "clean_env": {
        "env:STRATA_EXPERT_V2": "DEL",
        "env:STRATA_EXPERT_V2K": "DEL",
        "env:STRATA_ADAPT_NOWAIT": "DEL",
        "env:STRATA_ADAPT_LAG": "DEL",
    },
    "tsum_off": {"env:STRATA_TSUM": "0"},
}


def gpu_probe():
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=clocks.sm,power.draw,temperature.gpu,pcie.link.width.current", "--format=csv,noheader"],
            timeout=10,
        ).decode().strip()
        return out
    except Exception:
        return ""


def run_leg(tag, overrides):
    overrides = dict(overrides)
    overrides["cfg:exe"] = str(NEW_EXE)
    overrides["cfg:cwd"] = str(NEW_EXE.parent)
    overrides["cfg:lib_dirs"] = [str(NEW_EXE.parent)]
    stamp = time.strftime("%H%M%S")
    name = f"next_{tag}_{stamp}"
    server_log = bt.LOG_DIR / f"{name}_server.log"
    engine_log = bt.LOG_DIR / f"{name}_engine.log"
    tmp_cfg = bt.build_config(name, overrides, engine_log)
    model = json.loads(tmp_cfg.read_text(encoding="utf-8"))["model_name"]
    if bt.port_busy(8080):
        raise RuntimeError("port 8080 busy before " + tag)

    cmd = [str(bt.PY), str(bt.SERVER), "--engine", "strata", "--config", str(tmp_cfg), "--port", "8080"]
    t0 = time.time()
    proc = None
    out = {"tag": tag, "ts": stamp}
    probes = []
    stop_probe = threading.Event()

    def poll_gpu():
        while not stop_probe.is_set():
            probes.append(gpu_probe())
            stop_probe.wait(2.0)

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
            out["ram_free_gib"] = bt.avail_ram_gib()

            nonce = f"[NEXT {tag} {stamp}] "
            ask_model = lambda p, mt, eff: bt.ask(model, p, mt, eff)

            ask_model(nonce + bt.SHORT_BODY, 200, "none")
            ws = [ask_model(nonce + bt.SHORT_BODY, 250, "none") for _ in range(3)]
            out["short_decode"] = round(statistics.median(r["decode_tps"] for r in ws), 2)
            out["short_draft"] = bt.draft_rate(ws)
            out["short_tps_list"] = [r["decode_tps"] for r in ws]

            wc = [ask_model(nonce + CODE_BODY, 250, "none") for _ in range(2)]
            out["code_decode"] = round(statistics.median(r["decode_tps"] for r in wc), 2)
            out["code_draft"] = bt.draft_rate(wc)

            stop_probe.clear()
            th = threading.Thread(target=poll_gpu, daemon=True)
            th.start()
            nprompt = f"[COLD-PF {tag} {time.time():.3f}] " + PF16K_BODY
            p1 = ask_model(nprompt, 120, "none")
            stop_probe.set()
            th.join(timeout=5)
            out["pf_prompt_n"] = p1["prompt_n"]
            out["pf_cold_tps"] = p1["prefill_tps"]
            out["pf_cold_ms"] = p1["prompt_ms"]
            out["pf_decode"] = p1["decode_tps"]
            out["pf_decode_draft"] = bt.draft_rate([p1])
            out["gpu_load_samples"] = sorted(set(x for x in probes if x))[:12]
            print(
                f"[{tag}] startup={out['startup_s']}s short={out['short_decode']} (draft {out['short_draft']}%) "
                f"code={out['code_decode']} (draft {out['code_draft']}%) "
                f"coldPF({out['pf_prompt_n']})={out['pf_cold_tps']} VRAMfree={out['gpu_free_mib']}",
                flush=True,
            )
    finally:
        stop_probe.set()
        if proc is not None:
            bt.cleanup_server(proc, tmp_cfg)
        txt = engine_log.read_text(encoding="utf-8", errors="ignore") if engine_log.exists() else ""
        for key, pat in [
            ("warmup", r"window warm-up: ms per width [^\r\n]+"),
            ("loan", r"[^\r\n]*prompt path borrows[^\r\n]+"),
            ("mtp_q4", r"[^\r\n]*mtp-q4[^\r\n]+"),
            ("mtp_head", r"[^\r\n]*strata mtp: draft head[^\r\n]+"),
            ("free_vram", r"[^\r\n]*of VRAM free with everything loaded[^\r\n]+"),
            ("yarn", r"[^\r\n]*rope scaling[^\r\n]+"),
            ("yarn_note", r"[^\r\n]*YaRN[^\r\n]+"),
            ("errors", r"[^\r\n]*(?:CUDA error|launch failed|refuses the start|out of memory)[^\r\n]+"),
        ]:
            m = re.findall(pat, txt)
            out["eng_" + key] = m if key in ("mtp_q4", "errors") else (m[-1][:240] if m else "")
        tmp_cfg.unlink(missing_ok=True)
        with OUT_FILE.open("a", encoding="utf-8") as f:
            f.write(json.dumps(out, ensure_ascii=False) + "\n")
        print(f"[{tag}] done. port_busy={bt.port_busy(8080)} gpu={bt.gpu_free_mib()}", flush=True)
    return out


if __name__ == "__main__":
    names = sys.argv[1:] or list(LEGS)
    for n in names:
        try:
            run_leg(n, LEGS[n])
        except Exception as e:
            print(f"[{n}] EXCEPTION: {e}", flush=True)
            with OUT_FILE.open("a", encoding="utf-8") as f:
                f.write(json.dumps({"tag": n, "error": str(e)}, ensure_ascii=False) + "\n")
            time.sleep(5)
