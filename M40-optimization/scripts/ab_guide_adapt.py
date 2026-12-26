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
import ab_next_round3 as r3

M40 = HERE.parent
OUT_FILE = M40 / "bench-results" / "ab_guide_adapt.jsonl"

LEGS = [
    ("base", {}),
    ("pool_p4", {"arg:--pool-affinity": "p-cores", "arg:--pool-workers": "4"}),
    ("pool_p6", {"arg:--pool-affinity": "p-cores", "arg:--pool-workers": "6"}),
    ("pool_auto", {"arg:--pool-affinity": "auto"}),
    ("base_mid", {}),
    ("ple_direct", {"arg:--ple-io": "direct"}),
    ("prefill2048", {"arg:--prefill": "2048"}),
    ("minfree1800", {"arg:--conversation-cache-min-free-mib": "1800"}),
    ("vram384", {"arg:--vram-reserve-mib": "384", "cfg:user_args": ["--vram-reserve-mib", "384"]}),
    ("no_largepages", {"env:STRATA_NO_LARGEPAGES": "1"}),
    ("base_end", {}),
]


def run_leg(tag, over):
    stamp = time.strftime("%H%M%S")
    name = f"ga_{tag}_{stamp}"
    server_log = bt.LOG_DIR / f"{name}_server.log"
    engine_log = bt.LOG_DIR / f"{name}_engine.log"
    tmp_cfg = bt.build_config(name, over, engine_log)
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
            nonce = f"[GA {tag} {stamp}] "
            ask = lambda p, mt=220: bt.ask(model, p, mt, "none")

            ask(nonce + bt.SHORT_BODY, 100)

            nprompt = f"[COLD-GA {tag} {time.time():.3f}] " + r3.with_needles(r1.PF16K_BODY) + r3.NEEDLE_PF_SUFFIX
            p1 = ask(nprompt, 100)
            out["pf_prompt_n"] = p1["prompt_n"]
            out["pf_cold_tps"] = p1["prefill_tps"]
            out["pf_ms"] = p1["prompt_ms"]
            out["needle_hits"] = ["赤松-3091" in p1["text"], "白鹭-7742" in p1["text"]]

            rows = []
            detail = []
            for pname, ptext in r3.PROMPTS:
                r = ask(f"{nonce}（{pname}）\n{ptext}", 220)
                rows.append(r)
                detail.append({"p": pname, "tps": r["decode_tps"], "acc": r["draft_acc"], "n": r["draft_n"]})
            out["mp_mean_tps"] = round(statistics.mean(r["decode_tps"] for r in rows), 2)
            out["mp_median_tps"] = round(statistics.median(r["decode_tps"] for r in rows), 2)
            out["mp_draft_acc_pct"] = bt.draft_rate(rows)
            out["mp_detail"] = detail
            print(
                f"[{tag}] startup={out['startup_s']}s coldPF={out['pf_cold_tps']} needles={out['needle_hits']} "
                f"mp_mean={out['mp_mean_tps']} acc={out['mp_draft_acc_pct']}% VRAMfree={out['gpu_free_mib']}",
                flush=True,
            )
    finally:
        if proc is not None:
            bt.cleanup_server(proc, tmp_cfg)
        txt = engine_log.read_text(encoding="utf-8", errors="ignore") if engine_log.exists() else ""
        def last(pat):
            m = re.findall(pat, txt)
            return m[-1] if m else ""
        out["eng_warmup"] = last(r"window warm-up: ms per width [^\r\n]+")
        out["eng_pool"] = last(r"[^\r\n]*pool workers on logical processors[^\r\n]+")
        out["eng_ple"] = last(r"[^\r\n]*PLE table[^\r\n]+")
        out["eng_vram_free"] = last(r"[^\r\n]*MiB of VRAM free with everything loaded[^\r\n]+")
        out["eng_slots"] = last(r"[^\r\n]*resident experts[^\r\n]+")
        out["eng_last_expert_tiers"] = last(r"expert tiers:[^\r\n]+")
        out["eng_errors"] = re.findall(r"[^\r\n]*(?:CUDA error|launch failed|refuses the start|out of memory|unknown argument)[^\r\n]+", txt)
        tmp_cfg.unlink(missing_ok=True)
        with OUT_FILE.open("a", encoding="utf-8") as f:
            f.write(json.dumps(out, ensure_ascii=False) + "\n")
        print(f"[{tag}] done. warmup={out['eng_warmup']} pool={out['eng_pool'][:110]} port_busy={bt.port_busy(8080)} gpu={bt.gpu_free_mib()}", flush=True)
    return out


if __name__ == "__main__":
    only = sys.argv[1:]
    for tag, over in LEGS:
        if only and tag not in only:
            continue
        try:
            run_leg(tag, over)
        except Exception as e:
            print(f"[{tag}] EXCEPTION: {e}", flush=True)
            with OUT_FILE.open("a", encoding="utf-8") as f:
                f.write(json.dumps({"tag": tag, "error": str(e)}, ensure_ascii=False) + "\n")
            time.sleep(5)
