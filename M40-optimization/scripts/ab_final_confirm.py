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
import verify_tuned as vt

M40 = HERE.parent
NEW_EXE = pathlib.Path(r"D:\VibeCoding\Strata-Tesla-M40-sm52\Strata-v0241-sm52\build-sm52\strata.exe")
OUT_FILE = M40 / "bench-results" / "ab_final_confirm.jsonl"

FINAL_OVER = {
    "delarg:--rope-scaling": "1",
    "delarg:--rope-scale": "1",
    "flag:--no-prefill-borrow": "1",
    "cfg:drafting": "manual",
    "arg:--mtp-q4": "all",
    "env:STRATA_NO_MMVQ_ROWS2": "1",
}

base_cfg = json.loads(bt.BASE_CFG.read_text(encoding="utf-8"))
vis_gpu = dict(base_cfg["vision"])
vis_gpu["gpu"] = True

JOBS = [
    ("prod_current", {}, True),
    ("final_opt", FINAL_OVER, True),
    ("vision_gpu", {"cfg:vision": vis_gpu}, False),
]


def run_job(tag, over, do_long):
    overrides = dict(over)
    overrides["cfg:exe"] = str(NEW_EXE)
    overrides["cfg:cwd"] = str(NEW_EXE.parent)
    overrides["cfg:lib_dirs"] = [str(NEW_EXE.parent)]
    stamp = time.strftime("%H%M%S")
    name = f"fin_{tag}_{stamp}"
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
                    raise RuntimeError(f"early exit {proc.returncode}: {txt[-1200:]}")
                time.sleep(1)
            out["startup_s"] = round(time.time() - t0, 2)
            if not ready:
                raise RuntimeError("not ready in 300s")
            time.sleep(1)
            out["ram_free_gib_start"] = bt.avail_ram_gib()
            out["gpu_used_mib"], out["gpu_free_mib"] = bt.gpu_free_mib()

            ask_model = lambda p, mt, eff: bt.ask(model, p, mt, eff)
            nonce = f"[FIN {tag} {stamp}] "
            ask_model(nonce + bt.SHORT_BODY, 150, "none")

            vt_times = []
            for rgb in [(230, 20, 20), (20, 60, 230)]:
                t_img = time.time()
                ans = vt.ask_vision(model, vt.png_data_url(64, 64, rgb), "这张图片是什么颜色？只回答颜色名称。")
                vt_times.append({"wall_s": round(time.time() - t_img, 2), "ans": ans[:60]})
            out["vision_results"] = vt_times
            out["gpu_used_after_vision"] = bt.gpu_free_mib()
            print(f"[{tag}] vision={vt_times} VRAMused/free={out['gpu_used_after_vision']}", flush=True)

            if do_long:
                ws = [ask_model(nonce + bt.SHORT_BODY, 250, "none") for _ in range(3)]
                out["short_decode"] = round(statistics.median(r["decode_tps"] for r in ws), 2)
                out["short_draft"] = bt.draft_rate(ws)

                nonce2 = f"[长文终测 {stamp}] "
                ask_model(nonce2 + bt.LONG_BODY, 100, "none")
                wl = [ask_model(nonce2 + bt.LONG_BODY, 200, "none") for _ in range(2)]
                out["long35k_decode"] = round(statistics.median(r["decode_tps"] for r in wl), 2)
                out["long35k_draft"] = bt.draft_rate(wl)

                np = nonce2 + vt.needle_prompt()
                n1 = ask_model(np, 120, "none")
                out["needle_prompt_n"] = n1["prompt_n"]
                out["needle_cold_prefill_tps"] = n1["prefill_tps"]
                out["needle_cold_ms"] = n1["prompt_ms"]
                out["needle_hit"] = ["赤松-3091" in n1["text"], "白鹭-7742" in n1["text"]]
                out["needle_text"] = n1["text"][:160]

                n2 = ask_model(np, 150, "none")
                out["needle65k_decode"] = n2["decode_tps"]
                out["needle65k_draft"] = round(n2["draft_acc"] / n2["draft_n"] * 100, 1) if n2["draft_n"] else 0
                out["ram_free_gib_end"] = bt.avail_ram_gib()

                print(
                    f"[{tag}] short={out['short_decode']} 35k={out['long35k_decode']} "
                    f"65k_coldPF={out['needle_cold_prefill_tps']} (n={out['needle_prompt_n']}) "
                    f"65k_decode={out['needle65k_decode']} hit={out['needle_hit']} "
                    f"RAMfree={out['ram_free_gib_start']}->{out['ram_free_gib_end']} VRAMfree={out['gpu_free_mib']}",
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
        yarn = re.findall(r"[^\r\n]*yarn[^\r\n]+", txt, flags=re.IGNORECASE)
        out["eng_yarn"] = yarn[-2:] if yarn else []
        me = re.findall(r"[^\r\n]*(?:CUDA error|launch failed|refuses the start|out of memory)[^\r\n]+", txt)
        out["eng_errors"] = me
        tmp_cfg.unlink(missing_ok=True)
        with OUT_FILE.open("a", encoding="utf-8") as f:
            f.write(json.dumps(out, ensure_ascii=False) + "\n")
        print(f"[{tag}] done. port_busy={bt.port_busy(8080)} gpu={bt.gpu_free_mib()}", flush=True)
    return out


if __name__ == "__main__":
    only = sys.argv[1:]
    for tag, over, do_long in JOBS:
        if only and tag not in only:
            continue
        try:
            run_job(tag, over, do_long)
        except Exception as e:
            print(f"[{tag}] EXCEPTION: {e}", flush=True)
            with OUT_FILE.open("a", encoding="utf-8") as f:
                f.write(json.dumps({"tag": tag, "error": str(e)}, ensure_ascii=False) + "\n")
            time.sleep(5)
