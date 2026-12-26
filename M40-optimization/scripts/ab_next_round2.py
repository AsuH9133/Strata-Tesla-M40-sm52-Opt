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
import ab_next_round as r1

M40 = HERE.parent
NEW_EXE = r1.NEW_EXE
OUT_FILE = M40 / "bench-results" / "ab_next_round2.jsonl"
SUBSET = M40 / "configs" / "draft_vocab_mix49k.bin"

COMBO = {
    "delarg:--rope-scaling": "1",
    "delarg:--rope-scale": "1",
    "flag:--no-prefill-borrow": "1",
    "cfg:drafting": "manual",
}

LEGS = {
    "combo": {"over": {}, "pf": True},
    "mtp_q4_all": {"over": {"arg:--mtp-q4": "all"}, "pf": False},
    "mtp_q4_sub": {"over": {"arg:--mtp-q4": "head", "arg:--mtp-draft-vocab": str(SUBSET)}, "pf": False},
    "sub_q6": {"over": {"arg:--mtp-draft-vocab": str(SUBSET)}, "pf": True},
    "qfuse": {"over": {"env:STRATA_QFUSE": "1"}, "pf": False},
    "small_unr3": {"over": {"env:STRATA_SMALL_UNR": "3"}, "pf": False},
    "mmvq_rows1": {"over": {"env:STRATA_NO_MMVQ_ROWS2": "1"}, "pf": False},
    "qsa_rows": {"over": {"env:STRATA_QSA_ROWS": "1"}, "pf": False},
}


def with_needles(text):
    seg = len(text) // 2
    return (
        text[: seg // 2]
        + "\n【关键记录甲】松林观测站的通行暗号是「赤松-3091」，请妥善记住。\n"
        + text[seg // 2 : seg + seg // 2]
        + "\n【关键记录乙】鹭岛气象站的通行暗号是「白鹭-7742」，请勿遗忘。\n"
        + text[seg + seg // 2 :]
    )


def run_leg(tag, spec):
    overrides = dict(COMBO)
    overrides.update(spec["over"])
    overrides["cfg:exe"] = str(NEW_EXE)
    overrides["cfg:cwd"] = str(NEW_EXE.parent)
    overrides["cfg:lib_dirs"] = [str(NEW_EXE.parent)]
    stamp = time.strftime("%H%M%S")
    name = f"r2_{tag}_{stamp}"
    server_log = bt.LOG_DIR / f"{name}_server.log"
    engine_log = bt.LOG_DIR / f"{name}_engine.log"
    tmp_cfg = bt.build_config(name, overrides, engine_log)
    model = json.loads(tmp_cfg.read_text(encoding="utf-8"))["model_name"]
    if bt.port_busy(8080):
        raise RuntimeError("port 8080 busy before " + tag)

    cmd = [str(bt.PY), str(bt.SERVER), "--engine", "strata", "--config", str(tmp_cfg), "--port", "8080"]
    t0 = time.time()
    proc = None
    out = {"tag": tag, "ts": stamp, "overrides": spec["over"]}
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

            nonce = f"[R2 {tag} {stamp}] "
            ask_model = lambda p, mt, eff: bt.ask(model, p, mt, eff)

            ask_model(nonce + bt.SHORT_BODY, 200, "none")
            ws = [ask_model(nonce + bt.SHORT_BODY, 250, "none") for _ in range(4)]
            out["short_decode"] = round(statistics.median(r["decode_tps"] for r in ws), 2)
            out["short_draft"] = bt.draft_rate(ws)
            out["short_tps_list"] = [r["decode_tps"] for r in ws]

            wc = [ask_model(nonce + r1.CODE_BODY, 250, "none") for _ in range(3)]
            out["code_decode"] = round(statistics.median(r["decode_tps"] for r in wc), 2)
            out["code_draft"] = bt.draft_rate(wc)
            out["code_tps_list"] = [r["decode_tps"] for r in wc]
            out["code_text_head"] = wc[-1]["text"][:120]

            if spec["pf"]:
                nprompt = f"[COLD-PF2 {tag} {time.time():.3f}] " + with_needles(r1.PF16K_BODY) + "\n\n另外请回答：松林观测站和鹭岛气象站的通行暗号分别是什么？"
                p1 = ask_model(nprompt, 150, "none")
                out["pf_prompt_n"] = p1["prompt_n"]
                out["pf_cold_tps"] = p1["prefill_tps"]
                out["pf_decode"] = p1["decode_tps"]
                out["needle_hits"] = ["赤松-3091" in p1["text"], "白鹭-7742" in p1["text"]]
                out["needle_text"] = p1["text"][-160:]

            print(
                f"[{tag}] startup={out['startup_s']}s short={out['short_decode']} ({out['short_tps_list']}, draft {out['short_draft']}%) "
                f"code={out['code_decode']} ({out['code_tps_list']}, draft {out['code_draft']}%)"
                + (f" coldPF={out['pf_cold_tps']} needles={out['needle_hits']}" if spec["pf"] else "")
                + f" VRAMfree={out['gpu_free_mib']}",
                flush=True,
            )
    finally:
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
            ("qsa_rows", r"[^\r\n]*QSA_ROWS[^\r\n]+"),
            ("errors", r"[^\r\n]*(?:CUDA error|launch failed|refuses the start|out of memory)[^\r\n]+"),
        ]:
            m = re.findall(pat, txt)
            out["eng_" + key] = m if key in ("mtp_q4", "errors") else (m[-1][:240] if m else "")
        ram_m = re.findall(r"expert tiers:[^\r\n]+", txt)
        out["eng_last_expert_tiers"] = ram_m[-1] if ram_m else ""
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
