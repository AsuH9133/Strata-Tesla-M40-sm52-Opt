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
OLD_EXE = M40 / "engine-source" / "build-m40-perf" / "strata.exe"
NEW_EXE = pathlib.Path(r"D:\VibeCoding\Strata-Tesla-M40-sm52\Strata-v0241-sm52\build-sm52\strata.exe")
OUT_FILE = M40 / "bench-results" / "ab_v0241_results.jsonl"


def grab_engine_facts(engine_log):
    txt = engine_log.read_text(encoding="utf-8", errors="ignore") if engine_log.exists() else ""
    facts = {}
    patterns = {
        "info_line": r"INFO .*",
        "prefill_line": r"strata generate: pre-filled [^\r\n]+",
        "arena_fail_line": r"[^\r\n]*not enough RAM for the expert arena[^\r\n]*",
        "ple_lock_line": r"[^\r\n]*PLE table locked in RAM[^\r\n]*",
        "complement_lines": r"[^\r\n]*(?:complement|resident RAM|resident experts)[^\r\n]*",
        "ready_line": r"[^\r\n]*READY[^\r\n]*",
        "mode8_line": r"[^\r\n]*(?:mode 8|mode-8|SM60 table|expert table)[^\r\n]*",
        "error_lines": r"[^\r\n]*(?:error|failed|fatal)[^\r\n]*",
    }
    for k, pat in patterns.items():
        m = re.findall(pat, txt, flags=re.I if k == "error_lines" else 0)
        facts[k] = m[:12] if k.endswith("lines") else (m[-1][:300] if m else "")
    return facts


def run_leg(tag, exe, extra_overrides=None, full=True):
    overrides = dict(extra_overrides or {})
    overrides["cfg:exe"] = str(exe)
    overrides["cfg:cwd"] = str(exe.parent)
    overrides["cfg:lib_dirs"] = [str(exe.parent)]
    stamp = time.strftime("%H%M%S")
    name = f"ab241_{tag}_{stamp}"
    server_log = bt.LOG_DIR / f"{name}_server.log"
    engine_log = bt.LOG_DIR / f"{name}_engine.log"
    tmp_cfg = bt.build_config(name, overrides, engine_log)
    model = json.loads(tmp_cfg.read_text(encoding="utf-8"))["model_name"]
    if bt.port_busy(8080):
        raise SystemExit("port 8080 busy before leg " + tag)
    if not exe.is_file():
        raise SystemExit(f"missing exe: {exe}")

    cmd = [str(bt.PY), str(bt.SERVER), "--engine", "strata", "--config", str(tmp_cfg), "--port", "8080"]
    t0 = time.time()
    proc = None
    out = {"tag": tag, "exe": str(exe), "ts": stamp}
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
                    out["early_exit"] = proc.returncode
                    out["server_tail"] = txt[-3000:]
                    raise RuntimeError(f"server exited early: {proc.returncode}; tail={txt[-800:]}")
                time.sleep(0.5)
            out["startup_s"] = round(time.time() - t0, 2)
            if not ready:
                raise RuntimeError("server did not become ready within 300s")
            time.sleep(1)
            out["ram_free_gib"] = bt.avail_ram_gib()
            out["gpu_used_mib"], out["gpu_free_mib"] = bt.gpu_free_mib()
            eng_txt = engine_log.read_text(encoding="utf-8", errors="ignore")
            out["arena_fail"] = "not enough RAM for the expert arena" in eng_txt
            out["ple_ram"] = "PLE table locked in RAM" in eng_txt and not out["arena_fail"]
            print(f"[{tag}] startup={out['startup_s']}s arena_fail={out['arena_fail']} ple_ram={out['ple_ram']} RAMfree={out['ram_free_gib']} VRAMfree={out['gpu_free_mib']}", flush=True)

            ask_model = lambda p, mt, eff: bt.ask(model, p, mt, eff)
            nonce = f"[A/B {tag} {stamp}] "
            ask_model(nonce + bt.SHORT_BODY, 300, "none")
            ws = [ask_model(nonce + bt.SHORT_BODY, 300, "none") for _ in range(3)]
            out["short_decode"] = round(statistics.median(r["decode_tps"] for r in ws), 2)
            out["short_draft"] = bt.draft_rate(ws)
            print(f"[{tag}] short decode={out['short_decode']} draft={out['short_draft']}%", flush=True)

            if full:
                nonce2 = f"[A/B 长文 {tag} {stamp}] "
                ask_model(nonce2 + bt.LONG_BODY, 200, "none")
                wl = [ask_model(nonce2 + bt.LONG_BODY, 200, "none") for _ in range(2)]
                out["long35k_decode"] = round(statistics.median(r["decode_tps"] for r in wl), 2)
                out["long35k_draft"] = bt.draft_rate(wl)
                print(f"[{tag}] long35k decode={out['long35k_decode']} draft={out['long35k_draft']}%", flush=True)

                hp = nonce2 + "请对比分析分层内存架构与分布式缓存一致性协议之间的设计共性，给出深入的技术论证。" + bt.SHORT_BODY
                h1 = ask_model(hp, 800, "high")
                h2 = ask_model(hp, 800, "high")
                out["effort_high_decode"] = round(statistics.median([h1["decode_tps"], h2["decode_tps"]]), 2)
                out["effort_high_tokens"] = [h1["predicted_n"], h2["predicted_n"]]
                out["effort_high_draft"] = bt.draft_rate([h1, h2])
                print(f"[{tag}] effort=high decode={out['effort_high_decode']} tokens={out['effort_high_tokens']} draft={out['effort_high_draft']}%", flush=True)

                np = vt.needle_prompt()
                nt0 = time.time()
                n1 = ask_model(np, 120, "none")
                n1_wall = round(time.time() - nt0, 1)
                n2 = ask_model(np, 120, "none")
                out["needle_prompt_n"] = n1["prompt_n"]
                out["needle_cold_prefill_tps"] = n1["prefill_tps"]
                out["needle_cold_wall_s"] = n1_wall
                out["needle_hit"] = ["赤松-3091" in n1["text"], "白鹭-7742" in n1["text"]]
                out["needle_text"] = n1["text"][:200]
                out["needle65k_decode"] = round(statistics.median([n1["decode_tps"], n2["decode_tps"]]), 2)
                out["needle65k_draft"] = bt.draft_rate([n1, n2])
                print(f"[{tag}] needle prompt_n={n1['prompt_n']} prefill={n1['prefill_tps']} ({n1_wall}s) decode={out['needle65k_decode']} draft={out['needle65k_draft']}% hit={out['needle_hit']} text={n1['text'][:100]!r}", flush=True)

                v1 = vt.ask_vision(model, vt.png_data_url(64, 64, (230, 20, 20)), "这张图片是什么颜色？只回答颜色名称。")
                v2 = vt.ask_vision(model, vt.png_data_url(64, 64, (20, 60, 230)), "这张图片是什么颜色？只回答颜色名称。")
                out["vision_answers"] = [v1[:80], v2[:80]]
                print(f"[{tag}] vision answers={out['vision_answers']}", flush=True)
    finally:
        if proc is not None:
            bt.cleanup_server(proc, tmp_cfg)
        out["facts"] = grab_engine_facts(engine_log)
        tmp_cfg.unlink(missing_ok=True)
        with OUT_FILE.open("a", encoding="utf-8") as f:
            f.write(json.dumps(out, ensure_ascii=False) + "\n")
        print(f"[{tag}] leg finished, port_busy={bt.port_busy(8080)}, gpu={bt.gpu_free_mib()}", flush=True)
    return out


if __name__ == "__main__":
    legs = sys.argv[1:] or ["old", "new", "new_nounified"]
    for leg in legs:
        if leg == "old":
            run_leg("old", OLD_EXE, full=True)
        elif leg == "new":
            run_leg("new", NEW_EXE, full=True)
        elif leg == "new_nounified":
            run_leg("new_nounified", NEW_EXE, {"env:STRATA_UNIFIED_STARTUP": "0"}, full=False)
        elif leg == "old_nounified":
            run_leg("old_nounified", OLD_EXE, {"env:STRATA_UNIFIED_STARTUP": "0"}, full=False)
