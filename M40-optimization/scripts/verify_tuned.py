import base64
import json
import pathlib
import statistics
import struct
import subprocess
import sys
import time
import urllib.request
import zlib

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import ab_tune as bt


def png_data_url(w, h, rgb):
    raw = b"".join(b"\x00" + bytes(rgb) * w for _ in range(h))

    def chunk(tag, data):
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)

    png = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)) + chunk(b"IDAT", zlib.compress(raw)) + chunk(b"IEND", b"")
    return "data:image/png;base64," + base64.b64encode(png).decode()


def ask_vision(model, url, question):
    body = json.dumps({
        "model": model,
        "messages": [{"role": "user", "content": [
            {"type": "image_url", "image_url": {"url": url}},
            {"type": "text", "text": question},
        ]}],
        "max_tokens": 80,
        "reasoning_effort": "none",
        "temperature": 0,
    }).encode("utf-8")
    req = urllib.request.Request("http://127.0.0.1:8080/v1/chat/completions",
                                 data=body, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=300) as r:
        resp = json.load(r)
    return ((resp.get("choices") or [{}])[0].get("message") or {}).get("content") or ""


def needle_prompt():
    rows = bt.LONG_BODY
    chunks = rows.split("\n")
    # 目标约 6.5 万 token（约 18 万汉字），按段数放大
    target_lines = int(len(chunks) * 1.85)
    parts = []
    for i in range(target_lines):
        if i == int(target_lines * 0.15):
            parts.append("【内部备忘】特别暗号蓝狐对应的通行代码是“赤松-3091”，请勿遗忘。")
        if i == int(target_lines * 0.80):
            parts.append("【内部备忘】容灾系统的备用密钥是“白鹭-7742”，仅授权人员可用。")
        parts.append(chunks[i % len(chunks)])
    return "\n".join(parts) + "\n\n问题：1）暗号蓝狐对应的通行代码是什么？2）备用密钥是什么？请只按“1: xxx；2: xxx”格式简短回答。"


def run(mode):
    overrides = {} if mode == "base" else {
        "arg:--ple-io": "ram",
        "flag:--resident-experts": "1",
        "env:STRATA_RESIDENT_HEADROOM_GIB": "4",
    }
    stamp = time.strftime("%H%M%S")
    name = f"verify_{mode}_{stamp}"
    server_log = bt.LOG_DIR / f"{name}_server.log"
    engine_log = bt.LOG_DIR / f"{name}_engine.log"
    tmp_cfg = bt.build_config(name, overrides, engine_log)
    model = json.loads(tmp_cfg.read_text(encoding="utf-8"))["model_name"]
    if bt.port_busy(8080):
        raise SystemExit("port 8080 busy")
    cmd = [str(bt.PY), str(bt.SERVER), "--engine", "strata", "--config", str(tmp_cfg), "--port", "8080"]
    t0 = time.time()
    proc = None
    out = {"mode": mode}
    try:
        with server_log.open("w", encoding="utf-8") as lf:
            proc = subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT, cwd=str(bt.CTL))
            end = time.time() + 240
            while time.time() < end:
                txt = server_log.read_text(encoding="utf-8", errors="ignore") if server_log.exists() else ""
                if "ready: http" in txt:
                    break
                if proc.poll() is not None:
                    raise RuntimeError("server exited early")
                time.sleep(1)
            out["startup_s"] = round(time.time() - t0, 1)
            time.sleep(1)
            eng = engine_log.read_text(encoding="utf-8", errors="ignore")
            out["arena_fail"] = "not enough RAM for the expert arena" in eng
            out["ple_ram"] = "PLE table locked in RAM" in eng and not out["arena_fail"]
            out["ram_free_gib"] = bt.avail_ram_gib()
            out["gpu_used_mib"], out["gpu_free_mib"] = bt.gpu_free_mib()
            print(f"[{mode}] startup={out['startup_s']}s arena_fail={out['arena_fail']} ple_ram={out['ple_ram']} RAMfree={out['ram_free_gib']} VRAMfree={out['gpu_free_mib']}", flush=True)

            ask_model = lambda p, mt, eff: bt.ask(model, p, mt, eff)
            nonce = f"[复测 {stamp}] "
            ask_model(nonce + bt.SHORT_BODY, 300, "none")
            ws = [ask_model(nonce + bt.SHORT_BODY, 300, "none") for _ in range(3)]
            out["short_decode"] = round(statistics.median(r["decode_tps"] for r in ws), 2)
            out["short_draft"] = bt.draft_rate(ws)
            print(f"[{mode}] short repeat decode={out['short_decode']} draft={out['short_draft']}%", flush=True)

            nonce2 = f"[长文复测 {stamp}] "
            ask_model(nonce2 + bt.LONG_BODY, 200, "none")
            wl = [ask_model(nonce2 + bt.LONG_BODY, 200, "none") for _ in range(2)]
            out["long35k_decode"] = round(statistics.median(r["decode_tps"] for r in wl), 2)
            out["long35k_draft"] = bt.draft_rate(wl)
            print(f"[{mode}] long35k decode={out['long35k_decode']} draft={out['long35k_draft']}%", flush=True)

            hp = nonce2 + "请对比分析分层内存架构与分布式缓存一致性协议之间的设计共性，给出深入的技术论证。" + bt.SHORT_BODY
            h1 = ask_model(hp, 800, "high")
            h2 = ask_model(hp, 800, "high")
            out["effort_high_decode"] = round(statistics.median([h1["decode_tps"], h2["decode_tps"]]), 2)
            out["effort_high_tokens"] = [h1["predicted_n"], h2["predicted_n"]]
            out["effort_high_draft"] = bt.draft_rate([h1, h2])
            print(f"[{mode}] effort=high decode={out['effort_high_decode']} tokens={out['effort_high_tokens']} draft={out['effort_high_draft']}%", flush=True)

            np = needle_prompt()
            nt0 = time.time()
            n1 = ask_model(np, 120, "none")
            n1_wall = round(time.time() - nt0, 1)
            n2 = ask_model(np, 120, "none")
            t_needles = round(statistics.median([n1["decode_tps"], n2["decode_tps"]]), 2)
            t_needles_draft = bt.draft_rate([n1, n2])
            out["needle_prompt_n"] = n1["prompt_n"]
            out["needle_cold_prefill_tps"] = n1["prefill_tps"]
            out["needle_cold_wall_s"] = n1_wall
            out["needle_hit"] = ("赤松-3091" in n1["text"], "白鹭-7742" in n1["text"])
            out["needle_text"] = n1["text"][:200]
            out["needle65k_decode"] = t_needles
            out["needle65k_draft"] = t_needles_draft
            print(f"[{mode}] needle prompt_n={n1['prompt_n']} prefill={n1['prefill_tps']} ({n1_wall}s) decode={t_needles} draft={t_needles_draft}% hit={out['needle_hit']} text={n1['text'][:120]!r}", flush=True)

            v1 = ask_vision(model, png_data_url(64, 64, (230, 20, 20)), "这张图片是什么颜色？只回答颜色名称。")
            v2 = ask_vision(model, png_data_url(64, 64, (20, 60, 230)), "这张图片是什么颜色？只回答颜色名称。")
            out["vision_answers"] = [v1[:80], v2[:80]]
            print(f"[{mode}] vision answers={out['vision_answers']}", flush=True)
    finally:
        if proc is not None:
            bt.cleanup_server(proc, tmp_cfg)
        tmp_cfg.unlink(missing_ok=True)
        with open(bt.RESULTS.parent / "verify_tuned_results.json", "a", encoding="utf-8") as f:
            f.write(json.dumps(out, ensure_ascii=False) + "\n")
        print(f"[{mode}] done, cleaned. port_busy={bt.port_busy(8080)}", flush=True)


if __name__ == "__main__":
    run(sys.argv[1])
