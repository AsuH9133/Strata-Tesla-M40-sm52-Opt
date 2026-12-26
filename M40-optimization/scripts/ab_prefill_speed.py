import json
import pathlib
import re
import subprocess
import sys
import time
import urllib.request

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import ab_tune as bt
import ab_next_round as r1

M40 = HERE.parent
OUT_FILE = M40 / "bench-results" / "ab_prefill_speed.jsonl"

CONV_ARGS = {
    "arg:--conversation-cache-rewind-keep": "4096",
    "arg:--conversation-cache-mib": "8192",
    "arg:--conversation-cache-slots": "8",
    "arg:--conversation-spill-mib": "0",
}
ASYNC_ENV = {
    "env:STRATA_PARK_HOST_MEMCPY": "1",
    "env:STRATA_CKPT_ASYNC": "1",
    "env:STRATA_CKPT_GATHER": "1",
}

LEGS = [
    ("base", {}),
    ("pf8192", {"arg:--prefill": "8192"}),
    ("async_memcpy", ASYNC_ENV),
    ("conv_tune", CONV_ARGS),
    ("pf_combo", {**ASYNC_ENV, **CONV_ARGS, "arg:--prefill": "8192"}),
]


def prom_stats():
    txt = urllib.request.urlopen("http://127.0.0.1:8080/metrics/prometheus", timeout=10).read().decode("utf-8")
    out = {}
    for line in txt.splitlines():
        if line.startswith("llamacpp:") and not line.startswith("llamacpp:prompt_tokens_seconds"):
            parts = line.split()
            if len(parts) >= 2:
                try:
                    out[parts[0]] = float(parts[-1])
                except ValueError:
                    pass
    return out


def chat(model, messages, max_tokens, effort="high"):
    body = json.dumps({
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "reasoning_effort": effort,
        "temperature": 0,
    }).encode("utf-8")
    req = urllib.request.Request("http://127.0.0.1:8080/v1/chat/completions",
                                 data=body, headers={"Content-Type": "application/json"})
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=600) as r:
        resp = json.load(r)
    wall = time.time() - t0
    msg = (resp.get("choices") or [{}])[0].get("message") or {}
    t = resp.get("timings") or {}
    usage = resp.get("usage") or {}
    return {
        "content": msg.get("content") or "",
        "has_reasoning": bool(msg.get("reasoning_content")),
        "prompt_n": t.get("prompt_n"),
        "cache_n": (usage.get("prompt_tokens_details") or {}).get("cached_tokens"),
        "prompt_ms": t.get("prompt_ms") or 0.0,
        "prefill_tps": t.get("prompt_per_second") or 0.0,
        "decode_tps": t.get("predicted_per_second") or 0.0,
        "wall_s": round(wall, 2),
    }


def run_leg(tag, over):
    overrides = dict(over)
    stamp = time.strftime("%H%M%S")
    name = f"pf_{tag}_{stamp}"
    server_log = bt.LOG_DIR / f"{name}_server.log"
    engine_log = bt.LOG_DIR / f"{name}_engine.log"
    tmp_cfg = bt.build_config(name, overrides, engine_log)
    model = json.loads(tmp_cfg.read_text(encoding="utf-8"))["model_name"]
    if bt.port_busy(8080):
        raise RuntimeError("port 8080 busy before " + tag)

    cmd = [str(bt.PY), str(bt.SERVER), "--engine", "strata", "--config", str(tmp_cfg), "--port", "8080"]
    proc = None
    out = {"tag": tag, "ts": stamp, "over": over}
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
            if not ready:
                raise RuntimeError("not ready in 300s")
            time.sleep(1)
            out["gpu_used_mib"], out["gpu_free_mib"] = bt.gpu_free_mib()

            # 1) pure cold prefill on fresh nonces
            cold4 = chat(model, [{"role": "user", "content": f"[COLD4K {tag} {time.time():.3f}] " + bt.SHORT_BODY + "\n\n请用三句话总结以上内容的核心观点。"}], 60, "none")
            out["cold4k_tps"] = cold4["prefill_tps"]
            out["cold4k_n"] = cold4["prompt_n"]
            out["cold4k_ms"] = round(cold4["prompt_ms"], 1)

            cold14 = chat(model, [{"role": "user", "content": f"[COLD14K {tag} {time.time():.3f}] " + r1.PF16K_BODY + "\n\n请用三句话总结。"}], 60, "none")
            out["cold14k_tps"] = cold14["prefill_tps"]
            out["cold14k_n"] = cold14["prompt_n"]
            out["cold14k_ms"] = round(cold14["prompt_ms"], 1)
            time.sleep(2)

            # 2) prometheus delta for workload B + C (exact UI run-average numerator & denominator)
            p0 = prom_stats()

            # Scenario B: 6-turn thinking conversation, client strips reasoning_content
            doc = r1.PF16K_BODY[: len(r1.PF16K_BODY) // 2]
            hist = [{"role": "system", "content": "你是严谨的工程顾问。以下是参考笔记：\n" + doc}]
            qs = [
                "基于笔记，先谈谈量化中精度与内存的取舍，并记住暗号「青松-1234」。",
                "我补充一句：刚才提到的暗号青松对应的数字是什么？另外再简述缓存一致性。",
                "如果我们要在 24GB 显存的旧卡上部署这个模型，你会给出哪三条建议？",
                "请把上面三条建议浓缩成一句口诀，并且再次确认暗号「青松-1234」。",
                "假设团队只有 3 个人，落地顺序怎么排？简要说明理由。",
                "最后请把本轮对话中提到的暗号完整重复一次，并用一句话收尾。",
            ]
            b_rows = []
            for i, q in enumerate(qs):
                hist.append({"role": "user", "content": f"[turn {i+1} sid={tag}{stamp}] " + q})
                r = chat(model, hist, 220, "high")
                # mimic clients that strip reasoning_content from history
                hist.append({"role": "assistant", "content": r["content"]})
                b_rows.append({"t": i + 1, "pms": round(r["prompt_ms"], 1), "pn": r["prompt_n"], "cache": r["cache_n"]})
            out["turns_B"] = b_rows

            # Scenario C: two separate conversations interleaved (3 turns each)
            convA = [{"role": "user", "content": f"[SESS-A {stamp}] " + bt.SHORT_BODY[:1800] + "\n\n先给这个话题起个标题。"}]
            convB = [{"role": "user", "content": f"[SESS-B {stamp}] " + bt.SHORT_BODY[1800:3600] + "\n\n请列出其中的关键数字。"}]
            c_rows = []
            for k in range(3):
                for label, cv in (("A", convA), ("B", convB)):
                    cv.append({"role": "user", "content": f"[{label} 追加 {k+1} {stamp}] 请再补充两点建议，简短回答。"})
                    r = chat(model, cv, 120, "none")
                    cv.append({"role": "assistant", "content": r["content"]})
                    c_rows.append({"s": label, "k": k, "pms": round(r["prompt_ms"], 1), "pn": r["prompt_n"], "cache": r["cache_n"]})
            out["turns_C"] = c_rows

            p1 = prom_stats()
            dtok = p1.get("llamacpp:prompt_tokens_total", 0) - p0.get("llamacpp:prompt_tokens_total", 0)
            dsec = p1.get("llamacpp:prompt_seconds_total", 0) - p0.get("llamacpp:prompt_seconds_total", 0)
            out["workload_new_toks"] = dtok
            out["workload_prompt_s"] = round(dsec, 3)
            out["workload_run_avg_tps"] = round(dtok / dsec, 1) if dsec > 0 else 0
            # also pure sum of prompt_ms for scenario B vs C
            out["B_pms_sum"] = round(sum(x["pms"] for x in b_rows), 0)
            out["C_pms_sum"] = round(sum(x["pms"] for x in c_rows), 0)
            out["B_pn_sum"] = sum(x["pn"] or 0 for x in b_rows)
            out["C_pn_sum"] = sum(x["pn"] or 0 for x in c_rows)

            print(
                f"[{tag}] cold4K={out['cold4k_tps']} (n={out['cold4k_n']}, {out['cold4k_ms']}ms) "
                f"cold14K={out['cold14k_tps']} ({out['cold14k_ms']}ms) | "
                f"workload_run_avg={out['workload_run_avg_tps']} (new={dtok:.0f}, psec={dsec:.2f}s) "
                f"B_pms={out['B_pms_sum']} C_pms={out['C_pms_sum']} VRAMfree={out['gpu_free_mib']}",
                flush=True,
            )
    finally:
        if proc is not None:
            bt.cleanup_server(proc, tmp_cfg)
        txt = engine_log.read_text(encoding="utf-8", errors="ignore") if engine_log.exists() else ""
        out["eng_prompt_lines"] = re.findall(r"strata serve: prompt [^\r\n]+", txt)
        out["eng_spills"] = re.findall(r"[^\r\n]*spilled[^\r\n]+", txt)
        out["eng_evictions"] = re.findall(r"[^\r\n]*evictions=[1-9][^\r\n]+", txt)
        out["eng_park_not_needed"] = len(re.findall(r"park not needed", txt))
        out["eng_ckpt_pool_lines"] = len(re.findall(r"checkpoint pool: this request", txt))
        out["eng_errors"] = re.findall(r"[^\r\n]*(?:CUDA error|launch failed|refuses the start|out of memory)[^\r\n]+", txt)
        tmp_cfg.unlink(missing_ok=True)
        with OUT_FILE.open("a", encoding="utf-8") as f:
            f.write(json.dumps(out, ensure_ascii=False) + "\n")
        print(f"[{tag}] done. spills={len(out['eng_spills'])} evict_lines={len(out['eng_evictions'])} park_skip={out['eng_park_not_needed']} port_busy={bt.port_busy(8080)}", flush=True)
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
