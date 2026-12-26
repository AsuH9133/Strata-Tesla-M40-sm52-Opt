# Tesla M40 (sm_52) 优化与编译资产汇总

本目录把散落在各处的 M40 优化资产统一归集，并说明各来源项目的真实作用。所有内容自包含，不依赖 `D:\VibeCoding\Strata-src`（那份是早期手工重建，已归档在 `patches/` 作历史参考）。

## 一、各来源项目的真实作用（重新审视）

| 项目 | 位置 | 实际作用 |
|---|---|---|
| **本项目 GitHub** `AsuH9133/Strata-Tesla-M40-sm52` | 当前工作区 | **权威来源**。`m40-speedopt` 分支含 56 tok/s 的全部补丁和官方构建工具链。最初的判断「老版源码跑不了 Qwen4」是错的——那只是 `main` 分支；speedopt 在另一分支 |
| 本机安装版 `Strata-M40` | `D:\Program Files\Strata-M40` | 控制端 + 标准预编译引擎（0.1.79 q4_lite）。**无 sm_52 speedopt**，是 44 tok/s 的那份。控制端和 API 服务仍靠它 |
| `Scream-P100` | `D:\VibeCoding\Scream-P100` | **仅参考**。q4e/split 是双卡引擎，单卡 M40 用不了。价值在于指出「编译层优化」方向，但具体补丁不适用 |
| `Strata-src` | `D:\VibeCoding\Strata-src` | 早期手工克隆 v0.2.31 + 自制补丁。方向对但不完整（漏了 exp_mode mode-8 表），已被本目录的官方 v0.2.32 源码取代 |

关键结论：**56 tok/s 来自编译进内核的 mode-8 down-ws 表**，不是内容或缓存技巧。历史日志证据：21:41 切换本地编译引擎后，decode 中位数 49.2 → 60.4 tok/s，草稿接受率却是相同的 90.5% vs 89.6%。

## 二、目录结构

```
M40-optimization/
├── README.md                 本文件
├── engine-source/            官方 v0.2.32 引擎源码（从 m40-speedopt 分支导出）
│   ├── engine/               编译输入，-DSTRATA_GEOMETRY=q4_lite（入库）
│   └── build-m40-perf/       本机编译产物 strata.exe（114MB，被 .gitignore 排除，不入库）
├── m40-toolchain/            官方 m40/ 目录（25 个文件）
│   ├── _toolchain.bat        自动探测本机 VS/SDK/CUDA/CMake/Ninja
│   ├── build-q4lite-ninja.bat 官方 q4_lite 引擎构建脚本
│   ├── make_profile.py       用占位符生成本机 profile
│   ├── ab_bench.py           官方 A/B 测试工具
│   ├── ab-results.jsonl      官方实测原始记录
│   └── M40-sm52-*.md         中文技术留档
├── configs/                  启动配置 JSON（5 份）
├── scripts/                  启动 bat + 测试脚本（ab_test.py / bench_speed.py）
├── patches/                  历史手工补丁脚本（含构建脚本），仅作参考
├── bench-results/            优化测试汇总.md + ab_results.csv
├── docs/                     官方文档副本
│   └── research-repos/       深度复查时研究的 5 个仓库（去 .git，只留 README/patch/脚本/实测文档）
└── logs/                     实测日志（*.log 被 .gitignore 排除，不入库）
```

## 三、三个 speedopt 补丁（已编进 engine-source）

均在 `engine/` 源码内，来自 `m40-speedopt` 分支 commit `dcd802b3e`：

| 文件 | 改动 | 作用 |
|---|---|---|
| `iq_kernels.cu` `exp_mode()` | `p100 = (... \|\| major == 5)` | **mode-8 down-ws 表，+21% decode（主力）** |
| `iq_kernels.cu` `down_ws_on()` | `per_dev = (... \|\| major == 5)` | staged down-ws rows |
| `qsa_pattn.cu` `sm6x_device()` | `cc == 6 \|\| cc == 5` | sm_52 用 sm6x prompt-attention 内核 |
| `prefill/gemm.cu` `dense_f32_on()` | `cc >= 52` | cublasSgemm dense projections |

另有编译必需的 `vhead_bitplane.cu` atomicAdd(double) CAS 回退（见官方 `m40-sm52-v029.patch`）。

## 四、复现编译

官方脚本自动探测工具链，不硬编码路径：

```bat
cd M40-optimization\m40-toolchain
set STRATA_ROOT=<本目录的 engine-source 上级>
build-q4lite-ninja.bat
```

需要 CUDA 12.x（13 已移除 Maxwell）+ MSVC 2022 Build Tools + CMake + Ninja。CMake 选项见 `build-q4lite-ninja.bat`：`STRATA_GEOMETRY=q4_lite`、`STRATA_NATIVE_EXPERTS=ON`、`STRATA_EXPERIMENTAL_SM60=ON`、`CMAKE_CUDA_ARCHITECTURES=52`。

## 五、启动（56 tok/s）

双击 `scripts\启动-GSQ-RCO-56tok-speedopt版.bat`，或：

```
configs\strata-gsq-rco-iq3_s-speedopt.json
```

该配置指向本目录 `engine-source\build-m40-perf\strata.exe`。**必须用 GSQ-RCO IQ3_S 模型**——mode-8 表针对 IQ 量化，abliterated 是 Q4_K 专家吃不到这个收益。

实测（GSQ-RCO IQ3_S，speedopt 引擎）：关思考 63 tok/s、开思考 56 tok/s、重复文本 70 tok/s、真正冷启动首请求（0 缓存）52 tok/s。warm-up 从标准引擎 12:164ms 降到 12:127ms。

### 思考档位（reasoning_effort）

Qwen4-35B-A3B 的模板只认四档（见控制端 `serve/qwen4_dialect.py`）：

| 模板值 | 含义 | 客户端可用写法 |
|---|---|---|
| `xhigh` | 超高（思考最长，模板默认值） | `xhigh` / `max` / `maximum` |
| `high` | 高 | `high` / `medium` |
| `low` | 低 | `low` |
| `off` | 关闭思考 | `off` / `none` / `minimal` / `disabled` / `false`，或 `enable_thinking: false` |

配置里 `"effort": "high"` 不是最高档；要"超高"用 `xhigh`（或在请求里传 `reasoning_effort: "xhigh"`/`"max"`）。注意思考越长会占用更多 decode token——追求 tok/s 时关思考最快。

### Swift-Heretic Cyber-Lora 模型（2026-12-21 加入）

`启动-Swift-Heretic-IQ3_S-speedopt.bat` → `configs/strata-swift-heretic-iq3_s-speedopt.json`。来源 HF `PurpleYoba/swift-qwen4-35b-a3b-heretic-cyber-lora-gsq-rco-iq3-s`，同为 GSQ-RCO IQ3_S，走 mode-8 表。它是 Swift（思考更短）+ Heretic（去拒答）+ Cyber-Frost LoRA（安全/工具/数学）。

- 仓库 87GB 只需下 2 个分片：00001 主权重（16.1GB）+ 00002 PLE/ngram 表（10.7GB）。MTP 头、router、embedding、tokenizer 与本地原版字节一致，可复用 `mtp-rt-blk40`。
- 本地处理：`qwen4_split_gguf.py` → `trunk40-swift-heretic-IQ3_S.gguf`，`iq_pack.py --compat-bf16` → `D:\models\packs\qwen4-35b-a3b-swift-heretic-iq3_s`（2.2GB）。
- 实测（speedopt 引擎）：开思考 53.7、关思考 61.8、重复文本 72.1 tok/s（草稿 94%）——比原版 GSQ-RCO 略快，因 Swift 思考更短、草稿接受率更高。warm-up `12:122ms`。
- 下载脚本 `scripts/download_model.py`（8 线程断点续传）保留作备用。

### 1M 上下文 + 图片输入（2026-12-22 更新）

该配置已改为 1M 上下文并支持图片输入。改动（在 `args` 和 `args_written` 里都写）：
- `--max-context 1048576`（原 262144）
- `--rope-scaling yarn` + `--rope-scale 4`（1M 是训练长度 262144 的 4 倍；setup 的惯例是 factor = 最终上下文 / 262144。不加这两个参数超长上下文会退化）

图片输入靠 `--vision` + `vision` 段（`mmproj-BF16.gguf` + `strata-vision.exe`），本次改动前就已开启，启动时日志有 `strata-vision: own tower ... loaded`。API 用标准 `image_url` 的 `data:image/png;base64,...` 即可，实测能正确识别图片内容。

实测（本机 47.7 GiB RAM / M40 24GB）：启动横幅 `context 1048576 tokens, images on`；`rope scaling yarn, factor 4`；KV 常驻 32768、其余在 10.31 GiB pinned RAM；专家缓存 10240 slots 满额，显存剩 6180 MiB（健康，未触发文档警告的 0 MiB 七倍降速）。图片请求正常返回。

注意：1M 上下文只代表能装下这么长的上下文，不代表长上下文不降速。实测 8K 50.0 / 32K 48.6 / 71K 44.0 tok/s（详见 `bench-results/优化测试汇总.md` 末节）。

### 1M 上下文内存与 PLE 驻留调优（2026-12-23）

1M 上下文下原配置每次启动都会遇到同一个死结：1M int8 KV 常驻 pinned RAM 10.31 GiB，加上 PLE 表锁内存 10.73 GiB 与系统占用后，剩余物理内存不足 20.22 GiB 专家池 + 控制端默认强塞的 `STRATA_RAM_KEEP_GIB=8`（合计要求 28.22 GiB 可用内存）。结果是每次启动白等 20 秒专家池超时、放弃专家池，并把刚锁好的 10.73 GiB PLE 表释放锁退回 SSD 直读，启动耗时约 48 秒。

修复（已写入 `strata-swift-heretic-iq3_s-speedopt.json` 的 `args`、`args_written` 和 `env`）：
- `args` / `args_written` 增加 `"--ple-io", "ram"` 和 `"--resident-experts"`：显式指定 PLE 锁在内存；10240 个专家本来就 100% 在显存，跳过无用的 20.22 GiB 主机全量专家池分配，只保留 2.34 GiB 常驻内存副本供 prompt 借用槽位使用（运行期 0 次专家文件读取）。
- `env` 增加 `"STRATA_RESIDENT_HEADROOM_GIB": "4"`；保留 `--kv int8`、`--kv-resident 32768`、`STRATA_SPEC_COST=1` 和原有 env 开关组。

同日还修复了目录移动（`M40-optimization` 移入 `Strata-Tesla-M40/`）造成的路径失效：JSON 的 `exe`/`cwd`/`lib_dirs`/`log` 已更新到新位置；所有 `启动-*.bat` 改用 `%~dp0` 相对路径引用 `--config`，均为纯 CRLF。

实测（1M 上下文 + YaRN4，M40 24GB / 47.7 GiB RAM，对比同日原配置）：

| 指标 | 原配置（仅修路径） | 调优后 |
|---|---:|---:|
| 启动到就绪 | 48.0 s | **21.0 s**（bat 实测 22 s） |
| 专家池失败 / PLE 锁丢失 | 每次都发生 | **不再发生**（PLE 10.73 GiB 常驻锁定） |
| 35K 上下文 decode | 46.35 tok/s | **50.3 tok/s（+8.5%）** |
| 66K 上下文 decode（双针检索） | 53.9 tok/s | **58.3 tok/s（+8.2%）** |
| 66K 冷 prefill | 395.0 tok/s | **395.1 tok/s（持平）** |
| 65,943 token 双针检索 / 图片识别 | 2/2 全对，红蓝全对 | **2/2 全对且答案逐字一致，红蓝全对** |
| 加载后空闲物理内存 / 空闲显存 | 15.3 GiB / 6127 MiB | 9.75 GiB / 6108 MiB |

已实测不采纳的备选：`q4_0` 或 `k8v4` KV 会让 35K 上下文草稿接受率掉到 ~61–64%（长 decode 45–46）；`--kv-resident 65536` 长 decode 降到 45.05；关掉 `STRATA_SPEC_COST=1` 或 `qwen4_mtp_spec=4` 长 decode 降到 ~45.3。复现脚本见 `scripts/ab_tune.py` 和 `scripts/verify_tuned.py`。

## 六、克隆后必读

- 引擎二进制 `build-m40-perf/strata.exe`（114MB）**不入库**（GitHub 单文件 100MB 限制）。克隆后按第四节本机编译，或从项目 Release 下载对应引擎；配置里的 `exe`/`cwd`/`lib_dirs` 指向本机绝对路径，换机器需相应修改。
- 实测日志（`logs/*.log`）同样不入库。

## 七、版本说明

- 官方 speedopt 引擎 build_id `v0.2.32-sm52-local`，SHA256 `9e13959e8a...`（125743104 字节）
- 本目录 `build-m40-perf\strata.exe` 是用导出的 v0.2.32 源码在本机编译的 speedopt 引擎（114MB）——与官方同源，本机编译环境 CUDA 12.9
- 控制端仍用 `D:\Program Files\Strata-M40\control`（引擎只替换 `exe`/`cwd`/`lib_dirs` 三个字段）

## 八、当前生产配置与 v0.2.41 sm_52 引擎（2026-12-26）

`configs/strata-swift-heretic-iq3_s-speedopt.json` 现已指向自编译 v0.2.41（引擎 0.1.93）的 `Strata-v0241-sm52/build-sm52/strata.exe`。sm_52 所需的 6 个源码补丁以 `patches/m40-sm52-v0241.patch` 入库，用 `patches/build-sm52-v0241.bat` 在 CUDA 12.9 + MSVC 2022 + Ninja 下复现编译（`STRATA_GEOMETRY=q4_lite`、`STRATA_EXPERIMENTAL_SM60=ON`、`STRATA_NATIVE_EXPERTS=ON`、`STRATA_Q6K_EXPERTS=ON`、`STRATA_Q4S=ON`、`CMAKE_CUDA_ARCHITECTURES=52`）。

相对 2026-12-23 版本，经多轮交错 A/B 验证并已落地的改动：

| 改动 | 实测收益 |
|---|---|
| 去掉误配的 `--rope-scaling yarn --rope-scale 4`（模型原生 1M 上下文） | 65,956 token 双针 2/2 精确命中，答案逐字一致，消除 YaRN 幅值修正 |
| `--no-prefill-borrow` | 14K 冷 prefill 424.9 → 436.3 tok/s（+2.6%），prefill RAM 专家 0 blobs，多出约 2.35 GiB 空闲物理内存；10240/10240 专家仍 100% 驻留显存 |
| `STRATA_NO_MMVQ_ROWS2=1`（sm_52 漏掉的 rows1 默认） | 固定宽度 warm-up width 12 从 123 ms → 115–116 ms（-6%），每行输出逐位一致 |
| `--mtp-q4 all` + `drafting: "manual"` | 草稿头每步读取 170.3 → 116.8 MiB（-31.5%），保留完整 106k 中英日韩词表与 MTP `--spec 3`，草稿接受率不降 |
| `--conversation-cache-rewind-keep 4096`、`--conversation-cache-mib 8192`、`--conversation-cache-slots 8`、`--conversation-spill-mib 0` | 跳过整段会话 park、会话缓存 4 GiB/4 槽 → 8 GiB/8 槽并禁 SSD 溢出；零显存代价、decode 无损 |
| `--pool-affinity p-cores --pool-workers 4` | 从 9 worker（含 E 核）收敛到 4 个 P 核，性能无损，给系统留出 1P+8E |

回退点保存在 `bench-results/strata-swift-heretic-iq3_s-speedopt.before-*.json`；全部实测数据、结论与已否决项见 `bench-results/优化测试汇总.md`，复现脚本见 `scripts/ab_*.py`（`ab_tune.py` 为通用 A/B 框架）。
