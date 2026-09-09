# 交接文档:RD-Agent 可转债因子挖掘系统

> 交接时间:2026-09-04。目标:让下一个 AI(或人)无需对话历史即可继续跑因子挖掘、排查故障、升级系统。

## 1. 系统一句话

RD-Agent(Microsoft 开源研发智能体框架)运行在 Docker 里,定制了 `cb_factor` 场景:LLM 自动提出可转债因子假设 → 写代码 → 在 myAKShare 真实数据上执行 → 用 myAKShare 的 IC 框架评价 → 三层查重 → 反馈驱动下一轮进化。产出的因子 parquet 直接落进 myAKShare 因子仓库。

## 2. 位置与拓扑

| 东西 | 位置 |
|---|---|
| RD-Agent 仓库(含全部定制) | `C:\Users\Administrator\PycharmProjects\RD-Agent` |
| myAKShare(数据+因子仓库) | `C:\Users\Administrator\PycharmProjects\myAKShare` |
| 场景代码 | `rdagent/scenarios/cb_factor/`(prompts.yaml / scen.py / runner.py / proposal.py / loop.py / experiment.py / conf.py / seeded_loop.py) |
| Docker 镜像 | `rdagent:dev`(compose 构建,Dockerfile 在仓库根) |
| CPA(LLM 代理) | 容器 `cli-proxy-api`,宿主端口 18317,key `cpa-local-api-key-2026` |
| 因子输出 | `myAKShare/data_storage/warehouse/factors/convertible_bond/*.parquet`(格式:trade_date 列 × ts_code 列矩阵) |
| 运行 trace | Docker 卷 `rd-agent_rdagent-log`(容器内 /app/RD-Agent/log) |
| 运行时缓存/工作区 | Docker 卷 `rd-agent_rdagent-gitignore`(容器内 /app/RD-Agent/git_ignore_folder) |

**LLM 配置**(`.env`,已被 compose 注入):
- Chat:`CHAT_MODEL=openai/glm-5.3` → CPA → AgentRouter 中继(2026-09-08 从 gpt-5.6-luna(max) 切换)。单次调用 34s~12.5m(全 200 无空响应),coding 单轮 40-60 分钟属预期。别名 `glm-5.3[1m]` 可开 1M 上下文,当前 prompt 最大 ~1.5 万 token 用不到。
- Embedding:`openai/embedding-3` → 智谱官方 API(独立通道,需账户有余额;单条输入上限 3072 tokens、批量 ≤64 条)。
- `FACTOR_CoSTEER_MAX_LOOP=1`:CoSTEER 内循环 1 轮(提速;失败进负反馈,外层进化修正)。
- `CoSTEER_knowledge_base_path` / `CoSTEER_new_knowledge_base_path`(2026-09-08 新增):指向各自 worker 持久卷 `git_ignore_folder/cb_knowledge_base.pkl`。此前两路径为 None,知识图谱每 run 从 size=0 开始、退出即丢——embedding 纯花钱零收益。配置后编码成功/失败知识跨 run 累积。`.env` 由 `dotenv run` 每次 loop.py 启动重读,改后无需重启容器。

## 3. 常用命令(在 RD-Agent 目录,Git Bash)

```bash
# 进入容器交互
docker compose run rdagent

# 跑 N 轮挖掘(推荐分离模式,输出进卷不丢失)
docker compose run --rm -d --name cb-mine rdagent bash -c \
  "dotenv run -- python rdagent/scenarios/cb_factor/loop.py --loop_n 10 > /app/RD-Agent/git_ignore_folder/mine.log 2>&1"

# 监控(看进度)
docker exec cb-mine bash -lc "run=\$(ls -t /app/RD-Agent/log | head -1); ls -d \$run/Loop_* | wc -l"
MSYS_NO_PATHCONV=1 docker run --rm -v rd-agent_rdagent-gitignore:/gi busybox sh -c "grep 'Start Loop' /gi/mine.log | tail -3"

# 看新落库因子
ls -t ../myAKShare/data_storage/warehouse/factors/convertible_bond | head

# 体检(chat+embedding 全链路)
docker compose run --rm rdagent rdagent health_check --no-check-docker --no-check-ports
```

**Git Bash 大坑**:容器内绝对路径 `/gi/...` 会被 MSYS 转成 Windows 路径,前缀 `MSYS_NO_PATHCONV=1` 或用 `//gi/...`。

**读取某轮的因子评价结果**(trace 在卷里,需 docker cp 或在容器内读):
`<log_run>/Loop_N/running/cb factor eval result/*/*.pkl` → pandas DataFrame pickle(含 IC_mean/ICIR/max_abs_corr/is_redundant)。

## 4. 运行机制(读代码的地图)

一轮 = propose(提假设) → exp_gen(转因子规格 JSON) → coding(CoSTEER 生成 factor.py + 内部预检) → running(执行+IC评价+查重) → feedback(LLM总结) → record(写入 trace)。

关键约定:
- **因子代码接口**:模块实现 `calculate(df)->DataFrame(trade_date,ts_code,factor_value)`,`__main__` 块读快照写 `result.h5`(datetime/instrument MultiIndex 单列——框架评估器硬编码要求 datetime 索引层,别改)。
- **数据快照**:`git_ignore_folder/cb_snapshot.parquet`(33 列,68.5 万行,2018-2026)。注意 `conv_value`/`year_left` 是**构建时计算注入的**(视图原始列是空的),`ytm` 不可用,`remain_size` 单位是**元**。
- **三层查重**:① 名字(仓库 parquet 文件名) ② 提示(语义因子地图,scen.py 从 156 个构建器 docstring 提取) ③ 数值(月末截面 Spearman 全库扫描,阈值 0.9,`_redundancy_check`,结果列 `max_abs_corr/closest_factor/is_redundant`)。
- **缓存**(在 git_ignore_folder 卷,自动失效):`cb_snapshot.parquet`(改仓库结构需删)、`factor_monthend_cache.pkl`(因子数变化自动重建,~20s)、`cb_daily_cache_*.parquet`。
- **场景知识注入**(scen.py + prompts.yaml):转债领域知识(条款/估值/微观结构/生命周期)、语义因子地图、历史 IC 挖空指引(读 `myAKShare/data_storage/output/reports/factor_evaluation/factor_ic_summary.csv`)、真实数据画像(字段分位数/NaN率)。改知识 → 改 prompts.yaml,下次容器启动生效(entrypoint 会 rsync 源码)。
- **prompt 模板陷阱**:Jinja2 语法,JSON 示例必须用单大括号;**必须用 cb_factor 自己的 hypothesis_and_feedback/last_hypothesis_and_feedback 模板**(Qlib 的假设 result 是 Qlib 指标形状,我们的按因子分行,Loop_1+ 用 Qlib 模板必崩)。

## 5. 已修的坑(勿重复排查)

1. 9p 文件系统卡死:仓库直接 bind-mount 每个文件操作走网络 RPC,进程 D 状态假死。**已根治**:源码挂 `/app/RD-Agent-src` 仅作同步源,entrypoint(docker-entrypoint.sh)rsync 到容器本地 `/app/RD-Agent` 再运行;log/git_ignore_folder 用命名卷。
2. litellm 1.97 + Python 3.10 的 `ChatCompletionReasoningSummaryTextBlock` forward-ref 崩溃:Dockerfile 里给 litellm/types/utils.py 打补丁。
3. GPT-5 系不接受 temperature:Dockerfile `LITELLM_DROP_PARAMS=True`。
4. RD-Agent embedding 不支持独立通道:补丁在 `rdagent/oai/backend/litellm.py`(读 EMBEDDING_OPENAI_API_KEY/BASE_URL)+ health_check.py 同步。
5. json_target_type 校验拒收列表型 variables:variables 必须是 dict(prompt 已写明,解析器双兼容)。
6. `cb_daily_cache_path` 是 str 不能直接 .stem(已修,runner.py 顶部转 Path)。
7. 上一轮崩溃点:Loop_1+ 的 Qlib 模板假设(见第 4 节末条)。
8. 智谱 embedding-3 超长输入 400 错误码 1210("API 调用参数有误"):官方上限**单条 3072 tokens**(批量 64 条)。触发面有**两条路径**(2026-09-08 先后修复):① 知识写入 `update_success_task`→`create_embedding`(glm-5.3 啰嗦内容轮轮触发,15 轮全死);② 知识检索 `knowledge_management.query`→`llm_utils.calculate_embedding_distance_between_str_list`(查询文本=规格+反馈,也会超限,06:11 杀死 cb-mine 暴露)。修复:`zhipu_embedding_safe_truncate`(CJK 2.25 倍加权预算 8000,与智谱 tokenizer 实测密度比一致,余量 11-25%)统一放 `rdagent/utils/__init__.py`(避免 llm_utils↔vector_base 循环导入),接入 `vector_base.create_embedding/contents_to_documents` 与 `llm_utils.calculate_embedding_distance_between_str_list`;`evolving_agent` 知识生成块与 `CoSTEER knowledge_management.query` 双双 try/except 非致命化(embedding 失败仅告警)。截断只影响 KG 检索向量,因子执行/IC 评价/查重用全文。
9. worker 内存上限不能低于单 python 峰值:因子执行阶段(coding 内部预检 + running 评价)pandas 全库扫描内存随因子波动,2GB 和 4GB 上限都被 cgroup OOM 顶穿(实测 anon-rss 死亡值 2.04GB→4.16GB,逐级加码追不上)。Docker Desktop WSL2 下 cgroup swap 不生效(SwapFree 99.97%,`--memory-swap` 加余量无用)。当前配置(2026-09-08):`.wslconfig` 16GB(宿主 32GB),三个 worker 各 `--memory 16g`(等于 VM 全量,由 VM 总量兜底;三 worker 峰值实测错峰)。OOM 症状:日志无 traceback 突然断流、进程消失、dmesg `oom-kill:constraint=CONSTRAINT_MEMCG`。容器是 `docker run --restart always` 手工起的(非 compose),重建要带内存参数;改限制用 `docker update` 热生效。
10. 因子子进程内存护栏(2026-09-09,详见 `rdagent/scenarios/cb_factor/CHANGES_20260909.md`):两个因子执行点(CoSTEER 评估器 `factor.py` + `runner._execute_factor` 回退)统一经 `components/coder/factor_coder/_rlimit_exec.py` 套 `RLIMIT_AS`,限额 `CB_FACTOR_MEM_LIMIT_GB`(默认 6.0GB,`.env` 可调,0 禁用)。超限因子收 MemoryError traceback 并沿既有错误通道回流给模型(闭环负反馈),不再拖垮 VM。快照构建与 IC 评价子进程有意不加限(可信代码+需载 2GB 月末缓存)。实测:6GB 下正常因子(全量快照+groupby rolling)峰值仅 904MB;1GB 限额可靠击杀 1GB 分配。若见正常因子被误杀,调 `.env` 后重启容器即可。

## 6. 当前状态与战果

- **正在跑**:容器 `cb-mine`(loop_n=10,约 8 分钟/轮;个别轮 coding 失败属正常进化,负反馈进 trace)。
- **已落库新因子**(AI 生成,在 myAKShare 仓库可直接用):cb_lottery_max_20d(查重拒)、high_prem_shock_mad_rank(IC 0.049,最佳)、cb_float_attrition_20d(IC 0.035/ICIR 0.32)、cb_premium_tail_rev_20d、cb_amt_wtd_clv20d、cb_relative_attention_reversal、cb_intraday_stock_gap_rev_10d、cb_redeem_fail_premium、redemption_trigger_uncertainty、term_vol_premium_richness、cb_conv_sensitive_path_eff、cb_prem_trend_eff_20d、cb_lowprem_precliff_rev20 等。
- **成绩汇总**:历史汇总在 `tmp/all_factor_results.csv`(tmp 可能已清理;可从各 run 的 `running/cb factor eval result` pickle 重新收集,见第 3 节)。
- **诚实评估**:单因子 |IC| 天花板目前 ~0.05——300+ 因子仓库把简单空间挖完了,循环正按知识指引在"条款交互 × 状态条件化"区域搜索。

## 7. 升级路线(按价值排序)

1. **正交化增量 IC**:评价标准从"裸 IC"升级为"对现有强因子回归后的残差 IC"(runner._evaluate_factor 里加一步:新因子值对 top20 现有因子截面回归取残差,再算 IC)。让循环专挖现有体系解释不了的收益。
2. **推理档分层**:`LITELLM_CHAT_MODEL_MAP` 按 tag 路由——评估器/假设生成用 `gpt-5.6-luna(high)`,仅代码生成保 max,再省 1-2 分钟/轮。
3. **并行轮**:compose 加 `RD_AGENT_MAX_PARALLEL=2`,吞吐翻倍。
4. **会话续跑语义**:`loop.py <log_path> --loop_n N` 的恢复行为没完全吃透(恢复后 loop 计数归零);要续历史用 checkpoint 里的 trace,或直接读上一 run 的反馈写进 seeded_loop.py 的 seed。
5. **成本统计**:litellm 不认识 luna(max) 模型名,COST 一直 nan;可在 litellm 本地价格表补一条。

## 8. 联系与依赖

- CPA 配置:`CLIProxyAPI/config.yaml`(glm-5.3 走 AgentRouter、Codex 账号走 auths/);改后 `docker restart cli-proxy-api`。
- 智谱 key 在 `.env`(EMBEDDING_OPENAI_API_KEY);余额耗尽时 health_check 的 embedding 测试会红。
- myAKShare 数据更新后:删 `git_ignore_folder/cb_snapshot.parquet` 触发重建(93s);factor_ic_summary.csv 更新后场景的挖空指引自动反映。
