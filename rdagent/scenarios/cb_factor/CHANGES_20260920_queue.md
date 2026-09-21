# 2026-09-20 预注册队列模式(queue mode):防守过滤/条款事件双队列 + S0 机制门

## 背景

12 批 438 因子收口(WATCH 5/RETRY 1/DIAG 106/REJECT 326)后,根因诊断为方向问题而非代码问题:
单一 RankIC 目标函数 + LLM 自由生成 = 公共轴重发明。用户批准重构计划(2026-09-20):
预注册假设队列为主、自由生成为低速率副线,先上 defensive/terms 两队列。
治理权威文档 = myAKShare `docs/strategy_research/rdagent_queue_framework_20260920.md`
(死亡轴集中继承表 A1-A12 / S0 门四要素 / 每队列独立 Bonferroni 族)。

## 变更清单

| 文件 | 变更 |
|---|---|
| `conf.py` | 新增 `queue`(legacy/defensive/terms,env `CB_FACTOR_QUEUE`)、`freegen_enabled`(默认 False)、`queue_seeds_path` |
| `data/queue_seeds_20260920.json` | 冻结种子表 DEF-1~5 + TERM-1~3(每条含 S0 四要素/构造/判例引用/eval_config) |
| `_queue_eval.py`(新) | queue 评价宿主:种子加载/按名查 eval_config;defensive=月末 hold 子篮→gplearn 冻结 fitness(池面板缓存);terms=旗标/过滤/state_entry 事件→事件研究;输出扁平 metrics |
| `proposal.py` | ①`_seeded_hypothesis`:queue≠legacy 且非 freegen 时从种子表按序取未落库种子(名字级查重=消费记账,队列耗尽 FactorEmptyError);②`_s0_gate_freegen`:freegen 副线四要素强校验,缺失丢弃+日志(G1 审计素材);③queue+freegen 禁止绕过 prompt_v2(防跳过 S0 门);④spec 阶段 `[QUEUE_SEED:id]` 强制种子 factor_name |
| `scen.py` | `get_scenario_all_desc` 队列头前置(defensive/terms 各自的输出语义与成功标准) |
| `prompts.yaml` | 新增 `cb_factor_queue_defensive` / `cb_factor_queue_terms` 两块 |
| `runner.py` | ①queue 模式豁免 pseudo_wide 门(防守 hold 门/事件窗指示为时序构造,横截面宽度门会误杀);②eval f-string 注入 queue 评价块(importlib 直载 `_queue_eval`,~20 行,花括号双写);③landing screen 分流:queue 因子按 `promoted_diag` 判,不走 IC 方向 screen |

## 评价器(myAKShare 侧,配对提交)

- `research_layer/factor_evaluation/defensive_eval.py`:fitness **逐字 import** `cb_gplearn_decay_gate_20260903`
  冻结闭包(SIDE_MAIN=0.0030/W_UNDERPERFORM=2.0/W_OFF_EXCESS=0.5/OFF_SOFT_CAP=0.35/OFF_HARD_CAP=0.70),
  import 而非复制=零漂移;D-G1~G6 门;同 off_frac 随机位置 placebo 500 抽;全空仓 −10 断言。
- `research_layer/factor_evaluation/terms_eval.py`:事件=旗标 days_since==0;T+1 open 入,h=5/20/60
  池等权 o2o 超额,净 20bp 单边;as-of 断言(0 值前一日不得为 0)硬门;分层副预测;placebo 500 抽;
  events_override 供 state_entry/过滤事件复用。

## 验证

- `py_compile` 五文件通过;prompts.yaml `yaml.safe_load`+队列头断言通过。
- eval f-string 用 schema v2 同款方法(stub 格式化后 `compile`)整段验证通过(新注入块花括号双写正确)。
- 评价器自检:defensive 全空仓 −10/gated_net 手算例/96 月真数据冒烟;terms 合成事件例/as-of 违规报警/
  nocall 807 事件冒烟(h5/h20/h60 净超额 +0.33%/+1.14%/+2.07%,placebo 1.0,as-of 零违规)。
- smoke 批(8 种子×500 抽 placebo)案卷:myAKShare
  `data_storage/output/research/cb_rdagent_queue_smoke_20260920/`(g_gates_summary.json 含 G1-G4)。

## 已知边界

- legacy 模式行为零变化(queue 默认 legacy,所有新分支不触发)。
- freegen 副线默认关;开启时依赖 LLM 回复带结构化 `s0` 键(prompt 已声明),纯文本回复会被误丢——
  该行为是设计(S0 门宁严勿松),丢弃理由进日志供 G1 审计。
- TERM-4(公告不下修 NO_REVISION_DECISION 2363 行)deferred:快照无此旗标,需 v2.1 补列
  (巨潮台账 PIT 化,沿总纲 §7 版本化路径)。
- 大规模重启(>2 worker 常驻)不在本轮:smoke G1/G2 双过 + 2027Q1 解盲后,新管线与 P1 存量
  共享同一次解盲窗口(framework §8)。

## 2026-09-21 容器首航排障记录(queue 模式双容器实战)

**修复四坑(前两处代码已单独提交,后两处运行态修复此处长期化)**:
1. `_seeded_hypothesis` Hypothesis 五必填参数缺失(宿主 smoke 不经 proposal 路径故未暴露)。
2. prompts 接口默认快照路径与 conf.local_snapshot_path 版本化耦合断裂(v2.1 改 conf 未改默认,
   卷内旧 v1 38 列文件致 terms 容器 KeyError;已同步 v2_1 并清理两 worker 卷内旧 v1)。
3. **shared prefix PIT 缓存不含 schema 键**(snapshot_prefix/cb_20180101_20240630.parquet 为 v1
   38 列,PIT 前缀重跑缺新列→"produced no output"→PIT_UNVERIFIED 误拒)。运行态已清缓存重建;
   长期修=prefix 缓存键加入 snapshot_schema_version(待办,schema bump 时必须手动清
   data_storage/cache/rdagent_cb/snapshot_prefix/)。
4. **容器镜像缺 gplearn**(defensive_eval 顶层 import gplearn 冻结闭包,terms 路径连带触发
   ModuleNotFoundError→queue_error)。运行态两容器已 pip install gplearn==0.4.2;
   长期修=镜像 requirements 或 defensive_eval 延迟 import(待办)。

**首航验证点(全部达成)**:种子驱动(每轮 serving seed 无自由生成)/S0 构造忠实翻译
(formulation 与种子逐字对齐)/名字强制落库/消费记账(落库即跳过推进下一种子)/失败不消耗
(未落库重复 serve)/评价子进程含 queue 字段/screen 分流(queue_error 兜底文案触发)。
容器判词=挖掘端初始 screen 非研究结论;TERM-1 容器侧 PIT_UNVERIFIED 为坑③受害者,
研究判词以宿主 r0/r2 案卷为准。
