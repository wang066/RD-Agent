 # RD-Agent 接轨 myAKShare 短周期因子研究体系

 状态：规划稿。本文只定义边界、接口、阶段和验收条件，不代表功能已经实现。

 ## 1. 目标和决策

 将 RD-Agent 从一套自带数据快照、自由生成 Python、月末 RankIC 评价的独立系统，收敛为 myAKShare 的假设编排器。数据、因子执行、统计评价、试错记账和晋级判断都由 myAKShare 负责。RD-Agent 只负责读取研究摘要、提出机制假设、生成受限表达式批次和整理反馈。

 新设计覆盖周频以内的两条轨道：

 - 跨日短周期，信号在收盘后形成，使用 `next_open`，评价 `H1/H2/H3/H5`。
 - 日内或事件触发，使用分钟和盘口原语，评价 `5m/15m/30m/60m/EOD`，由成交状态机给出可执行标签。

 RD-Agent 不再拥有第二套因子仓库、评价器、缓存版本或晋级状态。旧的 `cb_factor` 容器闭环保留在归档分支，作为历史案卷和失败经验来源。

 ## 2. 当前事实和适配边界

 已核实的现状如下：

1. 远端 fork 最新 `main` 是 `484776c2`。旧本地改造以 `c3717815` 为基线，包含大量 `rdagent/scenarios/cb_factor` 专用改动。
2. 旧场景仍把输入绑定到 `/app/myAKShare` 下的 Parquet、月末切片和本地缓存。`CBFactorSettings` 默认快照、因子仓库和 combo digest 路径均不属于当前 ClickHouse 优先的研究入口。
 3. 旧评价合同默认 `monthly + o2o_h20 + hold=20`。当前 myAKShare 的 `factor_lab` 也只接受这一组标准配置，周频期限尚未成为已实现能力，不能在方案中假定已经支持。
 4. myAKShare 已有 ClickHouse 访问层、`factor_mining`、`factor_lab`、`factor_registry`、`research_recipe` 和研究报告合同。短周期原语、事件重对齐和执行诊断已有分散实现，需要统一入口和数据合同。
 5. myAKShare 的研究治理要求探索窗口截止 `20260831`，隔离锁箱起始不早于 `20260904`。短周期研究必须继承这条边界，并记录实际来源、覆盖、PIT 状态和执行口径。

 ## 3. 目标架构

 ```
 ClickHouse + myAKShare access layer
         |
         |  PIT 约束的物理原语和紧凑面板
         v
 myAKShare 短周期求值引擎
   ├─ daily H1/H2/H3/H5 + next_open
   └─ intraday/event + execution state machine
         |
         |  metrics_json、证据路径、试错记账
         v
 factor_registry 工作台和人工审批
         |
         |  APPROVED 后才进入正式验证
         v
 research_recipe -> robustness -> freeze -> lockbox
         ^
         |
 RD-Agent adapter
   build_ai_brief -> 受限 DSL proposal JSON -> myAKShare CLI -> digest feedback
 ```

 ### 3.1 数据层

 - 所有研究输入通过 myAKShare access 层读取 ClickHouse。RD-Agent 不读本地快照、不扫描 Parquet、不维护第二个源指纹系统。
 - 分钟和盘口数据先在 ClickHouse 或受控 access 层聚合为物理原语。原语必须有字段白名单、版本、`primitive_trade_date < panel_trade_date` 的 as-of 约束、源表和覆盖证据。
 - 日频原语至少覆盖尾盘收益、VWAP 偏离、滚动实现波动、尾盘成交占比、正股与转债的领先滞后和盘口质量旗标。原语清单以实际数据覆盖为准，不因名称存在就宣称可用。
 - 事件原语输出稀疏事件表，包含 `signal_timestamp`、事件组、触发原因、信号前状态、可成交覆盖和去重键。一个事件不能被多个重叠窗口重复计数。

 ### 3.2 候选表达式

 Agent 只能输出声明式 DSL 或等价 AST，不得生成任意 `calculate(df)` Python。第一版限制如下：

 - 字段来自已审核原语目录。
 - 运算符只允许截面 rank、时间滞后、滚动统计、差值、比率、winsorize、分桶和有限的逻辑门。
 - 节点数、深度、窗口长度和事件组合数有硬上限，具体值在实现前冻结并写入 schema。
 - 解析器拒绝未知字段、未知函数、隐式未来值、跨轨道混用和未经登记的外部文件。
 - 每个候选保存 canonical AST、输入字段、PIT 声明、机制假设、预期方向、轨道和家族 ID，供去重和复现使用。

 ### 3.3 两条评价轨道

 #### A. 跨日短周期

 - 决策时点是 T 日收盘后，T+1 开盘成交，持有到 H 个交易日后的开盘。
 - 并排评价 `H1/H2/H3/H5` 的毛收益、成本后净收益、RankIC、非重叠统计、换手、盈亏平衡成本和可成交覆盖率。
 - 明确区分无开盘、停牌、零成交、涨跌停和前一事件未退出的样本。缺失不能静默前向填充为可交易。
 - 窗口重叠时，报告滚动全样本和非重叠子样本，不能把重叠日当作独立观测。

 #### B. 日内或事件触发

 - 信号使用事件时间戳和固定执行规则，不转换成虚假的日末截面。
 - 评价多个分钟持有期，记录盘口吃单或挂单等待、超时、滑点、成交覆盖和同券事件冲突。
- 同一事件家族需要明确 `overlap_prior_exit`、事件冷却和最大持仓数，防止一个行情冲击制造多次收益。
 - 日内轨道的结果只能在数据覆盖和成交状态机通过后进入候选工作台。

 ### 3.4 治理和呈现

 - 求值结果统一写入 myAKShare `factor_registry`。原始表达式、评价口径、`metrics_json`、证据路径、PIT 状态、失败原因和试错次数必须可追溯。
 - `APPROVED` 是进入正式 `factor_lab` 验证或 ClickHouse 主库的前置条件。`REJECTED` 和 `DISQUALIFIED` 自动成为 Agent 黑名单，重测需要显式理由。
 - 每个候选在工作台呈现一张短周期决策卡，至少包括机制、AST、轨道、PIT、H1-H5 或分钟衰减表、毛净收益、成本、换手、可执行覆盖、时间切片、子池表现、与存量因子的相关性和试错分母。
 - HTML 或 UI 只是结果呈现。正式结论仍以 `research_brief.md`、`manifest.json`、阶段 receipt 和 Catalog 登记为准。

 ## 4. RD-Agent 的新职责

 保留通用 RD-Agent 的 agent、proposal、trace 和反馈能力，新增一个很薄的 myAKShare adapter 约束其边界：

 1. 从 `factor_registry.fast_loop.build_ai_brief()` 和短周期 digest 读取已批准因子、待审候选、拒绝黑名单、死亡轴、家族试错次数和当前研究缺口。
 2. 输出一批 proposal JSON。每个 proposal 只包含机制假设、轨道、目标期限、输入原语、DSL AST、预期方向、复杂度和复测理由。
 3. 调用 myAKShare 的受控 CLI 或 Python API 提交候选。adapter 不直接执行 LLM 生成的代码，不写主因子仓库，不绕过审批状态。
 4. 读取求值后的 digest，把失败原因、覆盖缺口、相关性冲突和新增证据反馈给下一轮提示词。
 5. 一轮默认只处理一个候选，批次上限、并发数和成本预算由 myAKShare 侧冻结，不能由模型临时扩大。

 ## 5. 分阶段实施计划

 ### P0 合同和数据审计

 交付 `short_horizon_contract`、原语目录、DSL schema、PIT 和执行时点说明。核对 ClickHouse 表、字段覆盖、交易日对齐、单位、复权、源版本和探索窗口。此阶段只做审计和 schema 校验，不生成研究结论。

 ### P1 原语和面板入口

 在 myAKShare access/factor mining 中收敛日频和事件原语，产出可版本化的紧凑面板。建立 coverage、quality flags、source fingerprint 和 stage receipt。将已有分散的微结构、事件重对齐和短周期代码接入同一入口。

 ### P2 跨日求值

 扩展 `factor_lab` 的窗口和执行合同，支持 `daily + H1/H2/H3/H5 + next_open`。固定成本压力测试、换手和非重叠统计。先用预注册候选做口径回归，再允许 DSL 候选进入探索。

 ### P3 日内和事件求值

 把盘口和事件状态机接到统一证据合同，支持分钟持有期、成交覆盖和事件冲突标签。缺少真实盘口或成交状态时只输出诊断状态，不能降级成可交易收益。

 ### P4 注册库和工作台

 扩展 `factor_registry` schema、ingest 和 UI，增加轨道、期限数组、净收益、换手、盈亏平衡成本、覆盖率、非重叠统计、PIT、AST 和家族试错字段。保留旧月频字段兼容历史记录。

 ### P5 RD-Agent adapter

在 `rdagent/scenarios/cb_factor` 中替换本地快照和自由 Python 生成入口，接入 brief、proposal schema、CLI 提交和 digest 反馈。旧 `runner.py` 只作为迁移参考，不能继续作为短周期的事实评价器。

 ### P6 稳健性、锁箱和迁移

 用固定探索窗口完成稳健性、相关性、子池和时间切片。通过人工 `APPROVED` 后冻结候选，按 `research_recipe` 登记隔离窗预约并执行一次性 lockbox。完成后再决定是否把稳定的 adapter 作为默认 CB 场景，旧归档分支保持只读。

 ## 6. 预计修改边界

 ### RD-Agent

- `rdagent/scenarios/cb_factor/`：只保留场景提示、proposal adapter、反馈 digest 和兼容迁移代码。
- 新增 `rdagent/scenarios/cb_factor/myakshare_adapter/`：协议客户端、DSL proposal schema、CLI 调用和返回值校验。
 - `docs/`：保留本规划和接口合同，代码化的规则最终下沉到 schema、CLI 和自动检查。
 - 不再扩展 Docker 卷挂载、Parquet 快照、容器内缓存或第二套评价器。

 ### myAKShare

 - `data_layer/access/`：ClickHouse 原语和来源审计。
 - `research_layer/factor_mining/`、`factor_lab/`：DSL 执行和双轨短周期评价。
 - `research_layer/factor_registry/`：ingest、metrics schema、黑名单和工作台。
 - `research_layer/research_recipe/`、Catalog 和报告入口：阶段、锁箱和证据登记。

 实现阶段必须先核对当前模块实际接口。本文中的路径是责任边界，不是已经存在的 API 承诺。

 ## 7. 验收条件

 1. 无 ClickHouse 连接或数据合同不满足时，候选运行失败并留下可诊断 receipt，不能回退到旧 Parquet。
 2. 任意 proposal 都能从 canonical AST 重放，且未知字段、未来值和超复杂度表达式在执行前拒绝。
 3. 跨日候选同时给出 H1/H2/H3/H5 的毛净收益、换手、成本、覆盖和非重叠证据。
 4. 日内候选同时给出持有期衰减、成交状态、滑点、超时和事件去重证据。
 5. 每个结果都能在 `factor_registry` 找到输入指纹、PIT 状态、证据路径、试错次数和审批状态。
 6. 研究报告保留 `research_brief.md`、`manifest.json` 和阶段 receipt，且探索与锁箱窗口符合项目硬约束。
 7. RD-Agent 在没有 myAKShare adapter 或 schema 服务时明确失败，不偷偷恢复旧本地路径。

 ## 8. 明确不做

 - 不把 RD-Agent 改成新的回测框架。
 - 不保留自由生成任意 pandas/Python 作为短周期候选入口。
 - 不使用 qlib、ML 权重或让 LLM 自动决定组合权重。
 - 不把裸 RankIC、单次毛收益或容器判词写成策略结论。
 - 不在这条规划分支执行研究、生成报告、改 ClickHouse 数据或修改 myAKShare 实现。

 ## 9. 待实现前拍板事项

 1. H1/H2/H3/H5 的默认成本压力测试档位和人工下单的成交覆盖门槛。
 2. 日内轨道是否限制在可转债盘口，还是允许正股与转债跨资产原语组合。
 3. DSL 的第一版复杂度上限、允许的滚动窗口集合和事件冷却规则。
 4. 短周期卡片进入 `APPROVED` 前所需的最小历史覆盖、非重叠样本数和时间稳定性门槛。

 这些选择会改变统计功效和执行边界，应在 P0 合同冻结时写入配置和自动检查，不由 Agent 在运行时决定。
 \n
