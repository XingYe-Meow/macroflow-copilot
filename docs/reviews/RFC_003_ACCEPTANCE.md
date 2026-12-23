# RFC-003 离线验收报告

## 交付状态

分支 `feat/rfc-003-us-mechanical`，独立 Worktree 位于 `F:\交易\macroflow-rfc-003`。开发基线为 `e5a610be73a28574d5feaaefbe51e6ff775347cf`（`v3.0-rfc002`）。本报告与 RFC-003 实现一并提交至功能分支。尚未合并、打标或推送。

实施依据见 [ADR-RFC-003-001](../adr/ADR-RFC-003-001.md)。已完成本地自动审查与修复，未做实网抽样或独立复审。未读取或写入真实业务库。

## 验证记录

Windows，CPython 3.12.13，DuckDB 2.0.1，exchange-calendars 4.13.4，pytest 9.2.0。通过 `uv sync --offline --frozen --extra dev --python 3.12` 从本地缓存创建独立环境。最终回归设置 `UV_OFFLINE=1`，默认数据库路径指向临时目录的独立随机文件名。数值库线程上限为 1。测试使用内存库、临时文件及 HTTP 模拟。

| 验证 | 结果 |
|---|---|
| `uv run pytest tests/test_us_mechanical.py -q --tb=short` | 73 passed |
| `uv run pytest tests/test_storage.py tests/test_mcp_server.py -q --tb=short` | 14 passed |
| `uv run pytest tests/test_analytics_macro.py tests/test_api.py -q --tb=short` | 23 passed |
| `.venv\Scripts\pytest.exe -m "not live"` | 298 passed, 1 deselected, 306 warnings in 197.16s (0:03:17) |
| `uv run pytest -m "not live"` | 298 passed, 1 deselected, 306 warnings in 189.03s (0:03:09) |
| `uv run pytest`（项目默认离线配置） | 298 passed, 1 deselected, 306 warnings in 183.55s (0:03:03) |
| `.venv\Scripts\ruff.exe check --no-cache src tests` | All checks passed! |
| `git diff --check` | 通过 |
| CLI 模块 `--help`、临时库迁移、预览回滚、本地导入 | 通过 |

三次全量均为既有 225 项加新增 73 项，全部通过，退出码 0。实网 1 项未选中。306 条警告均为既有 hmmlearn 对 NumPy 数组形状赋值的弃用警告，体制测试 300 条、快照测试 6 条。离线实施与本地自动审查完成，等待人工验收。

测试先行记录如下。

- 初次执行在独立 RFC-003 迁移方法缺失处按预期失败。存储子集随后 11 项通过。对非唯一根与全饱和分别构造样本，对唯一根另做总敞口回代。
- 后补的应到日链选择、旧周度数据单独存在、过期持仓、日历不读期权链四项先失败，修正后全部通过。
- 首轮全量 290 项通过，旧迁移测试将 RFC-002 标记至文件结尾全部当成旧迁移。改为按起止标记截取，保持与原 003 文件完整等值比较，两个迁移专项通过。
- 补测官方报告已知发布门槛与后续修订，将首次取得时间与官方发布映射分开，验证周五发布前一秒、发布时刻、修订前后及重复同步。官方正常发布时间与最早可见修订时间均有断言。

## 自动审查及修复

人工追加授权后在同一 Worktree 自审。新增六个离线反例，初测五项失败、一项通过，修复后六项全绿。未启动另一次独立外部复审。

| 反例 | 修复与验证 |
|---|---|
| 历史重放晚于更新版本执行 | 写派生标量前比对同日 input_cutoff，较旧输入不能覆盖已发布的新版本。重放仍返回原截面。 |
| 同日链修订后已无合格合约 | 对已存在的日频 GEX 标量追加空值版本。历史有效值仍按原 cutoff 查询，未发生有效观察时不伪造零值。 |
| 官方报告首次取得晚于指定历史截止时间 | 在写入前校验 retrieved_at。迟到的 HTTP 响应不能进入本次历史重放。 |
| 过期 HTTP 链挡住本地有效链 | 按 XNYS 应到日识别过期链，明确记录来源降级并继续读取本地兜底。 |
| 单边持仓缺失被当成零 | 杠杆基金缺任一侧时剔除并报告，资产管理者缺任一侧时相应净值留空。 |
| 相同截止时间的新旧快照共存 | 本地样本初测顺序恰好符合预期。增加明确的可见时间和快照 ID 次级排序，列表和最新查询一致，原 ID 内容保持不变。 |

## 核心验收证据

- 单份 OI 1000、Gamma 0.02、价格 100、标准乘数 100 对应 200000 USD/1%。相反假设贡献相消但总量相加。BS Gamma 对照 SciPy 误差小于 1e-8，覆盖筛选边界、候选插值、无交点与未知 Delta。
- 合成 -4% 对数收益离开 20 日窗口时，RV20 从 sqrt(0.02016) 降至零，RV60 保持 sqrt(0.00672)，目标杠杆从约 0.704295 升至 1.219875。继续验证 60 日滚出、上限、金额线性缩放和累计变化恒等式。
- 三档 CTA 至少 201 个连续收盘，验证零波动、仓位边界、饱和与多解空值、分档回代、五档周度路径和周报分位。资金规模均为假设值。
- 同一 cutoff 注入未来修订、未来收盘与极端值后序列化结果保持一致。早收市、夏令时、休市、历史缺口、同键冲突、并发写入隔离以及失败回滚均有断言。
- 5 个资源与 11 个只读工具。新工具拒绝额外参数、布尔型天数、非法日期等。查询固定 UTC cutoff 并持有单只读事务。业务写入被拒绝，审计成功前不返回响应。缺库、缺业务表、缺审计表、写审计失败、嵌套错误和隐私字符串均有断言。
- 静态测试从原两个测试文件提取词集合、正则及显式标记与依赖名，对 13 个新增 Python 文件全文扫描，含文件名、模型字段、注释、文档字符串和工具描述。旧守卫原样通过，无豁免。
- RFC-003 HTTP 仅使用 MockTransport。模拟成功、403、429、503、超时及异常载荷。CSV 与 JSON 经过标准化校验，未接入任何交易通道。

## 文件清单

| 领域 | 文件 |
|---|---|
| 存储 | `src/storage/schema_mechanical_flows.sql`、`src/storage/db.py`、`src/storage/us_mechanical_models.py` |
| 注册和采集 | `src/config/series_registry.py`、`src/ingestion/adapters/market_prices.py`、`src/ingestion/adapters/us_option_chain.py` |
| 新内核 | `src/analytics/us_mechanical/` 下的 `__init__.py`、`schemas.py`、`market_data.py`、`sources.py`、`gex_engine.py`、`vol_control_engine.py`、`cta_proxy_engine.py`、`aggregator.py`、`sync.py` |
| 宏观兼容 | `src/analytics/models.py`、`src/analytics/positioning_flows.py`、`src/analytics/snapshot.py` |
| MCP | `src/mcp_server/server.py`、`src/mcp_server/tools_us_mechanical.py` |
| 新测试 | `tests/test_us_mechanical.py` |
| 既有断言对齐 | `tests/test_mcp_server.py`、`tests/test_storage.py`、`tests/test_crypto_mechanical.py`、`tests/test_efficiency_suite.py`、`tests/test_efficiency_pit.py` |
| 文档 | `docs/migrations/004_us_mechanical.sql`、`docs/adr/ADR-RFC-003-001.md`、本报告、`docs/HANDOFF.md` |

既有测试只调整工具数、表集合与数量、旧七表夹具及迁移段边界。未修改两套静态守卫、审计日志实现、CFTC 适配器、HMM 或临界态计算。

## 字节保护与迁移

以下为与主目录直接逐字节核对一致的 SHA-256。两张旧表按独立 CREATE TABLE 完整定义计算，包含原换行。

| 对象 | SHA-256 |
|---|---|
| schema.sql | `f8ed672c61c5fa75c1174d927c52375e87942f43591aafccd4f0e7c01d6b163f` |
| schema_efficiency_versions.sql | `3ef6dc9f97971e39347f5282ffae480b609811f3c6e7d24b5d41b14ecaeaa11a` |
| crypto_venue_metrics | `865c4ded4427d57de3fa0f8c4048a06454515e39c5d7eec8c6f7117991c75f6f` |
| crypto_etf_daily_flows | `c0c39a99b166fb339dd1fb5c90177e38d3b46cd4a7540d478f545d312b5f725a` |
| 主目录 AGENTS.md | `db95b0871afce84ed0f6e2da2f3ac08c60a8f5d0a5de0731cc2b99279f1e3de7` |
| 主目录 README.md | `649220f46f59e26762b8b8e7225506aa3b6fa461bd5fe07d47dff686484bc9cc` |

[迁移 004](../migrations/004_us_mechanical.sql) 只创建一张表。已有业务表的库使用显式迁移入口进行结构核验。空库显式初始化含 10 表，效率版本另行迁移。回退时停止同步、恢复旧应用并保留增量表与版本数据。需要恢复文件时使用迁移前隔离副本，不直接删除历史记录。存储保留 [KI-04](../../KNOWN_ISSUES.md) 的单文件物理故障边界。

## 后续隔离验证项

- 免费延迟链仅支持真实积累。未验证实际 CBOE 时间格式、根代码、字段与限流状态。缺少时区的来源时间会拒绝解析，避免猜测时区。OI 与报价可能不同步。
- Yahoo v8 的线上响应及 NQ 合约代码与官方市场名称对应关系尚待隔离抽样。SPY 原始收盘保留除息和公司行动跳变。未实测通道不得当成生产可用性承诺。
- 本地历史发布时间由导入者提供证据，校验程序不能证明来源真实性。首次下载的官方历史持仓可能包含来源后续修订。方向、资金规模和组合期限均为模型假设。未执行硬件断电试验。
