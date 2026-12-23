# MacroFlow Copilot · RFC-003 离线交接

本阶段等待人工验收。尚未批准隔离实网抽样或单轮独立只读复审。已在本 Worktree 自动自审、修复并补测。

- Worktree 位于 `F:\交易\macroflow-rfc-003`，分支 `feat/rfc-003-us-mechanical`。
- 开发基线为 `e5a610be73a28574d5feaaefbe51e6ff775347cf`（`main` / `v3.0-rfc002`）。
- 实现与验收文档在同一提交中。运行 `git log -1 --format="%H %s" --diff-filter=A -- tests/test_us_mechanical.py` 可定位该提交。尚未合并、打标或推送。
- 先看[离线验收报告](reviews/RFC_003_ACCEPTANCE.md)、[决策记录](adr/ADR-RFC-003-001.md)、[迁移 004](migrations/004_us_mechanical.sql)。
- 三次全量均为 298 passed（新增 73 项，既有 225 项）、1 deselected、306 条既有警告。Ruff 和静态审计通过。没有访问真实库或实网。
- 旧阶段交接可从基线的 `docs/HANDOFF.md` 查阅。单文件故障处置仍见 [KI-04](../KNOWN_ISSUES.md)。

## 运行边界

1. 两个版本的增量迁移独立分段。004 仅新增 `us_option_chain_snapshots`，不改核心六表、效率五表和既有加密表。完整初始化 10 表，效率独立迁移后 15 表。
2. CLI 为 `uv run python -m src.analytics.us_mechanical.sync`，必须显式传入 `--db-path`。空测试库可使用 `--migrate` 初始化，已有业务表的库仅显式迁移新分段。MCP 从不迁移。
3. 本地重放使用 `--offline --input-dir <目录>`。可传 `--symbol SPX`、`--start`、`--end`、带时区的 `--as-of`、`--aum-usd`、`--dry-run`。预览与迁移互斥。HTTP 来源只在显式选择时启用。
4. `prices/*.csv` 列为 symbol,date,close,release_timestamp。标的为 SPX、SPY、VIX、VIX3M，波动率输入使用指数点。SPY 仅原始收盘。
5. `cot/*.csv` 列为 symbol,date,lev_money_net,asset_mgr_net,release_timestamp。标的为 ES、NQ，观察日为周二，生效不得早于周五 15:30 ET，遇节假日顺延。
6. `options/{SPX,SPY}/*.json` 接受标准化链模型或带明确时区的来源格式。CSV 每文件一条链，列为 symbol,observation_ts,release_timestamp,spot_price,root,expiry,kind,strike,oi,iv,delta,multiplier。kind 为 C 或 P，IV 为小数，乘数为 100。
7. 所有本地时间戳需带时区。缺 release_timestamp 使用首次取得时钟，不得猜测历史可用时间。无历史链时净值与 Flip 不补算。
8. MCP 保持 5 个资源，11 个工具。新增 `get_us_mechanical_snapshot(symbol="SPX", as_of_date=None)` 和 `get_vol_control_rolloff_calendar(symbol="SPX", horizon_days=10)`。统一只读事务及拒绝审计，缺审计时失败关闭。
9. 新快照按条件挂载 SPX。总量无符号，净敞口有明确做市商假设。双窗口需要 61 个收盘，CTA 需要 201 个收盘，COT 需要 156 个有效周样本。资金金额按假设管理规模估计。
10. 后续仅在人工批准后于隔离环境核验延迟链时间格式、Yahoo 原始价格、NQ 市场映射和限流表现。官方持仓报告首次下载时可能已被修订，历史版本以实际已留存证据为准。
