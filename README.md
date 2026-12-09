# 美国国债期货实盘量化与实时信号系统

面向 **1个月小仓位实盘交易（2026年12月–2027年1月）** 打造的美债期货研究与零成本信号发布套件。

## 重要合约提示
- 2026年12月合约（`Z26`）已于 2026-11-27 越过首个交割通知日（First Notice Day）。
- **实盘请务必交易 2027年3月主力合约（`H27`）**：`ZTH27`（2Y）、`ZFH27`（5Y）、`ZNH27`（10Y）、`ZBH27`（30Y）。

## 目录结构
- `config.yaml`：通知渠道配置（Windows弹窗/铃声开箱即用；支持飞书/企业微信/钉钉群机器人 Webhook 及邮箱）。
- `run_backtests.py`：运行三大策略样本内外回测、曲线事件研究法与滚动1个月实盘模拟，并生成 `reports/charts/*.png`。
- `run_signal_once.py`：单次抓取最新行情、国债收益率曲线与新闻情绪，输出实时下单信号并触发提醒。
- `signal_dashboard.py` & `start_signal_hub.bat`：本地零成本自动刷新网页看板（`http://127.0.0.1:8765`），每小时 `:11` 分自动更新，替代付费 TradingView 报警。
- `register_hourly_task.ps1`：一键注册 Windows 计划任务，不开浏览器也能每小时自动推送信号到飞书/微信/桌面。
- `notebooks/ust_live_workbench.ipynb`：交互式研究与下单核对 Notebook。

## 快速启动
1. **查看实时网页信号雷达**：双击 `start_signal_hub.bat`，浏览器会自动打开 `http://127.0.0.1:8765`。
2. **手机接收实时提醒（免费）**：在飞书/企业微信/钉钉群添加“自定义机器人”，把 Webhook URL 粘贴到 `config.yaml` 对应字段即可。
3. **手动刷新一次信号**：
   ```powershell
   .\.venv\Scripts\python.exe run_signal_once.py
   ```
4. **重新运行全部回测与事件研究**：
   ```powershell
   .\.venv\Scripts\python.exe run_backtests.py
   ```
