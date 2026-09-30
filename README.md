# 轻行智旅

轻行智旅是一个可运行的 Streamlit 旅行决策智能体。用户选择中国热门目的地、填写任意出发城市和旅行约束后，智能体会补问缺失信息，调用天气、地点检索、路线估算、预算计算和冲突校验工具，生成“舒缓方案”和“丰富方案”两套候选行程，并支持锁定活动后的雨天局部重规划。

## Windows 快速开始

在 PowerShell 中执行：

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -e ".[dev]"
Copy-Item .env.example .env
streamlit run streamlit_app.py
```

若 PowerShell 阻止脚本执行，可在当前用户范围启用：

```powershell
Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
```

## 智能模型配置

`.env` 支持以下变量：

```text
DEEPSEEK_API_KEY = your_key_here
DEEPSEEK_BASE_URL=https://api.deepseek.com
DEEPSEEK_MODEL=deepseek-chat
```

配置 `DEEPSEEK_API_KEY` 后，需求解析、候选解释和重规划请求使用 DeepSeek；未配置时使用确定性的本地演示模式，不需要网络或密钥即可运行。密钥只放在本机 `.env`，不要提交到 Git。

## 支持范围与限制

- 当前版本支持北京、上海、广州、深圳、成都、重庆、西安、杭州、南京、厦门、昆明、三亚 12 个目的地；出发城市可以自由填写。支持 2–5 天、1–8 位同行者，以及预算、节奏、兴趣、饮食、老人同行、必去、排除和锁定约束。
- 规划数据来自 `data/china_places.json` 的精选景点目录，天气坐标来自 `data/destinations.json`；实时天气不可用时会明确标记并回退到演示天气。
- 路线距离、到达时间、开放时间和费用均为规划估算或目录参考，出行前必须再次核验实时交通、营业安排和价格。
- 应用使用 Streamlit session state 保存当前会话，不提供账号、跨会话历史、真实订票、支付或酒店库存。

## 测试与质量检查

```powershell
python -m pytest -q
python -m ruff check src tests streamlit_app.py
```

评价数据位于 `data/evaluation_cases.json`，包含 20 个确定性用例；评价测试在本地演示模式下要求通过率至少 90%。

## 提交材料

- `docs/submission/work-summary.md`：200 字以内作品简介。
- `docs/submission/application-outline.md`：20 页以内申请方案 PDF 大纲和页数分配。
- `docs/submission/demo-script.md`：5 分钟以内演示脚本。

大纲可直接粘贴到 Word、WPS 或 Markdown-to-PDF 工具生成 PDF。提交前确认 PDF 不超过 20 页、200MB；若使用 Pandoc，可执行 `pandoc docs/submission/application-outline.md -o outputs/application-outline.pdf`。
