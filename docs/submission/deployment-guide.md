# 轻行智旅公网部署指南

## 推荐方式：Streamlit Community Cloud

该方式会生成一个公网 HTTPS 地址，评委无需安装 Python，也不要求你的电脑持续开机。

### 1. 准备 GitHub 仓库

将项目完整上传到 GitHub，至少包含：

```text
streamlit_app.py
src/
data/
requirements.txt
pyproject.toml
```

不要上传 `.env`、DeepSeek API Key、`.venv` 和测试缓存目录。

### 2. 创建在线应用

1. 打开 <https://share.streamlit.io/> 并使用 GitHub 登录。
2. 点击 **创建应用**（英文界面显示为 **New app**）。
3. 选择刚才的仓库、`main` 分支和文件 `streamlit_app.py`。
4. 点击 **部署**（英文界面显示为 **Deploy**），等待依赖安装和应用启动。
5. 部署完成后复制形如 `https://项目名.streamlit.app` 的地址，用于报名表和演示视频。

### 3. 配置 DeepSeek（可选）

作品没有 API Key 也能使用本地演示模式。如果需要在线调用 DeepSeek，在应用的 **Settings → Secrets** 中填写：

```toml
DEEPSEEK_API_KEY = "你的密钥"
DEEPSEEK_BASE_URL = "https://api.deepseek.com"
DEEPSEEK_MODEL = "deepseek-chat"
```

不要把密钥写入 GitHub 文件或直接放进报名材料。

### 4. 发布前检查

- 用手机流量打开公网地址，确认不是只在本机可访问。
- 使用无痕窗口打开，确认不依赖你的浏览器登录状态。
- 分别选择北京、西安和三亚，确认目的地景点会随选择变化；出发城市填写任意城市名，确认可以提交。
- 点击“生成行程”，确认页面能生成两套方案且展示内容为中文。
- 锁定一个方案后点击“雨天局部重排”，确认反馈闭环可运行。
- 在报名表填写完整 HTTPS 地址，不要填写 `localhost`、`127.0.0.1` 或 `192.168.x.x`。

## 没有 GitHub 时的临时方案

可以在本机启动后使用 Cloudflare Tunnel 或 ngrok 转发端口，但该地址依赖你的电脑、网络和进程，稳定性不如 Streamlit Community Cloud，不建议作为最终参赛链接。

本机启动命令：

```powershell
streamlit run streamlit_app.py --server.address 0.0.0.0 --server.port 8501
```

这条命令只解决“同一局域网访问”，不能自动获得公网地址。
