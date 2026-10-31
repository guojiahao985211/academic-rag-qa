# 基于 RAG 的计算机学科专业问答助手

毕业设计 · 河北经贸大学计算机科学与技术专业

RAG 垂直问答系统：面向计算机学科课程答疑，支持离线词法检索 / 语义向量检索 / 混合检索，
自适应意图路由，答案可溯源（来源、章节、学科、资料性质），并内置计算 / 作图 / 算法演示工具层。

---

## 1. 环境要求

- **Docker Desktop**（Windows / macOS / Linux 均可；Windows 需开启 WSL2 后端并勾选 F 盘文件共享）
- **Python 3.11+**（仅用于宿主机启动脚本与本地调试；服务本身跑在容器里）
- **Cloudflare WARP**（强烈推荐）：容器内 NAT 直连 DeepSeek 不稳，启动脚本会让容器借道宿主 WARP 出口

## 2. 配置 DeepSeek Key

编辑仓库根目录的 `config.json`，填入你的 Key（其余保持默认即可）：

```json
{
  "api_key": "sk-你的DeepSeekKey",
  "base_url": "https://api.deepseek.com/v1",
  "model": "deepseek-chat"
}
```

> 没有 Key 也能跑：系统会进入"离线检索预览"模式，返回检索片段但不调用大模型。

## 3. 一键启动

在仓库根目录执行：

```bash
python stack_ctl.py up
```

脚本会：① 若宿主代理未运行则启动（监听 127.0.0.1:8899，供容器借道出网）；
② 拉起 `rag-api`（REST，8000）与 `rag-web`（界面，8501）两个容器。

启动后查看状态：

```bash
python stack_ctl.py status
```

## 4. 访问

- **交互界面**：浏览器打开 http://localhost:8501
- **REST 接口**：http://localhost:8000/ask （`-X POST`，body `{"question":"..."}`）；接口文档 http://localhost:8000/docs
- **健康检查**：http://localhost:8000/health

## 5. 停止

```bash
python stack_ctl.py down     # 停容器并关闭宿主代理
```

## 6. 常见问题

- **`/ask` 返回"⚠️ 大模型暂时不可用（网络超时）"而不是真实答案？**
  DeepSeek 服务偶发波动（高峰期易 503 或响应极慢）。系统已做健壮性处理：
  - 网络超时**不再无限挂起**，约 37s 内优雅降级为"检索片段 + 引用"；
  - DeepSeek 恢复正常后，容器经宿主代理即可稳定返回真实答案。
  - 若长期收不到真实答案，先确认 **WARP 已连接**且 **`stack_ctl.py up` 已把代理拉起**
    （`status` 中"宿主代理"应为"运行中"）。

- **改了 `config.json` 的 Key 不生效？**
  `config.json` 在容器内是只读挂载，需**重启容器**才生效：`python stack_ctl.py down && python stack_ctl.py up`。

- **容器健康检查显示 unhealthy？**
  通常是冷启动尚未完成，等 10~20s 再 `status`；若持续异常，看日志：`docker compose logs api`。

## 7. 目录与脚本

| 文件 | 说明 |
|---|---|
| `app.py` / `serve.py` | Streamlit 界面 / FastAPI 服务层 |
| `rag_core/` | RAG 核心（检索、问答链、向量库、LLM 客户端、配置） |
| `host_proxy.py` | 宿主 CONNECT 隧道代理（容器借道出网用） |
| `stack_ctl.py` | 一键启动 / 停止（代理 + Docker 栈） |
| `docker-compose.yml` / `Dockerfile` | 容器编排与镜像构建 |
| `docs/` | 设计文档与部署笔记 |
| `tests/` | 离线健壮性测试（`test_llm_resilience.py`） |
