# 基于 RAG 的计算机学科专业问答助手 —— 应用镜像
# 构建：docker build -t rag-cs-assistant:1.4 .
# 运行：docker run --rm -p 8000:8000 -p 8501:8501 rag-cs-assistant:1.4
FROM python:3.11-slim

LABEL org.opencontainers.image.title="CS-RAG-Assistant" \
      org.opencontainers.image.description="RAG 计算机学科问答助手（FastAPI + Streamlit）" \
      org.opencontainers.image.version="1.4.0"

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

# 依赖先单独 copy，利用 Docker 层缓存（改代码不会重装依赖）
# 默认走清华 PyPI 镜像：国内直连可达，WARP/代理环境下同样可用；
# 需要换源时：docker build --build-arg PIP_INDEX_URL=https://pypi.org/simple ...
ARG PIP_INDEX_URL=https://pypi.tuna.tsinghua.edu.cn/simple
COPY requirements.txt ./
RUN pip install --no-cache-dir -i "$PIP_INDEX_URL" -r requirements.txt

COPY rag_core/ ./rag_core/
COPY serve.py app.py ./
# 内置示例知识库（开放层 14 篇 + 核心层知识卡 8 张）
COPY sample_data/ ./sample_data/
COPY docs/ ./docs/

# 数据目录：索引与用户上传，建议用 volume 挂载以便持久化
RUN mkdir -p /app/data/uploads
ENV RAG_API_PORT=8000

EXPOSE 8000 8501

# 非 root 运行
RUN useradd -u 10001 -m appuser && chown -R appuser:appuser /app
USER appuser

HEALTHCHECK --interval=30s --timeout=5s --start-period=15s --retries=3 \
    CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8000/health',timeout=4).status==200 else 1)"

# 默认启动 REST 服务；如需界面，把 command 换成下面的 streamlit 行
CMD ["uvicorn", "serve:app", "--host", "0.0.0.0", "--port", "8000"]
# CMD ["streamlit", "run", "app.py", "--server.port=8501", "--server.address=0.0.0.0"]
