# 代码执行沙箱镜像（用于 solver/sandbox.py 的 docker 后端）
# 构建：docker build -t rag-sandbox:py311 -f docker/sandbox.Dockerfile .
# 配置：Settings.docker_image = "rag-sandbox:py311"
#
# 说明：镜像只用来跑一段一次性 Python 程序，因此尽量瘦身、去掉不必要的工具。
FROM python:3.11-slim

LABEL org.opencontainers.image.title="rag-sandbox" \
      org.opencontainers.image.description="一次性 Python 代码执行沙箱（无网络、只读根文件系统）"

# 去掉包管理器与编译器残留，减小攻击面。
# 注意：apt-get update 需要外网；离线/内网环境构建时允许失败（slim 基础镜像
# 本身不含 gcc/g++/make，purge 只是兜底），因此这里不因网络问题中断构建。
RUN apt-get update 2>/dev/null || true \
    && apt-get purge -y --auto-remove gcc g++ make 2>/dev/null || true \
    && rm -rf /var/lib/apt/lists/* \
    && useradd -u 65534 -M -s /usr/sbin/nologin nobody 2>/dev/null || true

# 默认环境变量：禁用字节码写入、禁用用户站点包
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONNOUSERSITE=1 \
    PYTHONHASHSEED=0

# 容器内以非 root 运行（也可由 run 命令的 --user 指定）
USER 65534:65534

# 程序经 stdin 传入：`docker run --rm -i <image> timeout 3 python -I -B -`
CMD ["python", "-I", "-B", "-"]
