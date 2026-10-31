# 临时测试：验证 docker build 过程中 daemon 侧能否从国内 PyPI 镜像下载并安装
# （numpy wheel 约 15MB，足以触发"大传输卡死"问题；测试完成后可删除本文件）
FROM python:3.11-slim
RUN pip install --no-cache-dir -i https://pypi.tuna.tsinghua.edu.cn/simple numpy==1.26.4 \
    && python -c "import numpy; print('numpy', numpy.__version__)"
