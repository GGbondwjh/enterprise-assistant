# 企业智能知识助手 Docker 镜像
FROM python:3.13-slim

# 日志立即输出，便于 docker logs 查看
ENV PYTHONUNBUFFERED=1

# 国内 pip 源，加速构建
ENV PIP_INDEX_URL=https://pypi.tuna.tsinghua.edu.cn/simple

WORKDIR /app

# 分层缓存：先装依赖（依赖不变时这层走缓存）
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# 最后复制代码（代码经常变，放后面才能利用缓存）
COPY . .

EXPOSE 8000

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
