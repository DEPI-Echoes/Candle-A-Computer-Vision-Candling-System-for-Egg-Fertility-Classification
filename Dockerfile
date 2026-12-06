# Hugging Face Space (Docker) image: FastAPI (internal, port 8000) + Streamlit (public, port 7860)
FROM python:3.12-slim

RUN apt-get update && apt-get install -y --no-install-recommends libglib2.0-0 libgl1 \
    && rm -rf /var/lib/apt/lists/*
RUN useradd -m -u 1000 user
USER user
ENV PATH="/home/user/.local/bin:$PATH" HOME=/home/user
WORKDIR /home/user/app

COPY --chown=user requirements.txt requirements-model.txt ./
# CPU-only PyTorch first (the default download is huge and needs a GPU we don't have)
RUN pip install --no-cache-dir torch torchvision --index-url https://download.pytorch.org/whl/cpu \
 && pip install --no-cache-dir -r requirements.txt -r requirements-model.txt

COPY --chown=user . .
RUN sed -i "s/\r$//" start.sh && chmod +x start.sh
EXPOSE 7860
CMD ["./start.sh"]
