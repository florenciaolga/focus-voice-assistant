FROM python:3.11-slim

ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HOME=/home/user \
    HF_HOME=/home/user/.cache/huggingface \
    FOCUS_ASR=hybrid \
    FOCUS_DB=/home/user/app/data/focus.db

RUN useradd -m -u 1000 user
USER user
WORKDIR /home/user/app

COPY --chown=user requirements.txt .
RUN pip install --user torch --index-url https://download.pytorch.org/whl/cpu \
 && pip install --user -r requirements.txt
ENV PATH=/home/user/.local/bin:$PATH

RUN mkdir -p models data \
 && python -c "import urllib.request, zipfile, io; \
data = urllib.request.urlopen('https://alphacephei.com/vosk/models/vosk-model-small-en-us-0.15.zip').read(); \
zipfile.ZipFile(io.BytesIO(data)).extractall('models')" \
 && python -c "from faster_whisper import WhisperModel; WhisperModel('tiny', device='cpu', compute_type='int8')"

COPY --chown=user . .

EXPOSE 7860
CMD ["uvicorn", "web.server:app", "--host", "0.0.0.0", "--port", "7860"]
