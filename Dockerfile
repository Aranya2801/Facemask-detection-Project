FROM python:3.11-slim

RUN apt-get update && apt-get install -y --no-install-recommends libglib2.0-0 libgl1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt opencv-python-headless \
    && pip uninstall -y opencv-python

COPY facemask/ facemask/
COPY app/ app/
COPY models/ models/
COPY detect.py .

EXPOSE 5000
# pass a camera with --device /dev/video0, or an RTSP url via --source
CMD ["python", "app/server.py", "--host", "0.0.0.0", "--port", "5000"]
