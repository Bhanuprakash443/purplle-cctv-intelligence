# Production-grade Dockerfile for Purplle Store Intelligence System
FROM python:3.11-slim

# Set environment variables
ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1
ENV DEBIAN_FRONTEND=noninteractive

# Install system dependencies required for OpenCV, FFmpeg, and Python environments
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    libglib2.0-0 \
    libgl1-mesa-glx \
    ffmpeg \
    && apt-get clean \
    && rm -rf /var/lib/apt/lists/*

# Set working directory inside container
WORKDIR /app

# Install python dependencies directly to save build layer cache
RUN pip install --no-cache-dir --upgrade pip
RUN pip install --no-cache-dir \
    ultralytics>=8.3.0 \
    fastapi>=0.100.0 \
    uvicorn>=0.20.0 \
    pandas>=2.0.0 \
    openpyxl>=3.1.0 \
    opencv-python-headless>=4.8.0 \
    lap>=0.5.13

# Copy the entire workspace into the container
COPY . /app

# Expose port 8000 for uvicorn access
EXPOSE 8000

# Run the uvicorn API server on boot
CMD ["python", "backend/main.py"]
