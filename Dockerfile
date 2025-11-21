FROM python:3.10-slim

# Set environment variables
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    # Set MPLCONFIGDIR to a writable directory for matplotlib
    MPLCONFIGDIR=/tmp/matplotlib \
    # Hugging Face specific
    HOME=/home/user \
    PATH=/home/user/.local/bin:$PATH

# Install system dependencies
# We combine apt-get update and install to keep the layer small
# and install the fonts required for Chinese support
RUN apt-get update && apt-get install -y \
    libsm6 \
    libxext6 \
    libxrender-dev \
    libgomp1 \
    fonts-noto-cjk \
    fonts-arphic-uming \
    fonts-arphic-ukai \
    build-essential \
    python3-dev \
    && rm -rf /var/lib/apt/lists/*

# Create a non-root user (required by HF Spaces)
RUN useradd -m -u 1000 user

# Switch to the non-root user
USER user

# Set working directory
WORKDIR $HOME/app

# Copy requirements first to leverage Docker cache
COPY --chown=user requirements.txt packages.txt ./

# Install Python dependencies
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir setuptools wheel && \
    pip install --no-cache-dir -r requirements.txt

# Copy the rest of the application
COPY --chown=user . .

# Download the model during build time
RUN python download_model.py

# Expose the port (HF Spaces expects 7860)
EXPOSE 7860

# Command to run the application
CMD ["python", "app.py"]
