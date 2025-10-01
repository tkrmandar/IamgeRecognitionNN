# Base image
FROM python:3.10-slim

# Set working directory
WORKDIR /app

# Copy requirements
COPY requirements.txt ./

# Install dependencies
RUN pip install --no-cache-dir --upgrade pip \
    && pip install --no-cache-dir -r requirements.txt

# Copy source code
COPY src/ ./src/

# Copy trained model
COPY best_model.h5 ./best_model.h5

# Set environment variables for Flask
ENV FLASK_APP=src/api.py
ENV FLASK_RUN_HOST=0.0.0.0

# Expose port
EXPOSE 5000

# Start Flask server
CMD ["python", "src/api.py", "--model", "best_model.h5", "--port", "5000"]
