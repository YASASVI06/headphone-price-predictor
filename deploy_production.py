"""
Production Deployment Script
File: deploy_production.py
"""

import os
import subprocess
import sys

def check_requirements():
    """Check if all requirements are installed"""
    try:
        subprocess.run([sys.executable, "-m", "pip", "show", "fastapi"], capture_output=True)
        return True
    except:
        return False

def deploy_api():
    """Deploy API to production"""
    
    print("=" * 60)
    print(" DEPLOYING TO PRODUCTION")
    print("=" * 60)
    
    # Option 1: Local deployment with gunicorn
    print("\n1. Starting Gunicorn server...")
    subprocess.Popen([
        sys.executable, "-m", "gunicorn", 
        "src.api:app", 
        "--workers", "4",
        "--worker-class", "uvicorn.workers.UvicornWorker",
        "--bind", "0.0.0.0:8000"
    ])
    
    # Option 2: Using ngrok for public URL
    print("\n2. Creating public URL with ngrok...")
    try:
        from pyngrok import ngrok
        public_url = ngrok.connect(8000)
        print(f"✅ Public URL: {public_url}")
        print(f"📚 API Docs: {public_url}/docs")
    except:
        print("⚠️ ngrok not installed. Install with: pip install pyngrok")
    
    print("\n" + "=" * 60)
    print(" DEPLOYMENT COMPLETE!")
    print("=" * 60)
    print("API running at: http://localhost:8000")
    print("Press Ctrl+C to stop")

def deploy_docker():
    """Deploy using Docker"""
    
    dockerfile = """
FROM python:3.9-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

EXPOSE 8000

CMD ["uvicorn", "src.api:app", "--host", "0.0.0.0", "--port", "8000"]
"""
    
    with open('Dockerfile', 'w') as f:
        f.write(dockerfile)
    
    print("✅ Dockerfile created")
    print("Run: docker build -t headphone-predictor .")
    print("Run: docker run -p 8000:8000 headphone-predictor")

if __name__ == "__main__":
    deploy_api()