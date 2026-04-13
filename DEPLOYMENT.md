# 🚀 Deployment Guide for Churn Prediction Project

This guide provides multiple deployment options for your Customer Churn Prediction ML project.

## 📋 Table of Contents

- [Prerequisites](#prerequisites)
- [Option 1: Docker Deployment](#option-1-docker-deployment)
- [Option 2: Heroku Cloud Deployment](#option-2-heroku-cloud-deployment)
- [Option 3: Render Cloud Deployment](#option-3-render-cloud-deployment)
- [Option 4: AWS EC2 Deployment](#option-4-aws-ec2-deployment)
- [Option 5: Local Production Setup](#option-5-local-production-setup)
- [Monitoring and Maintenance](#monitoring-and-maintenance)

## 🎯 Prerequisites

### Required Software
- Docker and Docker Compose (for containerized deployment)
- Git (for version control)
- Heroku CLI (for Heroku deployment)
- AWS CLI (for AWS deployment)

### Account Setup
- Docker Hub account (for container registry)
- Heroku account (for cloud deployment)
- Render account (alternative cloud platform)
- AWS account (for EC2 deployment)

---

## 🐳 Option 1: Docker Deployment (Recommended)

### Step 1: Build Docker Image
```bash
# Build the Docker image
docker build -t churn-prediction-api .

# Tag for Docker Hub (replace with your username)
docker tag churn-prediction-api yourusername/churn-prediction-api:latest
```

### Step 2: Run Locally with Docker
```bash
# Run the container
docker run -p 5000:5000 churn-prediction-api

# Or use Docker Compose
docker-compose up -d
```

### Step 3: Push to Docker Hub
```bash
# Login to Docker Hub
docker login

# Push the image
docker push yourusername/churn-prediction-api:latest
```

### Step 4: Deploy to Cloud (Any Platform)
```bash
# Pull and run on any cloud platform
docker run -d -p 5000:5000 yourusername/churn-prediction-api:latest
```

---

## ☁️ Option 2: Heroku Cloud Deployment

### Step 1: Install Heroku CLI
```bash
# Download and install from https://devcenter.heroku.com/articles/heroku-cli
```

### Step 2: Login to Heroku
```bash
heroku login
```

### Step 3: Create Heroku App
```bash
# Create new app
heroku create your-churn-api-name

# Or use existing app
heroku git:remote -a your-churn-api-name
```

### Step 4: Prepare for Deployment
```bash
# Create .gitignore if not exists
echo "__pycache__/" >> .gitignore
echo "*.pyc" >> .gitignore
echo "models/" >> .gitignore

# Initialize Git repository
git init
git add .
git commit -m "Initial deployment commit"
```

### Step 5: Deploy to Heroku
```bash
# Push to Heroku
git push heroku main

# Or if using master branch
git push heroku master
```

### Step 6: Verify Deployment
```bash
# Open the app
heroku open

# Check logs
heroku logs --tail
```

---

## 🎨 Option 3: Render Cloud Deployment

### Step 1: Sign up for Render
- Go to [render.com](https://render.com) and create an account
- Connect your GitHub repository

### Step 2: Create Web Service
1. Click "New +" → "Web Service"
2. Connect your GitHub repository
3. Configure build settings:
   - **Build Command**: `pip install -r requirements-prod.txt && cd data && python generate_dataset.py && cd ../src && python data_preprocessing.py && python train_model.py`
   - **Start Command**: `python app/production_app.py`
   - **Runtime**: Python 3

### Step 3: Environment Variables
Add these environment variables:
- `FLASK_ENV=production`
- `PORT=10000`

### Step 4: Deploy
- Click "Create Web Service"
- Render will automatically deploy your application

---

## 🏗️ Option 4: AWS EC2 Deployment

### Step 1: Launch EC2 Instance
```bash
# Using AWS CLI
aws ec2 run-instances \
    --image-id ami-0c02fb55956c7d3165 \
    --instance-type t2.micro \
    --key-name your-key-pair \
    --security-group-ids sg-903004f8 \
    --subnet-id subnet-6e7f829e \
    --user-data file://user-data.sh
```

### Step 2: User Data Script (user-data.sh)
```bash
#!/bin/bash
yum update -y
yum install -y docker
service docker start
usermod -a -G docker ec2-user

# Pull and run your Docker image
docker run -d -p 80:5000 yourusername/churn-prediction-api:latest
```

### Step 3: SSH into Instance
```bash
ssh -i your-key-pair.pem ec2-user@your-ec2-ip
```

### Step 4: Manual Setup (Alternative)
```bash
# Update system
sudo apt update && sudo apt upgrade -y

# Install Docker
curl -fsSL https://get.docker.com -o get-docker.sh
sh get-docker.sh

# Install Docker Compose
sudo curl -L "https://github.com/docker/compose/releases/download/v2.20.0/docker-compose-$(uname -s)-$(uname -m)" -o /usr/local/bin/docker-compose
sudo chmod +x /usr/local/bin/docker-compose

# Clone your repository
git clone https://github.com/yourusername/churn-prediction-ml.git
cd churn-prediction-ml

# Run with Docker Compose
docker-compose up -d
```

---

## 💻 Option 5: Local Production Setup

### Step 1: Production Environment
```bash
# Create production environment
python -m venv prod_env
source prod_env/bin/activate  # Linux/Mac
# or
prod_env\Scripts\activate  # Windows

# Install production dependencies
pip install -r requirements-prod.txt
```

### Step 2: Setup Gunicorn
```bash
# Install Gunicorn
pip install gunicorn

# Create Gunicorn config file
cat > gunicorn.conf.py << EOF
bind = "0.0.0.0:5000"
workers = 4
worker_class = "sync"
worker_connections = 1000
max_requests = 1000
max_requests_jitter = 100
timeout = 30
keepalive = 2
preload_app = True
EOF
```

### Step 3: Run with Gunicorn
```bash
# Start production server
gunicorn --config gunicorn.conf.py app.production_app:app
```

### Step 4: Setup Systemd Service (Linux)
```bash
# Create service file
sudo nano /etc/systemd/system/churn-api.service
```

Service file content:
```ini
[Unit]
Description=Churn Prediction API
After=network.target

[Service]
User=www-data
Group=www-data
WorkingDirectory=/path/to/your/project
Environment="PATH=/path/to/your/project/prod_env/bin"
ExecStart=/path/to/your/project/prod_env/bin/gunicorn --config gunicorn.conf.py app.production_app:app
Restart=always

[Install]
WantedBy=multi-user.target
```

```bash
# Enable and start service
sudo systemctl enable churn-api
sudo systemctl start churn-api
sudo systemctl status churn-api
```

---

## 📊 Monitoring and Maintenance

### Health Checks
```bash
# API Health Check
curl http://your-domain.com/health

# Docker Health Check
docker ps --format "table {{.Names}}\t{{.Status}}"
```

### Logging
```bash
# Docker logs
docker logs churn-prediction-api

# Heroku logs
heroku logs --tail

# Local logs
tail -f app.log
```

### Performance Monitoring
- Use tools like New Relic, DataDog, or Prometheus
- Monitor response times, error rates, and resource usage
- Set up alerts for high error rates or downtime

### Model Retraining Schedule
```bash
# Create a retraining script
cat > retrain_model.py << EOF
#!/usr/bin/env python3
import subprocess
import sys

def run_command(command):
    result = subprocess.run(command, shell=True, capture_output=True, text=True)
    if result.returncode != 0:
        print(f"Error: {result.stderr}")
        sys.exit(1)
    return result.stdout

# Retrain pipeline
print("Starting model retraining...")
run_command("cd data && python generate_dataset.py")
run_command("cd src && python data_preprocessing.py")
run_command("cd src && python train_model.py")
print("Model retraining completed!")
EOF

# Add to crontab for weekly retraining
crontab -e
# Add this line:
# 0 2 * * 0 /path/to/your/project/retrain_model.py >> /var/log/churn_retrain.log 2>&1
```

---

## 🔧 Configuration Files

### Environment Variables
Create `.env` file:
```bash
FLASK_ENV=production
PORT=5000
SECRET_KEY=your-secret-key-here
DATABASE_URL=your-database-url-here
```

### Nginx Configuration (Optional)
```nginx
server {
    listen 80;
    server_name your-domain.com;

    location / {
        proxy_pass http://localhost:5000;
        proxy_set_header Host $host;
        proxy_set_header X-Real-IP $remote_addr;
        proxy_set_header X-Forwarded-For $proxy_add_x_forwarded_for;
        proxy_set_header X-Forwarded-Proto $scheme;
    }
}
```

---

## 🚀 Quick Deployment Commands

### Docker (Fastest)
```bash
# One command deployment
docker-compose up -d
```

### Heroku (Cloud)
```bash
# Deploy to Heroku
git add .
git commit -m "Deploy to Heroku"
git push heroku main
```

### Render (Cloud - No CLI needed)
1. Connect GitHub repo to Render
2. Auto-deploy on push to main branch

---

## 📱 Testing Your Deployment

### Health Check
```bash
# Test health endpoint
curl -X GET http://your-domain.com/health

# Test prediction
curl -X POST http://your-domain.com/predict \
  -H "Content-Type: application/json" \
  -d '{"gender":"Female","SeniorCitizen":0,"Partner":"Yes","Dependents":"No","tenure":12,"PhoneService":"Yes","MultipleLines":"No","InternetService":"Fiber optic","OnlineSecurity":"No","OnlineBackup":"No","DeviceProtection":"Yes","TechSupport":"No","StreamingTV":"Yes","StreamingMovies":"No","Contract":"Month-to-month","PaperlessBilling":"Yes","PaymentMethod":"Electronic check","MonthlyCharges":75.50,"TotalCharges":906.00}'
```

### Load Testing
```bash
# Install Apache Bench
sudo apt-get install apache2-utils

# Load test
ab -n 1000 -c 10 http://your-domain.com/health
```

---

## 🎯 Production Checklist

- [ ] Model trained and saved
- [ ] All dependencies in requirements-prod.txt
- [ ] Environment variables configured
- [ ] Health check endpoint working
- [ ] Error handling implemented
- [ ] Logging configured
- [ ] HTTPS/SSL configured
- [ ] Monitoring set up
- [ ] Backup strategy in place
- [ ] Documentation updated

---

## 🆘 Troubleshooting

### Common Issues
1. **Port already in use**: Kill existing processes or change port
2. **Model not found**: Ensure model files are in correct directory
3. **Permission denied**: Check file permissions and user rights
4. **Memory issues**: Increase server memory or optimize model
5. **Slow responses**: Add caching or optimize preprocessing

### Debug Commands
```bash
# Check Docker logs
docker logs churn-prediction-api

# Check running processes
ps aux | grep python

# Check port usage
netstat -tulpn | grep :5000

# Test locally
python -c "import app.production_app; print('Import successful')"
```

---

## 📞 Support

For deployment issues:
1. Check logs for error messages
2. Verify all configuration files
3. Test locally before deploying
4. Check cloud platform documentation
5. Create GitHub issue for project-specific problems

---

**Note**: Choose the deployment option that best fits your needs. Docker is recommended for consistency across environments, while cloud platforms like Heroku/Render offer easier management.
