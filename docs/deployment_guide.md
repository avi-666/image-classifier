# Deployment Guide - Image Classifier

This guide outlines the step-by-step process to deploy the **FastAPI Service** and **Streamlit Dashboard** to the cloud (Render / Hugging Face Spaces).

---

## Option 1: Deploy API to Render (Free Web Service)

Render allows free hosting for web services connected directly to your GitHub repository.

### Step-by-Step Instructions:
1. Go to [https://render.com](https://render.com) and log in using your GitHub account (`avi-666`).
2. Click **New +** > **Web Service**.
3. Select your repository: `image-classifier`.
4. Configure the settings:
   - **Name:** `image-classifier-api`
   - **Region:** Any (e.g., Singapore or Frankfurt)
   - **Branch:** `main`
   - **Runtime:** `Python 3`
   - **Build Command:** `pip install -r requirements.txt`
   - **Start Command:** `uvicorn api.main:app --host 0.0.0.0 --port $PORT`
   - **Instance Type:** `Free`
5. Click **Create Web Service**.
6. Once deployed, Render will provide a public URL:
   - Example: `https://image-classifier-api.onrender.com`
7. Test the API:
   - Home: `https://image-classifier-api.onrender.com/`
   - Docs (Swagger UI): `https://image-classifier-api.onrender.com/docs`

---

## Option 2: Deploy Dashboard to Hugging Face Spaces (Free 16GB RAM)

Hugging Face Spaces provides a free 16GB RAM CPU tier, perfect for Machine Learning models and Streamlit dashboards.

### Step-by-Step Instructions:
1. Go to [https://huggingface.co/spaces](https://huggingface.co/spaces) and log in.
2. Click **Create new Space**.
3. Configure the Space:
   - **Space name:** `image-classifier`
   - **License:** `mit` or `apache-2.0`
   - **Space SDK:** Select **Streamlit**
   - **Space hardware:** `CPU basic (2 vCPU · 16 GB RAM · Free)`
4. Under "Files", you can either:
   - Connect your GitHub repository (`avi-666/image-classifier`), or
   - Clone the space repo and push the project files.
5. Hugging Face will automatically run `app.py` and your Streamlit dashboard will be live!

---

## Connecting the Dashboard to the Live API

In `dashboard/app.py`:
1. In the sidebar under **⚙️ Configuration**:
2. Set **FastAPI Base URL** to your Render URL:
   `https://image-classifier-api.onrender.com`
3. The dashboard will automatically connect and show:
   `🟢 API Connected & Model Loaded`

---

## Screenshots Checklist for Submission (Week 5/6)
1. Screenshot of the Swagger UI (`/docs`) on Render.
2. Screenshot of the Streamlit Dashboard with an uploaded image and Top-3 predictions chart.
3. Save screenshots to `docs/screenshots/` for Sadhna to include in the project report.
