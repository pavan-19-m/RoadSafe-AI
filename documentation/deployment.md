# RoadSafe AI -- Deployment & Operations Guide

## 1. Local Development (Without Docker)
1. Activate Python 3.12 virtual environment and install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
2. Build the React frontend:
   ```bash
   cd frontend && npm ci && npm run build
   ```
3. Bootstrap the database, ingest `data/rta_dataset_raw.csv`, and train all models:
   ```bash
   python -m backend.seed_and_train
   ```
4. Launch the unified FastAPI + SPA server:
   ```bash
   python run.py
   ```
   Open `http://127.0.0.1:8000`. Default accounts:
   - Admin: `admin@roadsafe.ai` / `Admin@12345`
   - Analyst: `analyst@roadsafe.ai` / `Analyst@12345`
   - Viewer: `viewer@roadsafe.ai` / `Viewer@12345`

## 2. Docker Compose Deployment (PostgreSQL + Redis + MinIO + Celery + Nginx)
1. Copy `.env.example` to `.env` and set a strong `SECRET_KEY` and database passwords.
2. Start the full stack:
   ```bash
   docker compose up --build -d
   ```
3. Run Alembic migrations inside the backend container:
   ```bash
   docker compose exec backend alembic upgrade head
   ```
4. Verify `/api/v1/health` and `/api/v1/ready`.

## 3. Cloud Deployment & Scaling Path
- **Frontend:** Static Vite build served via Nginx, Cloudflare Pages, or Vercel.
- **API & Celery Workers:** Containerized (`Dockerfile.backend`) on Render, Railway, Fly.io, or AWS ECS. Scale API replicas horizontally (stateless JWT) and scale Celery worker concurrency independently.
- **PostgreSQL & Redis:** Managed PostgreSQL (Neon/Supabase/RDS) and Managed Redis (Upstash/ElastiCache).
- **Object Storage:** AWS S3, Cloudflare R2, or MinIO via `STORAGE_BACKEND=s3`.

## 4. Backup & Recovery
- **PostgreSQL:** `pg_dump -Fc roadsafe > roadsafe_$(date +%F).dump` and restore via `pg_restore -d roadsafe`.
- **Object Storage:** Sync MinIO/S3 bucket (`mc mirror` or `aws s3 sync`) to cold backup storage.
