# RoadSafe AI -- Security Architecture

## 1. Authentication & Session Management
- **Password Hashing:** Argon2 (`argon2-cffi`, time_cost=2, memory_cost=65536, parallelism=2). Passwords are never stored or logged in plaintext.
- **Tokens:** Short-lived HS256 JWT access tokens (`ACCESS_TOKEN_EXPIRE_MINUTES=30`) paired with rotating SHA-256-hashed refresh tokens (`REFRESH_TOKEN_EXPIRE_DAYS=7`) persisted in `refresh_tokens` with revocation support.
- **Cookie + CSRF:** Browser sessions use `HttpOnly`, `SameSite=Lax` cookies plus double-submit `csrf_token` / `X-CSRF-Token` validation on state-changing requests (`POST`, `PUT`, `PATCH`, `DELETE`).

## 2. Role-Based Access Control (RBAC)
Enforced server-side via `require_roles(...)` in `backend/app/security/rbac.py`:
- `ADMIN`: User management, audit logs, system configuration, plus all Analyst/Viewer rights.
- `ANALYST`: Dataset upload/deletion, training jobs, model activation, predictions, SHAP, image analysis, report generation.
- `VIEWER`: Read-only access to permitted datasets, models, evaluation metrics, EDA, and reports.

## 3. File Upload Security (`backend/app/security/upload_security.py`)
- Rejects non-CSV or executable/script payloads (`MZ`, `ELF`, `PK`, `%PDF`, `<html`, `<script`).
- Enforces `MAX_UPLOAD_SIZE_MB` (50 MB) and `MAX_DATASET_ROWS` (250,000).
- Sanitizes filenames with random UUID prefixes; never trusts user paths.
- Images validated via `PIL.Image.verify()`, `MAX_IMAGE_PIXELS` decompression-bomb guard, and `MAX_IMAGE_SIZE_MB` (10 MB).
- All uploads stored in isolated object storage outside frontend static assets.

## 4. Rate Limiting & HTTP Hardening
- Redis-backed sliding-window rate limiter (`backend/app/security/rate_limit.py`) with in-memory fallback, returning HTTP `429` with `Retry-After`.
- Security response headers (`X-Content-Type-Options: nosniff`, `X-Frame-Options: DENY`, `Referrer-Policy: strict-origin-when-cross-origin`, `X-Request-ID`).
- Restricted CORS origins configured via `CORS_ORIGINS`.
