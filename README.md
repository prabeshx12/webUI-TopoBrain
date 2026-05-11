# Topo-Brain Web UI

Full-stack inference app for Topo-Brain. The original repository is left untouched; this folder contains the FastAPI backend and React + Vite frontend.

## Backend

```powershell
cd backend
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
uvicorn app.main:app --host 0.0.0.0 --port 8000
```

The backend defaults to the copied files under `topobrain_core/`. Place your checkpoint at `topobrain_core/checkpoint/105.pt`, or set `CHECKPOINT_PATH` if you want to use a checkpoint somewhere else.

## Frontend

```powershell
cd frontend
npm install
npm run dev
```

Open the Vite URL and point it at the backend on `http://localhost:8000`.

## API

- `GET /health`
- `GET /model-info`
- `POST /jobs`
- `GET /jobs/{job_id}`
- `GET /jobs/{job_id}/artifacts`
- `GET /jobs/{job_id}/download/{name}`

Input NIfTI volumes must already be normalized to `[-1, 1]`. Use the Topo-Brain preprocessing pipeline with diffusion normalization before uploading.
