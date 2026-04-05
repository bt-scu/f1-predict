# RacePredict — Build Roadmap

## Phase 1: ML Pipeline (Local) ← YOU ARE HERE
Get the model working end to end before touching cloud.

- [x] DB schema designed + migrated
- [x] Data extraction (FastF1 → Postgres)
- [ ] `features.py` — build 15-feature matrix from DB
- [ ] `net.py` — PyTorch MLP architecture
- [ ] `train.py` — training loop, save weights
- [ ] `eval.py` — accuracy metrics (MAE on position, top-3 accuracy)
- [ ] `predict.py` — load model, run inference, return ranked order

**Goal:** `python -m model.train` works and produces a `.pt` file. `python -m model.predict` returns a predicted finishing order for the next race.

---

## Phase 2: API + Frontend (Local)
Wire the model to FastAPI + React before deploying anywhere.

- [ ] FastAPI routes (`/predictions`, `/predictions/{race_id}`, `/results`)
- [ ] Store predictions to DB (Prediction table)
- [ ] React dashboard — predictions table, post-race actuals, accuracy chart
- [ ] APScheduler cron job running locally (Thursday pre-race)

**Goal:** `docker compose up` runs the full stack locally. Dashboard shows predictions.

---

## Phase 3: Dockerize + CI/CD
Containerize everything properly.

- [ ] Production Dockerfiles (backend + frontend)
- [ ] `docker-compose.prod.yml` (no hot reload, proper env vars)
- [ ] GitHub Actions pipeline:
  - Build Docker images
  - Push to **ECR** (AWS container registry)
  - Deploy to EC2 via SSH

---

## Phase 4: AWS Deployment
Deploy the stack. This is where it gets expensive if you're not careful — see free tier notes below.

- [ ] **VPC** — public subnet (EC2) + private subnet (RDS)
- [ ] **EC2** (t2.micro free tier) — Docker Compose + Nginx reverse proxy
- [ ] **RDS** (PostgreSQL, db.t3.micro free tier) — swap local Postgres connection string
- [ ] **S3** — store model weights + FastF1 cache
- [ ] **SSM Parameter Store** — DB credentials, secrets (replaces .env)
- [ ] **ECR** — Docker image storage (feeds GitHub Actions deploy)

---

## Phase 5: Serverless Cron
Replace APScheduler with proper AWS scheduling.

- [ ] **EventBridge rule** — cron expression `cron(0 9 ? * 5 *)` (Thursdays 9am UTC)
- [ ] **Lambda function** — triggered by EventBridge, calls FastAPI `/run-prediction` endpoint
- [ ] **IAM role** — Lambda execution role with minimal permissions

---

## Phase 6: Infrastructure as Code
Define all AWS resources in Terraform so the whole setup is reproducible.

- [ ] `terraform/` directory with:
  - `vpc.tf` — networking
  - `ec2.tf` — instance + security groups
  - `rds.tf` — managed Postgres
  - `s3.tf` — model artifact bucket
  - `iam.tf` — roles + OIDC for GitHub Actions
  - `eventbridge.tf` + `lambda.tf` — cron job

---

## AWS Free Tier — What's Free (12 months)

| Service | Free Tier | RacePredict Usage | Cost Risk |
|---------|-----------|-------------------|-----------|
| EC2 | t2.micro 750h/mo | ✅ Fits if only instance | Low |
| RDS | db.t3.micro 750h/mo | ✅ Fits if only instance | Low |
| S3 | 5GB storage | ✅ Model weights are tiny | Low |
| Lambda | 1M requests/mo | ✅ 1 call/week = nothing | Free forever |
| EventBridge | 14M events/mo | ✅ 1 event/week | Free forever |
| ECR | 500MB/mo | ⚠️ Docker images can be large | Watch size |
| SSM Parameter Store | Standard = free | ✅ | Free forever |
| VPC | Free | ✅ | Free |
| Data transfer | 1GB/mo free | ⚠️ FastF1 downloads are big | Keep cache on EC2 |

**Key risk:** RDS + EC2 both running = 2 instances, only 1 gets free tier.
**Solution:** Run Postgres on EC2 itself (Docker) in dev, only use RDS in final deployment — or just accept ~$15/mo for RDS db.t3.micro.

**After 12 months:** EC2 t2.micro ~$8.50/mo, RDS db.t3.micro ~$14/mo. Total ~$25/mo if you keep it running.

**To stay free longer:** Use EC2 for everything (Postgres in Docker on the same instance). Only add RDS if you want the managed experience for the portfolio story.
