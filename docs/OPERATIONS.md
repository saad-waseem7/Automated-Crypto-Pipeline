# Operations

Runbooks for running, testing and troubleshooting. For how the system works, see
[ARCHITECTURE.md](ARCHITECTURE.md).

## Daily use: start and stop without downloads

```bash
make start      # Compose stack, then Minikube and the cluster. Nothing is pulled or built.
make status     # what is running
make stop       # stop everything, keeping all volumes, images and the cluster
```

`make start` runs `docker compose up -d --pull never --no-build`, restarts a stopped Minikube from
its saved configuration, waits until the pods are Ready, and tells you if `/etc/hosts` points at an
outdated Minikube address (it prints the fix and never runs sudo itself). If an image or the cluster
is missing it stops and names the one-time command instead of downloading behind your back.
`K8S=0 make start` skips Kubernetes. After a reboot Docker restarts containers that were running,
but Minikube never restarts itself, so run `make start`.

### What downloads, and when

| Action | Network use |
|--------|-------------|
| First `make build` | Base images (Python, Airflow, Postgres, busybox) and pip packages. Large, once. |
| First `make k8s-up` | Minikube base image, Kubernetes images, ingress and metrics-server images, the application image from GHCR. Large, once. |
| `make start`, `make stop`, `make status` | None. |
| `make k8s-up` again | None for images. Skips addons that are installed and skips the bootstrap training job when a model is on the volume. |
| `make build` after a code change | Only layers that changed. The dependency layers are cached, so editing code downloads nothing; changing `app/requirements.txt` re-downloads the packages. |
| Airflow DAG or CronJob run | A few kilobytes: only new daily candles from Binance, since raw data persists on a volume. |
| Kubeflow | None. It is a compiled spec and is not deployed. |

Never run `minikube delete`, `docker compose down -v` or `docker system prune -a`: they erase the
cluster, the volumes or the cached images, and the next start is a full download again. If you ever
need a clean slate, expect the one-time downloads above.

If a start does download, something upstream changed: a deleted image, a changed
`app/requirements.txt`, or a moved base-image tag on a rebuild. Compose and Kubernetes themselves
never pull images that are already present (`pull_policy: never` for the locally built images,
`imagePullPolicy: IfNotPresent` in the manifests).

## Local development

```bash
make install     # .venv with Python 3.11 (override: make install PYTHON=/path/to/python3.11)
make check       # black, flake8, mypy strict, pytest with coverage
make seed        # SYNTHETIC model into ./models, for smoke tests only
make run         # gunicorn on :5000
make help        # all targets
```

## Terminal client

`scripts/btc_cli.py` reads the public endpoints and prints tables. It uses only the standard
library and accepts only http(s) URLs. Exit codes: 0 success, 1 API error or not ready, 2 API
unreachable or unusable answer, so it also works in shell scripts. Colors turn off for pipes and
when `NO_COLOR` is set.

```bash
python -m scripts.btc_cli --url http://btc-forecast.local status
python -m scripts.btc_cli predict --days 3
python -m scripts.btc_cli metrics
python -m scripts.btc_cli watch --interval 2     # Ctrl+C to stop; flags model version changes
```

`watch` is the easiest way to see a retrain land: run it, start a training job, and the line
marked `model version changed` appears within `MODEL_POLL_SECONDS`.

## Docker Compose

```bash
cp .env.example .env                        # then change every value
make build                                  # one time, and again after code changes
docker compose run --rm seed                # first run only: SYNTHETIC model so /ready is 200
docker compose up -d --build                # API on http://127.0.0.1:5000
scripts/check_api.sh                        # black-box checks against the running API
docker compose --profile airflow up -d      # adds Postgres and Airflow on http://127.0.0.1:8080
docker compose exec airflow airflow dags trigger btc_etl_pipeline
make smoke                                  # container smoke test (uid, cold start, size)
```

Ports are bound to 127.0.0.1 only. Airflow replaces the synthetic model with a real one after its
first successful run.

## Training pipeline without Airflow

```bash
# offline, synthetic prices (what CI does)
python -m scripts.fake_binance --port 8765 &
export BINANCE_BASE_URLS=http://127.0.0.1:8765 BTC_ALLOW_UNVERIFIED_DATA=1
python -m src.etl_fetch && python -m src.features && python -m src.train_forecast

# real data, no API key
unset BINANCE_BASE_URLS BTC_ALLOW_UNVERIFIED_DATA
python -m src.etl_fetch && python -m src.features && python -m src.train_forecast
cat data/reports/last_train.json            # promoted or rejected, with the metrics
```

Kubeflow spec: `pip install -r requirements/kfp.txt && python kubeflow/btc_kfp_pipeline.py`
recompiles `kubeflow/btc_kfp_pipeline.yaml`. CI checks the compiled spec for drift and permits a change to the compiler version stamp alone. Ingest fetches on every run so the latest closed candle can enter the pipeline.

## Kubernetes

Prerequisites: Docker, `kubectl`, `minikube`. The image on GHCR is public, so no pull secret is needed.

```bash
make k8s-up          # cluster, ingress and metrics-server addons, manifests, first training job
echo "$(minikube ip) btc-forecast.local" | sudo tee -a /etc/hosts
curl -X POST http://btc-forecast.local/predict
kubectl -n btc-forecast get pods,svc,hpa,ingress,pvc
make k8s-down        # delete the namespace
```

| Object | Behavior |
|--------|----------|
| Deployment `btc-forecast` | 3 replicas, rolling update with zero unavailable, liveness `/health`, readiness `/ready`, requests 100m / 128Mi, limits 500m / 512Mi |
| HPA | 2 to 8 replicas at 60% CPU of the request, fast scale-up, 120 s scale-down stabilization |
| PodDisruptionBudget | at most 1 pod unavailable during node drains |
| Services | ClusterIP (used by the ingress) and NodePort 30080 |
| Ingress | NGINX, host `btc-forecast.local` |
| CronJob `btc-train` | daily 00:15 UTC, no overlap, writes models and raw data to the PVC |
| Secret | `RELOAD_TOKEN` is empty in git. `scripts/k8s_up.sh` generates a random value and keeps it across runs. |

A fresh cluster serves nothing until the first training job finishes. Pods stay unready and are
never restarted for it. To retrain now: `kubectl -n btc-forecast create job --from=cronjob/btc-train retrain-1`.
Pods pick up the new version within `MODEL_POLL_SECONDS`, with no restart.

### Load test and autoscaling

```bash
make install-loadtest
kubectl -n btc-forecast get hpa -w          # terminal 1
make loadtest                               # terminal 2: 200 users, 3 minutes
```

Locust and the cluster share one machine, so treat latency and throughput as local numbers. The HPA
replica count is the meaningful result. Reference run on a laptop: 2 to 8 replicas in about two
minutes, 213,752 requests, 0 failures, p95 100 ms.

### Self-healing check

```bash
for i in $(seq 60); do printf '%s %s\n' "$(date +%T)" "$(curl -s -o /dev/null -w '%{http_code}' -X POST http://btc-forecast.local/predict)"; sleep 0.5; done > /tmp/heal.txt &
sleep 5
kubectl -n btc-forecast delete $(kubectl -n btc-forecast get pods -l app.kubernetes.io/name=btc-forecast -o name | head -1)
wait; awk '{print $2}' /tmp/heal.txt | sort | uniq -c
```

The Deployment recreates the pod immediately. A `preStop` sleep of 5 seconds keeps the old pod
serving while the ingress drops it from its endpoints, so the count should be a single line of
`60 200`. If you see 502 or 503 here, the drain window is too short for your cluster: raise the
sleep and keep `terminationGracePeriodSeconds` above sleep plus gunicorn's `graceful_timeout`.

## CI

`.github/workflows/ci_cd.yml` runs on every pull request and push to `main`:

| Job | Checks |
|-----|--------|
| Lint, types, tests | black, flake8, mypy strict, pytest with coverage, shellcheck, compose config, dependency audit |
| Kubeflow spec | recompiles the pipeline and fails on drift |
| Airflow DAG end to end | real `airflow dags test` with a fake Binance server and a live API |
| Kubernetes end to end | kind cluster: unready without a model, in-cluster training, predict through the ingress, pod deletion, HPA metrics |
| Build, smoke test, publish | container smoke test, Grype scan, push the scanned image to GHCR on `main` only |

Grype blocks publication for fixable High or Critical findings in the runtime image. The job also fails if the scanner or its database is unavailable. The API and Airflow Dockerfiles pin their upstream image digests. CI actions use commit SHAs. Build-time Python package installers are removed from the API runtime.

## Troubleshooting

| Symptom | Cause and fix |
|---------|---------------|
| `/ready` is 503 after `docker compose up` | No model yet. Run `docker compose run --rm seed`, or trigger the DAG. |
| `PermissionError` on the model volume | Seed before the first `up`; the `init-volumes` service must complete before Airflow starts. |
| `ModuleNotFoundError: src` in Docker | The build context is not the repository root. |
| Compose says a variable is missing | Copy `.env.example` to `.env`. Interpolation is file-wide. |
| `make k8s-up` stops at the ingress addon | Slow image pull. Check `kubectl -n ingress-nginx get pods` and re-run; it is idempotent. |
| Pods stay `0/1` | Expected until the first training job completes. Check `kubectl -n btc-forecast logs job/<name>`. |
| HPA shows `<unknown>` | metrics-server still warming up (1 to 2 minutes). Check `kubectl top pods -n btc-forecast`. |
| `ImagePullBackOff` | The GHCR package must be public. |
| Training reports `rejected` | The candidate was worse than the naive baseline by more than 5%. The old model keeps serving. See `last_train.json`. |
| Binance returns HTTP 451 | Region block. The fallback host is tried automatically; if both fail the task fails and Airflow retries. |
| A gap over 3 days stops preprocessing | By design. The pipeline refuses to invent more than 3 days of prices. |
| DAG missing in the Airflow UI | The dag-processor needs about 30 seconds. See `docker compose logs airflow`. |


### Training data provenance

Raw and feature CSVs carry a `data_source` column. Only the two built-in Binance HTTPS endpoints earn `binance:BTCUSDT`. A custom endpoint, missing column or mixed history produces `unverified`. The trainer exits 2 before promotion unless an offline run explicitly sets `BTC_ALLOW_UNVERIFIED_DATA=1`. That opt-in keeps the unverified label in the report and API metrics. Keep test data and models on separate paths or volumes from production.

On the first fetch using only the official endpoints, an old or mixed raw cache gets a full backfill. A failed or truncated backfill keeps the old file. Run fetch, features and train in order to upgrade. Already published model versions keep their original metadata. Source labels assume trusted write access to the CSVs and model volume.
