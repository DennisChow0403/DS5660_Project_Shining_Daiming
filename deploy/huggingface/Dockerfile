# FingerCoach on a Hugging Face Docker Space (free CPU). Built from the folder that
# scripts/deploy_space.py assembles: the code, web/ and model/ (checkpoint + calibration).
FROM python:3.11-slim

RUN useradd -m -u 1000 user
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY --chown=user . .
USER user
ENV OMP_NUM_THREADS=2 PYTHONUNBUFFERED=1
EXPOSE 7860
# Shell form: the live preview is on when deploy_space.py --preview-run shipped model/preview.pt.
CMD python -m server.app --host 0.0.0.0 --port 7860 --checkpoint model/best.pt \
    --calibration model/calibration.json --samples model/samples.npz \
    $( [ -f model/preview.pt ] && echo --preview-checkpoint model/preview.pt )
