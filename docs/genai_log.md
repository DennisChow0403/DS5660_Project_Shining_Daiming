# Gen-AI usage log

The course asks each of us to explain in our report and video which Gen-AI tools we used and what for.
Add an entry whenever a tool does meaningful work, and note what we checked or changed ourselves.

| Date | Who | Tool | What it did | What we verified / decided |
|---|---|---|---|---|
| 2026-09-29 | Daiming | Claude (Claude Code) | Brainstormed model, UI and metric options for the proposal idea | Chose CTC models A/B, the practice-mode scoring idea and the metrics |
| 2026-10-01 | Daiming | Claude (Claude Code) | Inspected FSboard v13 and found the interleaved x/y/z landmark corruption; wrote `scripts/inspect_fsboard.py` | Cross-checked with the Kaggle discussion and the OpenFS paper |
| 2026-10-01 | Daiming | Claude (Claude Code) | Found the OpenFS re-extraction, downloaded it, wrote `scripts/check_openfs.py` and ran the checks | Reviewed the results (agreement with Google's landmarks 0–6, split integrity) |
| 2026-10-01 | Daiming | Claude (Claude Code) | Wrote the preprocessing (`fingercoach/data/`), tests, and the data analyses behind the fps, hand-selection, mirroring and track-merging decisions | Asked for and reviewed the hand-label and mirroring analysis; approved the shape-based mirroring |
| 2026-10-01 | Daiming | Claude (Claude Code) | Uploaded the processed data as a private Kaggle dataset; set up git, `.gitignore` and the README | Chose Kaggle for sharing; kept the token out of the repository |
| 2026-10-05 | Daiming | Claude (Claude Code) | Checked the plan against the Final Project Instruction; updated milestones | Confirmed the deadlines and the compute constraint |
| 2026-10-05 | Daiming | Claude (Claude Code) | Wrote the training harness (dataset, conv baseline, CTC training loop, metrics), the Kaggle runner and the BlueHive SLURM setup; ran the overfit check and the T4 timing run | Reviewed the results and checked for phrase leakage between splits |
| 2026-10-17 | Team (review pending) | OpenAI Codex | Implemented four augmentation modes, train CLI/config integration, CTC length and batch-budget guards, tests, and experiment instructions | Automated correctness and synthetic training checks; team must inspect real landmarks and evaluate validation CER before claiming gains |
| 2026-11-11 | Daiming (review pending) | Claude (Claude Code) | Reviewed project status against the course requirements and our milestones; wrote the scoring module (`fingercoach/scoring/`: CTC letter likelihood tests, Viterbi forced alignment, logistic calibration, synthetic wrong attempts, evaluation script) with tests checked against brute-force CTC path enumeration; ran the validation evaluation | Still to review: the design choices (spillover suppression, spaces not tested, `flag_below` tuned on synthetic mistakes) and the numbers in the README before using them in the report |
| 2026-11-11 | Daiming (review pending) | Claude (Claude Code) | Built the local demo prototype: FastAPI server (`server/app.py`, API in `server/README.md`) and browser front end (`web/`, MediaPipe HandLandmarker JS) with webcam practice and recorded validation samples; endpoint tests; checked in headless Chrome with a fake camera | Verified the server reproduces the offline scorer on a real validation clip (and its mirrored left-hand version). Still to do: try it with a real webcam and real fingerspelling |
