---
title: FingerCoach
emoji: 🤟
colorFrom: green
colorTo: blue
sdk: docker
app_port: 7860
pinned: false
short_description: Letter-by-letter feedback for ASL fingerspelling practice
---

# FingerCoach

Pick a word, fingerspell it to your webcam, and get a score plus the letters that were unclear.

- **Privacy.** MediaPipe HandLandmarker runs in your browser. Only 21 hand points per frame are sent to the server, never video.
- **Scope.** A practice aid for ASL learners, not a translator. Fingerspelling is one small part of ASL.
- **Model.** A compact CTC recognizer (about 3M parameters) trained on FSboard hand landmarks re-extracted by OpenFS. Scores are likelihood tests on its output, calibrated on held-out signers.
- **Camera.** Open the app at its own address (`https://<owner>-<space>.hf.space`) if the embedded page cannot reach the camera.

DS 5660 final project (Shining & Daiming). Code: see the course repository.

Data: FSboard (Georg et al., 2024; CC BY 4.0) and OpenFS (Cha et al., CVPR 2026; non-commercial research use).
