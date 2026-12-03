# Viva demo script (about 10 minutes)

This is a step-by-step plan for demonstrating the system to the examiners, with a preparation checklist, backups and the questions examiners are likely to ask.

## The day before

- [ ] **The trained model is installed.** Run `python scripts/install_trained_model.py --model yolo26s`. The yellow "Development model in use" notice must have **disappeared** from the app.
- [ ] **The app starts.** Run `source .venv/bin/activate && python -m backend --port 8010` and open http://127.0.0.1:8010.
- [ ] **Demo material in one folder** (for example `~/Desktop/demo/`):
  - 3–4 **test-split photos** in which the model finds damage clearly. Pick them after evaluation: `data/processed/rdd2022_yolo/images/test/`.
  - 2–3 **photos of local roads taken with your phone, with location switched on**, so that they carry real GPS tags. Check that one has a pothole or a clear crack. On an iPhone use *Settings → Camera → Formats → Most Compatible* so the photos are JPEG, not HEIC.
  - A **30–60 s phone video of a road**, together with a **GPX track** recorded at the same time by a GPS-logger app. Upload and process it the day before, so that the finished result can be shown without waiting.
  - A printed photo of a pothole (or one on a second screen) for the live-camera demo.
- [ ] **Internet works**, because the map tiles need it. Open the map once over the area of your photos, so the tiles are cached.
- [ ] **Clean database for the demo** (optional): stop the app and move `data/app/road_damage.db` away. A fresh, empty one is created on start.
- [ ] **A backup screen recording** of the whole demo, in case anything fails on the day.
- [ ] Laptop charged, notifications off, browser zoom at 100 %.

## Running order

| # | Time | Page | What to show | What to say |
|---|---|---|---|---|
| 1 | 0:30 | Dashboard | Totals, damage by type, recent items | "Everything the system has found: photos, videos and live sessions." |
| 2 | 2:00 | Check photos | Upload 3 test photos | Point at boxes, class names, confidence. "Four classes: longitudinal, transverse, alligator cracks and potholes." |
| 3 | 1:00 | Check photos | Upload a geotagged phone photo | The location line says **photo GPS**. "The position comes from the phone's GPS, stored inside the photo. We never guess a location from the picture." |
| 4 | 1:30 | Check a video | Open the video processed the day before | Play the marked video. Show the table: each instance counted once. "Tracking links detections across frames; a pothole seen in 40 frames is counted once." Show the Location section: positions from the GPX track. |
| 5 | 1:30 | Live camera | Start the camera, point at the printed pothole | Boxes appear; the counter goes up once. "Dashed box means not yet confirmed; it counts after 3 frames." Stop and save. |
| 6 | 1:30 | Damage map | Dots, filter a class, switch to heatmap, *Combine within 10 m* | "Colour = damage type. Only detections with a real GPS position can appear here." |
| 7 | 1:00 | Reports | Filter, download the PDF, open it | "Maintenance staff can take this list into the field." |
| 8 | 1:00 | Thesis Chapter 7 | Test results table and one figure | Quote mAP@0.5 and mAP@0.5:0.95 of the final model **from the table**, and the laptop speed. |

## If something goes wrong

| Problem | What to do |
|---|---|
| Map is grey | No internet. Say so, and show the Reports page instead. The data is there; only the background tiles are missing. |
| Camera does not start | Allow camera access (browser site settings), or skip to the processed video. |
| App is slow | Close other apps. For video use "Every 2nd frame". |
| Anything else | Play the backup screen recording. |

## Questions examiners are likely to ask

Answer from the thesis and the measured numbers, not from memory.

* **"Why YOLO26 and not a bigger or older model?"** YOLO26s is the current Ultralytics family and is end-to-end, so it needs no NMS step. The small size runs in real time on a laptop. YOLO11s was trained identically as a baseline, and the choice was made on validation mAP@0.5:0.95 and laptop latency (Chapter 7).
* **"What does mAP@0.5:0.95 mean?"** It is the average precision per class, averaged over the four classes and over IoU thresholds from 0.50 to 0.95. It rewards tight boxes. See `docs/metrics_explained.md`.
* **"Why are cracks harder than potholes?"** Long, thin cracks have unclear start and end points, so even a correct box often overlaps the labelled one poorly at strict IoU thresholds. The labels are also noisy.
* **"How do you know the test score is not inflated?"** Near-duplicate images were grouped with a perceptual hash, and each group stays inside one split. The test score was also measured without test images that have a similar training image (the leakage check in Chapter 7).
* **"Why no rotation augmentation?"** Rotating a longitudinal crack by 90° makes it look like a transverse crack, so the labels would become wrong.
* **"How accurate is the location?"** It is the GPS position of the phone or camera, typically within a few metres outdoors. It is not the exact position of the crack. Without GPS, nothing is stored.
* **"Why not the official RDD2022 test set?"** Its labels are not public. Our own test split is drawn from the labelled data, so our numbers are not directly comparable with challenge results.
* **"Can it run on a phone?"** The web app runs in a phone browser over HTTPS, while detection runs on the laptop. Running the model on the phone itself is future work. E2 measures the effect of 8-bit quantisation, which is a step towards it.
* **"What are the limitations?"** See Chapter 8.2: label noise, one training run per model, synthetic robustness tests, device position not damage position, speed measured on one laptop.
* **"Licences?"** RDD2022 images are CC BY-SA 4.0 (the stricter of the two licences stated). Ultralytics YOLO is AGPL-3.0.
