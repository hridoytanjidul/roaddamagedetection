# Running Phase 2 (YOLO training) on Kaggle — step by step

Kaggle gives free GPU time each week. Your remaining hours are shown in the notebook's right-hand panel. Kaggle changes its interface from time to time, so a button may be named slightly differently from what is written here.

## What you need

| Item | Where it comes from |
|---|---|
| Kaggle account, **phone-verified** (required for GPU and Internet) | kaggle.com → profile picture → **Settings** → **Phone verification** |
| `dist/rdd_kaggle_bundle.zip` (about 1 MB: project code and the Phase 1 split) | `python scripts/make_kaggle_bundle.py` on your Mac |
| `notebooks/02_train_yolo_kaggle.ipynb` | Already in the project |
| The RDD2022 images | Attach the private dataset **`rdd2022-yolo-subset`** (the prepared YOLO dataset, uploaded once from the Mac). If it isn't attached, the notebook downloads from figshare instead. On 2026-11-22 figshare started answering Kaggle with HTTP 403 after a few downloads, so the attached dataset is the reliable route. |

**Dataset links (for reference and your thesis):**
* figshare page: https://figshare.com/articles/dataset/RDD2022_-_The_multi-national_Road_Damage_Dataset_released_through_CRDDC_2022/21431547 (DOI 10.6084/m9.figshare.21431547)
* Direct file (13.26 GB, all countries): https://ndownloader.figshare.com/files/38030910
* Authors' repository: https://github.com/sekilab/RoadDamageDetector

## Step 1: Rebuild the bundle (on your Mac)

```bash
cd ~/hridoy1
source .venv/bin/activate
python scripts/make_kaggle_bundle.py
```

Re-run this whenever code in `src/` changes, then upload a **new version** of the Kaggle dataset.

## Step 2: Upload the bundle as a private Kaggle dataset

1. On kaggle.com click **+ Create** → **New Dataset**.
2. Drag in `dist/rdd_kaggle_bundle.zip`.
3. Title: `rdd-project-bundle`. Leave visibility as **Private**.
4. Click **Create**. Kaggle unpacks the zip automatically.

## Step 3: Create the notebook

1. **+ Create** → **New Notebook**.
2. **File** → **Import Notebook** → upload `notebooks/02_train_yolo_kaggle.ipynb`.
3. In the right-hand panel:
   * **Add Input** → **Your Work / Datasets** → `rdd-project-bundle` → **Add**
   * **Session options** → **Accelerator** → **GPU T4 x2**
   * **Session options** → **Internet** → **On**

## Step 4: Run A, the speed test (interactive, about 20 minutes)

1. Leave the settings cell as it is (`SPEED_TEST = True`, `MODEL = "yolo26s.pt"`).
2. Click **Run All**.
3. Watch the cells. Each step prints what it's doing, and `verify` must print `Dataset verified`.
4. The last result cell prints something like:

   ```
   One epoch (training + validation) took X min on 0,1.
   About N epochs fit in 10.5 h.
   NEXT: in SETTINGS set  SPEED_TEST = False  and  EPOCHS = M
   ```

   Write down **M**.

## Step 5: Run B, full training (in the background, up to about 11 hours)

1. In the settings cell set `SPEED_TEST = False` and `EPOCHS = M`.
2. Top right: **Save Version** → **Save & Run All (Commit)** → **Save**.
3. You can close the browser. Progress is under **View versions** → the running version → **Logs**.
4. When it finishes, open the version's **Output** tab and download `yolo26s_640_e<M>.zip`. It contains:
   * `weights/best.pt`
   * `results.csv`
   * `results.png`
   * the confusion matrix
   * `run_summary.json`

## Step 6: Train the baseline

Repeat Step 5 with `MODEL = "yolo11s.pt"` and **the same `EPOCHS`**. Using the same epochs keeps the comparison fair. If your weekly GPU hours run out, do this run next week.

## Step 7: Bring the results home

On your Mac, unzip each download into `models/`:

```
models/yolo26s_640/weights/best.pt
models/yolo11s_640/weights/best.pt
```

Then send me the two `run_summary.json` files, or paste their contents. Phase 3 evaluates both models on the untouched **test** split.

## Alternative: do everything from the terminal (Kaggle CLI)

Use this instead of Steps 2–7. It's how the Phase 2 runs were actually launched, on 2026-11-22, under the Kaggle account `asrafi10`.

```bash
source .venv/bin/activate
kaggle auth login                          # once: approve in the browser
python scripts/make_kaggle_bundle.py

# upload the bundle (dist/kaggle_dataset/ holds the zip + dataset-metadata.json)
kaggle datasets create -p dist/kaggle_dataset          # first time (private by default)
kaggle datasets version -p dist/kaggle_dataset -m "update"   # later updates

# each dist/kaggle_kernels/rdd-<model>-training/ folder holds the notebook
# (SETTINGS edited) + kernel-metadata.json
kaggle kernels push -p dist/kaggle_kernels/rdd-yolo26s-training --accelerator NvidiaTeslaT4 -t 39600
kaggle kernels status asrafi10/rdd-yolo26s-training
kaggle kernels output asrafi10/rdd-yolo26s-training -p results/kaggle/yolo26s
```

`kernels push` saves a new version **and runs it**, the same as "Save & Run All". `kernels output` downloads everything from `/kaggle/working` plus the full log.

## Troubleshooting

| Message | Fix |
|---|---|
| `Project bundle not found` | Right panel → **Add Input** → add `rdd-project-bundle` |
| `WARNING: no GPU` | Session options → Accelerator → **GPU T4 x2** (needs phone verification) |
| Download fails / `ConnectionError` | Session options → **Internet: On**; run the cell again (it resumes) |
| `DATASET MISMATCH` | The bundle is outdated; rebuild it (Step 1) and upload a new dataset version |
| `CUDA out of memory` | Set `BATCH = 16` |
| Run B stopped at 12 h | Shouldn't happen with the speed-test value. If it does, add `--resume <path to last.pt>` (see `python -m src.training.train_yolo -h`). |
| Version failed, no outputs | Open **Logs**; the last lines show the error. Send them to me. |

## What *not* to do

* Don't evaluate on the **test** split during Phase 2. Use only `val` to compare settings. Test is used once, in Phase 3.
* Don't change `IMGSZ`, `BATCH` or `EPOCHS` between the YOLO26 and YOLO11 runs, or the comparison is no longer fair.
