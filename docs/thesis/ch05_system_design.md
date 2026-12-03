# System design

## Requirements

### Functional requirements

Table: Functional requirements. {#tbl:fr}

| ID | The system shall… |
|---|---|
| FR1 | detect and classify the four damage types in uploaded photos, showing boxes, class names, confidences and counts |
| FR2 | process uploaded videos in the background and produce a marked video and per-frame and per-instance tables |
| FR3 | count each damage instance in a video or live session once, using tracking |
| FR4 | run detection on a live camera in the browser and show boxes and counts as they appear |
| FR5 | attach a location only from photo EXIF GPS, the browser's GPS, a GPS track matched to a video, or user input; otherwise store none |
| FR6 | store every capture and detection in a database |
| FR7 | show located detections on an interactive map, colour-coded by class, with filters (class, confidence, source, date), an optional heatmap and optional merging of repeat sightings |
| FR8 | export the filtered detections as CSV and as a PDF report |
| FR9 | show a dashboard with totals, damage by type and recent activity |
| FR10 | allow a capture and its detections to be deleted |

### Non-functional requirements

* **Performance:** real-time live detection on an Apple M1 laptop, about 15 frames per second or more. Video processing must not block the user interface.
* **Honesty:** the interface states which model is in use and warns when it is a development model. It states where each location came from, and never shows a position that was not measured.
* **Usability:** plain-language pages and messages. Errors say what went wrong and how to fix it.
* **Privacy:** all data stays on the inspection computer by default. Only map tiles are fetched from the internet.
* **Reproducibility:** every component is a script in the repository. Pinned package versions are listed in `requirements-lock.txt`.

## Architecture

The system has two parts (@fig:architecture).

1. **Offline: data preparation and training.** Data preparation runs once on the laptop. Training runs on a Kaggle GPU machine and produces a weights file (`best.pt`).
2. **The inspection application,** which runs on the laptop. A web browser shows the pages. A FastAPI backend [@ramirez_fastapi] handles uploads and API calls. A detection engine runs the YOLO model and the tracker. Location services read EXIF data, match GPS tracks and compute distances. Results go to an SQLite database and to media files on disk.

![System architecture.](figures/fig_architecture.png){#fig:architecture}

**Why a web application.** Building the application on the web means:

* the same pages work on the laptop and, over HTTPS, on a phone;
* the phone's own camera and GPS can be used through standard browser interfaces;
* nothing has to be installed on the phone.

**Concurrency.** The detection engine keeps three separate model instances: photos, live camera and video worker. Each has its own tracking state. A single lock serialises access to the GPU, because PyTorch on Apple's MPS backend is not designed for parallel inference from several threads. Videos are processed one frame at a time under that lock, so a live session can continue, more slowly, while a video is processed in the background.

## Use cases

The main actor is the **road inspector**, who:

* checks photos and videos;
* runs the live camera;
* views the map;
* exports reports.

Two other actors are involved (@fig:usecase).

* **The GPS source** (the phone's GPS or a separate GPS logger) supplies positions.
* **The developer or researcher** prepares data, trains and evaluates models.

![Use case diagram.](figures/fig_use_case.png){#fig:usecase}

## Behaviour

### Photo check

@fig:seqphoto shows how a photo is checked.

1. **Upload and check.** The browser uploads one or more photos with the chosen minimum confidence. The backend checks the file type and saves the upload.
2. **Detect.** It runs detection, draws the boxes and reads the EXIF GPS position and time.
3. **Store and show.** It stores the capture and its detections, and returns the marked photo with a table and the location source.

![Sequence diagram: checking a photo.](figures/fig_seq_photo.png){#fig:seqphoto}

### Live camera session

In a live session (@fig:seqlive), the browser:

* captures frames from the camera;
* scales each one to at most 960 pixels;
* sends it as a JPEG together with the latest GPS fix.

Only one frame is in flight at a time, so a slow computer lowers the frame rate instead of building a queue. The server tracks the frame. When a track reaches three frames, the instance is stored once, with the GPS position at that moment. When the session stops, each instance's class is finalised by majority vote over the whole session.

![Sequence diagram: live camera session.](figures/fig_seq_live.png){#fig:seqlive}

### Video with a GPS track

A video is queued and processed by a background worker. The page shows its progress and reloads when it is finished. If a GPS track was supplied, with the upload or later on the video's page, each counted instance is located as described in Chapter 4 (@fig:videogps). Changing the start time or clock offset re-runs only the location matching, not the detection.

![Locating video detections with a GPS track.](figures/fig_video_gps.png){#fig:videogps}

## Database design

Two tables are sufficient (@fig:erd).

* **`captures`:** one row per uploaded photo, uploaded video or live session.
* **`detections`:** one row per damage instance in a capture. A photo has one row per box. A video or live session has one row per *tracked* instance, so a pothole seen in 40 frames is stored once.

The tables have a one-to-many relationship. Deleting a capture deletes its detections (`ON DELETE CASCADE`).

![Entity–relationship diagram.](figures/fig_erd.png){#fig:erd}

**Rules enforced by the database.** CHECK constraints ensure that:

* `kind`, `status`, `class_code` and `gps_source` take only the allowed values;
* `confidence` lies between 0 and 1;
* latitude and longitude are either both present or both empty, and within their valid ranges.

These rules hold even if a program error tries to store invalid data.

**Schema versioning.** The schema version is kept in SQLite's `user_version` field. When the location source "gpx" was added, an older database file had to be upgraded. SQLite cannot change a CHECK constraint in place, so the upgrade rebuilds both tables following SQLite's documented procedure:

1. create the new table;
2. copy the rows;
3. drop the old table and rename the new one;
4. re-create the indexes;
5. check the foreign keys.

A backup copy of the file is made first.

The full SQL schema and a column dictionary are generated from the code into `docs/database/`.

## Application interface

### Pages

Table: Pages of the web application. {#tbl:pages}

| Page | Purpose |
|---|---|
| Dashboard | totals, damage by type (bar chart), recently checked items |
| Check photos | upload photos, set the confidence, optionally type a location; see marked photos and tables |
| Check a video | upload a video (with an optional GPS track); see progress, the marked video, per-instance table and downloads |
| Live camera | browser camera with live boxes, counts per type, a log of saved instances and GPS status |
| Damage map | Leaflet map [@agafonkin_leaflet] with OpenStreetMap tiles [@osm]; dots or heatmap, filters, merging of repeat sightings |
| Reports | filterable table of all detections; CSV and PDF download |

### API endpoints

The pages call a small JSON API:

* `/api/live/start`, `/api/live/frame` and `/api/live/stop` for the live camera;
* `/api/captures/{id}` for video progress;
* `/api/detections.geojson` for the map;
* `/api/stats` and `/api/health`.

### Visual design

**Colour.** In the interface, colour is reserved for the four damage classes. The same four colours are used in the marked images, the map, the charts and the reports. Everything else is neutral grey, so colour on screen always means a damage class.

**Honest status.** Every page shows a notice when the development model is loaded. Each location is labelled with its source: photo GPS, device GPS, GPS track or typed in.

## Privacy and security

* **Local by default.** The server listens only on the laptop itself (127.0.0.1) unless it is started with a network address. Browsers allow the camera and GPS only on secure pages, so using a phone requires HTTPS with a local certificate.
* **File handling.** Uploaded file names are sanitised and stored under generated names. Files are served only from the media folder. Delete operations remove only files inside that folder.
* **No inferred locations.** Locations are never inferred from images. Detections without GPS remain unlocated.
* **External service.** The only external request made by the application is for OpenStreetMap tiles. The map library and fonts are bundled.
