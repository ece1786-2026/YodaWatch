# YodaWatch

YodaWatch monitors dog videos for household chewing, furniture scratching and suspected vomiting. Owners can view alerts, replay event clips and combine related clips into an evidence video.

## Setup

Use Python 3.12 with Streamlit installed. Set `GEMINI_API_KEY` locally using a key from [Google AI Studio](https://aistudio.google.com/apikey). FFmpeg is needed to build evidence videos.

If the project environment is already set up:

```sh
source .venv/bin/activate
```

## Start the web app

Run from the project folder:

```sh
python -m streamlit run UI.py
```

## Use the app

- Upload an MP4, MOV, M4V or WebM recording, up to 500MB.
- Click **Start monitor** to play the recording and see event updates.
- Click **Review clip** to replay an event, or **Mark as reviewed** after checking it.
- Use **Build evidence reel** to combine incident clips and download the video.
- Use **Pet Detective** to find and combine events by category.
- Choose **Use saved analysis** to open an existing timeline JSON with its recording.

## Terminal analysis

```sh
python yodawatch.py --video "local_data/dog01.mp4" --splitvideo --agent --out-dir outputs/run01
```

Use a new output folder for each run.

## Evaluation

```sh
python evaluation.py --predictions outputs/run01 --labels labels --output metrics.json
python error_analysis.py --predictions outputs/run01 --labels labels --output errors.json
```
