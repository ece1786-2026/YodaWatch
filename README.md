# YodaWatch

First offline component of a dog behaviour monitoring prototype. It reads a model observation JSON file, checks timestamps and saves a per-clip timeline. Each event retains the evidence and uncertainty reported by the model. An optional local video path ties the timestamps to a recording.

Run from this directory with Python 3:

```sh
python3 yodawatch.py --clip-id demo --observations examples/synthetic_observation.json
python3 -m unittest -v
```

The demo writes `outputs/demo.json`. It uses a handwritten fixture, **not a model prediction or an evaluation result**. For your own runs, put the video and exported Gemini observations in `local_data/`, use a unique clip ID, and pass `--video local_data/your_clip.mp4`. Use a separate output directory for each changed prompt or model version.

The deterministic baseline marks a toy-chewing event for recording, a clear household-chewing or suspected-vomiting event as a candidate for an alert, and uncertain cases for review. These are candidate actions only. This component does not call a model, conduct a second review or send notifications. Next integration points: a video perception adapter and an LLM monitoring agent that can read the timeline and request one review.

Keep raw recordings, private observations, run outputs and API keys out of Git. Only share material for which the team has appropriate permission.
