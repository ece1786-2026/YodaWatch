# YodaWatch

YodaWatch analyses a recorded dog clip for chewing and suspected vomiting. It saves the model's observations, checks timestamps and builds a local event timeline. It records proposed alert decisions locally. Use the fixed rules alone or compare them with a monitoring agent that can request a closer look.

## Run a video

Use Python 3.7 or newer from this directory. No packages need to be installed. Put a permitted clip in `local_data/` or supply its full path. Each live run sends that video to Google and uses your Gemini API quota.

```sh
python3 yodawatch.py --video "local_data/dog01.mp4" --out-dir outputs/v1
```

If `GEMINI_API_KEY` is not set, the terminal asks for it without showing what you type. Get a key from [AI Studio](https://aistudio.google.com/apikey). The default model is `gemini-3.8-flash`; use `--model MODEL_ID` if your project has access to a different compatible model. MP4, MOV, M4V and WebM are supported. The program uploads one file, waits for processing and requests deletion of the remote copy after analysis.

For the command above, open:

- `outputs/v1/dog01.json` for the timeline, proposed actions, model ID and exact prompt.
- `outputs/v1/observations/dog01.json` for the model observations before our rules.

The clip ID defaults to the filename stem. Pass `--clip-id dog01` if you want a different ID. The model receives the video and prompt, not the original filename or any human label.

Temporary HTTP 500, 502, 503 and 504 errors get up to two retries, after 2 and 4 seconds. The terminal shows which step failed. Video byte uploads stop on failure because the server may already have received part of the file. You can rerun after the service recovers.

Upload and model requests allow 300 seconds per attempt. Other requests allow 60 seconds. Timeouts on setup, processing checks and model requests also get up to two retries. Progress messages distinguish upload setup, video transfer, processing and model analysis. A timeout can occur after the service has accepted a request, so a retried model request may consume additional quota.

## Try the monitoring agent

```sh
python3 yodawatch.py --video "local_data/dog01.mp4" --agent --out-dir outputs/agent-v1
```

Open `outputs/agent-v1/dog01.json`. Each event has a fixed-rule `baseline_action` and an `agent_decision` with a reason. Both start from the same observations. The agent can request one visual review per clip. The review reuses the uploaded file and examines up to 12 seconds around the event at 3 frames per second. The result updates that event in place. Look at `agent_run.review` for the time window and finding.

An unresolved or failed review stays uncertain. If the first pass finds no events, the agent skips the clip, so it cannot recover a completely missed event. An alert candidate is saved in the timeline for evaluation. Phone notifications are outside this prototype.

## Compare prompts or rules

Copy `prompts/dog_v1.txt` to `prompts/dog_v2.txt`, edit it and use the same **development** clip. Each live run calls Gemini. Use a new output directory to keep both results:

```sh
python3 yodawatch.py --video "local_data/dog01.mp4" --prompt prompts/dog_v2.txt --out-dir outputs/v2
```

If only the alert rules changed, replay the old observations offline. Passing `--observations` never uploads a video or calls Gemini:

```sh
python3 yodawatch.py --clip-id dog01 --observations outputs/v1/observations/dog01.json --out-dir outputs/rules-v2
```

Compare each version with your own labels; keep the final test clips separate. A clear toy or food chewing event is recorded, a household chewing or suspected vomiting event is a candidate for an alert, and an uncertain event goes to review.

## Evaluation and Error Analysis

Run these commands from the repository root after generating model predictions
and preparing manual annotations.

```powershell
py evaluation.py --predictions ./outputs/agent-v1 --labels ./labels --output agent_metrics.json
py error_analysis.py --predictions ./outputs/agent-v1 --labels ./labels --output agent_errors.json
```
Put your manual labels in the `labels` folder. Each label needs the same
`clip_id` as its prediction in `outputs/agent-v1`. Use `"events": []` if
you didn't see any chewing or suspected vomiting in the clip.

Both scripts run offline. Events match if the behaviour is the same and
the temporal IoU is at least 0.5. `agent_metrics.json` gives the scores, and
`agent_errors.json` shows which events were missed or incorrectly detected.

## Offline example and tests

```sh
python3 yodawatch.py --clip-id demo --observations examples/synthetic_observation.json
python3 -m unittest -v
```

The demo uses handwritten observations, not a model prediction or an evaluation result. The tests use simulated API responses and do not spend quota.

Keep raw recordings, private observations, run outputs and API keys out of Git. Only share material for which the team has appropriate permission.

Google API reference: [video input](https://ai.google.dev/gemini-api/docs/video-understanding) and [structured output](https://ai.google.dev/gemini-api/docs/structured-output).



