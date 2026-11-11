# YodaWatch

YodaWatch analyses a recorded dog clip for chewing and suspected vomiting. It saves the model's observations, checks timestamps and builds a local event timeline. Its alert decisions are currently a simple rule baseline. There is no live camera, notification sender or second-review agent yet.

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

## Offline example and tests

```sh
python3 yodawatch.py --clip-id demo --observations examples/synthetic_observation.json
python3 -m unittest -v
```

The demo uses handwritten observations, not a model prediction or an evaluation result. The tests use simulated API responses and do not spend quota.

Keep raw recordings, private observations, run outputs and API keys out of Git. Only share material for which the team has appropriate permission.

Google API reference: [video input](https://ai.google.dev/gemini-api/docs/video-understanding) and [structured output](https://ai.google.dev/gemini-api/docs/structured-output).
