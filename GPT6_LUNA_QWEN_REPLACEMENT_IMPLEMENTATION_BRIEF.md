# Implementation Brief: Replace Qwen3-VL with OpenAI GPT-6 Luna API

**Repository:** `PromptSmithX/AI-Artwork-Extractor`  
**Goal:** Replace only the existing Qwen3-VL-4B prompt-assistant implementation with the OpenAI API model `gpt-6-luna` so the owner can benchmark it. Remove Qwen model loading and Qwen-only dependencies from Colab. Preserve SAM 3, segmentation, export, frontend workflow, and existing business logic.

> This is a provider swap for the prompt assistant only. Do not migrate segmentation to an API, do not replace SAM 3, and do not implement post-processing/dewarping in this task.

---

## 1. Non-negotiable scope

### Change

- Replace the local `QwenPromptAssistant` implementation with an OpenAI-backed assistant using model ID **`gpt-6-luna`**.
- Send the same product image and Vietnamese designer request to the model.
- Keep the same prompt-assistant output contract (`PromptSuggestion`).
- Keep the same endpoint: `POST /api/v1/assistant/prompt`.
- Configure `OPENAI_API_KEY` as a Colab Secret / environment variable.
- Remove Qwen model download, GPU loading, quantization, and Qwen-only dependency installation from the Colab notebook generator.
- Keep SAM 3 as the only model loaded on the Colab GPU.

### Do not change

- SAM 3 model, checkpoint, inference implementation, or segmentation parameters.
- `POST /api/v1/segment`, its request/response behavior, modes (`text`, `box`, `text_box`), candidate ranking, thresholds, ZIP layout, mask format, crop logic, or pixel-preserving export.
- User confirmation step: never automatically run SAM immediately after the assistant returns a suggestion.
- Prompt editing, alternatives, clarification behavior, and manual prompt/box workflows.
- Web UI flow except for updating user-facing terminology from “Qwen” to a generic “AI prompt assistant” where needed.
- Colab GPU selection, Cloudflare tunnel, bearer-token authentication, or existing upload validation.
- Existing post-processing plan; it is outside this task.

**Core acceptance rule:** If the OpenAI assistant is disabled or unavailable, manual SAM segmentation must continue to work exactly as before.

---

## 2. Existing repository contract (inspected)

Relevant current files:

| File | Current responsibility | Required action |
|---|---|---|
| `server_reference/qwen_prompt_assistant.py` | Qwen model, image preparation, prompt generation, JSON parsing/retry | Replace implementation or introduce `openai_prompt_assistant.py` with the same public interface |
| `server_reference/api.py` | FastAPI endpoint and assistant invocation | Keep endpoint and behavior; only adjust provider-neutral health reporting if needed |
| `server_reference/schemas.py` | `PromptSuggestion`, `Scope`, `ScopePreference`, `HealthResponse` | Preserve `PromptSuggestion` fields and values |
| `server_reference/errors.py` | `PromptAssistantUnavailable`, `PromptAssistantOutputError` | Reuse these exceptions |
| `server_reference/fake_engines.py` | Fake assistant used by local tests | Keep interface and behavior |
| `colab/server_main.py` | Builds SAM engine and Qwen assistant | Replace `build_assistant` internals with OpenAI client setup; do not allocate GPU for assistant |
| `colab/build_notebook.py` | Generates Colab notebook cells | Remove Qwen install/load/smoke cells and add OpenAI Secret/configuration/smoke test |
| `docs/API_CONTRACT.md` | Shared HTTP/module contract | Update Qwen-specific descriptions; keep HTTP contract stable |
| `README.md` | Architecture and setup instructions | Replace Qwen references with GPT-6 Luna API and explain secret setup |
| `tests/assistant/`, `tests/colab/`, `tests/server/` | Assistant, notebook, and API tests | Update/add tests for OpenAI provider without live API calls |

Current assistant interface used by the API:

```python
assistant.available
assistant.loaded
assistant.suggest(image, user_request, scope_preference) -> PromptSuggestion
```

Keep this interface so `api.py` does not need a broad refactor.

Current `PromptSuggestion` contract:

```python
class PromptSuggestion(BaseModel):
    target_description: str = ""
    scope: Scope = Scope.UNKNOWN
    sam_prompt: str = ""
    alternative_prompts: List[str] = Field(default_factory=list, max_length=3)
    location_hint: str = ""
    needs_clarification: bool = False
    clarification_question: str = ""
    reason: str = ""
```

Allowed scopes:

- `entire_patch`
- `inner_artwork`
- `individual_decoration`
- `unknown`

Existing assistant behavior:
- Image + Vietnamese request + optional scope preference are sent together.
- `sam_prompt` and `alternative_prompts` must be short English noun phrases.
- `target_description`, `reason`, and `clarification_question` may be Vietnamese.
- At most 3 alternatives.
- Ambiguous target must set `needs_clarification=true`.
- Assistant does not segment the image and does not generate bounding-box coordinates.
- Existing code retries once for malformed/non-English output. Preserve one retry (or use strict structured output and retain one defensive retry for API/parsing failures that are safely retryable).

---

## 3. OpenAI model and API integration

### Model

Use exactly:

```text
gpt-6-luna
```

Do not use made-up aliases or a ChatGPT product model label. Make model ID configurable through:

```text
OPENAI_MODEL=gpt-6-luna
```

Default to `gpt-6-luna`.

Official references:
- Model: https://developers.openai.com/api/docs/models/gpt-6-luna
- Responses API: https://developers.openai.com/api/docs/guides/text
- Image inputs: https://developers.openai.com/api/docs/guides/images
- Structured Outputs: https://developers.openai.com/api/docs/guides/structured-outputs
- Pricing: https://developers.openai.com/api/docs/pricing

The model supports image input, text output, Structured Outputs, and the Responses API. It is a prompt-understanding model, **not** a segmentation model. SAM 3 remains responsible for pixel masks.

### API choice

Use the official Python SDK and **Responses API**. Do not call OpenAI directly from the browser.

Install only the official `openai` Python package for this feature. Do not install `transformers`, `bitsandbytes`, or Qwen-specific packages solely for the assistant.

### Image handling

Preserve the current image preparation behavior:

- Accept the same PIL image object supplied by the existing endpoint.
- Convert to RGB.
- Resize proportionally so the maximum side is no more than 768 px (same current Qwen default), unless a test demonstrates that this changes existing behavior undesirably.
- Encode the prepared image as a `data:image/jpeg;base64,...` or `data:image/png;base64,...` URL.
- Do not upload the image to public storage.
- Do not log image bytes, base64 data, prompts containing confidential information, API keys, or full model responses.

Prefer JPEG for the resized RGB assistant preview to reduce request payload size, using a high-quality setting (e.g. 90–95). This is only the image sent to the assistant; it must never replace the original image used by SAM 3/export.

### Suggested implementation shape

Create:

```text
server_reference/openai_prompt_assistant.py
```

Class name may be `OpenAIPromptAssistant` (or `OpenAIPromptAssistant` with a compatibility alias if tests/imports require it).

Constructor:

```python
class OpenAIPromptAssistant:
    def __init__(
        self,
        api_key: str | None = None,
        model_id: str = "gpt-6-luna",
        enabled: bool = True,
        max_image_side: int = 768,
        max_output_tokens: int = 500,
        timeout_seconds: float = 30.0,
    ): ...
```

Behavior:
- `available` is true only when enabled and an API key/client is configured.
- `loaded` should mean the lightweight API client is initialized; no model is loaded into Colab VRAM.
- `load()` initializes the OpenAI client and validates configuration without making a paid inference request.
- `unload()` clears the client reference; it must not import Torch or clear CUDA memory.
- `suggest()` sends one image + one text request and returns a validated `PromptSuggestion`.
- Missing key: mark assistant unavailable, log a safe actionable message, and allow manual SAM use.
- API timeout/rate limit/server error: raise `PromptAssistantUnavailable` (mapped by existing API to HTTP 503) or a suitably classified provider exception. Do not turn transient provider outages into an application crash.
- Invalid structured output: raise `PromptAssistantOutputError` (mapped to HTTP 502).
- Do not silently fall back to Qwen; Qwen is being removed for this test.

### Prompt construction

Reuse the intent and constraints from the current `SYSTEM_PROMPT`. The new system instruction should explicitly say:

1. You receive a product image and a designer request, usually Vietnamese.
2. Understand the requested visible object and extraction scope.
3. Convert the intent into one concise English noun phrase for SAM 3.
4. Preserve the distinction between `entire_patch`, `inner_artwork`, and `individual_decoration`.
5. If the user asks for the whole patch, describe the patch including its border; if they ask for inner artwork, describe only that artwork.
6. Keep alternatives to at most three short English noun phrases.
7. Do not invent unseen/occluded details.
8. Do not redraw, recreate, or rewrite artwork, text, lettering, or logos.
9. Do not return segmentation masks, pixel coordinates, bounding boxes, or instructions to run SAM.
10. If ambiguous, set `needs_clarification=true` and ask one short question in Vietnamese.
11. The assistant only suggests a prompt; the designer must approve/edit it before segmentation.

Use the exact JSON field names in `PromptSuggestion`.

### Structured output

Prefer SDK parsing with the existing Pydantic model, for example:

```python
from openai import OpenAI
from server_reference.schemas import PromptSuggestion

client = OpenAI(api_key=api_key, timeout=timeout_seconds)

response = client.responses.parse(
    model=model_id,
    input=[
        {
            "role": "system",
            "content": [{"type": "input_text", "text": SYSTEM_PROMPT}],
        },
        {
            "role": "user",
            "content": [
                {
                    "type": "input_image",
                    "image_url": image_data_url,
                    "detail": "high",
                },
                {
                    "type": "input_text",
                    "text": build_user_message(user_request, scope_preference),
                },
            ],
        },
    ],
    text_format=PromptSuggestion,
    reasoning={"effort": "none"},
    max_output_tokens=max_output_tokens,
)

suggestion = response.output_parsed
if suggestion is None:
    raise PromptAssistantOutputError("OpenAI returned no parsed PromptSuggestion")
```

The coding agent must verify the installed OpenAI SDK version supports `responses.parse`, Pydantic parsing, `input_image`, and `reasoning={"effort":"none"}` for `gpt-6-luna`. If the current SDK signature differs, follow the current official SDK docs rather than guessing. Pin a compatible minimum version in the Colab install step.

If `responses.parse` cannot be used, use `responses.create` with strict JSON Schema Structured Outputs and validate the returned JSON with `PromptSuggestion.model_validate`. Do not rely on free-form JSON-only prompting as the primary validation mechanism.

### Output validation

After parsing, retain/implement defensive checks:

- `scope` must be one of the declared enum values; invalid scope becomes `unknown` only if the structured parser permits it, otherwise return a validation error.
- `sam_prompt` must be non-empty unless `needs_clarification=true`.
- `sam_prompt` must be ASCII English text.
- Every alternative must be a non-empty ASCII English phrase; remove duplicates and cap at 3.
- Preserve Vietnamese in `target_description`, `reason`, and `clarification_question`.
- No bbox coordinates or mask data should be added to the schema.
- A malformed result must not reach the frontend as a successful suggestion.

### Retry policy

Current Qwen implementation retries once for malformed JSON/schema/non-English output. With Structured Outputs:
- First request uses strict structured parsing.
- If validation fails due to model output content, one retry may be made with a short corrective instruction.
- Do not retry authentication failures, insufficient quota, rate-limit responses, network timeouts, or provider 5xx in a tight loop.
- Keep total API attempts bounded (maximum 2 for output correction; no unbounded retry).
- Ensure any retry preserves the same image and designer request.

---

## 4. API key and security

### Colab Secret

Add a Colab Secret named:

```text
OPENAI_API_KEY
```

Enable Notebook access for this secret.

Load it using Colab userdata, with an optional hidden `getpass()` fallback for interactive use:

```python
from google.colab import userdata
openai_api_key = userdata.get("OPENAI_API_KEY")
```

Do not:
- hardcode the key in notebook source;
- print the key;
- return it in `/health`;
- send it to the React browser;
- store it in frontend `localStorage`;
- put it in URL/query parameters;
- log request headers or SDK exception objects if they might contain credentials.

The existing `ARTWORK_API_TOKEN` remains separate. It protects the user's FastAPI server; `OPENAI_API_KEY` authenticates the server to OpenAI.

### Image privacy

The product image is sent from the Colab backend to OpenAI for prompt assistance. This is a change from the previous local Qwen flow. Make this explicit in README/setup documentation so the owner can decide whether to send confidential customer artwork to the API. Do not change the image path for SAM 3: segmentation still runs locally on the Colab GPU using the original image.

---

## 5. Colab notebook changes — remove Qwen completely

Inspect and update `colab/build_notebook.py`, then regenerate the committed notebook:

```text
colab/SAM3_Qwen_Artwork_Extraction_Server_Colab.ipynb
```

Rename the notebook to a provider-neutral name if the repository convention permits, e.g.:

```text
colab/SAM3_OpenAI_Artwork_Extraction_Server_Colab.ipynb
```

If renaming, update README and links. Avoid keeping two divergent generated notebooks.

### Remove

- `ENABLE_QWEN`
- `QWEN_MIN_FREE_VRAM_GB`
- Qwen-specific notebook headings and smoke-test wording
- Conditional installation of `transformers`, `bitsandbytes`, and other packages used only by Qwen
- `server_main.build_assistant()` logic that checks free VRAM and loads a quantized model
- Qwen model download and Hugging Face model-cache usage
- `assistant.vram_report()` and assistant GPU memory reporting
- Any Qwen VRAM/OOM warning text

Important: keep Hugging Face login and `HF_TOKEN` because the existing SAM 3 checkpoint is gated. Do not remove the SAM 3 install, checkpoint access, or its dependencies. Before removing a package, check whether SAM 3 itself or another existing server module still requires it.

### Add

- Install/pin the official `openai` Python SDK.
- Read `OPENAI_API_KEY` from Colab Secrets.
- Create `OpenAIPromptAssistant(api_key=..., model_id=OPENAI_MODEL, enabled=...)`.
- Add config:
  ```python
  ENABLE_PROMPT_ASSISTANT = True
  OPENAI_MODEL = "gpt-6-luna"
  OPENAI_TIMEOUT_SECONDS = 30.0
  ```
- If the key is missing or the assistant cannot initialize, print a safe warning and continue in manual SAM mode.
- Add a prompt-assistant smoke test only when the key is configured. It may make a real paid API call; label the cell clearly and make it opt-in (e.g. `RUN_OPENAI_SMOKE_TEST = False` by default).
- Ensure Run All does not trigger a paid model call by default.

### Runtime resource target

After the change:
- Only SAM 3 loads into CUDA.
- OpenAI prompt assistant uses CPU/network only.
- No assistant VRAM threshold or model quantization.
- The Colab T4 remains available to SAM 3 and any future local image processing.

---

## 6. `server_main.py` and `api.py`

### `colab/server_main.py`

Replace current `build_assistant()` internals:

- Remove Torch import, `torch.cuda.empty_cache()`, `gc.collect()` for assistant VRAM management.
- Import the new OpenAI assistant.
- Read key from explicit argument/environment; do not let the helper fetch Colab userdata itself if notebook setup already owns secret retrieval.
- `build_assistant(api_key, model_id, enabled, timeout_seconds)` returns an assistant implementing the same interface.
- `enabled=False` returns an unavailable assistant cleanly, without creating a paid request.
- Do not change `build_sam_engine`, tunnel helpers, Uvicorn startup, or shutdown logic.

### `server_reference/api.py`

Keep:
- `POST /api/v1/assistant/prompt` path and multipart fields.
- Image validation and EXIF orientation behavior.
- Scope validation.
- Single inference lock behavior (assistant and SAM remain serialized as today).
- HTTP status contract: 503 unavailable, 502 invalid model output, 422 invalid user request.
- `POST /api/v1/segment` unchanged.

The health endpoint currently reports `qwen_loaded`. Since the assistant is now an API client rather than a GPU model, avoid falsely reporting that a Qwen model is loaded.

Compatibility approach:
- Keep `qwen_loaded` in `HealthResponse` temporarily if the current frontend expects it, but always report `false` and mark it deprecated in comments/docs.
- Keep `prompt_assistant_available` as the generic availability indicator.
- Optionally add `prompt_assistant_provider: str | None = "openai"` only if updating frontend TypeScript types and API contract together is straightforward.
- Do not break the current `/health` response contract in this test.

---

## 7. Frontend behavior

Keep the existing interaction exactly:
1. Designer uploads original image.
2. Designer types a Vietnamese request and chooses scope preference.
3. Frontend calls `/api/v1/assistant/prompt`.
4. UI displays `target_description`, `sam_prompt`, alternatives, clarification state, and reason.
5. Designer approves/edits prompt.
6. Only then does frontend call `/api/v1/segment`.
7. SAM 3 produces candidate masks; user reviews and exports as before.

Do not:
- call OpenAI from the browser;
- expose `OPENAI_API_KEY` to Vite;
- auto-run segmentation;
- change manual text/box modes;
- change candidate preview or ZIP parsing.

Search the frontend for “Qwen” labels/help text. Replace only user-facing provider-specific wording with “AI Prompt Assistant” or “GPT-6 Luna”. Keep unrelated UI labels and flow unchanged.

---

## 8. Tests required

All tests must run without a real OpenAI key and without paid API calls. Use dependency injection/mocking.

### Assistant unit tests

Create/update tests for:
- missing API key => assistant unavailable; no SDK call;
- disabled assistant => unavailable; no SDK call;
- valid Pydantic `PromptSuggestion` response => returned unchanged;
- image converted to RGB, resized max side <= 768, encoded to data URL;
- Vietnamese request and scope preference included in input;
- `entire_patch`, `inner_artwork`, `individual_decoration` preserved;
- empty `sam_prompt` rejected unless clarification is requested;
- non-ASCII `sam_prompt` rejected;
- alternatives capped at 3, deduplicated, English-only;
- malformed/empty structured output => `PromptAssistantOutputError`;
- API authentication/quota/timeout/rate-limit errors => safe unavailable error;
- output correction retry bounded to one additional call;
- no API key, image bytes, base64 payload, or raw provider credentials in logs.

Inject a fake OpenAI client or monkeypatch `client.responses.parse`; do not make live network calls in tests.

### API integration tests

Keep existing assistant endpoint tests and verify:
- valid image + Vietnamese request => same `PromptSuggestion` JSON shape;
- assistant unavailable => 503;
- malformed provider output => 502;
- invalid image/request/scope => existing 415/422;
- auth still required;
- `/api/v1/segment` still works with `FakeSam3Engine` and does not call OpenAI;
- manual SAM mode still works when OpenAI key is missing.

### Colab tests

Update tests to verify:
- notebook config has `OPENAI_MODEL = "gpt-6-luna"`;
- notebook reads `OPENAI_API_KEY` from Colab Secret;
- notebook does not contain `ENABLE_QWEN`, `QWEN_MIN_FREE_VRAM_GB`, Qwen checkpoint ID, or bitsandbytes installation for the assistant;
- notebook still performs HF login for gated SAM 3;
- notebook still creates and loads SAM 3;
- notebook does not call OpenAI in Run All unless the explicit smoke-test flag is enabled;
- `build_assistant` does not import Torch or inspect CUDA memory.

### Regression suite

Run the full repository test suite, including:
- `tests/assistant/`
- `tests/server/`
- `tests/colab/`
- frontend tests/build if any shared types or labels are updated.

Do not weaken or delete existing tests merely to make the new implementation pass.

---

## 9. Implementation sequence

1. Read current tests and all assistant imports/references before changing files.
2. Implement `OpenAIPromptAssistant` with the existing public interface.
3. Add unit tests with a mocked OpenAI Responses client.
4. Wire `colab/server_main.py` to the new assistant; remove all GPU/VRAM assistant logic.
5. Update `api.py` health status without breaking response compatibility.
6. Update `colab/build_notebook.py`, regenerate notebook, remove Qwen cells/dependencies, add secret/config cells.
7. Update README and `docs/API_CONTRACT.md`.
8. Search the whole repository for `Qwen`, `qwen`, `ENABLE_QWEN`, `QWEN_MIN_FREE_VRAM_GB`, and old notebook references; remove stale runtime references while retaining migration notes only if useful.
9. Run all tests and report exact results.
10. Deliver a concise change summary, files changed, test results, and manual Colab setup instructions.

---

## 10. Acceptance checklist

- [ ] Model ID is exactly `gpt-6-luna`.
- [ ] API key is read only on the Colab backend from `OPENAI_API_KEY`.
- [ ] No API key is exposed to frontend/browser, logs, health response, or notebook output.
- [ ] Image and Vietnamese request reach GPT-6 Luna through Responses API.
- [ ] Structured output validates into the existing `PromptSuggestion` schema.
- [ ] `sam_prompt` and alternatives remain short English noun phrases.
- [ ] Clarification behavior remains supported.
- [ ] Designer approval remains required before SAM runs.
- [ ] SAM 3 segmentation and export logic remain unchanged.
- [ ] No Qwen checkpoint is downloaded or loaded.
- [ ] No Qwen-only VRAM/quantization code remains in Colab.
- [ ] `HF_TOKEN` remains for gated SAM 3 checkpoint access.
- [ ] Missing/invalid OpenAI key does not prevent manual SAM segmentation.
- [ ] No live paid OpenAI call occurs during default notebook Run All or automated tests.
- [ ] Existing API/frontend workflow remains compatible.
- [ ] Full regression test suite passes.

---

## 11. Manual test plan for owner

1. In Colab, add Secret `OPENAI_API_KEY` and enable Notebook access.
2. Keep `HF_TOKEN` as before for SAM 3 gated checkpoint access.
3. Set:
   ```python
   ENABLE_PROMPT_ASSISTANT = True
   OPENAI_MODEL = "gpt-6-luna"
   RUN_OPENAI_SMOKE_TEST = False
   ```
4. Run notebook. Confirm SAM 3 loads on T4 and assistant initializes without allocating GPU memory.
5. Open Web UI and connect using the existing Cloudflare URL + `ARTWORK_API_TOKEN`.
6. Upload the same 10–20 representative images previously used with Qwen.
7. Test Vietnamese instructions for:
   - entire patch including embroidered border;
   - inner artwork excluding patch border;
   - one individual decoration;
   - ambiguous target that should trigger clarification.
8. Confirm the suggested prompt is short English text and is editable.
9. Approve the prompt and run SAM 3. Compare candidate masks against the Qwen baseline.
10. Test without `OPENAI_API_KEY`: prompt assistant should show unavailable, but manual prompt and box segmentation must continue to work.
11. Record quality, latency, and API token usage. Do not judge only by cost; measure correct extraction scope and SAM mask quality.

---

## 12. Important correction about what this migration does

GPT-6 Luna is used only to interpret the image + designer's Vietnamese request and produce a concise SAM 3 prompt. It does **not** replace SAM 3 and does not create the pixel mask. It also does not alter the original image pixels.

The intended architecture after this change:

```text
Browser
  └── Upload image + Vietnamese request
        ↓
Colab FastAPI
  ├── GPT-6 Luna API (remote; no Colab GPU allocation)
  │     └── PromptSuggestion JSON
  │
  └── Meta SAM 3 (local Colab T4)
        └── Candidate masks + scores + boxes
              ↓
        Existing image_export.py
              ↓
        Existing ZIP / PNG workflow
```

This is deliberately a narrow experiment. Do not add SAM API, Gemini segmentation, matting, dewarping, perspective correction, or other provider changes in the same implementation.
