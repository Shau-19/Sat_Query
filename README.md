# SatQuery — Multi-Agent Satellite VQA Backend

A multi-agent backend for satellite image understanding: visual question answering (VQA) over single images, with a bi-temporal (change-detection) path for image pairs, a fine-tuned vision-grounded LLM, and a post-hoc orchestrator layer that handles tool use (e.g. web search) for queries needing external context.

**Current operating model: one query per image, no follow-ups.** Each request is self-contained — there is no cross-request conversation memory. (This replaces an earlier session-memory design; see [Deprecated / Superseded Ideas](#deprecated--superseded-ideas).)

---

## Setup

**Requires Python 3.11** (the venv this project was built and tested against is `3.11.9` — other 3.11.x patch versions should work, but 3.12+/3.10- are untested and may fail on some dependency versions pinned in `requirements.txt`).

```bash
# create and activate a Python 3.11 virtual environment
py -3.11 -m venv SatQuery          # Windows
python3.11 -m venv SatQuery        # macOS/Linux

SatQuery\Scripts\activate          # Windows
source SatQuery/bin/activate       # macOS/Linux

pip install -r requirements.txt
```

**`torch`/`torchvision` are CUDA builds** (`torch==2.6.0+cu124`, `torchvision==0.21.0+cu124`) — these local-version-specifier wheels are not on PyPI's default index, so a plain `pip install -r requirements.txt` will fail to resolve them (or silently pull the wrong build) unless PyTorch's own package index is included:

```bash
pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cu124
```

If running on CPU-only hardware, install the CPU build of `torch`/`torchvision` separately first (see [pytorch.org](https://pytorch.org/get-started/locally/)), then install the rest of `requirements.txt` with those two lines removed or already satisfied.

**Model weights** live under `backend/models/weights/` (`bbox/`, `bin_mcq/`, `captioning/`, `bitemporal/`) — see that folder for what each engine expects there.

---

## Table of Contents

1. [Core Architecture](#core-architecture)
2. [Full Pipeline Diagram](#full-pipeline-diagram)
3. [Design Rationale](#design-rationale)
4. [Two-LLM Split](#two-llm-split)
5. [Infra / Deployment Architecture](#infra--deployment-architecture)
6. [Request Lifecycle (Sequence Diagram)](#request-lifecycle-sequence-diagram)
7. [API Response Modes](#api-response-modes)
8. [Tool-Calling & Orchestrator Behavior](#tool-calling--orchestrator-behavior)
9. [Edge Cases](#edge-cases)
10. [Open / Future Work](#open--future-work)
11. [Deprecated / Superseded Ideas](#deprecated--superseded-ideas)

---

## Core Architecture

The system is composed of two structurally distinct layers:

- **Deterministic routing layer** — plain hardcoded logic (`if`/`elif`) that inspects *facts* about the input (image count, band count, presence of an image at all). No model calls, no ambiguity, fully testable.
- **Model reasoning layer** — two separate LLMs with two separate jobs:
  - A **fine-tuned LLM + LoRA**, purely vision-conditioned, mapping (vision tokens + text tokens) → a grounded output (binary / MCQ / bounding box).
  - An **Orchestrator LLM** (external API — provider TBD), which runs *after* the fine-tuned model, only when needed, to handle conversation history, follow-up context, and tool-calling (e.g. web search).

The routing layer never makes judgment calls; the model layer never does deterministic bookkeeping. Keeping this boundary sharp is a deliberate design rule, not an accident.

---

## Full Pipeline Diagram

This is the complete, current architecture — original vision pipeline plus everything added since: per-branch metadata extraction, and the conditional orchestrator gate for tool-calling. **No session/history state** — each request is one self-contained query over one image (or image pair).

```mermaid
---
config:
  layout: elk
---
flowchart TD
    classDef input fill:#eef2ff,stroke:#818cf8,stroke-width:2px,color:#1e1b4b
    classDef grandRouter fill:#fdf4ff,stroke:#e879f9,stroke-width:2px,color:#4a044e
    classDef agent fill:#f5f3ff,stroke:#a78bfa,stroke-width:2px,color:#2e1065
    classDef vision fill:#f0fdf4,stroke:#4ade80,stroke-width:2px,color:#052e16
    classDef text fill:#fff7ed,stroke:#fb923c,stroke-width:2px,color:#431407
    classDef llm fill:#ecfeff,stroke:#22d3ee,stroke-width:2px,color:#083344
    classDef output fill:#f0f9ff,stroke:#38bdf8,stroke-width:2px,color:#082f49
    classDef placeholder fill:#f7fee7,stroke:#a3e635,stroke-width:2px,stroke-dasharray:5 5,color:#1a2e05
    classDef meta fill:#fefce8,stroke:#eab308,stroke-width:2px,color:#422006
    classDef orchestrator fill:#fdf2f8,stroke:#ec4899,stroke-width:2px,color:#500724

    InputImg["Input Image(s)"]
    Q["Query"]
    GrandRouter{"Grand Router:<br/>Check Image Count"}
    BiTemporal["Bi-Temporal Engine Agent<br/>(Pipeline TBD)"]
    BandCheck{"Agent:<br/>Check Band Count"}
    S1_ResNet["S1: ResNet50<br/>(2-Channel Stem)"]
    MLP1["MLP 1<br/>(Projection)"]
    Meta1["Metadata Extract<br/>(sensor/band/geo/etc.)"]
    S2_ResNet["S2: ResNet50<br/>(12-Channel Stem)"]
    Pad["Pad / Zero-Out<br/>9 Inactive Channels"]
    MLP2["MLP 2<br/>(Projection)"]
    Meta2["Metadata Extract<br/>(sensor/band/geo/etc.)"]
    WE["Word Embeddings (WE)"]
    LLM["LLM + LoRA<br/>(Reasoning Engine)"]
    QueryType{"Parse VQA Intent"}
    OutBin["Binary Classification<br/>(e.g., Yes / No)"]
    OutMCQ["Multiple Choice<br/>Selection"]
    OutBBox["Bounding Box<br/>Coordinates"]
    NeedsExt{"Needs external<br/>context / tool?"}
    Orchestrator["Orchestrator LLM<br/>(external API, post-hoc)<br/>tool-calling only"]
    ToolWeb[["Tool: Web Search"]]
    FinalOut["Final Response to User"]

    class InputImg,Q input
    class GrandRouter grandRouter
    class BandCheck,Pad agent
    class S1_ResNet,S2_ResNet,MLP1,MLP2 vision
    class WE text
    class LLM llm
    class OutBin,OutMCQ,OutBBox output
    class BiTemporal placeholder
    class Meta1,Meta2 meta
    class Orchestrator,NeedsExt orchestrator

    InputImg --> GrandRouter
    Q --> GrandRouter
    GrandRouter -- "2 Images" --> BiTemporal
    GrandRouter -- "1 Image" --> BandCheck
    GrandRouter -- "0 Images<br/>(no vision context available)" --> Orchestrator
    BandCheck -- "2 Bands (SAR)" --> S1_ResNet
    S1_ResNet --> MLP1
    MLP1 --> Meta1
    BandCheck -- "12 Bands<br/>(Multispectral)" --> S2_ResNet
    BandCheck -- "3 Bands (RGB)" --> Pad
    Pad --> S2_ResNet
    S2_ResNet --> MLP2
    MLP2 --> Meta2
    Q -. "Route Query" .-> WE
    MLP1 -- Vision Tokens --> LLM
    MLP2 -- Vision Tokens --> LLM
    WE -- Text Tokens --> LLM
    LLM --> QueryType
    QueryType -- "Binary" --> OutBin
    QueryType -- "MCQ" --> OutMCQ
    QueryType -- "Spatial" --> OutBBox
    OutBin --> NeedsExt
    OutMCQ --> NeedsExt
    OutBBox --> NeedsExt
    NeedsExt -- "No (self-contained)" --> FinalOut
    NeedsExt -- "Yes (needs tool)" --> Orchestrator
    Meta1 -. "image metadata" .-> Orchestrator
    Meta2 -. "image metadata" .-> Orchestrator
    Orchestrator <--> ToolWeb
    Orchestrator --> FinalOut
```

> **Note — S1+S2 simultaneous branch not yet drawn:** the cross-modal case (one query needing *both* S1 and S2 ResNet branches on paired optical+SAR images, tokens merged before the LLM) is a confirmed upcoming pattern but isn't wired into this diagram yet — the Band Router above still assumes one branch is chosen, not both run together. See [Open / Future Work](#open--future-work).

### Original (pre-orchestrator) pipeline, for reference

The diagram this project started from — kept here since it's still the ground truth for the vision-side agent (band routing, dual ResNet50 stems, MLP projections):

```mermaid
---
config:
  layout: elk
---
flowchart TD
    classDef input fill:#eef2ff,stroke:#818cf8,stroke-width:2px,color:#1e1b4b
    classDef grandRouter fill:#fdf4ff,stroke:#e879f9,stroke-width:2px,color:#4a044e
    classDef agent fill:#f5f3ff,stroke:#a78bfa,stroke-width:2px,color:#2e1065
    classDef vision fill:#f0fdf4,stroke:#4ade80,stroke-width:2px,color:#052e16
    classDef text fill:#fff7ed,stroke:#fb923c,stroke-width:2px,color:#431407
    classDef llm fill:#ecfeff,stroke:#22d3ee,stroke-width:2px,color:#083344
    classDef output fill:#f0f9ff,stroke:#38bdf8,stroke-width:2px,color:#082f49
    classDef placeholder fill:#f7fee7,stroke:#a3e635,stroke-width:2px,stroke-dasharray:5 5,color:#1a2e05

    InputImg["Input Image(s)"]
    Q["Query"]
    GrandRouter{"Grand Router:<br/>Check Image Count"}
    BiTemporal["Bi-Temporal Engine Agent<br/>(Pipeline TBD)"]
    BandCheck{"Agent:<br/>Check Band Count"}
    S1_ResNet["S1: ResNet50<br/>(2-Channel Stem)"]
    MLP1["MLP 1<br/>(Projection)"]
    S2_ResNet["S2: ResNet50<br/>(12-Channel Stem)"]
    Pad["Pad / Zero-Out<br/>9 Inactive Channels"]
    MLP2["MLP 2<br/>(Projection)"]
    WE["Word Embeddings (WE)"]
    LLM["LLM + LoRA<br/>(Reasoning Engine)"]
    QueryType{"Parse VQA Intent"}
    OutBin["Binary Classification<br/>(e.g., Yes / No)"]
    OutMCQ["Multiple Choice<br/>Selection"]
    OutBBox["Bounding Box<br/>Coordinates"]

    class InputImg,Q input
    class GrandRouter grandRouter
    class BandCheck,Pad agent
    class S1_ResNet,S2_ResNet,MLP1,MLP2 vision
    class WE text
    class LLM llm
    class OutBin,OutMCQ,OutBBox output
    class BiTemporal placeholder

    InputImg --> GrandRouter
    Q --> GrandRouter
    GrandRouter -- "2 Images" --> BiTemporal
    GrandRouter -- "1 Image" --> BandCheck
    BandCheck -- "2 Bands (SAR)" --> S1_ResNet
    S1_ResNet --> MLP1
    BandCheck -- "12 Bands<br/>(Multispectral)" --> S2_ResNet
    BandCheck -- "3 Bands (RGB)" --> Pad
    Pad --> S2_ResNet
    S2_ResNet --> MLP2
    Q -. "Route Query" .-> WE
    MLP1 -- Vision Tokens --> LLM
    MLP2 -- Vision Tokens --> LLM
    WE -- Text Tokens --> LLM
    LLM --> QueryType
    QueryType -- "Binary" --> OutBin
    QueryType -- "MCQ" --> OutMCQ
    QueryType -- "Spatial" --> OutBBox
```

---

## Design Rationale

### Routers are hardcoded, not model calls

The Grand Router and the Band Router check **facts**, not judgment calls:

```python
def grand_router(images, query):
    if len(images) == 0:
        return "text_only"      # no vision context possible, go straight to orchestrator
    elif len(images) == 1:
        return "single_image"   # → band router → ResNet/MLP → LLM+LoRA
    elif len(images) == 2:
        return "bi_temporal"    # → bi-temporal engine
    else:
        return "unsupported"

def band_router(bands):
    if bands == 2:
        return "s1_sar"          # 2-channel stem
    elif bands == 3:
        return "s2_rgb_padded"   # pad to 12, 12-channel stem
    elif bands == 12:
        return "s2_multispectral"  # 12-channel stem directly
```

Image count and band count are deterministic properties of the input — a `len()` / metadata check already answers them with certainty. Routing these through an LLM would be slower, non-deterministic, and strictly worse on every axis than a plain conditional. Anywhere routing logic starts to feel like it needs "judgment," that's a signal it belongs in the orchestrator instead, not in a router.

### RGB and multispectral share one vision tower

3-band (RGB) images are zero-padded up to 12 channels and routed through the **same** S2 ResNet50 + MLP2 branch used for true 12-band multispectral images. SAR (2-band) images get their own dedicated S1 ResNet50 + MLP1 branch. So there are two vision towers total, selected by band count — not one tower per possible image type.

---

## Two-LLM Split

| | Fine-tuned LLM + LoRA | Orchestrator LLM |
|---|---|---|
| What it is | Your own model, fine-tuned on vision tokens + text | External API model (GPT/Claude/etc. — provider TBD) |
| Input | Vision tokens (ResNet + MLP) + text query | Query + fine-tuned model's output + image metadata + tool schemas |
| Job | Vision-grounded reasoning → binary/MCQ/bbox | Decide: return as-is, or call a tool; produce final phrased answer |
| Runs where | Your own GPU worker | External API call — no GPU of yours needed |
| Sees tools? | **No** — stays a pure vision-conditioned specialist | Yes — this is the only tool-calling surface in the system |
| Sees prior requests? | **No** | **No** — no cross-request memory in the current design (one query per image) |
| Invoked | Every single-image / bi-temporal query | **Conditionally** — only when the output needs external grounding, or when there's no image at all |

**Why split this way:**
- The fine-tuned model was trained for one job — mapping vision tokens to a grounded output. Giving it tool-calling or multi-turn history duplicates a capability general-purpose LLMs already do well, in a model that wasn't trained for it — higher hallucination risk, not lower.
- The orchestrator is a generalist by design (mature function-calling, strong multi-turn reasoning) — it's the right place for conversation continuity and tool use, and the wrong place for vision-grounded inference (it never sees raw vision tokens, only text-serialized metadata and the fine-tuned model's decoded output).
- **The orchestrator is conditional, not mandatory.** Self-contained answers (e.g. a plain bbox/binary result with no external dependency) skip the orchestrator entirely and return directly — this avoids paying orchestrator latency/cost and avoids introducing a second point of hallucination on every single query.

---

## Infra / Deployment Architecture

```mermaid
flowchart TD
    classDef api fill:#eef2ff,stroke:#818cf8,stroke-width:2px,color:#1e1b4b
    classDef queue fill:#fef2f2,stroke:#f87171,stroke-width:2px,color:#450a0a
    classDef gpu fill:#f0fdf4,stroke:#4ade80,stroke-width:2px,color:#052e16
    classDef store fill:#f1f5f9,stroke:#64748b,stroke-width:2px,color:#0f172a
    classDef ext fill:#fdf2f8,stroke:#ec4899,stroke-width:2px,color:#500724

    Client["Client / Frontend"]
    FastAPI["FastAPI<br/>(API layer, async)"]
    Redis[("Redis<br/>(Celery broker only —<br/>GPU job queue, no session state)")]
    TmpStore[("Ephemeral Temp Storage<br/>(local disk)<br/>image, deleted after response")]

    subgraph GPU Worker
        direction TB
        W1["Stage: S1 ResNet50<br/>(SAR branch)"]
        W2["Stage: S2 ResNet50<br/>(RGB/Multispectral branch)"]
        W3["Stage: LLM + LoRA<br/>(Reasoning Engine)"]
    end

    Orchestrator["Orchestrator LLM<br/>(external API call,<br/>no GPU needed)"]
    ToolWeb[["Tool: Web Search"]]

    Client -- "POST /query<br/>POST /query/async<br/>GET /result/{job_id}<br/>GET /stream/{job_id} (SSE)" --> FastAPI
    FastAPI -- "save image, enqueue job" --> TmpStore
    FastAPI -- "enqueue job" --> Redis
    Redis -- "dispatch task<br/>(sequential — one GPU)" --> W1
    Redis -- "dispatch task<br/>(sequential — one GPU)" --> W2
    W1 -- "vision tokens + metadata" --> W3
    W2 -- "vision tokens + metadata" --> W3
    W3 -- "write result +<br/>publish stage event" --> Redis
    Redis -- "conditionally dispatch<br/>(if NeedsExt)" --> Orchestrator
    Orchestrator <--> ToolWeb
    Orchestrator -- "write final answer +<br/>publish done event" --> Redis
    Redis -- "SSE stream / poll result" --> FastAPI
    FastAPI -- "response" --> Client
    FastAPI -- "delete after response" --> TmpStore

    class Client,FastAPI api
    class Redis queue
    class W1,W2,W3 gpu
    class TmpStore store
    class Orchestrator,ToolWeb ext
```

**Stack:**

| Layer | Choice | Why |
|---|---|---|
| API server | FastAPI (async) | Most of the work is I/O-bound from the API's perspective (GPU inference, external API calls) |
| GPU job queue | Celery + Redis (broker) | Needed **because inference is local and sequential** — Redis here is purely a task/job broker, not a state store; it schedules and tracks GPU jobs so requests queue instead of colliding on the one available GPU |
| Model serving | Sequential load → infer → unload per stage | Single local GPU can't hold every model resident at once (see below) |
| Tool layer | Plain async functions/HTTP calls | No special infra — a function registered with a schema |
| Image storage | Ephemeral local temp file, deleted after response | No follow-ups means nothing needs the image after the response is returned — no S3/persistent object storage needed |

### Local inference constraint — sequential, not parallel, model execution

**Deployment target for the fine-tuned models is local inference** (not a distributed multi-GPU cluster), confirmed. This is why the queue above exists at all:

- Only **one model is GPU-resident at a time**: load the relevant ResNet50 stem → run it → free its memory → load LLM+LoRA → run it → free its memory → (conditionally) call the orchestrator, which is an external API call needing no local GPU.
- Concurrent requests from different users **serialize** rather than run in parallel, since there's only one GPU — this is exactly why the Celery queue is required, not optional: it's what makes requests wait their turn instead of colliding.
- Optimization worth considering later: keep the smaller model (ResNet50) resident and only swap the larger LLM+LoRA in/out, if VRAM allows — swapping everything on every request adds load-time latency that can dominate total request time.
- **The pipeline shape itself (Grand Router → Band Router → ResNet/MLP → LLM+LoRA → conditional Orchestrator) is unaffected** — this is a serving/scheduling detail, not an architecture change. The diagrams above describe logical flow; this section describes physical execution constraints under local deployment.

**One shared LLM+LoRA server, not two:** since the bi-temporal and VQA agents use the *same* LoRA adapter (confirmed — not separately fine-tuned), there's no need for multi-adapter routing or two LLM servers. Both agents call the same Celery task; the bi-temporal agent just supplies a longer, tagged vision-token sequence (before/after markers or segment embeddings applied at the bi-temporal engine's MLP stage, before the LLM ever sees it).

---

## Request Lifecycle (Sequence Diagram)

```mermaid
sequenceDiagram
    participant C as Client
    participant API as FastAPI
    participant R as Redis (Celery broker — job queue only)
    participant GPU as GPU Worker<br/>(sequential: ResNet→MLP→LLM+LoRA)
    participant O as Orchestrator LLM
    participant T as Web Search Tool

    C->>API: POST /query {query, image(s)}
    API->>API: save image to ephemeral temp storage
    API->>R: enqueue pipeline job

    alt Image(s) present
        R->>GPU: dispatch (Grand Router → Band Router → ResNet → MLP → LLM+LoRA)
        GPU->>R: write vision_output + metadata,<br/>publish stage event
    else No image
        Note over API,R: Grand Router sends this straight to Orchestrator,<br/>bypassing GPU pipeline entirely — no context available
    end

    R->>R: NeedsExt check (self-contained? or needs orchestrator?)

    alt Self-contained answer
        R->>API: final answer ready
    else Needs external context / tool
        R->>O: dispatch with {query, vision_output, metadata, tool schemas}
        O->>O: decide: answer directly or call tool
        opt Tool call needed
            O->>T: web_search(args)
            T->>O: tool result
        end
        O->>R: write final answer,<br/>publish done event
    end

    API->>API: delete temp image after response

    alt Sync mode
        API->>C: 200 OK {answer}
    else Async mode (polling)
        API->>C: {job_id} (immediate)
        C->>API: GET /result/{job_id}
        API->>C: {status, answer}
    else Async mode (SSE)
        API->>C: {job_id} (immediate)
        C->>API: GET /stream/{job_id}
        loop stage events
            API->>C: event: status {stage}
        end
        API->>C: event: done {answer}
    end
```

---

## API Response Modes

All three modes wrap the **same** underlying Celery task call — the pipeline, workers, and queue are identical; only the HTTP response shape differs.

```python
@app.post("/query")
async def query_sync(req: QueryRequest):
    job = pipeline_task.delay(req.query, req.images)
    result = await run_in_threadpool(job.get, timeout=60)
    return {"answer": result}

@app.post("/query/async")
async def query_async(req: QueryRequest):
    job = pipeline_task.delay(req.query, req.images)
    return {"job_id": job.id, "status": "processing"}

@app.get("/result/{job_id}")
async def get_result(job_id: str):
    res = AsyncResult(job_id)
    if not res.ready():
        return {"status": "processing"}
    return {"status": "done", "answer": res.result}

@app.get("/stream/{job_id}")
async def stream_result(job_id: str):
    # subscribes to a Redis pub/sub channel scoped to this job_id
    # forwards stage updates to the client as Server-Sent Events
    ...
```

| Mode | Use case |
|---|---|
| Sync (`/query`) | Simplest to test (curl/Postman); acceptable while pipeline latency stays low |
| Async + polling (`/result/{job_id}`) | Simple clients/scripts that don't need live progress |
| Async + SSE (`/stream/{job_id}`) | **Chosen for frontend integration** — live multi-stage progress ("running vision pipeline...", "searching web...") via the browser-native `EventSource`, no extra client library, auto-reconnects on drop |

Celery already tracks job state/results independently of how the HTTP layer exposes them — adding new response modes later never requires touching the pipeline, workers, or queue.

---

## Tool-Calling & Orchestrator Behavior

- **Tool-calling lives only in the orchestrator**, never in the fine-tuned LLM+LoRA. The fine-tuned model has no tool access, no conversation history — it stays a pure vision-conditioned specialist.
- **The orchestrator is invoked conditionally**, via the `NeedsExt` gate:
  - Self-contained outputs (e.g. "is there a building in this bbox?") return directly to the user — no orchestrator call, no added latency, no added hallucination surface.
  - Outputs requiring external/world knowledge (e.g. "is this region historically flood-prone?") route to the orchestrator.
  - Queries with no image at all always route to the orchestrator (there's nothing for the vision pipeline or fine-tuned LLM to process) — it answers generally and/or via tools, with no image-derived context available.
- **Default orchestrator behavior:** prefer answering directly from provided context; only call a tool (e.g. `web_search`) when the query genuinely requires external information not present in the vision-grounded output or metadata. This is a prompt/system-instruction decision, not an infra one.
- **Tool-calling loop:** orchestrator → tool call → tool result fed back to orchestrator → repeat until a final answer is produced, capped at N iterations to prevent runaway loops.
- **Provider for the orchestrator API is not yet decided** (GPT vs Claude vs other) — deferred pending cost/latency/tool-reliability benchmarking. Note: whatever context is passed to an external orchestrator API leaves your own infra — a trust-boundary consideration worth a deliberate sign-off if the imagery/use case has sensitivity or compliance constraints.

---

## Edge Cases

### Query with no image at all

**Scenario:** a query arrives with zero images — there's no vision context to ground an answer in.

**Resolution:** Grand Router sees 0 images → routes straight to the orchestrator, bypassing the vision pipeline and fine-tuned LLM entirely (there's nothing for either to process — no vision tokens can be produced with no image). The orchestrator answers generally and/or via tools (e.g. web search), with no image-derived grounding available for this request.

### Why the fine-tuned LLM never handles image-less queries

The fine-tuned model was trained specifically on (vision tokens + text) → grounded output; a text-only input with no vision tokens is out-of-distribution for it, and out-of-distribution inputs to a specialized fine-tune are a hallucination risk, not a safeguard against one. Keeping it strictly vision-conditioned — never called when there's no image — avoids this.

### RGB images padded to 12 channels

3-band RGB images are zero-padded to 12 channels and share the S2 ResNet50 stem with true multispectral images, rather than getting a dedicated stem. This was clarified directly from the source diagram — not an assumption.

---

## Open / Future Work

- **S1+S2 simultaneous branch (cross-modal fusion)** — confirmed upcoming pattern: a single query may need to run **both** the S1 (SAR) and S2 (optical/multispectral) ResNet branches on a co-registered image pair at the same time, with both sets of vision tokens merged before reaching the LLM+LoRA — rather than the Band Router picking exactly one branch as it does today. This corresponds to the "cross-modal pair" input type in the project's problem statement. Not yet wired into the pipeline diagram; the Band Router's `if/elif` (pick-one-branch) logic will need a "both branches, then merge" path alongside the existing single-branch cases.
- **Bi-temporal engine internals** — still marked TBD. Needs to define how the two ResNet50 outputs are combined/tagged (before/after marker tokens vs. segment embeddings) before producing a single vision-token sequence for the shared LLM+LoRA.
- **Metadata schema** — the per-branch "Metadata Extract" step is confirmed conceptually (structured, text-readable output alongside vision tokens, needed because the orchestrator can't consume raw vision tokens) but exact fields (sensor type, band count, geo/tile info, timestamp, etc.) are not yet finalized. This is a data-modeling decision, not an infra one — the pipeline shape (MLP → metadata → orchestrator) doesn't change regardless of field count.
- **Orchestrator provider** — GPT vs Claude vs other, pending benchmarking on cost/latency/tool-calling reliability.
- **Multi-adapter / multi-model serving** — whether the 4 specialist tasks named in the project's problem statement (VQA/captioning, grounding, change-understanding, optical–SAR fusion) end up as one multi-task fine-tune or separate models/LoRA adapters is undecided, pending review of the actual fine-tuning notebook(s). If separate LoRA adapters on the same base model (e.g. Qwen), they can share one base-model server with hot-swapped adapters; if separate merged/full checkpoints, each needs its own full memory footprint — a bigger local-inference constraint.
- **>2 images / unsupported input counts** — Grand Router currently has no defined behavior beyond 0/1/2 images.
- **Captioning as the required "second single-image task"** — the project spec mandates VQA plus one of {captioning, text-guided region grounding}; grounding (bbox) is already covered, captioning is not yet reflected as an output type in "Parse VQA Intent."

---

## Deprecated / Superseded Ideas

Kept here as a record of directions explored and then explicitly walked back, so the reasoning isn't lost — not for reuse.

- **Session/conversation memory (Redis-backed).** Original design assumed multi-turn conversations per session, requiring Redis to store `history`, `last_vision_output`, `last_vision_metadata`, and `tool_calls` per session, with a sliding history window feeding the orchestrator for follow-up context. **Superseded:** confirmed operating model is one query per image, no follow-ups — there is no cross-request context to persist, so all of this state was removed. Redis is retained solely as the Celery task broker for sequencing local GPU inference.
- **Text-only "follow-up" routing.** Original design had a Grand Router branch specifically for text-only *follow-up* queries, which would bypass the vision pipeline but pull in prior-turn context (`last_vision_output`, history window) before reaching the orchestrator. **Superseded:** without session memory, an image-less query has no prior context to pull in at all — the branch still exists (0 images → orchestrator), but purely because there's nothing for the vision pipeline to process, not to preserve continuity.
- **Persistent/long-term object storage (S3 / MinIO) for images and tensors.** Original design stored uploaded images and derived tensors in S3-compatible object storage, referenced by path from session state, so they could be revisited across turns. **Superseded:** with no follow-ups, nothing needs to reference an image after its single request completes — replaced with ephemeral local temp storage, deleted once the response is returned.
- **Parallel-resident GPU worker pool.** Original infra diagram showed S1/S2/LLM+LoRA as simultaneously resident, independently scalable worker types (implying a multi-GPU or distributed deployment). **Superseded:** deployment target is confirmed local, single-GPU inference — models are loaded/unloaded sequentially per stage rather than kept resident in parallel; Celery is still used, but as a job-sequencing queue rather than a multi-worker dispatch layer.
