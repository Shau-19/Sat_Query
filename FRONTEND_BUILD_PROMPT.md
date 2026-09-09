# SatQuery Frontend — Build Prompt

Build SatQuery's landing page + app. The four backend tasks are an
implementation detail — never named or exposed as a "pipeline" or list of
internal models in the UI. Users pick a mode and get an answer; they never
see "which model answered."

---

## 1. Visual identity — satellite, not paper-desk

The palette should read as **night-sky-to-horizon** — looking down at the
Earth from orbit — not warm or bookish.

**Palette:**
- Ground (dark mode default): `#0a0e14` (deep space navy-black, not pure black)
- Ground (light mode): `#f4f6f5` (pale overcast white, not cream)
- Ink (dark): `#e8edf0` / Ink (light): `#0f1620`
- Accent: `#3fa9c9` (satellite-telemetry cyan-teal) — used for badges, CTA
  buttons, active states, glow effects
- Secondary accent (change/success signal): `#4ade80` (a clean signal-green,
  used for "detected"/"confirmed" states, not for CTAs)
- Warning/alert (used for "out of context" messaging — see section 4): `#e0a83f`
- Display font: a geometric serif with technical character — "Fraunces" — or
  a technical sans like "Space Grotesk" for numerals. Body: "Inter" or "IBM
  Plex Sans". Mono/labels: "JetBrains Mono" (reads as instrumentation).
- Background texture: a **faint orbital grid** (thin lat/long-style
  gridlines at low opacity) or a subtle scanline pattern — reinforces
  "satellite" without being literal.

Structural rigor throughout: hairline borders, 1-2px accent bars, mono-font
uppercase labels with letter-spacing, grid-based section layouts,
dark-section/light-section alternation for visual rhythm as the user scrolls.

---

## 2. Intro sequence

A full-screen intro plays once on landing, click-anywhere-to-skip. Skip the
quote/caption stage entirely — go straight into the wordmark reveal, and
make that reveal itself the whole moment: a smooth, continuous motion
sequence, not a static logo that just fades in and sits there.

1. **Single stage — wordmark as a live moment:** "SatQuery" assembles or
   emerges with real motion — e.g. letters tracing/drawing in stroke-by-
   stroke, a subtle orbital sweep or scanline passing across the wordmark
   as it resolves into focus, or a soft particle/signal trail that
   converges into the letters. Think "a signal locking on," not "text
   fading up." The shimmer sweep can still play once the wordmark is fully
   formed, as a finishing touch, not the only motion in the scene.
   Tagline underneath: "Satellite Intelligence · On Demand". Do NOT list
   internal model/agent names under the wordmark — that exposes internal
   architecture, which must stay off the frontend entirely.
2. A thin progress bar fills continuously in step with the reveal motion
   (not a separate staged jump — it should feel like one fluid sequence
   from 0% to 100%, matching the wordmark's own animation timing).
3. Clicking anywhere, or the sequence completing, fades the intro out and
   reveals the main page, with content sections animating in via
   scroll-triggered reveal (fade + slight upward translate) as the user
   scrolls down.

Keep the whole thing short (under ~2.5s) — the goal is a polished flicker
of motion that signals "this is a live instrument," not a lingering splash
screen.

---

## 3. Page sections

Alternate dark/light section backgrounds for visual rhythm as the page
scrolls. Suggested section list:

1. **Nav** — logo, links to page anchors, "Open app" button → routes to the
   actual app (mode selector, see section 4).
2. **Hero (dark)** — headline about instant satellite image understanding.
   A small live-style badge is fine (e.g. "Real-time satellite VQA") but do
   not fabricate a live counter (like a running request count) unless the
   backend actually tracks and exposes that number — it currently does not.
   **The Earth/planet visual must be genuinely animated, not a static
   shape.** A motionless circle with a couple of blob shapes on it reads as
   unfinished. At minimum:
   - The planet itself should slowly rotate (a continuous, slow spin —
     seconds-per-rotation, not a snappy animation).
   - The scan-line element should sweep across the surface on a loop, not
     sit static.
   - The orbit rings should each rotate independently at different speeds
     (this is what actually sells "orbit" — two static concentric circles
     don't). Consider a small satellite glyph/dot travelling along one of
     the orbit rings continuously.
   - The telemetry readouts (pass number, lat/long) can tick or update on
     an interval to reinforce that this is a live-feeling instrument, not a
     screenshot.
   All motion should be slow, continuous, and ambient — this is background
   atmosphere, not an attention-grabbing effect competing with the headline
   text next to it. Respect `prefers-reduced-motion` by freezing the
   animation for users who request it.
3. **Split demo (light)** — a two-panel visual: left panel is a satellite
   image mock (a styled placeholder showing a patch thumbnail + a metadata
   strip like lat/long/sensor/date), right panel is a query/answer mock
   showing one realistic exchange, e.g.:
   - Query: "Is there a building in this image?"
   - Answer: "yes" — shown alongside a confidence indicator and a short
     execution summary line (see point 4 — the mandated deliverable, not
     an optional flourish).
   The model's raw answer is short (yes/no, a bbox, a class label, a
   caption), but the surrounding result presentation is not bare-bones —
   it's a full evidence panel, per the spec requirement below.
4. **"How it answers" (dark)** — this section demonstrates the mandated
   result package, not just the raw answer string. Per the project
   requirements, every result must present:
   - **The answer itself** (caption text / yes-no-letter / class label).
   - **Visual evidence** — for bounding-box results, the box drawn as an
     overlay on the image thumbnail; for other task types, the source
     image itself highlighted/framed as the evidence being reasoned over.
   - **A confidence indicator** — a score or qualitative confidence band
     (e.g. High/Medium/Low, or a 0-100 style meter). NOTE: no backend
     endpoint currently computes or returns a real confidence value (see
     section 6) — build the UI component now (a confidence meter/badge
     with a clearly defined visual language), and treat wiring a real
     number to it as a near-term backend follow-up, not something to skip.
     Do not silently hardcode a fake number in the meantime — leave it in
     an explicit "pending" state if no real value is available yet, so
     nobody mistakes a placeholder for a real result.
   - **An execution summary** — a short, auditable line stating what was
     asked, which mode/task handled it, and any parameters used (e.g.
     "Region-finding query on patch S2B_...53_54"). This satisfies the
     spec's requirement for an auditable trace of what was run — again,
     build the display component now against whatever the backend already
     returns (query text, task type), and extend it as the backend exposes
     more.
   - **A downloadable report** — a button that exports the above (image +
     answer + confidence + summary) as a simple PDF or image snapshot of
     the result panel. This is a stated deliverable, not optional polish.
5. **Modes (light)** — present the two actual user-facing modes as a
   2-column grid or simple toggle preview:
   - **"Ask about an image"** — single-image queries (descriptions, yes/no
     questions, "where is X" region-finding)
   - **"Compare before & after"** — change detection between two images of
     the same place at different times
   Describe these by what the user does and gets — never as "agents" or
   named model families.
6. **Cross-modal fusion (dark, brief — not a third mode)** — a short section
   or callout stating that every query already reasons over **both optical
   (Sentinel-2) and radar (Sentinel-1/SAR) imagery of the same location
   together**, not one or the other. This is real and true today — both
   backend engines always take an S1 feature vector and an S2 feature
   vector together (see section 5) — so this is an honest capability
   statement, not a new selectable mode. Do NOT add a third mode card for
   "cross-modal analysis" — there is no distinct backend flow for it; this
   fusion already happens inside the two existing modes. Suggested framing:
   a compact diagram or two-icon-plus-arrow visual (optical + radar → one
   answer) with a line like "Cloud cover hides the ground from optical
   sensors. Radar sees through it. SatQuery reads both together, every
   time." Keep this section short — one screen, not a full section with
   its own sub-navigation, since it's a property of the existing modes, not
   a new capability to sell separately.
7. **Example results (dark)** — 2-3 example query/answer cards spanning
   both modes above, using real or realistic patch context (country,
   season, climate). If shown, clearly label this as background context
   about the image, not part of the model's own answer — the backend does
   not return this information itself.
8. **Stats (light)** — only include numbers that are genuinely true (e.g.
   "4 supported query types: description, yes/no, region-finding, change
   detection" — this count is real). Do not fabricate usage counters or
   benchmark numbers beyond what's stated in section 6 below.
9. **CTA (dark)** — "Open SatQuery" button → app. An optional row of format
   tags is fine if genuinely relevant (e.g. "GeoTIFF", "Sentinel-1",
   "Sentinel-2" — real formats this system actually works with).
10. **Footer** — logo, links, copyright.

---

## 4. The actual app screen(s) — mode selection, not auto-detection

The user picks a mode first; the backend does not infer intent from image
count or metadata.

**Mode selector (first screen after "Open app"):**
- Two clear options, presented as large clickable cards (not a dropdown):
  1. **"Single image query"** → goes to the single-image flow.
  2. **"Compare two images"** → goes to the bi-temporal flow.
- No third "auto-detect" option.

**Single-image flow:**
- Image selection: since the backend currently only accepts precomputed
  feature vectors (`s1_feat`/`s2_feat`), not raw image upload (see section
  5), the frontend needs a **named/curated image picker** for this
  prototype — e.g. a gallery of a fixed demo set (thumbnails + names/ids),
  where selecting one resolves to its precomputed feature pair behind the
  scenes. Do NOT expose "paste a 2048-float array" as a user-facing input —
  that's an implementation detail the UI must hide.
- Below the image picker: a query text box, and an explicit **task
  selector** (description / yes-or-no / region-finding) — the backend today
  has three separate endpoints (`/caption`, `/bin_mcq`, `/bbox`) with no
  shared auto-routing endpoint, so the frontend must know which one to call.
- **Out-of-context handling:** if the selected image isn't in the known
  demo set (or a future raw-upload doesn't match the expected input shape),
  show a clear inline message — something like "This image doesn't match a
  known patch — showing a best-effort answer" — styled with the warning
  accent color (`#e0a83f`), not a hard error page. (Note: the backend does
  not currently implement this detection itself — see section 6 — so this
  is a frontend-only guard for now, checking against the known demo image
  list; wire it to a real backend check once one exists.)
- Result panel: shows the full evidence package (per section 3, point 4 —
  this is a mandated deliverable, not optional), laid out per task type:
  - Description → the caption text, with the source image shown alongside
    as the evidence it was generated from.
  - Yes/no or multiple-choice → the extracted answer, prominently, plus the
    raw model text in a collapsed/secondary line if you want transparency,
    with the source image as evidence.
  - Region-finding → the returned box drawn as an overlay rectangle on the
    thumbnail (normalized 0–1 coordinates map directly to percentage
    left/top/width/height CSS on the image element) — this overlay IS the
    visual evidence for this task type.
  In every case, also show: a confidence indicator (placeholder/pending
  state if no real value is wired up yet — never a fabricated number), an
  execution summary line (query + task + any parameters), and a "download
  report" action.

**Bi-temporal flow:**
- Two image slots (before / after) — same named/curated picker pattern,
  picking two images from the demo set (ideally already-paired thumbnails
  so users aren't picking mismatched pairs).
- A question text box AND a **question-type selector** — this is required
  by the backend (`question_type` is a mandatory field, one of 8 fixed
  values — see section 5). Present these 8 as a dropdown or button group
  with plain-language labels rather than the raw type strings, e.g.:
  - `change_or_not` → "Did anything change?"
  - `increase_or_not` → "Did it increase?"
  - `decrease_or_not` → "Did it decrease?"
  - `change_to_what` → "What did it change into?"
  - `largest_change` → "What changed the most?"
  - `smallest_change` → "What changed the least?"
  - `change_ratio` → "How much changed (%)?"
  - `change_ratio_types` → "How much changed, by type?"
- Result panel: shows the returned answer — one of a fixed set of 19
  possible values (yes/no, a land-cover class name, or a percentage bucket
  like "20-to-30") — labeled plainly, not as a raw class string. Same full
  evidence package as the single-image flow applies here too: both images
  shown as visual evidence (the before/after pair being compared), a
  confidence indicator, an execution summary (question + question-type +
  which images), and a downloadable report.
- Same out-of-context guard pattern as the single-image flow, applied to
  both image slots.

---

## 5. Real backend contract — build against this exactly

Base URL: `http://localhost:8000` (adjust for deployment). All four routes
are POST, JSON in/out, already implemented and tested.

### `POST /caption`
```json
// request
{ "s1_feat": [2048 floats] | null, "s2_feat": [2048 floats] | null, "query": "Describe this image." }
// response
{ "task": "captioning", "answer": "This satellite image, captured during..." }
```
Free text. `s1_feat`/`s2_feat` optional (omit → zero vector / "blind" mode)
— for the demo-image picker, the frontend should always supply the real
feature pair for whichever demo image was selected, never omit them.

### `POST /bin_mcq`
```json
// request
{ "s1_feat": [...], "s2_feat": [...], "query": "Is there a building in this image?" }
// response
{ "task": "bin_mcq", "answer": "yes" }
```
Also handles MCQ-style questions with inline options in the query text
(`"...? a) ... b) ... c) ... d) ..."`) — answer comes back as a single
letter in that case. The frontend doesn't need to distinguish yes/no vs.
MCQ mode — same endpoint, same response shape, just build the question
text with or without inline options.

### `POST /bbox`
```json
// request
{ "s1_feat": [...], "s2_feat": [...], "query": "Locate the water body." }
// response
{ "task": "bbox", "answer": "[0.12 0.34, 0.56 0.78]", "bbox": [0.12, 0.34, 0.56, 0.78] }
```
`bbox` is `null` if the model's raw text didn't parse as a valid box —
**the frontend must handle `bbox: null` explicitly** (show the raw `answer`
text and a "couldn't parse a region" note, don't crash trying to draw a
null rectangle). Coordinates are normalized `[0,1]`, `[x1, y1, x2, y2]`
corner format, origin top-left — map directly to CSS percentages on the
image overlay.

### `POST /bitemporal`
```json
// request
{ "t1_feat": [2048 floats] | null, "t2_feat": [2048 floats] | null,
  "query": "Has the built-up area increased?", "question_type": "increase_or_not" }
// response
{ "task": "bitemporal", "answer": "yes" }
```
`question_type` is **required**, must be exactly one of:
`change_or_not, change_ratio, change_ratio_types, change_to_what,
decrease_or_not, increase_or_not, largest_change, smallest_change`.
`answer` is always one of these 19 fixed strings:
`no, yes, nvg-surface, 0, 0-to-10, buildings, low-vegetation, trees,
10-to-20, water, 80-to-90, 20-to-30, 90-to-100, 70-to-80, 30-to-40,
60-to-70, 40-to-50, playgrounds, 50-to-60`.

### `GET /health`
```json
{ "status": "ok", "engines_loaded": ["captioning", "bin_mcq", "bbox", "bitemporal"] }
```
Use this on app load to confirm the backend is actually up before letting
the user submit anything — show a "connecting..." state, not a broken form,
if this fails or if `engines_loaded` is missing an expected entry.

---

## 6. What's real vs. what's NOT built yet — do not imply otherwise in copy

**Real, tested, working:**
- All four endpoints above, tested against real BigEarthNet/CDVQA-derived
  rows — binary ~70% accuracy, MCQ ~65% accuracy, bbox mean IoU ~0.45,
  bi-temporal routing verified correct across multiple question types
  (smoke-tested, not yet accuracy-scored against real images).

**NOT built — do not build UI that assumes these exist:**
- Raw image upload / live ResNet50 feature extraction — the backend only
  accepts precomputed feature vectors right now. The demo-image-picker
  approach in section 4 is the correct frontend response to this
  limitation, not a workaround to hide — it's fine to be upfront that this
  is a curated demo set for the prototype.
- Any auto-routing/intent-detection endpoint that picks caption vs. bin_mcq
  vs. bbox for you — the frontend must know which endpoint to call (explicit
  task selector, per section 4).
- Any backend-side "out of context" detection — this must be a frontend
  guard against the known demo set for now (see section 4).
- Captioning quality is measurably weak (scored below a naive baseline on
  token-F1/ROUGE-L/BLEU-4 in testing) — don't showcase captioning as the
  flagship demo example if you want the landing page to look strong; lead
  with bin_mcq or bbox examples instead, which test meaningfully better.
- **Confidence scoring, visual-evidence packaging, execution summaries, and
  downloadable reports are project requirements — build the UI for all
  four now** (per section 3 point 4 and section 4), even though no backend
  endpoint currently computes a real confidence value. Do not skip these
  because the backend doesn't return them yet: build the components against
  whatever real data exists today (query text, task type, image, parsed
  answer) and leave confidence in an explicit "pending" state until a real
  value is wired up — never fabricate a number to fill the gap.

---

## 7. Tone of copy

Direct, technical, non-hyped — this is an instrument reading the Earth.
Avoid "hype score" / "verdict badge" style language entirely — that
vocabulary doesn't fit this domain. Prefer plain statements of capability
("Ask a question about any satellite image, get an answer in under 3
seconds") over marketing flourishes.

---

## 8. Fixes to the current implementation — content depth gaps

A first pass at this build exists already and is structurally close, but
four things are currently too thin against the actual backend contract and
the mandated evidence requirements. Fix all four:

1. **MCQ is missing as a task option in the single-image flow.** The task
   selector currently only offers three options — description, yes/no,
   region-finding — but `/bin_mcq` genuinely handles multiple-choice
   questions too (inline options in the query text, e.g. `"...? a) ... b)
   ... c) ... d) ..."`, answer comes back as a single letter). Add a fourth
   task option, **"Multiple choice"**, that:
   - Calls the same `/bin_mcq` endpoint as yes/no (same endpoint, same
     response shape — no new backend call needed).
   - Provides a query template/placeholder showing the required inline
     option format, since the user has to type the options into the
     question text themselves (e.g. placeholder text: "Which land cover
     class is shown? a) Forest b) Water c) Urban d) Cropland").
   - Displays the extracted answer as a letter, labeled clearly (e.g. "b)
     Water" if you can map the letter back to the option text the user
     typed, or just the bare letter if not).

2. **Bi-temporal's result panel has no evidence package at all.** Per
   section 3 (point 4) and section 4, EVERY result — single-image or
   bi-temporal — must show a confidence indicator, an execution summary,
   and a downloadable report, not just the bare answer. The bi-temporal
   comparison result currently shows only the extracted answer string.
   Give it the same evidence-package treatment as the single-image flow:
   confidence (pending state if no real value exists), an execution
   summary line (e.g. "increase_or_not comparison on peri-01 → peri-02"),
   and a download-report button producing the same kind of plain-text/PDF
   export the single-image flow already has.

3. **The 8 bi-temporal question types need real explanation, not just a
   plain-language label.** Right now each dropdown option is a single short
   label ("Did anything change?", "How much changed (%)?", etc.) with no
   further context, and several of these are genuinely easy to confuse —
   for example `change_ratio` (an 11-class general percentage-change
   answer) vs. `change_ratio_types` (a 9-class percentage-change answer
   broken down by land-cover type) sound almost identical but return
   different answer spaces. For each of the 8 question types, add a short
   one-line explanation of what kind of answer it actually returns, shown
   either as helper text under the dropdown when an option is selected, or
   as a tooltip/expandable detail per option. At minimum, distinguish:
   - `change_or_not` / `increase_or_not` / `decrease_or_not` — each returns
     a plain yes/no; explain what's being asked yes/no about (any change /
     specifically an increase / specifically a decrease).
   - `change_to_what` / `largest_change` / `smallest_change` — each returns
     one of 6 land-cover class names (buildings, water, trees, etc.);
     explain the difference (what the area became / what changed most /
     what changed least).
   - `change_ratio` — returns one of 11 percentage-range buckets for
     overall change.
   - `change_ratio_types` — returns one of 9 percentage-range buckets,
     specifically about how much change occurred **within** a given
     land-cover type, not overall.

4. **Demo image feature vectors must be real, not synthetic placeholders.**
   The current curated image set uses deterministically generated
   placeholder arrays (e.g. `index % 17`-style patterns) standing in for
   `s1_feat`/`s2_feat` — these are NOT real precomputed ResNet features, so
   every demo query is effectively running the backend in "blind" mode
   regardless of which image is picked, and answers won't meaningfully
   differ between patches. Replace these with real feature vectors pulled
   from the project's own tested sample data (the `s1_features`/
   `s2_features` columns already present in the sample CSVs used to test
   this backend — each is a real 2048-value array). Pick 6-8 rows spanning
   different countries/classes for visual variety in the curated set, and
   carry over each row's real reference answer where useful for building
   the "example results" section (section 3, point 6) honestly instead of
   inventing example answers.

5. **New landing-page section: "Built on published benchmarks."** Add a
   section (dark, placed after "Example results" and before "Stats")
   naming both engines explicitly and citing the real published benchmarks
   this project measures itself against — this is a technical-credibility
   section, written for a reader who wants to verify the system isn't a
   black box, not marketing copy. Content, grounded in real citations:
   - **Single-image engine**: Qwen2.5-0.5B-Instruct adapted with LoRA + a
     vision projector, trained on **BigEarthNet.txt** (Herzog et al.,
     2026) — name the `<S1>`/`<S2>` soft-token splice mechanism explicitly
     (one LLM call fusing both sensors, not two separate calls).
   - **Compare engine**: **CDVQA** (Yuan et al., 2021) — change detection
     as closed-set classification, a Siamese ResNet50 with a
     question-guided spatial-attention module routing each query through
     one of 8 typed heads over a fixed 19-class answer vocabulary. State
     plainly that this is a classifier, not a generative chatbot guessing
     at change.
   - A compact stats strip: image pairs (464,044), text annotations
     (9.6M), change-detection pairs from SECOND (2,968), question types
     (8), answer classes (19), LoRA rank (r=16).
   - Two comparison tables: this project's own measured numbers (binary
     ~93%, MCQ ~86%, bbox IoU ~0.80 — best curated patch, not an average,
     label it as such) against published reference points (RS-InternVL,
     InternVL3-1B) and the CDVQA paper's own published per-question-type
     accuracy spread (26%–84%) to show change detection's genuine
     difficulty range honestly.
   - Three short honesty caveats: this is a 0.5B model benchmarked against
     larger published baselines (scale-honest), the compare engine is
     closed-set and cannot answer novel phrasings by design, and every
     single-image query fuses both sensors by default (cross-modal, not
     ablated, unless explicitly testing one sensor alone).

   **Layout constraint — this is the part the first pass got wrong twice:**
   build this section as **one single vertical column, top to bottom, no
   side-by-side grid** — a wide two-column layout (long-form prose next to
   a stats panel) does not fit inside the shared ~1000px content width used
   by every other section on this page and will visibly overflow/clip at
   normal viewport widths. Concretely:
   - Lede copy: two short paragraphs (2-3 sentences each, not the dense
     paragraph-per-engine treatment from an earlier draft), capped at a
     readable measure (~640px max-width), stacked normally.
   - Stats: a **compact tile row** below the lede (a CSS grid of small
     bordered tiles, `repeat(auto-fit, minmax(150px, 1fr))`, one label +
     one number per tile) — not a tall bordered sidebar box floating next
     to the text. Collapse to 2 columns on mobile.
   - The two comparison tables stay side-by-side only at desktop width (2
     columns), stacking to 1 column on mobile like every other grid on
     this page — and must render as genuinely equal height (flex-column
     card with the footnote pinned to the bottom via `margin-top: auto`),
     not one card trailing into empty space while the other cuts off short.
   - **This section must use the same shared section padding as every
     other page section** (`max(32px, calc((100% - 1000px) / 2))` desktop,
     `16px` mobile) — a first pass omitted the new section's class from
     that shared padding rule, which let it span full viewport width with
     no horizontal margin and caused exactly the clipped/overflowing text
     bug described above. Double-check the new section's class name is
     included everywhere the other section classes are listed together.
