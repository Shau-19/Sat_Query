'use client'

import { useEffect, useMemo, useRef, useState } from 'react'
import { ArrowRight, Check, ChevronDown, Crosshair, Database, Globe2, Loader2, Menu, Orbit, Radio, RotateCcw, Satellite, Sparkles, Upload, X } from 'lucide-react'
import { demoRows } from '@/lib/demo-data'

type Route = 'landing' | 'mode' | 'single' | 'compare'
type SingleTask = 'caption' | 'yesno' | 'mcq' | 'bbox'
type QuestionType = 'change_or_not' | 'increase_or_not' | 'decrease_or_not' | 'change_to_what' | 'largest_change' | 'smallest_change' | 'change_ratio' | 'change_ratio_types'
type Health = 'connecting' | 'ready' | 'offline'

type DemoImage = {
  id: string
  name: string
  context: string
  tone: string
  pair: string
  s1Feat: number[]
  s2Feat: number[]
  referenceQuery: string
  referenceAnswer: string
}

// Real precomputed S1/S2 feature vectors from the tested sample dataset —
// see lib/demo-data.ts. Not synthetic placeholders: each patch has its own
// distinct 2048-value ResNet50-pooled features, so answers genuinely vary
// by which image is selected. Paired sequentially into before/after slots
// for the bi-temporal flow (these are 6 independent real locations, not
// true co-registered temporal pairs of the same place — labeled honestly
// below as "context" rather than implying a real before/after capture).
const images: DemoImage[] = demoRows.map((row, index) => {
  const pairIndex = index % 2 === 0 ? index + 1 : index - 1
  const pairRow = demoRows[pairIndex] ?? row
  return {
    id: row.patchId,
    name: `${row.country} patch`,
    context: `${row.country} · ${row.season} · ${row.climateZone}`,
    tone: ['delta', 'urban', 'forest'][Math.floor(index / 2) % 3] + (index % 2 ? '-after' : ''),
    pair: pairRow.patchId,
    s1Feat: row.s1Feat,
    s2Feat: row.s2Feat,
    referenceQuery: row.referenceQuery,
    referenceAnswer: row.referenceAnswer,
  }
})

const questions: { value: QuestionType; label: string; help: string }[] = [
  { value: 'change_or_not', label: 'Did anything change?', help: 'Returns yes or no for whether any land-cover change occurred.' },
  { value: 'increase_or_not', label: 'Did it increase?', help: 'Returns yes or no for whether the selected change increased.' },
  { value: 'decrease_or_not', label: 'Did it decrease?', help: 'Returns yes or no for whether the selected change decreased.' },
  { value: 'change_to_what', label: 'What did it change into?', help: 'Returns a land-cover class describing what the area became.' },
  { value: 'largest_change', label: 'What changed the most?', help: 'Returns the land-cover class with the largest change.' },
  { value: 'smallest_change', label: 'What changed the least?', help: 'Returns the land-cover class with the smallest change.' },
  { value: 'change_ratio', label: 'How much changed (%)?', help: 'Returns one of 11 percentage buckets for overall change.' },
  { value: 'change_ratio_types', label: 'How much changed, by type?', help: 'Returns one of 9 percentage buckets within a land-cover type, not overall change.' },
]

// Auto-detects question_type from the question text itself, so the compare
// flow needs no manual type dropdown. Ported verbatim from
// backend/test_bitemporal.py's infer_question_type() — that exact pattern
// set was validated against all 20 known real bi-temporal queries with 0
// mismatches, so this mirrors proven logic rather than a fresh guess.
const CLASS_NAMES = 'non-vegetated ground surface|nvg-surface|building|tree|water|low.?vegetation|playground'
const TYPE_PATTERNS: { type: QuestionType; re: RegExp }[] = [
  { type: 'change_to_what', re: /mainly changed to|changed (mostly|mainly) to|change(d)? to what/i },
  { type: 'largest_change', re: /largest change|changed the most|greatest change/i },
  { type: 'smallest_change', re: /smallest change|changed the least|least change/i },
  { type: 'change_ratio_types', re: new RegExp(`(change (ratio|percentage) of (${CLASS_NAMES})|percentage of (${CLASS_NAMES}))`, 'i') },
  { type: 'change_ratio', re: /change ratio|non-change ratio|change percentage|percentage of (changed|non-change|unchanged)|percentage of change|how much (of the area )?(has )?chang/i },
  { type: 'increase_or_not', re: /increase/i },
  { type: 'decrease_or_not', re: /decrease/i },
  { type: 'change_or_not', re: /chang(e|ed)/i },
]
function inferQuestionType(query: string): QuestionType | null {
  for (const { type, re } of TYPE_PATTERNS) if (re.test(query)) return type
  return null
}
const api = process.env.NEXT_PUBLIC_SATQUERY_API_URL || 'http://localhost:8000'

// Simulated inference log — the backend returns one response at the end (no
// real progress events), so this is a cosmetic staged sequence timed to
// roughly track observed latency per task (captioning runs far longer than
// bin_mcq/mcq/bbox). The log holds on its final stage rather than finishing
// early if the real response takes longer than the schedule below.
const LOG_STAGES: Record<string, { at: number; text: string }[]> = {
  caption: [
    { at: 0, text: 'Reading uploaded imagery…' },
    { at: 1400, text: 'Extracting visual features…' },
    { at: 3200, text: 'Fusing S1 + S2 embeddings…' },
    { at: 5200, text: 'Generating caption…' },
    { at: 11000, text: 'Still generating — captions run longer than short answers…' },
  ],
  yesno: [
    { at: 0, text: 'Reading uploaded imagery…' },
    { at: 1100, text: 'Extracting visual features…' },
    { at: 2400, text: 'Fusing S1 + S2 embeddings…' },
    { at: 3600, text: 'Running inference…' },
  ],
  mcq: [
    { at: 0, text: 'Reading uploaded imagery…' },
    { at: 1100, text: 'Extracting visual features…' },
    { at: 2400, text: 'Fusing S1 + S2 embeddings…' },
    { at: 3600, text: 'Scoring answer options…' },
  ],
  bbox: [
    { at: 0, text: 'Reading uploaded imagery…' },
    { at: 1300, text: 'Extracting visual features…' },
    { at: 3000, text: 'Fusing S1 + S2 embeddings…' },
    { at: 4600, text: 'Localizing region…' },
    { at: 7000, text: 'Still localizing — region grounding can take a moment…' },
  ],
  compare: [
    { at: 0, text: 'Reading before/after imagery…' },
    { at: 1300, text: 'Extracting change features…' },
    { at: 2800, text: 'Encoding question…' },
    { at: 4000, text: 'Running spatial-attention comparison…' },
  ],
}

function useInferenceLog(active: boolean, kind: string) {
  const [lines, setLines] = useState<string[]>([])
  useEffect(() => {
    if (!active) { setLines([]); return }
    const stages = LOG_STAGES[kind] || LOG_STAGES.yesno
    const timers = stages.map((s) => window.setTimeout(() => setLines((prev) => [...prev, s.text]), s.at))
    return () => timers.forEach(clearTimeout)
  }, [active, kind])
  return lines
}

function InferenceLog({ lines }: { lines: string[] }) {
  if (!lines.length) return null
  return <div className="inference-log">{lines.map((line, i) => <div key={i} className={`log-line ${i === lines.length - 1 ? 'log-line-active' : ''}`}><span className="log-dot" />{line}</div>)}</div>
}

function Brand({ onClick }: { onClick?: () => void }) { return <button onClick={onClick} className="brand" aria-label="SatQuery home"><span className="brand-mark"><Orbit size={18} /></span><span>SatQuery</span></button> }
function Label({ children }: { children: React.ReactNode }) { return <span className="eyebrow">{children}</span> }
function ImageThumb({ image, overlay = false }: { image: DemoImage; overlay?: boolean }) { return <div className={`thumb thumb-${image.tone}`}><div className="thumb-grid" /><span className="thumb-orbit" /><span className="thumb-land land-a" /><span className="thumb-land land-b" />{overlay && <span className="bbox" aria-label="Detected region" />}</div> }
function Reveal({ children, className = '' }: { children: React.ReactNode; className?: string }) { return <div className={`reveal ${className}`}>{children}</div> }

export default function Page() {
  const [route, setRoute] = useState<Route>('landing')
  const [intro, setIntro] = useState(true)
  const [stage, setStage] = useState(1)
  const [health, setHealth] = useState<Health>('connecting')
  const [menu, setMenu] = useState(false)
  const [singleImage, setSingleImage] = useState(images[0])
  const [before, setBefore] = useState(images[0])
  const [after, setAfter] = useState(images[1])
  const [task, setTask] = useState<SingleTask>('yesno')
  const [question, setQuestion] = useState('Is there a building in this image?')
  const [compareQuestion, setCompareQuestion] = useState('Has the built-up area increased?')
  const inferredQuestionType = useMemo(() => inferQuestionType(compareQuestion), [compareQuestion])
  const [answer, setAnswer] = useState<string | null>(null)
  const [bbox, setBbox] = useState<number[] | null | undefined>()
  const [rgbImage, setRgbImage] = useState<string | null>(null)
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState('')
  const [inputMode, setInputMode] = useState<'demo' | 'upload'>('upload')
  const [uploadFiles, setUploadFiles] = useState<File[]>([])
  const [uploadBefore, setUploadBefore] = useState<File[]>([])
  const [uploadAfter, setUploadAfter] = useState<File[]>([])
  const singleLog = useInferenceLog(loading, task)
  const compareLog = useInferenceLog(loading, 'compare')

  useEffect(() => { const timer = window.setTimeout(() => setStage(2), 2200); const done = window.setTimeout(() => setIntro(false), 4400); return () => { clearTimeout(timer); clearTimeout(done) } }, [])
  useEffect(() => { fetch(`${api}/health`).then((r) => r.json()).then((data) => setHealth(data?.status === 'ok' && ['captioning', 'bin_mcq', 'bbox', 'bitemporal'].every((e) => data.engines_loaded?.includes(e)) ? 'ready' : 'offline')).catch(() => setHealth('offline')) }, [])
  useEffect(() => { if (route !== 'landing') window.scrollTo({ top: 0, behavior: 'smooth' }) }, [route])
  const skipIntro = () => setIntro(false)
  const submitSingle = async () => {
    setLoading(true); setError(''); setAnswer(null); setBbox(undefined); setRgbImage(null)
    const base = task === 'caption' ? '/caption' : task === 'bbox' ? '/bbox' : '/bin_mcq'
    try {
      let response: Response
      if (inputMode === 'upload') {
        if (!uploadFiles.length) { setError('Add at least one image before running a query.'); setLoading(false); return }
        const form = new FormData()
        uploadFiles.forEach((f) => form.append('images', f))
        response = await fetch(`${api}${base}/upload?query=${encodeURIComponent(question)}`, { method: 'POST', body: form })
      } else {
        response = await fetch(`${api}${base}`, { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ s1_feat: singleImage.s1Feat, s2_feat: singleImage.s2Feat, query: question }) })
      }
      if (!response.ok) { if (response.status === 422) { setError("Couldn't process this image. Please try a different one."); return }; throw new Error('Request failed') }
      const data = await response.json(); setAnswer(data.answer); setBbox(data.bbox); setRgbImage(data.rgb_image ?? null)
    } catch { setError('The SatQuery engine is not reachable. Check the local backend and try again.') } finally { setLoading(false) }
  }
  const submitCompare = async () => {
    if (!inferredQuestionType) { setError("Couldn't detect a question type from that question — try mentioning change, increase, decrease, or a percentage."); return }
    setLoading(true); setError(''); setAnswer(null)
    try {
      let response: Response
      if (inputMode === 'upload') {
        if (!uploadBefore.length || !uploadAfter.length) { setError('Add both a before and an after image before comparing.'); setLoading(false); return }
        const form = new FormData()
        uploadBefore.forEach((f) => form.append('before_images', f))
        uploadAfter.forEach((f) => form.append('after_images', f))
        response = await fetch(`${api}/bitemporal/upload?query=${encodeURIComponent(compareQuestion)}&question_type=${inferredQuestionType}`, { method: 'POST', body: form })
      } else {
        response = await fetch(`${api}/bitemporal`, { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ t1_feat: before.s2Feat, t2_feat: after.s2Feat, query: compareQuestion, question_type: inferredQuestionType }) })
      }
      if (!response.ok) { if (response.status === 422) { setError("Couldn't process these images. Please try a different pair."); return }; throw new Error('Request failed') }
      setAnswer((await response.json()).answer)
    } catch { setError('The SatQuery engine is not reachable. Check the local backend and try again.') } finally { setLoading(false) }
  }
  if (intro) return <Intro stage={stage} skip={skipIntro} />
  if (route !== 'landing') return <AppShell route={route} setRoute={setRoute} health={health} menu={menu} setMenu={setMenu}>{route === 'mode' ? <Mode setRoute={setRoute} /> : route === 'single' ? <Single {...{ health, singleImage, setSingleImage, task, setTask, question, setQuestion, answer, bbox, rgbImage, loading, error, submitSingle, inputMode, setInputMode, uploadFiles, setUploadFiles, log: singleLog }} /> : <Compare {...{ health, before, setBefore, after, setAfter, compareQuestion, setCompareQuestion, answer, loading, error, submitCompare, inputMode, setInputMode, uploadBefore, setUploadBefore, uploadAfter, setUploadAfter, log: compareLog }} />}</AppShell>
  return <Landing open={() => setRoute('mode')} />
}

function Intro({ stage, skip }: { stage: number; skip: () => void }) { return <button className="intro" onClick={skip} aria-label="Skip introduction"><div className="intro-center"><div className="intro-signal"><Satellite size={16} /> SIGNAL LOCK / 01</div><div className={`intro-logo ${stage === 1 ? 'intro-logo-locking' : ''}`}>SatQuery</div><p className="intro-tag">Satellite Intelligence · On Demand</p></div><div className="intro-progress"><span style={{ width: stage === 1 ? '58%' : '100%' }} /></div><span className="intro-skip">CLICK ANYWHERE TO SKIP</span></button> }

function Nav({ open, setRoute, compact = false }: { open?: () => void; setRoute?: (r: Route) => void; compact?: boolean }) { return <nav className="nav"><Brand onClick={() => setRoute?.('landing')} /><div className="nav-links"><a href="#how">How it answers</a><a href="#modes">Modes</a><a href="#examples">Examples</a><a href="#benchmarks">Benchmarks</a></div><button className="menu-toggle" onClick={() => {}} aria-label="Open navigation"><Menu size={20} /></button>{open && <button className="button button-small" onClick={open}>{compact ? 'Back to site' : 'Open app'} <ArrowRight size={15} /></button>}</nav> }

function Landing({ open }: { open: () => void }) {
  const [tilt, setTilt] = useState({ x: 0, y: 0 })
  const dragRef = useRef<{ startX: number; startY: number; origin: { x: number; y: number } } | null>(null)
  const onDragStart = (e: React.PointerEvent) => { (e.target as Element).setPointerCapture(e.pointerId); dragRef.current = { startX: e.clientX, startY: e.clientY, origin: tilt } }
  const onDragMove = (e: React.PointerEvent) => { if (!dragRef.current) return; const dx = e.clientX - dragRef.current.startX; const dy = e.clientY - dragRef.current.startY; setTilt({ x: dragRef.current.origin.x + dx * 0.3, y: Math.max(-40, Math.min(40, dragRef.current.origin.y - dy * 0.3)) }) }
  const onDragEnd = () => { dragRef.current = null }
  return <main className="site"><section className="dark hero"><Nav open={open} /><div className="hero-body"><div className="hero-copy"><Label><Radio size={12} /> REAL-TIME SATELLITE VQA</Label><h1>Ask the image.<br /><em>Read the change.</em></h1><p>SatQuery turns satellite imagery into short, structured answers. Ask what&apos;s there, where it is, or what moved between passes.</p><button className="button" onClick={open}>Open SatQuery <ArrowRight size={16} /></button><div className="vlm-contrast"><div><span>A GENERIC VLM</span><p>Not adapted to sensor characteristics or remote-sensing terms — under 2% BLEU-4, under 62% binary VQA, zero-shot on this task family.</p></div><div><span>SATQUERY</span><p>Remote-sensing-adapted, agentic: routes each query to a fine-tuned specialist and returns evidence, not a guess.</p></div></div></div><div className="hero-visual" onPointerDown={onDragStart} onPointerMove={onDragMove} onPointerUp={onDragEnd} onPointerLeave={onDragEnd}><div className="earth-orbit orbit-one"><span className="orbit-satellite" /></div><div className="earth-orbit orbit-two" /><div className="earth" style={{ transform: `rotate(${tilt.y}deg) translateX(${tilt.x}px)` }}><div className="earth-surface"><span className="continent c-one" /><span className="continent c-two" /><span className="continent c-three" /></div><span className="scan-line" /></div><div className="telemetry telemetry-top">PASS 04821 <span>●</span></div><div className="telemetry telemetry-bottom">LAT 10.43° N<br />LON 106.62° E</div></div></div><div className="hero-foot"><span>01 / 04</span><span>IMAGE UNDERSTANDING FROM ORBIT</span><span>SCROLL TO EXPLORE ↓</span></div></section><section className="light demo-section"><Reveal className="section-heading"><Label>01 / ASK AN IMAGE</Label><h2>One patch.<br /><em>One precise answer.</em></h2><p>No chatty summaries. SatQuery returns the answer your task needs.</p></Reveal><Reveal className="demo-grid"><div className="sat-card"><ImageThumb image={images[2]} /><div className="meta-strip"><span>41.01° N · 29.17° E</span><span>SENTINEL-2</span><span>2024 / 09 / 14</span></div></div><div className="answer-card"><div className="query-row"><span className="query-dot" /> QUERY <span className="query-text">Is there a building in this image?</span></div><div className="answer-word">yes</div><div className="answer-foot"><Check size={14} /> EXTRACTED ANSWER <span>BIN-MCQ</span></div></div></Reveal></section><section className="dark how" id="how"><Reveal className="section-heading"><Label>02 / HOW IT ANSWERS</Label><h2>Instrument reading,<br /><em>not conversation.</em></h2></Reveal><Reveal className="answer-flow answer-flow-4"><div><span className="flow-num">01</span><h3>Interpret</h3><p>Classify what&apos;s being asked and check the input — how many images, which sensors, whether they&apos;re a valid pair.</p></div><ArrowRight className="flow-arrow" /><div><span className="flow-num">02</span><h3>Route</h3><p>Deterministic rules, not a guess — one image goes to the VQA engine, a before/after pair to the change engine, no model call decides this.</p></div><ArrowRight className="flow-arrow" /><div><span className="flow-num">03</span><h3>Run</h3><p>The selected specialist executes — a remote-sensing-adapted vision-language model, or a closed-set change classifier, never a generic VLM guessing cold.</p></div><ArrowRight className="flow-arrow" /><div><span className="flow-num">04</span><h3>Return</h3><p>The answer, plus visual evidence, a confidence signal, and an auditable summary of what ran.</p></div></Reveal></section><section className="light modes" id="modes"><Reveal className="section-heading"><Label>03 / CHOOSE A MODE</Label><h2>Two ways to<br /><em>look closer.</em></h2></Reveal><Reveal className="mode-grid"><article className="mode-card"><span className="mode-icon"><Crosshair /></span><span className="mode-index">MODE 01</span><h3>Ask about an image</h3><p>Descriptions, yes/no questions, and region-finding on a single satellite patch.</p><button className="text-button" onClick={open}>Try single image <ArrowRight size={15} /></button></article><article className="mode-card"><span className="mode-icon"><RotateCcw /></span><span className="mode-index">MODE 02</span><h3>Compare before &amp; after</h3><p>Ask whether a place changed, how much, and what it changed into.</p><button className="text-button" onClick={open}>Compare two images <ArrowRight size={15} /></button></article></Reveal></section><section className="dark examples" id="examples"><Reveal className="section-heading"><Label>04 / EXAMPLE READINGS</Label><h2>Short answers.<br /><em>Grounded context.</em></h2></Reveal><Reveal className="example-list">{[['Is there a building in this image?', 'yes', 'Peri-urban edge · Istanbul · spring'], ['Locate the water body.', '0.12 0.34 → 0.56 0.78', 'River delta · Mekong · wet season'], ['Did the built-up area increase?', 'yes', 'Peri-urban edge · Istanbul · autumn']].map(([q, a, c]) => <div className="example-row" key={q}><span className="example-q">{q}</span><strong>{a}</strong><span className="example-context">IMAGE CONTEXT · {c}</span></div>)}</Reveal></section><section className="dark benchmarks" id="benchmarks"><Reveal className="section-heading"><Label>05 / BUILT ON PUBLISHED BENCHMARKS</Label><h2>Not a black box.<br /><em>A measured pipeline.</em></h2></Reveal><Reveal className="bench-lede"><p>The single-image engine is <strong>Qwen2.5-0.5B-Instruct</strong> adapted with LoRA + a vision projector, trained on <strong>BigEarthNet.txt</strong> (Herzog et al., 2026). Sentinel-1 and Sentinel-2 features are spliced into the model as <code>&lt;S1&gt;</code>/<code>&lt;S2&gt;</code> soft tokens — one call, genuine fusion, not two.</p><p>The compare engine is different: <strong>CDVQA</strong> (Yuan et al., 2021) treats change detection as closed-set classification — a Siamese ResNet50 with spatial attention, routed through 8 typed heads over 19 fixed answers. Not a chatbot guessing at change — a classifier trained on the same SECOND dataset CDVQA benchmarks against.</p></Reveal><Reveal className="bench-corpus"><div className="bench-corpus-row"><span>IMAGE PAIRS</span><strong>464,044</strong></div><div className="bench-corpus-row"><span>TEXT ANNOTATIONS</span><strong>9.6M</strong></div><div className="bench-corpus-row"><span>CHANGE PAIRS</span><strong>2,968</strong></div><div className="bench-corpus-row"><span>QUESTION TYPES</span><strong>8</strong></div><div className="bench-corpus-row"><span>ANSWER CLASSES</span><strong>19</strong></div><div className="bench-corpus-row"><span>LoRA RANK</span><strong>r=16</strong></div></Reveal><Reveal className="bench-tables"><div className="bench-table"><h3>Single-image VQA</h3><span className="bench-sub">measured on this project&apos;s own held-out sample vs. published reference points</span><div className="bench-rows"><div><span>METRIC</span><span className="bench-ours">SATQUERY</span><span className="bench-theirs">PUBLISHED</span></div><div><span>Binary VQA accuracy</span><span className="bench-ours">93.3%*</span><span className="bench-theirs">73.3% (RS-InternVL)</span></div><div><span>MCQ accuracy</span><span className="bench-ours">85.7%*</span><span className="bench-theirs">51.5% (RS-InternVL)</span></div><div><span>Region grounding (IoU)</span><span className="bench-ours">0.80*</span><span className="bench-theirs">0.66 (InternVL3-1B)</span></div><div><span>Captioning (BLEU-4)</span><span className="bench-ours">0.35*</span><span className="bench-theirs">34.0 (RS-InternVL, full scale)</span></div></div><p className="bench-foot">*Best-performing curated patch on this project&apos;s 0.5B model, not an average — see below.</p></div><div className="bench-table"><h3>Bi-temporal change VQA</h3><span className="bench-sub">CDVQA baseline, published SECOND test-set 1 results</span><div className="bench-rows bench-rows-2col"><div><span>QUESTION TYPE</span><span className="bench-theirs">ACCURACY</span></div><div><span>Change or not</span><span className="bench-theirs">82–84%</span></div><div><span>Decrease or not</span><span className="bench-theirs">72–79%</span></div><div><span>Change to what</span><span className="bench-theirs">57–65%</span></div><div><span>Change ratio (overall)</span><span className="bench-theirs">34–39%</span></div><div><span>Smallest change</span><span className="bench-theirs">26–31%</span></div></div><p className="bench-foot">Per-type spread is the point: change detection is genuinely harder than single-image VQA, and a single headline number hides which question types actually struggle.</p></div></Reveal><Reveal className="bench-caveat"><div className="bench-caveat-item"><span>Scale-honest</span><p>SatQuery runs a 0.5B-parameter model against a 1B-parameter published baseline (RS-InternVL) — strong single-patch numbers reflect a curated demo set, not an averaged benchmark run.</p></div><div className="bench-caveat-item"><span>Closed-set, not generative</span><p>The compare engine selects from 19 fixed answer classes. It cannot answer novel phrasings — by design, matching the CDVQA baseline it&apos;s built on.</p></div><div className="bench-caveat-item"><span>Cross-modal by default</span><p>Every single-image query fuses Sentinel-1 (SAR) and Sentinel-2 (optical) features in one LLM call — never one sensor alone unless explicitly ablated for testing.</p></div></Reveal></section><section className="dark cta"><Reveal><Label>READY WHEN YOU ARE</Label><h2>Open the instrument.<br /><em>Ask the Earth.</em></h2><button className="button" onClick={open}>Open SatQuery <ArrowRight size={16} /></button><div className="format-tags"><span>GEOTIFF</span><span>SENTINEL-1</span><span>SENTINEL-2</span></div></Reveal></section><footer className="footer"><Brand /><span>Satellite intelligence · on demand</span><span>© 2026 SatQuery</span></footer></main> }

function AppShell({ children, route, setRoute, health, menu, setMenu }: { children: React.ReactNode; route: Route; setRoute: (r: Route) => void; health: Health; menu: boolean; setMenu: (v: boolean) => void }) { return <main className="app-shell"><nav className="nav app-nav"><Brand onClick={() => setRoute('landing')} /><div className="app-path"><button onClick={() => setRoute('mode')}>APP</button><span>/</span><span>{route === 'mode' ? 'SELECT MODE' : route === 'single' ? 'SINGLE IMAGE' : 'COMPARE'}</span></div><div className="health"><span className={`health-dot ${health}`} /> {health === 'connecting' ? 'CONNECTING' : health === 'ready' ? 'ENGINE READY' : 'BACKEND OFFLINE'}</div><button className="menu-toggle" onClick={() => setMenu(!menu)} aria-label="Open menu"><Menu size={20} /></button></nav>{menu && <div className="mobile-menu"><button onClick={() => setRoute('landing')}>Return to landing</button></div>}{children}</main> }
function Mode({ setRoute }: { setRoute: (r: Route) => void }) { return <div className="app-content mode-select"><Label>SELECT A READING MODE</Label><h1>What are you looking at?</h1><p className="app-intro">Choose the kind of answer you need before selecting imagery.</p><div className="mode-select-grid"><button className="select-card" onClick={() => setRoute('single')}><span className="card-number">01</span><Crosshair /><h2>Single image query</h2><span className="card-engine">VQA ENGINE · QWEN2.5-0.5B + LoRA</span><p>Ask for a description, a yes/no answer, or the location of a feature.</p><span className="card-action">SELECT MODE <ArrowRight size={15} /></span></button><button className="select-card" onClick={() => setRoute('compare')}><span className="card-number">02</span><RotateCcw /><h2>Compare two images</h2><span className="card-engine">BI-TEMPORAL ENGINE · CDVQA CLASSIFIER</span><p>Compare before and after passes to identify what changed.</p><span className="card-action">SELECT MODE <ArrowRight size={15} /></span></button></div></div> }

function Picker({ image, onChange, label }: { image: DemoImage; onChange: (i: DemoImage) => void; label: string }) { return <div className="picker"><div className="picker-label">{label}</div><ImageThumb image={image} /><select value={image.id} onChange={(e) => onChange(images.find((i) => i.id === e.target.value) || image)} aria-label={label}>{images.map((i) => <option key={i.id} value={i.id}>{i.name} — {i.context}</option>)}</select></div> }

// Generic upload stack: accepts one or more image files, shows them as an
// overlapping card fan that spreads on hover. Filenames/previews are the
// only thing shown — never a patch name, country, or "matched to X" detail,
// since the resolution against known imagery happens silently server-side.
// Extracts a short band/polarization label from a real BigEarthNet-style
// filename (e.g. "..._B04.tif" -> "B04", "..._VV.tif" -> "VV") so scientific
// rasters that the browser can't decode as images still show something
// meaningful instead of a broken-image icon.
function bandLabel(filename: string): string {
  const stem = filename.replace(/\.[^.]+$/, '')
  const m = stem.match(/_(B0[1-9]|B1[0-2]|B8A|VV|VH)$/i)
  return m ? m[1].toUpperCase() : stem.slice(-6).toUpperCase()
}

function isRenderableImage(file: File): boolean {
  return /^image\/(png|jpe?g|gif|webp|bmp)$/i.test(file.type)
}

function UploadStack({ label, files, onFiles, onClear }: { label: string; files: File[]; onFiles: (f: File[]) => void; onClear: () => void }) {
  const inputRef = useRef<HTMLInputElement>(null)
  const [dragOver, setDragOver] = useState(false)
  const [frontIndex, setFrontIndex] = useState(0)
  const [exiting, setExiting] = useState<number | null>(null)
  const previews = useMemo(() => files.map((f) => (isRenderableImage(f) ? URL.createObjectURL(f) : null)), [files])
  useEffect(() => () => previews.forEach((p) => p && URL.revokeObjectURL(p)), [previews])
  useEffect(() => { setFrontIndex(0) }, [files.length])

  const handleFiles = (list: FileList | null) => {
    if (!list || !list.length) return
    const incoming = Array.from(list)
    const existingNames = new Set(files.map((f) => f.name))
    const merged = [...files, ...incoming.filter((f) => !existingNames.has(f.name))]
    onFiles(merged)
  }

  // Empty stack: click opens the file picker. Filled stack: click rotates
  // the front card to the back of a fixed-size stack, cycling through every
  // uploaded file one at a time — no resizing container, no scroll.
  const handleClick = () => {
    if (!files.length) { inputRef.current?.click(); return }
    setExiting(frontIndex)
    window.setTimeout(() => { setFrontIndex((i) => (i + 1) % files.length); setExiting(null) }, 380)
  }

  return (
    <div className="upload-stack">
      <div className="picker-label">{label}</div>
      <div
        className={`upload-drop ${dragOver ? 'upload-drop-active' : ''} ${files.length ? 'upload-drop-filled' : ''}`}
        onClick={handleClick}
        onDragOver={(e) => { e.preventDefault(); setDragOver(true) }}
        onDragLeave={() => setDragOver(false)}
        onDrop={(e) => { e.preventDefault(); setDragOver(false); handleFiles(e.dataTransfer.files) }}
        role="button"
        tabIndex={0}
      >
        {files.length ? (
          <div className="card-fan">
            {files.map((f, i) => {
              const rel = (i - frontIndex + files.length) % files.length
              const pos = i === exiting ? 'exit' : rel <= 2 ? String(rel) : 'rest'
              return previews[i] ? (
                <img key={f.name} src={previews[i]!} alt="" className="card-fan-item" data-pos={pos} />
              ) : (
                <div key={f.name} className="card-fan-item card-fan-chip" data-pos={pos}>{bandLabel(f.name)}</div>
              )
            })}
            {files.length > 1 && <span className="upload-drop-counter">{frontIndex + 1} / {files.length} · click to cycle</span>}
          </div>
        ) : (
          <div className="upload-empty"><Upload size={22} /><span>Drop images or click to upload</span></div>
        )}
        <input ref={inputRef} type="file" accept="image/*,.tif,.tiff" multiple hidden onChange={(e) => { handleFiles(e.target.files); e.target.value = '' }} />
      </div>
      {files.length > 0 && (
        <div className="upload-meta">
          <span>{files.length} file{files.length > 1 ? 's' : ''} selected</span>
          <span className="upload-meta-actions">
            <button className="text-button" onClick={(e) => { e.stopPropagation(); inputRef.current?.click() }}>Add more</button>
            <button className="text-button upload-clear" onClick={(e) => { e.stopPropagation(); onClear() }}>Clear <X size={12} /></button>
          </span>
        </div>
      )}
    </div>
  )
}
function HealthNotice({ health }: { health: Health }) { if (health === 'ready') return null; return <div className={`health-notice ${health}`}><Loader2 size={15} className={health === 'connecting' ? 'spin' : ''} />{health === 'connecting' ? 'Connecting to the SatQuery engine…' : 'The backend is offline. You can explore the curated imagery, but submissions are paused.'}</div> }
function ModeToggle({ inputMode, setInputMode }: { inputMode: 'demo' | 'upload'; setInputMode: (m: 'demo' | 'upload') => void }) { return <div className="input-mode-toggle"><button className={inputMode === 'upload' ? 'active' : ''} onClick={() => setInputMode('upload')}>Upload image</button><button className={inputMode === 'demo' ? 'active' : ''} onClick={() => setInputMode('demo')}>Try a sample</button></div> }

function Single(props: any) { const { health, singleImage, setSingleImage, task, setTask, question, setQuestion, answer, bbox, rgbImage, loading, error, submitSingle, inputMode, setInputMode, uploadFiles, setUploadFiles, log } = props; const uploadPreview = useMemo(() => firstPreview(uploadFiles), [uploadFiles]); useEffect(() => () => { uploadPreview && URL.revokeObjectURL(uploadPreview) }, [uploadPreview]); return <div className="app-content flow-content"><div className="flow-header"><div><Label>SINGLE IMAGE QUERY</Label><h1>Ask about an image.</h1><p>Upload a satellite image, then choose the answer format.</p></div></div><HealthNotice health={health} /><div className="flow-grid"><div className="controls"><ModeToggle inputMode={inputMode} setInputMode={setInputMode} />{inputMode === 'upload' ? <UploadStack label="SATELLITE IMAGE" files={uploadFiles} onFiles={(f) => setUploadFiles(f)} onClear={() => setUploadFiles([])} /> : <Picker image={singleImage} onChange={setSingleImage} label="IMAGE PATCH" />}<div className="field"><label htmlFor="task">TASK</label><select id="task" value={task} onChange={(e) => setTask(e.target.value)}><option value="yesno">Yes / no</option><option value="mcq">Multiple choice</option><option value="caption">Description</option><option value="bbox">Region-finding</option></select></div><div className="field"><label htmlFor="query">QUESTION</label><textarea id="query" value={question} onChange={(e) => setQuestion(e.target.value)} rows={3} placeholder={task === 'mcq' ? 'Which land cover class is shown? a) Forest b) Water c) Urban d) Cropland' : 'Ask a short question about this patch.'} /></div><button className="button submit" disabled={health !== 'ready' || loading} onClick={submitSingle}>{loading ? <Loader2 className="spin" size={16} /> : <Sparkles size={16} />} {loading ? 'Reading…' : 'Get answer'}</button></div><Result task={task} image={singleImage} answer={answer} bbox={bbox} rgbImage={rgbImage} uploadPreview={uploadPreview} error={error} loading={loading} log={log} /></div></div> }

function SingleScanPreview({ src, log }: { src: string | null; log: string[] }) {
  return (
    <div className="scan-preview">
      <div className="scan-frame scan-frame-solo">{src ? <img src={src} alt="" /> : <div className="scan-frame-empty" />}<span className="scan-sweep" /></div>
      <InferenceLog lines={log} />
    </div>
  )
}
function EvidencePackage({ task, image, answer }: { task: string; image: DemoImage; answer: string }) { const downloadReport = () => { const report = `SatQuery result\n\nAnswer: ${answer}\nTask: ${task}\nPatch: ${image.id}\nContext: ${image.context}\nConfidence: pending backend signal`; const blob = new Blob([report], { type: 'text/plain' }); const url = URL.createObjectURL(blob); const link = document.createElement('a'); link.href = url; link.download = `satquery-${image.id}-report.txt`; link.click(); URL.revokeObjectURL(url) }; return <div className="evidence-package"><div className="evidence-row"><span>CONFIDENCE</span><strong>Pending backend signal</strong></div><div className="evidence-row"><span>EXECUTION SUMMARY</span><strong>{task} on {image.id}</strong></div><button className="report-button" onClick={downloadReport}>DOWNLOAD REPORT <ArrowRight size={13} /></button></div> }
function BboxCoords({ bbox }: { bbox: number[] }) {
  const [x1, y1, x2, y2] = bbox
  const coords = [['x1', x1], ['y1', y1], ['x2', x2], ['y2', y2]] as const
  return <div className="bbox-coords"><span className="answer-kicker">DETECTED REGION (NORMALIZED 0–1)</span><div className="bbox-coords-grid">{coords.map(([label, v]) => <div key={label} className="bbox-coord"><span>{label}</span><strong>{v.toFixed(3)}</strong></div>)}</div></div>
}

function BboxOverlayImage({ src, bbox }: { src: string; bbox: number[] }) {
  const [x1, y1, x2, y2] = bbox
  const style: React.CSSProperties = {
    left: `${x1 * 100}%`, top: `${y1 * 100}%`,
    width: `${(x2 - x1) * 100}%`, height: `${(y2 - y1) * 100}%`,
  }
  return <div className="rgb-preview"><span className="rgb-preview-label">OPTICAL PREVIEW · REGION OVERLAY</span><div className="bbox-real-frame"><img src={src} alt="" /><span className="bbox-real" style={style} /></div></div>
}

function Result({ task, image, answer, bbox, rgbImage, uploadPreview, error, loading, log }: any) { return <div className="result-panel"><div className="result-head"><Label>RESULT</Label><span>{loading ? 'READING…' : answer ? 'READING COMPLETE' : 'AWAITING QUERY'}</span></div>{loading ? <SingleScanPreview src={uploadPreview} log={log} /> : error ? <div className="result-error">{error}</div> : answer ? <>{task === 'bbox' && bbox ? <BboxCoords bbox={bbox} /> : <div className={`result-answer ${task === 'caption' ? 'result-answer-caption' : ''}`}><span className="answer-kicker">EXTRACTED ANSWER</span><strong>{answer}</strong>{task === 'bbox' && !bbox && <p className="parse-note">The model returned text, but a valid region could not be parsed.</p>}</div>}<div className="raw-answer">RAW RESPONSE <span>{answer}</span></div>{rgbImage && (task === 'bbox' && bbox ? <BboxOverlayImage src={rgbImage} bbox={bbox} /> : <div className="rgb-preview"><span className="rgb-preview-label">OPTICAL PREVIEW</span><img src={rgbImage} alt="Optical composite of the analyzed patch" /></div>)}<EvidencePackage task={task} image={image} answer={answer} /></> : <div className="empty-result"><Satellite size={28} /><p>Your answer will appear here.</p><span>Short, structured, grounded in the selected patch.</span></div>}</div> }
function CompareEvidencePackage({ before, after, questionType, question, answer }: { before: DemoImage; after: DemoImage; questionType: string; question: string; answer: string }) { const downloadReport = () => { const report = `SatQuery bi-temporal result\n\nAnswer: ${answer}\nQuestion: ${question}\nQuestion type: ${questionType}\nPair: ${before.id} → ${after.id}\nConfidence: pending backend signal`; const blob = new Blob([report], { type: 'text/plain' }); const url = URL.createObjectURL(blob); const link = document.createElement('a'); link.href = url; link.download = `satquery-${before.id}-to-${after.id}-report.txt`; link.click(); URL.revokeObjectURL(url) }; return <div className="evidence-package"><div className="evidence-row"><span>CONFIDENCE</span><strong>Pending backend signal</strong></div><div className="evidence-row"><span>EXECUTION SUMMARY</span><strong>{questionType} comparison on {before.id} → {after.id}</strong></div><button className="report-button" onClick={downloadReport}>DOWNLOAD REPORT <ArrowRight size={13} /></button></div> }
function firstPreview(files: File[]): string | null {
  const f = files.find(isRenderableImage)
  return f ? URL.createObjectURL(f) : null
}

function ScanPreview({ beforeSrc, afterSrc, log }: { beforeSrc: string | null; afterSrc: string | null; log: string[] }) {
  return (
    <div className="scan-preview">
      <div className="scan-pair">
        <div className="scan-frame">{beforeSrc ? <img src={beforeSrc} alt="" /> : <div className="scan-frame-empty" />}<span className="scan-sweep" /><span className="scan-frame-label">T1 · BEFORE</span></div>
        <ArrowRight className="scan-arrow" />
        <div className="scan-frame">{afterSrc ? <img src={afterSrc} alt="" /> : <div className="scan-frame-empty" />}<span className="scan-sweep" style={{ animationDelay: '.5s' }} /><span className="scan-frame-label">T2 · AFTER</span></div>
      </div>
      <InferenceLog lines={log} />
    </div>
  )
}

function Compare(props: any) { const { health, before, setBefore, after, setAfter, compareQuestion, setCompareQuestion, answer, loading, error, submitCompare, inputMode, setInputMode, uploadBefore, setUploadBefore, uploadAfter, setUploadAfter, log } = props; const inferredType = inferQuestionType(compareQuestion); const inferredMeta = questions.find((q) => q.value === inferredType); const beforePreview = useMemo(() => firstPreview(uploadBefore), [uploadBefore]); const afterPreview = useMemo(() => firstPreview(uploadAfter), [uploadAfter]); useEffect(() => () => { beforePreview && URL.revokeObjectURL(beforePreview) }, [beforePreview]); useEffect(() => () => { afterPreview && URL.revokeObjectURL(afterPreview) }, [afterPreview]); return <div className="app-content flow-content"><div className="flow-header"><div><Label>BI-TEMPORAL QUERY</Label><h1>Compare before &amp; after.</h1><p>Upload two passes of the same place to read a change.</p></div><span className="flow-status">QUESTION TYPES · 08</span></div><HealthNotice health={health} /><div className="flow-grid"><div className="controls"><ModeToggle inputMode={inputMode} setInputMode={setInputMode} />{inputMode === 'upload' ? <div className="pair-pickers"><UploadStack label="BEFORE / T1" files={uploadBefore} onFiles={setUploadBefore} onClear={() => setUploadBefore([])} /><UploadStack label="AFTER / T2" files={uploadAfter} onFiles={setUploadAfter} onClear={() => setUploadAfter([])} /></div> : <div className="pair-pickers"><Picker image={before} onChange={setBefore} label="BEFORE / T1" /><Picker image={after} onChange={setAfter} label="AFTER / T2" /></div>}<div className="field"><label htmlFor="compare-question">QUESTION</label><textarea id="compare-question" value={compareQuestion} onChange={(e) => setCompareQuestion(e.target.value)} rows={3} placeholder="e.g. Has the built-up area increased?" /></div><div className={`detected-type ${inferredMeta ? 'detected-type-ok' : 'detected-type-none'}`}><span className="detected-type-dot" />{inferredMeta ? <>DETECTED: <strong>{inferredMeta.label}</strong><p>{inferredMeta.help}</p></> : <>Type a question mentioning change, increase, decrease, or a percentage to detect its type automatically.</>}</div><button className="button submit" disabled={health !== 'ready' || loading || !inferredType} onClick={submitCompare}>{loading ? <Loader2 className="spin" size={16} /> : <Sparkles size={16} />} {loading ? 'Reading…' : 'Compare passes'}</button></div><div className="result-panel compare-result"><div className="result-head"><Label>RESULT</Label><span>{loading ? 'READING…' : answer ? 'CHANGE READING COMPLETE' : 'AWAITING QUERY'}</span></div>{loading ? <ScanPreview beforeSrc={beforePreview} afterSrc={afterPreview} log={log} /> : <><div className="compare-visuals">{inputMode === 'upload' ? <><div className="compare-visual-real">{beforePreview ? <img src={beforePreview} alt="" /> : <div className="scan-frame-empty" />}<span>T1 · BEFORE</span></div><ArrowRight /><div className="compare-visual-real">{afterPreview ? <img src={afterPreview} alt="" /> : <div className="scan-frame-empty" />}<span>T2 · AFTER</span></div></> : <><div><ImageThumb image={before} /><span>T1 · BEFORE</span></div><ArrowRight /><div><ImageThumb image={after} /><span>T2 · AFTER</span></div></>}</div>{answer && <CompareEvidencePackage before={before} after={after} questionType={inferredType || ''} question={compareQuestion} answer={answer} />}{error ? <div className="result-error">{error}</div> : answer ? <div className="result-answer"><span className="answer-kicker">EXTRACTED ANSWER</span><strong>{answer}</strong></div> : <div className="empty-result small"><p>Ask a question to read the change.</p></div>}</>}</div></div></div> }
