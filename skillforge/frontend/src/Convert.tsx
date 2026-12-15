import { useState } from 'react'
import { ArrowRight, Check, Circle, Download, FileText, LoaderCircle, Play, Plus, ExternalLink } from 'lucide-react'
import { message, pathId, request } from './api'
import { Code, ErrorBox, Status, StopButton, duration } from './components'
import { terminal, useJob } from './useJob'
import type { ConversionFormat, ConversionMode, ConversionResult, ConvertInput, Job } from './types'
import { DEFAULT_GENERATOR, GENERATOR_MODELS } from './demoProblems'

const MAX_BYTES = 15 * 1024 * 1024
const formats: Record<ConversionFormat, string> = { article: 'Standard article', ieee: 'IEEE conference paper' }
const modes: Record<ConversionMode, { label: string; note: string }> = {
  hybrid: { label: 'Fast: rules + AI where needed', note: 'Text, headings, lists and code are converted by exact rules in seconds; only parts with tables, equations or figures go to the model.' },
  model: { label: 'AI for every part', note: 'The model converts every part. Much slower (can take 30 minutes or more on a 16 GB Mac); useful for experiments.' },
}
const plural = (items: number[]) => `part${items.length === 1 ? '' : 's'} ${items.join(', ')}`
const stopReasons: Record<string, string> = {
  passed: 'All checks passed',
  attempt_limit: 'Attempt budget used; best attempt kept',
  review_required: 'Passed hard checks; needs a quick review',
  no_repairable_part: 'Remaining problems are in the template text, not a model-written part',
  fallback_used: 'Parts the model could not fix were converted by rule',
}
const percent = (value: number) => `${(value * 100).toFixed(value === 1 ? 0 : 1)}%`

async function toBase64(file: File) {
  const bytes = new Uint8Array(await file.arrayBuffer())
  let binary = ''
  for (let i = 0; i < bytes.length; i += 0x8000) binary += String.fromCharCode(...bytes.subarray(i, i + 0x8000))
  return btoa(binary)
}

export function Convert({ jobId, onJob }: { jobId: string; onJob: (id: string) => void }) {
  const [file, setFile] = useState<File | null>(null)
  const [format, setFormat] = useState<ConversionFormat>('article')
  const [mode, setMode] = useState<ConversionMode>('hybrid')
  const [authors, setAuthors] = useState('')
  const [model, setModel] = useState(DEFAULT_GENERATOR)
  const [budget, setBudget] = useState('')
  const [seed, setSeed] = useState('')
  const [context, setContext] = useState('8192')
  const [submitting, setSubmitting] = useState(false)
  const [error, setError] = useState('')
  const progress = useJob<ConversionResult>(jobId)
  const result = progress.result
  const busy = submitting || (!!jobId && !terminal(progress.status))
  const submitted = progress.request as Partial<ConvertInput> | undefined

  // Back to an empty upload form for the next document; output and run settings are kept.
  function startNew() {
    setFile(null); setAuthors(''); setError('')
    onJob('')
    window.scrollTo({ top: 0 })
  }

  async function submit(event: React.FormEvent) {
    event.preventDefault()
    if (busy) return
    setError('')
    if (!file) { setError('Choose a .docx or .pdf file to convert.'); return }
    if (!/\.(docx|pdf)$/i.test(file.name)) { setError('Only Word .docx and PDF files are supported. Save older .doc files as .docx first.'); return }
    if (file.size > MAX_BYTES) { setError('The document is larger than 15 MB.'); return }
    setSubmitting(true)
    try {
      const body: ConvertInput = {
        filename: file.name, document_base64: await toBase64(file), format, mode, model: model.trim(),
        context_window: Number(context),
      }
      const names = authors.split('\n').map(name => name.trim()).filter(Boolean)
      if (names.length) body.authors = names
      if (seed.trim()) body.seed = Number(seed)
      if (budget.trim()) body.max_attempts = Number(budget)
      const job = await request<Job>('/conversions', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) })
      onJob(job.job_id)
    } catch (caught) { setError(message(caught)) } finally { setSubmitting(false) }
  }

  const files = result ? `/api/conversions/${pathId(result.conversion_id)}` : ''
  return <>
    <div className="page-heading"><div><p className="eyebrow">DOCUMENT WORKSPACE</p><h1>Convert to LaTeX</h1><p>Turn a Word document or a PDF into LaTeX. Every result is compiled and checked against the original text.</p></div>
      {jobId && <button className="button secondary" disabled={busy && !progress.connectionError} onClick={startNew}><Plus size={16} />New conversion</button>}</div>
    <div className="solve-grid">
      <section className="panel input-panel"><div className="panel-heading"><span className="step-number">01</span><h2>{jobId ? 'Submitted document' : 'The document'}</h2></div>
        {jobId ? <div className="submitted-summary">
          {submitted ? <>
            <p className="problem-text">{submitted.filename || 'Saved conversion'}</p>
            <div className="tags"><span>{formats[submitted.format as ConversionFormat] || submitted.format}</span></div>
            <dl className="submitted-settings">
              <div><dt>Generator</dt><dd>{submitted.model || DEFAULT_GENERATOR}</dd></div>
              <div><dt>Method</dt><dd>{modes[(submitted.mode as ConversionMode) || 'hybrid'].label}</dd></div>
              <div><dt>Authors</dt><dd>{submitted.authors?.length ? submitted.authors.join(', ') : 'From the document'}</dd></div>
              <div><dt>Attempt budget</dt><dd>{submitted.max_attempts ?? 'Chosen per part'}</dd></div>
            </dl>
          </> : <p className="muted">{terminal(progress.status) ? 'Request details are not available.' : 'Loading submitted settings…'}</p>}
          <p className="form-note">You can leave this page and reopen the job link to follow its progress.</p>
        </div> : <form onSubmit={submit}>
          <fieldset disabled={busy}>
            <label className="field">Document (.docx or .pdf)<input type="file" aria-label="Document (.docx or .pdf)" aria-describedby="docx-hint" accept=".docx,.pdf,application/vnd.openxmlformats-officedocument.wordprocessingml.document,application/pdf" onChange={e => setFile(e.target.files?.[0] ?? null)} /><small id="docx-hint">{file ? `${file.name} · ${(file.size / 1024).toFixed(0)} KB` : 'Headings, lists, tables, equations, images, captions and references are kept. PDFs need selectable text (not scans).'}</small></label>
            <div className="field">Output format
              <div className="segmented" role="group" aria-label="Output format">{(Object.keys(formats) as ConversionFormat[]).map(key =>
                <button key={key} type="button" className={format === key ? 'selected' : ''} aria-pressed={format === key} onClick={() => setFormat(key)}>{formats[key]}</button>)}</div>
              <small>{format === 'ieee' ? 'IEEEtran two-column conference template with IEEE author blocks, keywords and references.' : 'Single-column article with title, abstract, sections and references.'}</small></div>
            <label className="field">Authors <span className="optional">optional</span><textarea value={authors} onChange={e => setAuthors(e.target.value)} rows={3} placeholder={'One name per line, in order'} /><small>Leave empty to use the author lines found in the document.</small></label>
            <label className="field">Generator model<select value={GENERATOR_MODELS.some(item => item.name === model) ? model : ''} onChange={e => setModel(e.target.value)}>{GENERATOR_MODELS.map(item => <option key={item.name} value={item.name}>{item.name}</option>)}<option value="">Other installed model…</option></select>{!GENERATOR_MODELS.some(item => item.name === model) && <input required maxLength={200} aria-label="Other model" value={model} onChange={e => setModel(e.target.value)} spellCheck={false} />}</label>
            <label className="field">Conversion method<select aria-label="Conversion method" value={mode} onChange={e => setMode(e.target.value as ConversionMode)}>{(Object.keys(modes) as ConversionMode[]).map(key => <option key={key} value={key}>{modes[key].label}</option>)}</select><small>{modes[mode].note}</small></label>
            <details className="advanced"><summary>Run settings</summary>
              <div className="two-fields"><label className="field">Attempts per part <span className="optional">optional</span><input type="number" min={1} max={10} step={1} value={budget} onChange={e => setBudget(e.target.value)} placeholder="Automatic" /><small>Leave empty: 2 for simple parts, 3 for parts with many equations or large tables.</small></label>
                <label className="field">Seed <span className="optional">optional</span><input type="number" min={0} max={Number.MAX_SAFE_INTEGER} step={1} value={seed} onChange={e => setSeed(e.target.value)} placeholder="e.g. 42" /></label></div>
              <label className="field">Model context (tokens)<input required type="number" min={1024} max={32768} value={context} onChange={e => setContext(e.target.value)} /></label>
            </details>
          </fieldset>
          {error && <ErrorBox>{error}</ErrorBox>}
          <button className="button primary solve-button" disabled={busy} type="submit">{busy ? <LoaderCircle size={17} className="spin" /> : <Play size={16} />}{submitting ? 'Uploading…' : busy ? 'Conversion in progress' : 'Start conversion'}{!busy && <ArrowRight size={16} className="ml-auto" />}</button>
          <p className="form-note">Runs locally through Ollama and compiles with Tectonic. The document stays on this computer.</p>
        </form>}
      </section>
      <div className="output-column">
        <section className="panel progress-panel"><div className="panel-heading"><span className="step-number">02</span><h2>Live progress</h2>{jobId && !terminal(progress.status) && <StopButton jobId={jobId} stopping={progress.stopping} />}{jobId && <Status value={result ? result.verdict.toLowerCase() : progress.status === 'cancelled' ? 'stopped' : progress.status || 'connecting'} />}</div>
          {!jobId ? <div className="empty-progress"><div className="empty-icon"><FileText size={29} strokeWidth={1.5} /></div><h3>Ready when you are</h3><p>Each part is written, compiled, checked<br />against your document and repaired if needed.</p><div className="pipeline-preview"><span>Write</span><ArrowRight size={13} /><span>Compile</span><ArrowRight size={13} /><span>Check</span><ArrowRight size={13} /><span>Repair</span></div></div> : <>
            <div className="live-state" role="status">{terminal(progress.status) ? result?.verdict === 'PASS' ? <Check size={22} /> : <Circle size={22} /> : <LoaderCircle className="spin" size={22} />}<div><strong>{
              result ? result.verdict === 'PASS' ? 'Conversion verified' : result.verdict === 'REVIEW' ? 'Converted; review suggested' : 'Finished with problems'
                : progress.status === 'failed' ? 'Conversion could not run' : progress.status === 'interrupted' ? 'Conversion interrupted' : progress.status === 'cancelled' ? 'Stopped by you' : progress.stopping ? 'Stopping after the current step…'
                : progress.status === 'queued' || !progress.status ? 'Waiting for the model worker' : 'Converting'}</strong>
              <p>{result ? `${result.model_calls} model calls · ${duration(result.wall_clock_seconds)}`
                : progress.error ? 'See the message below.' : progress.messages.at(-1) || (progress.status === 'queued' ? 'Another job may be running.' : 'Preparing…')}</p></div></div>
            {progress.connectionError && <ErrorBox>{progress.connectionError}</ErrorBox>}
            {progress.error && <ErrorBox>{progress.error}</ErrorBox>}
            {progress.messages.length > 0 && <details className="advanced activity" open={!terminal(progress.status)}><summary>Activity ({progress.messages.length})</summary>
              <ol className="activity-log">{progress.messages.map((line, i) => <li key={i}>{line}</li>)}</ol></details>}
          </>}
        </section>
        {result ? <section className="panel result-panel">
          <div className="section-heading"><div><p className="eyebrow">CHECKED AGAINST THE SOURCE</p><h3>Verdict & evidence</h3></div><Status value={result.verdict.toLowerCase()} /></div>
          <div className="grade-grid">
            <div><span>Compiled</span><strong>{result.compiled ? 'Yes' : 'No'}</strong></div>
            <div><span>Content found</span><strong>{result.compiled ? percent(result.content_coverage) : '—'}</strong></div>
            <div><span>Invented words</span><strong>{result.compiled ? percent(result.extra_word_ratio) : '—'}</strong></div>
            <div><span>Model calls</span><strong>{result.model_calls}<small> · {duration(result.wall_clock_seconds)}</small></strong></div>
          </div>
          <p className="gate-note"><span className={`gate-dot ${result.verdict === 'PASS' ? 'good' : 'bad'}`} />Best of {result.attempts.length} attempt{result.attempts.length === 1 ? '' : 's'} (attempt {result.best_attempt}) · {stopReasons[result.stop_reason] || result.stop_reason}</p>
          <div className="download-row">
            <a className="button primary" href={`${files}/download`} download><Download size={16} />Download .zip</a>
            <a className="button secondary" href={`${files}/main.tex`} download>main.tex</a>
            {result.has_pdf && <a className="button secondary" href={`${files}/main.pdf`} target="_blank" rel="noreferrer">Open PDF<ExternalLink size={14} /></a>}
          </div>
          {!!result.model_route?.length && <ul className="route-list" aria-label="Model choice">{result.model_route.map((step, i) => <li key={i}><strong>Part {step.part}: {step.kind === 'escalated' ? `switched to ${step.model}` : step.model}</strong><small>{step.reason}</small></li>)}</ul>}
          {!!result.budget_plan?.length && <p className="form-note">Attempt budget: {result.budget_plan.map(p => `part ${p.part}: ${p.reason}`).join('; ')}.</p>}
          {!!result.rule_parts?.length && <p className="form-note">{result.rule_parts.length === result.parts ? `All ${result.parts} parts contain only text, headings, lists or code, so they were converted by exact rules without the model, and checked like every other result.` : `Converted by exact rules: ${plural(result.rule_parts)} of ${result.parts} (only text, headings, lists or code). The model handled the parts with tables, equations or figures.`}</p>}
          {!!result.fallback_parts?.length && <p className="notice">Part{result.fallback_parts.length === 1 ? '' : 's'} {result.fallback_parts.join(', ')} of {result.parts} could not be converted correctly by the model and {result.fallback_parts.length === 1 ? 'was' : 'were'} converted by fixed rules instead: all text is kept, but check {result.fallback_parts.length === 1 ? 'its' : 'their'} formatting.</p>}
          {!!result.equation_checks?.equations && <p className="form-note">Equations rebuilt from the PDF: {result.equation_checks.verified} of {result.equation_checks.equations} print exactly the PDF's symbols when compiled{result.equation_checks.repaired ? ` (${result.equation_checks.repaired} repaired by the model)` : ''}.</p>}
          {result.reader_warnings.length > 0 && <p className="notice">{result.reader_warnings.join(' ')}</p>}
          {result.issues.length > 0 && <ul className="reason-list" aria-label="Remaining problems">{result.issues.map((issue, i) => <li key={i}><ArrowRight size={15} /><div><strong>{issue.message}</strong><small>{issue.part ? `Part ${issue.part} · ` : ''}{issue.category}{issue.blocking ? '' : ' · advisory'}</small></div></li>)}</ul>}
          <h4>Attempts</h4>
          <ol className="attempt-progress">{result.attempts.map(attempt => <li key={attempt.number}><span>Attempt {attempt.number} · {!attempt.chunks_written.length ? 'checked the rule-based conversion' : `${attempt.fallback ? 'rule-based fallback for' : attempt.number === 1 ? 'model wrote' : 'model repaired'} ${plural(attempt.chunks_written.map(i => i + 1))}${attempt.models && Object.keys(attempt.models).length ? ` (${Array.from(new Set(Object.values(attempt.models))).join(', ')})` : ''}`}{attempt.compiled ? ` · ${percent(attempt.coverage)} content` : ' · did not compile'}</span><Status value={attempt.verdict.toLowerCase()} />
            {attempt.problems.length > 0 && <details><summary>What the checks found</summary><ul>{attempt.problems.map((line, i) => <li key={i}>{line}</li>)}</ul></details>}</li>)}</ol>
          {result.has_pdf && <iframe className="pdf-preview" title="Compiled PDF preview" src={`${files}/main.pdf`} />}
          <Code key={result.conversion_id} code={result.tex} title="LaTeX source · main.tex" />
          <button type="button" className="button primary next-task" onClick={startNew}><Plus size={16} />Convert another document</button>
        </section> : <div className="quiet-note"><FileText size={18} /><p>The LaTeX source, compiled PDF and check results will appear here.</p></div>}
      </div>
    </div>
  </>
}
