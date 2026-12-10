import { act, fireEvent, render, screen, waitFor } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { vi, test, expect } from 'vitest'
import { Convert } from './Convert'
import type { ConversionResult, Job } from './types'

const response = (value: unknown, status = 200) => new Response(JSON.stringify(value), { status, headers: { 'Content-Type': 'application/json' } })

class FakeStream extends EventTarget {
  static instances: FakeStream[] = []
  onopen: (() => void) | null = null
  onerror: (() => void) | null = null
  closed = false
  constructor(public url: string) { super(); FakeStream.instances.push(this) }
  close() { this.closed = true }
  emit(type: string, data: unknown, id: number) { this.dispatchEvent(new MessageEvent(type, { data: JSON.stringify(data), lastEventId: String(id) })) }
}
function streams() { FakeStream.instances = []; vi.stubGlobal('EventSource', FakeStream) }

const result: ConversionResult = {
  conversion_id: '5f0c3a8e-1d2b-4c5d-9e8f-0a1b2c3d4e5f', filename: 'paper.docx', format: 'ieee',
  verdict: 'PASS', stop_reason: 'passed', best_attempt: 2, compiled: true, content_coverage: 1, extra_word_ratio: 0,
  parts: 4, model_calls: 5, wall_clock_seconds: 32.4, issues: [], has_pdf: true, reader_warnings: [],
  tex: '\\documentclass[conference]{IEEEtran}\n\\begin{document}\n\\end{document}',
  attempts: [
    { number: 1, verdict: 'FAIL', compiled: false, coverage: 0, extra_ratio: 0, categories: ['LATEX_COMPILE_ERROR'], chunks_written: [0, 1, 2, 3], model_calls: 4, compile_seconds: 0.3,
      problems: ['part 1: [LATEX_COMPILE_ERROR] Misplaced alignment tab character &.'] },
    { number: 2, verdict: 'PASS', compiled: true, coverage: 1, extra_ratio: 0, categories: [], chunks_written: [0], model_calls: 5, compile_seconds: 0.8, problems: [] },
  ],
}
const docx = (name = 'paper.docx') => new File([new Uint8Array([0x50, 0x4b, 0x03, 0x04, 1, 2, 3])], name)

test('uploads the document as base64 with the chosen format, authors and model', async () => {
  const user = userEvent.setup()
  const onJob = vi.fn()
  const fetch = vi.fn().mockResolvedValue(response({ job_id: 'c1', kind: 'convert', status: 'queued' }, 202))
  vi.stubGlobal('fetch', fetch)
  render(<Convert jobId="" onJob={onJob} />)

  await user.upload(screen.getByLabelText('Document (.docx or .pdf)'), docx())
  await user.click(screen.getByRole('button', { name: 'IEEE conference paper' }))
  await user.type(screen.getByLabelText(/Authors/), 'Mehbur Rahman\nMd Al Amin Anick\n\nTesha Akter')
  await user.click(screen.getByRole('button', { name: /Start conversion/ }))

  await waitFor(() => expect(onJob).toHaveBeenCalledWith('c1'))
  expect(fetch.mock.calls[0][0]).toBe('/api/conversions')
  const body = JSON.parse(fetch.mock.calls[0][1].body)
  expect(body).toMatchObject({ filename: 'paper.docx', format: 'ieee', mode: 'hybrid', model: 'auto',
    authors: ['Mehbur Rahman', 'Md Al Amin Anick', 'Tesha Akter'] })
  expect(atob(body.document_base64).charCodeAt(0)).toBe(0x50)
  expect(body).not.toHaveProperty('seed')
  expect(body).not.toHaveProperty('max_attempts')            // empty: chosen per part
})

test('non-Word files and a missing file never reach the API', async () => {
  const user = userEvent.setup()
  const fetch = vi.fn()
  vi.stubGlobal('fetch', fetch)
  render(<Convert jobId="" onJob={vi.fn()} />)

  await user.click(screen.getByRole('button', { name: /Start conversion/ }))
  expect(screen.getByRole('alert')).toHaveTextContent('Choose a .docx or .pdf file')
  fireEvent.change(screen.getByLabelText('Document (.docx or .pdf)'), { target: { files: [docx('notes.txt')] } })
  await user.click(screen.getByRole('button', { name: /Start conversion/ }))
  expect(screen.getByRole('alert')).toHaveTextContent('Only Word .docx and PDF files')
  expect(fetch).not.toHaveBeenCalled()
})

test('live progress messages appear while the conversion runs', async () => {
  streams()
  const running: Job = { job_id: 'c1', kind: 'convert', status: 'running', resource_id: null, result: null, error: null }
  vi.stubGlobal('fetch', vi.fn().mockResolvedValue(response(running)))
  render(<Convert jobId="c1" onJob={vi.fn()} />)
  await waitFor(() => expect(FakeStream.instances).toHaveLength(1))

  act(() => FakeStream.instances[0].emit('progress', { message: 'attempt 1: writing part 1/4' }, 3))
  expect(await screen.findAllByText('attempt 1: writing part 1/4')).not.toHaveLength(0)
  act(() => FakeStream.instances[0].emit('progress', { message: 'attempt 1: compiling' }, 4))
  expect(screen.getByRole('status')).toHaveTextContent('attempt 1: compiling')
})

test('a finished conversion shows the verdict, attempts, downloads, PDF preview and source', async () => {
  streams()
  const done = { job_id: 'c1', kind: 'convert', status: 'completed', resource_id: null, error: null, result,
    request: { filename: 'paper.docx', format: 'ieee', model: 'qwen2.5-coder:7b', authors: ['Mehbur Rahman'], max_attempts: 3 } }
  vi.stubGlobal('fetch', vi.fn().mockResolvedValue(response(done)))
  render(<Convert jobId="c1" onJob={vi.fn()} />)

  expect(await screen.findByText('Conversion verified')).toBeInTheDocument()
  expect(screen.getByRole('status')).toHaveTextContent('5 model calls · 32.4s')
  expect(screen.getByRole('status')).not.toHaveTextContent('Preparing')
  expect(screen.getByText('paper.docx')).toBeInTheDocument()
  expect(screen.getByText('Mehbur Rahman')).toBeInTheDocument()
  const base = `/api/conversions/${result.conversion_id}`
  expect(screen.getByRole('link', { name: /Download .zip/ })).toHaveAttribute('href', `${base}/download`)
  expect(screen.getByRole('link', { name: /Open PDF/ })).toHaveAttribute('href', `${base}/main.pdf`)
  expect(screen.getByTitle('Compiled PDF preview')).toHaveAttribute('src', `${base}/main.pdf`)
  expect(screen.getByText(/Attempt 1 · model wrote parts 1, 2, 3, 4 · did not compile/)).toBeInTheDocument()
  expect(screen.getByText(/Attempt 2 · model repaired part 1 · 100% content/)).toBeInTheDocument()
  expect(screen.getByText(/Misplaced alignment tab character/)).toBeInTheDocument()
  expect(screen.getByLabelText('LaTeX source · main.tex')).toHaveTextContent('IEEEtran')
  expect(screen.queryByRole('button', { name: /Start conversion/ })).not.toBeInTheDocument()
})

test('a failed conversion keeps the best attempt and lists remaining problems without a PDF link', async () => {
  streams()
  const failed: ConversionResult = { ...result, verdict: 'FAIL', stop_reason: 'attempt_limit', has_pdf: false, compiled: false,
    issues: [{ category: 'LATEX_COMPILE_ERROR', message: 'Undefined control sequence.', part: 2, blocking: true }] }
  vi.stubGlobal('fetch', vi.fn().mockResolvedValue(response({ job_id: 'c1', kind: 'convert', status: 'completed', resource_id: null, error: null, result: failed })))
  render(<Convert jobId="c1" onJob={vi.fn()} />)

  expect(await screen.findByText('Finished with problems')).toBeInTheDocument()
  expect(screen.getByText('Undefined control sequence.')).toBeInTheDocument()
  expect(screen.getByText(/Part 2 · LATEX_COMPILE_ERROR/)).toBeInTheDocument()
  expect(screen.getByText(/Attempt budget used; best attempt kept/)).toBeInTheDocument()
  expect(screen.queryByRole('link', { name: /Open PDF/ })).not.toBeInTheDocument()
  expect(screen.queryByTitle('Compiled PDF preview')).not.toBeInTheDocument()
})

test('a result that needed the rule-based fallback says which parts and asks for a review', async () => {
  streams()
  const partial: ConversionResult = { ...result, verdict: 'REVIEW', stop_reason: 'fallback_used', parts: 10, fallback_parts: [2],
    attempts: [...result.attempts, { number: 3, verdict: 'REVIEW', compiled: true, coverage: 1, extra_ratio: 0, categories: [],
      chunks_written: [1], model_calls: 5, compile_seconds: 0.5, problems: [], fallback: true }] }
  vi.stubGlobal('fetch', vi.fn().mockResolvedValue(response({ job_id: 'c1', kind: 'convert', status: 'completed', resource_id: null, error: null, result: partial })))
  render(<Convert jobId="c1" onJob={vi.fn()} />)

  expect(await screen.findByText('Converted; review suggested')).toBeInTheDocument()
  expect(screen.getByText(/Part 2 of 10 could not be converted correctly by the model/)).toBeInTheDocument()
  expect(screen.getByText(/Attempt 3 · rule-based fallback for part 2/)).toBeInTheDocument()
  expect(screen.getByText(/Parts the model could not fix were converted by rule/)).toBeInTheDocument()
})

test('the AI-for-every-part method is sent when chosen', async () => {
  const user = userEvent.setup()
  const fetch = vi.fn().mockResolvedValue(response({ job_id: 'c2', kind: 'convert', status: 'queued' }, 202))
  vi.stubGlobal('fetch', fetch)
  render(<Convert jobId="" onJob={vi.fn()} />)
  await user.upload(screen.getByLabelText('Document (.docx or .pdf)'), docx())
  await user.selectOptions(screen.getByLabelText('Conversion method'), 'model')
  expect(screen.getByText(/Much slower/)).toBeInTheDocument()
  await user.click(screen.getByRole('button', { name: /Start conversion/ }))
  await waitFor(() => expect(fetch).toHaveBeenCalled())
  expect(JSON.parse(fetch.mock.calls[0][1].body).mode).toBe('model')
})

test('a rules-only conversion says no model was needed and still shows the checks', async () => {
  streams()
  const rules: ConversionResult = { ...result, verdict: 'PASS', parts: 10, model_calls: 0, rule_parts: [1, 2, 3, 4, 5, 6, 7, 8, 9, 10], mode: 'hybrid',
    attempts: [{ number: 1, verdict: 'PASS', compiled: true, coverage: 1, extra_ratio: 0, categories: [], chunks_written: [], model_calls: 0, compile_seconds: 0.4, problems: [] }] }
  vi.stubGlobal('fetch', vi.fn().mockResolvedValue(response({ job_id: 'c1', kind: 'convert', status: 'completed', resource_id: null, error: null, result: rules,
    request: { filename: 'paper.docx', format: 'ieee', mode: 'hybrid', model: 'qwen2.5-coder:7b' } })))
  render(<Convert jobId="c1" onJob={vi.fn()} />)

  expect(await screen.findByText('Conversion verified')).toBeInTheDocument()
  expect(screen.getByText(/All 10 parts contain only text, headings, lists or code/)).toBeInTheDocument()
  expect(screen.getByText(/Attempt 1 · checked the rule-based conversion · 100% content/)).toBeInTheDocument()
  expect(screen.getByText('Fast: rules + AI where needed')).toBeInTheDocument()
})

test('a conversion shows the model for each part, any switch and the chosen budget', async () => {
  streams()
  const routed: ConversionResult = { ...result, parts: 3, rule_parts: [1, 3],
    model_route: [{ kind: 'selected', model: 'qwen2.5-coder:7b', reason: 'faster model: contains only 1 table', part: 2 },
                  { kind: 'escalated', model: 'qwen2.5-coder:14b', reason: "the faster model's attempt failed the checks", part: 2 }],
    budget_plan: [{ part: 2, attempts: 2, reason: 'contains only 1 table: 2 attempts' }],
    attempts: [{ ...result.attempts[0], chunks_written: [1], models: { '2': 'qwen2.5-coder:7b' } },
               { ...result.attempts[1], chunks_written: [1], models: { '2': 'qwen2.5-coder:14b' } }] }
  vi.stubGlobal('fetch', vi.fn().mockResolvedValue(response({ job_id: 'c1', kind: 'convert', status: 'completed', resource_id: null, error: null, result: routed })))
  render(<Convert jobId="c1" onJob={vi.fn()} />)

  const route = await screen.findByLabelText('Model choice')
  expect(route).toHaveTextContent('Part 2: qwen2.5-coder:7b')
  expect(route).toHaveTextContent('Part 2: switched to qwen2.5-coder:14b')
  expect(screen.getByText(/Attempt budget: part 2: contains only 1 table: 2 attempts/)).toBeInTheDocument()
  expect(screen.getByText(/Attempt 2 · model repaired part 2 \(qwen2.5-coder:14b\)/)).toBeInTheDocument()
})

test('a PDF is uploaded as is and its equation checks are reported', async () => {
  const user = userEvent.setup()
  const onJob = vi.fn()
  const fetch = vi.fn().mockResolvedValue(response({ job_id: 'c3', kind: 'convert', status: 'queued' }, 202))
  vi.stubGlobal('fetch', fetch)
  const { unmount } = render(<Convert jobId="" onJob={onJob} />)
  const pdf = new File([new Uint8Array([0x25, 0x50, 0x44, 0x46, 0x2d])], 'paper.pdf', { type: 'application/pdf' })
  await user.upload(screen.getByLabelText('Document (.docx or .pdf)'), pdf)
  await user.click(screen.getByRole('button', { name: /Start conversion/ }))
  await waitFor(() => expect(onJob).toHaveBeenCalledWith('c3'))
  const body = JSON.parse(fetch.mock.calls[0][1].body)
  expect(body.filename).toBe('paper.pdf')
  expect(atob(body.document_base64).slice(0, 4)).toBe('%PDF')
  unmount()

  streams()
  const fromPdf: ConversionResult = { ...result, filename: 'paper.pdf', source_type: 'pdf',
    equation_checks: { equations: 5, verified: 5, repaired: 1, unverified: [] } }
  vi.stubGlobal('fetch', vi.fn().mockResolvedValue(response({ job_id: 'c3', kind: 'convert', status: 'completed', resource_id: null, error: null, result: fromPdf })))
  render(<Convert jobId="c3" onJob={vi.fn()} />)
  expect(await screen.findByText(/Equations rebuilt from the PDF: 5 of 5 print exactly the PDF's symbols when compiled \(1 repaired by the model\)/)).toBeInTheDocument()
})

test('after a conversion finishes, "Convert another document" opens an empty form without a reload', async () => {
  streams()
  const done = { job_id: 'c1', kind: 'convert', status: 'completed', resource_id: null, error: null, result,
    request: { filename: 'paper.docx', format: 'ieee', model: 'qwen2.5-coder:7b', authors: [], max_attempts: 3 } }
  vi.stubGlobal('fetch', vi.fn().mockResolvedValue(response(done)))
  vi.stubGlobal('scrollTo', vi.fn())
  const onJob = vi.fn()
  const view = render(<Convert jobId="c1" onJob={onJob} />)
  await userEvent.click(await screen.findByRole('button', { name: /Convert another document/ }))
  expect(onJob).toHaveBeenCalledWith('')
  view.rerender(<Convert jobId="" onJob={onJob} />)
  expect(screen.getByRole('button', { name: /Start conversion/ })).toBeEnabled()
  expect((screen.getByLabelText('Document (.docx or .pdf)') as HTMLInputElement).files).toHaveLength(0)
})
