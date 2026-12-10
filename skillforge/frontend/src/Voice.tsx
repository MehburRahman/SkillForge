import { useEffect, useRef, useState } from 'react'
import { LoaderCircle, Mic, Square } from 'lucide-react'
import { message, request } from './api'

type State = 'idle' | 'recording' | 'transcribing'

// Records a spoken problem in the browser; the API transcribes it on this machine (Whisper).
export function VoiceInput({ onText, disabled = false }: { onText: (text: string) => void; disabled?: boolean }) {
  const [state, setState] = useState<State>('idle')
  const [seconds, setSeconds] = useState(0)
  const [error, setError] = useState('')
  const recorder = useRef<MediaRecorder | null>(null)
  const timer = useRef<number | undefined>(undefined)
  const supported = typeof navigator !== 'undefined' && !!navigator.mediaDevices?.getUserMedia && typeof MediaRecorder !== 'undefined'

  useEffect(() => () => {                       // leaving the page stops the microphone
    window.clearInterval(timer.current)
    if (recorder.current?.state === 'recording') recorder.current.stop()
  }, [])

  async function start() {
    setError('')
    let stream: MediaStream
    try {
      stream = await navigator.mediaDevices.getUserMedia({ audio: true })
    } catch {
      setError('Microphone access was blocked. Allow it in the browser’s site settings, then try again.')
      return
    }
    const chunks: Blob[] = []
    const media = new MediaRecorder(stream)
    media.ondataavailable = event => { if (event.data.size) chunks.push(event.data) }
    media.onstop = async () => {
      stream.getTracks().forEach(track => track.stop())
      window.clearInterval(timer.current)
      const audio = new Blob(chunks, { type: media.mimeType || 'audio/webm' })
      setState('transcribing')
      try {
        const result = await request<{ text: string }>('/transcriptions', {
          method: 'POST', headers: { 'Content-Type': audio.type || 'application/octet-stream' }, body: audio })
        onText(result.text)
      } catch (failure) { setError(message(failure)) }
      finally { setState('idle') }
    }
    recorder.current = media
    media.start()
    setSeconds(0)
    timer.current = window.setInterval(() => setSeconds(value => value + 1), 1000)
    setState('recording')
  }

  if (!supported) return <small className="voice-note">Voice input needs a browser with microphone recording.</small>
  const clock = `${Math.floor(seconds / 60)}:${String(seconds % 60).padStart(2, '0')}`
  return <div className="voice-input">
    {state === 'recording'
      ? <button type="button" className="button secondary recording" onClick={() => recorder.current?.stop()}><Square size={14} />Stop recording · {clock}</button>
      : <button type="button" className="button secondary" disabled={disabled || state === 'transcribing'} onClick={start}>
          {state === 'transcribing' ? <><LoaderCircle size={15} className="spin" />Transcribing…</> : <><Mic size={15} />Speak the problem</>}
        </button>}
    <small>{error || 'Speech is turned into text on this computer; edit the text before solving.'}</small>
  </div>
}
