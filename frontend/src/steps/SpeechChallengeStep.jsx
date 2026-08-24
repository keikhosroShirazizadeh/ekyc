import { useEffect, useRef, useState } from 'react'
import CameraFrame from '../components/CameraFrame.jsx'
import StepShell from '../components/StepShell.jsx'

export default function SpeechChallengeStep({ step, submit, retry, busy, reasons }) {
  const cam = useRef(null)
  const [error, setError] = useState(null)
  const [recording, setRecording] = useState(false)
  const [elapsed, setElapsed] = useState(0)
  const [left, setLeft] = useState(ttlLeft(step.params))

  const min = step.params?.min_duration ?? 2.5
  const max = step.params?.max_duration ?? 15

  useEffect(() => {
    const t = setInterval(() => setLeft(ttlLeft(step.params)), 1000)
    return () => clearInterval(t)
  }, [step.params])

  useEffect(() => {
    if (!recording) return
    const t = setInterval(() => setElapsed(e => e + 0.1), 100)
    return () => clearInterval(t)
  }, [recording])

  useEffect(() => {
    if (recording && elapsed >= max) stop()
  }, [elapsed, recording]) // eslint-disable-line react-hooks/exhaustive-deps

  function start() {
    setElapsed(0)
    setRecording(true)
    cam.current.startRecording()
  }

  async function stop() {
    const clip = await cam.current.stopRecording()
    setRecording(false)
    await submit({ files: { video: clip } })
  }

  const expired = left <= 0

  return (
    <StepShell step={step} error={error} reasons={reasons}
               hints={['با صدای رسا و در محیط کم‌سروصدا بخوانید',
                       'عدد داخل جمله برای همین نشست ساخته شده است']}>
      <div className="sentence">
        {step.params?.sentence}
        <span className="ttl">
          {expired ? 'مهلت تمام شد' : `مهلت باقی‌مانده: ${fa(left)} ثانیه`}
        </span>
      </div>

      <CameraFrame ref={cam} audio onError={setError}>
        {recording && <div className="rec"><i />{fa(elapsed.toFixed(1))} ثانیه</div>}
      </CameraFrame>

      <div className="actions">
        {expired ? (
          <button className="primary" onClick={retry} disabled={busy}>گرفتن جمله جدید</button>
        ) : !recording ? (
          <button className="primary" onClick={start} disabled={busy}>
            {busy ? 'در حال بررسی…' : 'شروع ضبط'}
          </button>
        ) : (
          <button className="primary" onClick={stop} disabled={elapsed < min}>
            {elapsed < min ? `${fa(Math.ceil(min - elapsed))} ثانیه دیگر…` : 'پایان و ارسال'}
          </button>
        )}
      </div>
    </StepShell>
  )
}

const fa = v => String(v).replace(/\d/g, d => '۰۱۲۳۴۵۶۷۸۹'[d])
function ttlLeft(params) {
  if (!params?.issued_at) return 0
  return Math.max(0, Math.round(params.issued_at + (params.ttl ?? 120) - Date.now() / 1000))
}
