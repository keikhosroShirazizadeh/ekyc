import { useRef, useState } from 'react'
import CameraFrame from '../components/CameraFrame.jsx'
import StepShell from '../components/StepShell.jsx'

/** Companion to the optional `document_capture` backend step. */
export default function DocumentCaptureStep({ step, submit, busy, reasons }) {
  const cam = useRef(null)
  const [error, setError] = useState(null)

  async function capture() {
    try {
      await submit({ files: { image: await cam.current.takePhoto() } })
    } catch (e) { setError(e.message) }
  }

  return (
    <StepShell step={step} error={error} reasons={reasons}
               hints={['کارت را کامل داخل کادر بگذارید', 'از بازتاب نور روی کارت پرهیز کنید']}>
      <CameraFrame ref={cam} onError={setError} />
      <div className="actions">
        <button className="primary" onClick={capture} disabled={busy}>
          {busy ? 'در حال بررسی…' : 'گرفتن عکس کارت'}
        </button>
      </div>
    </StepShell>
  )
}
