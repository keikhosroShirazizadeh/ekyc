import { useRef, useState } from 'react'
import CameraFrame from '../components/CameraFrame.jsx'
import StepShell from '../components/StepShell.jsx'

export default function FaceCaptureStep({ step, submit, busy, reasons }) {
  const cam = useRef(null)
  const [error, setError] = useState(null)

  async function capture() {
    try {
      const photo = await cam.current.takePhoto()
      await submit({ files: { image: photo } })
    } catch (e) {
      setError(e.message)
    }
  }

  return (
    <StepShell step={step} error={error} reasons={reasons}
               hints={step.params?.guidance || []}>
      <CameraFrame ref={cam} onError={setError} />
      <div className="actions">
        <button className="primary" onClick={capture} disabled={busy}>
          {busy ? 'در حال بررسی…' : 'گرفتن عکس'}
        </button>
      </div>
    </StepShell>
  )
}
