import { useRef, useState } from 'react'
import CameraFrame from '../components/CameraFrame.jsx'
import StepShell from '../components/StepShell.jsx'

const ARROW = { left: '←', right: '→' }
const LABEL = { left: 'سرتان را به چپ بچرخانید', right: 'سرتان را به راست بچرخانید' }
const CENTER_CUE = 'روبه‌رو را نگاه کنید'
const RETURN_CUE = 'به مرکز برگردید'

function speak(text) {
  if (!window.speechSynthesis) return
  window.speechSynthesis.cancel()          // don't let cues queue up and lag behind
  const u = new SpeechSynthesisUtterance(text)
  u.lang = 'fa-IR'
  u.rate = 0.95
  window.speechSynthesis.speak(u)
}

export default function HeadTurnStep({ step, submit, busy, reasons }) {
  const cam = useRef(null)
  const [error, setError] = useState(null)
  const [cue, setCue] = useState(null)
  const [recording, setRecording] = useState(false)

  const sequence = step.params?.sequence || ['left', 'right']
  const hold = 2500                        // ms per instruction - time to hear + turn
  const returnHold = 1000                  // ms to hear "back to center" + return

  function announce(text) {
    setCue(text)
    speak(text)
  }

  async function run() {
    setRecording(true)
    cam.current.startRecording()
    announce(CENTER_CUE)
    await wait(900)
    for (const move of sequence) {
      announce(LABEL[move])
      await wait(hold)
      announce(RETURN_CUE)
      await wait(returnHold)
    }
    const clip = await cam.current.stopRecording()
    setRecording(false)
    setCue(null)
    await submit({ files: { video: clip } })
  }

  return (
    <StepShell step={step} error={error} reasons={reasons}
               hints={[
                 'ترتیب چرخش برای هر نشست تازه انتخاب می‌شود',
                 `ترتیب این نشست: ${sequence.map(m => (m === 'left' ? 'چپ' : 'راست')).join(' سپس ')}`,
                 'در تمام مدت، صورت داخل کادر بماند'
               ]}>
      <CameraFrame ref={cam} onError={setError}>
        {recording && <div className="rec"><i />در حال ضبط</div>}
        {cue && (
          <div className="cue">
            {cue}
            {ARROW[sequenceOf(cue)] && <span className="arrow">{ARROW[sequenceOf(cue)]}</span>}
          </div>
        )}
      </CameraFrame>
      <div className="actions">
        <button className="primary" onClick={run} disabled={busy || recording}>
          {busy ? 'در حال بررسی…' : recording ? 'دستورها را دنبال کنید' : 'شروع'}
        </button>
      </div>
    </StepShell>
  )
}

const wait = ms => new Promise(r => setTimeout(r, ms))
const sequenceOf = cue => (cue === LABEL.left ? 'left' : cue === LABEL.right ? 'right' : null)
