import { useCallback, useEffect, useState } from 'react'
import { api } from './lib/api.js'
import { componentFor } from './steps/index.js'
import StampRail from './components/StampRail.jsx'

export default function App() {
  const [state, setState] = useState(null)
  const [busy, setBusy] = useState(false)
  const [fatal, setFatal] = useState(null)

  useEffect(() => {
    api.createSession().then(setState).catch(() =>
      setFatal('اتصال به سرویس احراز هویت برقرار نشد.'))
  }, [])

  const sessionId = state?.session?.id
  const current = state?.current_step
  const record = current ? state.session.records[current.id] : null

  const submit = useCallback(async ({ files, payload }) => {
    setBusy(true)
    try {
      const next = files
        ? await api.submitMedia(sessionId, current.id, files, payload || {})
        : await api.submitJson(sessionId, current.id, payload || {})
      setState(next)
    } catch (e) {
      setFatal(`ارسال انجام نشد: ${e.message}`)
    } finally {
      setBusy(false)
    }
  }, [sessionId, current])

  const retry = useCallback(async () => {
    setState(await api.retryStep(sessionId, current.id))
  }, [sessionId, current])

  async function restart() {
    setFatal(null)
    setState(await api.createSession())
  }

  if (fatal && !state) return <Frame><div className="card"><p className="lead">{fatal}</p></div></Frame>
  if (!state) return <Frame><div className="card"><p className="lead">در حال آماده‌سازی…</p></div></Frame>

  const status = state.session.status
  const StepView = current ? componentFor(current.type) : null

  return (
    <Frame session={state.session} steps={state.steps} currentId={current?.id}>
      {status === 'passed' && <Approved session={state.session} />}
      {status === 'failed' && <Rejected session={state.session} onRestart={restart} />}
      {status === 'expired' && (
        <div className="card">
          <h2>نشست منقضی شد</h2>
          <p className="lead">برای ادامه، یک نشست تازه شروع کنید.</p>
          <div className="actions"><button className="primary" onClick={restart}>شروع دوباره</button></div>
        </div>
      )}
      {status === 'in_progress' && StepView && (
        <>
          {fatal && <div className="alert">{fatal}</div>}
          <StepView step={current} submit={submit} retry={retry} busy={busy}
                    reasons={record && !record.passed ? record.reasons : []} />
          {record && !record.passed && (
            <p className="meter">
              <span>attempt <b>{record.attempts}</b>/{current.max_attempts}</span>
              {record.score > 0 && <span>score <b>{record.score.toFixed(2)}</b></span>}
            </p>
          )}
        </>
      )}
    </Frame>
  )
}

function Frame({ session, steps = [], currentId, children }) {
  return (
    <>
      <div className="guilloche" aria-hidden="true" />
      <div className="shell">
        <header className="masthead">
          <h1>احراز هویت غیرحضوری</h1>
          <span className="sub">تشخیص زنده‌بودن، استعلام هویت و چالش گفتاری</span>
          {session && <span className="ref">{session.id.slice(0, 12)}</span>}
        </header>
        {steps.length > 0 && <StampRail steps={steps} currentId={currentId} />}
        <main className="main">{children}</main>
      </div>
    </>
  )
}

function Approved({ session }) {
  return (
    <div className="card done">
      <div className="seal-big">تأیید نهایی</div>
      <h2>احراز هویت کامل شد</h2>
      <p className="lead">
        {session.identity?.full_name ? `${session.identity.full_name} گرامی، ` : ''}
        همه مراحل با موفقیت گذرانده شد و نتیجه برای سامانه مقصد ارسال شد.
      </p>
      {session.reference && <code>{session.reference}</code>}
    </div>
  )
}

function Rejected({ session, onRestart }) {
  const failed = Object.entries(session.records).filter(([, r]) => !r.passed)
  return (
    <div className="card">
      <h2>احراز هویت تأیید نشد</h2>
      <p className="lead">مراحل زیر تکمیل نشدند:</p>
      <ul className="hints">
        {failed.map(([id, r]) => <li key={id}>{id}: {r.reasons.join('، ')}</li>)}
      </ul>
      <div className="actions">
        <button className="primary" onClick={onRestart}>شروع دوباره</button>
      </div>
    </div>
  )
}
