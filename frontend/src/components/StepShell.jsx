import { reasonText } from '../lib/reasons.js'

export default function StepShell({ step, error, reasons = [], hints = [], children }) {
  return (
    <section className="card">
      <h2>{step.title || step.id}</h2>
      {step.description && <p className="lead">{step.description}</p>}

      {hints.length > 0 && (
        <ul className="hints">{hints.map(h => <li key={h}>{h}</li>)}</ul>
      )}

      {(error || reasons.length > 0) && (
        <div className="alert" role="alert">
          {error || 'این مرحله تأیید نشد:'}
          {reasons.length > 0 && (
            <ul>{reasons.map(r => <li key={r}>{reasonText(r)}</li>)}</ul>
          )}
        </div>
      )}

      {children}
    </section>
  )
}
