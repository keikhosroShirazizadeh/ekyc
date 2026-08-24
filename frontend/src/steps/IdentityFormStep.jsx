import { useState } from 'react'
import StepShell from '../components/StepShell.jsx'

const FA_DIGITS = '۰۱۲۳۴۵۶۷۸۹'
const toEn = s => s.replace(/[۰-۹]/g, d => FA_DIGITS.indexOf(d))

export default function IdentityFormStep({ step, submit, busy, reasons }) {
  const fields = step.params?.fields || []
  const [values, setValues] = useState({})
  const [error, setError] = useState(null)

  function change(name, raw) {
    setValues(v => ({ ...v, [name]: toEn(raw) }))
  }

  async function send() {
    const missing = fields.filter(f => f.required && !values[f.name]?.trim())
    if (missing.length) return setError('همه فیلدهای لازم را پر کنید.')
    setError(null)
    await submit({ payload: values })
  }

  return (
    <StepShell step={step} error={error} reasons={reasons}
               hints={['اطلاعات باید دقیقاً مطابق کارت ملی باشد']}>
      {fields.map(f => (
        <div className="field" key={f.name}>
          <label htmlFor={f.name}>{f.label}</label>
          <input id={f.name} inputMode={f.inputmode} maxLength={f.maxlength}
                 placeholder={f.placeholder || ''} value={values[f.name] || ''}
                 onChange={e => change(f.name, e.target.value)} />
        </div>
      ))}
      <div className="actions">
        <button className="primary" onClick={send} disabled={busy}>
          {busy ? 'در حال استعلام…' : 'استعلام اطلاعات'}
        </button>
      </div>
    </StepShell>
  )
}
