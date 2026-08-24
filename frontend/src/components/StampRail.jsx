/**
 * The signature element: one card per stage, and a rotated ink impression lands
 * on it the moment the backend accepts that stage.
 */
export default function StampRail({ steps, currentId }) {
  return (
    <nav className="rail" aria-label="مراحل احراز هویت">
      {steps.map((s, i) => {
        const status = s.id === currentId && s.status === 'pending' ? 'active' : s.status
        return (
          <div key={s.id} className="stamp" data-status={status}>
            <div className="idx">مرحله {toFa(i + 1)}</div>
            <div className="name">{s.title || s.id}</div>
            {s.status === 'passed' && (
              <div className="mark fresh" aria-label="تأیید شد">تأیید<br />شد</div>
            )}
          </div>
        )
      })}
    </nav>
  )
}

const toFa = n => String(n).replace(/\d/g, d => '۰۱۲۳۴۵۶۷۸۹'[d])
