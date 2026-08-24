import StepShell from '../components/StepShell.jsx'

/** Shown when the backend serves a step type this build has no component for. */
export default function GenericStep({ step, submit, busy, reasons }) {
  return (
    <StepShell step={step} reasons={reasons}
               error={`برای مرحله «${step.type}» در این نسخه رابط کاربری تعریف نشده است.`}>
      <div className="actions">
        <button className="ghost" onClick={() => submit({ payload: {} })} disabled={busy}>
          ارسال خالی
        </button>
      </div>
    </StepShell>
  )
}
