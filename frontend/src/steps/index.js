// Frontend extension point: map a backend step `type` to the component that
// renders it. Add a stage in config/pipeline.yaml, add its component here.
import FaceCaptureStep from './FaceCaptureStep.jsx'
import HeadTurnStep from './HeadTurnStep.jsx'
import IdentityFormStep from './IdentityFormStep.jsx'
import SpeechChallengeStep from './SpeechChallengeStep.jsx'
import DocumentCaptureStep from './DocumentCaptureStep.jsx'
import GenericStep from './GenericStep.jsx'

export const STEP_COMPONENTS = {
  face_capture: FaceCaptureStep,
  head_turn: HeadTurnStep,
  identity_form: IdentityFormStep,
  speech_challenge: SpeechChallengeStep,
  document_capture: DocumentCaptureStep
}

export const componentFor = type => STEP_COMPONENTS[type] || GenericStep
