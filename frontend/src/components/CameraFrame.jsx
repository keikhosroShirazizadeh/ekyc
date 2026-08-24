import { useEffect, useImperativeHandle, useRef, useState, forwardRef } from 'react'

/**
 * Camera surface used by every capture step.
 * Exposes takePhoto() and start/stopRecording() to the parent through a ref, so
 * each step decides what to capture without re-implementing device handling.
 */
const CameraFrame = forwardRef(function CameraFrame(
  { audio = false, children, onError }, ref
) {
  const videoRef = useRef(null)
  const streamRef = useRef(null)
  const recorderRef = useRef(null)
  const chunksRef = useRef([])
  const [ready, setReady] = useState(false)

  useEffect(() => {
    let cancelled = false
    async function open() {
      try {
        const stream = await navigator.mediaDevices.getUserMedia({
          video: { facingMode: 'user', width: { ideal: 720 }, height: { ideal: 960 } },
          audio
        })
        if (cancelled) { stream.getTracks().forEach(t => t.stop()); return }
        streamRef.current = stream
        if (videoRef.current) videoRef.current.srcObject = stream
        setReady(true)
      } catch (err) {
        onError?.(
          err.name === 'NotAllowedError'
            ? 'دسترسی به دوربین داده نشد. از تنظیمات مرورگر اجازه دهید.'
            : 'دوربین در دسترس نیست. اتصال دستگاه را بررسی کنید.'
        )
      }
    }
    open()
    return () => {
      cancelled = true
      streamRef.current?.getTracks().forEach(t => t.stop())
    }
  }, [audio, onError])

  useImperativeHandle(ref, () => ({
    ready: () => ready,

    takePhoto: () =>
      new Promise((resolve, reject) => {
        const v = videoRef.current
        if (!v || !v.videoWidth) return reject(new Error('camera not ready'))
        const canvas = document.createElement('canvas')
        canvas.width = v.videoWidth
        canvas.height = v.videoHeight
        // draw un-mirrored: the preview is flipped for comfort, the file is not
        canvas.getContext('2d').drawImage(v, 0, 0)
        canvas.toBlob(
          b => (b ? resolve(new File([b], 'selfie.jpg', { type: 'image/jpeg' }))
                  : reject(new Error('capture failed'))),
          'image/jpeg', 0.92
        )
      }),

    startRecording: () => {
      chunksRef.current = []
      const mime = ['video/webm;codecs=vp9,opus', 'video/webm;codecs=vp8,opus',
                    'video/webm', 'video/mp4']
        .find(m => window.MediaRecorder?.isTypeSupported(m))
      const rec = new MediaRecorder(streamRef.current, mime ? { mimeType: mime } : undefined)
      rec.ondataavailable = e => e.data.size && chunksRef.current.push(e.data)
      recorderRef.current = rec
      rec.start(250)
    },

    stopRecording: () =>
      new Promise(resolve => {
        const rec = recorderRef.current
        if (!rec || rec.state === 'inactive') return resolve(null)
        rec.onstop = () => {
          const type = rec.mimeType?.split(';')[0] || 'video/webm'
          const ext = type.includes('mp4') ? 'mp4' : 'webm'
          resolve(new File(chunksRef.current, `capture.${ext}`, { type }))
        }
        rec.stop()
      })
  }), [ready])

  return (
    <div className="viewport">
      <video ref={videoRef} autoPlay playsInline muted />
      <div className="ticks"><span /></div>
      {children}
    </div>
  )
})

export default CameraFrame
