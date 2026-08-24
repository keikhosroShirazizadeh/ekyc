const BASE = import.meta.env.VITE_API_BASE || ''

async function handle(res) {
  if (!res.ok) {
    let detail = `${res.status}`
    try { detail = (await res.json()).detail ?? detail } catch { /* body was not JSON */ }
    throw new Error(detail)
  }
  return res.json()
}

export const api = {
  health: () => fetch(`${BASE}/api/v1/health`).then(handle),

  createSession: () =>
    fetch(`${BASE}/api/v1/sessions`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ client: 'web' })
    }).then(handle),

  getSession: (id) => fetch(`${BASE}/api/v1/sessions/${id}`).then(handle),

  submitJson: (id, stepId, payload) =>
    fetch(`${BASE}/api/v1/sessions/${id}/steps/${stepId}`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload)
    }).then(handle),

  submitMedia: (id, stepId, files, fields = {}) => {
    const form = new FormData()
    for (const [key, blob] of Object.entries(files)) {
      form.append(key, blob, blob.name || `${key}.bin`)
    }
    if (Object.keys(fields).length) form.append('payload', JSON.stringify(fields))
    return fetch(`${BASE}/api/v1/sessions/${id}/steps/${stepId}`, {
      method: 'POST', body: form
    }).then(handle)
  },

  retryStep: (id, stepId) =>
    fetch(`${BASE}/api/v1/sessions/${id}/steps/${stepId}/retry`, { method: 'POST' }).then(handle),

  result: (id) => fetch(`${BASE}/api/v1/sessions/${id}/result`).then(handle)
}
