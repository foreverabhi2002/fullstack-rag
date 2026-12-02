interface UploadResult {
  filename: string
  chunks_embedded: number
}

export interface AnswerResult {
  question: string
  answer: string | null
  sources: { rank: number; source: string; excerpt: string }[]
}

const apiBaseUrl = 'http://127.0.0.1:8080'

async function post<T>(path: string, body: FormData | string): Promise<T> {
  let response: Response
  try {
    response = await fetch(`${apiBaseUrl}/${path}`, {
      method: 'POST',
      headers: typeof body === 'string' ? { 'Content-Type': 'application/json' } : undefined,
      body,
      signal: AbortSignal.timeout(180_000),
    })
  } catch (error) {
    if (error instanceof Error && error.name === 'TimeoutError') {
      throw new Error('The request timed out. The API may still be processing it.')
    }
    throw new Error('Could not reach the API.')
  }

  if (response.status >= 500) {
    throw new Error('The API could not complete the request.')
  }

  const data = await response.json().catch(() => null)
  if (!response.ok) {
    throw new Error(typeof data?.detail === 'string' ? data.detail : 'The API rejected the request.')
  }
  if (!data) {
    throw new Error('The API returned an invalid response.')
  }
  return data as T
}

export function uploadPdf(file: File) {
  const body = new FormData()
  body.append('file', file)
  return post<UploadResult>('uploads', body)
}

export function askQuestion(question: string, topK: number) {
  return post<AnswerResult>('answer', JSON.stringify({ question, topK }))
}
