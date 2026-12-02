import { useState } from 'react'
import type { FormEvent } from 'react'
import ReactMarkdown from 'react-markdown'
import { askQuestion, uploadPdf } from './api'
import type { AnswerResult } from './api'

const topKOptions = Array.from({ length: 20 }, (_, index) => index + 1)

function errorMessage(error: unknown) {
  return error instanceof Error ? error.message : 'The request failed.'
}

export function App() {
  const [file, setFile] = useState<File | null>(null)
  const [uploadStatus, setUploadStatus] = useState('')
  const [uploadError, setUploadError] = useState('')
  const [question, setQuestion] = useState('')
  const [topK, setTopK] = useState(3)
  const [answer, setAnswer] = useState<AnswerResult | null>(null)
  const [answerError, setAnswerError] = useState('')
  const [pending, setPending] = useState<'upload' | 'answer' | null>(null)

  async function handleUpload(event: FormEvent<HTMLFormElement>) {
    event.preventDefault()
    if (!file || pending) return

    setUploadStatus('')
    setUploadError('')
    if (!file.name.toLowerCase().endsWith('.pdf') || file.size === 0) {
      setUploadError('Choose a nonempty PDF file.')
      return
    }

    const form = event.currentTarget
    setPending('upload')
    try {
      const result = await uploadPdf(file)
      const count = result.chunks_embedded
      setUploadStatus(`${result.filename} uploaded · ${count} ${count === 1 ? 'passage' : 'passages'} indexed`)
      form.reset()
      setFile(null)
    } catch (error) {
      setUploadError(errorMessage(error))
    } finally {
      setPending(null)
    }
  }

  async function handleQuestion(event: FormEvent<HTMLFormElement>) {
    event.preventDefault()
    const text = question.trim()
    if (!text || pending) return

    setAnswerError('')
    setPending('answer')
    try {
      setAnswer(await askQuestion(text, topK))
    } catch (error) {
      setAnswerError(errorMessage(error))
    } finally {
      setPending(null)
    }
  }

  return (
    <main>
      <h1>Ask your PDFs</h1>
      <section className="panel" aria-label="PDF upload">
        <form onSubmit={handleUpload} aria-busy={pending === 'upload'}>
          <label htmlFor="pdf">PDF file</label>
          <div className="upload-row">
            <input
              id="pdf"
              type="file"
              accept=".pdf,application/pdf"
              disabled={pending === 'upload'}
              onChange={(event) => {
                setFile(event.currentTarget.files?.[0] ?? null)
                setUploadError('')
                setUploadStatus('')
              }}
            />
            <button disabled={!file || pending !== null}>
              {pending === 'upload' ? 'Uploading…' : 'Upload'}
            </button>
          </div>
        </form>
        {uploadStatus && <p className="feedback" role="status">{uploadStatus}</p>}
        {uploadError && <p className="feedback error" role="alert">{uploadError}</p>}
      </section>

      <section className="panel" aria-label="Document questions">
        <form onSubmit={handleQuestion} aria-busy={pending === 'answer'}>
          <label htmlFor="question">Question</label>
          <textarea
            id="question"
            rows={3}
            value={question}
            onChange={(event) => setQuestion(event.currentTarget.value)}
          />
          <div className="question-actions">
            <label className="top-k">
              Top K
              <select value={topK} onChange={(event) => setTopK(Number(event.currentTarget.value))}>
                {topKOptions.map((count) => <option key={count} value={count}>{count}</option>)}
              </select>
            </label>
            <button disabled={!question.trim() || pending !== null}>
              {pending === 'answer' ? 'Asking…' : 'Ask'}
            </button>
          </div>
        </form>
        {answerError && <p className="feedback error" role="alert">{answerError}</p>}
      </section>

      {answer && (
        <section className="panel" aria-labelledby="answer-heading" aria-live="polite">
          <h2 id="answer-heading">Answer</h2>
          <p className="answered-question">{answer.question}</p>
          <div className="answer">
            <ReactMarkdown disallowedElements={['img']}>
              {answer.answer?.trim() || 'The API returned no answer.'}
            </ReactMarkdown>
          </div>
          {answer.sources.length > 0 && (
            <div className="sources">
              <h3>Sources</h3>
              {answer.sources.map((source) => (
                <details key={`${answer.question}-${source.rank}`}>
                  <summary>{source.source}</summary>
                  <p>{source.excerpt}</p>
                </details>
              ))}
            </div>
          )}
        </section>
      )}
    </main>
  )
}
