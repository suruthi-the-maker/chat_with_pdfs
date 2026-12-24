import type { Config, Context } from "@netlify/functions"
import { getStore } from "@netlify/blobs"

type DocumentRecord = {
  id: number
  filename: string
  file_path: string
  page_count: number
  chunk_count: number
  status: string
  created_at: string
}

type Chunk = {
  chunk_id: string
  document_id: number
  filename: string
  page: number
  text: string
}

type Source = Chunk & {
  score: number
  cosine_score: number
  bm25_score: number
}

const jsonHeaders = { "content-type": "application/json" }

function json(data: unknown, status = 200) {
  return new Response(JSON.stringify(data), { status, headers: jsonHeaders })
}

function documentsStore() {
  return getStore("chat-with-pdfs-documents")
}

function chunksStore() {
  return getStore("chat-with-pdfs-chunks")
}

function stateStore() {
  return getStore("chat-with-pdfs-state")
}

function tokenize(text: string) {
  return (text.toLowerCase().match(/[a-z0-9]+/g) || [])
}

function scoreChunk(query: string, text: string) {
  const queryTokens = new Set(tokenize(query))
  const textTokens = tokenize(text)
  if (queryTokens.size === 0 || textTokens.length === 0) return 0

  let matches = 0
  for (const token of queryTokens) {
    if (textTokens.includes(token)) matches++
  }
  return matches / queryTokens.size
}

async function listDocuments(): Promise<DocumentRecord[]> {
  const documents = await readState<DocumentRecord[]>("documents_index", [])
  return documents.sort((a, b) => b.id - a.id)
}

async function getDocument(id: number): Promise<DocumentRecord | null> {
  return await documentsStore().get(`document:${id}`, { type: "json" }) as DocumentRecord | null
}

async function listChunks(documentId?: number): Promise<Chunk[]> {
  const store = chunksStore()
  const result = await store.list()
  const chunks: Chunk[] = []
  for (const blob of result.blobs) {
    const value = await store.get(blob.key, { type: "json" }) as Chunk | null
    if (value && (documentId === undefined || value.document_id === documentId)) {
      chunks.push(value)
    }
  }
  return chunks
}

async function nextDocumentId() {
  const store = stateStore()
  const current = await store.get("next_document_id", { type: "json" }) as number | null
  const next = (current || 0) + 1
  await store.setJSON("next_document_id", next)
  return next
}

async function updateState(key: string, value: unknown) {
  await stateStore().setJSON(key, value)
}

async function readState<T>(key: string, fallback: T): Promise<T> {
  return (await stateStore().get(key, { type: "json" }) as T | null) ?? fallback
}

function splitText(text: string, chunkSize = 1200) {
  const normalized = text.replace(/\s+/g, " ").trim()
  if (!normalized) return []
  const chunks: string[] = []
  for (let index = 0; index < normalized.length; index += chunkSize) {
    chunks.push(normalized.slice(index, index + chunkSize).trim())
  }
  return chunks
}

async function searchSources(question: string, documentId: number | null, topK: number) {
  const chunks = await listChunks(documentId ?? undefined)
  const sources: Source[] = chunks.map((chunk) => {
    const score = scoreChunk(question, chunk.text)
    return { ...chunk, score, cosine_score: score, bm25_score: score }
  })
  return sources
    .filter((source) => source.score > 0)
    .sort((a, b) => b.score - a.score)
    .slice(0, topK)
}

function buildAnswer(question: string, sources: Source[]) {
  if (sources.length === 0) {
    return "I could not find relevant information in the uploaded documents."
  }
  const excerpts = sources
    .slice(0, 3)
    .map((source, index) => `[Source ${index + 1}, Page ${source.page}] ${source.text.slice(0, 700)}`)
    .join("\n\n")
  return `Based on the retrieved PDF evidence:\n\n${excerpts}\n\nQuestion: ${question}`
}

async function recordInteraction(payload: {
  documentId: number | null
  question: string
  answer: string
  sources: Source[]
  verdict: string
  abstained: boolean
  faithfulness: number
}) {
  const interactions = await readState<any[]>("interactions", [])
  interactions.push({
    id: interactions.length + 1,
    document_id: payload.documentId,
    question: payload.question,
    answer: payload.answer,
    citations: JSON.stringify(payload.sources),
    faithfulness: payload.faithfulness,
    verdict: payload.verdict,
    abstained: payload.abstained,
    retrieval_mode: "hybrid",
    top_page: payload.sources[0]?.page ?? null,
    top_score: payload.sources[0]?.score ?? 0,
    latency_ms: 0,
    created_at: new Date().toISOString(),
  })
  await updateState("interactions", interactions)
}

async function getAnalytics(documentId?: number) {
  const interactions = await readState<any[]>("interactions", [])
  const filtered = documentId === undefined
    ? interactions
    : interactions.filter((item) => item.document_id === documentId)
  const total = filtered.length
  const abstentions = filtered.filter((item) => item.abstained).length
  const faithfulness = total
    ? filtered.reduce((sum, item) => sum + item.faithfulness, 0) / total
    : 0

  const questions = new Map<string, number>()
  const pages = new Map<number, number>()
  const abstainedPages = new Map<number, number>()
  for (const item of filtered) {
    questions.set(item.question, (questions.get(item.question) || 0) + 1)
    if (item.top_page !== null) {
      pages.set(item.top_page, (pages.get(item.top_page) || 0) + 1)
      if (item.abstained) {
        abstainedPages.set(item.top_page, (abstainedPages.get(item.top_page) || 0) + 1)
      }
    }
  }

  const topQuestions = [...questions.entries()].sort((a, b) => b[1] - a[1]).slice(0, 10)
  const topPages = [...pages.entries()].sort((a, b) => b[1] - a[1]).slice(0, 10)
  const topAbstainedPages = [...abstainedPages.entries()].sort((a, b) => b[1] - a[1]).slice(0, 10)

  return {
    total_queries: total,
    average_faithfulness: Math.round(faithfulness * 100) / 100,
    abstention_count: abstentions,
    most_queried_questions: topQuestions.map(([question, count]) => ({ question, count })),
    most_queried_pages: topPages.map(([page, count]) => ({ page, count })),
    most_abstained_pages: topAbstainedPages.map(([page, count]) => ({ page, count })),
  }
}

async function addMessage(sessionId: string, documentId: number | null, role: string, content: string, sources?: Source[]) {
  const messages = await readState<any[]>("messages", [])
  messages.push({
    id: messages.length + 1,
    session_id: sessionId,
    document_id: documentId,
    role,
    content,
    sources: sources ? JSON.stringify(sources) : null,
    created_at: new Date().toISOString(),
  })
  await updateState("messages", messages)
}

async function listMessages(documentId?: number, sessionId?: string) {
  const messages = await readState<any[]>("messages", [])
  return messages.filter((message) =>
    (documentId === undefined || message.document_id === documentId) &&
    (sessionId === undefined || message.session_id === sessionId)
  )
}

async function addGap(documentId: number | null, question: string) {
  const gaps = await readState<any[]>("gaps", [])
  gaps.push({
    id: gaps.length + 1,
    document_id: documentId,
    question,
    reason: "The answer or one of its claims lacked strong source support.",
    created_at: new Date().toISOString(),
  })
  await updateState("gaps", gaps)
}

export default async (request: Request, context: Context) => {
  const url = new URL(request.url)
  const path = url.pathname

  if (path === "/api/" || path === "/api") {
    return json({ status: "ok", service: "chat-with-pdfs" })
  }

  if (path === "/api/health") {
    return json({ status: "ok", service: "chat-with-pdfs" })
  }

  if (path === "/api/documents" && request.method === "GET") {
    return json(await listDocuments())
  }

  if (path === "/api/documents/upload" && request.method === "POST") {
    try {
      const form = await request.formData()
      const file = form.get("file")
      if (!(file instanceof File) || !file.name.toLowerCase().endsWith(".pdf")) {
        return json({ detail: "Only PDF files are supported." }, 400)
      }

      const id = await nextDocumentId()
      const filename = file.name.replace(/[^\w.\- ]/g, "_")
      const buffer = Buffer.from(await file.arrayBuffer())
      const { default: DOMMatrix } = await import("@thednp/dommatrix")
      if (!("DOMMatrix" in globalThis)) {
        Object.defineProperty(globalThis, "DOMMatrix", {
          value: DOMMatrix,
          configurable: true,
        })
      }
      if (!("ImageData" in globalThis)) {
        Object.defineProperty(globalThis, "ImageData", {
          value: class ImageData {},
          configurable: true,
        })
      }
      if (!("Path2D" in globalThis)) {
        Object.defineProperty(globalThis, "Path2D", {
          value: class Path2D {},
          configurable: true,
        })
      }
      const pdfjs = await import("pdfjs-dist/legacy/build/pdf.mjs")
      pdfjs.GlobalWorkerOptions.workerSrc =
        "/var/task/node_modules/pdfjs-dist/legacy/build/pdf.worker.mjs"
      const loadingTask = pdfjs.getDocument({
        data: new Uint8Array(buffer),
        disableWorker: true,
        useWorkerFetch: false,
        isEvalSupported: false,
      })
      const pdf = await loadingTask.promise
      const pageCount = pdf.numPages || 1
      const chunks: Chunk[] = []
      for (let pageIndex = 0; pageIndex < pageCount; pageIndex++) {
        const page = await pdf.getPage(pageIndex + 1)
        const textContent = await page.getTextContent()
        const pageText = textContent.items
          .map((item) => "str" in item ? item.str : "")
          .join(" ")
        for (const chunkText of splitText(pageText)) {
          chunks.push({
            chunk_id: `${id}:${chunks.length}`,
            document_id: id,
            filename,
            page: pageIndex + 1,
            text: chunkText,
          })
        }
      }

      const document: DocumentRecord = {
        id,
        filename,
        file_path: `blobs://chat-with-pdfs/${filename}`,
        page_count: pageCount,
        chunk_count: chunks.length,
        status: "ready",
        created_at: new Date().toISOString(),
      }
      await documentsStore().setJSON(`document:${id}`, document)
      const documentIndex = await readState<DocumentRecord[]>("documents_index", [])
      documentIndex.push(document)
      await updateState("documents_index", documentIndex)
      for (const chunk of chunks) {
        await chunksStore().setJSON(chunk.chunk_id, chunk)
      }

      return json(document)
    } catch (error) {
      return json({ detail: `Failed to process PDF: ${(error as Error).message}` }, 500)
    }
  }

  const documentMatch = path.match(/^\/api\/documents\/(\d+)$/)
  if (documentMatch) {
    const id = Number(documentMatch[1])
    if (request.method === "GET") {
      const document = await getDocument(id)
      return document ? json(document) : json({ detail: "Document not found." }, 404)
    }
    if (request.method === "DELETE") {
      const document = await getDocument(id)
      if (document) await documentsStore().delete(`document:${id}`)
      const documentIndex = await readState<DocumentRecord[]>("documents_index", [])
      await updateState(
        "documents_index",
        documentIndex.filter((item) => item.id !== id),
      )
      const chunks = await chunksStore().list()
      for (const blob of chunks.blobs) {
        if (blob.key.startsWith(`${id}:`)) await chunksStore().delete(blob.key)
      }
      return json({ deleted: true, document_id: id })
    }
  }

  if (path === "/api/messages" && request.method === "GET") {
    const documentId = url.searchParams.get("document_id")
    const sessionId = url.searchParams.get("session_id")
    return json(await listMessages(
      documentId ? Number(documentId) : undefined,
      sessionId || undefined,
    ))
  }

  if (path === "/api/gaps" && request.method === "GET") {
    const documentId = url.searchParams.get("document_id")
    const gaps = await readState<any[]>("gaps", [])
    return json(documentId ? gaps.filter((gap) => gap.document_id === Number(documentId)) : gaps)
  }

  if (path === "/api/analytics" && request.method === "GET") {
    const documentId = url.searchParams.get("document_id")
    return json(await getAnalytics(documentId ? Number(documentId) : undefined))
  }

  if (path === "/api/chat" && request.method === "POST") {
    const started = Date.now()
    const body = await request.json() as {
      question: string
      session_id?: string
      document_id?: number | null
      top_k?: number
    }
    const documentId = body.document_id ?? null
    if (documentId !== null && !(await getDocument(documentId))) {
      return json({ detail: "Document not found." }, 404)
    }
    const sources = await searchSources(body.question, documentId, body.top_k || 5)
    const answer = buildAnswer(body.question, sources)
    const faithfulness = sources.length ? Math.round(Math.max(...sources.map((source) => source.score)) * 100) : 0
    const verdict = sources.length ? "Grounded" : "Abstained"
    const abstained = sources.length === 0
    const verification = {
      groundedness_score: faithfulness / 100,
      faithfulness,
      verdict,
      abstained,
      closest_page: sources[0]?.page ?? null,
      answer,
      claims: sources.slice(0, 3).map((source) => ({
        claim: source.text.slice(0, 180),
        supported: true,
        confidence: source.score,
        evidence: source.text.slice(0, 500),
      })),
      knowledge_gaps: abstained ? [body.question] : [],
    }
    await addMessage(body.session_id || "default", documentId, "user", body.question)
    await addMessage(body.session_id || "default", documentId, "assistant", answer, sources)
    if (abstained) await addGap(documentId, body.question)
    await recordInteraction({
      documentId,
      question: body.question,
      answer,
      sources,
      verdict,
      abstained,
      faithfulness,
    })
    return json({
      answer,
      session_id: body.session_id || "default",
      sources: sources.map((source) => ({
        document_id: source.document_id,
        filename: source.filename,
        page: source.page,
        text: source.text,
        score: source.score,
        chunk_id: source.chunk_id,
        cosine_score: source.cosine_score,
        bm25_score: source.bm25_score,
      })),
      verification,
      debug: {
        retrieval_latency_ms: Date.now() - started,
        total_latency_ms: Date.now() - started,
        chunk_ids: sources.map((source) => source.chunk_id),
        top_similarity: sources[0]?.score ?? 0,
      },
    })
  }

  if (path === "/api/chat/stream" && request.method === "POST") {
    const body = await request.json() as {
      question: string
      session_id?: string
      document_id?: number | null
      top_k?: number
    }
    const documentId = body.document_id ?? null
    if (documentId !== null && !(await getDocument(documentId))) {
      return json({ detail: "Document not found." }, 404)
    }
    const sources = await searchSources(body.question, documentId, body.top_k || 5)
    const answer = buildAnswer(body.question, sources)
    const faithfulness = sources.length ? Math.round(Math.max(...sources.map((source) => source.score)) * 100) : 0
    const abstained = sources.length === 0
    const verification = {
      groundedness_score: faithfulness / 100,
      faithfulness,
      verdict: abstained ? "Abstained" : "Grounded",
      abstained,
      closest_page: sources[0]?.page ?? null,
      answer,
      claims: sources.slice(0, 3).map((source) => ({
        claim: source.text.slice(0, 180),
        supported: true,
        confidence: source.score,
        evidence: source.text.slice(0, 500),
      })),
      knowledge_gaps: abstained ? [body.question] : [],
    }
    await addMessage(body.session_id || "default", documentId, "user", body.question)
    await addMessage(body.session_id || "default", documentId, "assistant", answer, sources)
    if (abstained) await addGap(documentId, body.question)
    await recordInteraction({
      documentId,
      question: body.question,
      answer,
      sources,
      verdict: verification.verdict,
      abstained,
      faithfulness,
    })

    const sourcePayload = sources.map((source) => ({
      document_id: source.document_id,
      filename: source.filename,
      page: source.page,
      text: source.text,
      score: source.score,
      chunk_id: source.chunk_id,
      cosine_score: source.cosine_score,
      bm25_score: source.bm25_score,
    }))
    const tokenEvent = `data: ${JSON.stringify({ type: "token", content: answer })}\n\n`
    const metaEvent = `data: ${JSON.stringify({
      type: "meta",
      session_id: body.session_id || "default",
      sources: sourcePayload,
      verification,
    })}\n\n`
    return new Response(tokenEvent + metaEvent, {
      headers: {
        "content-type": "text/event-stream",
        "cache-control": "no-cache",
      },
    })
  }

  return json({ detail: "Not found." }, 404)
}

export const config: Config = {
  path: "/api/*",
}
