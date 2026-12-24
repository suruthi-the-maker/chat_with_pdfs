import React, { useEffect, useRef, useState } from "react";
import { createRoot } from "react-dom/client";
import "./styles.css";

const api = "/api";

function getOrCreateSessionId() {
  let id = sessionStorage.getItem("paperchat_session_id");
  if (!id) {
    id =
      typeof crypto !== "undefined" && crypto.randomUUID
        ? crypto.randomUUID()
        : `session-${Date.now()}`;
    sessionStorage.setItem("paperchat_session_id", id);
  }
  return id;
}

function resetSessionId() {
  const id =
    typeof crypto !== "undefined" && crypto.randomUUID
      ? crypto.randomUUID()
      : `session-${Date.now()}`;
  sessionStorage.setItem("paperchat_session_id", id);
  return id;
}

function App() {
  const [documents, setDocuments] = useState([]);
  const [selectedDocument, setSelectedDocument] = useState("");
  const [retrievalMode, setRetrievalMode] = useState("hybrid");
  const [sessionId, setSessionId] = useState(() => getOrCreateSessionId());
  const [theme, setTheme] = useState(
    () => localStorage.getItem("paperchat_theme") || "dark"
  );
  const [question, setQuestion] = useState("");
  const [messages, setMessages] = useState([]);
  const [analytics, setAnalytics] = useState(null);
  const [gaps, setGaps] = useState([]);
  const [uploading, setUploading] = useState(false);
  const [chatting, setChatting] = useState(false);
  const [error, setError] = useState("");

  // Voice assistant state
  const [listening, setListening] = useState(false);
  const [voiceReply, setVoiceReply] = useState(true);
  const [speakingIndex, setSpeakingIndex] = useState(null);

  const fileInput = useRef(null);
  const messagesEnd = useRef(null);
  const recognitionRef = useRef(null);

  useEffect(() => {
    document.documentElement.setAttribute("data-theme", theme);
    localStorage.setItem("paperchat_theme", theme);
  }, [theme]);

  function toggleTheme() {
    setTheme((current) => (current === "dark" ? "light" : "dark"));
  }

  function speakText(text, index = null) {
    if (!("speechSynthesis" in window) || !text) return;
    window.speechSynthesis.cancel();
    if (speakingIndex === index && index !== null) {
      setSpeakingIndex(null);
      return;
    }
    const cleanText = text.replace(/\[Source\s*\d+[^\]]*\]/gi, "").trim();
    const utterance = new SpeechSynthesisUtterance(cleanText);
    utterance.rate = 1;
    utterance.onend = () => setSpeakingIndex(null);
    utterance.onerror = () => setSpeakingIndex(null);
    setSpeakingIndex(index);
    window.speechSynthesis.speak(utterance);
  }

  function stopSpeaking() {
    if ("speechSynthesis" in window) {
      window.speechSynthesis.cancel();
    }
    setSpeakingIndex(null);
  }

  function toggleListening() {
    const SpeechRecognition =
      window.SpeechRecognition || window.webkitSpeechRecognition;
    if (!SpeechRecognition) {
      setError(
        "Voice input is not supported in this browser. Please use Chrome or Edge."
      );
      return;
    }

    if (listening) {
      recognitionRef.current?.stop();
      setListening(false);
      return;
    }

    stopSpeaking();
    const recognition = new SpeechRecognition();
    recognition.lang = "en-US";
    recognition.interimResults = true;
    recognition.continuous = false;

    recognition.onstart = () => {
      setError("");
      setListening(true);
    };

    recognition.onresult = (event) => {
      const transcript = Array.from(event.results)
        .map((result) => result[0].transcript)
        .join("");
      setQuestion(transcript);
    };

    recognition.onerror = (event) => {
      setError(`Voice error: ${event.error}`);
      setListening(false);
    };

    recognition.onend = () => {
      setListening(false);
    };

    recognitionRef.current = recognition;
    recognition.start();
  }

  async function loadData() {
    try {
      const [docsResponse, analyticsResponse, gapsResponse] = await Promise.all([
        fetch(`${api}/documents`),
        fetch(`${api}/analytics`),
        fetch(`${api}/gaps`),
      ]);
      if (!docsResponse.ok) throw new Error("Could not load documents.");
      setDocuments(await docsResponse.json());
      setAnalytics(await analyticsResponse.json());
      setGaps(await gapsResponse.json());
    } catch (loadError) {
      setError(loadError.message);
    }
  }

  useEffect(() => {
    loadData();
    return () => {
      stopSpeaking();
      recognitionRef.current?.stop();
    };
  }, []);

  useEffect(() => {
    messagesEnd.current?.scrollIntoView({ behavior: "smooth" });
  }, [messages]);

  async function uploadPdf(event) {
    const file = event.target.files?.[0];
    if (!file) return;
    setUploading(true);
    setError("");
    try {
      const form = new FormData();
      form.append("file", file);
      const response = await fetch(`${api}/documents/upload`, {
        method: "POST",
        body: form,
      });
      if (!response.ok) {
        const result = await response.json();
        throw new Error(result.detail || "Upload failed.");
      }
      const document = await response.json();
      await loadData();
      setSelectedDocument(String(document.id));
    } catch (uploadError) {
      setError(uploadError.message);
    } finally {
      setUploading(false);
      event.target.value = "";
    }
  }

  async function deleteDocument() {
    if (!selectedDocument) return;
    setError("");
    stopSpeaking();
    const response = await fetch(`${api}/documents/${selectedDocument}`, {
      method: "DELETE",
    });
    if (!response.ok) {
      setError("Could not delete the document.");
      return;
    }
    setSelectedDocument("");
    setMessages([]);
    setSessionId(resetSessionId());
    await loadData();
  }

  async function sendQuestion(event) {
    event.preventDefault();
    const trimmedQuestion = question.trim();
    if (!trimmedQuestion) return;

    if (listening) {
      recognitionRef.current?.stop();
      setListening(false);
    }
    stopSpeaking();

    setChatting(true);
    setError("");
    setQuestion("");

    const assistantIndexRef = { current: -1 };
    setMessages((current) => {
      assistantIndexRef.current = current.length + 1;
      return [
        ...current,
        { role: "user", content: trimmedQuestion },
        { role: "assistant", content: "", result: null },
      ];
    });

    try {
      const response = await fetch(`${api}/chat/stream`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          question: trimmedQuestion,
          session_id: sessionId,
          document_id: selectedDocument ? Number(selectedDocument) : null,
          top_k: 5,
          retrieval_mode: retrievalMode,
          debug: true,
        }),
      });

      if (!response.ok) {
        const result = await response.json().catch(() => ({}));
        throw new Error(result.detail || "Could not answer the question.");
      }

      const reader = response.body.getReader();
      const decoder = new TextDecoder("utf-8");
      let buffer = "";
      let streamedText = "";

      while (true) {
        const { value, done } = await reader.read();
        if (done) break;

        buffer += decoder.decode(value, { stream: true });
        const events = buffer.split("\n\n");
        buffer = events.pop() || "";

        for (const rawEvent of events) {
          if (!rawEvent.startsWith("data: ")) continue;
          const payload = JSON.parse(rawEvent.slice(6));

          if (payload.type === "token") {
            streamedText += payload.content;
            setMessages((current) => {
              const updated = [...current];
              const idx = assistantIndexRef.current;
              if (updated[idx]) {
                updated[idx] = { ...updated[idx], content: streamedText };
              }
              return updated;
            });
          } else if (payload.type === "meta") {
            setMessages((current) => {
              const updated = [...current];
              const idx = assistantIndexRef.current;
              if (updated[idx]) {
                updated[idx] = {
                  ...updated[idx],
                  content: streamedText,
                  result: payload,
                };
              }
              return updated;
            });
            if (voiceReply && streamedText) {
              speakText(streamedText, assistantIndexRef.current);
            }
          }
        }
      }

      await loadData();
    } catch (chatError) {
      setError(chatError.message);
      setMessages((current) => {
        const updated = [...current];
        const idx = assistantIndexRef.current;
        if (updated[idx] && !updated[idx].content) {
          updated.splice(idx, 1);
        }
        return updated;
      });
    } finally {
      setChatting(false);
    }
  }

  const selected = documents.find(
    (document) => String(document.id) === selectedDocument
  );

  return (
    <main className="app-shell">
      <aside className="sidebar">
        <div className="brand">
          <div className="brand-mark">P</div>
          <div>
            <h1>PaperChat</h1>
            <p>Grounded PDF assistant</p>
          </div>
        </div>

        <button
          className="upload-button"
          onClick={() => fileInput.current?.click()}
          disabled={uploading}
        >
          {uploading ? "Uploading..." : "+ Upload PDF"}
        </button>
        <input
          ref={fileInput}
          type="file"
          accept="application/pdf"
          onChange={uploadPdf}
          hidden
        />

        <div className="document-section">
          <div className="section-heading">
            <span>Documents</span>
            <span className="count">{documents.length}</span>
          </div>
          {documents.map((document) => (
            <button
              key={document.id}
              className={`document-row ${
                selectedDocument === String(document.id) ? "active" : ""
              }`}
              onClick={() => setSelectedDocument(String(document.id))}
            >
              <span className="pdf-icon">PDF</span>
              <span className="document-name">{document.filename}</span>
              <span className={`status ${document.status}`}>
                {document.status}
              </span>
            </button>
          ))}
          {documents.length === 0 && (
            <p className="empty-copy">No PDFs uploaded yet</p>
          )}
        </div>

        {selected && (
          <div className="document-actions">
            <span>{selected.page_count} pages</span>
            <button onClick={deleteDocument}>Delete</button>
          </div>
        )}
      </aside>

      <section className="chat-panel">
        <header className="topbar">
          <div>
            <h2>{selected?.filename || "Chat workspace"}</h2>
            <p>
              {selected
                ? `${selected.page_count} pages · ${selected.chunk_count} chunks`
                : "Upload a PDF or ask across all documents"}
            </p>
          </div>
          <div className="topbar-actions">
            <label className="mode-control">
              Retrieval
              <select
                value={retrievalMode}
                onChange={(event) => setRetrievalMode(event.target.value)}
              >
                <option value="hybrid">Hybrid</option>
                <option value="vector">Vector</option>
                <option value="bm25">BM25</option>
              </select>
            </label>
            <button
              type="button"
              className={`voice-toggle ${voiceReply ? "active" : ""}`}
              onClick={() => {
                if (voiceReply) stopSpeaking();
                setVoiceReply((current) => !current);
              }}
              title="Toggle spoken assistant replies"
            >
              {voiceReply ? "Voice On" : "Voice Off"}
            </button>
            <button
              type="button"
              className="theme-toggle"
              onClick={toggleTheme}
              title={`Switch to ${theme === "dark" ? "light" : "dark"} mode`}
            >
              {theme === "dark" ? "Light mode" : "Dark mode"}
            </button>
          </div>
        </header>

        <div className="messages">
          {messages.length === 0 ? (
            <div className="welcome">
              <div className="welcome-icon">P</div>
              <h3>Ask about your documents</h3>
              <p>
                Type or click the mic button to ask a question. Answers are
                checked against retrieved PDF evidence and read aloud when Voice
                is enabled.
              </p>
            </div>
          ) : (
            messages.map((message, index) => (
              <article key={index} className={`message ${message.role}`}>
                {message.role === "assistant" ? (
                  <>
                    <p>
                      {message.content || (chatting ? "Searching sources..." : "")}
                    </p>
                    {message.content && (
                      <button
                        type="button"
                        className="speak-button"
                        onClick={() => speakText(message.content, index)}
                      >
                        {speakingIndex === index ? "Stop audio" : "Read aloud"}
                      </button>
                    )}
                    {message.result && <AnswerDetails result={message.result} />}
                  </>
                ) : (
                  <p>{message.content}</p>
                )}
              </article>
            ))
          )}
          <div ref={messagesEnd} />
        </div>

        {error && <div className="error-banner">{error}</div>}

        <form className="composer" onSubmit={sendQuestion}>
          <button
            type="button"
            className={`mic-button ${listening ? "listening" : ""}`}
            onClick={toggleListening}
            disabled={chatting}
            title={listening ? "Stop listening" : "Ask with voice"}
          >
            {listening ? "■" : "🎤"}
          </button>
          <input
            value={question}
            onChange={(event) => setQuestion(event.target.value)}
            placeholder={
              listening
                ? "Listening... speak your question"
                : selected
                  ? "Ask a question about this PDF..."
                  : "Ask a question..."
            }
            disabled={chatting}
          />
          <button type="submit" disabled={chatting || !question.trim()}>
            Send
          </button>
        </form>
      </section>

      <aside className="insights">
        <h3>Study insights</h3>
        <div className="metric-grid">
          <div className="metric">
            <span>Queries</span>
            <strong>{analytics?.total_queries ?? 0}</strong>
          </div>
          <div className="metric">
            <span>Faithfulness</span>
            <strong>
              {Math.round(analytics?.average_faithfulness ?? 0)}%
            </strong>
          </div>
          <div className="metric">
            <span>Abstentions</span>
            <strong>{analytics?.abstention_count ?? 0}</strong>
          </div>
        </div>

        <div className="insight-section">
          <h4>Knowledge gaps</h4>
          {gaps.slice(0, 5).map((gap) => (
            <p key={gap.id}>{gap.question}</p>
          ))}
          {gaps.length === 0 && (
            <p className="muted">No knowledge gaps recorded</p>
          )}
        </div>
      </aside>
    </main>
  );
}

function AnswerDetails({ result }) {
  const verification = result.verification;
  const verdictClass = verification.verdict.toLowerCase().replaceAll(" ", "-");

  return (
    <div className="answer-details">
      <div className="verification-row">
        <span className={`verdict ${verdictClass}`}>
          {verification.verdict}
        </span>
        <span>{verification.faithfulness}% faithful</span>
        {result.debug?.total_latency_ms !== undefined && (
          <span>{result.debug.total_latency_ms.toFixed(0)} ms</span>
        )}
      </div>

      {result.debug?.rewritten_query && (
        <p className="muted">Search query: {result.debug.rewritten_query}</p>
      )}

      {result.sources?.length > 0 && (
        <details>
          <summary>Sources ({result.sources.length})</summary>
          {result.sources.map((source, index) => (
            <div className="source-card" key={source.chunk_id || index}>
              <strong>
                {source.filename} · Page {source.page}
              </strong>
              <p>{source.text}</p>
              {source.cosine_score !== undefined && (
                <span>Similarity: {source.cosine_score.toFixed(3)}</span>
              )}
            </div>
          ))}
        </details>
      )}
    </div>
  );
}

createRoot(document.getElementById("root")).render(
  <React.StrictMode>
    <App />
  </React.StrictMode>
);