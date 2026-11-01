import { useState } from "react";
import "./App.css";

const API_BASE_URL = "http://127.0.0.1:8000";

function App() {
  const [file, setFile] = useState(null);
  const [question, setQuestion] = useState("");
  const [answer, setAnswer] = useState("");
  const [sources, setSources] = useState([]);
  const [uploadStatus, setUploadStatus] = useState("");
  const [loading, setLoading] = useState(false);

  // --------------------------------------------------
  // Upload PDF
  // --------------------------------------------------

  const handleUpload = async () => {
    if (!file) {
      setUploadStatus("Please select a PDF first.");
      return;
    }

    const formData = new FormData();
    formData.append("file", file);

    setUploadStatus("Uploading...");

    try {
      const response = await fetch(
        `${API_BASE_URL}/documents/upload`,
        {
          method: "POST",
          body: formData,
        }
      );

      const data = await response.json();

      if (!response.ok) {
        throw new Error(
          typeof data.detail === "string"
            ? data.detail
            : data.detail?.message || "Upload failed."
        );
      }

      setUploadStatus(
        data.message || "Document uploaded successfully."
      );

      setFile(null);
    } catch (error) {
      console.error("Upload error:", error);

      setUploadStatus(
        `Upload failed: ${error.message}`
      );
    }
  };

  // --------------------------------------------------
  // Ask Question
  // --------------------------------------------------

  const handleAsk = async () => {
    if (!question.trim()) {
      setAnswer("Please enter a question.");
      return;
    }

    setLoading(true);
    setAnswer("");
    setSources([]);

    try {
      /*
       * IMPORTANT:
       * Backend endpoint is /query
       * NOT /query/query
       */

      const response = await fetch(
        `${API_BASE_URL}/query`,
        {
          method: "POST",
          headers: {
            "Content-Type": "application/json",
          },
          body: JSON.stringify({
            question: question.trim(),
          }),
        }
      );

      const data = await response.json();

      if (!response.ok) {
        throw new Error(
          typeof data.detail === "string"
            ? data.detail
            : data.detail?.message || "Something went wrong."
        );
      }

      setAnswer(
        data.answer || "No answer returned."
      );

      /*
       * Support the sources returned by the backend.
       */
      setSources(
        data.sources ||
        data.retrieved_chunks ||
        []
      );

    } catch (error) {
      console.error("Query error:", error);

      setAnswer(
        `Error: ${error.message}`
      );
    } finally {
      setLoading(false);
    }
  };

  // --------------------------------------------------
  // Enter key handling
  // --------------------------------------------------

  const handleKeyDown = (event) => {
    if (
      event.key === "Enter" &&
      !event.shiftKey
    ) {
      event.preventDefault();
      handleAsk();
    }
  };

  // --------------------------------------------------
  // UI
  // --------------------------------------------------

  return (
    <div className="app">

      {/* Header */}

      <header className="header">
        <div>
          <h1>Enterprise RAG</h1>

          <p>
            Ask questions about your company documents
          </p>
        </div>
      </header>


      <main className="container">

        {/* ==================================================
            UPLOAD SECTION
        ================================================== */}

        <section className="card">

          <h2>Upload Documents</h2>

          <p className="description">
            Upload a PDF to add it to the
            enterprise knowledge base.
          </p>

          <div className="upload-row">

            <input
              type="file"
              accept=".pdf"
              onChange={(event) => {
                setFile(
                  event.target.files?.[0] || null
                );

                setUploadStatus("");
              }}
            />

            <button
              className="primary-button"
              onClick={handleUpload}
              disabled={!file}
            >
              Upload PDF
            </button>

          </div>

          {file && (
            <p className="status">
              Selected: {file.name}
            </p>
          )}

          {uploadStatus && (
            <p className="status">
              {uploadStatus}
            </p>
          )}

        </section>


        {/* ==================================================
            QUESTION SECTION
        ================================================== */}

        <section className="card">

          <h2>Ask a Question</h2>

          <textarea
            value={question}
            onChange={(event) =>
              setQuestion(event.target.value)
            }
            onKeyDown={handleKeyDown}
            placeholder="e.g. What is the maternity leave policy?"
            rows="4"
          />

          <div className="ask-row">

            <button
              className="primary-button"
              onClick={handleAsk}
              disabled={
                loading ||
                !question.trim()
              }
            >
              {loading
                ? "Searching..."
                : "Ask Question"}
            </button>

          </div>

        </section>


        {/* ==================================================
            ANSWER SECTION
        ================================================== */}

        {answer && (
          <section className="card answer-card">

            <h2>Answer</h2>

            <div className="answer">
              {answer}
            </div>


            {/* ==================================================
                SOURCES
            ================================================== */}

            {sources.length > 0 && (

              <div className="sources">

                <h3>Sources</h3>

                {sources.map(
                  (source, index) => {

                    /*
                     * Handle different possible
                     * backend source formats.
                     */

                    const sourceName =
                      source.source ||
                      source.metadata?.source ||
                      source.document ||
                      "Unknown document";

                    const pageNumber =
                      source.page_number ||
                      source.metadata?.page_number ||
                      source.page ||
                      null;

                    const distance =
                      source.distance ??
                      source.metadata?.distance ??
                      null;

                    return (
                      <div
                        className="source"
                        key={index}
                      >

                        <strong>
                          {sourceName}
                        </strong>

                        {pageNumber && (
                          <span>
                            Page {pageNumber}
                          </span>
                        )}

                        {distance !== null && (
                          <span>
                            Distance:{" "}
                            {Number(distance).toFixed(3)}
                          </span>
                        )}

                      </div>
                    );
                  }
                )}

              </div>

            )}

          </section>
        )}

      </main>

    </div>
  );
}

export default App;