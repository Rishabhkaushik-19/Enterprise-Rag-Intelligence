
const API = "/api";

let queryCount = 0;
let documentsCache = [];

// -----------------------------
// GENERAL HELPERS
// -----------------------------

async function apiRequest(endpoint, options = {}) {
    const response = await fetch(`${API}${endpoint}`, options);

    const contentType = response.headers.get("content-type") || "";
    const data = contentType.includes("application/json")
        ? await response.json()
        : await response.text();

    if (!response.ok) {
        const detail = typeof data === "object"
            ? JSON.stringify(data.detail || data)
            : data;

        throw new Error(detail || `Request failed: ${response.status}`);
    }

    return data;
}

function showMessage(elementId, message, type = "success") {
    const element = document.getElementById(elementId);
    element.textContent = message;
    element.className = `message ${type}`;
}

function escapeHTML(value) {
    return String(value ?? "").replace(/[&<>"']/g, char => ({
        "&": "&amp;",
        "<": "&lt;",
        ">": "&gt;",
        '"': "&quot;",
        "'": "&#39;"
    })[char]);
}

// -----------------------------
// NAVIGATION
// -----------------------------

function navigateTo(page) {
    document.querySelectorAll(".page-section").forEach(section => {
        section.classList.toggle("active", section.id === `page-${page}`);
    });

    document.querySelectorAll(".nav-item").forEach(button => {
        button.classList.toggle("active", button.dataset.page === page);
    });

    const labels = {
        overview: "Overview",
        documents: "Documents",
        chat: "AI Workspace",
        evaluation: "Evaluation Lab"
    };

    document.getElementById("breadcrumb").textContent =
        `Workspace / ${labels[page] || page}`;

    if (page === "overview") loadOverview();
    if (page === "documents") loadDocuments();
    if (page === "chat") loadChatDocuments();
    if (page === "evaluation") loadEvaluationReport();
}

function initializeNavigation() {
    document.querySelectorAll("[data-page]").forEach(button => {
        button.addEventListener("click", () => {
            navigateTo(button.dataset.page);
        });
    });

    document.querySelectorAll("[data-navigate]").forEach(button => {
        button.addEventListener("click", () => {
            navigateTo(button.dataset.navigate);
        });
    });
}

// -----------------------------
// HEALTH CHECK
// -----------------------------

async function checkBackendHealth() {
    const statusText = document.getElementById("system-status");
    const statusDot = document.querySelector(".status-dot");

    try {
        await apiRequest("/health");

        statusText.textContent = "Backend connected";
        statusDot.classList.add("online");
        statusDot.classList.remove("offline");
    } catch (error) {
        statusText.textContent = "Backend unavailable";
        statusDot.classList.add("offline");
        statusDot.classList.remove("online");
        console.error("Health check failed:", error);
    }
}

// -----------------------------
// DOCUMENT MANAGEMENT
// -----------------------------

async function loadDocuments() {
    const table = document.getElementById("documents-table");

    table.innerHTML = `
        <tr><td colspan="4" class="empty-state">Loading documents...</td></tr>
    `;

    try {
        const data = await apiRequest("/documents/");

        // Supports either a direct list or a {"documents": [...]} response.
        const documents = Array.isArray(data)
            ? data
            : (data.documents || []);

        documentsCache = documents;

        if (!documents.length) {
            table.innerHTML = `
                <tr><td colspan="4" class="empty-state">
                    No documents found. Upload your first document.
                </td></tr>
            `;
            return;
        }

        table.innerHTML = documents.map(doc => `
            <tr>
                <td class="file-name">${escapeHTML(doc.filename || "Unnamed document")}</td>
                <td>${escapeHTML(doc.file_type || "—")}</td>
                <td>${escapeHTML(doc.total_chunks ?? doc.chunk_count ?? doc.chunks ?? "—")}</td>
                <td class="id-cell" title="${escapeHTML(doc.document_id)}">
                    ${escapeHTML(doc.document_id || "—")}
                </td>
            </tr>
        `).join("");

    } catch (error) {
        table.innerHTML = `
            <tr><td colspan="4" class="empty-state">
                Failed to load documents: ${escapeHTML(error.message)}
            </td></tr>
        `;
    }
}

async function uploadDocument(event) {
    event.preventDefault();

    const fileInput = document.getElementById("document-file");
    const button = document.getElementById("upload-btn");
    const file = fileInput.files[0];

    if (!file) {
        showMessage("upload-message", "Please select a document.", "error");
        return;
    }

    if (file.size > 20 * 1024 * 1024) {
        showMessage("upload-message", "File exceeds the 20 MB limit.", "error");
        return;
    }

    button.disabled = true;
    button.textContent = "Processing document...";

    const formData = new FormData();
    formData.append("file", file);

    try {
        const result = await apiRequest("/documents/upload", {
            method: "POST",
            body: formData
        });

        showMessage(
            "upload-message",
            `Successfully processed ${result.filename}. ${result.stored_chunks} chunks stored.`,
            "success"
        );

        fileInput.value = "";
        document.getElementById("file-label").textContent =
            "Choose a document to upload";

        await loadDocuments();
        await loadOverview();

    } catch (error) {
        showMessage(
            "upload-message",
            `Upload failed: ${error.message}`,
            "error"
        );
    } finally {
        button.disabled = false;
        button.textContent = "Upload and process";
    }
}

// -----------------------------
// OVERVIEW
// -----------------------------

async function loadOverview() {
    try {
        const data = await apiRequest("/documents/");
        const documents = Array.isArray(data)
            ? data
            : (data.documents || []);

        documentsCache = documents;

        const totalChunks = documents.reduce((total, doc) => {
            return total + Number(
                doc.total_chunks ?? doc.chunk_count ?? doc.chunks ?? 0
            );
        }, 0);

        document.getElementById("stat-documents").textContent =
            documents.length;

        document.getElementById("stat-chunks").textContent =
            totalChunks;

    } catch (error) {
        console.error("Overview loading error:", error);
    }

    document.getElementById("stat-queries").textContent = queryCount;
}

// -----------------------------
// CHAT DOCUMENT SELECTOR
// -----------------------------

async function loadChatDocuments() {
    const selector = document.getElementById("chat-document");

    try {
        const data = await apiRequest("/documents/");
        const documents = Array.isArray(data)
            ? data
            : (data.documents || []);

        documentsCache = documents;

        const previousValue = selector.value;

        selector.innerHTML = `<option value="">All documents</option>`;

        documents.forEach(doc => {
            const option = document.createElement("option");
            option.value = doc.document_id;
            option.textContent = doc.filename || doc.document_id;
            selector.appendChild(option);
        });

        if (documents.some(doc => doc.document_id === previousValue)) {
            selector.value = previousValue;
        }

    } catch (error) {
        console.error("Could not load chat documents:", error);
    }
}

// -----------------------------
// CHAT
// -----------------------------

function appendChatMessage(role, content, citations = []) {
    const container = document.getElementById("chat-messages");

    const welcome = container.querySelector(".welcome-message");
    if (welcome) welcome.remove();

    const message = document.createElement("div");
    message.className = `chat-message ${role}`;

    let html = `
        <div class="message-role">
            ${role === "user" ? "You" : "RAG Assistant"}
        </div>
        <div>${escapeHTML(content)}</div>
    `;

    if (role === "assistant" && citations.length) {
        html += `
            <div class="citations">
                <h4>Sources (${citations.length})</h4>
                ${citations.map((citation, index) => `
                    <div class="citation-item">
                        <strong>[${index + 1}] ${escapeHTML(citation.filename || "Source document")}</strong>
                        <div>Pages: ${
                            escapeHTML(
                                (citation.page_numbers || []).join(", ") || "Not specified"
                            )
                        }</div>
                        <div>Chunk ID: ${escapeHTML(citation.chunk_id || "—")}</div>
                    </div>
                `).join("")}
            </div>
        `;
    }

    message.innerHTML = html;
    container.appendChild(message);
    container.scrollTop = container.scrollHeight;
}

async function sendChatMessage(event) {
    event.preventDefault();

    const input = document.getElementById("chat-question");
    const button = document.getElementById("chat-send");

    const question = input.value.trim();
    if (!question) return;

    const documentId = document.getElementById("chat-document").value;

    appendChatMessage("user", question);
    input.value = "";

    button.disabled = true;
    button.textContent = "Thinking...";

    try {
        const payload = { question };

        if (documentId) {
            payload.document_id = documentId;
        }

        const result = await apiRequest("/chat/", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify(payload)
        });

        let answer = result.answer || "No answer returned.";

        if (result.insufficient_context) {
            answer += "\n\nThe system could not find sufficient supporting context.";
        }

        appendChatMessage(
            "assistant",
            answer,
            result.citations || []
        );

        queryCount++;
        document.getElementById("stat-queries").textContent = queryCount;

    } catch (error) {
        appendChatMessage(
            "assistant",
            `Request failed: ${error.message}`
        );
    } finally {
        button.disabled = false;
        button.textContent = "Send ↑";
        input.focus();
    }
}

// -----------------------------
// EVALUATION
// -----------------------------

function renderEvaluationReport(response) {
    const container = document.getElementById("evaluation-results");

    const report = response.report || response;
    const summary = report.summary || {};

    const metricGroups = {
        "Retrieval Metrics": summary.retrieval_metrics || {},
        "Generation Metrics": summary.generation_metrics || {}
    };

    let html = `
        <div class="evaluation-grid">
            <div class="metric-card">
                <span>Total Questions</span>
                <strong>${summary.total_questions ?? 0}</strong>
            </div>
            <div class="metric-card">
                <span>Average Retrieval Latency</span>
                <strong>${summary.average_retrieval_latency_seconds ?? 0}s</strong>
            </div>
            <div class="metric-card">
                <span>Average End-to-End Latency</span>
                <strong>${summary.average_end_to_end_latency_seconds ?? 0}s</strong>
            </div>
        </div>
    `;

    for (const [groupName, metrics] of Object.entries(metricGroups)) {
        html += `<h3 class="report-details">${groupName}</h3><div class="evaluation-grid">`;

        for (const [name, value] of Object.entries(metrics)) {
            html += `
                <div class="metric-card">
                    <span>${escapeHTML(name)}</span>
                    <strong>${Number(value).toFixed(3)}</strong>
                </div>
            `;
        }

        html += `</div>`;
    }

    html += `
        <div class="panel report-details">
            <h3>Individual question results</h3>
            <pre class="report-json">${escapeHTML(JSON.stringify(report.results || [], null, 2))}</pre>
        </div>
    `;

    container.innerHTML = html;
}

async function loadEvaluationReport() {
    const container = document.getElementById("evaluation-results");

    try {
        const report = await apiRequest("/evaluation/report");
        renderEvaluationReport(report);
    } catch (error) {
        container.innerHTML = `
            <div class="panel empty-state">
                No saved evaluation report found. Run an evaluation to generate one.
            </div>
        `;
    }
}

async function runEvaluation() {
    const button = document.getElementById("run-evaluation");

    button.disabled = true;
    button.textContent = "Evaluating...";

    document.getElementById("evaluation-message").className = "message hidden";

    try {
        const report = await apiRequest("/evaluation/run", {
            method: "POST"
        });

        renderEvaluationReport(report);

        showMessage(
            "evaluation-message",
            "Evaluation completed successfully. Your report has been saved.",
            "success"
        );

    } catch (error) {
        showMessage(
            "evaluation-message",
            `Evaluation failed: ${error.message}`,
            "error"
        );
    } finally {
        button.disabled = false;
        button.textContent = "Run evaluation →";
    }
}

// -----------------------------
// INITIALIZATION
// -----------------------------

document.addEventListener("DOMContentLoaded", () => {
    initializeNavigation();

    document.getElementById("upload-form")
        .addEventListener("submit", uploadDocument);

    document.getElementById("chat-form")
        .addEventListener("submit", sendChatMessage);

    document.getElementById("run-evaluation")
        .addEventListener("click", runEvaluation);

    document.getElementById("refresh-documents")
        .addEventListener("click", loadDocuments);

    document.getElementById("refresh-overview")
        .addEventListener("click", loadOverview);

    document.getElementById("refresh-evaluation")
        .addEventListener("click", loadEvaluationReport);

    document.getElementById("document-file")
        .addEventListener("change", event => {
            const file = event.target.files[0];
            document.getElementById("file-label").textContent =
                file ? file.name : "Choose a document to upload";
        });

    checkBackendHealth();
    loadOverview();
});
