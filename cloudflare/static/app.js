(() => {
  "use strict";

  // Cloudflare Worker copy: upload limit is 4 MiB.
  const MAX_FILE_SIZE = 4 * 1024 * 1024;
  const state = {
    documents: [],
    documentsStatus: "loading",
    documentsError: "",
    selectedDocumentId: null,
    selectedFile: null,
    isSending: false,
    isUploading: false,
    history: [],
  };

  const elements = {
    documentList: document.getElementById("document-list"),
    documentLoading: document.getElementById("documents-loading"),
    documentEmpty: document.getElementById("documents-empty"),
    documentError: document.getElementById("documents-error"),
    documentErrorMessage: document.getElementById("documents-error-message"),
    documentCount: document.getElementById("document-count"),
    selectedDocumentTitle: document.getElementById("selected-document-title"),
    selectedDocumentMeta: document.getElementById("selected-document-meta"),
    fileInput: document.getElementById("pdf-input"),
    selectedFile: document.getElementById("selected-file"),
    uploadButton: document.getElementById("upload-button"),
    uploadStatus: document.getElementById("upload-status"),
    messages: document.getElementById("messages"),
    chatForm: document.getElementById("chat-form"),
    questionInput: document.getElementById("question-input"),
    sendButton: document.getElementById("send-button"),
    chatStatus: document.getElementById("chat-status"),
    chatState: document.getElementById("chat-state"),
  };

  const selectedDocument = () =>
    state.documents.find((docRecord) => docRecord.document_id === state.selectedDocumentId) || null;

  const setStatus = (element, message, kind = "") => {
    element.textContent = message;
    element.classList.remove("is-error", "is-success");
    if (kind) {
      element.classList.add(`is-${kind}`);
    }
  };

  const formatDetail = (payload, fallback) => {
    if (!payload) {
      return fallback;
    }
    const detail = payload.detail;
    if (typeof detail === "string" && detail.trim()) {
      return detail;
    }
    if (Array.isArray(detail)) {
      const messages = detail
        .map((item) => (item && typeof item.msg === "string" ? item.msg : null))
        .filter(Boolean);
      if (messages.length) {
        return messages.join(" ");
      }
    }
    return fallback;
  };

  const requestJSON = async (url, options = {}) => {
    let response;
    try {
      response = await fetch(url, options);
    } catch {
      throw new Error("Không thể kết nối tới server. Vui lòng kiểm tra ứng dụng đang chạy.");
    }

    let payload = null;
    try {
      payload = await response.json();
    } catch {
      payload = null;
    }

    if (!response.ok) {
      throw new Error(
        formatDetail(payload, `Yêu cầu thất bại (HTTP ${response.status}). Vui lòng thử lại.`)
      );
    }
    return payload;
  };

  const updateChatAvailability = () => {
    const ready = Boolean(state.selectedDocumentId) && !state.isSending;
    elements.questionInput.disabled = !state.selectedDocumentId;
    elements.sendButton.disabled = !ready;
    elements.chatState.textContent = state.isSending ? "Đang xử lý" : "Sẵn sàng";
    elements.chatState.style.opacity = state.isSending ? "0.7" : "1";
  };

  const renderSelectedDocument = () => {
    const documentInfo = selectedDocument();
    if (!documentInfo) {
      elements.selectedDocumentTitle.textContent = "Chọn một tài liệu";
      elements.selectedDocumentMeta.textContent = "Câu trả lời chỉ dựa trên tài liệu đang chọn.";
    } else {
      elements.selectedDocumentTitle.textContent =
        documentInfo.document_name || "Tài liệu không tên";
      elements.selectedDocumentMeta.textContent =
        `${documentInfo.chunk_count} chunks · Câu trả lời chỉ dựa trên tài liệu này.`;
    }
    updateChatAvailability();
  };

  const renderDocuments = () => {
    const hasDocuments = state.documents.length > 0;
    const isReady = state.documentsStatus === "ready";

    elements.documentList.replaceChildren();
    elements.documentCount.textContent = String(state.documents.length);
    elements.documentLoading.hidden = state.documentsStatus !== "loading";
    elements.documentEmpty.hidden = !(isReady && !hasDocuments);
    elements.documentError.hidden = state.documentsStatus !== "error";
    elements.documentErrorMessage.textContent =
      state.documentsError || "Vui lòng thử lại sau.";
    elements.documentList.hidden = !(isReady && hasDocuments);

    if (!isReady || !hasDocuments) {
      return;
    }

    for (const documentInfo of state.documents) {
      const button = document.createElement("button");
      button.type = "button";
      button.className = "document-item";
      button.setAttribute("role", "listitem");
      button.dataset.documentId = documentInfo.document_id;

      const name = document.createElement("span");
      name.className = "document-name";
      name.textContent = documentInfo.document_name || "Tài liệu không tên";

      const chunks = document.createElement("span");
      chunks.className = "document-chunks";
      chunks.textContent = `${documentInfo.chunk_count} chunks`;

      const index = document.createElement("span");
      index.className = "document-index";
      index.textContent = documentInfo.document_id.slice(0, 12);

      button.append(name, chunks, index);
      if (documentInfo.document_id === state.selectedDocumentId) {
        button.classList.add("is-selected");
        button.setAttribute("aria-pressed", "true");
      } else {
        button.setAttribute("aria-pressed", "false");
      }

      button.addEventListener("click", () => {
        if (state.isSending) {
          return;
        }
        state.selectedDocumentId = documentInfo.document_id;
        renderDocuments();
        renderSelectedDocument();
        setStatus(elements.chatStatus, "");
      });

      elements.documentList.append(button);
    }
  };

  const loadDocuments = async (preferredDocumentId = null) => {
    state.documentsStatus = "loading";
    state.documentsError = "";
    renderDocuments();

    try {
      const payload = await requestJSON("/documents");
      state.documents = Array.isArray(payload?.documents) ? payload.documents : [];
      const availableIds = new Set(state.documents.map((docRecord) => docRecord.document_id));
      const candidate = preferredDocumentId || state.selectedDocumentId;
      state.selectedDocumentId = availableIds.has(candidate)
        ? candidate
        : (state.documents[0]?.document_id || null);
      state.documentsStatus = "ready";
      renderDocuments();
      renderSelectedDocument();
    } catch (error) {
      state.documents = [];
      state.documentsStatus = "error";
      state.documentsError = error.message;
      state.selectedDocumentId = null;
      renderDocuments();
      renderSelectedDocument();
      throw error;
    }
  };

  const setSelectedFile = (file) => {
    state.selectedFile = file || null;
    elements.uploadButton.disabled = !state.selectedFile;
    elements.selectedFile.textContent = state.selectedFile
      ? `${state.selectedFile.name} · ${(state.selectedFile.size / (1024 * 1024)).toFixed(2)} MB`
      : "";
  };

  const uploadPDF = async () => {
    if (state.isUploading || !state.selectedFile) {
      return;
    }

    const file = state.selectedFile;
    const lowerName = file.name.toLowerCase();
    if (!lowerName.endsWith(".pdf")) {
      setStatus(elements.uploadStatus, "Chỉ nhận file có phần mở rộng .pdf.", "error");
      return;
    }
    if (file.size > MAX_FILE_SIZE) {
      setStatus(elements.uploadStatus, "File vượt quá giới hạn 4 MB.", "error");
      return;
    }

    state.isUploading = true;
    elements.uploadButton.disabled = true;
    setStatus(elements.uploadStatus, "Đang tải lên và xử lý PDF...");
    const formData = new FormData();
    formData.append("file", file);

    try {
      let payload;
      try {
        payload = await requestJSON("/upload-pdf", {
          method: "POST",
          body: formData,
        });
      } catch (error) {
        setStatus(elements.uploadStatus, error.message, "error");
        return;
      }

      // The server has accepted the upload from this point onward. A later
      // refresh/rendering failure must not be reported as an upload failure.
      const acceptedMessage =
        (payload && typeof payload.message === "string" && payload.message) ||
        "Đã nạp tài liệu.";
      const documentId =
        payload && typeof payload.document_id === "string" ? payload.document_id : null;
      setStatus(elements.uploadStatus, acceptedMessage, "success");
      elements.fileInput.value = "";
      setSelectedFile(null);

      try {
        await loadDocuments(documentId);
      } catch (refreshError) {
        setStatus(
          elements.uploadStatus,
          `${acceptedMessage} Không thể làm mới danh sách tài liệu; vui lòng tải lại trang.`,
          "success"
        );
      }
    } finally {
      state.isUploading = false;
      elements.uploadButton.disabled = !state.selectedFile;
    }
  };

  const clearWelcome = () => {
    const welcome = elements.messages.querySelector(".welcome-card");
    if (welcome) {
      welcome.remove();
    }
  };

  const scrollMessages = () => {
    elements.messages.scrollTop = elements.messages.scrollHeight;
  };

  const appendMessage = (role, text, metadata = "") => {
    clearWelcome();
    const bubble = document.createElement("div");
    bubble.className = `message ${role}`;
    bubble.textContent = text;

    if (metadata) {
      const meta = document.createElement("div");
      meta.className = "message-meta";
      meta.textContent = metadata;
      bubble.append(meta);
    }

    elements.messages.append(bubble);
    scrollMessages();
    return bubble;
  };

  const appendLoading = () => {
    clearWelcome();
    const bubble = document.createElement("div");
    bubble.className = "message assistant loading loading-dots";
    bubble.textContent = "Đang trả lời";
    elements.messages.append(bubble);
    scrollMessages();
    return bubble;
  };

  const formatAnswerMetadata = (payload) => {
    const parts = [];
    if (payload.model) {
      parts.push(`Model: ${payload.model}`);
    }
    if (typeof payload.response_time_seconds === "number") {
      parts.push(`${payload.response_time_seconds.toFixed(2)}s`);
    }

    const usage = payload.usage && typeof payload.usage === "object" ? payload.usage : {};
    if (Number.isFinite(usage.total_tokens)) {
      parts.push(`${usage.total_tokens} tokens`);
    } else if (Number.isFinite(usage.prompt_tokens) || Number.isFinite(usage.completion_tokens)) {
      parts.push(`${usage.prompt_tokens || 0} + ${usage.completion_tokens || 0} tokens`);
    }

    return parts.join(" · ");
  };

  const askQuestion = async (event) => {
    event.preventDefault();
    if (state.isSending) {
      return;
    }

    const question = elements.questionInput.value.trim();
    if (!question) {
      setStatus(elements.chatStatus, "Vui lòng nhập câu hỏi.", "error");
      return;
    }
    if (!state.selectedDocumentId) {
      setStatus(elements.chatStatus, "Hãy chọn một tài liệu trước khi hỏi.", "error");
      return;
    }

    const documentInfo = selectedDocument();
    state.isSending = true;
    state.history.push({ role: "user", content: question });
    elements.questionInput.value = "";
    setStatus(elements.chatStatus, "");
    updateChatAvailability();
    elements.messages.setAttribute("aria-busy", "true");
    appendMessage("user", question);
    const loading = appendLoading();

    try {
      const payload = await requestJSON("/ask", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          question,
          document_id: state.selectedDocumentId,
          document_name: documentInfo?.document_name || null,
        }),
      });

      loading.remove();
      const answer = typeof payload.answer === "string" ? payload.answer : "";
      if (!answer.trim()) {
        throw new Error("Server trả về câu trả lời rỗng. Vui lòng thử lại.");
      }
      appendMessage("assistant", answer, formatAnswerMetadata(payload));
      state.history.push({ role: "assistant", content: answer, metadata: payload });
    } catch (error) {
      loading.remove();
      appendMessage("assistant error", error.message);
      setStatus(elements.chatStatus, error.message, "error");
    } finally {
      state.isSending = false;
      elements.messages.setAttribute("aria-busy", "false");
      updateChatAvailability();
    }
  };

  elements.fileInput.addEventListener("change", () => {
    const file = elements.fileInput.files?.[0] || null;
    setSelectedFile(file);
    if (file) {
      setStatus(elements.uploadStatus, "");
    }
  });

  elements.uploadButton.addEventListener("click", uploadPDF);
  elements.chatForm.addEventListener("submit", askQuestion);

  elements.questionInput.addEventListener("keydown", (event) => {
    if (event.key === "Enter" && !event.shiftKey && !event.isComposing) {
      event.preventDefault();
      if (!elements.sendButton.disabled) {
        elements.chatForm.requestSubmit();
      }
    }
  });

  loadDocuments().catch(() => {
    // The library error state is rendered by loadDocuments().
  });
})();
