(() => {
  "use strict";

  // Cloudflare Worker copy: upload limit is 4 MiB.
  const MAX_FILE_SIZE = 4 * 1024 * 1024;
  const DOCUMENTS_PAGE_SIZE = 50;
  const PENDING_INDEXING_STATUSES = new Set(["verifying", "queued", "running"]);
  const STATUS_POLL_INTERVAL_MS = 15000;
  const STATUS_POLL_MAX_BACKOFF_MS = 60000;

  const state = {
    documents: [],
    documentsStatus: "idle",
    documentsError: "",
    documentsPagination: {
      page: 0,
      pageSize: DOCUMENTS_PAGE_SIZE,
      hasMore: false,
      nextPage: null,
    },
    isLoadingMore: false,
    selectedDocumentId: null,
    selectedFile: null,
    isSending: false,
    isUploading: false,
    history: [],
    isAuthenticated: false,
  };

  const elements = {
    authScreen: document.getElementById("auth-screen"),
    authLoading: document.getElementById("auth-loading"),
    authError: document.getElementById("auth-error"),
    authErrorMessage: document.getElementById("auth-error-message"),
    authRetryButton: document.getElementById("auth-retry-button"),
    authForms: document.getElementById("auth-forms"),
    authStatusMessage: document.getElementById("auth-status-message"),
    showSignIn: document.getElementById("show-sign-in"),
    showSignUp: document.getElementById("show-sign-up"),
    signInForm: document.getElementById("sign-in-form"),
    signInEmail: document.getElementById("sign-in-email"),
    signInPassword: document.getElementById("sign-in-password"),
    signInSubmit: document.getElementById("sign-in-submit"),
    signInStatus: document.getElementById("sign-in-status"),
    signUpForm: document.getElementById("sign-up-form"),
    signUpEmail: document.getElementById("sign-up-email"),
    signUpPassword: document.getElementById("sign-up-password"),
    signUpSubmit: document.getElementById("sign-up-submit"),
    signUpStatus: document.getElementById("sign-up-status"),
    appShell: document.getElementById("app-shell"),
    accountControls: document.getElementById("account-controls"),
    authUserEmail: document.getElementById("auth-user-email"),
    signOutButton: document.getElementById("sign-out-button"),
    documentList: document.getElementById("document-list"),
    documentLoading: document.getElementById("documents-loading"),
    documentEmpty: document.getElementById("documents-empty"),
    documentError: document.getElementById("documents-error"),
    documentErrorMessage: document.getElementById("documents-error-message"),
    documentCount: document.getElementById("document-count"),
    loadMoreButton: document.getElementById("load-more-button"),
    documentsPaginationStatus: document.getElementById("documents-pagination-status"),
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

  let supabaseClient = null;
  let authListenerRegistered = false;
  let authTask = Promise.resolve();
  let authEpoch = 0;
  let authEventSequence = 0;
  let activeUserId = null;
  let activeSession = null;
  let pendingAuthUserId = null;
  let localSignOutState = null;
  let localSignOutSequence = 0;
  let documentsRequestGeneration = 0;
  let isAuthInitializing = false;
  let statusPollTimer = null;
  let statusPollGeneration = 0;
  let statusPollInFlight = false;
  let statusPollErrors = 0;
  const activeControllers = new Set();
  const authEventWaiters = new Set();

  const isAbortError = (error) => Boolean(error && error.name === "AbortError");

  const createAuthError = (message) => {
    const error = new Error(message);
    error.isAuthError = true;
    return error;
  };

  const createStaleAuthError = () => {
    const error = new Error("Bỏ qua phản hồi thuộc phiên xác thực cũ.");
    error.isStaleAuthError = true;
    return error;
  };

  const isStaleAuthError = (error) => Boolean(error && error.isStaleAuthError);

  const notifyAuthEventWaiters = () => {
    const waiters = [...authEventWaiters];
    authEventWaiters.clear();
    for (const resolve of waiters) {
      resolve();
    }
  };

  const raceWithAuthEvent = async (promise, eventSequence) => {
    let cancel = null;
    const cancellation = new Promise((resolve) => {
      cancel = () => resolve({ cancelled: true });
      authEventWaiters.add(cancel);
    });
    try {
      const outcome = await Promise.race([
        Promise.resolve(promise).then(
          (value) => ({ value }),
          (error) => ({ error })
        ),
        cancellation,
      ]);
      if (!outcome || outcome.cancelled || eventSequence !== authEventSequence) {
        return { cancelled: true };
      }
      return outcome;
    } finally {
      if (cancel) {
        authEventWaiters.delete(cancel);
      }
    }
  };

  const isAuthContextCurrent = (context) => {
    if (!context || context.epoch !== authEpoch) {
      return false;
    }
    if (context.bootstrap) {
      return true;
    }
    return (
      state.isAuthenticated &&
      Boolean(activeUserId) &&
      activeUserId === context.userId
    );
  };

  const selectedDocument = () =>
    state.documents.find((docRecord) => docRecord.document_id === state.selectedDocumentId) || null;

  const normalizeDocumentStatus = (docRecord) =>
    docRecord && typeof docRecord.status === "string"
      ? docRecord.status.trim().toLowerCase()
      : "";

  const isPendingIndexingDocument = (docRecord) =>
    PENDING_INDEXING_STATUSES.has(normalizeDocumentStatus(docRecord));

  const hasPendingDocuments = () =>
    state.documents.some((docRecord) => isPendingIndexingDocument(docRecord));

  const documentStatusInfo = (docRecord) => {
    const status = normalizeDocumentStatus(docRecord);
    if (status === "completed") {
      return docRecord?.searchable === true
        ? { key: "ready", label: "Sẵn sàng" }
        : { key: "completed_empty", label: "Hoàn tất nhưng chưa có chunk tìm kiếm" };
    }
    if (status === "verifying") {
      return { key: "verifying", label: "Đang xác minh" };
    }
    if (status === "queued") {
      return { key: "queued", label: "Đang xếp hàng" };
    }
    if (status === "running") {
      return { key: "running", label: "Đang xử lý" };
    }
    if (status === "error" || status === "skipped" || status === "outdated") {
      return { key: "failed", label: "Thất bại" };
    }
    return { key: "unknown", label: "Chưa xác định" };
  };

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

  const abortActiveRequests = () => {
    for (const controller of activeControllers) {
      controller.abort();
    }
    activeControllers.clear();
  };

  const clearStatusPollTimer = () => {
    if (statusPollTimer !== null) {
      clearTimeout(statusPollTimer);
      statusPollTimer = null;
    }
  };

  const cancelStatusPolling = () => {
    statusPollGeneration += 1;
    clearStatusPollTimer();
    statusPollInFlight = false;
    statusPollErrors = 0;
  };

  const statusPollDelay = () => {
    const multiplier = Math.min(2 ** statusPollErrors, 4);
    return Math.min(
      STATUS_POLL_INTERVAL_MS * multiplier,
      STATUS_POLL_MAX_BACKOFF_MS
    );
  };

  const scheduleStatusPolling = () => {
    if (
      !state.isAuthenticated ||
      !activeUserId ||
      state.documentsStatus !== "ready" ||
      !hasPendingDocuments()
    ) {
      clearStatusPollTimer();
      return;
    }
    if (statusPollTimer !== null || statusPollInFlight) {
      return;
    }
    const generation = statusPollGeneration;
    statusPollTimer = setTimeout(() => {
      statusPollTimer = null;
      if (generation !== statusPollGeneration) {
        return;
      }
      void pollDocumentStatuses(generation);
    }, statusPollDelay());
  };

  const updateAccountDisplay = (session) => {
    const email = session?.user?.email;
    elements.authUserEmail.textContent = typeof email === "string" && email.trim()
      ? email.trim()
      : "Đã xác thực";
  };

  const showAuthLoading = () => {
    elements.authScreen.hidden = false;
    elements.authLoading.hidden = false;
    elements.authError.hidden = true;
    elements.authForms.hidden = true;
    elements.appShell.hidden = true;
    elements.accountControls.hidden = true;
  };

  const showAuthError = (message) => {
    elements.authScreen.hidden = false;
    elements.authLoading.hidden = true;
    elements.authForms.hidden = true;
    elements.authError.hidden = false;
    elements.appShell.hidden = true;
    elements.accountControls.hidden = true;
    elements.authErrorMessage.textContent = message || "Không thể khởi tạo xác thực. Vui lòng thử lại.";
  };

  const setAuthMode = (mode) => {
    const isSignUp = mode === "sign-up";
    elements.signInForm.hidden = isSignUp;
    elements.signUpForm.hidden = !isSignUp;
    elements.showSignIn.classList.toggle("is-active", !isSignUp);
    elements.showSignIn.setAttribute("aria-selected", String(!isSignUp));
    elements.showSignUp.classList.toggle("is-active", isSignUp);
    elements.showSignUp.setAttribute("aria-selected", String(isSignUp));
    setStatus(elements.signInStatus, "");
    setStatus(elements.signUpStatus, "");
  };

  const showAuthForms = (message = "", kind = "") => {
    elements.authScreen.hidden = false;
    elements.authLoading.hidden = true;
    elements.authError.hidden = true;
    elements.authForms.hidden = false;
    elements.appShell.hidden = true;
    elements.accountControls.hidden = true;
    setStatus(elements.authStatusMessage, message, kind);
  };

  const showAuthenticatedApp = (session) => {
    state.isAuthenticated = true;
    elements.authScreen.hidden = true;
    elements.authError.hidden = true;
    elements.authLoading.hidden = true;
    elements.authForms.hidden = true;
    elements.appShell.hidden = false;
    elements.accountControls.hidden = false;
    updateAccountDisplay(session);
  };

  const buildWelcomeCard = () => {
    const card = document.createElement("div");
    card.className = "welcome-card";

    const mark = document.createElement("span");
    mark.className = "welcome-mark";
    mark.setAttribute("aria-hidden", "true");
    mark.textContent = "◎";

    const heading = document.createElement("h3");
    heading.textContent = "Bắt đầu với một tài liệu";

    const text = document.createElement("p");
    text.textContent = "Mỗi câu hỏi được truy xuất độc lập. Ứng dụng không lưu lịch sử trò chuyện trên server.";

    card.append(mark, heading, text);
    return card;
  };

  const resetChatView = () => {
    elements.messages.replaceChildren(buildWelcomeCard());
    elements.messages.setAttribute("aria-busy", "false");
    elements.messages.scrollTop = 0;
  };

  const resetApplicationState = () => {
    cancelStatusPolling();
    documentsRequestGeneration += 1;
    state.documents = [];
    state.documentsStatus = "idle";
    state.documentsError = "";
    state.documentsPagination = {
      page: 0,
      pageSize: DOCUMENTS_PAGE_SIZE,
      hasMore: false,
      nextPage: null,
    };
    state.isLoadingMore = false;
    state.selectedDocumentId = null;
    state.selectedFile = null;
    state.isSending = false;
    state.isUploading = false;
    state.history = [];
    state.isAuthenticated = false;

    elements.documentList.replaceChildren();
    elements.documentCount.textContent = "0";
    elements.documentLoading.hidden = true;
    elements.documentEmpty.hidden = true;
    elements.documentError.hidden = true;
    elements.documentErrorMessage.textContent = "Vui lòng thử lại sau.";
    elements.documentList.hidden = true;
    elements.loadMoreButton.hidden = true;
    elements.loadMoreButton.disabled = true;
    elements.loadMoreButton.textContent = "Tải thêm tài liệu";
    setStatus(elements.documentsPaginationStatus, "");

    elements.selectedDocumentTitle.textContent = "Chọn một tài liệu";
    elements.selectedDocumentMeta.textContent = "Câu trả lời chỉ dựa trên tài liệu đang chọn.";

    elements.fileInput.value = "";
    elements.selectedFile.textContent = "";
    elements.uploadButton.disabled = true;
    setStatus(elements.uploadStatus, "");

    elements.questionInput.value = "";
    elements.questionInput.disabled = true;
    elements.sendButton.disabled = true;
    elements.chatState.textContent = "Sẵn sàng";
    elements.chatState.style.opacity = "1";
    setStatus(elements.chatStatus, "");
    resetChatView();
  };

  const deactivateForAuthChange = (mode = "forms", message = "") => {
    authEpoch += 1;
    abortActiveRequests();
    activeUserId = null;
    activeSession = null;
    pendingAuthUserId = null;
    resetApplicationState();
    if (mode === "loading") {
      showAuthLoading();
    } else if (mode === "error") {
      showAuthError(message);
    } else {
      showAuthForms(message, message ? "error" : "");
    }
  };

  const clearLocalSignOutState = (token = null) => {
    if (!localSignOutState) {
      return;
    }
    if (token !== null && localSignOutState.token !== token) {
      return;
    }
    localSignOutState = null;
  };

  const performLocalSignOut = ({ userId = null, notice = "" } = {}) => {
    if (!supabaseClient) {
      clearLocalSignOutState();
      return;
    }
    const token = ++localSignOutSequence;
    const eventSequenceAtStart = authEventSequence;
    localSignOutState = {
      token,
      epoch: authEpoch,
      userId: userId || activeUserId || null,
      notice,
    };
    let operation;
    try {
      operation = supabaseClient.auth.signOut({ scope: "local" });
    } catch {
      clearLocalSignOutState(token);
      return;
    }
    Promise.resolve(operation).then(
      (result) => {
        if (localSignOutState?.token !== token) {
          return;
        }
        if (result?.error) {
          clearLocalSignOutState(token);
          return;
        }
        if (authEventSequence === eventSequenceAtStart) {
          clearLocalSignOutState(token);
        }
      },
      () => {
        clearLocalSignOutState(token);
      }
    );
  };

  const handleProtectedAuthFailure = (authContext, message) => {
    if (!isAuthContextCurrent(authContext)) {
      return;
    }
    const notice =
      message || "Phiên đăng nhập không còn hiệu lực. Vui lòng đăng nhập lại.";
    deactivateForAuthChange("forms", notice);
    performLocalSignOut({ userId: authContext.userId, notice });
  };

  const requestJSON = async (url, options = {}, authContext = null) => {
    if (typeof url !== "string" || !url.startsWith("/") || url.startsWith("//")) {
      throw new Error("Đường dẫn API không hợp lệ.");
    }
    if (!supabaseClient) {
      throw createAuthError("Supabase Auth chưa sẵn sàng.");
    }
    if (!isAuthContextCurrent(authContext)) {
      throw createStaleAuthError();
    }

    let sessionResult;
    try {
      sessionResult = await supabaseClient.auth.getSession();
    } catch {
      if (!isAuthContextCurrent(authContext)) {
        throw createStaleAuthError();
      }
      handleProtectedAuthFailure(authContext, "Không thể đọc phiên đăng nhập. Vui lòng đăng nhập lại.");
      throw createAuthError("Không thể đọc phiên đăng nhập.");
    }

    if (!isAuthContextCurrent(authContext)) {
      throw createStaleAuthError();
    }

    const session = sessionResult?.data?.session;
    if (session && session.user?.id !== authContext.userId) {
      throw createStaleAuthError();
    }
    if (sessionResult?.error || !session?.access_token) {
      if (!isAuthContextCurrent(authContext)) {
        throw createStaleAuthError();
      }
      handleProtectedAuthFailure(authContext, "Phiên đăng nhập không còn hiệu lực. Vui lòng đăng nhập lại.");
      throw createAuthError("Phiên đăng nhập không còn hiệu lực.");
    }

    const headers = new Headers(options.headers || {});
    headers.set("Authorization", `Bearer ${session.access_token}`);

    const controller = new AbortController();
    activeControllers.add(controller);
    const requestOptions = { ...options, headers, signal: controller.signal };

    try {
      let response;
      try {
        response = await fetch(url, requestOptions);
      } catch (error) {
        if (isAbortError(error)) {
          throw error;
        }
        if (!isAuthContextCurrent(authContext)) {
          throw createStaleAuthError();
        }
        throw new Error("Không thể kết nối tới server. Vui lòng kiểm tra ứng dụng đang chạy.");
      }

      if (!isAuthContextCurrent(authContext)) {
        throw createStaleAuthError();
      }

      let payload = null;
      try {
        payload = await response.json();
      } catch (error) {
        if (isAbortError(error)) {
          throw error;
        }
        if (!isAuthContextCurrent(authContext)) {
          throw createStaleAuthError();
        }
        payload = null;
      }

      if (!isAuthContextCurrent(authContext)) {
        throw createStaleAuthError();
      }

      if (response.status === 401) {
        const message = formatDetail(
          payload,
          "Phiên đăng nhập không hợp lệ hoặc đã hết hạn. Vui lòng đăng nhập lại."
        );
        if (!isAuthContextCurrent(authContext)) {
          throw createStaleAuthError();
        }
        handleProtectedAuthFailure(authContext, message);
        throw createAuthError(message);
      }

      if (!response.ok) {
        throw new Error(
          formatDetail(payload, `Yêu cầu thất bại (HTTP ${response.status}). Vui lòng thử lại.`)
        );
      }
      return payload;
    } finally {
      activeControllers.delete(controller);
    }
  };

  const fetchAuthConfig = async () => {
    let response;
    try {
      response = await fetch("/api/auth/config", {
        method: "GET",
        headers: { Accept: "application/json" },
        cache: "no-store",
      });
    } catch {
      throw new Error("Không thể tải cấu hình xác thực.");
    }

    let config = null;
    try {
      config = await response.json();
    } catch {
      config = null;
    }

    if (
      !response.ok ||
      !config ||
      typeof config.supabase_url !== "string" ||
      !config.supabase_url.trim() ||
      typeof config.supabase_publishable_key !== "string" ||
      !config.supabase_publishable_key.trim()
    ) {
      throw new Error("Không thể tải cấu hình xác thực.");
    }
    return config;
  };

  const dedupeDocuments = (documents) => {
    const seen = new Set();
    const result = [];
    if (!Array.isArray(documents)) {
      return result;
    }
    for (const item of documents) {
      if (
        !item ||
        typeof item !== "object" ||
        typeof item.document_id !== "string" ||
        !item.document_id ||
        seen.has(item.document_id)
      ) {
        continue;
      }
      seen.add(item.document_id);
      result.push(item);
    }
    return result;
  };

  const mergeDocuments = (existing, incoming) => {
    const seen = new Set(existing.map((item) => item.document_id));
    const merged = [...existing];
    for (const item of dedupeDocuments(incoming)) {
      if (seen.has(item.document_id)) {
        continue;
      }
      seen.add(item.document_id);
      merged.push(item);
    }
    return merged;
  };

  const updateChatAvailability = () => {
    const documentInfo = selectedDocument();
    const canChat = Boolean(
      state.isAuthenticated &&
      state.selectedDocumentId &&
      documentInfo &&
      documentInfo.searchable === true
    );
    const ready = canChat && !state.isSending;
    elements.questionInput.disabled = !canChat;
    elements.sendButton.disabled = !ready;
    if (state.isSending) {
      elements.chatState.textContent = "Đang xử lý";
      elements.chatState.style.opacity = "0.7";
    } else if (documentInfo && !canChat) {
      const statusInfo = documentStatusInfo(documentInfo);
      elements.chatState.textContent = statusInfo.key === "failed"
        ? "Thất bại"
        : statusInfo.label;
      elements.chatState.style.opacity = "0.7";
    } else {
      elements.chatState.textContent = "Sẵn sàng";
      elements.chatState.style.opacity = "1";
    }
  };

  const renderSelectedDocument = () => {
    const documentInfo = selectedDocument();
    if (!documentInfo) {
      elements.selectedDocumentTitle.textContent = "Chọn một tài liệu";
      elements.selectedDocumentMeta.textContent = "Câu trả lời chỉ dựa trên tài liệu đang chọn.";
    } else {
      const statusInfo = documentStatusInfo(documentInfo);
      elements.selectedDocumentTitle.textContent =
        documentInfo.document_name || "Tài liệu không tên";
      elements.selectedDocumentMeta.textContent =
        `${statusInfo.label} · ${documentInfo.chunk_count} chunks · Câu trả lời chỉ dựa trên tài liệu này.`;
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
    const canLoadMore =
      isReady &&
      state.documentsPagination.hasMore &&
      state.documentsPagination.nextPage !== null;
    elements.documentList.hidden = !(isReady && hasDocuments);
    elements.loadMoreButton.hidden = !canLoadMore;
    elements.loadMoreButton.disabled = state.isLoadingMore || !canLoadMore;
    elements.loadMoreButton.textContent = state.isLoadingMore
      ? "Đang tải..."
      : "Tải thêm tài liệu";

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

      const statusInfo = documentStatusInfo(documentInfo);
      const status = document.createElement("span");
      status.className = `document-status is-${statusInfo.key}`;
      status.textContent = statusInfo.label;
      status.dataset.status = normalizeDocumentStatus(documentInfo) || "unknown";
      status.dataset.statusKind = statusInfo.key;

      const index = document.createElement("span");
      index.className = "document-index";
      index.textContent = documentInfo.document_id.slice(0, 12);

      button.append(name, chunks, status, index);
      if (documentInfo.document_id === state.selectedDocumentId) {
        button.classList.add("is-selected");
        button.setAttribute("aria-pressed", "true");
      } else {
        button.setAttribute("aria-pressed", "false");
      }

      button.addEventListener("click", () => {
        if (state.isSending || !state.isAuthenticated) {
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

  const pollDocumentStatuses = async (generation) => {
    if (
      generation !== statusPollGeneration ||
      !state.isAuthenticated ||
      !activeUserId ||
      statusPollInFlight ||
      state.documentsStatus !== "ready" ||
      state.isLoadingMore
    ) {
      return;
    }
    if (!hasPendingDocuments()) {
      clearStatusPollTimer();
      return;
    }
    clearStatusPollTimer();
    statusPollInFlight = true;
    const authContext = {
      epoch: authEpoch,
      userId: activeUserId,
      bootstrap: false,
    };
    let pollFailed = false;
    try {
      const loadedPages = Math.max(1, state.documentsPagination.page || 1);
      const incomingById = new Map();
      for (let currentPage = 1; currentPage <= loadedPages; currentPage += 1) {
        if (
          generation !== statusPollGeneration ||
          !isAuthContextCurrent(authContext)
        ) {
          return;
        }
        const payload = await requestJSON(
          `/documents?page=${encodeURIComponent(currentPage)}&page_size=${DOCUMENTS_PAGE_SIZE}`,
          {},
          authContext
        );
        if (
          generation !== statusPollGeneration ||
          !isAuthContextCurrent(authContext)
        ) {
          return;
        }
        for (const documentInfo of dedupeDocuments(payload?.documents)) {
          incomingById.set(documentInfo.document_id, documentInfo);
        }
      }
      if (
        generation !== statusPollGeneration ||
        !isAuthContextCurrent(authContext)
      ) {
        return;
      }
      let changed = false;
      state.documents = state.documents.map((existing) => {
        const updated = incomingById.get(existing.document_id);
        if (!updated) {
          return existing;
        }
        if (
          updated.status !== existing.status ||
          updated.chunk_count !== existing.chunk_count ||
          updated.searchable !== existing.searchable ||
          updated.document_name !== existing.document_name
        ) {
          changed = true;
        }
        return { ...existing, ...updated };
      });
      statusPollErrors = 0;
      if (changed) {
        renderDocuments();
        renderSelectedDocument();
      }
    } catch (error) {
      if (
        generation !== statusPollGeneration ||
        !isAuthContextCurrent(authContext) ||
        isAbortError(error) ||
        isStaleAuthError(error)
      ) {
        return;
      }
      pollFailed = true;
      statusPollErrors += 1;
    } finally {
      if (generation === statusPollGeneration) {
        statusPollInFlight = false;
        if (!pollFailed || hasPendingDocuments()) {
          scheduleStatusPolling();
        }
      }
    }
  };

  const loadDocumentsPage = async (page = 1, { preferredDocumentId = null, append = false } = {}) => {
    if (!state.isAuthenticated || !activeUserId) {
      return false;
    }
    const targetPage = Number.isInteger(page) && page > 0 ? page : 1;
    const authContext = {
      epoch: authEpoch,
      userId: activeUserId,
      bootstrap: false,
    };

    if (append) {
      if (
        state.isLoadingMore ||
        state.documentsStatus !== "ready" ||
        !state.documentsPagination.hasMore ||
        !state.documentsPagination.nextPage
      ) {
        return false;
      }
    }

    const requestGeneration = ++documentsRequestGeneration;
    if (append) {
      state.isLoadingMore = true;
      setStatus(elements.documentsPaginationStatus, "");
    } else {
      cancelStatusPolling();
      state.documentsStatus = "loading";
      state.documentsError = "";
      state.documentsPagination = {
        page: 0,
        pageSize: DOCUMENTS_PAGE_SIZE,
        hasMore: false,
        nextPage: null,
      };
      state.isLoadingMore = false;
      setStatus(elements.documentsPaginationStatus, "");
    }
    renderDocuments();

    try {
      const payload = await requestJSON(
        `/documents?page=${encodeURIComponent(targetPage)}&page_size=${DOCUMENTS_PAGE_SIZE}`,
        {},
        authContext
      );
      if (
        requestGeneration !== documentsRequestGeneration ||
        !isAuthContextCurrent(authContext)
      ) {
        return false;
      }

      const incoming = dedupeDocuments(payload?.documents);
      if (append) {
        state.documents = mergeDocuments(state.documents, incoming);
      } else {
        state.documents = incoming;
        const availableIds = new Set(state.documents.map((item) => item.document_id));
        const candidate = preferredDocumentId || state.selectedDocumentId;
        state.selectedDocumentId = availableIds.has(candidate)
          ? candidate
          : (state.documents[0]?.document_id || null);
      }

      const pagination = payload && typeof payload.pagination === "object"
        ? payload.pagination
        : {};
      const responsePage = Number.isInteger(pagination.page) && pagination.page > 0
        ? pagination.page
        : targetPage;
      const responsePageSize = Number.isInteger(pagination.page_size) && pagination.page_size > 0
        ? pagination.page_size
        : DOCUMENTS_PAGE_SIZE;
      state.documentsPagination = {
        page: responsePage,
        pageSize: responsePageSize,
        hasMore: pagination.has_more === true,
        nextPage: Number.isInteger(pagination.next_page) && pagination.next_page > 0
          ? pagination.next_page
          : null,
      };
      state.documentsStatus = "ready";
      renderDocuments();
      renderSelectedDocument();
      scheduleStatusPolling();
      return true;
    } catch (error) {
      if (
        requestGeneration !== documentsRequestGeneration ||
        !isAuthContextCurrent(authContext) ||
        isAbortError(error) ||
        isStaleAuthError(error)
      ) {
        return false;
      }
      if (append) {
        setStatus(elements.documentsPaginationStatus, error.message, "error");
      } else {
        state.documents = [];
        state.documentsPagination = {
          page: 0,
          pageSize: DOCUMENTS_PAGE_SIZE,
          hasMore: false,
          nextPage: null,
        };
        state.documentsStatus = "error";
        state.documentsError = error.message;
        state.selectedDocumentId = null;
        renderSelectedDocument();
      }
      return false;
    } finally {
      if (
        requestGeneration === documentsRequestGeneration &&
        isAuthContextCurrent(authContext)
      ) {
        state.isLoadingMore = false;
        renderDocuments();
        scheduleStatusPolling();
      }
    }
  };

  const loadNextDocumentsPage = async () => {
    if (
      !state.isAuthenticated ||
      state.isLoadingMore ||
      state.documentsStatus !== "ready" ||
      !state.documentsPagination.hasMore ||
      state.documentsPagination.nextPage === null
    ) {
      return;
    }
    await loadDocumentsPage(state.documentsPagination.nextPage, { append: true });
  };

  const setSelectedFile = (file) => {
    state.selectedFile = file || null;
    elements.uploadButton.disabled = !state.selectedFile || !state.isAuthenticated;
    elements.selectedFile.textContent = state.selectedFile
      ? `${state.selectedFile.name} · ${(state.selectedFile.size / (1024 * 1024)).toFixed(2)} MB`
      : "";
  };

  const uploadPDF = async () => {
    if (!state.isAuthenticated || !activeUserId) {
      return;
    }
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

    const authContext = {
      epoch: authEpoch,
      userId: activeUserId,
      bootstrap: false,
    };
    state.isUploading = true;
    elements.uploadButton.disabled = true;
    setStatus(elements.uploadStatus, "Đang tải lên PDF...");
    const formData = new FormData();
    formData.append("file", file);

    try {
      let payload;
      try {
        payload = await requestJSON(
          "/upload-pdf",
          {
            method: "POST",
            body: formData,
          },
          authContext
        );
      } catch (error) {
        if (
          !isAuthContextCurrent(authContext) ||
          isAbortError(error) ||
          isStaleAuthError(error)
        ) {
          return;
        }
        setStatus(elements.uploadStatus, error.message, "error");
        return;
      }
      if (!isAuthContextCurrent(authContext)) {
        return;
      }

      const acceptedMessage =
        (payload && typeof payload.message === "string" && payload.message) ||
        "Đã nhận tài liệu.";
      const documentId =
        payload && typeof payload.document_id === "string" ? payload.document_id : null;
      setStatus(elements.uploadStatus, acceptedMessage, "success");
      elements.fileInput.value = "";
      setSelectedFile(null);

      const refreshed = await loadDocumentsPage(1, { preferredDocumentId: documentId });
      if (!isAuthContextCurrent(authContext)) {
        return;
      }
      if (!refreshed && state.documentsStatus === "error") {
        setStatus(
          elements.uploadStatus,
          `${acceptedMessage} Không thể làm mới danh sách tài liệu; vui lòng tải lại trang.`,
          "success"
        );
      }
    } finally {
      if (isAuthContextCurrent(authContext)) {
        state.isUploading = false;
        elements.uploadButton.disabled = !state.selectedFile || !state.isAuthenticated;
        scheduleStatusPolling();
      }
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
    if (!state.isAuthenticated || !activeUserId) {
      return;
    }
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
    if (!documentInfo || documentInfo.searchable !== true) {
      setStatus(
        elements.chatStatus,
        "Tài liệu chưa sẵn sàng để hỏi. Vui lòng chờ xử lý xong.",
        "error"
      );
      return;
    }

    const authContext = {
      epoch: authEpoch,
      userId: activeUserId,
      bootstrap: false,
    };
    const documentId = state.selectedDocumentId;
    state.isSending = true;
    state.history.push({ role: "user", content: question });
    elements.questionInput.value = "";
    setStatus(elements.chatStatus, "");
    updateChatAvailability();
    elements.messages.setAttribute("aria-busy", "true");
    appendMessage("user", question);
    const loading = appendLoading();

    try {
      let payload;
      try {
        payload = await requestJSON(
          "/ask",
          {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({
              question,
              document_id: documentId,
              document_name: documentInfo?.document_name || null,
            }),
          },
          authContext
        );
      } catch (error) {
        if (
          !isAuthContextCurrent(authContext) ||
          isAbortError(error) ||
          isStaleAuthError(error)
        ) {
          return;
        }
        loading.remove();
        appendMessage("assistant error", error.message);
        setStatus(elements.chatStatus, error.message, "error");
        return;
      }
      if (!isAuthContextCurrent(authContext)) {
        return;
      }

      loading.remove();
      const answer = typeof payload.answer === "string" ? payload.answer : "";
      if (!answer.trim()) {
        throw new Error("Server trả về câu trả lời rỗng. Vui lòng thử lại.");
      }
      appendMessage("assistant", answer, formatAnswerMetadata(payload));
      state.history.push({ role: "assistant", content: answer, metadata: payload });
    } catch (error) {
      if (
        !isAuthContextCurrent(authContext) ||
        isAbortError(error) ||
        isStaleAuthError(error)
      ) {
        return;
      }
      loading.remove();
      appendMessage("assistant error", error.message);
      setStatus(elements.chatStatus, error.message, "error");
    } finally {
      if (isAuthContextCurrent(authContext)) {
        state.isSending = false;
        elements.messages.setAttribute("aria-busy", "false");
        updateChatAvailability();
      }
    }
  };

  const verifyAndActivateSession = async (
    session,
    eventSequence,
    { sessionValidated = false } = {}
  ) => {
    if (eventSequence !== authEventSequence) {
      return;
    }
    const sessionUserId = session?.user?.id;
    if (!sessionUserId || !session?.access_token) {
      deactivateForAuthChange("forms");
      return;
    }
    if (activeUserId === sessionUserId && state.isAuthenticated) {
      activeSession = session;
      updateAccountDisplay(session);
      return;
    }

    if (!sessionValidated && supabaseClient) {
      const sessionCheck = await raceWithAuthEvent(
        supabaseClient.auth.getSession(),
        eventSequence
      );
      if (sessionCheck.cancelled) {
        return;
      }
      if (!sessionCheck.error) {
        const currentSession = sessionCheck.value?.data?.session;
        if (
          !currentSession ||
          !currentSession.access_token ||
          currentSession.user?.id !== sessionUserId
        ) {
          return;
        }
      }
    }
    if (eventSequence !== authEventSequence) {
      return;
    }

    deactivateForAuthChange("loading");
    pendingAuthUserId = sessionUserId;
    const transitionEpoch = authEpoch;
    const authContext = {
      epoch: transitionEpoch,
      userId: sessionUserId,
      bootstrap: true,
    };
    try {
      const payload = await requestJSON("/api/auth/me", {}, authContext);
      if (transitionEpoch !== authEpoch || eventSequence !== authEventSequence) {
        return;
      }
      if (!payload || payload.user_id !== sessionUserId) {
        throw new Error("Phiên đăng nhập không khớp với tài khoản.");
      }
      if (pendingAuthUserId === sessionUserId) {
        pendingAuthUserId = null;
      }
      activeUserId = sessionUserId;
      activeSession = session;
      state.isAuthenticated = true;
      showAuthenticatedApp(session);
      await loadDocumentsPage(1, { preferredDocumentId: null });
    } catch (error) {
      if (pendingAuthUserId === sessionUserId) {
        pendingAuthUserId = null;
      }
      if (
        transitionEpoch !== authEpoch ||
        eventSequence !== authEventSequence ||
        isAbortError(error) ||
        isStaleAuthError(error)
      ) {
        return;
      }
      const notice = "Không thể xác minh phiên đăng nhập. Vui lòng đăng nhập lại.";
      deactivateForAuthChange("forms", notice);
      performLocalSignOut({ userId: sessionUserId, notice });
    }
  };

  const processAuthEvent = async (event, session, eventSequence) => {
    if (eventSequence !== authEventSequence) {
      return;
    }
    const sessionUserId = session?.user?.id || null;
    if (event === "SIGNED_OUT") {
      if (supabaseClient) {
        const sessionCheck = await raceWithAuthEvent(
          supabaseClient.auth.getSession(),
          eventSequence
        );
        if (sessionCheck.cancelled) {
          return;
        }
        if (!sessionCheck.error) {
          const currentSession = sessionCheck.value?.data?.session;
          if (
            currentSession &&
            currentSession.access_token &&
            currentSession.user?.id
          ) {
            const currentUserId = currentSession.user.id;
            clearLocalSignOutState();
            if (activeUserId && currentUserId === activeUserId) {
              activeSession = currentSession;
              return;
            }
            await verifyAndActivateSession(currentSession, eventSequence, {
              sessionValidated: true,
            });
            return;
          }
        }
      }
      const signedOutState = localSignOutState;
      clearLocalSignOutState();
      const notice =
        signedOutState && signedOutState.epoch === authEpoch
          ? signedOutState.notice || ""
          : "";
      deactivateForAuthChange("forms", notice);
      return;
    }
    if (!session || !sessionUserId || !session.access_token) {
      clearLocalSignOutState();
      deactivateForAuthChange("forms");
      return;
    }
    clearLocalSignOutState();

    if (
      activeUserId &&
      sessionUserId === activeUserId &&
      ["INITIAL_SESSION", "SIGNED_IN", "TOKEN_REFRESHED", "USER_UPDATED", "INITIAL_RESTORE"].includes(event)
    ) {
      activeSession = session;
      updateAccountDisplay(session);
      return;
    }

    if (
      ["INITIAL_SESSION", "SIGNED_IN", "TOKEN_REFRESHED", "USER_UPDATED", "INITIAL_RESTORE"].includes(event)
    ) {
      await verifyAndActivateSession(session, eventSequence);
    }
  };

  const handleAuthTaskError = () => {
    deactivateForAuthChange(
      "forms",
      "Không thể xử lý phiên đăng nhập. Vui lòng đăng nhập lại."
    );
  };

  const enqueueAuthTask = (task, eventSequence = null) => {
    authTask = authTask
      .then(async () => {
        if (eventSequence !== null && eventSequence !== authEventSequence) {
          return;
        }
        await task();
      })
      .catch((error) => {
        if (eventSequence !== null && eventSequence !== authEventSequence) {
          return;
        }
        if (!isStaleAuthError(error)) {
          handleAuthTaskError();
        }
      });
  };

  const handleAuthStateChange = (event, session) => {
    const eventSequence = ++authEventSequence;
    notifyAuthEventWaiters();
    const nextUserId = session?.user?.id || null;
    const trackedUserId = activeUserId || pendingAuthUserId;
    if (
      pendingAuthUserId ||
      (event !== "SIGNED_OUT" &&
        nextUserId &&
        trackedUserId &&
        nextUserId !== trackedUserId)
    ) {
      authEpoch += 1;
      abortActiveRequests();
      pendingAuthUserId = null;
    }
    setTimeout(() => {
      if (eventSequence !== authEventSequence) {
        return;
      }
      enqueueAuthTask(
        () => processAuthEvent(event, session, eventSequence),
        eventSequence
      );
    }, 0);
  };

  const initializeAuth = async () => {
    if (isAuthInitializing) {
      return;
    }
    isAuthInitializing = true;
    showAuthLoading();
    let restoreBaseSequence = authEventSequence;

    try {
      const config = await fetchAuthConfig();
      if (!window.supabase || typeof window.supabase.createClient !== "function") {
        throw new Error("Không thể tải thư viện Supabase Auth.");
      }

      if (!supabaseClient) {
        try {
          supabaseClient = window.supabase.createClient(
            config.supabase_url,
            config.supabase_publishable_key,
            {
              auth: {
                persistSession: true,
                autoRefreshToken: true,
                detectSessionInUrl: true,
              },
            }
          );
        } catch {
          throw new Error("Không thể khởi tạo Supabase Auth.");
        }
      }

      if (!authListenerRegistered) {
        supabaseClient.auth.onAuthStateChange((event, session) => {
          handleAuthStateChange(event, session);
        });
        authListenerRegistered = true;
      }

      restoreBaseSequence = authEventSequence;
      const { data, error } = await supabaseClient.auth.getSession();
      if (error) {
        throw new Error("Không thể đọc phiên đăng nhập.");
      }
      if (restoreBaseSequence !== authEventSequence) {
        return;
      }
      const restoreSequence = ++authEventSequence;
      enqueueAuthTask(
        () => processAuthEvent("INITIAL_RESTORE", data?.session || null, restoreSequence),
        restoreSequence
      );
    } catch (error) {
      if (restoreBaseSequence !== authEventSequence) {
        return;
      }
      showAuthError(
        error && typeof error.message === "string" && error.message.trim()
          ? error.message
          : "Không thể khởi tạo xác thực. Vui lòng thử lại."
      );
    } finally {
      isAuthInitializing = false;
    }
  };

  const handleSignIn = async (event) => {
    event.preventDefault();
    if (!supabaseClient) {
      setStatus(elements.signInStatus, "Dịch vụ xác thực chưa sẵn sàng. Vui lòng thử lại.", "error");
      return;
    }
    const email = elements.signInEmail.value.trim();
    const password = elements.signInPassword.value;
    if (!email || !password) {
      setStatus(elements.signInStatus, "Vui lòng nhập email và mật khẩu.", "error");
      return;
    }
    elements.signInSubmit.disabled = true;
    setStatus(elements.signInStatus, "Đang đăng nhập...");
    try {
      const { data, error } = await supabaseClient.auth.signInWithPassword({ email, password });
      if (error) {
        setStatus(elements.signInStatus, "Không thể đăng nhập. Vui lòng kiểm tra email và mật khẩu.", "error");
        return;
      }
      elements.signInPassword.value = "";
      if (!data?.session) {
        setStatus(elements.signInStatus, "Đăng nhập thành công. Vui lòng chờ xác minh phiên...", "success");
      }
    } catch {
      setStatus(elements.signInStatus, "Không thể đăng nhập. Vui lòng thử lại.", "error");
    } finally {
      elements.signInSubmit.disabled = false;
    }
  };

  const handleSignUp = async (event) => {
    event.preventDefault();
    if (!supabaseClient) {
      setStatus(elements.signUpStatus, "Dịch vụ xác thực chưa sẵn sàng. Vui lòng thử lại.", "error");
      return;
    }
    const email = elements.signUpEmail.value.trim();
    const password = elements.signUpPassword.value;
    if (!email || !password) {
      setStatus(elements.signUpStatus, "Vui lòng nhập email và mật khẩu.", "error");
      return;
    }
    elements.signUpSubmit.disabled = true;
    setStatus(elements.signUpStatus, "Đang tạo tài khoản...");
    try {
      const { data, error } = await supabaseClient.auth.signUp({
        email,
        password,
        options: { emailRedirectTo: window.location.origin + "/" },
      });
      if (error) {
        setStatus(elements.signUpStatus, "Không thể đăng ký. Vui lòng thử lại hoặc dùng email khác.", "error");
        return;
      }
      elements.signUpPassword.value = "";
      if (data?.session) {
        setStatus(elements.signUpStatus, "Đăng ký thành công. Đang đăng nhập...", "success");
      } else {
        setStatus(
          elements.signUpStatus,
          "Đăng ký thành công. Vui lòng kiểm tra email để xác nhận tài khoản trước khi đăng nhập.",
          "success"
        );
      }
    } catch {
      setStatus(elements.signUpStatus, "Không thể đăng ký. Vui lòng thử lại.", "error");
    } finally {
      elements.signUpSubmit.disabled = false;
    }
  };

  const handleSignOut = async () => {
    if (!supabaseClient) {
      return;
    }
    const previousUserId = activeUserId;
    const token = ++localSignOutSequence;
    const eventSequenceAtStart = authEventSequence;
    elements.signOutButton.disabled = true;
    deactivateForAuthChange("forms");
    localSignOutState = {
      token,
      epoch: authEpoch,
      userId: previousUserId,
      notice: "",
    };
    try {
      const { error } = await supabaseClient.auth.signOut({ scope: "local" });
      if (error) {
        clearLocalSignOutState(token);
        setStatus(elements.authStatusMessage, "Không thể đăng xuất hoàn toàn. Vui lòng thử lại.", "error");
      } else if (authEventSequence === eventSequenceAtStart) {
        clearLocalSignOutState(token);
      }
    } catch {
      clearLocalSignOutState(token);
      setStatus(elements.authStatusMessage, "Không thể đăng xuất. Vui lòng thử lại.", "error");
    } finally {
      elements.signOutButton.disabled = false;
    }
  };

  elements.showSignIn.addEventListener("click", () => setAuthMode("sign-in"));
  elements.showSignUp.addEventListener("click", () => setAuthMode("sign-up"));
  elements.signInForm.addEventListener("submit", handleSignIn);
  elements.signUpForm.addEventListener("submit", handleSignUp);
  elements.signOutButton.addEventListener("click", handleSignOut);
  elements.authRetryButton.addEventListener("click", () => {
    if (!window.supabase) {
      window.location.reload();
      return;
    }
    void initializeAuth();
  });
  elements.loadMoreButton.addEventListener("click", () => {
    void loadNextDocumentsPage();
  });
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

  void initializeAuth();
})();
