import json
import os
import re
import shutil
import subprocess
from pathlib import Path

import pytest

CLOUDFLARE_DIR = Path(__file__).resolve().parents[1]
STATIC_DIR = CLOUDFLARE_DIR / "static"
SUPABASE_SDK_URL = (
    "https://cdn.jsdelivr.net/npm/@supabase/supabase-js@2.120.1/"
    "dist/umd/supabase.js"
)


def read_static(name: str) -> str:
    return (STATIC_DIR / name).read_text(encoding="utf-8")


def test_cloudflare_static_copy_exists():
    for name in ("index.html", "style.css", "app.js"):
        path = STATIC_DIR / name
        assert path.is_file(), f"missing {path}"
        assert path.stat().st_size > 0


def test_cloudflare_frontend_uses_4mib_limit():
    index_html = (STATIC_DIR / "index.html").read_text(encoding="utf-8")
    app_js = (STATIC_DIR / "app.js").read_text(encoding="utf-8")

    assert "Tối đa 4 MB · chỉ nhận .pdf" in index_html
    assert "10 MB" not in index_html

    match = re.search(
        r"const MAX_FILE_SIZE = (\d+) \* 1024 \* 1024;",
        app_js,
    )
    assert match is not None
    max_file_size = int(match.group(1)) * 1024 * 1024

    assert max_file_size == 4 * 1024 * 1024
    assert "File vượt quá giới hạn 4 MB." in app_js
    assert "10 MB" not in app_js

    # The existing browser check rejects >4 MiB and accepts a normal 1 MiB PDF.
    assert 4 * 1024 * 1024 + 1 > max_file_size
    assert 1 * 1024 * 1024 <= max_file_size


def test_cloudflare_index_uses_static_asset_paths():
    index_html = (STATIC_DIR / "index.html").read_text(encoding="utf-8")
    assert 'href="/static/style.css"' in index_html
    assert 'src="/static/app.js"' in index_html
    assert "Chat" in index_html


def test_index_loads_pinned_supabase_sdk_before_app_js():
    index_html = read_static("index.html")
    sdk_tag = f'<script src="{SUPABASE_SDK_URL}" defer></script>'
    app_tag = '<script src="/static/app.js" defer></script>'

    assert sdk_tag in index_html
    assert app_tag in index_html
    assert index_html.index(sdk_tag) < index_html.index(app_tag)


def test_auth_ui_structure_and_accessible_messages():
    index_html = read_static("index.html")
    required_ids = [
        "auth-screen",
        "auth-loading",
        "auth-error",
        "auth-error-message",
        "auth-retry-button",
        "auth-forms",
        "auth-status-message",
        "show-sign-in",
        "show-sign-up",
        "sign-in-form",
        "sign-in-email",
        "sign-in-password",
        "sign-in-status",
        "sign-up-form",
        "sign-up-email",
        "sign-up-password",
        "sign-up-status",
        "app-shell",
        "account-controls",
        "auth-user-email",
        "sign-out-button",
        "load-more-button",
        "documents-pagination-status",
    ]
    for element_id in required_ids:
        assert f'id="{element_id}"' in index_html

    assert re.search(
        r'<section id="auth-screen"[^>]*>', index_html
    ).group(0).find("hidden") == -1
    assert re.search(
        r'<main id="app-shell"[^>]*>', index_html
    ).group(0).find("hidden") != -1
    assert re.search(
        r'<div id="auth-forms"[^>]*>', index_html
    ).group(0).find("hidden") != -1
    assert re.search(
        r'<div id="auth-loading"[^>]*role="status"[^>]*aria-live="polite"',
        index_html,
    )
    assert re.search(
        r'<div id="auth-error"[^>]*role="alert"', index_html
    )
    assert re.search(
        r'id="sign-in-email"[^>]*type="email"', index_html
    )
    assert re.search(
        r'id="sign-in-password"[^>]*type="password"', index_html
    )
    assert re.search(
        r'id="sign-up-email"[^>]*type="email"', index_html
    )
    assert re.search(
        r'id="sign-up-password"[^>]*type="password"', index_html
    )
    assert "Đăng xuất" in index_html
    assert "Tải thêm tài liệu" in index_html


def test_auth_sdk_usage_and_secure_session_lifecycle():
    app_js = read_static("app.js")

    assert "window.supabase.createClient" in app_js
    assert "persistSession: true" in app_js
    assert "autoRefreshToken: true" in app_js
    assert "detectSessionInUrl: true" in app_js
    assert "onAuthStateChange" in app_js
    for event_name in (
        "INITIAL_SESSION",
        "SIGNED_IN",
        "SIGNED_OUT",
        "TOKEN_REFRESHED",
        "USER_UPDATED",
    ):
        assert event_name in app_js
    assert "setTimeout(() => {" in app_js
    assert "onAuthStateChange(async" not in app_js

    assert "signInWithPassword({ email, password })" in app_js
    assert 'signOut({ scope: "local" })' in app_js
    assert "signUp({" in app_js
    assert 'emailRedirectTo: window.location.origin + "/"' in app_js
    assert "Vui lòng kiểm tra email" in app_js

    for forbidden in (
        "console.",
        "innerHTML",
        "localStorage",
        "sessionStorage",
        "cdn.jsdelivr.net",
        "supabase.co",
    ):
        assert forbidden not in app_js


def test_frontend_request_wrapper_attaches_bearer_to_same_origin_calls_only():
    app_js = read_static("app.js")

    assert 'fetch("/api/auth/config"' in app_js
    config_start = app_js.index("const fetchAuthConfig = async")
    config_end = app_js.index("const dedupeDocuments", config_start)
    config_block = app_js[config_start:config_end]
    assert "Authorization" not in config_block
    assert "Bearer" not in config_block

    assert "await supabaseClient.auth.getSession()" in app_js
    assert 'headers.set("Authorization", `Bearer ${session.access_token}`);' in app_js
    assert 'url.startsWith("/")' in app_js
    assert 'url.startsWith("//")' in app_js
    assert "`/documents?page=" in app_js
    assert '"/upload-pdf"' in app_js
    assert '"/ask"' in app_js
    assert '"/api/auth/me"' in app_js
    assert "multipart/form-data" not in app_js
    assert "FormData" in app_js
    assert 'payload.user_id !== sessionUserId' in app_js
    assert 'fetch(url, requestOptions)' in app_js


def test_frontend_resets_state_aborts_stale_work_and_paginates_safely():
    app_js = read_static("app.js")

    assert "authEpoch" in app_js
    assert "AbortController" in app_js
    assert "abortActiveRequests" in app_js
    assert "epoch !== authEpoch" in app_js
    assert "isAbortError" in app_js
    assert "deactivateForAuthChange" in app_js
    assert "resetApplicationState" in app_js
    assert "state.documents = []" in app_js
    assert "state.selectedDocumentId = null" in app_js
    assert "state.selectedFile = null" in app_js
    assert "state.history = []" in app_js
    assert "resetChatView" in app_js

    assert "pagination.has_more === true" in app_js
    assert "pagination.next_page" in app_js
    assert "state.documentsPagination.hasMore" in app_js
    assert "loadNextDocumentsPage" in app_js
    assert "mergeDocuments" in app_js
    assert "dedupeDocuments" in app_js
    assert "new Set(" in app_js
    assert "DOCUMENTS_PAGE_SIZE = 50" in app_js
    assert "page_size=" in app_js
    assert "payload.total" not in app_js


def test_app_js_syntax_when_node_is_available():
    node = shutil.which("node")
    if not node:
        pytest.skip("node is not available")
    result = subprocess.run(
        [node, "--check", str(STATIC_DIR / "app.js")],
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=False,
    )
    assert result.returncode == 0, result.stderr


def test_frontend_runtime_auth_pagination_and_stale_response_behavior():
    node = shutil.which("node")
    if not node:
        pytest.skip("node is not available")
    script = r"""
const fs = require("fs");
const vm = require("vm");
const assert = require("assert");
const source = fs.readFileSync(process.env.APP_JS_PATH, "utf8");

class FakeClassList {
  constructor(element) {
    this.element = element;
    this.values = new Set();
  }
  add(...names) {
    names.forEach((name) => this.values.add(name));
    this.element._className = [...this.values].join(" ");
  }
  remove(...names) {
    names.forEach((name) => this.values.delete(name));
    this.element._className = [...this.values].join(" ");
  }
  toggle(name, force) {
    const enabled = force === undefined ? !this.values.has(name) : Boolean(force);
    if (enabled) this.values.add(name); else this.values.delete(name);
    this.element._className = [...this.values].join(" ");
    return enabled;
  }
  contains(name) {
    return this.values.has(name);
  }
}

class FakeElement {
  constructor(id = "", tag = "div") {
    this.id = id;
    this.tagName = tag.toUpperCase();
    this.children = [];
    this.attributes = {};
    this.listeners = {};
    this._className = "";
    this.classList = new FakeClassList(this);
    this.hidden = false;
    this.disabled = false;
    this.value = "";
    this.textContent = "";
    this.style = {};
    this.dataset = {};
    this.files = [];
    this.scrollTop = 0;
    this.scrollHeight = 0;
    this._parent = null;
  }
  get className() { return this._className; }
  set className(value) {
    this._className = String(value);
    this.classList.values = new Set(this._className.split(/\s+/).filter(Boolean));
  }
  setAttribute(name, value) { this.attributes[name] = String(value); }
  getAttribute(name) { return this.attributes[name]; }
  addEventListener(type, callback) {
    (this.listeners[type] = this.listeners[type] || []).push(callback);
  }
  dispatch(type, event = {}) {
    for (const callback of this.listeners[type] || []) callback(event);
  }
  append(...nodes) {
    for (const node of nodes) {
      node._parent = this;
      this.children.push(node);
    }
  }
  replaceChildren(...nodes) {
    this.children = [];
    this.append(...nodes);
  }
  remove() {
    if (this._parent) {
      this._parent.children = this._parent.children.filter((item) => item !== this);
    }
  }
  querySelector(selector) {
    if (selector.startsWith(".")) {
      const target = selector.slice(1);
      return this.children.find((item) => item.classList.contains(target)) || null;
    }
    return null;
  }
  requestSubmit() {
    this.dispatch("submit", { preventDefault() {} });
  }
}

const ids = [...new Set(
  [...source.matchAll(/document\.getElementById\("([^"]+)"\)/g)].map((match) => match[1])
)];
const byId = {};
for (const id of ids) byId[id] = new FakeElement(id);
const document = {
  getElementById: (id) => byId[id] || null,
  createElement: (tag) => new FakeElement("", tag),
};

const wait = (ms) => new Promise((resolve) => setTimeout(resolve, ms));
const jsonResponse = (status, payload) => ({
  ok: status >= 200 && status < 300,
  status,
  json: async () => payload,
});

const calls = [];
let fetchHandler = async () => { throw new Error("unexpected fetch"); };
const fetch = async (url, options = {}) => {
  calls.push({ url, options });
  return fetchHandler(url, options);
};

let session = null;
let authCallback = null;
let clientArgs = null;
const authCalls = { signUp: [], signInWithPassword: [], signOut: [] };
const client = {
  auth: {
    getSession: async () => ({ data: { session }, error: null }),
    onAuthStateChange: (callback) => {
      authCallback = callback;
      return { data: { subscription: { unsubscribe() {} } } };
    },
    signInWithPassword: async (args) => {
      authCalls.signInWithPassword.push(args);
      return { data: { session: null }, error: null };
    },
    signUp: async (args) => {
      authCalls.signUp.push(args);
      return { data: { session: null }, error: null };
    },
    signOut: async (args) => {
      authCalls.signOut.push(args);
      session = null;
      return { error: null };
    },
  },
  __setSession(value) { session = value; },
  __emit(event, value) { if (authCallback) authCallback(event, value); },
};

const window = {
  location: {
    origin: "https://app.test",
    reload() { throw new Error("reload should not be called"); },
  },
  supabase: {
    createClient: (url, key, options) => {
      clientArgs = { url, key, options };
      return client;
    },
  },
};

const context = {
  window,
  document,
  fetch,
  Headers,
  FormData,
  AbortController,
  setTimeout,
  clearTimeout,
  console,
};

(async () => {
  fetchHandler = async (url) => {
    if (url === "/api/auth/config") {
      return jsonResponse(200, {
        supabase_url: "https://project.supabase.co",
        supabase_publishable_key: "sb_publishable_test_public_key_1234567890",
      });
    }
    throw new Error("unexpected fetch " + url);
  };
  vm.runInNewContext(source, context);
  await wait(30);

  assert.strictEqual(calls.length, 1);
  assert.strictEqual(calls[0].url, "/api/auth/config");
  assert.strictEqual(calls[0].options.headers.Authorization, undefined);
  assert.strictEqual(byId["auth-forms"].hidden, false);
  assert.strictEqual(byId["app-shell"].hidden, true);
  assert.strictEqual(clientArgs.options.auth.persistSession, true);
  assert.strictEqual(clientArgs.options.auth.autoRefreshToken, true);
  assert.strictEqual(clientArgs.options.auth.detectSessionInUrl, true);

  const sessionA = {
    access_token: "token-a",
    user: { id: "user-a", email: "a@example.com" },
  };
  const docA1 = {
    document_id: "doc-a1",
    document_name: "a1.pdf",
    chunk_count: 1,
    status: "completed",
    searchable: true,
  };
  const docA2 = {
    document_id: "doc-a2",
    document_name: "a2.pdf",
    chunk_count: 1,
    status: "completed",
    searchable: true,
  };
  fetchHandler = async (url) => {
    if (url === "/api/auth/me") return jsonResponse(200, { user_id: "user-a" });
    if (url === "/documents?page=1&page_size=50") {
      return jsonResponse(200, {
        documents: [docA1],
        total: 1,
        pagination: { page: 1, page_size: 50, has_more: true, next_page: 2 },
      });
    }
    if (url === "/documents?page=2&page_size=50") {
      return jsonResponse(200, {
        documents: [docA1, docA2],
        total: 2,
        pagination: { page: 2, page_size: 50, has_more: false, next_page: null },
      });
    }
    throw new Error("unexpected fetch " + url);
  };
  client.__setSession(sessionA);
  client.__emit("SIGNED_IN", sessionA);
  await wait(40);

  const afterA = calls.slice(1);
  assert.deepStrictEqual(afterA.map((call) => call.url), [
    "/api/auth/me",
    "/documents?page=1&page_size=50",
  ]);
  assert.strictEqual(new Headers(afterA[0].options.headers).get("authorization"), "Bearer token-a");
  assert.strictEqual(new Headers(afterA[1].options.headers).get("authorization"), "Bearer token-a");
  assert.strictEqual(byId["app-shell"].hidden, false);
  assert.strictEqual(byId["auth-screen"].hidden, true);
  assert.strictEqual(byId["auth-user-email"].textContent, "a@example.com");
  assert.strictEqual(byId["document-list"].children.length, 1);
  assert.strictEqual(byId["load-more-button"].hidden, false);

  byId["load-more-button"].dispatch("click", { preventDefault() {} });
  await wait(30);
  assert.deepStrictEqual(
    byId["document-list"].children.map((item) => item.dataset.documentId),
    ["doc-a1", "doc-a2"]
  );
  assert.strictEqual(byId["load-more-button"].hidden, true);
  const callsAfterPage2 = calls.length;

  client.__emit("TOKEN_REFRESHED", {
    access_token: "token-a-refreshed",
    user: sessionA.user,
  });
  await wait(20);
  assert.strictEqual(calls.length, callsAfterPage2);
  assert.strictEqual(byId["document-list"].children.length, 2);

  byId["document-list"].children[0].dispatch("click", { preventDefault() {} });
  let resolveStaleAsk = null;
  fetchHandler = async (url) => {
    if (url === "/ask") {
      return new Promise((resolve) => {
        resolveStaleAsk = () => resolve(jsonResponse(200, {
          answer: "stale answer must not appear",
          model: "test-model",
          response_time_seconds: 0.1,
          usage: { total_tokens: 1 },
        }));
      });
    }
    throw new Error("unexpected fetch " + url);
  };
  byId["question-input"].value = "old question";
  byId["chat-form"].dispatch("submit", { preventDefault() {} });
  await wait(15);
  assert.ok(resolveStaleAsk);

  fetchHandler = async (url) => { throw new Error("unexpected fetch " + url); };
  client.__setSession(null);
  client.__emit("SIGNED_OUT", null);
  await wait(20);
  assert.strictEqual(byId["app-shell"].hidden, true);
  assert.strictEqual(byId["auth-forms"].hidden, false);
  assert.strictEqual(byId["document-list"].children.length, 0);
  assert.strictEqual(byId["question-input"].value, "");
  resolveStaleAsk();
  await wait(20);
  const visibleText = byId["messages"].children.map((item) => item.textContent).join(" ");
  assert.ok(!visibleText.includes("stale answer must not appear"));

  const sessionB = {
    access_token: "token-b",
    user: { id: "user-b", email: "b@example.com" },
  };
  fetchHandler = async (url) => {
    if (url === "/api/auth/me") return jsonResponse(200, { user_id: "user-b" });
    if (url === "/documents?page=1&page_size=50") {
      return jsonResponse(200, {
        documents: [{
          document_id: "doc-b1",
          document_name: "b.pdf",
          chunk_count: 1,
          status: "completed",
          searchable: true,
        }],
        total: 1,
        pagination: { page: 1, page_size: 50, has_more: false, next_page: null },
      });
    }
    throw new Error("unexpected fetch " + url);
  };
  client.__setSession(sessionB);
  client.__emit("SIGNED_IN", sessionB);
  await wait(40);
  assert.strictEqual(byId["auth-user-email"].textContent, "b@example.com");
  assert.deepStrictEqual(
    byId["document-list"].children.map((item) => item.dataset.documentId),
    ["doc-b1"]
  );

  byId["sign-out-button"].dispatch("click", { preventDefault() {} });
  await wait(30);
  assert.strictEqual(authCalls.signOut[0].scope, "local");
  assert.strictEqual(byId["app-shell"].hidden, true);
  assert.strictEqual(byId["auth-forms"].hidden, false);

  byId["show-sign-up"].dispatch("click", { preventDefault() {} });
  assert.strictEqual(byId["sign-up-form"].hidden, false);
  assert.strictEqual(byId["sign-in-form"].hidden, true);
  byId["sign-up-email"].value = "new@example.com";
  byId["sign-up-password"].value = "secret123";
  byId["sign-up-form"].dispatch("submit", { preventDefault() {} });
  await wait(20);
  assert.strictEqual(authCalls.signUp[0].email, "new@example.com");
  assert.strictEqual(authCalls.signUp[0].options.emailRedirectTo, "https://app.test/");
  assert.ok(byId["sign-up-status"].textContent.includes("kiểm tra email"));
  assert.ok(byId["sign-up-status"].classList.contains("is-success"));

  byId["show-sign-in"].dispatch("click", { preventDefault() {} });
  assert.strictEqual(byId["sign-in-form"].hidden, false);
  assert.strictEqual(byId["sign-up-form"].hidden, true);
  byId["sign-in-email"].value = "a@example.com";
  byId["sign-in-password"].value = "secret123";
  byId["sign-in-form"].dispatch("submit", { preventDefault() {} });
  await wait(20);
  assert.strictEqual(authCalls.signInWithPassword[0].email, "a@example.com");
  assert.strictEqual(authCalls.signInWithPassword[0].password, "secret123");
})().catch((error) => {
  console.error(error);
  process.exit(1);
});
"""
    env = os.environ.copy()
    env["APP_JS_PATH"] = str(STATIC_DIR / "app.js")
    result = subprocess.run(
        [node, "-"],
        input=script,
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=False,
        env=env,
    )
    assert result.returncode == 0, result.stderr or result.stdout


def test_frontend_auth_and_pagination_race_regressions():
    node = shutil.which("node")
    if not node:
        pytest.skip("node is not available")
    script = r"""
const fs = require("fs");
const vm = require("vm");
const assert = require("assert");
const source = fs.readFileSync(process.env.APP_JS_PATH, "utf8");

class FakeClassList {
  constructor(element) {
    this.element = element;
    this.values = new Set();
  }
  add(...names) {
    names.forEach((name) => this.values.add(name));
    this.element._className = [...this.values].join(" ");
  }
  remove(...names) {
    names.forEach((name) => this.values.delete(name));
    this.element._className = [...this.values].join(" ");
  }
  toggle(name, force) {
    const enabled = force === undefined ? !this.values.has(name) : Boolean(force);
    if (enabled) this.values.add(name); else this.values.delete(name);
    this.element._className = [...this.values].join(" ");
    return enabled;
  }
  contains(name) {
    return this.values.has(name);
  }
}

class FakeElement {
  constructor(id = "", tag = "div") {
    this.id = id;
    this.tagName = tag.toUpperCase();
    this.children = [];
    this.attributes = {};
    this.listeners = {};
    this._className = "";
    this.classList = new FakeClassList(this);
    this.hidden = false;
    this.disabled = false;
    this.value = "";
    this.textContent = "";
    this.style = {};
    this.dataset = {};
    this.files = [];
    this.scrollTop = 0;
    this.scrollHeight = 0;
    this._parent = null;
  }
  get className() { return this._className; }
  set className(value) {
    this._className = String(value);
    this.classList.values = new Set(this._className.split(/\s+/).filter(Boolean));
  }
  setAttribute(name, value) { this.attributes[name] = String(value); }
  getAttribute(name) { return this.attributes[name]; }
  addEventListener(type, callback) {
    (this.listeners[type] = this.listeners[type] || []).push(callback);
  }
  dispatch(type, event = {}) {
    for (const callback of this.listeners[type] || []) callback(event);
  }
  append(...nodes) {
    for (const node of nodes) {
      node._parent = this;
      this.children.push(node);
    }
  }
  replaceChildren(...nodes) {
    this.children = [];
    this.append(...nodes);
  }
  remove() {
    if (this._parent) {
      this._parent.children = this._parent.children.filter((item) => item !== this);
    }
  }
  querySelector(selector) {
    if (selector.startsWith(".")) {
      const target = selector.slice(1);
      return this.children.find((item) => item.classList.contains(target)) || null;
    }
    return null;
  }
  requestSubmit() {
    this.dispatch("submit", { preventDefault() {} });
  }
}

const ids = [...new Set(
  [...source.matchAll(/document\.getElementById\("([^"]+)"\)/g)].map((match) => match[1])
)];
const deferred = () => {
  let resolve;
  let reject;
  const promise = new Promise((res, rej) => {
    resolve = res;
    reject = rej;
  });
  return { promise, resolve, reject };
};
const response = (status, payload) => ({
  ok: status >= 200 && status < 300,
  status,
  json: async () => payload,
});
const config = {
  supabase_url: "https://project.supabase.co",
  supabase_publishable_key: "sb_publishable_test_public_key_1234567890",
};
const sessionA = { access_token: "token-a", user: { id: "user-a", email: "a@example.com" } };
const sessionB = { access_token: "token-b", user: { id: "user-b", email: "b@example.com" } };
const docA1 = {
  document_id: "doc-a1",
  document_name: "a1.pdf",
  chunk_count: 1,
  status: "completed",
  searchable: true,
};
const docA2 = {
  document_id: "doc-a2",
  document_name: "a2.pdf",
  chunk_count: 1,
  status: "completed",
  searchable: true,
};
const docB1 = {
  document_id: "doc-b1",
  document_name: "b1.pdf",
  chunk_count: 1,
  status: "completed",
  searchable: true,
};
const docNew = {
  document_id: "doc-new",
  document_name: "new.pdf",
  chunk_count: 1,
  status: "completed",
  searchable: true,
};

const configOnlyHandler = async (url) => {
  if (url === "/api/auth/config") return response(200, config);
  throw new Error("unexpected fetch " + url);
};

const makeHarness = async () => {
  const byId = {};
  for (const id of ids) byId[id] = new FakeElement(id);
  const document = {
    getElementById: (id) => byId[id] || null,
    createElement: (tag) => new FakeElement("", tag),
  };
  const timers = [];
  const calls = [];
  let fetchHandler = configOnlyHandler;
  const fetch = async (url, options = {}) => {
    calls.push({ url, options });
    return fetchHandler(url, options);
  };
  let session = null;
  let authCallback = null;
  let nextGetSessionDeferred = null;
  let signOutHandler = async () => {
    session = null;
    return { error: null };
  };
  const authCalls = { signUp: [], signInWithPassword: [], signOut: [] };
  const client = {
    auth: {
      getSession: () => {
        if (nextGetSessionDeferred) {
          const pending = nextGetSessionDeferred;
          nextGetSessionDeferred = null;
          return pending.promise;
        }
        return Promise.resolve({ data: { session }, error: null });
      },
      onAuthStateChange: (callback) => {
        authCallback = callback;
        return { data: { subscription: { unsubscribe() {} } } };
      },
      signInWithPassword: async (args) => {
        authCalls.signInWithPassword.push(args);
        return { data: { session: null }, error: null };
      },
      signUp: async (args) => {
        authCalls.signUp.push(args);
        return { data: { session: null }, error: null };
      },
      signOut: async (args) => {
        authCalls.signOut.push(args);
        return signOutHandler(args);
      },
    },
    __setSession(value) { session = value; },
    __emit(event, value) { if (authCallback) authCallback(event, value); },
  };
  const window = {
    location: { origin: "https://app.test", reload() {} },
    supabase: { createClient: () => client },
  };
  const context = {
    window,
    document,
    fetch,
    Headers,
    FormData,
    AbortController,
    setTimeout: (callback) => {
      timers.push(callback);
      return timers.length;
    },
    clearTimeout() {},
    console,
  };
  vm.runInNewContext(source, context);
  const flush = async () => {
    for (let i = 0; i < 150; i++) {
      await Promise.resolve();
      if (timers.length) {
        const queued = timers.splice(0);
        for (const callback of queued) callback();
      }
    }
  };
  await flush();
  return {
    byId,
    calls,
    client,
    authCalls,
    flush,
    setFetchHandler(handler) { fetchHandler = handler; },
    setNextGetSessionDeferred(pending) { nextGetSessionDeferred = pending; },
    setSignOutHandler(handler) { signOutHandler = handler; },
    dispatch(id, type, event = { preventDefault() {} }) {
      byId[id].dispatch(type, event);
    },
    async uploadFile() {
      const file = new File(["%PDF-1.7\n"], "new.pdf", { type: "application/pdf" });
      byId["pdf-input"].files = [file];
      byId["pdf-input"].dispatch("change", { preventDefault() {} });
      byId["upload-button"].dispatch("click", { preventDefault() {} });
    },
  };
};

const signIn = async (harness, session, documents = [docA1]) => {
  harness.client.__setSession(session);
  harness.client.__emit("SIGNED_IN", session);
  await harness.flush();
};

const documentIds = (harness) =>
  harness.byId["document-list"].children.map((item) => item.dataset.documentId);

(async () => {
  // 1. Request awaiting getSession under A must not send with B's token.
  {
    const harness = await makeHarness();
    harness.setFetchHandler(async (url) => {
      if (url === "/api/auth/me") return response(200, { user_id: "user-a" });
      if (url === "/documents?page=1&page_size=50") {
        return response(200, {
          documents: [docA1],
          total: 1,
          pagination: { page: 1, page_size: 50, has_more: false, next_page: null },
        });
      }
      throw new Error("unexpected fetch " + url);
    });
    await signIn(harness, sessionA);
    assert.deepStrictEqual(documentIds(harness), ["doc-a1"]);

    const pendingGetSession = deferred();
    harness.setNextGetSessionDeferred(pendingGetSession);
    let askSent = false;
    harness.setFetchHandler(async (url) => {
      if (url === "/ask") {
        askSent = true;
        return response(200, {
          answer: "unexpected",
          model: "m",
          response_time_seconds: 0.1,
          usage: { total_tokens: 1 },
        });
      }
      if (url === "/api/auth/me") return response(200, { user_id: "user-b" });
      if (url === "/documents?page=1&page_size=50") {
        return response(200, {
          documents: [docB1],
          total: 1,
          pagination: { page: 1, page_size: 50, has_more: false, next_page: null },
        });
      }
      throw new Error("unexpected fetch " + url);
    });

    harness.byId["question-input"].value = "A question";
    harness.dispatch("chat-form", "submit");
    await harness.flush();

    harness.client.__emit("SIGNED_OUT", null);
    await harness.flush();
    harness.client.__setSession(sessionB);
    harness.client.__emit("SIGNED_IN", sessionB);
    await harness.flush();
    assert.strictEqual(harness.byId["auth-user-email"].textContent, "b@example.com");
    const callsBeforeResolve = harness.calls.length;

    pendingGetSession.resolve({ data: { session: sessionB }, error: null });
    await harness.flush();
    assert.strictEqual(askSent, false);
    assert.strictEqual(harness.calls.length, callsBeforeResolve);
  }

  // 2. Delayed A 401 after B signs in must not clear B or sign B out.
  {
    const harness = await makeHarness();
    harness.setFetchHandler(async (url) => {
      if (url === "/api/auth/me") return response(200, { user_id: "user-a" });
      if (url === "/documents?page=1&page_size=50") {
        return response(200, {
          documents: [docA1],
          total: 1,
          pagination: { page: 1, page_size: 50, has_more: false, next_page: null },
        });
      }
      throw new Error("unexpected fetch " + url);
    });
    await signIn(harness, sessionA);

    const delayedBody = deferred();
    harness.setFetchHandler(async (url) => {
      if (url === "/ask") {
        return { ok: false, status: 401, json: () => delayedBody.promise };
      }
      if (url === "/api/auth/me") return response(200, { user_id: "user-b" });
      if (url === "/documents?page=1&page_size=50") {
        return response(200, {
          documents: [docB1],
          total: 1,
          pagination: { page: 1, page_size: 50, has_more: false, next_page: null },
        });
      }
      throw new Error("unexpected fetch " + url);
    });
    harness.byId["question-input"].value = "A question";
    harness.dispatch("chat-form", "submit");
    await harness.flush();

    harness.client.__emit("SIGNED_OUT", null);
    await harness.flush();
    harness.client.__setSession(sessionB);
    harness.client.__emit("SIGNED_IN", sessionB);
    await harness.flush();
    assert.strictEqual(harness.byId["auth-user-email"].textContent, "b@example.com");
    assert.deepStrictEqual(documentIds(harness), ["doc-b1"]);
    const signOutCount = harness.authCalls.signOut.length;

    delayedBody.resolve({ detail: "expired" });
    await harness.flush();
    assert.strictEqual(harness.byId["app-shell"].hidden, false);
    assert.strictEqual(harness.byId["auth-screen"].hidden, true);
    assert.strictEqual(harness.byId["auth-user-email"].textContent, "b@example.com");
    assert.deepStrictEqual(documentIds(harness), ["doc-b1"]);
    assert.strictEqual(harness.authCalls.signOut.length, signOutCount);
  }

  // 3. Delayed A /api/auth/me after B signs in must not sign out/deactivate B.
  {
    const harness = await makeHarness();
    const delayedMe = deferred();
    let meCalls = 0;
    harness.setFetchHandler(async (url) => {
      if (url === "/api/auth/me") {
        meCalls += 1;
        if (meCalls === 1) return delayedMe.promise;
        return response(200, { user_id: "user-b" });
      }
      if (url === "/documents?page=1&page_size=50") {
        return response(200, {
          documents: [docB1],
          total: 1,
          pagination: { page: 1, page_size: 50, has_more: false, next_page: null },
        });
      }
      throw new Error("unexpected fetch " + url);
    });
    harness.client.__setSession(sessionA);
    harness.client.__emit("SIGNED_IN", sessionA);
    await harness.flush();
    assert.strictEqual(meCalls, 1);

    harness.client.__setSession(sessionB);
    harness.client.__emit("SIGNED_IN", sessionB);
    await harness.flush();
    const beforeResolveCalls = harness.calls.length;
    delayedMe.resolve(response(401, { detail: "expired" }));
    await harness.flush();

    assert.strictEqual(harness.authCalls.signOut.length, 0);
    assert.strictEqual(harness.byId["app-shell"].hidden, false);
    assert.strictEqual(harness.byId["auth-user-email"].textContent, "b@example.com");
    assert.deepStrictEqual(documentIds(harness), ["doc-b1"]);
    assert.ok(harness.calls.length > beforeResolveCalls);
  }

  // 4. Pending page 2 must not append/overwrite after upload page-1 refresh.
  {
    const harness = await makeHarness();
    const pendingPage2 = deferred();
    let page1Calls = 0;
    harness.setFetchHandler(async (url) => {
      if (url === "/api/auth/me") return response(200, { user_id: "user-a" });
      if (url === "/documents?page=1&page_size=50") {
        page1Calls += 1;
        if (page1Calls === 1) {
          return response(200, {
            documents: [docA1],
            total: 1,
            pagination: { page: 1, page_size: 50, has_more: true, next_page: 2 },
          });
        }
        return response(200, {
          documents: [docNew, docA1],
          total: 2,
          pagination: { page: 1, page_size: 50, has_more: true, next_page: 2 },
        });
      }
      if (url === "/documents?page=2&page_size=50") {
        return pendingPage2.promise;
      }
      if (url === "/upload-pdf") {
        return response(200, { document_id: "doc-new", message: "Đã nạp tài liệu." });
      }
      throw new Error("unexpected fetch " + url);
    });
    await signIn(harness, sessionA);
    harness.dispatch("load-more-button", "click");
    await harness.flush();

    await harness.uploadFile();
    await harness.flush();
    assert.deepStrictEqual(documentIds(harness), ["doc-new", "doc-a1"]);
    assert.strictEqual(harness.byId["load-more-button"].hidden, false);

    pendingPage2.resolve(response(200, {
      documents: [docA1, docA2],
      total: 2,
      pagination: { page: 2, page_size: 50, has_more: false, next_page: null },
    }));
    await harness.flush();
    assert.deepStrictEqual(documentIds(harness), ["doc-new", "doc-a1"]);
    assert.strictEqual(harness.byId["load-more-button"].hidden, false);
    assert.strictEqual(harness.byId["documents-pagination-status"].textContent, "");
    const selectedButton = harness.byId["document-list"].children.find(
      (item) => item.dataset.documentId === "doc-new"
    );
    assert.ok(selectedButton && selectedButton.classList.contains("is-selected"));
  }

  // 5. Two overlapping page-1 loads completing in reverse order.
  {
    const harness = await makeHarness();
    const oldPage1 = deferred();
    let page1Calls = 0;
    harness.setFetchHandler(async (url) => {
      if (url === "/api/auth/me") return response(200, { user_id: "user-a" });
      if (url === "/documents?page=1&page_size=50") {
        page1Calls += 1;
        if (page1Calls === 1) return oldPage1.promise;
        return response(200, {
          documents: [docNew, docA1],
          total: 2,
          pagination: { page: 1, page_size: 50, has_more: false, next_page: null },
        });
      }
      if (url === "/upload-pdf") {
        return response(200, { document_id: "doc-new", message: "Đã nạp tài liệu." });
      }
      throw new Error("unexpected fetch " + url);
    });
    harness.client.__setSession(sessionA);
    harness.client.__emit("SIGNED_IN", sessionA);
    await harness.flush();
    assert.strictEqual(page1Calls, 1);
    assert.strictEqual(harness.byId["app-shell"].hidden, false);

    await harness.uploadFile();
    await harness.flush();
    assert.deepStrictEqual(documentIds(harness), ["doc-new", "doc-a1"]);

    oldPage1.resolve(response(200, {
      documents: [docA1],
      total: 1,
      pagination: { page: 1, page_size: 50, has_more: true, next_page: 2 },
    }));
    await harness.flush();
    assert.deepStrictEqual(documentIds(harness), ["doc-new", "doc-a1"]);
    assert.strictEqual(harness.byId["load-more-button"].hidden, true);
  }

  // 6. Stale request finally must not clear a newer request's loading state.
  {
    const harness = await makeHarness();
    const oldPage2 = deferred();
    const newPage2 = deferred();
    let page2Calls = 0;
    harness.setFetchHandler(async (url) => {
      if (url === "/api/auth/me") return response(200, { user_id: "user-a" });
      if (url === "/documents?page=1&page_size=50") {
        return response(200, {
          documents: [docA1],
          total: 1,
          pagination: { page: 1, page_size: 50, has_more: true, next_page: 2 },
        });
      }
      if (url === "/documents?page=2&page_size=50") {
        page2Calls += 1;
        return page2Calls === 1 ? oldPage2.promise : newPage2.promise;
      }
      if (url === "/upload-pdf") {
        return response(200, { document_id: "doc-new", message: "Đã nạp tài liệu." });
      }
      throw new Error("unexpected fetch " + url);
    });
    await signIn(harness, sessionA);
    harness.dispatch("load-more-button", "click");
    await harness.flush();

    await harness.uploadFile();
    await harness.flush();
    harness.dispatch("load-more-button", "click");
    await harness.flush();
    assert.strictEqual(harness.byId["load-more-button"].disabled, true);
    assert.strictEqual(harness.byId["load-more-button"].textContent, "Đang tải...");

    oldPage2.resolve(response(503, { detail: "stale error" }));
    await harness.flush();
    assert.strictEqual(harness.byId["load-more-button"].disabled, true);
    assert.strictEqual(harness.byId["load-more-button"].textContent, "Đang tải...");
    assert.strictEqual(harness.byId["documents-pagination-status"].textContent, "");

    newPage2.resolve(response(200, {
      documents: [docNew, docA1, docA2],
      total: 3,
      pagination: { page: 2, page_size: 50, has_more: false, next_page: null },
    }));
    await harness.flush();
    assert.deepStrictEqual(documentIds(harness), ["doc-a1", "doc-new", "doc-a2"]);
    assert.strictEqual(harness.byId["load-more-button"].hidden, true);
  }

  // 7. A delayed/stale SIGNED_OUT from the old account cannot deactivate a newer account.
  {
    const harness = await makeHarness();
    harness.setFetchHandler(async (url) => {
      if (url === "/api/auth/me") return response(200, { user_id: "user-a" });
      if (url === "/documents?page=1&page_size=50") {
        return response(200, {
          documents: [docA1],
          total: 1,
          pagination: { page: 1, page_size: 50, has_more: false, next_page: null },
        });
      }
      throw new Error("unexpected fetch " + url);
    });
    await signIn(harness, sessionA);
    assert.deepStrictEqual(documentIds(harness), ["doc-a1"]);

    const delayedSignOut = deferred();
    harness.setSignOutHandler(async () => {
      await delayedSignOut.promise;
      harness.client.__emit("SIGNED_OUT", null);
      return { error: null };
    });
    harness.dispatch("sign-out-button", "click");
    await harness.flush();

    harness.setFetchHandler(async (url) => {
      if (url === "/api/auth/me") return response(200, { user_id: "user-b" });
      if (url === "/documents?page=1&page_size=50") {
        return response(200, {
          documents: [docB1],
          total: 1,
          pagination: { page: 1, page_size: 50, has_more: false, next_page: null },
        });
      }
      throw new Error("unexpected fetch " + url);
    });
    harness.client.__setSession(sessionB);
    harness.client.__emit("SIGNED_IN", sessionB);
    await harness.flush();
    assert.strictEqual(harness.byId["app-shell"].hidden, false);
    assert.strictEqual(harness.byId["auth-user-email"].textContent, "b@example.com");
    assert.deepStrictEqual(documentIds(harness), ["doc-b1"]);
    const callsBeforeStaleSignedOut = harness.calls.length;

    delayedSignOut.resolve();
    await harness.flush();
    assert.strictEqual(harness.calls.length, callsBeforeStaleSignedOut);
    assert.strictEqual(harness.byId["app-shell"].hidden, false);
    assert.strictEqual(harness.byId["auth-screen"].hidden, true);
    assert.strictEqual(harness.byId["auth-user-email"].textContent, "b@example.com");
    assert.deepStrictEqual(documentIds(harness), ["doc-b1"]);
  }

  // 8. Stale INITIAL_SESSION and SIGNED_IN events cannot activate an outdated account.
  {
    const harness = await makeHarness();
    harness.setFetchHandler(async (url) => {
      if (url === "/api/auth/me") return response(200, { user_id: "user-b" });
      if (url === "/documents?page=1&page_size=50") {
        return response(200, {
          documents: [docB1],
          total: 1,
          pagination: { page: 1, page_size: 50, has_more: false, next_page: null },
        });
      }
      throw new Error("unexpected fetch " + url);
    });
    await signIn(harness, sessionB);
    const callsBeforeStale = harness.calls.length;

    harness.client.__emit("INITIAL_SESSION", sessionA);
    await harness.flush();
    assert.strictEqual(harness.calls.length, callsBeforeStale);
    assert.strictEqual(harness.byId["app-shell"].hidden, false);
    assert.strictEqual(harness.byId["auth-screen"].hidden, true);
    assert.strictEqual(harness.byId["auth-user-email"].textContent, "b@example.com");
    assert.deepStrictEqual(documentIds(harness), ["doc-b1"]);

    harness.client.__emit("SIGNED_IN", sessionA);
    await harness.flush();
    assert.strictEqual(harness.calls.length, callsBeforeStale);
    assert.strictEqual(harness.byId["app-shell"].hidden, false);
    assert.strictEqual(harness.byId["auth-screen"].hidden, true);
    assert.strictEqual(harness.byId["auth-user-email"].textContent, "b@example.com");
    assert.deepStrictEqual(documentIds(harness), ["doc-b1"]);
  }

  // 9. A current-session 401 notice remains after the resulting local SIGNED_OUT.
  {
    const harness = await makeHarness();
    const serverNotice = "Phiên đăng nhập đã hết hạn trên máy chủ.";
    harness.setFetchHandler(async (url) => {
      if (url === "/api/auth/me") return response(200, { user_id: "user-a" });
      if (url === "/documents?page=1&page_size=50") {
        return response(200, {
          documents: [docA1],
          total: 1,
          pagination: { page: 1, page_size: 50, has_more: false, next_page: null },
        });
      }
      if (url === "/ask") return response(401, { detail: serverNotice });
      throw new Error("unexpected fetch " + url);
    });
    await signIn(harness, sessionA);
    harness.setSignOutHandler(async () => {
      harness.client.__setSession(null);
      harness.client.__emit("SIGNED_OUT", null);
      return { error: null };
    });

    harness.byId["question-input"].value = "A question";
    harness.dispatch("chat-form", "submit");
    await harness.flush();

    assert.strictEqual(harness.authCalls.signOut.length, 1);
    assert.strictEqual(harness.authCalls.signOut[0].scope, "local");
    assert.strictEqual(harness.byId["app-shell"].hidden, true);
    assert.strictEqual(harness.byId["auth-screen"].hidden, false);
    assert.strictEqual(harness.byId["auth-forms"].hidden, false);
    assert.strictEqual(harness.byId["auth-status-message"].textContent, serverNotice);
    assert.ok(harness.byId["auth-status-message"].classList.contains("is-error"));
    assert.deepStrictEqual(documentIds(harness), []);
  }

  // 10. A genuine user-initiated sign-out still resets the application and clears notices.
  {
    const harness = await makeHarness();
    harness.setFetchHandler(async (url) => {
      if (url === "/api/auth/me") return response(200, { user_id: "user-a" });
      if (url === "/documents?page=1&page_size=50") {
        return response(200, {
          documents: [docA1],
          total: 1,
          pagination: { page: 1, page_size: 50, has_more: false, next_page: null },
        });
      }
      throw new Error("unexpected fetch " + url);
    });
    await signIn(harness, sessionA);
    harness.setSignOutHandler(async () => {
      harness.client.__setSession(null);
      harness.client.__emit("SIGNED_OUT", null);
      return { error: null };
    });

    harness.dispatch("sign-out-button", "click");
    await harness.flush();

    assert.strictEqual(harness.authCalls.signOut.length, 1);
    assert.strictEqual(harness.authCalls.signOut[0].scope, "local");
    assert.strictEqual(harness.byId["app-shell"].hidden, true);
    assert.strictEqual(harness.byId["auth-screen"].hidden, false);
    assert.strictEqual(harness.byId["auth-forms"].hidden, false);
    assert.strictEqual(harness.byId["auth-status-message"].textContent, "");
    assert.deepStrictEqual(documentIds(harness), []);
    assert.strictEqual(harness.byId["question-input"].value, "");
    assert.strictEqual(harness.byId["question-input"].disabled, true);
  }

  // 11. A genuine SIGNED_OUT for B with no current session is not swallowed by A's pending local sign-out.
  {
    const harness = await makeHarness();
    harness.setFetchHandler(async (url) => {
      if (url === "/api/auth/me") return response(200, { user_id: "user-a" });
      if (url === "/documents?page=1&page_size=50") {
        return response(200, {
          documents: [docA1],
          total: 1,
          pagination: { page: 1, page_size: 50, has_more: false, next_page: null },
        });
      }
      throw new Error("unexpected fetch " + url);
    });
    await signIn(harness, sessionA);

    const pendingSignOutA = deferred();
    harness.setSignOutHandler(async () => {
      await pendingSignOutA.promise;
      return { error: null };
    });
    harness.dispatch("sign-out-button", "click");
    await harness.flush();
    assert.strictEqual(harness.byId["auth-forms"].hidden, false);

    harness.setFetchHandler(async (url) => {
      if (url === "/api/auth/me") return response(200, { user_id: "user-b" });
      if (url === "/documents?page=1&page_size=50") {
        return response(200, {
          documents: [docB1],
          total: 1,
          pagination: { page: 1, page_size: 50, has_more: false, next_page: null },
        });
      }
      throw new Error("unexpected fetch " + url);
    });
    harness.client.__setSession(sessionB);
    harness.client.__emit("SIGNED_IN", sessionB);
    await harness.flush();
    assert.strictEqual(harness.byId["app-shell"].hidden, false);
    assert.strictEqual(harness.byId["auth-user-email"].textContent, "b@example.com");
    assert.deepStrictEqual(documentIds(harness), ["doc-b1"]);

    harness.client.__setSession(null);
    harness.client.__emit("SIGNED_OUT", null);
    await harness.flush();
    assert.strictEqual(harness.byId["app-shell"].hidden, true);
    assert.strictEqual(harness.byId["auth-screen"].hidden, false);
    assert.strictEqual(harness.byId["auth-forms"].hidden, false);
    assert.strictEqual(harness.byId["auth-status-message"].textContent, "");
    assert.deepStrictEqual(documentIds(harness), []);
    assert.strictEqual(harness.byId["question-input"].value, "");
    assert.strictEqual(harness.byId["question-input"].disabled, true);

    pendingSignOutA.resolve();
    await harness.flush();
  }

  // 12. A failed local sign-out must not poison a later account session.
  {
    const harness = await makeHarness();
    const serverNotice = "Phiên đăng nhập đã hết hạn trên máy chủ.";
    harness.setFetchHandler(async (url) => {
      if (url === "/api/auth/me") return response(200, { user_id: "user-a" });
      if (url === "/documents?page=1&page_size=50") {
        return response(200, {
          documents: [docA1],
          total: 1,
          pagination: { page: 1, page_size: 50, has_more: false, next_page: null },
        });
      }
      if (url === "/ask") return response(401, { detail: serverNotice });
      throw new Error("unexpected fetch " + url);
    });
    await signIn(harness, sessionA);
    harness.setSignOutHandler(async () => {
      throw new Error("signOut failed");
    });

    harness.byId["question-input"].value = "A question";
    harness.dispatch("chat-form", "submit");
    await harness.flush();
    assert.strictEqual(harness.authCalls.signOut.length, 1);
    assert.strictEqual(harness.byId["auth-status-message"].textContent, serverNotice);

    harness.setFetchHandler(async (url) => {
      if (url === "/api/auth/me") return response(200, { user_id: "user-b" });
      if (url === "/documents?page=1&page_size=50") {
        return response(200, {
          documents: [docB1],
          total: 1,
          pagination: { page: 1, page_size: 50, has_more: false, next_page: null },
        });
      }
      throw new Error("unexpected fetch " + url);
    });
    harness.client.__setSession(sessionB);
    harness.client.__emit("SIGNED_IN", sessionB);
    await harness.flush();
    assert.strictEqual(harness.byId["app-shell"].hidden, false);
    assert.strictEqual(harness.byId["auth-user-email"].textContent, "b@example.com");
    assert.deepStrictEqual(documentIds(harness), ["doc-b1"]);

    harness.client.__setSession(null);
    harness.client.__emit("SIGNED_OUT", null);
    await harness.flush();
    assert.strictEqual(harness.byId["app-shell"].hidden, true);
    assert.strictEqual(harness.byId["auth-forms"].hidden, false);
    assert.strictEqual(harness.byId["auth-status-message"].textContent, "");
    assert.deepStrictEqual(documentIds(harness), []);
  }

  // 13. A failed user sign-out must clear tracking before a later account signs out.
  {
    const harness = await makeHarness();
    harness.setFetchHandler(async (url) => {
      if (url === "/api/auth/me") return response(200, { user_id: "user-a" });
      if (url === "/documents?page=1&page_size=50") {
        return response(200, {
          documents: [docA1],
          total: 1,
          pagination: { page: 1, page_size: 50, has_more: false, next_page: null },
        });
      }
      throw new Error("unexpected fetch " + url);
    });
    await signIn(harness, sessionA);
    harness.setSignOutHandler(async () => ({ error: new Error("signOut failed") }));

    harness.dispatch("sign-out-button", "click");
    await harness.flush();
    assert.strictEqual(harness.byId["app-shell"].hidden, true);
    assert.strictEqual(harness.byId["auth-status-message"].textContent, "Không thể đăng xuất hoàn toàn. Vui lòng thử lại.");

    harness.setFetchHandler(async (url) => {
      if (url === "/api/auth/me") return response(200, { user_id: "user-b" });
      if (url === "/documents?page=1&page_size=50") {
        return response(200, {
          documents: [docB1],
          total: 1,
          pagination: { page: 1, page_size: 50, has_more: false, next_page: null },
        });
      }
      throw new Error("unexpected fetch " + url);
    });
    harness.client.__setSession(sessionB);
    harness.client.__emit("SIGNED_IN", sessionB);
    await harness.flush();
    assert.strictEqual(harness.byId["app-shell"].hidden, false);
    assert.deepStrictEqual(documentIds(harness), ["doc-b1"]);

    harness.client.__setSession(null);
    harness.client.__emit("SIGNED_OUT", null);
    await harness.flush();
    assert.strictEqual(harness.byId["app-shell"].hidden, true);
    assert.strictEqual(harness.byId["auth-forms"].hidden, false);
    assert.strictEqual(harness.byId["auth-status-message"].textContent, "");
    assert.deepStrictEqual(documentIds(harness), []);
  }

  // 14. SIGNED_OUT while getSession returns a different user clears A and activates B.
  {
    const harness = await makeHarness();
    harness.setFetchHandler(async (url) => {
      if (url === "/api/auth/me") return response(200, { user_id: "user-a" });
      if (url === "/documents?page=1&page_size=50") {
        return response(200, {
          documents: [docA1],
          total: 1,
          pagination: { page: 1, page_size: 50, has_more: false, next_page: null },
        });
      }
      throw new Error("unexpected fetch " + url);
    });
    await signIn(harness, sessionA);
    assert.strictEqual(harness.byId["app-shell"].hidden, false);
    assert.strictEqual(harness.byId["auth-user-email"].textContent, "a@example.com");
    assert.deepStrictEqual(documentIds(harness), ["doc-a1"]);

    const delayedMeB = deferred();
    harness.setFetchHandler(async (url) => {
      if (url === "/api/auth/me") return delayedMeB.promise;
      if (url === "/documents?page=1&page_size=50") {
        return response(200, {
          documents: [docB1],
          total: 1,
          pagination: { page: 1, page_size: 50, has_more: false, next_page: null },
        });
      }
      throw new Error("unexpected fetch " + url);
    });
    harness.client.__setSession(sessionB);
    harness.client.__emit("SIGNED_OUT", null);
    await harness.flush();

    assert.deepStrictEqual(documentIds(harness), []);
    assert.strictEqual(harness.byId["app-shell"].hidden, true);
    assert.strictEqual(harness.byId["account-controls"].hidden, true);
    assert.strictEqual(harness.byId["auth-loading"].hidden, false);

    delayedMeB.resolve(response(200, { user_id: "user-b" }));
    await harness.flush();
    assert.strictEqual(harness.byId["app-shell"].hidden, false);
    assert.strictEqual(harness.byId["auth-screen"].hidden, true);
    assert.strictEqual(harness.byId["auth-user-email"].textContent, "b@example.com");
    assert.deepStrictEqual(documentIds(harness), ["doc-b1"]);
    assert.ok(!documentIds(harness).includes("doc-a1"));
  }
})().catch((error) => {
  console.error(error);
  process.exit(1);
});
"""
    env = os.environ.copy()
    env["APP_JS_PATH"] = str(STATIC_DIR / "app.js")
    result = subprocess.run(
        [node, "-"],
        input=script,
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=False,
        env=env,
    )
    assert result.returncode == 0, result.stderr or result.stdout


def test_frontend_async_indexing_polling_and_chat_readiness():
    node = shutil.which("node")
    if not node:
        pytest.skip("node is not available")
    script = r"""
const fs = require("fs");
const vm = require("vm");
const assert = require("assert");
const source = fs.readFileSync(process.env.APP_JS_PATH, "utf8");

class FakeClassList {
  constructor(element) {
    this.element = element;
    this.values = new Set();
  }
  add(...names) {
    names.forEach((name) => this.values.add(name));
    this.element._className = [...this.values].join(" ");
  }
  remove(...names) {
    names.forEach((name) => this.values.delete(name));
    this.element._className = [...this.values].join(" ");
  }
  toggle(name, force) {
    const enabled = force === undefined ? !this.values.has(name) : Boolean(force);
    if (enabled) this.values.add(name); else this.values.delete(name);
    this.element._className = [...this.values].join(" ");
    return enabled;
  }
  contains(name) {
    return this.values.has(name);
  }
}

class FakeElement {
  constructor(id = "", tag = "div") {
    this.id = id;
    this.tagName = tag.toUpperCase();
    this.children = [];
    this.attributes = {};
    this.listeners = {};
    this._className = "";
    this.classList = new FakeClassList(this);
    this.hidden = false;
    this.disabled = false;
    this.value = "";
    this.textContent = "";
    this.style = {};
    this.dataset = {};
    this.files = [];
    this.scrollTop = 0;
    this.scrollHeight = 0;
    this._parent = null;
  }
  get className() { return this._className; }
  set className(value) {
    this._className = String(value);
    this.classList.values = new Set(this._className.split(/\s+/).filter(Boolean));
  }
  setAttribute(name, value) { this.attributes[name] = String(value); }
  getAttribute(name) { return this.attributes[name]; }
  addEventListener(type, callback) {
    (this.listeners[type] = this.listeners[type] || []).push(callback);
  }
  dispatch(type, event = {}) {
    for (const callback of this.listeners[type] || []) callback(event);
  }
  append(...nodes) {
    for (const node of nodes) {
      node._parent = this;
      this.children.push(node);
    }
  }
  replaceChildren(...nodes) {
    this.children = [];
    this.append(...nodes);
  }
  remove() {
    if (this._parent) {
      this._parent.children = this._parent.children.filter((item) => item !== this);
    }
  }
  querySelector(selector) {
    if (selector.startsWith(".")) {
      const target = selector.slice(1);
      return this.children.find((item) => item.classList.contains(target)) || null;
    }
    return null;
  }
  requestSubmit() {
    this.dispatch("submit", { preventDefault() {} });
  }
}

const ids = [...new Set(
  [...source.matchAll(/document\.getElementById\("([^"]+)"\)/g)].map((match) => match[1])
)];
const deferred = () => {
  let resolve;
  let reject;
  const promise = new Promise((res, rej) => {
    resolve = res;
    reject = rej;
  });
  return { promise, resolve, reject };
};
const response = (status, payload) => ({
  ok: status >= 200 && status < 300,
  status,
  json: async () => payload,
});
const config = {
  supabase_url: "https://project.supabase.co",
  supabase_publishable_key: "sb_publishable_test_public_key_1234567890",
};
const sessionA = { access_token: "token-a", user: { id: "user-a", email: "a@example.com" } };
const sessionB = { access_token: "token-b", user: { id: "user-b", email: "b@example.com" } };
const docQueued = {
  document_id: "doc-q",
  document_name: "queued.pdf",
  chunk_count: 0,
  status: "queued",
  searchable: false,
};
const docRunning = {
  document_id: "doc-q",
  document_name: "queued.pdf",
  chunk_count: 0,
  status: "running",
  searchable: false,
};
const docVerifying = {
  document_id: "doc-q",
  document_name: "queued.pdf",
  chunk_count: 0,
  status: "verifying",
  searchable: false,
};
const docCompletedEmpty = {
  document_id: "doc-q",
  document_name: "queued.pdf",
  chunk_count: 0,
  status: "completed",
  searchable: false,
};
const docReady = {
  document_id: "doc-q",
  document_name: "queued.pdf",
  chunk_count: 3,
  status: "completed",
  searchable: true,
};
const docBReady = {
  document_id: "doc-b",
  document_name: "b.pdf",
  chunk_count: 2,
  status: "completed",
  searchable: true,
};

const makeHarness = async () => {
  const byId = {};
  for (const id of ids) byId[id] = new FakeElement(id);
  const document = {
    getElementById: (id) => byId[id] || null,
    createElement: (tag) => new FakeElement("", tag),
  };
  const timers = new Map();
  let nextTimerId = 1;
  const calls = [];
  let fetchHandler = async (url) => {
    if (url === "/api/auth/config") return response(200, config);
    throw new Error("unexpected fetch " + url);
  };
  const fetch = async (url, options = {}) => {
    calls.push({ url, options });
    return fetchHandler(url, options);
  };
  let session = null;
  let authCallback = null;
  const client = {
    auth: {
      getSession: async () => ({ data: { session }, error: null }),
      onAuthStateChange: (callback) => {
        authCallback = callback;
        return { data: { subscription: { unsubscribe() {} } } };
      },
      signInWithPassword: async () => ({ data: { session: null }, error: null }),
      signUp: async () => ({ data: { session: null }, error: null }),
      signOut: async () => {
        session = null;
        return { error: null };
      },
    },
    __setSession(value) { session = value; },
    __emit(event, value) { if (authCallback) authCallback(event, value); },
  };
  const window = {
    location: { origin: "https://app.test", reload() {} },
    supabase: { createClient: () => client },
  };
  const context = {
    window,
    document,
    fetch,
    Headers,
    FormData,
    AbortController,
    setTimeout: (callback, delay = 0) => {
      const id = nextTimerId++;
      timers.set(id, { callback, delay: Number(delay) || 0 });
      return id;
    },
    clearTimeout: (id) => {
      timers.delete(id);
    },
    console,
  };
  vm.runInNewContext(source, context);
  const flushMicrotasks = async () => {
    for (let i = 0; i < 80; i += 1) {
      await Promise.resolve();
    }
  };
  const runDueTimers = async (predicate) => {
    let ran = false;
    while (true) {
      let found = null;
      for (const [id, timer] of timers) {
        if (!predicate(timer)) continue;
        if (!found || timer.delay < found.timer.delay) {
          found = { id, timer };
        }
      }
      if (!found) break;
      timers.delete(found.id);
      found.timer.callback();
      ran = true;
      await flushMicrotasks();
    }
    return ran;
  };
  const flush = async () => {
    for (let i = 0; i < 8; i += 1) {
      await flushMicrotasks();
      const ran = await runDueTimers((timer) => timer.delay === 0);
      if (!ran) break;
    }
    await flushMicrotasks();
  };
  const delayedTimers = () =>
    [...timers.values()].filter((timer) => timer.delay > 0).map((timer) => timer.delay);
  const runNextDelayedTimer = async () => {
    let found = null;
    for (const [id, timer] of timers) {
      if (timer.delay <= 0) continue;
      if (!found || timer.delay < found.timer.delay) {
        found = { id, timer };
      }
    }
    if (!found) return null;
    timers.delete(found.id);
    found.timer.callback();
    await flushMicrotasks();
    return found.timer.delay;
  };
  await flush();
  return {
    byId,
    calls,
    client,
    flush,
    flushMicrotasks,
    delayedTimers,
    runNextDelayedTimer,
    setFetchHandler(handler) { fetchHandler = handler; },
    documentStatuses() {
      return byId["document-list"].children.map((item) => {
        const status = item.children.find((child) => child.classList.contains("document-status"));
        return {
          id: item.dataset.documentId,
          text: status ? status.textContent : "",
          kind: status ? status.dataset.statusKind : "",
        };
      });
    },
    documentIds() {
      return byId["document-list"].children.map((item) => item.dataset.documentId);
    },
  };
};

const signIn = async (harness, session) => {
  harness.client.__setSession(session);
  harness.client.__emit("SIGNED_IN", session);
  await harness.flush();
};

(async () => {
  // 1. Pending document polls through queued -> running -> completed without chunks.
  {
    const harness = await makeHarness();
    let documentCalls = 0;
    harness.setFetchHandler(async (url) => {
      if (url === "/api/auth/me") return response(200, { user_id: "user-a" });
      if (url === "/documents?page=1&page_size=50") {
        documentCalls += 1;
        if (documentCalls === 1) {
          return response(200, {
            documents: [docQueued],
            total: 1,
            pagination: { page: 1, page_size: 50, has_more: true, next_page: 2 },
          });
        }
        if (documentCalls === 2) {
          return response(200, {
            documents: [docRunning],
            total: 1,
            pagination: { page: 1, page_size: 50, has_more: false, next_page: null },
          });
        }
        return response(200, {
          documents: [docCompletedEmpty],
          total: 1,
          pagination: { page: 1, page_size: 50, has_more: false, next_page: null },
        });
      }
      throw new Error("unexpected fetch " + url);
    });

    await signIn(harness, sessionA);
    assert.deepStrictEqual(harness.delayedTimers(), [15000]);
    assert.deepStrictEqual(harness.documentStatuses(), [
      { id: "doc-q", text: "Đang xếp hàng", kind: "queued" },
    ]);
    assert.strictEqual(harness.byId["question-input"].disabled, true);
    assert.strictEqual(harness.byId["send-button"].disabled, true);
    assert.strictEqual(harness.byId["load-more-button"].hidden, false);

    assert.strictEqual(await harness.runNextDelayedTimer(), 15000);
    assert.strictEqual(documentCalls, 2);
    assert.deepStrictEqual(harness.documentStatuses(), [
      { id: "doc-q", text: "Đang xử lý", kind: "running" },
    ]);
    assert.strictEqual(harness.byId["question-input"].disabled, true);
    assert.strictEqual(harness.byId["load-more-button"].hidden, false);
    assert.deepStrictEqual(harness.delayedTimers(), [15000]);

    assert.strictEqual(await harness.runNextDelayedTimer(), 15000);
    assert.strictEqual(documentCalls, 3);
    assert.deepStrictEqual(harness.documentStatuses(), [
      { id: "doc-q", text: "Hoàn tất nhưng chưa có chunk tìm kiếm", kind: "completed_empty" },
    ]);
    assert.strictEqual(harness.byId["question-input"].disabled, true);
    assert.strictEqual(harness.byId["send-button"].disabled, true);
    assert.deepStrictEqual(harness.delayedTimers(), []);
  }

  // 2. Ready document enables chat and stops polling.
  {
    const harness = await makeHarness();
    let documentCalls = 0;
    harness.setFetchHandler(async (url) => {
      if (url === "/api/auth/me") return response(200, { user_id: "user-a" });
      if (url === "/documents?page=1&page_size=50") {
        documentCalls += 1;
        return response(200, {
          documents: [documentCalls === 1 ? docVerifying : docReady],
          total: 1,
          pagination: { page: 1, page_size: 50, has_more: false, next_page: null },
        });
      }
      throw new Error("unexpected fetch " + url);
    });

    await signIn(harness, sessionA);
    assert.deepStrictEqual(harness.documentStatuses(), [
      { id: "doc-q", text: "Đang xác minh", kind: "verifying" },
    ]);
    assert.strictEqual(harness.byId["question-input"].disabled, true);
    assert.deepStrictEqual(harness.delayedTimers(), [15000]);

    await harness.runNextDelayedTimer();
    assert.deepStrictEqual(harness.documentStatuses(), [
      { id: "doc-q", text: "Sẵn sàng", kind: "ready" },
    ]);
    assert.strictEqual(harness.byId["question-input"].disabled, false);
    assert.strictEqual(harness.byId["send-button"].disabled, false);
    assert.deepStrictEqual(harness.delayedTimers(), []);
  }

  // 2b. Terminal indexing failures are displayed clearly and do not poll.
  {
    const harness = await makeHarness();
    harness.setFetchHandler(async (url) => {
      if (url === "/api/auth/me") return response(200, { user_id: "user-a" });
      if (url === "/documents?page=1&page_size=50") {
        return response(200, {
          documents: [{
            document_id: "doc-failed",
            document_name: "failed.pdf",
            chunk_count: 0,
            status: "error",
            searchable: false,
          }],
          total: 1,
          pagination: { page: 1, page_size: 50, has_more: false, next_page: null },
        });
      }
      throw new Error("unexpected fetch " + url);
    });

    await signIn(harness, sessionA);
    assert.deepStrictEqual(harness.documentStatuses(), [
      { id: "doc-failed", text: "Thất bại", kind: "failed" },
    ]);
    assert.strictEqual(harness.byId["question-input"].disabled, true);
    assert.strictEqual(harness.byId["send-button"].disabled, true);
    assert.deepStrictEqual(harness.delayedTimers(), []);
  }

  // 3. A poll in flight cannot overlap another poll or schedule a duplicate timer.
  {
    const harness = await makeHarness();
    const pendingPoll = deferred();
    let documentCalls = 0;
    harness.setFetchHandler(async (url) => {
      if (url === "/api/auth/me") return response(200, { user_id: "user-a" });
      if (url === "/documents?page=1&page_size=50") {
        documentCalls += 1;
        if (documentCalls === 1) {
          return response(200, {
            documents: [docQueued],
            total: 1,
            pagination: { page: 1, page_size: 50, has_more: false, next_page: null },
          });
        }
        return pendingPoll.promise;
      }
      throw new Error("unexpected fetch " + url);
    });

    await signIn(harness, sessionA);
    assert.strictEqual(await harness.runNextDelayedTimer(), 15000);
    await harness.flushMicrotasks();
    assert.strictEqual(documentCalls, 2);
    assert.deepStrictEqual(harness.delayedTimers(), []);

    pendingPoll.resolve(response(200, {
      documents: [docReady],
      total: 1,
      pagination: { page: 1, page_size: 50, has_more: false, next_page: null },
    }));
    await harness.flushMicrotasks();
    assert.strictEqual(documentCalls, 2);
    assert.deepStrictEqual(harness.delayedTimers(), []);
    assert.deepStrictEqual(harness.documentStatuses(), [
      { id: "doc-q", text: "Sẵn sàng", kind: "ready" },
    ]);
  }

  // 4. Polling errors use bounded backoff and recover on success.
  {
    const harness = await makeHarness();
    let documentCalls = 0;
    harness.setFetchHandler(async (url) => {
      if (url === "/api/auth/me") return response(200, { user_id: "user-a" });
      if (url === "/documents?page=1&page_size=50") {
        documentCalls += 1;
        if (documentCalls === 1) {
          return response(200, {
            documents: [docQueued],
            total: 1,
            pagination: { page: 1, page_size: 50, has_more: false, next_page: null },
          });
        }
        if (documentCalls <= 4) {
          throw new Error("transient network error");
        }
        return response(200, {
          documents: [docReady],
          total: 1,
          pagination: { page: 1, page_size: 50, has_more: false, next_page: null },
        });
      }
      throw new Error("unexpected fetch " + url);
    });

    await signIn(harness, sessionA);
    assert.deepStrictEqual(harness.delayedTimers(), [15000]);
    assert.strictEqual(await harness.runNextDelayedTimer(), 15000);
    assert.deepStrictEqual(harness.delayedTimers(), [30000]);
    assert.strictEqual(await harness.runNextDelayedTimer(), 30000);
    assert.deepStrictEqual(harness.delayedTimers(), [60000]);
    assert.strictEqual(await harness.runNextDelayedTimer(), 60000);
    assert.deepStrictEqual(harness.delayedTimers(), [60000]);
    assert.strictEqual(await harness.runNextDelayedTimer(), 60000);
    assert.deepStrictEqual(harness.delayedTimers(), []);
    assert.deepStrictEqual(harness.documentStatuses(), [
      { id: "doc-q", text: "Sẵn sàng", kind: "ready" },
    ]);
  }

  // 5. Auth changes cancel timers and invalidate in-flight polling results.
  {
    const harness = await makeHarness();
    harness.setFetchHandler(async (url) => {
      if (url === "/api/auth/me") return response(200, { user_id: "user-a" });
      if (url === "/documents?page=1&page_size=50") {
        return response(200, {
          documents: [docQueued],
          total: 1,
          pagination: { page: 1, page_size: 50, has_more: false, next_page: null },
        });
      }
      throw new Error("unexpected fetch " + url);
    });
    await signIn(harness, sessionA);
    assert.deepStrictEqual(harness.delayedTimers(), [15000]);
    harness.client.__setSession(null);
    harness.client.__emit("SIGNED_OUT", null);
    await harness.flush();
    assert.deepStrictEqual(harness.delayedTimers(), []);
    assert.strictEqual(harness.byId["app-shell"].hidden, true);
  }

  {
    const harness = await makeHarness();
    const stalePoll = deferred();
    let documentCalls = 0;
    harness.setFetchHandler(async (url) => {
      if (url === "/api/auth/me") return response(200, { user_id: "user-a" });
      if (url === "/documents?page=1&page_size=50") {
        documentCalls += 1;
        if (documentCalls === 1) {
          return response(200, {
            documents: [docQueued],
            total: 1,
            pagination: { page: 1, page_size: 50, has_more: false, next_page: null },
          });
        }
        return stalePoll.promise;
      }
      throw new Error("unexpected fetch " + url);
    });
    await signIn(harness, sessionA);
    assert.strictEqual(await harness.runNextDelayedTimer(), 15000);
    await harness.flushMicrotasks();
    assert.strictEqual(documentCalls, 2);

    harness.setFetchHandler(async (url) => {
      if (url === "/api/auth/me") return response(200, { user_id: "user-b" });
      if (url === "/documents?page=1&page_size=50") {
        return response(200, {
          documents: [docBReady],
          total: 1,
          pagination: { page: 1, page_size: 50, has_more: false, next_page: null },
        });
      }
      throw new Error("unexpected fetch " + url);
    });
    harness.client.__setSession(null);
    harness.client.__emit("SIGNED_OUT", null);
    await harness.flush();
    harness.client.__setSession(sessionB);
    harness.client.__emit("SIGNED_IN", sessionB);
    await harness.flush();
    assert.strictEqual(harness.byId["auth-user-email"].textContent, "b@example.com");
    assert.deepStrictEqual(harness.documentIds(), ["doc-b"]);

    stalePoll.resolve(response(200, {
      documents: [docReady],
      total: 1,
      pagination: { page: 1, page_size: 50, has_more: false, next_page: null },
    }));
    await harness.flushMicrotasks();
    assert.strictEqual(harness.byId["auth-user-email"].textContent, "b@example.com");
    assert.deepStrictEqual(harness.documentIds(), ["doc-b"]);
    assert.deepStrictEqual(harness.documentStatuses(), [
      { id: "doc-b", text: "Sẵn sàng", kind: "ready" },
    ]);
    assert.deepStrictEqual(harness.delayedTimers(), []);
  }

  // 6. Upload is accepted promptly, clears input, refreshes library and polls.
  {
    const harness = await makeHarness();
    let documentCalls = 0;
    harness.setFetchHandler(async (url) => {
      if (url === "/api/auth/me") return response(200, { user_id: "user-a" });
      if (url === "/documents?page=1&page_size=50") {
        documentCalls += 1;
        if (documentCalls === 1) {
          return response(200, {
            documents: [],
            total: 0,
            pagination: { page: 1, page_size: 50, has_more: false, next_page: null },
          });
        }
        return response(200, {
          documents: [{
            document_id: "doc-upload",
            document_name: "new.pdf",
            chunk_count: 0,
            status: "queued",
            searchable: false,
          }],
          total: 1,
          pagination: { page: 1, page_size: 50, has_more: false, next_page: null },
        });
      }
      if (url === "/upload-pdf") {
        return response(202, {
          document_id: "doc-upload",
          document_name: "new.pdf",
          status: "queued",
          message: "Đã nhận new.pdf; tài liệu đang được xử lý.",
        });
      }
      throw new Error("unexpected fetch " + url);
    });
    await signIn(harness, sessionA);
    const file = new File(["%PDF-1.7\n"], "new.pdf", { type: "application/pdf" });
    harness.byId["pdf-input"].files = [file];
    harness.byId["pdf-input"].dispatch("change", { preventDefault() {} });
    harness.byId["upload-button"].dispatch("click", { preventDefault() {} });
    await harness.flush();

    assert.ok(harness.byId["upload-status"].textContent.includes("Đã nhận new.pdf"));
    assert.strictEqual(harness.byId["pdf-input"].value, "");
    assert.strictEqual(harness.byId["selected-file"].textContent, "");
    assert.deepStrictEqual(harness.documentIds(), ["doc-upload"]);
    assert.deepStrictEqual(harness.documentStatuses(), [
      { id: "doc-upload", text: "Đang xếp hàng", kind: "queued" },
    ]);
    assert.strictEqual(harness.byId["question-input"].disabled, true);
    assert.deepStrictEqual(harness.delayedTimers(), [15000]);
  }

  // 7. A polling timer consumed during load-more is rescheduled after failure.
  {
    const harness = await makeHarness();
    const pendingLoadMore = deferred();
    let documentCalls = 0;
    let page2Calls = 0;
    let pollReady = false;
    harness.setFetchHandler(async (url) => {
      if (url === "/api/auth/me") return response(200, { user_id: "user-a" });
      if (url === "/documents?page=1&page_size=50") {
        documentCalls += 1;
        if (documentCalls === 1) {
          return response(200, {
            documents: [docQueued],
            total: 1,
            pagination: { page: 1, page_size: 50, has_more: true, next_page: 2 },
          });
        }
        return response(200, {
          documents: [pollReady ? docReady : docRunning],
          total: 1,
          pagination: { page: 1, page_size: 50, has_more: true, next_page: 2 },
        });
      }
      if (url === "/documents?page=2&page_size=50") {
        page2Calls += 1;
        return pendingLoadMore.promise;
      }
      throw new Error("unexpected fetch " + url);
    });

    await signIn(harness, sessionA);
    assert.deepStrictEqual(harness.delayedTimers(), [15000]);
    harness.byId["load-more-button"].dispatch("click", { preventDefault() {} });
    await harness.flushMicrotasks();
    assert.strictEqual(page2Calls, 1);
    assert.strictEqual(harness.byId["load-more-button"].disabled, true);

    assert.strictEqual(await harness.runNextDelayedTimer(), 15000);
    await harness.flushMicrotasks();
    assert.deepStrictEqual(harness.delayedTimers(), []);

    pendingLoadMore.reject(new Error("load more failed"));
    await harness.flush();
    assert.strictEqual(harness.byId["load-more-button"].disabled, false);
    assert.deepStrictEqual(harness.delayedTimers(), [15000]);

    pollReady = true;
    assert.strictEqual(await harness.runNextDelayedTimer(), 15000);
    assert.deepStrictEqual(harness.documentStatuses(), [
      { id: "doc-q", text: "Sẵn sàng", kind: "ready" },
    ]);
    assert.deepStrictEqual(harness.delayedTimers(), []);
  }
})().catch((error) => {
  console.error(error);
  process.exit(1);
});
"""
    env = os.environ.copy()
    env["APP_JS_PATH"] = str(STATIC_DIR / "app.js")
    result = subprocess.run(
        [node, "-"],
        input=script,
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=False,
        env=env,
    )
    assert result.returncode == 0, result.stderr or result.stdout


def test_wrangler_uses_cloudflare_static_and_disables_preview_urls():
    config = json.loads(
        (CLOUDFLARE_DIR / "wrangler.jsonc").read_text(encoding="utf-8")
    )

    assets = config["assets"]
    assert assets["directory"] == "./static"
    assert assets["binding"] == "ASSETS"
    assert assets["run_worker_first"] is True
    assert config["preview_urls"] is False
    ratelimits = config["ratelimits"]
    assert len(ratelimits) == 1
    assert ratelimits[0] == {
        "name": "RATE_LIMITER",
        "namespace_id": "1001",
        "simple": {"limit": 60, "period": 60},
    }
