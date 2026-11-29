"use strict";

const $ = (id) => document.getElementById(id);
let csrf = "";
let limit = 20000;
let checking = false;
let revision = 0;

function status(id, message, error = false) {
  $(id).textContent = message;
  $(id).classList.toggle("error", error);
}

async function api(path, body) {
  const options = { credentials: "same-origin", headers: {} };
  if (body !== undefined) {
    options.method = "POST";
    options.headers["Content-Type"] = "application/json";
    options.headers["X-CSRF-Token"] = csrf;
    options.body = JSON.stringify(body);
  }
  const endpoint = new URL(path.replace(/^\/+/, ""), window.location.href);
  const response = await fetch(endpoint, options);
  const data = await response.json().catch(() => ({}));
  if (!response.ok) {
    if (response.status === 401 && path !== "/api/login") showLogin();
    throw new Error(typeof data.detail === "string" ? data.detail : "Не удалось выполнить запрос. Попробуйте еще раз.");
  }
  return data;
}

function showLogin() {
  csrf = "";
  revision += 1;
  $("source").value = "";
  $("result").replaceChildren();
  $("editor-view").hidden = true;
  $("login-view").hidden = false;
}

function showEditor(session) {
  csrf = session.csrf;
  limit = session.max_text_length;
  $("source").maxLength = limit;
  $("login-view").hidden = true;
  $("editor-view").hidden = false;
  $("password").value = "";
  updateCounter();
  $("source").focus();
}

function updateCounter() {
  const length = Array.from($("source").value).length;
  $("counter").textContent = `${length.toLocaleString("en-US")} / ${limit.toLocaleString("en-US")}`;
}

function renderResult(data) {
  // Python offsets count Unicode characters, JS string indices count UTF-16 units.
  const chars = Array.from(data.text);
  const fragment = document.createDocumentFragment();
  let cursor = 0;
  for (const item of data.highlights) {
    if (!Number.isInteger(item.start) || !Number.isInteger(item.end) || item.start < cursor || item.end > chars.length || item.end <= item.start || !/^[a-z_]+$/.test(item.rule_id)) continue;
    fragment.append(document.createTextNode(chars.slice(cursor, item.start).join("")));
    const mark = document.createElement("mark");
    mark.className = `rule-${item.rule_id}`;
    mark.textContent = chars.slice(item.start, item.end).join("");
    fragment.append(mark);
    cursor = item.end;
  }
  fragment.append(document.createTextNode(chars.slice(cursor).join("")));
  $("result").replaceChildren(fragment);
}

$("login-form").addEventListener("submit", async (event) => {
  event.preventDefault();
  $("login-button").disabled = true;
  status("login-status", "Входим…");
  try {
    showEditor(await api("/api/login", { username: $("username").value, password: $("password").value }));
    status("login-status", "");
  } catch (error) { status("login-status", error.message, true); }
  finally { $("login-button").disabled = false; }
});

$("source").addEventListener("input", () => {
  revision += 1;
  $("result").replaceChildren();
  status("check-status", checking ? "Проверка выполняется. Текст изменен — потребуется проверить его заново." : "");
  updateCounter();
});

$("check").addEventListener("click", async () => {
  const text = $("source").value;
  if (!text.trim()) return status("check-status", "Введите текст для проверки.", true);
  if (Array.from(text).length > limit) return status("check-status", "Текст превышает допустимую длину.", true);
  if (checking) return;
  const currentRevision = revision;
  checking = true;
  $("check").disabled = true;
  $("check").textContent = "Проверяем…";
  $("result").replaceChildren();
  status("check-status", "Проверяем текст…");
  try {
    const data = await api("/api/check", { text });
    if (currentRevision !== revision) return;
    if (data.text !== text) throw new Error("Не удалось сохранить исходный текст. Повторите проверку.");
    renderResult(data);
    status("check-status", data.notice || "Проверка завершена.");
  } catch (error) {
    if (currentRevision === revision) status("check-status", error.message, true);
  } finally {
    checking = false;
    $("check").disabled = false;
    $("check").textContent = "Проверить";
    if (currentRevision !== revision && csrf) status("check-status", "Текст изменен. Нажмите «Проверить» для новой проверки.");
  }
});

$("logout").addEventListener("click", async () => {
  try { await api("/api/logout", {}); showLogin(); }
  catch (error) { status("check-status", error.message, true); }
});

// Ordinary selection/copy is disabled only in the result field.
for (const name of ["copy", "cut", "contextmenu", "selectstart", "dragstart"]) {
  $("result").addEventListener(name, (event) => event.preventDefault());
}

api("/api/session").then(showEditor).catch(() => showLogin());
