import * as api from "./api.js";
import { downloadChat, isEarlierTurn, renderMessages } from "./messages.js";

const $ = selector => document.querySelector(selector);
const sidebar = $("#sidebar");
const log = $("#log");
const input = $("#composer textarea");
const search = $("#search");
const jump = $("#jump");
const reducedMotion = matchMedia("(prefers-reduced-motion: reduce)");
const send = $("#send");
const options = $("#options");
const popup = $("#popup");
const narrow = matchMedia("(max-width: 690px)");
const selectionKey = "minigpt.conversation";
const blank = () => ({ id: null, title: "", messages: [], draft: "" });

let chats = [];
let current = blank();
let developer = false;
let menuTarget = null;

function message(error) {
  return error instanceof TypeError ? "Cannot reach MiniGPT. Check the local server and try again." : error.message;
}

function showError(text = "") {
  $("#error").textContent = text;
  $("#error").hidden = !text;
}

function toggleSidebar(open) {
  if (!open && menuTarget?.point) closeMenu();
  sidebar.hidden = !open;
  $("#expand").setAttribute("aria-expanded", open);
  $("#veil").hidden = !open || !narrow.matches;
  $("main").inert = open && narrow.matches;
}

function closeSidebar() {
  toggleSidebar(false);
  $("#expand").focus();
}

function dateGroup(iso) {
  const day = new Date(iso).toDateString();
  const now = new Date();
  if (day === now.toDateString()) return "Today";
  now.setDate(now.getDate() - 1);
  return day === now.toDateString() ? "Yesterday" : "Earlier";
}

let results = null;
let searchRevision = 0;
let searchTimer;

function filterChats() {
  const query = search.value.trim();
  const revision = ++searchRevision;
  clearTimeout(searchTimer);
  if (!query) {
    results = null;
    renderSidebar();
    return;
  }
  searchTimer = setTimeout(async () => {
    try {
      const matches = await api.list(query);
      if (revision !== searchRevision) return;
      results = new Set(matches.map(chat => chat.id));
      renderSidebar();
    } catch (error) {
      if (revision === searchRevision) showError(message(error));
    }
  }, 150);
}
search.oninput = filterChats;

function renderSidebar() {
  const nav = $("nav");
  nav.replaceChildren();
  let group;
  const ordered = [...chats].sort((a, b) =>
    Number(b.pinned) - Number(a.pinned) || b.updated_at.localeCompare(a.updated_at));
  for (const chat of ordered) {
    if (results && !results.has(chat.id)) continue;
    const day = chat.pinned ? "Pinned" : dateGroup(chat.updated_at);
    if (day !== group) {
      group = day;
      const label = document.createElement("small");
      label.textContent = group;
      nav.append(label);
    }
    const row = $("#chat-row").content.firstElementChild.cloneNode(true);
    row.classList.toggle("active", current === chat);
    row.classList.toggle("pinned", !!chat.pinned);
    const button = row.querySelector(".chat-title");
    button.querySelector("span").textContent = chat.title;
    button.title = chat.title;
    const more = row.querySelector(".row-options");
    more.setAttribute("aria-label", "Options for " + chat.title);
    more.onclick = () => {
      if (menuTarget?.trigger === more) return closeMenu();
      const rect = more.getBoundingClientRect();
      openMenu(chat, more, { x: rect.left, y: rect.bottom });
    };
    button.setAttribute("aria-current", chat === current);
    button.onclick = () => select(chat);
    button.oncontextmenu = event => {
      event.preventDefault();
      const rect = button.getBoundingClientRect();
      const keyboard = !event.clientX && !event.clientY;
      openMenu(chat, button, {
        x: keyboard ? rect.left : event.clientX,
        y: keyboard ? rect.bottom : event.clientY,
      });
    };
    nav.append(row);
  }
  if (results && !nav.childElementCount) {
    const empty = document.createElement("p");
    empty.className = "no-results";
    empty.textContent = "No matching chats";
    nav.append(empty);
  }
}

function renderControls() {
  $("#subject").textContent = current.title;
  document.title = current.title ? current.title + " – MiniGPT" : "MiniGPT";
  options.hidden = !current.id || !!current.loading;
  $("#delete").disabled = $("#export").disabled = !!menuTarget?.chat.streaming;
  send.setAttribute("aria-label", current.streaming ? "Stop generating" : "Send message");
  send.querySelector("use").setAttribute("href", current.streaming ? "#stop" : "#arrow");
  updateSend();
  input.disabled = !current.messages || !!current.loading;
  $("#metrics").hidden = !developer;
  $("#metrics span").textContent = current.metrics || "Scripted replies";
}

function updateSend() {
  send.disabled = !current.messages || !!current.loading || !!current.stopping ||
    (!current.streaming && !input.value.trim());
}

function nearBottom() {
  return log.scrollHeight - log.scrollTop - log.clientHeight < 48;
}

function updateJump() {
  jump.hidden = nearBottom();
}

jump.onclick = () => log.scrollTo({ top: log.scrollHeight, behavior: reducedMotion.matches ? "instant" : "smooth" });
log.addEventListener("scroll", updateJump);
new ResizeObserver(updateJump).observe(log);
for (const element of [log, $("nav")]) {
  let timeout;
  element.addEventListener("scroll", () => {
    element.classList.add("scrolling");
    clearTimeout(timeout);
    timeout = setTimeout(() => element.classList.remove("scrolling"), 650);
  });
}

function renderChat({ preserveScroll = false } = {}) {
  const previousTop = log.scrollTop;
  renderControls();
  renderSidebar();
  document.body.classList.toggle("welcome", !current.messages?.length && !current.loading);
  const chat = current;
  renderMessages(log, chat, (content, item) => {
    if (chat === current && !chat.streaming && !chat.loading) submit(chat, content, item);
  }, showError);
  showError(current.error);
  log.scrollTop = preserveScroll ? previousTop : log.scrollHeight;
  updateJump();
}

function fitInput() {
  input.style.height = "24px";
  input.style.height = input.scrollHeight + "px";
}

function remember() {
  if (current.id) sessionStorage.setItem(selectionKey, current.id);
  else sessionStorage.removeItem(selectionKey);
}

async function select(chat) {
  closeMenu();
  if (narrow.matches) toggleSidebar(false);
  current = chat;
  remember();
  input.value = chat.draft || "";
  fitInput();
  // Never replace an in-flight reply with the database's partial transcript.
  if (chat.id && !chat.streaming && !chat.loading) {
    chat.loading = true;
    renderChat();
    try {
      Object.assign(chat, await api.load(chat.id));
      chat.error = "";
    } catch (error) {
      chat.error = message(error);
    } finally {
      chat.loading = false;
    }
  }
  if (chat === current) renderChat();
}

function newChat() {
  search.value = "";
  filterChats();
  select(blank());
  input.focus();
}

function closeMenu() {
  menuTarget?.trigger.setAttribute("aria-expanded", false);
  popup.hidden = true;
  menuTarget = null;
  options.setAttribute("aria-expanded", false);
}

function openMenu(chat, trigger, point = null) {
  closeMenu();
  menuTarget = { chat, trigger, point };
  trigger.setAttribute("aria-expanded", true);
  $("#pin span").textContent = chat.pinned ? "Unpin chat" : "Pin chat";
  $("#pin use").setAttribute("href", chat.pinned ? "#unpin-icon" : "#pin-icon");
  // Keep the menu outside the inert main panel when the mobile drawer is open.
  (point ? sidebar : $("main")).append(popup);
  popup.style.removeProperty("left");
  popup.style.removeProperty("top");
  $("#delete").disabled = $("#export").disabled = !!chat.streaming;
  $("#confirmation span").textContent = chat.title;
  options.setAttribute("aria-expanded", trigger === options);
  menuPage("choices");
}

function menuPage(page) {
  popup.hidden = false;
  for (const item of popup.children) item.hidden = item.id !== page;
  positionMenu();
  const focusTarget = page === "confirmation" ? ".cancel" : "button,input";
  $("#" + page).querySelector(focusTarget).focus();
}

function positionMenu() {
  const point = menuTarget?.point;
  if (!point) return;
  popup.style.left = Math.max(8, Math.min(point.x, innerWidth - popup.offsetWidth - 8)) + "px";
  popup.style.top = Math.max(8, Math.min(point.y, innerHeight - popup.offsetHeight - 8)) + "px";
}

function promote(chat, summary) {
  Object.assign(chat, summary);
  chats = [chat, ...chats.filter(item => item !== chat)];
  renderSidebar();
  $("nav").scrollTop = 0;
}

async function edit(operation) {
  closeMenu();
  try {
    await operation();
    if (search.value) filterChats();
    renderSidebar();
    renderControls();
    showError();
  } catch (error) {
    showError(message(error));
  }
}

options.onclick = () => menuTarget?.trigger === options ? closeMenu() : openMenu(current, options);
$("#pin").onclick = () => {
  const { chat } = menuTarget;
  edit(async () => Object.assign(chat, await api.update(chat.id, { pinned: !chat.pinned })));
};
$("#export").onclick = async () => {
  const { chat } = menuTarget;
  closeMenu();
  try {
    downloadChat(await api.load(chat.id));
  } catch (error) {
    showError(message(error));
  }
};
$("#rename").onclick = () => {
  menuPage("rename-form");
  const field = $("#rename-form input");
  field.value = menuTarget.chat.title;
  field.select();
};
$("#rename-form").onsubmit = event => {
  event.preventDefault();
  const title = $("#rename-form input").value.trim();
  if (!title) {
    $("#rename-form input").value = "";
    $("#rename-form input").reportValidity();
    return;
  }
  const { chat } = menuTarget;
  edit(async () => Object.assign(chat, await api.update(chat.id, { title })));
};
$("#delete").onclick = () => menuPage("confirmation");
$("#confirm").onclick = () => {
  const { chat } = menuTarget;
  edit(async () => {
    await api.remove(chat.id);
    chats = chats.filter(item => item !== chat);
    if (current === chat) newChat();
  });
};
for (const button of popup.querySelectorAll(".cancel")) button.onclick = closeMenu;
$("nav").addEventListener("scroll", () => {
  if (menuTarget?.point) closeMenu();
});
window.addEventListener("resize", positionMenu);
document.addEventListener("pointerdown", event => {
  if (!popup.contains(event.target) && !menuTarget?.trigger.contains(event.target)) closeMenu();
});
document.addEventListener("keydown", event => {
  if (event.key !== "Escape") return;
  if (event.target === search && search.value) return;
  if (!popup.hidden) {
    const { trigger } = menuTarget;
    closeMenu();
    trigger.focus();
  } else if (narrow.matches && !sidebar.hidden) {
    closeSidebar();
  }
});

async function stop(chat) {
  chat.stopping = true;
  renderControls();
  // A new conversation receives its identifier in the first stream event.
  if (!chat.id || !chat.started) return;
  try {
    await api.stop(chat.id);
  } catch (error) {
    chat.stopping = false;
    if (current === chat) {
      showError(message(error));
      renderControls();
    }
  }
}

function animateComposer(before) {
  if (!before || reducedMotion.matches) return;
  const composer = $("#composer");
  const after = composer.getBoundingClientRect();
  const translate = "translateY(" + (before.top - after.top) + "px)";
  composer.animate([{ transform: translate }, { transform: "none" }], {
    duration: 340,
    easing: "cubic-bezier(.16,1,.3,1)",
  });
}

async function submit(chat, content, replacing) {
  const start = performance.now();
  let first;
  const answer = { role: "assistant", content: "" };
  const before = document.body.classList.contains("welcome") && $("#composer").getBoundingClientRect();
  const original = chat.messages;
  const replacement = replacing && { replace_id: replacing.id, last_id: original.at(-1).id };
  const startIndex = replacing
    ? original.indexOf(replacing) - Number(replacing.role === "assistant")
    : original.length;
  if (startIndex < 0 || (replacing && !replacement.last_id)) return;
  const source = chat;
  // Earlier edits are separate conversations. Keep the source and its draft intact.
  if (replacing && isEarlierTurn(original, startIndex)) {
    chat = blank();
    current = chat;
    input.value = "";
  } else if (!replacing) {
    chat.draft = input.value = "";
  }
  chat.messages = [...original.slice(0, startIndex), { role: "user", content }, answer];
  chat.streaming = true;
  chat.started = false;
  chat.error = "";
  chat.metrics = "";
  fitInput();
  renderChat();
  animateComposer(before);
  try {
    for await (const event of api.reply(source.id, content, replacement)) {
      if (event.type === "start") {
        chat.started = true;
        promote(chat, event.conversation);
        if (current === chat) {
          remember();
          renderControls();
        }
        if (chat.stopping) stop(chat);
      } else if (event.type === "delta") {
        const now = performance.now();
        first ??= now;
        answer.content += event.text;
        const words = answer.content.trim().split(/\s+/).length;
        const speed = (1000 * words / (now - start)).toFixed(1);
        chat.metrics = words + " words · " + speed + " words/s · first text " + Math.round(first - start) + " ms";
        if (current === chat) {
          const follow = nearBottom();
          log.lastElementChild.querySelector(".copy").textContent = answer.content;
          if (follow) log.scrollTop = log.scrollHeight;
          updateJump();
          renderControls();
        }
      } else if (event.type === "done") {
        answer.status = event.status;
      } else if (event.type === "error") {
        throw new Error(event.detail);
      }
    }
    if (!answer.status) throw new Error("The reply was interrupted. Try again.");
    if (replacing && answer.status === "complete") source.edits?.delete(replacing.id);
    // The server assigns IDs and keeps the previous turn on a stopped replacement.
    Object.assign(chat, await api.load(chat.id));
    if (search.value) filterChats();
  } catch (error) {
    chat.error = message(error);
    if (chat.started) {
      if (replacing && source === chat && answer.status !== "complete") {
        chat.messages = original;
      } else if (!answer.status) {
        answer.status = "stopped";
      }
    } else if (source !== chat) {
      if (current === chat) {
        current = source;
        source.error = chat.error;
        input.value = source.draft || "";
        fitInput();
        renderChat();
      }
    } else {
      chat.messages = original;
      if (!replacing) chat.draft ||= content;
      if (current === chat) {
        input.value = chat.draft || "";
        fitInput();
      }
    }
  } finally {
    chat.streaming = chat.stopping = false;
    if (menuTarget?.chat === chat) $("#delete").disabled = $("#export").disabled = false;
    if (chat === current) renderChat({ preserveScroll: !nearBottom() });
  }
}

$("#composer").onclick = event => {
  if (event.target === event.currentTarget) input.focus();
};

$("#composer").onsubmit = event => {
  event.preventDefault();
  if (current.streaming) return stop(current);
  const content = input.value.trim();
  if (!content || !current.messages) return input.focus();
  submit(current, content);
  input.focus();
};
input.oninput = () => {
  current.draft = input.value;
  updateSend();
  fitInput();
};
input.onkeydown = event => {
  if (event.key === "Enter" && !event.shiftKey && !event.isComposing) {
    event.preventDefault();
    if (!current.streaming) $("#composer").requestSubmit();
  }
};

for (const button of document.querySelectorAll(".new-chat")) button.onclick = newChat;
for (const button of document.querySelectorAll(".dev")) {
  button.onclick = () => {
    developer = !developer;
    document.querySelectorAll(".dev").forEach(el => el.setAttribute("aria-pressed", developer));
    if (narrow.matches) closeSidebar();
    renderControls();
  };
}
$("#expand").onclick = () => {
  toggleSidebar(true);
  $("#collapse").focus();
};
$("#collapse").onclick = $("#veil").onclick = closeSidebar;
narrow.onchange = () => toggleSidebar(!narrow.matches);
toggleSidebar(!narrow.matches);

current.loading = true;
renderControls();
try {
  chats = await api.list();
  const selected = Number(sessionStorage.getItem(selectionKey));
  if (current.loading) await select(chats.find(chat => chat.id === selected) || blank());
  else renderSidebar();
} catch (error) {
  current.loading = false;
  renderControls();
  showError(message(error));
}
