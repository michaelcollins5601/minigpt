const messageTemplate = document.querySelector("#message");
const editorTemplate = document.querySelector("#editor");

async function copy(button, content, showError) {
  try {
    await navigator.clipboard.writeText(content);
    const icon = button.querySelector("use");
    icon.setAttribute("href", "#check");
    button.setAttribute("aria-label", "Copied");
    setTimeout(() => {
      icon.setAttribute("href", "#copy-icon");
      button.setAttribute("aria-label", "Copy message");
    }, 1600);
  } catch {
    showError("Could not copy. Select the text and copy it manually.");
  }
}

function edit(turn, chat, item, fork, submit) {
  const form = editorTemplate.content.firstElementChild.cloneNode(true);
  const field = form.querySelector("textarea");
  const body = turn.querySelector(".message-body");
  const original = Array.from(body.children);
  const cancel = () => {
    chat.edits.delete(item.id);
    turn.classList.remove("editing");
    body.replaceChildren(...original);
    turn.querySelector(".edit-message").focus();
  };
  form.querySelector("small").hidden = !fork;
  form.querySelector(".cancel").onclick = cancel;
  form.onsubmit = event => {
    event.preventDefault();
    const content = field.value.trim();
    if (content) submit(content, item);
  };
  chat.edits ??= new Map();
  field.value = chat.edits.get(item.id) ?? item.content;
  field.oninput = () => {
    if (item.content === field.value) chat.edits.delete(item.id);
    else chat.edits.set(item.id, field.value);
    field.style.height = "auto";
    field.style.height = field.scrollHeight + "px";
    form.querySelector(".save").disabled = !field.value.trim();
  };
  field.onkeydown = event => {
    if (event.isComposing) return;
    if (event.key === "Escape") {
      event.stopPropagation();
      cancel();
    } else if (event.key === "Enter" && !event.shiftKey) {
      event.preventDefault();
      form.requestSubmit();
    }
  };
  turn.classList.add("editing");
  body.replaceChildren(form);
  field.oninput();
  field.focus();
  field.setSelectionRange(field.value.length, field.value.length);
}

export function isEarlierTurn(messages, promptIndex) {
  return messages.slice(promptIndex + 1).some(item => item.role === "user");
}

function messageElement(item, index, chat, submit, showError) {
  const { role, content, status } = item;
  const turn = messageTemplate.content.firstElementChild.cloneNode(true);
  turn.classList.add(role);
  const text = turn.querySelector(".copy");
  text.textContent = content;
  if (status === "stopped") {
    const note = document.createElement("div");
    note.className = "stopped";
    note.textContent = "Stopped";
    text.append(note);
  } else if (!content && chat.streaming) {
    const dots = document.createElement("span");
    dots.className = "thinking";
    dots.setAttribute("aria-label", "Thinking");
    dots.setAttribute("role", "status");
    dots.append(...Array.from({ length: 3 }, () => document.createElement("i")));
    text.append(dots);
  }
  const copyButton = turn.querySelector(".copy-message");
  copyButton.onclick = () => copy(copyButton, content, showError);
  copyButton.hidden = !content;
  const editButton = turn.querySelector(".edit-message");
  const retryButton = turn.querySelector(".regenerate");
  const busy = chat.loading || chat.streaming || !item.id || !chat.messages.at(-1).id;
  if (role === "user") {
    turn.querySelector("img").remove();
    turn.setAttribute("aria-label", "You");
    retryButton.remove();
    editButton.disabled = busy;
    editButton.onclick = () => {
      document.querySelector(".message-editor .cancel")?.click();
      edit(turn, chat, item, isEarlierTurn(chat.messages, index), submit);
    };
  } else {
    editButton.remove();
    const prompt = chat.messages[index - 1];
    retryButton.disabled = busy || prompt?.role !== "user";
    if (index < chat.messages.length - 1) {
      retryButton.title = "Regenerate in a new chat";
      retryButton.setAttribute("aria-description", "Starts a new chat and preserves the existing replies.");
    }
    retryButton.onclick = () => submit(prompt.content, item);
  }
  return turn;
}

export function renderMessages(log, chat, submit, showError) {
  const turns = (chat.messages || []).map((item, index) =>
    messageElement(item, index, chat, submit, showError));
  log.replaceChildren(...turns);
}

export function downloadChat({ title, messages }) {
  const lines = messages.map(item => {
    const name = item.role === "user" ? "You" : "MiniGPT";
    return name + "\n" + item.content + (item.status === "stopped" ? "\n[Stopped]" : "");
  });
  const file = new Blob([[title, ...lines].join("\n\n") + "\n"], { type: "text/plain;charset=utf-8" });
  const link = document.createElement("a");
  link.href = URL.createObjectURL(file);
  link.download = (title.replace(/[\\/:*?"<>|]/g, "-").trim() || "MiniGPT") + ".txt";
  link.click();
  setTimeout(() => URL.revokeObjectURL(link.href), 1000);
}
