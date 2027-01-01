async function request(path, method = "GET", data) {
  const options = { method };
  if (data) {
    options.headers = { "Content-Type": "application/json" };
    options.body = JSON.stringify(data);
  }
  const response = await fetch("/api/" + path, options);
  if (!response.ok) {
    const error = await response.json().catch(() => ({}));
    throw new Error(typeof error.detail === "string" ? error.detail : "Please try again.");
  }
  return response;
}

export const list = async (query = "") =>
  (await request("conversations" + (query ? "?q=" + encodeURIComponent(query) : ""))).json();
export const load = async id => (await request("conversations/" + id)).json();
export const update = async (id, changes) =>
  (await request("conversations/" + id, "PATCH", changes)).json();
export const remove = id => request("conversations/" + id, "DELETE");
export const stop = id => request("conversations/" + id + "/stop", "POST");

export async function* reply(conversation_id, content, replacement) {
  const response = await request("chat", "POST", { conversation_id, content, ...replacement });
  const reader = response.body.pipeThrough(new TextDecoderStream()).getReader();
  let buffer = "";
  try {
    // A network chunk can contain several events or only a piece of one.
    while (true) {
      const { done, value } = await reader.read();
      if (done) break;
      const lines = (buffer + value).split("\n");
      buffer = lines.pop();
      for (const line of lines) {
        if (line.trim()) yield JSON.parse(line);
      }
    }
    if (buffer.trim()) yield JSON.parse(buffer);
  } finally {
    reader.releaseLock();
  }
}
