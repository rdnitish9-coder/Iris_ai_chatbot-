const threadId = "1"; // ya har New chat par naya threadId generate kar sakte ho

async function streamReply(text, bubble, tid = threadId) {
  const res = await fetch("/chat", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ message: text, thread_id: tid }),
  });

  if (!res.ok || !res.body) {
    throw new Error(`HTTP ${res.status}`);
  }

  bubble.textContent = "";
  bubble.classList.add("caret");

  const decoder = new TextDecoder("utf-8");
  for await (const chunk of res.body) {
    const piece = decoder.decode(chunk, { stream: true });
    if (piece) {
      bubble.textContent += piece;
      scrollDown();
    }
  }
  bubble.classList.remove("caret");
}

async function submit(text) {
  text = text.trim();
  if (!text || busy) return;
  busy = true;
  input.value = "";
  grow();
  sync();

  addMsg("user", text);
  const bubble = addMsg("bot");
  bubble.innerHTML = '<div class="typing"><i></i><i></i><i></i></div>';

  try {
    await streamReply(text, bubble, threadId);
  } catch (e) {
    bubble.classList.remove("caret");
    bubble.textContent = "Something went wrong while reaching the server. Check your connection and try again.";
  }

  busy = false;
  sync();
  input.focus();
}
function requestUserLocation(showStatus = false) {
  if (!("geolocation" in navigator)) {
    if (showStatus) alert("Geolocation is not supported in this browser.");
    return;
  }
  navigator.geolocation.getCurrentPosition(
    pos => {
      userLocation = {
        lat: Number(pos.coords.latitude.toFixed(6)),
        lon: Number(pos.coords.longitude.toFixed(6)),
        accuracy: Math.round(pos.coords.accuracy)
      };
      if (showStatus) {
        console.log("Updated location:", userLocation);
      }
    },
    err => {
      console.warn("Location error:", err.message);
      if (showStatus) {
        input.placeholder = "Location permission denied — check browser settings";
      }
    },
    { enableHighAccuracy: true, timeout: 10000, maximumAge: 30000 }
  );
}
const chatBox = document.getElementById("chat-box");
const inputBox = document.getElementById("message-input");
const sendBtn = document.getElementById("send-btn");

sendBtn.addEventListener("click", async () => {
  const message = inputBox.value.trim();
  if (!message) return;

  inputBox.value = "";
  const botMsg = document.createElement("div");
  chatBox.appendChild(botMsg);

  const res = await fetch("/chat", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ message, thread_id: "thread-1" })
  });

  const reader = res.body.getReader();
  const decoder = new TextDecoder();

  while (true) {
    const { value, done } = await reader.read();
    if (done) break;
    botMsg.textContent += decoder.decode(value, { stream: true });
  }
});