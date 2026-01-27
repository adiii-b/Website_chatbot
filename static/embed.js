(function () {
  if (window.MIT_BOT_LOADED) return;
  window.MIT_BOT_LOADED = true;

  const script = document.currentScript;
  const botId  = script.dataset.bot;
  const label  = script.dataset.label || "Chat with us";

  if (!botId) {
    console.error("MIT Bot Embed: data-bot missing");
    return;
  }

  const BASE_URL = new URL(script.src).origin;

  /* ---------------- BADGE ---------------- */
  const badge = document.createElement("div");
  badge.textContent = label;

  Object.assign(badge.style, {
    position: "fixed",
    bottom: "20px",
    right: "20px",
    padding: "14px 18px",
    background: "#0ea5e9",
    color: "#fff",
    borderRadius: "999px",
    fontWeight: "600",
    cursor: "pointer",
    zIndex: "999998",
    boxShadow: "0 10px 25px rgba(14,165,233,.4)",
    fontFamily: "system-ui, sans-serif"
  });

  document.body.appendChild(badge);

  /* ---------------- IFRAME ---------------- */
  const iframe = document.createElement("iframe");
  iframe.src = `${BASE_URL}/static/embed.html?bot_id=${encodeURIComponent(botId)}`;

  Object.assign(iframe.style, {
    position: "fixed",
    top: "0px",
    left: "0px",
    width: "100vw",        // 🔴 FORCE FULL WIDTH
    height: "100vh",       // 🔴 FORCE FULL HEIGHT
    border: "none",
    zIndex: "999999",
    display: "none"
  });

  document.body.appendChild(iframe);

  /* ---------------- EVENTS ---------------- */
  badge.addEventListener("click", () => {
    iframe.style.display = "block";
  });

  window.addEventListener("message", (e) => {
    if (e.data === "MIT_BOT_CLOSE") {
      iframe.style.display = "none";
    }
  });
})();
