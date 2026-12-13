(() => {
  const SESSION_ID = `web-${Math.random().toString(36).slice(2, 10)}`;
  const THEME_STORAGE_KEY = "novacart_theme";

  let activeStoreTab = "orders";
  const transcriptLog = [];

  const chatMessages = document.getElementById("chatMessages");
  const chatForm = document.getElementById("chatForm");
  const messageInput = document.getElementById("messageInput");
  const sendBtn = document.getElementById("sendBtn");
  const clearChatBtn = document.getElementById("clearChatBtn");
  const resetStoreBtn = document.getElementById("resetStoreBtn");
  const refreshStoreBtn = document.getElementById("refreshStoreBtn");
  const typingIndicator = document.getElementById("typingIndicator");

  const themeToggleBtn = document.getElementById("themeToggleBtn");
  const themeIcon = document.getElementById("themeIcon");
  const exportTxtBtn = document.getElementById("exportTxtBtn");
  const exportJsonBtn = document.getElementById("exportJsonBtn");
  const analyticsBtn = document.getElementById("analyticsBtn");
  const analyticsModalBody = document.getElementById("analyticsModalBody");

  const healthDot = document.getElementById("healthDot");
  const healthText = document.getElementById("healthText");
  const intentValue = document.getElementById("intentValue");
  const intentConfidence = document.getElementById("intentConfidence");
  const intentBar = document.getElementById("intentBar");
  const sentimentBadge = document.getElementById("sentimentBadge");
  const sentimentConfidence = document.getElementById("sentimentConfidence");
  const sentimentBreakdown = document.getElementById("sentimentBreakdown");
  const entitiesContainer = document.getElementById("entitiesContainer");
  const escalationBadge = document.getElementById("escalationBadge");
  const storePanel = document.getElementById("storePanel");
  const ticketCountBadge = document.getElementById("ticketCountBadge");
  const metricsSummary = document.getElementById("metricsSummary");

  function escapeHtml(raw) {
    return String(raw)
      .replaceAll("&", "&amp;")
      .replaceAll("<", "&lt;")
      .replaceAll(">", "&gt;")
      .replaceAll('"', "&quot;")
      .replaceAll("'", "&#39;");
  }

  function formatMarkdownLite(text) {
    const escaped = escapeHtml(text);
    const lines = escaped.split("\n");
    const htmlParts = [];
    let inList = false;

    for (const line of lines) {
      const formattedLine = line
        .replace(/\*\*(.+?)\*\*/g, "<strong>$1</strong>")
        .replace(/`([^`]+)`/g, "<code>$1</code>");

      if (formattedLine.trim().startsWith("- ")) {
        if (!inList) {
          htmlParts.push("<ul>");
          inList = true;
        }
        htmlParts.push(`<li>${formattedLine.trim().slice(2)}</li>`);
      } else {
        if (inList) {
          htmlParts.push("</ul>");
          inList = false;
        }
        if (formattedLine.trim() === "") {
          htmlParts.push("<br>");
        } else {
          htmlParts.push(`<p class="mb-1">${formattedLine}</p>`);
        }
      }
    }
    if (inList) {
      htmlParts.push("</ul>");
    }
    return htmlParts.join("");
  }

  function formatTimestamp(isoString) {
    const date = isoString ? new Date(isoString) : new Date();
    return date.toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" });
  }

  function sentimentClass(sentiment) {
    const normalized = (sentiment || "Neutral").toLowerCase();
    if (normalized === "positive") return "sentiment-positive";
    if (normalized === "negative") return "sentiment-negative";
    return "sentiment-neutral";
  }

  function scrollToBottom() {
    chatMessages.scrollTop = chatMessages.scrollHeight;
  }

  function applyTheme(theme) {
    document.documentElement.setAttribute("data-theme", theme);
    localStorage.setItem(THEME_STORAGE_KEY, theme);
    themeIcon.className = theme === "dark" ? "bi bi-sun-fill" : "bi bi-moon-stars";
  }

  async function submitFeedback(messageId, rating, upBtn, downBtn) {
    try {
      const res = await fetch("/api/feedback", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ message_id: messageId, rating }),
      });
      if (!res.ok) return;
      upBtn.classList.toggle("active-up", rating === "up");
      downBtn.classList.toggle("active-down", rating === "down");
    } catch {
      // Ignore transient feedback errors
    }
  }

  function appendMessage({ role, text, timestamp, nlpMeta = null, suggestedActions = [] }) {
    const resolvedTimestamp = timestamp || new Date().toISOString();
    transcriptLog.push({
      role,
      text,
      timestamp: resolvedTimestamp,
      nlp: nlpMeta
        ? {
            message_id: nlpMeta.message_id,
            intent: nlpMeta.intent,
            intent_confidence: nlpMeta.intent_confidence,
            sentiment: nlpMeta.sentiment,
            sentiment_confidence: nlpMeta.sentiment_confidence,
            escalation_recommended: nlpMeta.escalation_recommended,
            out_of_scope: nlpMeta.out_of_scope,
            support_ticket: nlpMeta.support_ticket,
            entities: nlpMeta.entities,
          }
        : null,
    });

    const row = document.createElement("div");
    row.className = `message-row ${role}`;

    const avatar = document.createElement("div");
    avatar.className = "msg-avatar";
    avatar.innerHTML = role === "bot" ? '<i class="bi bi-robot"></i>' : '<i class="bi bi-person-fill"></i>';

    const wrap = document.createElement("div");
    wrap.className = "msg-content-wrap";

    const bubble = document.createElement("div");
    bubble.className = "msg-bubble";
    bubble.innerHTML = role === "bot" ? formatMarkdownLite(text) : `<p class="mb-0">${escapeHtml(text)}</p>`;

    const meta = document.createElement("div");
    meta.className = "msg-meta";
    const timeSpan = document.createElement("span");
    timeSpan.textContent = formatTimestamp(resolvedTimestamp);
    meta.appendChild(timeSpan);

    if (nlpMeta) {
      const intentPill = document.createElement("span");
      intentPill.className = "meta-pill meta-intent";
      intentPill.textContent = `${nlpMeta.intent} (${Math.round(nlpMeta.intent_confidence * 100)}%)`;
      meta.appendChild(intentPill);

      const sentPill = document.createElement("span");
      sentPill.className = `meta-pill meta-sentiment ${sentimentClass(nlpMeta.sentiment)}`;
      sentPill.textContent = `${nlpMeta.sentiment} (${Math.round(nlpMeta.sentiment_confidence * 100)}%)`;
      meta.appendChild(sentPill);

      if (nlpMeta.support_ticket && nlpMeta.support_ticket.ticket_id) {
        const ticketPill = document.createElement("span");
        ticketPill.className = "meta-pill meta-ticket";
        ticketPill.textContent = `Ticket ${nlpMeta.support_ticket.ticket_id}`;
        meta.appendChild(ticketPill);
      }

      if (nlpMeta.message_id) {
        const fbGroup = document.createElement("span");
        fbGroup.className = "feedback-group";

        const upBtn = document.createElement("button");
        upBtn.type = "button";
        upBtn.className = "feedback-btn";
        upBtn.title = "Helpful response";
        upBtn.innerHTML = '<i class="bi bi-hand-thumbs-up"></i>';

        const downBtn = document.createElement("button");
        downBtn.type = "button";
        downBtn.className = "feedback-btn";
        downBtn.title = "Needs review";
        downBtn.innerHTML = '<i class="bi bi-hand-thumbs-down"></i>';

        upBtn.addEventListener("click", () => submitFeedback(nlpMeta.message_id, "up", upBtn, downBtn));
        downBtn.addEventListener("click", () => submitFeedback(nlpMeta.message_id, "down", upBtn, downBtn));

        fbGroup.appendChild(upBtn);
        fbGroup.appendChild(downBtn);
        meta.appendChild(fbGroup);
      }
    }

    wrap.appendChild(bubble);
    wrap.appendChild(meta);

    if (role === "bot" && suggestedActions.length > 0) {
      const actionsRow = document.createElement("div");
      actionsRow.className = "suggested-actions";
      suggestedActions.forEach((action) => {
        const chip = document.createElement("button");
        chip.type = "button";
        chip.className = "action-chip";
        chip.textContent = action;
        chip.addEventListener("click", () => sendMessage(action));
        actionsRow.appendChild(chip);
      });
      wrap.appendChild(actionsRow);
    }

    row.appendChild(avatar);
    row.appendChild(wrap);
    chatMessages.appendChild(row);
    scrollToBottom();
  }

  function updateInspector(data) {
    intentValue.textContent = data.intent;
    const intentPct = Math.round(data.intent_confidence * 100);
    intentConfidence.textContent = `${intentPct}% confidence`;
    intentBar.style.width = `${intentPct}%`;

    const sentPct = Math.round(data.sentiment_confidence * 100);
    sentimentBadge.textContent = data.sentiment;
    sentimentBadge.className = `badge sentiment-badge ${sentimentClass(data.sentiment)}`;
    sentimentConfidence.textContent = `${sentPct}% confidence`;

    const scores = data.sentiment_scores || {};
    sentimentBreakdown.innerHTML = ["Positive", "Neutral", "Negative"]
      .map((label) => {
        const val = Math.round((scores[label] || 0) * 100);
        return `<span class="me-2 text-muted">${label}: <strong>${val}%</strong></span>`;
      })
      .join("");

    escalationBadge.textContent = data.escalation_recommended ? "Escalation Flag" : "Normal";
    escalationBadge.className = data.escalation_recommended
      ? "badge rounded-pill text-bg-danger"
      : "badge rounded-pill text-bg-light border";

    const entities = data.entities || {};
    const chips = [];
    if (entities.order_id) chips.push(`Order: ${entities.order_id}`);
    if (entities.sku) chips.push(`SKU: ${entities.sku}`);
    if (entities.email) chips.push(`Email: ${entities.email}`);
    if (data.support_ticket && data.support_ticket.ticket_id) {
      chips.push(`Ticket: ${data.support_ticket.ticket_id}`);
    }

    if (chips.length === 0) {
      entitiesContainer.innerHTML = '<span class="badge text-bg-light border text-muted">None detected</span>';
    } else {
      entitiesContainer.innerHTML = chips
        .map((c) => `<span class="badge text-bg-primary">${escapeHtml(c)}</span>`)
        .join("");
    }
  }

  function showWelcomeMessage() {
    transcriptLog.length = 0;
    chatMessages.innerHTML = "";
    appendMessage({
      role: "bot",
      text:
        "Hello! I'm **NovaCart AI**, your NLP-powered customer support assistant.\n\n" +
        "I use **DistilBERT** models for real-time **Intent Classification** and **Sentiment Analysis**. " +
        "Ask me about **order tracking**, **cancellations**, **refunds**, **product specs**, **payment issues**, " +
        "**delivery problems**, or **account support**.",
      suggestedActions: [
        "Where is my order ORD-1001?",
        "Cancel order ORD-1002",
        "Tell me about Nova ANC Headphones",
      ],
    });
  }

  async function sendMessage(rawText) {
    const text = (rawText ?? messageInput.value).trim();
    if (!text) return;

    appendMessage({ role: "user", text });
    if (rawText === undefined) {
      messageInput.value = "";
      messageInput.style.height = "auto";
    }

    typingIndicator.classList.remove("d-none");
    sendBtn.disabled = true;
    scrollToBottom();

    try {
      const response = await fetch("/api/chat", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ message: text, session_id: SESSION_ID }),
      });

      const data = await response.json();
      if (!response.ok) {
        appendMessage({
          role: "bot",
          text: `Sorry, I ran into an issue: ${data.error || "Unknown error."}`,
        });
        return;
      }

      appendMessage({
        role: "bot",
        text: data.reply,
        timestamp: data.timestamp,
        nlpMeta: data,
        suggestedActions: data.suggested_actions || [],
      });
      updateInspector(data);
      loadStorePanel();
    } catch {
      appendMessage({
        role: "bot",
        text: "Unable to reach the support server. Please verify the Flask backend is running.",
      });
    } finally {
      typingIndicator.classList.add("d-none");
      sendBtn.disabled = false;
      messageInput.focus();
    }
  }

  async function loadHealth() {
    try {
      const res = await fetch("/api/health");
      const data = await res.json();
      const ready = data.intent_model_loaded && data.sentiment_model_loaded;
      healthDot.classList.toggle("offline", !ready);
      healthText.textContent = ready
        ? "DistilBERT Intent & 3-Class Sentiment Ready"
        : "Server Online (Models Loading on Demand)";
    } catch {
      healthDot.classList.add("offline");
      healthText.textContent = "Backend Unreachable";
    }
  }

  function renderStoreItems(items, mapper, onClickPrompt) {
    if (!items.length) {
      storePanel.innerHTML = '<div class="text-muted small">No records available yet.</div>';
      return;
    }
    storePanel.innerHTML = items.map(mapper).join("");
    if (onClickPrompt) {
      storePanel.querySelectorAll(".store-item-card").forEach((card) => {
        card.addEventListener("click", () => sendMessage(onClickPrompt(card.dataset)));
      });
    }
  }

  async function loadStorePanel() {
    try {
      const ticketsRes = await fetch("/api/tickets");
      const ticketsData = await ticketsRes.json();
      const tickets = ticketsData.tickets || [];
      ticketCountBadge.textContent = String(tickets.length);
      ticketCountBadge.classList.toggle("d-none", tickets.length === 0);

      if (activeStoreTab === "tickets") {
        renderStoreItems(
          tickets,
          (t) => `
            <div class="store-item-card" style="cursor: default;">
              <div class="d-flex justify-content-between align-items-center">
                <strong class="small text-warning">${escapeHtml(t.ticket_id)}</strong>
                <span class="badge text-bg-danger">${escapeHtml(t.priority)}</span>
              </div>
              <div class="small fw-medium">${escapeHtml(t.intent)} &bull; ${escapeHtml(t.sentiment)}</div>
              <div class="text-muted" style="font-size: 0.74rem;">${escapeHtml(t.summary)}</div>
            </div>
          `,
          null
        );
        return;
      }

      if (activeStoreTab === "products") {
        const res = await fetch("/api/products");
        const data = await res.json();
        renderStoreItems(
          data.products || [],
          (p) => `
            <div class="store-item-card" data-sku="${escapeHtml(p.sku)}" data-name="${escapeHtml(p.name)}">
              <div class="d-flex justify-content-between align-items-center">
                <strong class="small text-primary">${escapeHtml(p.sku)}</strong>
                <span class="badge text-bg-light border">$${Number(p.price).toFixed(2)}</span>
              </div>
              <div class="small fw-medium">${escapeHtml(p.name)}</div>
              <div class="text-muted" style="font-size: 0.74rem;">
                ${escapeHtml(p.category)} &bull; ${p.stock_count} in stock &bull; Click for specs
              </div>
            </div>
          `,
          (ds) => `Tell me about ${ds.name} (${ds.sku})`
        );
        return;
      }

      const res = await fetch("/api/orders");
      const data = await res.json();
      renderStoreItems(
        data.orders || [],
        (o) => `
          <div class="store-item-card" data-order-id="${escapeHtml(o.order_id)}">
            <div class="d-flex justify-content-between align-items-center">
              <strong class="small text-primary">${escapeHtml(o.order_id)}</strong>
              <span class="badge text-bg-light border">${escapeHtml(o.status)}</span>
            </div>
            <div class="small fw-medium">${escapeHtml(o.item)}</div>
            <div class="text-muted" style="font-size: 0.74rem;">
              ${escapeHtml(o.payment_status)} &bull; Click to track
            </div>
          </div>
        `,
        (ds) => `Where is my order ${ds.orderId}?`
      );
    } catch {
      storePanel.innerHTML = '<div class="text-danger small">Failed to load store data.</div>';
    }
  }

  async function loadMetrics() {
    try {
      const res = await fetch("/api/metrics");
      const data = await res.json();
      const iAcc = data.intent_model ? `${(data.intent_model.val_accuracy * 100).toFixed(1)}%` : "N/A";
      const sAcc = data.sentiment_model ? `${(data.sentiment_model.val_accuracy * 100).toFixed(1)}%` : "N/A";
      metricsSummary.textContent = `Validation Accuracy — Intent: ${iAcc} | Sentiment: ${sAcc}`;
    } catch {
      metricsSummary.textContent = "Validation metrics unavailable";
    }
  }

  async function loadAnalyticsModal() {
    analyticsModalBody.innerHTML = '<div class="text-muted">Loading analytics...</div>';
    try {
      const res = await fetch("/api/analytics");
      const data = await res.json();
      const helpful =
        data.feedback && data.feedback.helpful_rate_percent !== null
          ? `${data.feedback.helpful_rate_percent}%`
          : "No ratings yet";

      const intentEntries = Object.entries(data.intent_counts || {});
      const intentRows = intentEntries.length
        ? intentEntries
            .map(([label, count]) => `<li class="list-group-item d-flex justify-content-between"><span>${escapeHtml(label)}</span><strong>${count}</strong></li>`)
            .join("")
        : '<li class="list-group-item text-muted">No messages analyzed yet.</li>';

      const sent = data.sentiment_counts || {};
      analyticsModalBody.innerHTML = `
        <div class="row g-3 mb-3">
          <div class="col-6 col-md-3"><div class="kpi-tile"><div class="small text-muted">Messages</div><div class="h4 mb-0">${data.total_messages}</div></div></div>
          <div class="col-6 col-md-3"><div class="kpi-tile"><div class="small text-muted">Escalations</div><div class="h4 mb-0 text-danger">${data.escalations_triggered}</div></div></div>
          <div class="col-6 col-md-3"><div class="kpi-tile"><div class="small text-muted">Out of Scope</div><div class="h4 mb-0">${data.out_of_scope_count}</div></div></div>
          <div class="col-6 col-md-3"><div class="kpi-tile"><div class="small text-muted">Helpful Rating</div><div class="h4 mb-0 text-success">${escapeHtml(helpful)}</div></div></div>
        </div>
        <div class="row g-3">
          <div class="col-md-6">
            <h6 class="fw-semibold">Intent Distribution</h6>
            <ul class="list-group list-group-flush border rounded">${intentRows}</ul>
          </div>
          <div class="col-md-6">
            <h6 class="fw-semibold">Sentiment Breakdown</h6>
            <ul class="list-group list-group-flush border rounded">
              <li class="list-group-item d-flex justify-content-between"><span>Positive</span><strong class="text-success">${sent.Positive || 0}</strong></li>
              <li class="list-group-item d-flex justify-content-between"><span>Neutral</span><strong>${sent.Neutral || 0}</strong></li>
              <li class="list-group-item d-flex justify-content-between"><span>Negative</span><strong class="text-danger">${sent.Negative || 0}</strong></li>
            </ul>
          </div>
        </div>
      `;
    } catch {
      analyticsModalBody.innerHTML = '<div class="text-danger">Failed to load analytics.</div>';
    }
  }

  function downloadFile(filename, content, mimeType) {
    const blob = new Blob([content], { type: mimeType });
    const url = URL.createObjectURL(blob);
    const link = document.createElement("a");
    link.href = url;
    link.download = filename;
    document.body.appendChild(link);
    link.click();
    link.remove();
    URL.revokeObjectURL(url);
  }

  exportTxtBtn.addEventListener("click", () => {
    const lines = transcriptLog.map((entry) => {
      const header = `[${entry.timestamp}] ${entry.role.toUpperCase()}`;
      const meta = entry.nlp
        ? ` (Intent: ${entry.nlp.intent} ${Math.round(entry.nlp.intent_confidence * 100)}% | Sentiment: ${entry.nlp.sentiment} ${Math.round(entry.nlp.sentiment_confidence * 100)}%)`
        : "";
      return `${header}${meta}\n${entry.text}\n`;
    });
    downloadFile(`novacart-chat-${SESSION_ID}.txt`, lines.join("\n"), "text/plain;charset=utf-8");
  });

  exportJsonBtn.addEventListener("click", () => {
    downloadFile(
      `novacart-chat-${SESSION_ID}.json`,
      JSON.stringify({ session_id: SESSION_ID, messages: transcriptLog }, null, 2),
      "application/json;charset=utf-8"
    );
  });

  themeToggleBtn.addEventListener("click", () => {
    const current = document.documentElement.getAttribute("data-theme") || "light";
    applyTheme(current === "dark" ? "light" : "dark");
  });

  analyticsBtn.addEventListener("click", loadAnalyticsModal);

  document.querySelectorAll("[data-store-tab]").forEach((btn) => {
    btn.addEventListener("click", () => {
      activeStoreTab = btn.dataset.storeTab;
      document.querySelectorAll("[data-store-tab]").forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      loadStorePanel();
    });
  });

  chatForm.addEventListener("submit", (e) => {
    e.preventDefault();
    sendMessage();
  });

  messageInput.addEventListener("keydown", (e) => {
    if (e.key === "Enter" && !e.shiftKey) {
      e.preventDefault();
      sendMessage();
    }
  });

  messageInput.addEventListener("input", () => {
    messageInput.style.height = "auto";
    messageInput.style.height = `${Math.min(messageInput.scrollHeight, 120)}px`;
  });

  clearChatBtn.addEventListener("click", async () => {
    await fetch("/api/reset", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ session_id: SESSION_ID, reset_store: false }),
    });
    showWelcomeMessage();
  });

  resetStoreBtn.addEventListener("click", async () => {
    await fetch("/api/reset", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ session_id: SESSION_ID, reset_store: true }),
    });
    loadStorePanel();
    showWelcomeMessage();
  });

  refreshStoreBtn.addEventListener("click", loadStorePanel);

  document.querySelectorAll(".prompt-chip").forEach((chip) => {
    chip.addEventListener("click", () => sendMessage(chip.dataset.prompt));
  });

  const offcanvasEl = document.getElementById("inspectorOffcanvas");
  const mobileBody = document.getElementById("mobileInspectorBody");
  const desktopInspector = document.getElementById("desktopInspector");
  offcanvasEl.addEventListener("show.bs.offcanvas", () => {
    mobileBody.innerHTML = "";
    Array.from(desktopInspector.children).forEach((card) => {
      mobileBody.appendChild(card.cloneNode(true));
    });
  });

  applyTheme(localStorage.getItem(THEME_STORAGE_KEY) || "light");
  showWelcomeMessage();
  loadHealth();
  loadStorePanel();
  loadMetrics();
})();
