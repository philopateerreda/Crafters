(() => {
  let currentThreadId = `web-${Date.now().toString(36)}`;
  let activeTab = "orders";
  let lastApprovalsKey = "";
  let lastRecordsKey = "";

  const els = {
    threadIdDisplay: document.getElementById("threadIdDisplay"),
    chatLog: document.getElementById("chatLog"),
    messageForm: document.getElementById("messageForm"),
    messageInput: document.getElementById("messageInput"),
    sendMsgBtn: document.getElementById("sendMsgBtn"),
    recordMicBtn: document.getElementById("recordMicBtn"),
    newThreadBtn: document.getElementById("newThreadBtn"),
    healthBadge: document.getElementById("healthBadge"),
    latencyBadge: document.getElementById("latencyBadge"),
    toolsBox: document.getElementById("toolsBox"),
    quoteBox: document.getElementById("quoteBox"),
    hitlStatusBadge: document.getElementById("hitlStatusBadge"),
    hitlCardContainer: document.getElementById("hitlCardContainer"),
    invoiceLinkBox: document.getElementById("invoiceLinkBox"),
    recordsContent: document.getElementById("recordsContent"),
    toastStack: document.getElementById("toastStack"),
  };

  function escapeHtml(val) {
    return String(val ?? "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&#39;");
  }

  function showToast(message, variant = "ok") {
    const toast = document.createElement("div");
    toast.className = `toast toast-${variant}`;
    toast.textContent = message;
    els.toastStack.appendChild(toast);
    setTimeout(() => {
      toast.style.opacity = "0";
      toast.style.transition = "opacity 0.2s ease";
      setTimeout(() => toast.remove(), 220);
    }, 3400);
  }

  function setThreadId(id) {
    currentThreadId = id;
    els.threadIdDisplay.textContent = id;
  }

  function showTyping() {
    removeTyping();
    const empty = els.chatLog.querySelector(".empty-state");
    if (empty) empty.remove();
    const el = document.createElement("div");
    el.className = "bubble-typing";
    el.id = "agentTypingIndicator";
    el.innerHTML = '<span class="typing-dot"></span><span class="typing-dot"></span><span class="typing-dot"></span>';
    els.chatLog.appendChild(el);
    els.chatLog.scrollTop = els.chatLog.scrollHeight;
  }

  function removeTyping() {
    const existing = document.getElementById("agentTypingIndicator");
    if (existing) existing.remove();
  }

  function appendBubble(sender, text, isError = false) {
    removeTyping();
    const empty = els.chatLog.querySelector(".empty-state");
    if (empty) empty.remove();
    const row = document.createElement("div");
    row.className = `msg-row ${sender === "user" ? "msg-row-user" : "msg-row-agent"}`;
    const meta = document.createElement("div");
    meta.className = "msg-meta";
    meta.textContent = sender === "user" ? "Customer" : "MicroCraft";
    const div = document.createElement("div");
    div.className = `bubble ${sender === "user" ? "bubble-user" : isError ? "bubble-error" : "bubble-agent"}`;
    div.dir = "auto";
    div.textContent = text;
    row.appendChild(meta);
    row.appendChild(div);
    els.chatLog.appendChild(row);
    els.chatLog.scrollTop = els.chatLog.scrollHeight;
  }

  function resetTrace() {
    els.latencyBadge.textContent = "0 ms";
    els.toolsBox.innerHTML = '<span class="muted">No tools called yet.</span>';
    els.quoteBox.innerHTML =
      '<span class="muted">Deterministic pricing, stock, oven slots, and voice transcripts appear here.</span>';
  }

  function renderTurn(data) {
    const ms = `${Math.round(Number(data.latency_ms || 0))} ms`;
    els.latencyBadge.textContent = data.model_used ? `${data.model_used} · ${ms}` : ms;

    const calls = data.tool_calls || [];
    if (calls.length) {
      els.toolsBox.innerHTML = calls
        .map((tc) => {
          const args = escapeHtml(JSON.stringify(tc.arguments || {}));
          const resObj = tc.result || {};
          const summary =
            resObj.error
              ? `<span style="color:var(--err)">${escapeHtml(resObj.error)}</span>`
              : resObj.approval_id
                ? `<code>${escapeHtml(resObj.approval_id)}</code>`
                : resObj.count !== undefined
                  ? `${escapeHtml(resObj.count)} items`
                  : resObj.pricing
                    ? `${Number(resObj.pricing.total_jod).toFixed(2)} JOD`
                    : resObj.fee_jod !== undefined
                      ? `${Number(resObj.fee_jod).toFixed(2)} JOD`
                      : "OK";
          return `<div class="tool-call-item">
            <div class="kv-row"><code>${escapeHtml(tc.name)}</code> <span class="kv-label">→</span> ${summary}</div>
            <div class="tool-args">${args}</div>
          </div>`;
        })
        .join("");
    } else {
      els.toolsBox.innerHTML = '<span class="muted">Direct response (no tools needed).</span>';
    }

    const parts = [];
    if (data.transcript) {
      parts.push(`<div class="kv-row"><span class="kv-label">Transcript</span> <span dir="auto">${escapeHtml(data.transcript)}</span></div>`);
    }
    const q = data.quote || (data.approval_card && data.approval_card.pricing ? {
      items: data.approval_card.lines,
      pricing: data.approval_card.pricing,
      oven_slot: data.approval_card.oven_slot,
      inventory_sufficient: data.approval_card.inventory ? data.approval_card.inventory.sufficient : true,
    } : null);
    if (q && q.pricing) {
      const itemsHtml = (q.items || [])
        .map((l) => `<li>${escapeHtml(l.quantity)}× <span dir="auto">${escapeHtml(l.name_ar)}</span> — <strong>${Number(l.line_total_jod || 0).toFixed(2)} JOD</strong></li>`)
        .join("");
      parts.push(`
        ${itemsHtml ? `<ul class="trace-ul">${itemsHtml}</ul>` : ""}
        <div class="kv-row" style="margin-top:6px">
          <span class="kv-item"><span class="kv-label">Total</span> <strong>${Number(q.pricing.total_jod).toFixed(2)} JOD</strong></span>
          <span class="kv-item"><span class="kv-label">Delivery</span> ${Number(q.pricing.delivery_fee_jod).toFixed(2)} JOD</span>
          <span class="kv-item"><span class="kv-label">Deposit</span> ${Number(q.pricing.deposit_required_jod).toFixed(2)} JOD</span>
        </div>
        <div class="kv-row">
          <span class="kv-item"><span class="kv-label">Stock</span> <strong style="color:${q.inventory_sufficient ? "var(--ok)" : "var(--warn)"}">${q.inventory_sufficient ? "Available" : "Shortage"}</strong></span>
          ${q.oven_slot ? `<span class="kv-item"><span class="kv-label">Oven</span> <strong style="color:${q.oven_slot.available ? "var(--ok)" : "var(--err)"}">${q.oven_slot.available ? "Available" : "Conflict"}</strong> <code>${escapeHtml(q.oven_slot.slot_start.slice(0, 16))}</code></span>` : ""}
        </div>
      `);
    }
    els.quoteBox.innerHTML = parts.length
      ? parts.join("")
      : '<span class="muted">No quote or voice data on this turn.</span>';
  }

  async function refreshHealth() {
    try {
      const res = await fetch("/health");
      const data = await res.json();
      const parts = [data.llm_model || "Unconfigured"];
      if (data.telegram_configured) parts.push("Telegram");
      els.healthBadge.innerHTML = `<span class="dot"></span>${escapeHtml(parts.join(" · "))}`;
      els.healthBadge.className = `status-pill ${data.llm_configured ? "status-ok" : "status-warn"}`;
    } catch {
      els.healthBadge.innerHTML = '<span class="dot"></span>Offline';
      els.healthBadge.className = "status-pill status-err";
    }
  }

  async function refreshApprovals(force = false) {
    try {
      const res = await fetch("/api/approvals");
      const cards = await res.json();
      const key = JSON.stringify(cards);
      if (!force && key === lastApprovalsKey) return;
      lastApprovalsKey = key;
      if (!Array.isArray(cards) || !cards.length) {
        els.hitlCardContainer.classList.remove("hitl-active");
        els.hitlStatusBadge.textContent = "IDLE";
        els.hitlStatusBadge.className = "tag tag-neutral";
        els.hitlCardContainer.innerHTML = '<div class="muted">No pending approvals.</div>';
        return;
      }

      const card = cards.find((c) => c.thread_id === currentThreadId) || cards[0];
      els.hitlCardContainer.classList.add("hitl-active");
      els.hitlStatusBadge.textContent = `PENDING (${cards.length})`;
      els.hitlStatusBadge.className = "tag tag-warn";

      const allergyHtml = card.allergy_warning
        ? `<div class="alert-banner banner-allergy" dir="auto">⚠️ ${escapeHtml(card.allergy_warning)}</div>`
        : "";

      els.hitlCardContainer.innerHTML = `
        ${allergyHtml}
        <div class="kv-row">
          <span class="kv-item"><span class="kv-label">Type</span> <code>${escapeHtml(card.card_type)}</code></span>
          <span class="kv-item"><span class="kv-label">Ref</span> <code>${escapeHtml(card.approval_id)}</code></span>
        </div>
        <div class="hitl-summary" dir="auto">${escapeHtml(card.summary_ar)}</div>
        <div class="hitl-actions">
          <button id="hitlApproveBtn" class="btn btn-approve btn-sm" type="button">Approve</button>
          <button id="hitlRejectBtn" class="btn btn-reject btn-sm" type="button">Reject</button>
        </div>
      `;

      document.getElementById("hitlApproveBtn").onclick = () => submitDecision(card.approval_id, "approve");
      document.getElementById("hitlRejectBtn").onclick = () => submitDecision(card.approval_id, "reject");
    } catch {
      els.hitlCardContainer.innerHTML = '<div class="muted">Failed to load approvals.</div>';
    }
  }

  async function parseJsonOrThrow(res) {
    const text = await res.text();
    let data = null;
    try { data = text ? JSON.parse(text) : {}; } catch { data = null; }
    if (!res.ok) {
      throw new Error((data && data.detail) || text || `HTTP ${res.status}`);
    }
    if (data === null) throw new Error(`Invalid JSON response (HTTP ${res.status})`);
    return data;
  }

  async function submitDecision(approvalId, action) {
    try {
      const res = await fetch(`/api/approvals/${encodeURIComponent(approvalId)}/decision`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ action }),
      });
      const data = await parseJsonOrThrow(res);

      if (data.customer_message) appendBubble("agent", data.customer_message);
      if (data.invoice_url && /^\/api\/invoices\/[A-Za-z0-9_.-]+\.pdf$/.test(data.invoice_url)) {
        els.invoiceLinkBox.classList.remove("hidden");
        els.invoiceLinkBox.innerHTML = `
          <span>Invoice ${escapeHtml(approvalId)}</span>
          <a class="btn btn-primary btn-xs" href="${escapeHtml(data.invoice_url)}" target="_blank" rel="noopener">Open PDF</a>
        `;
      }
      showToast(action === "approve" ? `Approved ${approvalId}` : `Rejected ${approvalId}`, action === "approve" ? "ok" : "warn");
      await Promise.all([refreshApprovals(), refreshRecords(), refreshHealth()]);
    } catch (err) {
      showToast(err.message, "err");
    }
  }

  async function refreshRecords(force = false) {
    const url = activeTab === "oven" ? "/api/oven" : "/api/orders";
    try {
      const res = await fetch(url);
      const items = await res.json();
      const key = `${activeTab}:${JSON.stringify(items)}`;
      if (!force && key === lastRecordsKey) return;
      lastRecordsKey = key;
      if (!Array.isArray(items) || !items.length) {
        els.recordsContent.innerHTML = '<div class="muted" style="padding:12px 0;">No records yet.</div>';
        return;
      }
      els.recordsContent.innerHTML = items
        .slice(0, 15)
        .map((it) => {
          if (activeTab === "orders") {
            const total = it.pricing ? `${Number(it.pricing.total_jod).toFixed(2)} JOD` : "—";
            const inv = it.invoice_url
              ? ` · <a href="${escapeHtml(it.invoice_url)}" target="_blank" rel="noopener">PDF</a>`
              : "";
            return `<div class="record-item"><strong>${escapeHtml(it.order_id)}</strong> — ${escapeHtml(it.customer_name)} · ${escapeHtml(total)}${inv}</div>`;
          }
          return `<div class="record-item"><strong>${escapeHtml(it.order_id)}</strong> — ${escapeHtml(it.customer_name)} · <code>${escapeHtml(String(it.slot_start || "").slice(0, 16))}</code> (${escapeHtml(it.required_units)} u)</div>`;
        })
        .join("");
    } catch {
      els.recordsContent.innerHTML = '<div class="muted" style="padding:12px 0;">Failed to load records.</div>';
    }
  }

  async function sendMessage(text) {
    if (!text.trim()) return;
    appendBubble("user", text);
    showTyping();
    try {
      const res = await fetch("/api/chat", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ thread_id: currentThreadId, text }),
      });
      const data = await parseJsonOrThrow(res);
      appendBubble("agent", data.reply);
      renderTurn(data);
      await Promise.all([refreshApprovals(), refreshRecords(), refreshHealth()]);
    } catch (err) {
      appendBubble("agent", `Error: ${err.message}`, true);
      showToast(err.message, "err");
    }
  }

  function encodeWav16kMono(audioBuffer) {
    const src = audioBuffer.getChannelData(0);
    const ratio = audioBuffer.sampleRate / 16000;
    const len = Math.max(1, Math.floor(src.length / ratio));
    const buf = new ArrayBuffer(44 + len * 2);
    const view = new DataView(buf);
    const str = (off, s) => { for (let i = 0; i < s.length; i++) view.setUint8(off + i, s.charCodeAt(i)); };
    str(0, "RIFF");
    view.setUint32(4, 36 + len * 2, true);
    str(8, "WAVE");
    str(12, "fmt ");
    view.setUint32(16, 16, true);
    view.setUint16(20, 1, true);
    view.setUint16(22, 1, true);
    view.setUint32(24, 16000, true);
    view.setUint32(28, 32000, true);
    view.setUint16(32, 2, true);
    view.setUint16(34, 16, true);
    str(36, "data");
    view.setUint32(40, len * 2, true);
    let offset = 44;
    for (let i = 0; i < len; i++) {
      const s = Math.max(-1, Math.min(1, src[Math.floor(i * ratio)] || 0));
      view.setInt16(offset, s < 0 ? s * 0x8000 : s * 0x7fff, true);
      offset += 2;
    }
    return new Blob([buf], { type: "audio/wav" });
  }

  let mediaRecorder = null;
  let audioChunks = [];
  let recTimer = null;
  let recSeconds = 0;

  els.recordMicBtn.addEventListener("click", async () => {
    if (mediaRecorder && mediaRecorder.state === "recording") {
      mediaRecorder.stop();
      return;
    }
    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
      showToast("Microphone recording is unavailable in this browser.", "err");
      return;
    }
    try {
      const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
      audioChunks = [];
      mediaRecorder = new MediaRecorder(stream);
      mediaRecorder.ondataavailable = (ev) => { if (ev.data && ev.data.size > 0) audioChunks.push(ev.data); };
      mediaRecorder.onstop = async () => {
        clearInterval(recTimer);
        els.recordMicBtn.classList.remove("btn-recording");
        els.recordMicBtn.disabled = true;
        els.recordMicBtn.textContent = "Sending...";
        stream.getTracks().forEach((t) => t.stop());

        try {
          const rawBlob = new Blob(audioChunks, { type: mediaRecorder.mimeType || "audio/webm" });
          const arr = await rawBlob.arrayBuffer();
          const ctx = new (window.AudioContext || window.webkitAudioContext)();
          const decoded = await ctx.decodeAudioData(arr);
          const wavBlob = encodeWav16kMono(decoded);
          await ctx.close();

          appendBubble("user", `🎙️ Voice note (${recSeconds}s)`);
          showTyping();
          const form = new FormData();
          form.append("audio_file", wavBlob, "voice.wav");
          form.append("thread_id", currentThreadId);
          const res = await fetch("/api/voice", { method: "POST", body: form });
          const data = await parseJsonOrThrow(res);
          appendBubble("agent", data.reply);
          renderTurn(data);
          await Promise.all([refreshApprovals(), refreshRecords(), refreshHealth()]);
        } catch (err) {
          appendBubble("agent", `Error: ${err.message}`, true);
          showToast(err.message, "err");
        } finally {
          els.recordMicBtn.disabled = false;
          els.recordMicBtn.innerHTML =
            '<svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M12 2a3 3 0 0 0-3 3v7a3 3 0 0 0 6 0V5a3 3 0 0 0-3-3Z"/><path d="M19 10v2a7 7 0 0 1-14 0v-2"/><line x1="12" x2="12" y1="19" y2="22"/></svg><span>Record</span>';
        }
      };

      recSeconds = 0;
      mediaRecorder.start();
      els.recordMicBtn.classList.add("btn-recording");
      els.recordMicBtn.textContent = "Stop (0s)";
      recTimer = setInterval(() => {
        recSeconds += 1;
        els.recordMicBtn.textContent = `Stop (${recSeconds}s)`;
      }, 1000);
    } catch (err) {
      showToast(`Microphone error: ${err.message}`, "err");
    }
  });

  els.messageInput.addEventListener("keydown", (e) => {
    if (e.key === "Enter" && !e.shiftKey) {
      e.preventDefault();
      els.messageForm.requestSubmit();
    }
  });

  els.messageForm.addEventListener("submit", async (e) => {
    e.preventDefault();
    const txt = els.messageInput.value;
    if (!txt.trim()) return;
    els.messageInput.value = "";
    await sendMessage(txt);
  });

  els.newThreadBtn.addEventListener("click", () => {
    setThreadId(`web-${Date.now().toString(36)}`);
    els.chatLog.innerHTML = '<div class="empty-state">New chat ready. Send a message or record a voice note.</div>';
    els.invoiceLinkBox.classList.add("hidden");
    resetTrace();
    refreshApprovals();
  });

  document.querySelectorAll(".tab-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll(".tab-btn").forEach((b) => {
        b.classList.remove("active");
        b.setAttribute("aria-selected", "false");
      });
      btn.classList.add("active");
      btn.setAttribute("aria-selected", "true");
      activeTab = btn.dataset.tab;
      refreshRecords(true);
    });
  });

  setThreadId(currentThreadId);
  refreshHealth();
  refreshApprovals(true);
  refreshRecords(true);
  setInterval(() => {
    refreshApprovals();
    refreshRecords();
  }, 2500);
})();
