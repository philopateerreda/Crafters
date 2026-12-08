(() => {
  let currentThreadId = `console-${Date.now().toString(36)}`;
  let presetsData = {};
  let activeTab = "orders";
  let systemPaused = false;
  let traceSource = null;

  const els = {
    threadIdDisplay: document.getElementById("threadIdDisplay"),
    phoneInput: document.getElementById("phoneInput"),
    nameInput: document.getElementById("nameInput"),
    chatLog: document.getElementById("chatLog"),
    messageForm: document.getElementById("messageForm"),
    messageInput: document.getElementById("messageInput"),
    sendMsgBtn: document.getElementById("sendMsgBtn"),
    recordMicBtn: document.getElementById("recordMicBtn"),
    uploadAudioBtn: document.getElementById("uploadAudioBtn"),
    audioUploadInput: document.getElementById("audioUploadInput"),
    sttProviderSelect: document.getElementById("sttProviderSelect"),
    newThreadBtn: document.getElementById("newThreadBtn"),
    quickFollowupBar: document.getElementById("quickFollowupBar"),
    quickAbdounBtn: document.getElementById("quickAbdounBtn"),
    quickPickupBtn: document.getElementById("quickPickupBtn"),
    healthBadge: document.getElementById("healthBadge"),
    auditBadge: document.getElementById("auditBadge"),
    pauseToggleBtn: document.getElementById("pauseToggleBtn"),
    verifyAuditBtn: document.getElementById("verifyAuditBtn"),
    pathBadge: document.getElementById("pathBadge"),
    latencyBadge: document.getElementById("latencyBadge"),
    sttBox: document.getElementById("sttBox"),
    s1Box: document.getElementById("s1Box"),
    planBox: document.getElementById("planBox"),
    detBox: document.getElementById("detBox"),
    evidenceBox: document.getElementById("evidenceBox"),
    stepsBox: document.getElementById("stepsBox"),
    sseLiveBox: document.getElementById("sseLiveBox"),
    pendingHitlBar: document.getElementById("pendingHitlBar"),
    pendingHitlSelect: document.getElementById("pendingHitlSelect"),
    hitlStatusBadge: document.getElementById("hitlStatusBadge"),
    hitlCardContainer: document.getElementById("hitlCardContainer"),
    invoiceLinkBox: document.getElementById("invoiceLinkBox"),
    recordsContent: document.getElementById("recordsContent"),
    toastStack: document.getElementById("toastStack"),
  };

  function escapeHtml(value) {
    return String(value ?? "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&#39;");
  }

  function showToast(message, variant = "ok") {
    if (!els.toastStack) return;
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

  function safePdfPath(rawUrl) {
    const val = String(rawUrl ?? "");
    if (/^\/api\/invoices\/[A-Za-z0-9_.-]+\.pdf$/.test(val)) {
      return val;
    }
    return null;
  }

  function appendSseLine(evt) {
    if (!els.sseLiveBox) return;
    const item = document.createElement("div");
    const kind = escapeHtml(evt.event_type || "event");
    const plan = escapeHtml((evt.plan_id || "").slice(0, 12));
    const detail = escapeHtml(
      evt.payload?.tool_name || evt.payload?.reason || evt.payload?.outcome || ""
    );
    item.innerHTML = `<code>${kind}</code> <span class="muted">${plan}${detail ? ` — ${detail}` : ""}</span>`;
    els.sseLiveBox.appendChild(item);
    while (els.sseLiveBox.children.length > 20) {
      els.sseLiveBox.removeChild(els.sseLiveBox.firstChild);
    }
    els.sseLiveBox.scrollTop = els.sseLiveBox.scrollHeight;
  }

  function connectSse(threadId) {
    if (traceSource) {
      traceSource.close();
      traceSource = null;
    }
    if (els.sseLiveBox) {
      els.sseLiveBox.innerHTML = "";
    }
    if (!window.EventSource) return;
    try {
      traceSource = new EventSource(`/api/trace/${encodeURIComponent(threadId)}`);
      const eventTypes = [
        "plan_created",
        "tool_called",
        "tool_result",
        "replan",
        "gate_blocked",
        "guard_blocked",
        "hitl_dispatched",
        "dry_run_report",
        "watchdog_stop",
        "planner_stuck",
        "verification_done",
      ];
      eventTypes.forEach((evName) => {
        traceSource.addEventListener(evName, (msg) => {
          try {
            appendSseLine(JSON.parse(msg.data));
          } catch {
            // Ignore malformed SSE event payload
          }
        });
      });
    } catch {
      // SSE optional fallback
    }
  }

  function resetTraceBoxes() {
    els.pathBadge.textContent = "READY";
    els.pathBadge.className = "tag tag-neutral";
    els.latencyBadge.textContent = "0.00 ms";
    els.sttBox.innerHTML = '<span class="muted">Awaiting message or voice input.</span>';
    els.s1Box.innerHTML = '<span class="muted">No classification data yet.</span>';
    if (els.planBox) {
      els.planBox.innerHTML = '<span class="muted">No active execution plan.</span>';
    }
    els.detBox.innerHTML =
      '<span class="muted">Pricing, deposit, BOM inventory, and oven capacity are computed deterministically with zero LLM authority.</span>';
    if (els.evidenceBox) {
      els.evidenceBox.innerHTML =
        '<span class="muted">Fact ledger, dry-run readiness, and post-execution verification will appear here.</span>';
    }
    els.stepsBox.innerHTML = '<span class="muted">No graph execution yet.</span>';
    if (els.sseLiveBox) {
      els.sseLiveBox.innerHTML = "";
    }
  }

  function setThreadId(newId) {
    currentThreadId = newId;
    els.threadIdDisplay.textContent = currentThreadId;
    connectSse(currentThreadId);
  }

  function showTypingIndicator() {
    removeTypingIndicator();
    const empty = els.chatLog.querySelector(".empty-state");
    if (empty) empty.remove();
    const el = document.createElement("div");
    el.className = "bubble-typing";
    el.id = "agentTypingIndicator";
    el.innerHTML = '<span class="typing-dot"></span><span class="typing-dot"></span><span class="typing-dot"></span>';
    els.chatLog.appendChild(el);
    els.chatLog.scrollTop = els.chatLog.scrollHeight;
  }

  function removeTypingIndicator() {
    const existing = document.getElementById("agentTypingIndicator");
    if (existing) existing.remove();
  }

  function appendBubble(sender, text) {
    removeTypingIndicator();
    const empty = els.chatLog.querySelector(".empty-state");
    if (empty) empty.remove();
    const row = document.createElement("div");
    row.className = `msg-row ${sender === "user" ? "msg-row-user" : "msg-row-agent"}`;
    const meta = document.createElement("div");
    meta.className = "msg-meta";
    meta.textContent = sender === "user" ? (els.nameInput.value.trim() || "Customer") : "MicroCraft Agent";
    const div = document.createElement("div");
    div.className = `bubble ${sender === "user" ? "bubble-user" : "bubble-agent"}`;
    div.dir = "auto";
    div.textContent = text;
    row.appendChild(meta);
    row.appendChild(div);
    els.chatLog.appendChild(row);
    els.chatLog.scrollTop = els.chatLog.scrollHeight;
  }

  async function refreshHealth() {
    try {
      const res = await fetch("/health");
      const data = await res.json();
      const plannerTag = data.planner_mode ? ` · ${data.planner_mode}` : "";
      const modeTag = (data.strict_live_ai ? "Live AI" : data.system1_backend) + plannerTag;
      systemPaused = Boolean(data.system_paused);
      if (els.pauseToggleBtn) {
        els.pauseToggleBtn.innerHTML = systemPaused
          ? '<svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><polygon points="5 3 19 12 5 21 5 3"/></svg><span>Resume Writes</span>'
          : '<svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><rect x="6" y="4" width="4" height="16"/><rect x="14" y="4" width="4" height="16"/></svg><span>Pause Writes</span>';
        els.pauseToggleBtn.className = `btn btn-sm ${systemPaused ? "btn-reject" : "btn-ghost"}`;
      }
      els.healthBadge.innerHTML = `<span class="dot"></span>${escapeHtml(
        systemPaused ? `Paused (${modeTag})` : `Online · ${modeTag}`
      )}`;
      els.healthBadge.className = `status-pill ${systemPaused ? "status-warn" : "status-ok"}`;
      els.auditBadge.textContent = `SHA-256: ${data.audit_chain_valid ? "Valid" : "Invalid"} (${data.audit_records})`;
      els.auditBadge.className = `status-pill ${data.audit_chain_valid ? "status-ok" : "status-err"}`;
      await refreshPendingSwitcher();
    } catch {
      els.healthBadge.innerHTML = '<span class="dot"></span>Offline';
      els.healthBadge.className = "status-pill status-err";
    }
  }

  async function refreshPendingSwitcher() {
    if (!els.pendingHitlBar || !els.pendingHitlSelect) return;
    try {
      const res = await fetch("/api/hitl/pending");
      const items = await res.json();
      if (!Array.isArray(items) || !items.length) {
        els.pendingHitlBar.classList.add("hidden");
        els.pendingHitlSelect.innerHTML = "";
        return;
      }
      els.pendingHitlBar.classList.remove("hidden");
      const opts = ['<option value="">Select pending approval...</option>'].concat(
        items.map(
          (it) =>
            `<option value="${escapeHtml(it.thread_id)}"${
              it.thread_id === currentThreadId ? " selected" : ""
            }>${escapeHtml(it.approval_id)} · ${escapeHtml(it.thread_id)} (${escapeHtml(it.status)})</option>`
        )
      );
      els.pendingHitlSelect.innerHTML = opts.join("");
    } catch {
      els.pendingHitlBar.classList.add("hidden");
    }
  }

  async function refreshRecords() {
    const urlMap = {
      orders: "/api/orders",
      calendar: "/api/calendar",
      telegram: "/api/telegram/outbox",
      outbox: "/api/outbox",
      effects: "/api/effects",
    };
    const url = urlMap[activeTab] || "/api/orders";
    try {
      const res = await fetch(url);
      const items = await res.json();
      if (!Array.isArray(items) || !items.length) {
        els.recordsContent.innerHTML = '<div class="muted" style="padding:12px 0;">No records available.</div>';
        return;
      }
      els.recordsContent.innerHTML = items
        .slice(0, 12)
        .map((it) => {
          if (activeTab === "orders") {
            const total = it.pricing ? `${Number(it.pricing.total_jod).toFixed(2)} JOD` : "—";
            const invBtn = it.invoice_path
              ? ` · <a href="/api/invoices/${encodeURIComponent(it.order_id)}.pdf" target="_blank" rel="noopener">Invoice PDF</a>`
              : "";
            return `<div class="record-item"><strong>${escapeHtml(it.order_id)}</strong> — ${escapeHtml(it.customer_name)} <span class="tag tag-neutral">${escapeHtml(it.status)}</span> · ${escapeHtml(total)}${invBtn}</div>`;
          }
          if (activeTab === "calendar") {
            return `<div class="record-item"><strong>${escapeHtml(it.event_id)}</strong> — ${escapeHtml(it.summary)} · <code>${escapeHtml(it.slot_start)}</code> (${escapeHtml(it.required_oven_units)} units)</div>`;
          }
          if (activeTab === "telegram") {
            return `<div class="record-item"><strong>${escapeHtml(it.kind || "text")}</strong> → ${escapeHtml(it.chat_id)} [${escapeHtml(it.backend)}] <code>${escapeHtml(it.message_id)}</code></div>`;
          }
          if (activeTab === "effects") {
            return `<div class="record-item"><code>${escapeHtml(it.tool_name)}</code> [${escapeHtml(it.status)}] · <code>${escapeHtml(it.idempotency_key)}</code></div>`;
          }
          return `<div class="record-item"><strong>${escapeHtml(it.message_type)}</strong> → ${escapeHtml(it.to_phone)} [${escapeHtml(it.backend)}] <code>${escapeHtml(it.message_id)}</code></div>`;
        })
        .join("");
    } catch {
      els.recordsContent.innerHTML = '<div class="muted" style="padding:12px 0;">Failed to load records.</div>';
    }
  }

  function renderTrace(res) {
    els.pathBadge.textContent = res.execution_path || res.status || "READY";
    els.pathBadge.className = `tag ${res.interrupted ? "tag-warn" : "tag-info"}`;

    const missingFields = (res.extraction_result && res.extraction_result.missing_fields) || [];
    const needsDeliveryChoice =
      missingFields.includes("delivery_mode") || missingFields.includes("delivery_zone");
    if (res.clarification_needed && needsDeliveryChoice) {
      els.quickFollowupBar.classList.remove("hidden");
    } else {
      els.quickFollowupBar.classList.add("hidden");
    }

    if (res.stt_result) {
      const stt = res.stt_result;
      els.sttBox.innerHTML = `
        <div class="kv-row">
          <span class="kv-item"><span class="kv-label">Provider</span> <code>${escapeHtml(stt.provider)}</code></span>
          <span class="kv-item"><span class="kv-label">Confidence</span> <strong>${(Number(stt.confidence || 0) * 100).toFixed(0)}%</strong></span>
        </div>
        <div dir="auto">${escapeHtml(stt.transcript || "—")}</div>
      `;
    } else {
      els.sttBox.innerHTML = '<span class="muted">Direct text input (STT bypassed).</span>';
    }

    if (res.triage_result) {
      const t = res.triage_result;
      const p = res.policy_decision || {};
      els.latencyBadge.textContent = `${Number(t.latency_ms || 0).toFixed(2)} ms`;
      const sorted = Object.entries(t.intent_probs || {})
        .sort((a, b) => b[1] - a[1])
        .slice(0, 4);
      const bars = sorted
        .map(([k, v]) => {
          const pct = Math.max(0, Math.min(100, Number(v || 0) * 100));
          return `
            <div class="prob-row">
              <span class="prob-name">${escapeHtml(k)}</span>
              <div class="prob-bar-bg"><div class="prob-bar-fill" style="width:${pct}%"></div></div>
              <span class="prob-pct">${pct.toFixed(0)}%</span>
            </div>
          `;
        })
        .join("");
      els.s1Box.innerHTML = `
        <div class="kv-row">
          <span class="kv-item"><span class="kv-label">Backend</span> <code>${escapeHtml(t.backend_used)}</code></span>
          <span class="kv-item"><span class="kv-label">Intent</span> <code>${escapeHtml(t.intent)}</code></span>
          <span class="kv-item"><span class="kv-label">Route</span> <code>${escapeHtml(p.route || "—")}</code></span>
        </div>
        <div class="kv-row">
          <span class="kv-item"><span class="kv-label">Conformal</span> <code>${escapeHtml(JSON.stringify(t.prediction_set || []))}</code></span>
          <span class="kv-item"><span class="kv-label">Allergy</span> <strong style="color:${p.allergy_flag ? "var(--err)" : "var(--text-secondary)"}">${p.allergy_flag ? "Flagged" : "None"}</strong></span>
        </div>
        <div class="prob-list">${bars}</div>
      `;
    } else {
      els.s1Box.innerHTML = '<span class="muted">No classification data yet.</span>';
    }

    if (els.planBox) {
      const plan = res.agent_plan;
      if (plan && Array.isArray(plan.steps)) {
        const phases = (
          res.active_phases && res.active_phases.length
            ? res.active_phases
            : (plan.sub_goals || []).map((sg) => sg.phase)
        )
          .filter(Boolean)
          .map((ph) => `<code>${escapeHtml(ph)}</code>`)
          .join(" ");
        const stepItems = plan.steps
          .map(
            (st) =>
              `<li><code>${escapeHtml(st.id)}</code> <code>${escapeHtml(st.tool)}</code> — <span dir="auto">${escapeHtml(st.why || "")}</span></li>`
          )
          .join("");
        els.planBox.innerHTML = `
          <div class="kv-row">
            <span class="kv-item"><span class="kv-label">Mode</span> <code>${escapeHtml(res.planner_mode || plan.model_used || "deterministic")}</code></span>
            <span class="kv-item"><span class="kv-label">Phases</span> ${phases || "—"}</span>
            <span class="kv-item"><span class="kv-label">Actions</span> <strong>${escapeHtml((plan.proposed_actions || []).length)}</strong></span>
          </div>
          ${stepItems ? `<ul class="trace-ul">${stepItems}</ul>` : ""}
        `;
      } else {
        els.planBox.innerHTML = '<span class="muted">No tool plan generated for this turn.</span>';
      }
    }

    if (res.pricing || res.inventory_check || res.oven_slot) {
      const pr = res.pricing;
      const inv = res.inventory_check;
      const slot = res.oven_slot;
      const itemsHtml = (res.matched_lines || [])
        .map(
          (l) =>
            `<li>${escapeHtml(l.quantity)}× <span dir="auto">${escapeHtml(l.name_ar)}</span> — <strong>${Number(l.line_total_jod || 0).toFixed(2)} JOD</strong>${l.custom_inscription ? ` (inscription: ${escapeHtml(l.custom_inscription)})` : ""}</li>`
        )
        .join("");
      els.detBox.innerHTML = `
        ${itemsHtml ? `<ul class="trace-ul" style="margin-bottom:6px">${itemsHtml}</ul>` : ""}
        ${pr ? `<div class="kv-row"><span class="kv-item"><span class="kv-label">Total</span> <strong>${Number(pr.total_jod).toFixed(2)} JOD</strong></span><span class="kv-item"><span class="kv-label">Delivery</span> ${Number(pr.delivery_fee_jod).toFixed(2)} JOD</span><span class="kv-item"><span class="kv-label">Deposit</span> ${Number(pr.deposit_required_jod).toFixed(2)} JOD</span><span class="kv-item"><span class="kv-label">LLM Discount</span> ${Number(pr.discount_applied_jod).toFixed(2)} JOD</span></div>` : ""}
        <div class="kv-row">
          ${inv ? `<span class="kv-item"><span class="kv-label">BOM Stock</span> <strong style="color:${inv.sufficient ? "var(--ok)" : "var(--warn)"}">${inv.sufficient ? "Available" : `Shortage (${escapeHtml((inv.shortages || []).length)})`}</strong></span>` : ""}
          ${slot ? `<span class="kv-item"><span class="kv-label">Oven Slot</span> <strong style="color:${slot.available ? "var(--ok)" : "var(--err)"}">${slot.available ? "Available" : `Conflict (${escapeHtml(slot.conflict_reason)})`}</strong> <code>${escapeHtml(slot.requested_slot_start)}</code></span>` : ""}
        </div>
      `;
    } else if (res.execution_path === "FAST_INQUIRY") {
      els.detBox.innerHTML = '<span class="tag tag-ok">FAST_INQUIRY — Read-only catalog lookup (no HITL)</span>';
    } else {
      els.detBox.innerHTML = '<span class="muted">Awaiting complete order details to run deterministic pricing &amp; BOM.</span>';
    }

    if (els.evidenceBox) {
      const ev = res.evidence_bundle;
      const dry = res.dry_run_report;
      const ver = res.verification_report;
      if (ev || dry || ver) {
        const evFacts = ev && Array.isArray(ev.evidence) ? ev.evidence : [];
        els.evidenceBox.innerHTML = `
          <div class="kv-row">
            ${ev ? `<span class="kv-item"><span class="kv-label">Facts</span> <strong>${escapeHtml(evFacts.length)} verified</strong> <code>${escapeHtml(ev.plan_id || "—")}</code></span>` : ""}
            ${dry ? `<span class="kv-item"><span class="kv-label">DryRun</span> <strong style="color:${dry.passed ? "var(--ok)" : "var(--err)"}">${dry.passed ? "Passed" : `Failed (${escapeHtml((dry.errors || []).join(", "))})`}</strong></span>` : ""}
            ${ver ? `<span class="kv-item"><span class="kv-label">Post-Verify</span> <strong style="color:${ver.verified ? "var(--ok)" : "var(--warn)"}">${ver.verified ? "Matched" : `Mismatch (${escapeHtml((ver.failures || []).join(", "))})`}</strong></span>` : ""}
          </div>
        `;
      } else {
        els.evidenceBox.innerHTML = '<span class="muted">No evidence bundle on this turn.</span>';
      }
    }

    const stepsHtml = (res.trace_events || [])
      .map((e) => `<code>${escapeHtml(e.step)}</code>`)
      .join('<span class="step-arrow">→</span>');
    const lastHash = (res.audit_hashes || []).slice(-1)[0] || "—";
    els.stepsBox.innerHTML = `
      <div class="step-chain">${stepsHtml || "—"}</div>
      <div class="kv-row" style="margin-top:7px"><span class="kv-item"><span class="kv-label">SHA-256 Head</span> <code>${escapeHtml(lastHash.slice(0, 24))}...</code></span></div>
    `;

    renderHitlCard(res);

    const safePdf = res.invoice_result ? safePdfPath(res.invoice_result.pdf_url) : null;
    if (safePdf) {
      els.invoiceLinkBox.classList.remove("hidden");
      els.invoiceLinkBox.innerHTML = `
        <span>Invoice generated (${escapeHtml(res.invoice_result.file_size_bytes)} B)</span>
        <a class="btn btn-primary btn-xs" href="${escapeHtml(safePdf)}" target="_blank" rel="noopener">Open PDF</a>
      `;
    } else {
      els.invoiceLinkBox.classList.add("hidden");
    }
  }

  function renderHitlCard(res) {
    if (!res.interrupted || !res.approval_card) {
      els.hitlCardContainer.classList.remove("hitl-active");
      els.hitlStatusBadge.textContent = res.order_record ? "COMMITTED" : "IDLE";
      els.hitlStatusBadge.className = `tag ${res.order_record ? "tag-ok" : "tag-neutral"}`;
      if (res.owner_decision) {
        els.hitlCardContainer.innerHTML = `
          <div class="kv-row"><span class="kv-item"><span class="kv-label">Decision</span> <code>${escapeHtml(res.owner_decision.action)}</code></span></div>
          <div class="hitl-summary" dir="auto">${escapeHtml(res.customer_reply || "")}</div>
        `;
      } else {
        els.hitlCardContainer.innerHTML = '<div class="muted">No pending approval card on this thread.</div>';
      }
      return;
    }

    const card = res.approval_card;
    els.hitlCardContainer.classList.add("hitl-active");
    els.hitlStatusBadge.textContent = `AWAITING OWNER · ${card.approval_id}`;
    els.hitlStatusBadge.className = "tag tag-warn";

    const allergyHtml = card.allergy_banner ? `<div class="alert-banner banner-allergy" dir="auto">${escapeHtml(card.allergy_banner)}</div>` : "";
    const securityHtml = card.security_banner ? `<div class="alert-banner banner-security" dir="auto">${escapeHtml(card.security_banner)}</div>` : "";
    const defaultTotal = card.pricing ? Number(card.pricing.total_jod) : 0;
    const defaultDeposit = card.pricing ? Number(card.pricing.deposit_required_jod) : 0;
    const defaultSlot = card.oven_slot ? card.oven_slot.requested_slot_start : "";

    els.hitlCardContainer.innerHTML = `
      ${allergyHtml}
      ${securityHtml}
      <div class="kv-row">
        <span class="kv-item"><span class="kv-label">Type</span> <code>${escapeHtml(card.card_type)}</code></span>
        <span class="kv-item"><span class="kv-label">Ref</span> <code>${escapeHtml(card.approval_id)}</code></span>
      </div>
      <div class="hitl-summary" dir="auto">${escapeHtml(card.summary_ar)}</div>
      <div class="hitl-actions">
        <button id="hitlApproveBtn" class="btn btn-approve btn-sm" type="button">Approve &amp; Execute</button>
        <button id="hitlToggleEditBtn" class="btn btn-edit btn-sm" type="button">Edit</button>
        <button id="hitlRejectBtn" class="btn btn-reject btn-sm" type="button">Reject</button>
      </div>
      <div id="hitlEditDrawer" class="edit-drawer hidden">
        <label class="drawer-field">Total (JOD)<input id="editTotalInput" type="number" step="0.5" value="${escapeHtml(defaultTotal)}" /></label>
        <label class="drawer-field">Deposit (JOD)<input id="editDepositInput" type="number" step="0.5" value="${escapeHtml(defaultDeposit)}" /></label>
        <label class="drawer-field">Oven Slot (ISO)<input id="editSlotInput" type="text" value="${escapeHtml(defaultSlot)}" /></label>
        <label class="drawer-field">Owner Note<input id="editNotesInput" type="text" placeholder="Optional note..." /></label>
        <button id="hitlConfirmEditBtn" class="btn btn-primary btn-sm" style="grid-column: span 2;" type="button">Save &amp; Approve</button>
      </div>
      <div id="hitlRejectDrawer" class="reject-drawer hidden">
        <label class="drawer-field">Rejection Reason<input id="rejectReasonInput" type="text" value="Oven schedule full" /></label>
        <button id="hitlConfirmRejectBtn" class="btn btn-reject btn-sm" type="button">Confirm Rejection</button>
      </div>
    `;

    document.getElementById("hitlApproveBtn").onclick = () => submitHitl({ action: "approve" });
    document.getElementById("hitlToggleEditBtn").onclick = () => {
      document.getElementById("hitlRejectDrawer").classList.add("hidden");
      document.getElementById("hitlEditDrawer").classList.toggle("hidden");
    };
    document.getElementById("hitlRejectBtn").onclick = () => {
      document.getElementById("hitlEditDrawer").classList.add("hidden");
      document.getElementById("hitlRejectDrawer").classList.toggle("hidden");
    };
    document.getElementById("hitlConfirmRejectBtn").onclick = () => {
      const reason = document.getElementById("rejectReasonInput").value.trim() || "Rejected by owner";
      submitHitl({ action: "reject", owner_reason: reason });
    };
    document.getElementById("hitlConfirmEditBtn").onclick = () => {
      const total = parseFloat(document.getElementById("editTotalInput").value);
      const dep = parseFloat(document.getElementById("editDepositInput").value);
      const slot = document.getElementById("editSlotInput").value.trim() || null;
      const notes = document.getElementById("editNotesInput").value.trim() || null;
      submitHitl({
        action: "edit",
        edited_total_jod: Number.isFinite(total) ? total : null,
        edited_deposit_jod: Number.isFinite(dep) ? dep : null,
        edited_slot_start: slot,
        edited_notes: notes,
      });
    };
  }

  async function submitHitl(decision) {
    try {
      const res = await fetch("/api/hitl/resume", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ thread_id: currentThreadId, decision }),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || "HITL error");
      if (data.customer_reply) appendBubble("agent", data.customer_reply);
      renderTrace(data);
      showToast(`Owner decision applied: ${decision.action}`, decision.action === "reject" ? "warn" : "ok");
      await refreshHealth();
      await refreshRecords();
    } catch (err) {
      showToast("HITL execution failed: " + err.message, "err");
    }
  }

  async function sendConsoleMessage(text) {
    if (!text.trim()) return;
    appendBubble("user", text);
    showTypingIndicator();
    try {
      const res = await fetch("/api/console/message", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          thread_id: currentThreadId,
          customer_phone: els.phoneInput.value.trim() || "0790000010",
          customer_name: els.nameInput.value.trim() || "Customer",
          text: text,
        }),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || "Request failed");
      if (data.customer_reply) appendBubble("agent", data.customer_reply);
      else removeTypingIndicator();
      renderTrace(data);
      await refreshHealth();
      await refreshRecords();
    } catch (err) {
      appendBubble("agent", "Error: " + err.message);
    }
  }

  async function uploadAudioBlob(blob, filename, labelPrefix) {
    const audioUrl = URL.createObjectURL(blob);
    const empty = els.chatLog.querySelector(".empty-state");
    if (empty) empty.remove();
    const row = document.createElement("div");
    row.className = "msg-row msg-row-user";
    const meta = document.createElement("div");
    meta.className = "msg-meta";
    meta.textContent = els.nameInput.value.trim() || "Customer";
    const voiceBubble = document.createElement("div");
    voiceBubble.className = "bubble bubble-user";
    const statusDiv = document.createElement("div");
    statusDiv.textContent = labelPrefix;
    const audioEl = document.createElement("audio");
    audioEl.controls = true;
    audioEl.src = audioUrl;
    audioEl.style.maxWidth = "100%";
    audioEl.style.height = "30px";
    audioEl.style.marginTop = "6px";
    voiceBubble.appendChild(statusDiv);
    voiceBubble.appendChild(audioEl);
    row.appendChild(meta);
    row.appendChild(voiceBubble);
    els.chatLog.appendChild(row);
    els.chatLog.scrollTop = els.chatLog.scrollHeight;
    showTypingIndicator();

    const form = new FormData();
    form.append("audio_file", blob, filename);
    form.append("thread_id", currentThreadId);
    form.append("customer_phone", els.phoneInput.value.trim() || "0790000010");
    form.append("customer_name", els.nameInput.value.trim() || "Customer");
    if (els.sttProviderSelect) {
      form.append("stt_provider", els.sttProviderSelect.value);
    }

    const res = await fetch("/api/console/audio", { method: "POST", body: form });
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || `HTTP ${res.status}`);
    if (data.stt_result) {
      const prov = data.stt_result.provider || "stt";
      const txt = data.stt_result.transcript || "—";
      statusDiv.textContent = `[${prov}] "${txt}"`;
    }
    if (data.customer_reply) appendBubble("agent", data.customer_reply);
    else removeTypingIndicator();
    renderTrace(data);
    await refreshHealth();
    await refreshRecords();
  }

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
    await sendConsoleMessage(txt);
  });

  function encodeWav16kMono(audioBuffer) {
    const srcData = audioBuffer.getChannelData(0);
    const srcRate = audioBuffer.sampleRate;
    const dstRate = 16000;
    const ratio = srcRate / dstRate;
    const outLen = Math.max(1, Math.floor(srcData.length / ratio));
    const buffer = new ArrayBuffer(44 + outLen * 2);
    const view = new DataView(buffer);
    const writeStr = (off, str) => {
      for (let i = 0; i < str.length; i++) view.setUint8(off + i, str.charCodeAt(i));
    };
    writeStr(0, "RIFF");
    view.setUint32(4, 36 + outLen * 2, true);
    writeStr(8, "WAVE");
    writeStr(12, "fmt ");
    view.setUint32(16, 16, true);
    view.setUint16(20, 1, true);
    view.setUint16(22, 1, true);
    view.setUint32(24, dstRate, true);
    view.setUint32(28, dstRate * 2, true);
    view.setUint16(32, 2, true);
    view.setUint16(34, 16, true);
    writeStr(36, "data");
    view.setUint32(40, outLen * 2, true);
    let offset = 44;
    for (let i = 0; i < outLen; i++) {
      const sample = Math.max(-1, Math.min(1, srcData[Math.floor(i * ratio)] || 0));
      view.setInt16(offset, sample < 0 ? sample * 0x8000 : sample * 0x7fff, true);
      offset += 2;
    }
    return new Blob([buffer], { type: "audio/wav" });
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
      showToast("Microphone recording is unavailable in this browser context.", "err");
      return;
    }
    try {
      const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
      audioChunks = [];
      mediaRecorder = new MediaRecorder(stream);
      mediaRecorder.ondataavailable = (ev) => {
        if (ev.data && ev.data.size > 0) audioChunks.push(ev.data);
      };
      mediaRecorder.onstop = async () => {
        clearInterval(recTimer);
        els.recordMicBtn.classList.remove("btn-recording");
        els.recordMicBtn.disabled = true;
        els.recordMicBtn.textContent = "Transcribing...";
        stream.getTracks().forEach((t) => t.stop());

        try {
          const rawBlob = new Blob(audioChunks, { type: mediaRecorder.mimeType || "audio/webm" });
          let uploadBlob = rawBlob;
          let filename = "voice.webm";
          try {
            const arr = await rawBlob.arrayBuffer();
            const ctx = new (window.AudioContext || window.webkitAudioContext)();
            const decoded = await ctx.decodeAudioData(arr);
            uploadBlob = encodeWav16kMono(decoded);
            filename = "voice.wav";
            await ctx.close();
          } catch {
            // Keep raw webm blob if browser decodeAudioData is unavailable
          }
          await uploadAudioBlob(uploadBlob, filename, `Sending voice clip (${recSeconds}s)...`);
        } catch (err) {
          appendBubble("agent", "Audio upload error: " + err.message);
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
      showToast("Microphone access denied: " + err.message, "err");
    }
  });

  if (els.uploadAudioBtn && els.audioUploadInput) {
    els.uploadAudioBtn.addEventListener("click", () => els.audioUploadInput.click());
    els.audioUploadInput.addEventListener("change", async () => {
      const file = els.audioUploadInput.files && els.audioUploadInput.files[0];
      if (!file) return;
      try {
        await uploadAudioBlob(file, file.name || "upload.wav", `Uploading ${file.name}...`);
      } catch (err) {
        appendBubble("agent", "Upload error: " + err.message);
      } finally {
        els.audioUploadInput.value = "";
      }
    });
  }

  if (els.pauseToggleBtn) {
    els.pauseToggleBtn.addEventListener("click", async () => {
      const endpoint = systemPaused ? "/api/system/resume" : "/api/system/pause";
      await fetch(endpoint, { method: "POST" });
      await refreshHealth();
      showToast(systemPaused ? "Write operations paused (/pause)" : "Write operations resumed", systemPaused ? "warn" : "ok");
    });
  }

  if (els.pendingHitlSelect) {
    els.pendingHitlSelect.addEventListener("change", async () => {
      const selectedTid = els.pendingHitlSelect.value;
      if (!selectedTid) return;
      setThreadId(selectedTid);
      resetTraceBoxes();
      try {
        const res = await fetch(`/api/threads/${encodeURIComponent(selectedTid)}`);
        const data = await res.json();
        const st = data.state || {};
        renderTrace({ ...st, interrupted: Boolean(st.approval_card) });
      } catch {
        // Ignore fetch errors
      }
    });
  }

  els.newThreadBtn.addEventListener("click", () => {
    setThreadId(`console-${Date.now().toString(36)}`);
    els.chatLog.innerHTML = '<div class="empty-state">New thread ready. Send a message or select a scenario.</div>';
    els.quickFollowupBar.classList.add("hidden");
    els.invoiceLinkBox.classList.add("hidden");
    resetTraceBoxes();
    renderHitlCard({ interrupted: false });
  });

  els.quickAbdounBtn.addEventListener("click", () => {
    els.quickFollowupBar.classList.add("hidden");
    sendConsoleMessage("توصيل على عبدون");
  });
  els.quickPickupBtn.addEventListener("click", () => {
    els.quickFollowupBar.classList.add("hidden");
    sendConsoleMessage("استلام من المطبخ");
  });

  els.verifyAuditBtn.addEventListener("click", async () => {
    try {
      const res = await fetch("/api/audit-verify");
      const data = await res.json();
      showToast(
        `SHA-256 Ledger: ${data.valid ? "Valid" : "Invalid"} (${data.record_count} records)`,
        data.valid ? "ok" : "err"
      );
      await refreshHealth();
    } catch {
      showToast("Unable to verify audit ledger.", "err");
    }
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
      refreshRecords();
    });
  });

  document.querySelectorAll(".preset-chip").forEach((btn) => {
    btn.addEventListener("click", async () => {
      const key = btn.dataset.preset;
      const preset = presetsData[key];
      if (!preset) return;
      setThreadId(`preset-${key}-${Date.now().toString(36)}`);
      els.chatLog.innerHTML = "";
      els.quickFollowupBar.classList.add("hidden");
      els.invoiceLinkBox.classList.add("hidden");
      resetTraceBoxes();
      els.phoneInput.value = preset.phone;
      els.nameInput.value = preset.customer_name;
      await sendConsoleMessage(preset.text);
    });
  });

  async function init() {
    setThreadId(currentThreadId);
    try {
      const res = await fetch("/api/presets");
      const json = await res.json();
      presetsData = json.presets || {};
    } catch {
      presetsData = {};
    }
    await refreshHealth();
    await refreshRecords();
  }

  init();
})();
