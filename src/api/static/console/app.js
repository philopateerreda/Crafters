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
      toast.style.transform = "translateY(4px)";
      toast.style.transition = "opacity 0.2s ease, transform 0.2s ease";
      setTimeout(() => toast.remove(), 220);
    }, 3600);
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
    els.pathBadge.textContent = "جاهز";
    els.pathBadge.className = "badge badge-neutral";
    els.latencyBadge.textContent = "0 ms";
    els.sttBox.innerHTML = '<span class="muted">في انتظار رسالة أو تسجيل صوتي...</span>';
    els.s1Box.innerHTML = '<span class="muted">لا توجد بيانات تصنيف بعد.</span>';
    if (els.planBox) {
      els.planBox.innerHTML = '<span class="muted">لا توجد خطة تنفيذ نشطة بعد.</span>';
    }
    els.detBox.innerHTML =
      '<span class="muted">الأسعار، العربون، المخزون (BOM)، وسعة الفرن تحسب حتمياً هنا بدون أي صلاحية للـ LLM.</span>';
    if (els.evidenceBox) {
      els.evidenceBox.innerHTML =
        '<span class="muted">ستظهر هنا الحقائق الموثقة (fact_ledger)، فحص الجاهزية، وتقرير التحقق بعد التنفيذ.</span>';
    }
    els.stepsBox.innerHTML = '<span class="muted">لم يتم تنفيذ مسار بعد.</span>';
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
    const empty = els.chatLog.querySelector(".chat-empty");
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
    const empty = els.chatLog.querySelector(".chat-empty");
    if (empty) empty.remove();
    const div = document.createElement("div");
    div.className = `bubble ${sender === "user" ? "bubble-user" : "bubble-agent"}`;
    div.textContent = text;
    els.chatLog.appendChild(div);
    els.chatLog.scrollTop = els.chatLog.scrollHeight;
  }

  async function refreshHealth() {
    try {
      const res = await fetch("/health");
      const data = await res.json();
      const plannerTag = data.planner_mode ? ` | Planner: ${data.planner_mode}` : "";
      const modeTag = (data.strict_live_ai ? "Live AI" : data.system1_backend) + plannerTag;
      systemPaused = Boolean(data.system_paused);
      if (els.pauseToggleBtn) {
        els.pauseToggleBtn.textContent = systemPaused ? "▶️ استئناف الكتابة" : "⏸️ إيقاف الكتابة";
        els.pauseToggleBtn.className = `btn btn-sm ${systemPaused ? "btn-danger" : "btn-outline"}`;
      }
      els.healthBadge.textContent = systemPaused
        ? `النظام: متوقف مؤقتاً (/pause) (${modeTag})`
        : `النظام: متصل (${modeTag})`;
      els.healthBadge.className = `badge badge-dot ${systemPaused ? "badge-warn" : "badge-ok"}`;
      els.auditBadge.textContent = `سلسلة SHA-256: ${data.audit_chain_valid ? "سليمة ✅" : "خلل ❌"} (${data.audit_records})`;
      els.auditBadge.className = `badge ${data.audit_chain_valid ? "badge-ok" : "badge-err"}`;
      await refreshPendingSwitcher();
    } catch {
      els.healthBadge.textContent = "النظام: غير متصل";
      els.healthBadge.className = "badge badge-dot badge-err";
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
      const opts = ['<option value="">-- اختر بطاقة معلقة للعرض --</option>'].concat(
        items.map(
          (it) =>
            `<option value="${escapeHtml(it.thread_id)}"${
              it.thread_id === currentThreadId ? " selected" : ""
            }>${escapeHtml(it.approval_id)} | ${escapeHtml(it.thread_id)} (${escapeHtml(it.status)})</option>`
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
        els.recordsContent.innerHTML = '<div class="muted">لا توجد سجلات حالياً.</div>';
        return;
      }
      els.recordsContent.innerHTML = items
        .slice(0, 12)
        .map((it) => {
          if (activeTab === "orders") {
            const total = it.pricing ? `${Number(it.pricing.total_jod).toFixed(2)} د.أ` : "—";
            const invBtn = it.invoice_path
              ? ` | <a href="/api/invoices/${encodeURIComponent(it.order_id)}.pdf" target="_blank" rel="noopener">فاتورة PDF 📄</a>`
              : "";
            return `<div class="record-item"><strong>${escapeHtml(it.order_id)}</strong> — ${escapeHtml(it.customer_name)} (${escapeHtml(it.status)}) | ${escapeHtml(total)}${invBtn}</div>`;
          }
          if (activeTab === "calendar") {
            return `<div class="record-item"><strong>${escapeHtml(it.event_id)}</strong> — ${escapeHtml(it.summary)} | <code>${escapeHtml(it.slot_start)}</code> (${escapeHtml(it.required_oven_units)} وحدات فرن)</div>`;
          }
          if (activeTab === "telegram") {
            return `<div class="record-item"><strong>${escapeHtml(it.kind || "text")}</strong> → ${escapeHtml(it.chat_id)} [${escapeHtml(it.backend)}] <code>${escapeHtml(it.message_id)}</code></div>`;
          }
          if (activeTab === "effects") {
            return `<div class="record-item"><code>${escapeHtml(it.tool_name)}</code> [${escapeHtml(it.status)}] | <code>${escapeHtml(it.idempotency_key)}</code></div>`;
          }
          return `<div class="record-item"><strong>${escapeHtml(it.message_type)}</strong> → ${escapeHtml(it.to_phone)} [${escapeHtml(it.backend)}] <code>${escapeHtml(it.message_id)}</code></div>`;
        })
        .join("");
    } catch {
      els.recordsContent.innerHTML = '<div class="muted">تعذر تحميل السجلات.</div>';
    }
  }

  function renderTrace(res) {
    els.pathBadge.textContent = res.execution_path || res.status || "—";
    els.pathBadge.className = `badge ${res.interrupted ? "badge-warn" : "badge-info"}`;

    if (res.clarification_needed) {
      els.quickFollowupBar.classList.remove("hidden");
    } else {
      els.quickFollowupBar.classList.add("hidden");
    }

    if (res.stt_result) {
      const stt = res.stt_result;
      els.sttBox.innerHTML = `
        <div><strong>المزود:</strong> <code>${escapeHtml(stt.provider)}</code> | <strong>الثقة:</strong> ${(Number(stt.confidence || 0) * 100).toFixed(0)}%</div>
        <div><strong>النص:</strong> ${escapeHtml(stt.transcript || "—")}</div>
      `;
    } else {
      els.sttBox.innerHTML = '<span class="muted">رسالة نصية مباشرة (بدون STT).</span>';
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
              <span>${escapeHtml(k)}</span>
              <div class="prob-bar-bg"><div class="prob-bar-fill" style="width:${pct}%"></div></div>
              <span>${pct.toFixed(0)}%</span>
            </div>
          `;
        })
        .join("");
      els.s1Box.innerHTML = `
        <div><strong>Backend:</strong> <code>${escapeHtml(t.backend_used)}</code> | <strong>Intent:</strong> <code>${escapeHtml(t.intent)}</code> | <strong>Route:</strong> <code>${escapeHtml(p.route || "—")}</code></div>
        <div><strong>Conformal Set:</strong> ${escapeHtml(JSON.stringify(t.prediction_set || []))} | <strong>Allergy:</strong> ${p.allergy_flag ? "⚠️ نعم" : "لا"}</div>
        <div style="margin-top:7px">${bars}</div>
      `;
    } else {
      els.s1Box.innerHTML = '<span class="muted">لا توجد بيانات تصنيف.</span>';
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
          .join(" + ");
        const stepItems = plan.steps
          .map(
            (st) =>
              `<li><code>${escapeHtml(st.id)}</code>: <code>${escapeHtml(st.tool)}</code> — ${escapeHtml(st.why || "")}</li>`
          )
          .join("");
        els.planBox.innerHTML = `
          <div><strong>النمط:</strong> <code>${escapeHtml(res.planner_mode || plan.model_used || "deterministic")}</code> | <strong>المراحل:</strong> ${phases || "—"} | <strong>الإجراءات المقترحة:</strong> ${escapeHtml((plan.proposed_actions || []).length)}</div>
          ${stepItems ? `<ul>${stepItems}</ul>` : ""}
        `;
      } else {
        els.planBox.innerHTML = '<span class="muted">لم يُنشأ مخطط أدوات لهذه الخطوة.</span>';
      }
    }

    if (res.pricing || res.inventory_check || res.oven_slot) {
      const pr = res.pricing;
      const inv = res.inventory_check;
      const slot = res.oven_slot;
      const itemsHtml = (res.matched_lines || [])
        .map(
          (l) =>
            `<li>${escapeHtml(l.quantity)}x ${escapeHtml(l.name_ar)} — <strong>${Number(l.line_total_jod || 0).toFixed(2)} د.أ</strong>${l.custom_inscription ? ` (كتابة: ${escapeHtml(l.custom_inscription)})` : ""}</li>`
        )
        .join("");
      els.detBox.innerHTML = `
        ${itemsHtml ? `<ul>${itemsHtml}</ul>` : ""}
        ${pr ? `<div><strong>الإجمالي:</strong> ${Number(pr.total_jod).toFixed(2)} د.أ (توصيل: ${Number(pr.delivery_fee_jod).toFixed(2)} د.أ) | <strong>العربون:</strong> ${Number(pr.deposit_required_jod).toFixed(2)} د.أ | <strong>خصم LLM:</strong> ${Number(pr.discount_applied_jod).toFixed(2)} د.أ</div>` : ""}
        ${inv ? `<div><strong>المخزون (BOM):</strong> ${inv.sufficient ? "✅ متوفر" : `⚠️ نقص ${escapeHtml((inv.shortages || []).length)} مواد`}</div>` : ""}
        ${slot ? `<div><strong>سعة الفرن:</strong> ${slot.available ? "✅ متاح" : `⚠️ تعارض (${escapeHtml(slot.conflict_reason)})`} | <code>${escapeHtml(slot.requested_slot_start)}</code></div>` : ""}
      `;
    } else if (res.execution_path === "FAST_INQUIRY") {
      els.detBox.innerHTML = '<div class="badge badge-ok">مسار الاستفسار السريع — قراءة فقط من الكتالوج (بدون محرك أو HITL)</div>';
    } else {
      els.detBox.innerHTML = '<span class="muted">بانتظار استكمال تفاصيل الطلب لتشغيل المحرك الحتمي.</span>';
    }

    if (els.evidenceBox) {
      const ev = res.evidence_bundle;
      const dry = res.dry_run_report;
      const ver = res.verification_report;
      if (ev || dry || ver) {
        const evFacts = ev && Array.isArray(ev.evidence) ? ev.evidence : [];
        const evHtml = ev
          ? `<div><strong>الأدلة (${escapeHtml(evFacts.length)} حقيقة موثقة):</strong> <code>${escapeHtml(ev.plan_id || "—")}</code></div>`
          : "";
        const dryHtml = dry
          ? `<div><strong>فحص الجاهزية (DryRun):</strong> ${dry.passed ? "✅ جاهز" : `❌ ${escapeHtml((dry.errors || []).join("، "))}`}</div>`
          : "";
        const verHtml = ver
          ? `<div><strong>التحقق بعد التنفيذ:</strong> ${ver.verified ? "✅ مطابق" : `⚠️ فروقات (${escapeHtml((ver.failures || []).join("، "))})`}</div>`
          : "";
        els.evidenceBox.innerHTML = `${evHtml}${dryHtml}${verHtml}`;
      } else {
        els.evidenceBox.innerHTML = '<span class="muted">لا توجد حزمة أدلة في هذه الخطوة.</span>';
      }
    }

    const stepsHtml = (res.trace_events || []).map((e) => `<code>${escapeHtml(e.step)}</code>`).join(" ← ");
    const lastHash = (res.audit_hashes || []).slice(-1)[0] || "—";
    els.stepsBox.innerHTML = `
      <div>${stepsHtml || "—"}</div>
      <div style="margin-top:6px"><strong>آخر بصمة SHA-256:</strong> <code>${escapeHtml(lastHash.slice(0, 24))}...</code></div>
    `;

    renderHitlCard(res);

    const safePdf = res.invoice_result ? safePdfPath(res.invoice_result.pdf_url) : null;
    if (safePdf) {
      els.invoiceLinkBox.classList.remove("hidden");
      els.invoiceLinkBox.innerHTML = `
        <span>✅ تم إصدار الفاتورة العربية (${escapeHtml(res.invoice_result.file_size_bytes)} بايت)</span>
        <a class="btn btn-sm btn-primary" href="${escapeHtml(safePdf)}" target="_blank" rel="noopener">فتح فاتورة PDF 📄</a>
      `;
    } else {
      els.invoiceLinkBox.classList.add("hidden");
    }
  }

  function renderHitlCard(res) {
    if (!res.interrupted || !res.approval_card) {
      els.hitlCardContainer.classList.remove("hitl-active");
      els.hitlStatusBadge.textContent = res.order_record ? "معتمد ومنفذ ✅" : "لا يوجد انتظار";
      els.hitlStatusBadge.className = `badge ${res.order_record ? "badge-ok" : "badge-neutral"}`;
      if (res.owner_decision) {
        els.hitlCardContainer.innerHTML = `
          <div><strong>قرار المالك:</strong> <code>${escapeHtml(res.owner_decision.action)}</code></div>
          <div class="hitl-summary-box">${escapeHtml(res.customer_reply || "")}</div>
        `;
      } else {
        els.hitlCardContainer.innerHTML = '<div class="muted">لا توجد بطاقة موافقة معلقة على هذه المحادثة.</div>';
      }
      return;
    }

    const card = res.approval_card;
    els.hitlCardContainer.classList.add("hitl-active");
    els.hitlStatusBadge.textContent = `بانتظار المالك (${card.approval_id}) ⏸️`;
    els.hitlStatusBadge.className = "badge badge-warn";

    const allergyHtml = card.allergy_banner ? `<div class="banner-allergy">${escapeHtml(card.allergy_banner)}</div>` : "";
    const securityHtml = card.security_banner ? `<div class="banner-security">${escapeHtml(card.security_banner)}</div>` : "";
    const defaultTotal = card.pricing ? Number(card.pricing.total_jod) : 0;
    const defaultDeposit = card.pricing ? Number(card.pricing.deposit_required_jod) : 0;
    const defaultSlot = card.oven_slot ? card.oven_slot.requested_slot_start : "";

    els.hitlCardContainer.innerHTML = `
      ${allergyHtml}
      ${securityHtml}
      <div><strong>نوع البطاقة:</strong> <code>${escapeHtml(card.card_type)}</code> | <strong>المرجع:</strong> <code>${escapeHtml(card.approval_id)}</code></div>
      <div class="hitl-summary-box">${escapeHtml(card.summary_ar)}</div>
      <div class="hitl-actions">
        <button id="hitlApproveBtn" class="btn btn-accent" type="button">اعتماد وتنفيذ ✅</button>
        <button id="hitlToggleEditBtn" class="btn btn-secondary" type="button">تعديل واعتماد ✏️</button>
        <button id="hitlRejectBtn" class="btn btn-danger" type="button">رفض ❌</button>
      </div>
      <div id="hitlEditDrawer" class="edit-drawer hidden">
        <label>المجموع النهائي (د.أ): <input id="editTotalInput" type="number" step="0.5" value="${escapeHtml(defaultTotal)}" /></label>
        <label>العربون (د.أ): <input id="editDepositInput" type="number" step="0.5" value="${escapeHtml(defaultDeposit)}" /></label>
        <label>موعد الفرن (ISO): <input id="editSlotInput" type="text" dir="ltr" value="${escapeHtml(defaultSlot)}" /></label>
        <label>ملاحظة المالك: <input id="editNotesInput" type="text" placeholder="تعديل من المالك..." /></label>
        <button id="hitlConfirmEditBtn" class="btn btn-primary" style="grid-column: span 2;" type="button">حفظ التعديل والاعتماد ✅</button>
      </div>
      <div id="hitlRejectDrawer" class="reject-drawer hidden">
        <label>سبب الرفض (اختياري): <input id="rejectReasonInput" type="text" value="انشغال جدول الفرن" /></label>
        <button id="hitlConfirmRejectBtn" class="btn btn-danger" type="button">تأكيد الرفض ❌</button>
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
      const reason = document.getElementById("rejectReasonInput").value.trim() || "رفض من المالك";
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
      showToast(`تم تنفيذ قرار المالك: ${decision.action}`, decision.action === "reject" ? "warn" : "ok");
      await refreshHealth();
      await refreshRecords();
    } catch (err) {
      showToast("خطأ أثناء تنفيذ قرار المالك: " + err.message, "err");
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
          customer_name: els.nameInput.value.trim() || "عميل",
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
      appendBubble("agent", "⚠️ خطأ: " + err.message);
    }
  }

  async function uploadAudioBlob(blob, filename, labelPrefix) {
    const audioUrl = URL.createObjectURL(blob);
    const empty = els.chatLog.querySelector(".chat-empty");
    if (empty) empty.remove();
    const voiceBubble = document.createElement("div");
    voiceBubble.className = "bubble bubble-user";
    const statusDiv = document.createElement("div");
    statusDiv.textContent = labelPrefix;
    const audioEl = document.createElement("audio");
    audioEl.controls = true;
    audioEl.src = audioUrl;
    audioEl.style.maxWidth = "100%";
    audioEl.style.height = "32px";
    audioEl.style.marginTop = "6px";
    voiceBubble.appendChild(statusDiv);
    voiceBubble.appendChild(audioEl);
    els.chatLog.appendChild(voiceBubble);
    els.chatLog.scrollTop = els.chatLog.scrollHeight;
    showTypingIndicator();

    const form = new FormData();
    form.append("audio_file", blob, filename);
    form.append("thread_id", currentThreadId);
    form.append("customer_phone", els.phoneInput.value.trim() || "0790000010");
    form.append("customer_name", els.nameInput.value.trim() || "عميل");
    if (els.sttProviderSelect) {
      form.append("stt_provider", els.sttProviderSelect.value);
    }

    const res = await fetch("/api/console/audio", { method: "POST", body: form });
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || `HTTP ${res.status}`);
    if (data.stt_result) {
      const prov = data.stt_result.provider || "stt";
      const txt = data.stt_result.transcript || "—";
      statusDiv.textContent = `🎙️ [${prov}]: "${txt}"`;
    }
    if (data.customer_reply) appendBubble("agent", data.customer_reply);
    else removeTypingIndicator();
    renderTrace(data);
    await refreshHealth();
    await refreshRecords();
  }

  // Enter sends message immediately; Shift+Enter inserts newline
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

  // Encode an AudioBuffer into 16kHz mono 16-bit PCM WAV for universal STT compatibility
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
      showToast("متصفحك لا يدعم التسجيل من الميكروفون على هذا الرابط.", "err");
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
        els.recordMicBtn.textContent = "⏳ جاري تحويل الصوت وإرساله...";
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
          await uploadAudioBlob(
            uploadBlob,
            filename,
            `🎙️ جاري إرسال الملف الصوتي (${recSeconds}ث)...`
          );
        } catch (err) {
          appendBubble("agent", "⚠️ تعذر إرسال الصوت: " + err.message);
        } finally {
          els.recordMicBtn.disabled = false;
          els.recordMicBtn.textContent = "🎙️ اضغط للتسجيل الصوتي";
        }
      };

      recSeconds = 0;
      mediaRecorder.start();
      els.recordMicBtn.classList.add("btn-recording");
      els.recordMicBtn.textContent = "🔴 جاري التسجيل... اضغط للإرسال (0s)";
      recTimer = setInterval(() => {
        recSeconds += 1;
        els.recordMicBtn.textContent = `🔴 جاري التسجيل... اضغط للإرسال (${recSeconds}s)`;
      }, 1000);
    } catch (err) {
      showToast("تعذر فتح الميكروفون: " + err.message, "err");
    }
  });

  if (els.uploadAudioBtn && els.audioUploadInput) {
    els.uploadAudioBtn.addEventListener("click", () => els.audioUploadInput.click());
    els.audioUploadInput.addEventListener("change", async () => {
      const file = els.audioUploadInput.files && els.audioUploadInput.files[0];
      if (!file) return;
      try {
        await uploadAudioBlob(file, file.name || "upload.wav", `📎 جاري إرسال: ${file.name}`);
      } catch (err) {
        appendBubble("agent", "⚠️ تعذر رفع الملف الصوتي: " + err.message);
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
      showToast(systemPaused ? "تم إيقاف الكتابة مؤقتاً (/pause)" : "تم استئناف الكتابة", systemPaused ? "warn" : "ok");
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
    els.chatLog.innerHTML = '<div class="chat-empty">محادثة جديدة جاهزة.</div>';
    els.quickFollowupBar.classList.add("hidden");
    els.invoiceLinkBox.classList.add("hidden");
    resetTraceBoxes();
    renderHitlCard({ interrupted: false });
  });

  els.quickAbdounBtn.addEventListener("click", () => sendConsoleMessage("توصيل على عبدون"));
  els.quickPickupBtn.addEventListener("click", () => sendConsoleMessage("استلام من المطبخ"));

  els.verifyAuditBtn.addEventListener("click", async () => {
    try {
      const res = await fetch("/api/audit-verify");
      const data = await res.json();
      showToast(
        `سلسلة SHA-256: ${data.valid ? "سليمة ✅" : "غير صالحة ❌"} | السجلات: ${data.record_count}`,
        data.valid ? "ok" : "err"
      );
      await refreshHealth();
    } catch {
      showToast("تعذر فحص سلسلة التدقيق حالياً.", "err");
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

  document.querySelectorAll(".preset-btn").forEach((btn) => {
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
