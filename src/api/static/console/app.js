(() => {
  let currentThreadId = `console-${Date.now().toString(36)}`;
  let presetsData = {};
  let activeTab = "orders";
  let lastState = null;

  const els = {
    threadIdDisplay: document.getElementById("threadIdDisplay"),
    phoneInput: document.getElementById("phoneInput"),
    nameInput: document.getElementById("nameInput"),
    chatLog: document.getElementById("chatLog"),
    messageForm: document.getElementById("messageForm"),
    messageInput: document.getElementById("messageInput"),
    recordMicBtn: document.getElementById("recordMicBtn"),
    sttProviderSelect: document.getElementById("sttProviderSelect"),
    newThreadBtn: document.getElementById("newThreadBtn"),
    quickFollowupBar: document.getElementById("quickFollowupBar"),
    quickAbdounBtn: document.getElementById("quickAbdounBtn"),
    quickPickupBtn: document.getElementById("quickPickupBtn"),
    healthBadge: document.getElementById("healthBadge"),
    auditBadge: document.getElementById("auditBadge"),
    verifyAuditBtn: document.getElementById("verifyAuditBtn"),
    pathBadge: document.getElementById("pathBadge"),
    latencyBadge: document.getElementById("latencyBadge"),
    sttBox: document.getElementById("sttBox"),
    s1Box: document.getElementById("s1Box"),
    detBox: document.getElementById("detBox"),
    stepsBox: document.getElementById("stepsBox"),
    hitlStatusBadge: document.getElementById("hitlStatusBadge"),
    hitlCardContainer: document.getElementById("hitlCardContainer"),
    invoiceLinkBox: document.getElementById("invoiceLinkBox"),
    recordsContent: document.getElementById("recordsContent"),
  };

  function setThreadId(newId) {
    currentThreadId = newId;
    els.threadIdDisplay.textContent = currentThreadId;
  }

  function appendBubble(sender, text) {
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
      const modeTag = data.strict_live_ai ? "Live AI" : data.system1_backend;
      els.healthBadge.textContent = `النظام: متصل (${modeTag})`;
      els.healthBadge.className = "badge badge-ok";
      els.auditBadge.textContent = `سلسلة SHA-256: ${data.audit_chain_valid ? "سليمة ✅" : "خلل ❌"} (${data.audit_records})`;
      els.auditBadge.className = `badge ${data.audit_chain_valid ? "badge-ok" : "badge-err"}`;
    } catch {
      els.healthBadge.textContent = "النظام: غير متصل";
      els.healthBadge.className = "badge badge-err";
    }
  }

  async function refreshRecords() {
    const urlMap = {
      orders: "/api/orders",
      calendar: "/api/calendar",
      outbox: "/api/outbox",
    };
    try {
      const res = await fetch(urlMap[activeTab]);
      const items = await res.json();
      if (!items.length) {
        els.recordsContent.innerHTML = '<div class="muted">لا توجد سجلات حالياً.</div>';
        return;
      }
      els.recordsContent.innerHTML = items.slice(0, 10).map((it) => {
        if (activeTab === "orders") {
          const total = it.pricing ? `${Number(it.pricing.total_jod).toFixed(2)} د.أ` : "—";
          const invBtn = it.invoice_path
            ? ` | <a href="/api/invoices/${encodeURIComponent(it.order_id)}.pdf" target="_blank">فاتورة PDF</a>`
            : "";
          return `<div class="record-item"><strong>${it.order_id}</strong> — ${it.customer_name} (${it.status}) | ${total}${invBtn}</div>`;
        }
        if (activeTab === "calendar") {
          return `<div class="record-item"><strong>${it.event_id}</strong> — ${it.summary} | <code>${it.slot_start}</code> (${it.required_oven_units} وحدات فرن)</div>`;
        }
        return `<div class="record-item"><strong>${it.message_type}</strong> → ${it.to_phone} [${it.backend}] <code>${it.message_id}</code></div>`;
      }).join("");
    } catch {
      els.recordsContent.innerHTML = '<div class="muted">تعذر تحميل السجلات.</div>';
    }
  }

  function renderTrace(res) {
    lastState = res;
    els.pathBadge.textContent = res.execution_path || res.status;
    els.pathBadge.className = `badge ${res.interrupted ? "badge-warn" : "badge-info"}`;

    if (res.clarification_needed) {
      els.quickFollowupBar.classList.remove("hidden");
    } else {
      els.quickFollowupBar.classList.add("hidden");
    }

    if (res.stt_result) {
      const stt = res.stt_result;
      els.sttBox.innerHTML = `
        <div><strong>المزود:</strong> <code>${stt.provider}</code> | <strong>الثقة:</strong> ${(stt.confidence * 100).toFixed(0)}%</div>
        <div><strong>النص:</strong> ${stt.transcript || "—"}</div>
      `;
    }

    if (res.triage_result) {
      const t = res.triage_result;
      const p = res.policy_decision || {};
      els.latencyBadge.textContent = `${Number(t.latency_ms).toFixed(2)} ms`;
      const sorted = Object.entries(t.intent_probs || {}).sort((a, b) => b[1] - a[1]).slice(0, 4);
      const bars = sorted.map(([k, v]) => `
        <div class="prob-row">
          <span>${k}</span>
          <div class="prob-bar-bg"><div class="prob-bar-fill" style="width:${Math.min(100, v * 100)}%"></div></div>
          <span>${(v * 100).toFixed(0)}%</span>
        </div>
      `).join("");
      els.s1Box.innerHTML = `
        <div><strong>Backend:</strong> <code>${t.backend_used}</code> | <strong>Intent:</strong> <code>${t.intent}</code> | <strong>Route:</strong> <code>${p.route || "—"}</code></div>
        <div><strong>Conformal Set:</strong> ${JSON.stringify(t.prediction_set)} | <strong>Allergy:</strong> ${p.allergy_flag ? "⚠️ نعم" : "لا"}</div>
        <div style="margin-top:6px">${bars}</div>
      `;
    }

    if (res.pricing || res.inventory_check || res.oven_slot) {
      const pr = res.pricing;
      const inv = res.inventory_check;
      const slot = res.oven_slot;
      const itemsHtml = (res.matched_lines || []).map((l) =>
        `<li>${l.quantity}x ${l.name_ar} — <strong>${Number(l.line_total_jod).toFixed(2)} د.أ</strong>${l.custom_inscription ? ` (كتابة: ${l.custom_inscription})` : ""}</li>`
      ).join("");
      els.detBox.innerHTML = `
        ${itemsHtml ? `<ul style="margin:0 0 6px;padding-right:18px">${itemsHtml}</ul>` : ""}
        ${pr ? `<div><strong>الإجمالي:</strong> ${pr.total_jod.toFixed(2)} د.أ (توصيل: ${pr.delivery_fee_jod.toFixed(2)} د.أ) | <strong>العربون:</strong> ${pr.deposit_required_jod.toFixed(2)} د.أ | <strong>خصم LLM:</strong> ${pr.discount_applied_jod.toFixed(2)} د.أ</div>` : ""}
        ${inv ? `<div><strong>المخزون (BOM):</strong> ${inv.sufficient ? "✅ متوفر" : `⚠️ نقص ${inv.shortages.length} مواد`}</div>` : ""}
        ${slot ? `<div><strong>سعة الفرن:</strong> ${slot.available ? "✅ متاح" : `⚠️ تعارض (${slot.conflict_reason})`} | <code>${slot.requested_slot_start}</code></div>` : ""}
      `;
    } else if (res.execution_path === "FAST_INQUIRY") {
      els.detBox.innerHTML = '<div class="badge badge-ok">مسار الاستفسار السريع — قراءة فقط من الكتالوج (بدون محرك أو HITL)</div>';
    }

    const stepsHtml = (res.trace_events || []).map((e) => `<code>${e.step}</code>`).join(" → ");
    const lastHash = (res.audit_hashes || []).slice(-1)[0] || "—";
    els.stepsBox.innerHTML = `
      <div>${stepsHtml || "—"}</div>
      <div style="margin-top:6px"><strong>آخر بصمة SHA-256:</strong> <code>${lastHash.slice(0, 24)}...</code></div>
    `;

    renderHitlCard(res);

    if (res.invoice_result && res.invoice_result.pdf_url) {
      els.invoiceLinkBox.classList.remove("hidden");
      els.invoiceLinkBox.innerHTML = `
        <span>✅ تم إصدار الفاتورة العربية (${res.invoice_result.file_size_bytes} بايت)</span>
        <a class="btn btn-sm btn-primary" href="${res.invoice_result.pdf_url}" target="_blank">فتح فاتورة PDF 📄</a>
      `;
    } else {
      els.invoiceLinkBox.classList.add("hidden");
    }
  }

  function renderHitlCard(res) {
    if (!res.interrupted || !res.approval_card) {
      els.hitlStatusBadge.textContent = res.order_record ? "معتمد ومنفذ ✅" : "لا يوجد انتظار";
      els.hitlStatusBadge.className = `badge ${res.order_record ? "badge-ok" : "badge-neutral"}`;
      if (res.owner_decision) {
        els.hitlCardContainer.innerHTML = `
          <div><strong>قرار المالك:</strong> <code>${res.owner_decision.action}</code></div>
          <div>${res.customer_reply || ""}</div>
        `;
      } else {
        els.hitlCardContainer.innerHTML = '<div class="muted">لا توجد بطاقة موافقة معلقة على هذه المحادثة.</div>';
      }
      return;
    }

    const card = res.approval_card;
    els.hitlStatusBadge.textContent = `بانتظار المالك (${card.approval_id}) ⏸️`;
    els.hitlStatusBadge.className = "badge badge-warn";

    const allergyHtml = card.allergy_banner ? `<div class="banner-allergy">${card.allergy_banner}</div>` : "";
    const securityHtml = card.security_banner ? `<div class="banner-security">${card.security_banner}</div>` : "";
    const defaultTotal = card.pricing ? card.pricing.total_jod : 0;
    const defaultDeposit = card.pricing ? card.pricing.deposit_required_jod : 0;
    const defaultSlot = card.oven_slot ? card.oven_slot.requested_slot_start : "";

    els.hitlCardContainer.innerHTML = `
      ${allergyHtml}
      ${securityHtml}
      <div><strong>نوع البطاقة:</strong> <code>${card.card_type}</code> | <strong>المرجع:</strong> <code>${card.approval_id}</code></div>
      <div style="white-space:pre-wrap; margin-top:6px;">${card.summary_ar}</div>
      <div class="hitl-actions">
        <button id="hitlApproveBtn" class="btn btn-accent" type="button">اعتماد وتنفيذ ✅</button>
        <button id="hitlToggleEditBtn" class="btn btn-secondary" type="button">تعديل واعتماد ✏️</button>
        <button id="hitlRejectBtn" class="btn btn-danger" type="button">رفض ❌</button>
      </div>
      <div id="hitlEditDrawer" class="edit-drawer hidden">
        <label>المجموع النهائي (د.أ): <input id="editTotalInput" type="number" step="0.5" value="${defaultTotal}" /></label>
        <label>العربون (د.أ): <input id="editDepositInput" type="number" step="0.5" value="${defaultDeposit}" /></label>
        <label>موعد الفرن (ISO): <input id="editSlotInput" type="text" value="${defaultSlot}" /></label>
        <label>ملاحظة المالك: <input id="editNotesInput" type="text" placeholder="تعديل من المالك..." /></label>
        <button id="hitlConfirmEditBtn" class="btn btn-primary" style="grid-column: span 2;" type="button">حفظ التعديل والاعتماد ✅</button>
      </div>
    `;

    document.getElementById("hitlApproveBtn").onclick = () => submitHitl({ action: "approve" });
    document.getElementById("hitlRejectBtn").onclick = () => {
      const reason = prompt("سبب الرفض (اختياري):", "انشغال جدول الفرن") || "رفض من المالك";
      submitHitl({ action: "reject", owner_reason: reason });
    };
    document.getElementById("hitlToggleEditBtn").onclick = () => {
      document.getElementById("hitlEditDrawer").classList.toggle("hidden");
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
      await refreshHealth();
      await refreshRecords();
    } catch (err) {
      alert("خطأ أثناء تنفيذ قرار المالك: " + err.message);
    }
  }

  async function sendConsoleMessage(text) {
    if (!text.trim()) return;
    appendBubble("user", text);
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
      renderTrace(data);
      await refreshHealth();
      await refreshRecords();
    } catch (err) {
      appendBubble("agent", "⚠️ خطأ: " + err.message);
    }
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
      alert("متصفحك لا يدعم التسجيل من الميكروفون على هذا الرابط.");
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

          const audioUrl = URL.createObjectURL(uploadBlob);
          const empty = els.chatLog.querySelector(".chat-empty");
          if (empty) empty.remove();
          const voiceBubble = document.createElement("div");
          voiceBubble.className = "bubble bubble-user";
          voiceBubble.innerHTML = `
            <div>🎙️ جاري إرسال الملف الصوتي (${recSeconds}ث) إلى ElevenLabs + Gemini Audio...</div>
            <audio controls src="${audioUrl}" style="max-width:100%;height:32px;margin-top:6px;"></audio>
          `;
          els.chatLog.appendChild(voiceBubble);
          els.chatLog.scrollTop = els.chatLog.scrollHeight;

          const form = new FormData();
          form.append("audio_file", uploadBlob, filename);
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
            const labelEl = voiceBubble.querySelector("div");
            if (labelEl) {
              const prov = data.stt_result.provider || "stt";
              const txt = data.stt_result.transcript || "—";
              labelEl.textContent = `🎙️ [${prov}]: "${txt}"`;
            }
          }
          if (data.customer_reply) appendBubble("agent", data.customer_reply);
          renderTrace(data);
          await refreshHealth();
          await refreshRecords();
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
      alert("تعذر فتح الميكروفون (تأكد من السماح للموقع باستخدام المايك في Chrome): " + err.message);
    }
  });

  els.newThreadBtn.addEventListener("click", () => {
    setThreadId(`console-${Date.now().toString(36)}`);
    els.chatLog.innerHTML = '<div class="chat-empty">محادثة جديدة جاهزة.</div>';
    els.quickFollowupBar.classList.add("hidden");
    els.invoiceLinkBox.classList.add("hidden");
    renderHitlCard({ interrupted: false });
  });

  els.quickAbdounBtn.addEventListener("click", () => sendConsoleMessage("توصيل على عبدون"));
  els.quickPickupBtn.addEventListener("click", () => sendConsoleMessage("استلام من المطبخ"));

  els.verifyAuditBtn.addEventListener("click", async () => {
    const res = await fetch("/api/audit-verify");
    const data = await res.json();
    alert(`SHA-256 Ledger Valid: ${data.valid} | Records: ${data.record_count}`);
    await refreshHealth();
  });

  document.querySelectorAll(".tab-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll(".tab-btn").forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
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
