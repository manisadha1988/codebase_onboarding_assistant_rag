// Minimal chat client. No build step, no framework.
// All server text is inserted with textContent, never innerHTML, so repository content
// (which may contain markup) cannot inject script into the page.
(() => {
  "use strict";

  const els = {
    messages: document.getElementById("messages"),
    form: document.getElementById("chat-form"),
    input: document.getElementById("question"),
    send: document.getElementById("send"),
    faqSelect: document.getElementById("faq-select"),
    repoSelect: document.getElementById("repo-select"),
  };

  let busy = false;

  function el(tag, className, text) {
    const node = document.createElement(tag);
    if (className) node.className = className;
    if (text !== undefined) node.textContent = text;
    return node;
  }

  function addMessage(role, text) {
    const bubble = el("div", `message ${role}`);
    bubble.appendChild(el("div", "message-text", text));
    els.messages.appendChild(bubble);
    els.messages.scrollTop = els.messages.scrollHeight;
    return bubble;
  }

  function addAnswer(data) {
    const bubble = addMessage("assistant", data.answer);
    const meta = el(
      "div",
      "meta",
      `${data.intent.replace("_", " ")} · ${data.latency_ms.toFixed(0)} ms` +
        (data.grounded ? "" : " · needs review")
    );
    bubble.appendChild(meta);

    if (data.sources && data.sources.length) {
      const list = el("ul", "sources");
      for (const source of data.sources) {
        const item = el("li");
        item.appendChild(el("code", null, `[${source.id}] ${source.path}:${source.start_line}-${source.end_line}`));
        list.appendChild(item);
      }
      bubble.appendChild(list);
    }
    els.messages.scrollTop = els.messages.scrollHeight;
  }

  function setBusy(state) {
    busy = state;
    els.send.disabled = state;
    els.faqSelect.disabled = state;
    els.input.disabled = state;
  }

  async function ask(question, faqId) {
    if (busy) return;
    const repoId = els.repoSelect.value;
    if (!repoId) {
      addMessage("error", "No indexed repository is available yet. Run ingestion first.");
      return;
    }
    addMessage("user", question);
    const thinking = addMessage("assistant pending", "Thinking…");
    setBusy(true);
    try {
      const body = { question, repo_id: repoId };
      if (faqId) body.faq_id = faqId;
      const response = await fetch("/api/chat", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(body),
      });
      const data = await response.json();
      thinking.remove();
      if (!response.ok) {
        const message = (data.error && data.error.message) || `Request failed (${response.status})`;
        addMessage("error", message);
      } else {
        addAnswer(data);
      }
    } catch (err) {
      thinking.remove();
      addMessage("error", "Network error. Check that the server is running.");
    } finally {
      setBusy(false);
      els.input.focus();
    }
  }

  async function loadFaqs() {
    try {
      const response = await fetch("/api/faqs");
      const data = await response.json();
      for (const faq of data.faqs) {
        const option = el("option", null, faq.question);
        option.value = faq.id;
        els.faqSelect.appendChild(option);
      }
    } catch (err) {
      els.faqSelect.disabled = true;
    }
  }

  async function loadRepos() {
    try {
      const response = await fetch("/api/repos");
      const data = await response.json();
      if (!data.repos.length) {
        els.repoSelect.appendChild(el("option", null, "No repositories indexed"));
        els.repoSelect.disabled = true;
        return;
      }
      for (const repo of data.repos) {
        const option = el("option", null, `${repo.repo_id} (${repo.files} files)`);
        option.value = repo.repo_id;
        if (repo.repo_id === data.default_repo) option.selected = true;
        els.repoSelect.appendChild(option);
      }
    } catch (err) {
      els.repoSelect.disabled = true;
    }
  }

  els.form.addEventListener("submit", (event) => {
    event.preventDefault();
    const question = els.input.value.trim();
    if (question.length < 3) return;
    els.input.value = "";
    ask(question, null);
  });

  // Picking a preloaded question sends it immediately and answers from the FAQ table.
  els.faqSelect.addEventListener("change", () => {
    const faqId = els.faqSelect.value;
    if (!faqId) return;
    const label = els.faqSelect.options[els.faqSelect.selectedIndex].textContent;
    els.faqSelect.value = "";
    ask(label, faqId);
  });

  loadRepos();
  loadFaqs();
})();
