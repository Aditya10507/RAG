/* ============================================================
   FILE: Frontend/chat-widget.js
   PURPOSE: Self-contained floating chat widget with IndexedDB 
            history and typewriter effect.
   UPDATED: Pointed to live Render API & verified payload format
   ============================================================ */

/* ------------------------------------------------------------
   PART 1 — CONFIG
   ------------------------------------------------------------ */
const DEFAULTS = {
    // ✅ UPDATED: Live Render deployment URL
    API_BASE:  "https://rag-assistant-x462.onrender.com",
    CANDIDATE: "Aditya Singh",
    WELCOME:   "Hi! I'm Aditya Singh's automated assistant. Ask me about his skills, projects, or education.",
};

const CONFIG = Object.assign({}, DEFAULTS, window.RAG_CHAT_CONFIG || {});

/* ------------------------------------------------------------
   PART 2 — HELPERS
   ------------------------------------------------------------ */
function escapeHtml(str) {
    return String(str).replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;");
}

function renderRichText(text) {
    let html = escapeHtml(text);
    html = html.replace(/\*\*(.+?)\*\*/g, "<strong>$1</strong>");
    html = html.replace(/\n/g, "<br>");
    return html;
}

function el(tag, className, opts) {
    const node = document.createElement(tag);
    if (className) node.className = className;
    if (opts && opts.text !== undefined) node.textContent = opts.text;
    if (opts && opts.html !== undefined) node.innerHTML = opts.html;
    if (opts && opts.attrs) {
        for (const k in opts.attrs) node.setAttribute(k, opts.attrs[k]);
    }
    return node;
}

// HTML-aware typewriter effect
function typeWriter(element, html, speed = 15) {
    let i = 0;
    element.innerHTML = "";
    function type() {
        if (i < html.length) {
            // If we hit a tag, add it instantly to avoid breaking HTML
            if (html.charAt(i) === '<') {
                let tag = '';
                while (html.charAt(i) !== '>' && i < html.length) {
                    tag += html.charAt(i);
                    i++;
                }
                element.innerHTML += tag + '>';
                i++;
            } else {
                element.innerHTML += html.charAt(i);
                i++;
            }
            // Scroll down as we type
            const msgContainer = element.closest('.ragw-messages');
            if (msgContainer) msgContainer.scrollTop = msgContainer.scrollHeight;
            setTimeout(type, speed);
        }
    }
    type();
}

/* ------------------------------------------------------------
   PART 3 — INDEXEDDB (Local Chat History)
   ------------------------------------------------------------ */
const DB_NAME = 'RAGChatDB';
const STORE_NAME = 'messages';
let db;

function openDB() {
    return new Promise((resolve, reject) => {
        const request = indexedDB.open(DB_NAME, 1);
        request.onupgradeneeded = (e) => {
            db = e.target.result;
            if (!db.objectStoreNames.contains(STORE_NAME)) {
                db.createObjectStore(STORE_NAME, { keyPath: 'id', autoIncrement: true });
            }
        };
        request.onsuccess = (e) => { db = e.target.result; resolve(db); };
        request.onerror = (e) => reject(e);
    });
}

function saveMessage(msg) {
    if (!db) return;
    const tx = db.transaction(STORE_NAME, 'readwrite');
    tx.objectStore(STORE_NAME).add(msg);
}

function loadMessages() {
    return new Promise((resolve) => {
        if (!db) return resolve([]);
        const tx = db.transaction(STORE_NAME, 'readonly');
        const request = tx.objectStore(STORE_NAME).getAll();
        request.onsuccess = () => resolve(request.result || []);
        request.onerror = () => resolve([]);
    });
}

/* ------------------------------------------------------------
   PART 4 — BUILD WIDGET DOM
   ------------------------------------------------------------ */
function buildWidget() {
    const launcher = el("button", "ragw-launcher", {
        text: "\u{1F4AC}",
        attrs: { "aria-label": "Open assistant chat", type: "button" },
    });

    const panel = el("div", "ragw-panel", {
        attrs: { role: "dialog", "aria-label": "Assistant chat", "aria-modal": "false" },
    });

    const header = el("div", "ragw-header");
    const headText = el("div");
    headText.appendChild(el("h2", "ragw-header-title", { text: CONFIG.CANDIDATE + "'s Assistant" }));
    headText.appendChild(el("p",  "ragw-header-sub",   { text: "AI assistant \u00B7 answers on his behalf" }));
    const closeBtn = el("button", "ragw-close", { text: "\u00D7", attrs: { "aria-label": "Close chat", type: "button" } });
    header.appendChild(headText);
    header.appendChild(closeBtn);

    const messages = el("div", "ragw-messages", { attrs: { "aria-live": "polite" } });

    const inputRow = el("div", "ragw-input-row");
    const input = el("textarea", "ragw-input", {
        attrs: { rows: "1", placeholder: "Type your question...", "aria-label": "Your message" },
    });
    const sendBtn = el("button", "ragw-send", { text: "Send", attrs: { type: "button" } });
    inputRow.appendChild(input);
    inputRow.appendChild(sendBtn);

    const footer = el("div", "ragw-footer", {
        text: "Automated assistant \u2014 conversations are reviewed by " + CONFIG.CANDIDATE + ".",
    });

    panel.appendChild(header);
    panel.appendChild(messages);
    panel.appendChild(inputRow);
    panel.appendChild(footer);

    document.body.appendChild(launcher);
    document.body.appendChild(panel);

    return { launcher, panel, closeBtn, messages, input, sendBtn };
}

/* ------------------------------------------------------------
   PART 5 — RENDERING
   ------------------------------------------------------------ */
function addBubble(ctx, role, text, sources, usedGithub, skipSave = false) {
    const row = el("div", "ragw-row ragw-" + role);
    const bubble = el("div", "ragw-bubble");

    if (role === "bot") {
        const richHtml = renderRichText(text);
        // Use typewriter effect for bot messages
        typeWriter(bubble, richHtml, 12);

        if ((sources && sources.length) || usedGithub) {
            const meta = el("div", "ragw-meta");
            (sources || []).forEach(function (s) {
                meta.appendChild(el("span", "ragw-pill", { text: s }));
            });
            if (usedGithub) {
                meta.appendChild(el("span", "ragw-pill ragw-github", { text: "live GitHub" }));
            }
            // Append meta after typing starts
            bubble.appendChild(meta);
        }
    } else {
        bubble.textContent = text;
    }

    row.appendChild(bubble);
    ctx.messages.appendChild(row);
    scrollToBottom(ctx);

    // Save to IndexedDB (unless we are just restoring history)
    if (!skipSave && role === "user") {
        saveMessage({ role: "user", text: text, timestamp: Date.now() });
    } else if (!skipSave && role === "bot") {
        saveMessage({ role: "bot", text: text, sources: sources, used_github: usedGithub, timestamp: Date.now() });
    }

    return row;
}

function addTyping(ctx) {
    const row = el("div", "ragw-row ragw-bot");
    const bubble = el("div", "ragw-bubble ragw-typing");
    bubble.appendChild(el("span"));
    bubble.appendChild(el("span"));
    bubble.appendChild(el("span"));
    row.appendChild(bubble);
    ctx.messages.appendChild(row);
    scrollToBottom(ctx);
    return row;
}

function scrollToBottom(ctx) {
    ctx.messages.scrollTop = ctx.messages.scrollHeight;
}

/* ------------------------------------------------------------
   PART 6 — API CALL
   ------------------------------------------------------------ */
async function askAssistant(ctx, question) {
    addBubble(ctx, "user", question);
    const typingRow = addTyping(ctx);

    ctx.input.disabled = true;
    ctx.sendBtn.disabled = true;

    try {
        // ✅ VERIFIED: Matches your FastAPI POST /chat endpoint
        const res = await fetch(CONFIG.API_BASE + "/chat", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ question: question }),
        });

        if (!res.ok) {
            const detail = await res.text().catch(function () { return ""; });
            throw new Error("Server returned " + res.status + (detail ? ": " + detail.slice(0, 120) : ""));
        }

        const data = await res.json();
        typingRow.remove();
        addBubble(ctx, "bot", data.answer || "(empty response)", data.sources || [], data.used_github === true);

    } catch (err) {
        typingRow.remove();
        addBubble(
            ctx, "bot",
            "The assistant is offline right now. Please try again in a moment \u2014 or reach " +
            CONFIG.CANDIDATE + " directly via the contact links on this page.",
            [], false
        );
        console.error("[ragw] chat request failed:", err);
    } finally {
        ctx.input.disabled = false;
        ctx.sendBtn.disabled = false;
        ctx.input.focus();
    }
}

/* ------------------------------------------------------------
   PART 7 — EVENTS
   ------------------------------------------------------------ */
function wireEvents(ctx) {
    let welcomed = false;

    ctx.launcher.addEventListener("click", function () {
        const opening = !ctx.panel.classList.contains("ragw-open");
        ctx.panel.classList.toggle("ragw-open", opening);
        if (opening) {
            if (!welcomed) {
                addBubble(ctx, "bot", CONFIG.WELCOME, [], false);
                welcomed = true;
            }
            ctx.input.focus();
        }
    });

    ctx.closeBtn.addEventListener("click", function () {
        ctx.panel.classList.remove("ragw-open");
        ctx.launcher.focus();
    });

    ctx.sendBtn.addEventListener("click", function () {
        const q = ctx.input.value.trim();
        if (!q) return;
        ctx.input.value = "";
        askAssistant(ctx, q);
    });

    ctx.input.addEventListener("keydown", function (e) {
        if (e.key === "Enter" && !e.shiftKey) {
            e.preventDefault();
            ctx.sendBtn.click();
        }
    });

    ctx.input.addEventListener("input", function () {
        ctx.input.style.height = "auto";
        ctx.input.style.height = Math.min(ctx.input.scrollHeight, 120) + "px";
    });
}

/* ------------------------------------------------------------
   PART 8 — BOOTSTRAP
   ------------------------------------------------------------ */
async function init() {
    if (document.querySelector(".ragw-launcher")) return;

    const ctx = buildWidget();
    wireEvents(ctx);

    // Initialize DB and load history
    await openDB();
    const history = await loadMessages();
    
    if (history.length > 0) {
        history.forEach(msg => {
            // Render history without saving it again (skipSave = true)
            addBubble(ctx, msg.role, msg.text, msg.sources, msg.used_github, true);
        });
    }
}

if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", init);
} else {
    init();
}