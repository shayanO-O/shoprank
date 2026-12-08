/* Shared verified ShopRank shopper profiles, session state, cart helpers, and live API clients. */

(function () {
  const SESSION_USER_KEY = "filmscart_user";

  const PRESET_PROFILES = [
    {
      id: 108,
      fullName: "Muhammad Musab",
      shortName: "Musab",
      rollNumber: "23L-0806",
      avatar: "/static/assets/avatars/musab.svg",
      isGuest: false,
      statusLabel: "Returning shopper",
      taste: "Crime, Thriller & Sci-Fi",
      tasteNote: "Returning shopper",
      buttonText: "Shop as Musab",
      buttonClass: "btn-primary",
    },
    {
      id: 321,
      fullName: "Shayan Malik",
      shortName: "Shayan",
      rollNumber: "23L-0801",
      avatar: "/static/assets/avatars/shayan.svg",
      isGuest: false,
      statusLabel: "Returning shopper",
      taste: "Drama, Mystery & Suspense",
      tasteNote: "Returning shopper",
      buttonText: "Shop as Shayan",
      buttonClass: "btn-secondary",
    },
    {
      id: 89457,
      fullName: "Abubakar Amir",
      shortName: "Abubakar",
      rollNumber: "23L-0548",
      avatar: "/static/assets/avatars/abubakar.svg",
      isGuest: false,
      statusLabel: "Returning shopper",
      taste: "Action, Comedy & Thriller",
      tasteNote: "554 rated films",
      buttonText: "Shop as Abubakar",
      buttonClass: "btn-secondary",
    },
    {
      id: 999999999,
      fullName: "Guest Shopper",
      shortName: "Guest",
      rollNumber: "",
      avatar: "/static/assets/avatars/guest.svg",
      isGuest: true,
      statusLabel: "First-time visitor",
      taste: "Popular crowd favorites",
      tasteNote: "No watch history",
      buttonText: "Browse as Guest",
      buttonClass: "btn-outline-red",
    },
  ];

  function getProfileById(rawId) {
    const numId = Number(rawId);
    const match = PRESET_PROFILES.find((p) => p.id === numId);
    if (match) return match;
    const safeId = Number.isFinite(numId) && numId > 0 ? Math.floor(numId) : 999999999;
    const isGuest = safeId === 999999999;
    return {
      id: safeId,
      fullName: isGuest ? "Guest Shopper" : `Shopper #${safeId}`,
      shortName: isGuest ? "Guest" : `User ${safeId}`,
      rollNumber: "",
      avatar: "/static/assets/avatars/guest.svg",
      isGuest,
      statusLabel: isGuest ? "First-time visitor" : "Returning shopper",
      taste: isGuest ? "No watch history · Popularity fallback" : "Custom User ID lookup",
      buttonText: "Continue",
      buttonClass: "btn-primary",
    };
  }

  function getSavedUserId() {
    try {
      const val = sessionStorage.getItem(SESSION_USER_KEY);
      if (val && /^\d+$/.test(val)) return Number(val);
    } catch (_) {
      // Ignore storage access errors
    }
    return null;
  }

  function setSavedUserId(userId) {
    try {
      sessionStorage.setItem(SESSION_USER_KEY, String(userId));
    } catch (_) {
      // Ignore storage access errors
    }
  }

  function resolveActiveUserId(redirectIfMissing) {
    const params = new URLSearchParams(window.location.search);
    const qUser = params.get("user");
    if (qUser && /^\d+$/.test(qUser.trim())) {
      const parsed = Number(qUser.trim());
      setSavedUserId(parsed);
      return parsed;
    }
    const saved = getSavedUserId();
    if (saved !== null) return saved;
    if (redirectIfMissing) {
      window.location.replace("/login");
      return null;
    }
    return 108;
  }

  // Per-user shopping cart persisted in sessionStorage
  function cartKey(userId) {
    return `filmscart_cart_${userId}`;
  }

  function getCart(userId) {
    try {
      const raw = sessionStorage.getItem(cartKey(userId));
      const parsed = raw ? JSON.parse(raw) : [];
      return Array.isArray(parsed) ? parsed : [];
    } catch (_) {
      return [];
    }
  }

  function saveCart(userId, items) {
    try {
      sessionStorage.setItem(cartKey(userId), JSON.stringify(items));
    } catch (_) {
      // Ignore storage access errors
    }
    window.dispatchEvent(new CustomEvent("filmscart:cart-updated", { detail: { userId, items } }));
  }

  function addToCart(userId, entry) {
    const items = getCart(userId);
    const existingIdx = items.findIndex((i) => i.item_id === entry.item_id && i.action === entry.action);
    if (existingIdx === -1) {
      items.push(entry);
    }
    saveCart(userId, items);
    return items;
  }

  function removeFromCart(userId, index) {
    const items = getCart(userId);
    if (index >= 0 && index < items.length) {
      items.splice(index, 1);
      saveCart(userId, items);
    }
    return items;
  }

  function clearCart(userId) {
    saveCart(userId, []);
  }

  function escapeHtml(str) {
    return String(str ?? "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&#39;");
  }

  function showToast(message) {
    let el = document.getElementById("fcToast");
    if (!el) {
      el = document.createElement("div");
      el.id = "fcToast";
      el.className = "toast-notice";
      el.setAttribute("role", "status");
      document.body.appendChild(el);
    }
    el.textContent = message;
    el.classList.add("visible");
    clearTimeout(el._hideTimer);
    el._hideTimer = setTimeout(() => {
      el.classList.remove("visible");
    }, 2800);
  }

  function renderFallbackPosterHtml(movie) {
    const title = escapeHtml(movie.title || "Untitled Film");
    const year = escapeHtml(movie.year || "");
    const genres = escapeHtml((movie.genres || []).slice(0, 3).join(" · "));
    return `
      <div class="fallback-poster">
        <div>
          <div class="fallback-poster-year">${year}</div>
          <div class="fallback-poster-title">${title}</div>
        </div>
        <div class="fallback-poster-genres">${genres}</div>
      </div>
    `;
  }

  // Live ShopRank FastAPI endpoints
  async function fetchCatalog() {
    const res = await fetch("/ui/catalog");
    if (!res.ok) throw new Error(`Catalog HTTP ${res.status}`);
    return res.json();
  }

  async function fetchRecommendations(userId, topK = 10) {
    const res = await fetch("/recommend", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ user_id: Number(userId), top_k: Number(topK) }),
    });
    const text = await res.text();
    let data = null;
    try {
      data = text ? JSON.parse(text) : null;
    } catch (_) {
      data = { detail: text };
    }
    if (!res.ok) {
      const err = new Error((data && data.detail) || `HTTP ${res.status}`);
      err.status = res.status;
      throw err;
    }
    return data;
  }

  async function postFeedback(userId, itemId) {
    const res = await fetch("/feedback", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        user_id: Number(userId),
        item_id: Number(itemId),
        timestamp: Date.now() / 1000,
      }),
    });
    if (!res.ok) throw new Error(`Feedback HTTP ${res.status}`);
    return res.json();
  }

  async function fetchHealth() {
    const res = await fetch("/healthz");
    const data = await res.json().catch(() => ({}));
    return { ok: res.ok, status: res.status, data };
  }

  async function fetchRoutingStatus() {
    const res = await fetch("/routing/status");
    if (!res.ok) throw new Error(`Routing status HTTP ${res.status}`);
    return res.json();
  }

  async function fetchRoutingConfig() {
    const res = await fetch("/routing/config");
    if (!res.ok) throw new Error(`Routing config HTTP ${res.status}`);
    return res.json();
  }

  async function updateRoutingConfig(configPayload) {
    const res = await fetch("/routing/config", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(configPayload),
    });
    if (!res.ok) throw new Error(`Update config HTTP ${res.status}`);
    return res.json();
  }

  window.FilmsCart = {
    SESSION_USER_KEY,
    PRESET_PROFILES,
    getProfileById,
    getSavedUserId,
    setSavedUserId,
    resolveActiveUserId,
    getCart,
    addToCart,
    removeFromCart,
    clearCart,
    escapeHtml,
    showToast,
    renderFallbackPosterHtml,
    api: {
      fetchCatalog,
      fetchRecommendations,
      postFeedback,
      fetchHealth,
      fetchRoutingStatus,
      fetchRoutingConfig,
      updateRoutingConfig,
    },
  };
})();
