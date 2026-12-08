/* Main storefront logic for index.html:
 * - Client-side login redirect if no ?user= and no sessionStorage user
 * - Live /recommend + /ui/catalog rendering (Hero Spotlight + Top-10 2:3 Poster Grid)
 * - Movie detail modal + POST /feedback cart updates
 * - Calm HTTP 503 notice if model weights are not loaded
 */

(function () {
  let catalogMap = {};
  let activeProfile = null;
  let inspectorCtrl = null;
  let sidebarCtrl = null;
  let currentRecommendations = [];
  let currentModelVersion = "";

  function formatModelLabel(modelVersion) {
    const v = String(modelVersion || "").toLowerCase();
    if (v.includes("challenger") || v.includes("canary")) {
      return "Model: Test (Challenger)";
    }
    return "Model: Main (Champion)";
  }

  function getMovieMeta(itemId) {
    const entry = catalogMap[String(itemId)];
    if (entry) return entry;
    return {
      title: `Film #${itemId}`,
      year: "",
      genres: [],
      rating: null,
      rent_price: 3.49,
      buy_price: 10.99,
      tmdb_id: null,
      poster_url: null,
      backdrop_url: null,
    };
  }

  function buildDataReason(movie, profile) {
    const genres = (movie.genres || []).slice(0, 3).join(", ");
    const ratingStr = typeof movie.rating === "number" ? `${movie.rating.toFixed(2)} avg rating` : "";
    if (profile.isGuest) {
      const parts = ["Top crowd favorite for new visitors"];
      if (genres) parts.push(genres);
      if (ratingStr) parts.push(ratingStr);
      return parts.join(" · ");
    }
    const parts = [`Top match for ${profile.fullName}`];
    if (genres) parts.push(genres);
    if (ratingStr) parts.push(ratingStr);
    return parts.join(" · ");
  }

  async function handleTransaction(itemId, actionType) {
    const movie = getMovieMeta(itemId);
    const price = actionType === "Buy" ? movie.buy_price : movie.rent_price;
    window.FilmsCart.addToCart(activeProfile.id, {
      item_id: Number(itemId),
      title: movie.title,
      year: movie.year,
      action: actionType,
      price: Number(price),
    });

    try {
      await window.FilmsCart.api.postFeedback(activeProfile.id, itemId);
      window.FilmsCart.showToast(`${actionType === "Buy" ? "Added to buy" : "Added to rent"}: ${movie.title} ($${Number(price).toFixed(2)})`);
    } catch (_) {
      window.FilmsCart.showToast(`Added ${movie.title} to cart ($${Number(price).toFixed(2)})`);
    }
  }

  function renderHero(topRec, modelVersion) {
    const container = document.getElementById("heroContainer");
    const esc = window.FilmsCart.escapeHtml;
    const movie = getMovieMeta(topRec.item_id);
    const eyebrow = activeProfile.isGuest
      ? "#1 · POPULAR FOR NEW VISITORS"
      : `#1 · TOP PICK FOR ${activeProfile.fullName.toUpperCase()}`;

    const heroImgUrl = movie.backdrop_url || movie.poster_url || "";
    const genresText = (movie.genres || []).slice(0, 3).join(" / ");
    const ratingHtml =
      typeof movie.rating === "number"
        ? `<span class="hero-rating mono"><span class="star-icon">&#9733;</span>${movie.rating.toFixed(2)}</span>`
        : "";
    const metaParts = [ratingHtml, movie.year ? `<span class="mono">${esc(movie.year)}</span>` : "", genresText ? `<span>${esc(genresText)}</span>` : ""].filter(Boolean);

    container.innerHTML = `
      <section class="hero-banner" aria-label="Top recommendation spotlight">
        <div class="hero-backdrop" id="heroBackdrop">
          ${heroImgUrl ? `<img src="${esc(heroImgUrl)}" alt="${esc(movie.title)} backdrop" id="heroBackdropImg" />` : ""}
        </div>
        <div class="hero-content">
          <div class="hero-eyebrow">${esc(eyebrow)}</div>
          <h1 class="hero-title">${esc(movie.title)}</h1>
          <div class="hero-meta">${metaParts.join('<span class="meta-sep">·</span>')}</div>
          <p class="hero-reason">${esc(buildDataReason(movie, activeProfile))}</p>
          <div class="hero-actions">
            <button type="button" class="btn btn-primary" id="heroRentBtn">Rent $${Number(movie.rent_price).toFixed(2)}</button>
            <button type="button" class="btn btn-secondary" id="heroBuyBtn">Buy $${Number(movie.buy_price).toFixed(2)}</button>
          </div>
          <div class="hero-model-line mono">${esc(formatModelLabel(modelVersion))}</div>
        </div>
      </section>
    `;

    const backdropImg = document.getElementById("heroBackdropImg");
    if (backdropImg) {
      backdropImg.addEventListener("error", () => {
        backdropImg.remove();
      });
    }

    document.getElementById("heroRentBtn").addEventListener("click", () => handleTransaction(topRec.item_id, "Rent"));
    document.getElementById("heroBuyBtn").addEventListener("click", () => handleTransaction(topRec.item_id, "Buy"));
  }

  function renderPosterShelf(recommendations, latencyMs) {
    const titleEl = document.getElementById("shelfTitle");
    const metaEl = document.getElementById("shelfMeta");
    const grid = document.getElementById("posterGrid");
    const esc = window.FilmsCart.escapeHtml;

    titleEl.textContent = activeProfile.isGuest
      ? "Top 10 Popular Picks for Guest Shopper"
      : `Top 10 Ranked for ${activeProfile.fullName}`;

    const modeLabel = activeProfile.isGuest ? "Popular picks" : "Personalized picks";
    const latencyLabel = typeof latencyMs === "number" ? `${latencyMs.toFixed(1)} ms` : "—";
    metaEl.textContent = `${modeLabel} · ${latencyLabel}`;

    grid.innerHTML = recommendations
      .map((rec) => {
        const movie = getMovieMeta(rec.item_id);
        const posterInner = movie.poster_url
          ? `<img src="${esc(movie.poster_url)}" alt="${esc(movie.title)} poster" loading="lazy" data-fallback-mid="${esc(rec.item_id)}" />`
          : window.FilmsCart.renderFallbackPosterHtml(movie);
        const ratingStr = typeof movie.rating === "number" ? `<span class="mono"><span class="star-icon">&#9733;</span>${movie.rating.toFixed(1)}</span>` : "";

        return `
          <button type="button" class="poster-card" data-open-movie="${esc(rec.item_id)}" data-rec-rank="${esc(rec.rank)}" data-rec-score="${esc(rec.score)}">
            <div class="poster-frame">
              ${posterInner}
              <span class="poster-rank-mark">#${esc(rec.rank)}</span>
            </div>
            <div class="poster-info">
              <div class="poster-title" title="${esc(movie.title)}">${esc(movie.title)}</div>
              <div class="poster-sub">
                <span class="mono">${esc(movie.year || "")}</span>
                ${ratingStr}
              </div>
            </div>
          </button>
        `;
      })
      .join("");

    // Graceful typographic fallback ONLY if browser is offline or image fails to load
    grid.querySelectorAll("img[data-fallback-mid]").forEach((img) => {
      img.addEventListener("error", () => {
        const mid = img.getAttribute("data-fallback-mid");
        const frame = img.closest(".poster-frame");
        const rankMark = frame ? frame.querySelector(".poster-rank-mark") : null;
        if (frame) {
          frame.innerHTML = window.FilmsCart.renderFallbackPosterHtml(getMovieMeta(mid));
          if (rankMark) frame.appendChild(rankMark);
        }
      });
    });

    grid.querySelectorAll("[data-open-movie]").forEach((card) => {
      card.addEventListener("click", () => {
        const mid = Number(card.getAttribute("data-open-movie"));
        const rank = Number(card.getAttribute("data-rec-rank"));
        const score = Number(card.getAttribute("data-rec-score"));
        openMovieModal({ item_id: mid, rank, score });
      });
    });
  }

  function openMovieModal(rec) {
    const modal = document.getElementById("movieDetailModal");
    const body = document.getElementById("movieDetailContent");
    const esc = window.FilmsCart.escapeHtml;
    const movie = getMovieMeta(rec.item_id);
    const heroImg = movie.backdrop_url || movie.poster_url || "";
    const genresText = (movie.genres || []).join(" · ") || "Feature Film";
    const ratingStr = typeof movie.rating === "number" ? `<span class="mono"><span class="star-icon">&#9733;</span>${movie.rating.toFixed(2)}</span>` : "";

    body.innerHTML = `
      <div class="movie-modal-hero">
        ${heroImg ? `<img src="${esc(heroImg)}" alt="" onerror="this.remove()" />` : ""}
      </div>
      <div class="movie-modal-body">
        <div class="movie-modal-top">
          <div class="movie-modal-poster">
            ${
              movie.poster_url
                ? `<img src="${esc(movie.poster_url)}" alt="${esc(movie.title)}" id="modalPosterImg" />`
                : window.FilmsCart.renderFallbackPosterHtml(movie)
            }
          </div>
          <div class="movie-modal-heading">
            <div class="movie-modal-rank mono">RANK #${esc(rec.rank)} FOR ${esc(activeProfile.shortName.toUpperCase())}</div>
            <h2 class="movie-modal-title">${esc(movie.title)}</h2>
            <div class="movie-modal-meta">
              ${ratingStr}
              ${movie.year ? `<span class="meta-sep">·</span><span class="mono">${esc(movie.year)}</span>` : ""}
              <span class="meta-sep">·</span>
              <span>${esc(genresText)}</span>
            </div>
          </div>
        </div>

        <div class="movie-modal-details">
          <p class="movie-modal-note">
            ${
              activeProfile.isGuest
                ? "Popular crowd favorite shown to new visitors, keeping at most 3 films from the same genre."
                : `Picked for ${esc(activeProfile.fullName)} based on past watch history, keeping at most 3 films from the same genre.`
            }
          </p>
          <div class="movie-modal-stats mono">
            <span>Movie ID ${esc(rec.item_id)}</span>
            <span>Match Score ${Number(rec.score || 0).toFixed(2)}</span>
            <span>${esc(formatModelLabel(currentModelVersion))}</span>
          </div>
          <div class="movie-modal-actions">
            <button type="button" class="btn btn-primary" id="modalRentBtn">Rent $${Number(movie.rent_price).toFixed(2)}</button>
            <button type="button" class="btn btn-secondary" id="modalBuyBtn">Buy $${Number(movie.buy_price).toFixed(2)}</button>
          </div>
        </div>
      </div>
    `;

    const modalPosterImg = document.getElementById("modalPosterImg");
    if (modalPosterImg) {
      modalPosterImg.addEventListener("error", () => {
        const parent = modalPosterImg.parentElement;
        if (parent) parent.innerHTML = window.FilmsCart.renderFallbackPosterHtml(movie);
      });
    }

    document.getElementById("modalRentBtn").addEventListener("click", () => handleTransaction(rec.item_id, "Rent"));
    document.getElementById("modalBuyBtn").addEventListener("click", () => handleTransaction(rec.item_id, "Buy"));

    modal.classList.add("open");
  }

  function closeMovieModal() {
    document.getElementById("movieDetailModal").classList.remove("open");
  }

  function renderLoadingState() {
    const hero = document.getElementById("heroContainer");
    const grid = document.getElementById("posterGrid");
    hero.innerHTML = `
      <section class="hero-banner">
        <div class="hero-content">
          <div class="hero-eyebrow">LOADING LIVE RECOMMENDATIONS</div>
          <h1 class="hero-title">Fetching picks for ${window.FilmsCart.escapeHtml(activeProfile.fullName)}...</h1>
          <p class="hero-reason">Querying the ShopRank serving gateway for ranked titles.</p>
        </div>
      </section>
    `;
    grid.innerHTML = Array.from({ length: 10 }, () => '<div class="skeleton-card"></div>').join("");
  }

  function renderServiceUnavailableNotice(statusCode, detail) {
    const esc = window.FilmsCart.escapeHtml;
    const hero = document.getElementById("heroContainer");
    const shelfSection = document.getElementById("shelfSection");
    const is503 = statusCode === 503;

    hero.innerHTML = `
      <section class="notice-card" role="status">
        <h1 class="notice-title">${is503 ? "Recommendation engine weights are not loaded yet" : "Recommendation service temporarily unavailable"}</h1>
        <p class="notice-body">
          ${
            is503
              ? "The FilmsCart storefront and traffic router are online, but the upstream ShopRank serving pod returned HTTP 503 because the verified model bundle is not loaded. Once model artifacts are present and verified, live rankings will appear here automatically."
              : `The ShopRank gateway returned an error while fetching recommendations (${esc(detail || "Service unavailable")}).`
          }
        </p>
        <div class="notice-actions">
          <button type="button" class="btn btn-primary btn-sm" id="retryLoadBtn">Retry Request</button>
          <a class="btn btn-secondary btn-sm" href="/login">Switch Account</a>
        </div>
      </section>
    `;
    if (shelfSection) shelfSection.style.display = "none";

    const retryBtn = document.getElementById("retryLoadBtn");
    if (retryBtn) {
      retryBtn.addEventListener("click", () => {
        if (shelfSection) shelfSection.style.display = "";
        loadRecommendations();
      });
    }
  }

  async function loadRecommendations() {
    renderLoadingState();
    const shelfSection = document.getElementById("shelfSection");
    if (shelfSection) shelfSection.style.display = "";

    try {
      const data = await window.FilmsCart.api.fetchRecommendations(activeProfile.id, 10);
      currentRecommendations = data.recommendations || [];
      currentModelVersion = data.model_version || "";

      if (!currentRecommendations.length) {
        renderServiceUnavailableNotice(503, "No recommendations returned by serving engine.");
        return;
      }

      renderHero(currentRecommendations[0], currentModelVersion);
      renderPosterShelf(currentRecommendations, data.latency_ms);

      if (inspectorCtrl) {
        inspectorCtrl.updateRecommendationContext({
          profile: activeProfile,
          latencyMs: data.latency_ms,
          modelVersion: currentModelVersion,
        });
        if (inspectorCtrl.isOpen()) {
          inspectorCtrl.refreshLiveTelemetry();
        }
      }
    } catch (err) {
      renderServiceUnavailableNotice(err.status || 502, err.message);
      if (inspectorCtrl) {
        inspectorCtrl.updateRecommendationContext({
          profile: activeProfile,
          latencyMs: null,
          modelVersion: "",
        });
      }
    }
  }

  async function initStorefront() {
    // Enforce client-side login flow without breaking GET / HTTP 200
    const uid = window.FilmsCart.resolveActiveUserId(true);
    if (uid === null) return;

    activeProfile = window.FilmsCart.getProfileById(uid);

    // Initialize right System Inspector (closed by default)
    inspectorCtrl = window.FilmsCartInspector.initInspector({
      onClose: () => {
        if (sidebarCtrl) sidebarCtrl.syncInspectorUI(false);
      },
      onConfigApplied: () => {
        loadRecommendations();
      },
    });

    // Initialize left collapsible sidebar (always collapsed on load)
    sidebarCtrl = window.FilmsCartSidebar.initSidebar({
      activePage: "store",
      userId: activeProfile.id,
      onInspectorToggle: (shouldOpen) => {
        if (inspectorCtrl) inspectorCtrl.setOpen(shouldOpen);
      },
    });

    // If user toggled System Inspector ON from /about, open it and clean query param so future reloads stay closed
    const urlParams = new URLSearchParams(window.location.search);
    if (urlParams.get("inspector") === "1") {
      if (sidebarCtrl) sidebarCtrl.syncInspectorUI(true);
      if (inspectorCtrl) inspectorCtrl.setOpen(true);
      urlParams.delete("inspector");
      const cleanUrl = `${window.location.pathname}?${urlParams.toString()}`;
      window.history.replaceState({}, "", cleanUrl);
    }

    // Movie detail modal close handlers
    const modal = document.getElementById("movieDetailModal");
    document.getElementById("movieDetailClose").addEventListener("click", closeMovieModal);
    modal.addEventListener("click", (e) => {
      if (e.target === modal) closeMovieModal();
    });
    document.addEventListener("keydown", (e) => {
      if (e.key === "Escape" && modal.classList.contains("open")) {
        closeMovieModal();
      }
    });

    // Load real catalog metadata first, then live /recommend
    try {
      catalogMap = await window.FilmsCart.api.fetchCatalog();
    } catch (_) {
      catalogMap = {};
    }

    await loadRecommendations();
  }

  document.addEventListener("DOMContentLoaded", initStorefront);
})();
