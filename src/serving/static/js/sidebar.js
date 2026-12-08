/* Shared collapsible left sidebar (ALWAYS opens collapsed on every page load).
 * Contains strictly user-friendly shopper info, Nav order: Storefront -> Cart -> About,
 * and the bottom VIEW MODE System Inspector slide toggle switch.
 */

(function () {
  function initSidebar(options) {
    const opts = options || {};
    const activePage = opts.activePage || "store"; // "store" | "about"
    const userId = opts.userId;
    const onInspectorToggle = typeof opts.onInspectorToggle === "function" ? opts.onInspectorToggle : null;
    const profile = window.FilmsCart.getProfileById(userId);
    const esc = window.FilmsCart.escapeHtml;

    // Guarantee sidebar ALWAYS starts collapsed on every page load (never persisted)
    document.body.classList.remove("sidebar-expanded");

    const mount = document.getElementById("sidebarMount");
    if (!mount) return null;

    const storeHref = userId ? `/?user=${encodeURIComponent(userId)}` : "/";
    const aboutHref = userId ? `/about?user=${encodeURIComponent(userId)}` : "/about";

    mount.innerHTML = `
      <aside class="left-sidebar" id="leftSidebar" aria-label="Primary navigation">
        <div class="sb-header">
          <a class="sb-brand" href="${storeHref}" title="FilmsCart Storefront">
            <img class="sb-logo" src="/static/assets/logo.svg" alt="FilmsCart" />
            <div class="sb-brand-text">
              <span class="sb-brand-name">FilmsCart</span>
              <span class="sb-brand-sub">POWERED BY SHOPRANK</span>
            </div>
          </a>
          <button
            type="button"
            class="sb-toggle-btn"
            id="sbExpandToggle"
            aria-label="Expand sidebar"
            aria-expanded="false"
            title="Expand sidebar"
          >
            <svg id="sbToggleIcon" width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round">
              <polyline points="9 18 15 12 9 6"></polyline>
            </svg>
          </button>
        </div>

        <div class="sb-shopper">
          <div class="sb-shopper-row">
            <button
              type="button"
              class="sb-avatar-trigger"
              id="sbAvatarBtn"
              data-tooltip="${esc(profile.fullName)}"
              aria-label="Active shopper: ${esc(profile.fullName)}"
            >
              <img src="${esc(profile.avatar)}" alt="${esc(profile.fullName)}" />
            </button>
            <div class="sb-shopper-meta">
              <div class="sb-shopper-name">${esc(profile.fullName)}</div>
              <div class="sb-shopper-sub mono">ID ${esc(profile.id)} · ${esc(profile.statusLabel)}</div>
            </div>
          </div>
          <a class="sb-switch-link" href="/login">Switch Account</a>
        </div>

        <nav class="sb-nav" aria-label="Store pages">
          <a
            class="sb-nav-item ${activePage === "store" ? "active" : ""}"
            href="${storeHref}"
            data-tooltip="Storefront"
          >
            <span class="sb-nav-icon" aria-hidden="true">
              <svg width="19" height="19" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round">
                <rect x="2" y="4" width="20" height="16" rx="2"></rect>
                <line x1="7" y1="4" x2="7" y2="20"></line>
                <line x1="17" y1="4" x2="17" y2="20"></line>
                <line x1="2" y1="12" x2="22" y2="12"></line>
                <line x1="2" y1="8" x2="7" y2="8"></line>
                <line x1="2" y1="16" x2="7" y2="16"></line>
                <line x1="17" y1="8" x2="22" y2="8"></line>
                <line x1="17" y1="16" x2="22" y2="16"></line>
              </svg>
            </span>
            <span class="sb-nav-label">Storefront</span>
          </a>

          <button
            type="button"
            class="sb-nav-item"
            id="sbCartBtn"
            data-tooltip="Cart"
          >
            <span class="sb-nav-icon" aria-hidden="true">
              <svg width="19" height="19" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round">
                <circle cx="9" cy="20" r="1.5"></circle>
                <circle cx="18" cy="20" r="1.5"></circle>
                <path d="M2.5 3.5H5.5L7.6 14.5C7.9 15.9 9.1 17 10.6 17H18.2C19.6 17 20.8 16 21.1 14.6L22.3 8H6.5"></path>
              </svg>
              <span class="sb-cart-dot" id="sbCartDot"></span>
            </span>
            <span class="sb-nav-label" id="sbCartLabel">Cart (0)</span>
          </button>

          <a
            class="sb-nav-item ${activePage === "about" ? "active" : ""}"
            href="${aboutHref}"
            data-tooltip="About"
          >
            <span class="sb-nav-icon" aria-hidden="true">
              <svg width="19" height="19" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round">
                <circle cx="12" cy="12" r="9.5"></circle>
                <line x1="12" y1="16" x2="12" y2="12"></line>
                <line x1="12" y1="8" x2="12.01" y2="8"></line>
              </svg>
            </span>
            <span class="sb-nav-label">About</span>
          </a>
        </nav>

        <div class="sb-view-mode">
          <button
            type="button"
            class="sb-view-collapsed-btn"
            id="sbViewCollapsedBtn"
            data-tooltip="System Inspector"
            aria-label="Open sidebar to toggle System Inspector"
          >
            <svg width="19" height="19" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round">
              <line x1="4" y1="8" x2="20" y2="8"></line>
              <line x1="4" y1="16" x2="20" y2="16"></line>
              <circle cx="9" cy="8" r="2.5" fill="#111113"></circle>
              <circle cx="15" cy="16" r="2.5" fill="#111113"></circle>
            </svg>
          </button>

          <div class="sb-view-expanded">
            <div class="sb-section-eyebrow">VIEW MODE</div>
            <label class="sb-switch-row" for="inspectorToggle">
              <span class="sb-switch-copy">
                <span class="sb-switch-title">System Inspector</span>
                <span class="sb-switch-caption" id="inspectorToggleCaption">Off · Standard Store</span>
              </span>
              <span class="slide-switch">
                <input
                  type="checkbox"
                  id="inspectorToggle"
                  role="switch"
                  aria-checked="false"
                  aria-label="Toggle System Inspector"
                />
                <span class="slide-switch-track">
                  <span class="slide-switch-thumb"></span>
                </span>
              </span>
            </label>
          </div>
        </div>
      </aside>

      <div class="modal-backdrop" id="cartModal" role="dialog" aria-modal="true" aria-labelledby="cartModalHeading">
        <div class="modal-panel cart-modal-panel">
          <button type="button" class="modal-close-btn" id="cartModalClose" aria-label="Close cart">&times;</button>
          <div class="cart-modal-header">
            <h2 class="cart-modal-title" id="cartModalHeading">Your Cart</h2>
          </div>
          <div class="cart-list" id="cartItemsContainer"></div>
          <div class="cart-summary">
            <div>
              <div class="cart-total-label">Subtotal</div>
              <div class="cart-total-value mono" id="cartTotalValue">$0.00</div>
            </div>
            <button type="button" class="btn btn-secondary btn-sm" id="cartClearBtn">Clear Cart</button>
          </div>
        </div>
      </div>
    `;

    const expandBtn = document.getElementById("sbExpandToggle");
    const toggleIcon = document.getElementById("sbToggleIcon");
    const avatarBtn = document.getElementById("sbAvatarBtn");
    const viewCollapsedBtn = document.getElementById("sbViewCollapsedBtn");
    const inspectorToggle = document.getElementById("inspectorToggle");
    const inspectorCaption = document.getElementById("inspectorToggleCaption");
    const cartBtn = document.getElementById("sbCartBtn");
    const cartDot = document.getElementById("sbCartDot");
    const cartLabel = document.getElementById("sbCartLabel");
    const cartModal = document.getElementById("cartModal");
    const cartClose = document.getElementById("cartModalClose");
    const cartClear = document.getElementById("cartClearBtn");

    function setSidebarExpanded(expanded) {
      document.body.classList.toggle("sidebar-expanded", expanded);
      expandBtn.setAttribute("aria-expanded", String(expanded));
      expandBtn.setAttribute("aria-label", expanded ? "Collapse sidebar" : "Expand sidebar");
      expandBtn.setAttribute("title", expanded ? "Collapse sidebar" : "Expand sidebar");
      toggleIcon.innerHTML = expanded
        ? '<polyline points="15 18 9 12 15 6"></polyline>'
        : '<polyline points="9 18 15 12 9 6"></polyline>';
    }

    expandBtn.addEventListener("click", () => {
      setSidebarExpanded(!document.body.classList.contains("sidebar-expanded"));
    });

    avatarBtn.addEventListener("click", () => {
      if (!document.body.classList.contains("sidebar-expanded")) {
        setSidebarExpanded(true);
      } else {
        window.location.href = "/login";
      }
    });

    // Bottom sliders icon expands sidebar so user can slide System Inspector ON
    viewCollapsedBtn.addEventListener("click", () => {
      setSidebarExpanded(true);
    });

    function syncInspectorUI(isOpen) {
      inspectorToggle.checked = Boolean(isOpen);
      inspectorToggle.setAttribute("aria-checked", String(Boolean(isOpen)));
      inspectorCaption.textContent = isOpen ? "On · Live Panel" : "Off · Standard Store";
      viewCollapsedBtn.classList.toggle("inspector-active", Boolean(isOpen));
    }

    inspectorToggle.addEventListener("change", () => {
      const checked = inspectorToggle.checked;
      syncInspectorUI(checked);
      if (onInspectorToggle) {
        onInspectorToggle(checked);
      } else if (checked && activePage === "about") {
        window.location.href = `/?user=${encodeURIComponent(userId)}&inspector=1`;
      }
    });

    function renderCart() {
      const items = window.FilmsCart.getCart(userId);
      cartLabel.textContent = `Cart (${items.length})`;
      cartDot.classList.toggle("visible", items.length > 0);

      const container = document.getElementById("cartItemsContainer");
      const totalEl = document.getElementById("cartTotalValue");

      if (!items.length) {
        container.innerHTML = '<div class="cart-empty">No films in your cart yet. Select Rent or Buy on any title to add it.</div>';
        totalEl.textContent = "$0.00";
        return;
      }

      let subtotal = 0;
      container.innerHTML = items
        .map((item, idx) => {
          const price = Number(item.price) || 0;
          subtotal += price;
          return `
            <div class="cart-item">
              <div class="cart-item-info">
                <div class="cart-item-title">${esc(item.title)}</div>
                <div class="cart-item-sub">${esc(item.action)} · ${esc(item.year || "")}</div>
              </div>
              <div class="cart-item-right">
                <span class="mono">$${price.toFixed(2)}</span>
                <button type="button" class="cart-remove-btn" data-remove-idx="${idx}">Remove</button>
              </div>
            </div>
          `;
        })
        .join("");

      totalEl.textContent = `$${subtotal.toFixed(2)}`;
      container.querySelectorAll("[data-remove-idx]").forEach((btn) => {
        btn.addEventListener("click", () => {
          const idx = Number(btn.getAttribute("data-remove-idx"));
          window.FilmsCart.removeFromCart(userId, idx);
        });
      });
    }

    function openCartModal() {
      renderCart();
      cartModal.classList.add("open");
    }

    function closeCartModal() {
      cartModal.classList.remove("open");
    }

    cartBtn.addEventListener("click", openCartModal);
    cartClose.addEventListener("click", closeCartModal);
    cartModal.addEventListener("click", (e) => {
      if (e.target === cartModal) closeCartModal();
    });
    cartClear.addEventListener("click", () => {
      window.FilmsCart.clearCart(userId);
    });
    document.addEventListener("keydown", (e) => {
      if (e.key === "Escape" && cartModal.classList.contains("open")) {
        closeCartModal();
      }
    });

    window.addEventListener("filmscart:cart-updated", renderCart);
    renderCart();

    return {
      setSidebarExpanded,
      syncInspectorUI,
      openCartModal,
    };
  }

  window.FilmsCartSidebar = { initSidebar };
})();
