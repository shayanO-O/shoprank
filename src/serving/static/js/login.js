/* Pre-login shopper picker logic for login.html */

(function () {
  function selectShopper(userId) {
    const cleanId = Math.floor(Number(userId));
    if (!Number.isFinite(cleanId) || cleanId <= 0) return;
    window.FilmsCart.setSavedUserId(cleanId);
    window.location.href = `/?user=${encodeURIComponent(cleanId)}`;
  }

  function initLoginPage() {
    const grid = document.getElementById("profileGrid");
    const esc = window.FilmsCart.escapeHtml;

    if (grid) {
      grid.innerHTML = window.FilmsCart.PRESET_PROFILES.map((p) => {
        return `
          <article class="profile-card">
            <div class="profile-avatar">
              <img src="${esc(p.avatar)}" alt="${esc(p.fullName)}" />
            </div>
            <h2 class="profile-name">${esc(p.fullName)}</h2>
            <div class="profile-id mono">ID ${esc(p.id)}</div>
            <div class="profile-taste">
              <div class="profile-taste-main">${esc(p.taste)}</div>
              <div class="profile-taste-note">${esc(p.tasteNote || p.statusLabel)}</div>
            </div>
            <button
              type="button"
              class="btn ${esc(p.buttonClass)}"
              data-select-user="${esc(p.id)}"
            >
              ${esc(p.buttonText)}
            </button>
          </article>
        `;
      }).join("");

      grid.querySelectorAll("[data-select-user]").forEach((btn) => {
        btn.addEventListener("click", () => {
          selectShopper(btn.getAttribute("data-select-user"));
        });
      });
    }

    const form = document.getElementById("customUserForm");
    const input = document.getElementById("customUserInput");
    const errorEl = document.getElementById("customUserError");

    if (form && input) {
      form.addEventListener("submit", (e) => {
        e.preventDefault();
        const raw = input.value.trim();
        if (!/^\d+$/.test(raw) || Number(raw) <= 0) {
          if (errorEl) errorEl.textContent = "Please enter a valid positive numeric User ID.";
          input.focus();
          return;
        }
        if (errorEl) errorEl.textContent = "";
        selectShopper(Number(raw));
      });

      input.addEventListener("input", () => {
        if (errorEl && errorEl.textContent) errorEl.textContent = "";
      });
    }
  }

  document.addEventListener("DOMContentLoaded", initLoginPage);
})();
