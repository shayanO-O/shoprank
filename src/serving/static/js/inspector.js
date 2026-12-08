/* Right-Side System Inspector Drawer (starts closed, opens ONLY via left sidebar slide toggle).
 * Populated strictly from live /healthz, /routing/status, /routing/config, and /recommend responses.
 */

(function () {
  function initInspector(options) {
    const opts = options || {};
    const onClose = typeof opts.onClose === "function" ? opts.onClose : function () {};
    const onConfigApplied = typeof opts.onConfigApplied === "function" ? opts.onConfigApplied : function () {};

    const mount = document.getElementById("inspectorMount");
    if (!mount) return null;

    let isOpen = false;
    let pollTimer = null;
    let lastConfig = null;
    let sliderDirty = false;

    mount.innerHTML = `
      <aside class="inspector-drawer" id="systemInspectorDrawer" aria-label="System Inspector" aria-hidden="true">
        <div class="insp-header">
          <div>
            <h2 class="insp-title">System Inspector</h2>
            <p class="insp-subtitle">Plain-English live status &amp; routing</p>
          </div>
          <button type="button" class="insp-close-btn" id="inspCloseBtn" aria-label="Close System Inspector">&times;</button>
        </div>

        <div class="insp-scroll">
          <section class="insp-section" aria-label="Server Status">
            <div class="insp-eyebrow">SERVER STATUS</div>
            <div class="insp-row">
              <span class="insp-label">Cloud Status</span>
              <span class="insp-value mono" id="inspCloudStatus">Checking...</span>
            </div>
            <div class="insp-row">
              <span class="insp-label">Region</span>
              <span class="insp-value">AWS Sydney (ap-southeast-2)</span>
            </div>
            <div class="insp-row">
              <span class="insp-label">Speed</span>
              <span class="insp-value mono" id="inspSpeedValue">—</span>
            </div>
          </section>

          <section class="insp-section" aria-label="How Picks Were Made">
            <div class="insp-eyebrow">HOW PICKS WERE MADE</div>
            <div class="insp-row">
              <span class="insp-label">Visitor</span>
              <span class="insp-value" id="inspVisitorValue">—</span>
            </div>
            <div class="insp-steps-text" id="inspStepsValue">—</div>
          </section>

          <section class="insp-section" aria-label="Test Model Traffic Split">
            <div class="insp-eyebrow">TEST MODEL TRAFFIC SPLIT</div>
            <div class="insp-slider-header">
              <span class="insp-label">Test Model Share</span>
              <span class="insp-slider-val mono" id="inspSplitPct">0%</span>
            </div>
            <input
              type="range"
              min="0"
              max="100"
              step="5"
              value="0"
              id="inspCanarySlider"
              class="insp-range"
              aria-label="Test model traffic split percentage"
            />
            <div class="insp-apply-row">
              <button type="button" class="btn btn-primary btn-sm" id="inspApplySplitBtn">Apply Split</button>
            </div>
            <div class="insp-row">
              <span class="insp-label">Background Copy Testing</span>
              <span class="insp-value" id="inspShadowStatus">—</span>
            </div>
          </section>

          <section class="insp-section" aria-label="Live Request Totals">
            <div class="insp-eyebrow">LIVE REQUEST TOTALS</div>
            <div class="insp-row">
              <span class="insp-label">Main Model</span>
              <span class="insp-value mono" id="inspChampionCount">—</span>
            </div>
            <div class="insp-row">
              <span class="insp-label">Test Model</span>
              <span class="insp-value mono" id="inspCanaryCount">—</span>
            </div>
            <div class="insp-row">
              <span class="insp-label">Background Copies</span>
              <span class="insp-value mono" id="inspShadowCount">—</span>
            </div>
            <div class="insp-row">
              <span class="insp-label">Auto Safety Check</span>
              <span class="insp-value" id="inspSafetyStatus">—</span>
            </div>
          </section>
        </div>

        <div class="insp-links">
          <a href="/docs" target="_blank" rel="noopener noreferrer">API Docs</a>
          <span>·</span>
          <a href="/metrics" target="_blank" rel="noopener noreferrer">Metrics</a>
          <span>·</span>
          <a href="/healthz" target="_blank" rel="noopener noreferrer">Health</a>
        </div>
      </aside>
    `;

    const drawer = document.getElementById("systemInspectorDrawer");
    const closeBtn = document.getElementById("inspCloseBtn");
    const slider = document.getElementById("inspCanarySlider");
    const splitPct = document.getElementById("inspSplitPct");
    const applyBtn = document.getElementById("inspApplySplitBtn");

    slider.addEventListener("input", () => {
      sliderDirty = true;
      splitPct.textContent = `${slider.value}%`;
    });

    applyBtn.addEventListener("click", async () => {
      applyBtn.disabled = true;
      applyBtn.textContent = "Applying...";
      try {
        const currentCfg = lastConfig || (await window.FilmsCart.api.fetchRoutingConfig());
        const nextCfg = Object.assign({}, currentCfg, {
          canary_weight: Number(slider.value),
        });
        const updated = await window.FilmsCart.api.updateRoutingConfig(nextCfg);
        lastConfig = updated;
        sliderDirty = false;
        slider.value = String(updated.canary_weight);
        splitPct.textContent = `${updated.canary_weight}%`;
        window.FilmsCart.showToast(`Traffic split updated: ${updated.canary_weight}% to Test Model`);
        await refreshLiveTelemetry();
        onConfigApplied(updated);
      } catch (err) {
        window.FilmsCart.showToast(`Could not update traffic split (${err.message})`);
      } finally {
        applyBtn.disabled = false;
        applyBtn.textContent = "Apply Split";
      }
    });

    closeBtn.addEventListener("click", () => {
      setOpen(false);
      onClose();
    });

    function updateRecommendationContext(ctx) {
      const profile = ctx.profile;
      const latencyMs = ctx.latencyMs;

      const speedEl = document.getElementById("inspSpeedValue");
      if (typeof latencyMs === "number" && Number.isFinite(latencyMs)) {
        speedEl.textContent = `${latencyMs.toFixed(1)} ms · Limit 30 ms`;
      } else {
        speedEl.textContent = "Awaiting response";
      }

      const visitorEl = document.getElementById("inspVisitorValue");
      const stepsEl = document.getElementById("inspStepsValue");
      if (profile) {
        if (profile.isGuest) {
          visitorEl.textContent = "Guest Shopper · No history";
          stepsEl.textContent = "Popular picks → Smart ranking → Max 3 per genre";
        } else {
          visitorEl.textContent = `${profile.fullName} · Returning`;
          stepsEl.textContent = "Watch history → Similar films → Smart ranking → Max 3 per genre";
        }
      }
    }

    async function refreshLiveTelemetry() {
      // 1. Live /healthz
      const cloudEl = document.getElementById("inspCloudStatus");
      try {
        const health = await window.FilmsCart.api.fetchHealth();
        if (health.ok) {
          cloudEl.innerHTML = `<span class="insp-online-dot"></span>Online · ${health.status} OK`;
        } else {
          cloudEl.innerHTML = `<span class="insp-online-dot offline"></span>Degraded · HTTP ${health.status}`;
        }
      } catch (_) {
        cloudEl.innerHTML = `<span class="insp-online-dot offline"></span>Offline`;
      }

      // 2. Live /routing/config (keep slider synced when user isn't dragging)
      try {
        const cfg = await window.FilmsCart.api.fetchRoutingConfig();
        lastConfig = cfg;
        if (!sliderDirty) {
          slider.value = String(cfg.canary_weight);
          splitPct.textContent = `${cfg.canary_weight}%`;
        }
      } catch (_) {
        // Leave existing config untouched if temporarily unreachable
      }

      // 3. Live /routing/status counters & safety check
      try {
        const st = await window.FilmsCart.api.fetchRoutingStatus();
        document.getElementById("inspShadowStatus").textContent = st.shadow_enabled ? "Active" : "Paused";
        document.getElementById("inspChampionCount").textContent = Number(st.total_champion_requests).toLocaleString();
        document.getElementById("inspCanaryCount").textContent = Number(st.total_canary_requests).toLocaleString();
        document.getElementById("inspShadowCount").textContent = Number(st.total_shadow_requests).toLocaleString();

        const safetyEl = document.getElementById("inspSafetyStatus");
        if (st.rollback_triggered) {
          safetyEl.className = "insp-value insp-safety-warn";
          safetyEl.textContent = "Rollback Triggered";
          safetyEl.title = st.rollback_reason || "";
        } else {
          const errPct = (Number(st.canary_recent_error_rate || 0) * 100).toFixed(1);
          safetyEl.className = "insp-value insp-safety-ok mono";
          safetyEl.textContent = `Healthy · ${errPct}% errors`;
          safetyEl.title = "";
        }
      } catch (_) {
        // Router status endpoint unreachable
      }
    }

    function setOpen(nextOpen) {
      isOpen = Boolean(nextOpen);
      document.body.classList.toggle("inspector-open", isOpen);
      drawer.setAttribute("aria-hidden", String(!isOpen));

      if (pollTimer) {
        clearInterval(pollTimer);
        pollTimer = null;
      }
      if (isOpen) {
        sliderDirty = false;
        refreshLiveTelemetry();
        pollTimer = setInterval(refreshLiveTelemetry, 2500);
      }
    }

    return {
      setOpen,
      isOpen: () => isOpen,
      updateRecommendationContext,
      refreshLiveTelemetry,
    };
  }

  window.FilmsCartInspector = { initInspector };
})();
