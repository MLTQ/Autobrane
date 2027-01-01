(() => {
  'use strict';

  const THEME_KEY = 'autobrane-theme';

  const MODELS = [
    {
      id: 'xenobrane',
      idx: '0',
      code: 'XBRN',
      name: 'Xenobrane Observatory',
      key: 'xenobrane',
      port: ':8010 (Master)',
      logo: 'assets/models/logo_xenobrane.svg',
      colorVar: '--m-xbrn',
      summary: 'Native C++/cuBLAS/cuSOLVER cross-model concept manifold builder (XBRN v2, default 10,000 concepts · 256D). Runs 2-pass Leave-One-Family-Out (LOFO) depth selection plus Generalized Procrustes alignment across all architectures, reporting CKA, Mutual-kNN@25, eRank, and 15-NN layout fidelity. Supports Group SelfIE and W_PK+ pin porting back into any target model.',
      kernel: 'cuBLAS / cuSOLVER 2-pass LOFO + Generalized Procrustes + XBRN v2',
      quant: 'FP32 / BF16 · 353 MB 5-model pack',
      caps: ['10K · 256D Atlas', 'Group SelfIE', 'CKA / MNN@25', 'Pin Porting', 'Target-Attractor OT'],
      ctl: './scripts/fetch-prebaked-branes.sh --xenobrane-only'
    },
    {
      id: 'qwen4',
      idx: '1',
      code: 'QWN4',
      name: 'Qwen 4',
      key: 'qwen4',
      port: ':8014 (Legacy)',
      logo: 'assets/models/logo_qwen.svg',
      colorVar: '--m-qwn4',
      summary: 'Primary flagship MoE/VLM runtime featuring 4-stream Gated Residual Hyper-Connections, Gated DeltaNet (GDN), 4-token QSA indexer with VMM/slab KV caching, CPU-mmap PLE, and NVFP4/OQ3/VQ2 MoE kernels. Full support for Control-Branes (gr_apply_control_brane), Thick Brane R^2048 decomposition, Emotion Starchart, runtime PEFT LoRA, Qwen4-VL vision, and DFlash2/DMTP speculation.',
      kernel: '4-stream GR HC · GDN · QSA 4-tok · NVFP4/OQ3/VQ2 MoE · DFlash2/DMTP',
      quant: 'OQ3 / NVFP4 / K8V4 KV · CPU-mmap PLE',
      caps: ['Vision (VL)', 'Runtime LoRA', 'Control-Brane', 'Thick Brane', 'Emotion Starchart', 'LoopExtension'],
      ctl: 'autobrane-ctl load qwen4 && autobrane-ctl lora qwen4'
    },
    {
      id: 'nemochonk',
      idx: '2',
      code: 'MSTL',
      name: 'Mistral NemoChonk',
      key: 'nemochonk',
      port: ':8017 (Legacy)',
      logo: 'assets/models/logo_mistral.svg',
      colorVar: '--m-mstl',
      summary: '95B-A7B wide-residual MoE runtime tuned for single 24 GB+ GPUs with 3-tier CPU/GPU streaming. Implements 3-stream Wide Residual, GDP, DSA Sparse MQA with VMM KV caching, Shortcut Latent MXFP4 MoE (dp4a + INT8 TC + AVX2 + optional L1B peer), and Fast Partial-MTP speculative decoding.',
      kernel: '3-stream Wide Residual · GDP · DSA Sparse MQA · MXFP4 MoE',
      quant: 'MXFP4 Experts · FP8 KV · L2 Host RAM',
      caps: ['Optional Sidecar L1B', 'Fast Partial-MTP', 'Unified Tap v1', 'SelfIE & Lenses'],
      ctl: 'autobrane-ctl load nemochonk'
    },
    {
      id: 'deepseek',
      idx: '3',
      code: 'DSK4',
      name: 'DeepSeek-V4.1',
      key: 'deepseek_v4',
      port: ':8015 (Legacy)',
      logo: 'assets/models/logo_deepseek.svg',
      colorVar: '--m-dsk4',
      summary: 'Up-to-1M-context MoE backend built around 4-stream Sinkhorn-20 Hyper-Connections, Compressed Latent MLA with a 2-level indexer, RHT + RTR + Hot-MXFP4 3-tier caching, optional NVMe Engram streaming, LM6 head, and DSpark speculative decoding.',
      kernel: '4-stream Sinkhorn-20 HC · Latent MLA · Hot-MXFP4 3-tier · DSpark',
      quant: 'RTR / Hot-MXFP4 · Up to 1M ctx',
      caps: ['Optional Sidecar KV/L1B', 'NVMe Engram', 'Unified Tap v1', 'SelfIE & Lenses'],
      ctl: 'autobrane-ctl load deepseek'
    },
    {
      id: 'muse',
      idx: '4',
      code: 'MUSE',
      name: 'Meta Muse Glimmer 1.5',
      key: 'muse_glimmer',
      port: ':8018 (Legacy)',
      logo: 'assets/models/logo_meta.svg',
      colorVar: '--m-muse',
      summary: 'Multimodal 30B INT4 runtime featuring W4A8 MMA kernels, DFlash2 block-16 drafting, selectable Q4/FP8/BF16 KV rings, a 50-layer ViT-G/14 vision encoder, and hot-swappable runtime PEFT LoRA adapter scaling directly through autobrane-ctl.',
      kernel: 'W4A8 MMA · DFlash2 Block-16 · ViT-G/14 50L Vision',
      quant: 'INT4 / frac_q4 · Q4/FP8/BF16 KV',
      caps: ['Vision (ViT-G/14)', 'Runtime LoRA', 'Unified Tap v1', 'SelfIE & Lenses'],
      ctl: 'autobrane-ctl load muse && autobrane-ctl lora muse'
    },
    {
      id: 'inkling',
      idx: '5',
      code: 'INKL',
      name: 'Inkling-2',
      key: 'inkling',
      port: ':8013 (Legacy)',
      logo: 'assets/models/logo_inkling.svg',
      colorVar: '--m-inkl',
      summary: 'Looped-decoder flagship supporting 3–18× Macro-Breath inference with a rank-256 GPU Procrustes + Halpern/Mann bridge (breath_bridge.cu). Ships TQ4/LoopDelta-TQ/BMS KV caches, DSpark, ViT-20 vision, ModalityBus, and runtime MoE/dense LoRA.',
      kernel: 'Macro-Breath LoopExtension · Procrustes+Halpern · TQ4/LoopDelta-TQ · ViT-20',
      quant: 'NVFP4 Experts · LoopDelta KV · 512K ctx',
      caps: ['Macro-Breath 3–18×', 'Runtime LoRA', 'Vision (ViT-20)', 'Unified Tap v1', 'LoopExtension'],
      ctl: 'autobrane-ctl loop-calibrate inkling --passes 6 --rank 256 --save'
    },
    {
      id: 'choir',
      idx: '6',
      code: 'CHR',
      name: 'Choir Toroid',
      key: 'choir',
      port: ':8011 (Legacy)',
      logo: 'assets/models/logo_choir.svg',
      colorVar: '--m-chr',
      summary: 'Pure C++20/CUDA toroidal transformer (formerly Braid; /v1/braid/* aliases retained) with 40L Block AttnRes 2-step Simplex Energy Routing. Adds dedicated Studio Selves & Links tabs for StrandDelta, StrandLink, and StrandMerge topology, and Xeno-grafting targets evaluated across 9,165 zero-shot items.',
      kernel: '40L Block AttnRes · 2-step Simplex Energy Routing · StrandDelta/Link/Merge',
      quant: 'BF16 Native · Toroid Selves & Links',
      caps: ['Selves & Links UI', 'Xeno-Graft Target', 'Unified Tap v1', 'StrandLink'],
      ctl: 'autobrane-ctl load choir'
    },
    {
      id: 'cascade',
      idx: '7',
      code: 'CSCD',
      name: 'NVIDIA Nemotron Cascade 3',
      key: 'nemotron_cascade',
      port: ':8019 (Legacy)',
      logo: 'assets/models/logo_nvidia.svg',
      colorVar: '--m-cscd',
      summary: 'Hybrid Mamba-2 (M) + NoPE GQA (*) + ReLU² 128-expert top-6 MoE (E) backend with a built-in zero-Python HTTPS HuggingFace downloader and GPU BF16 → NVFP4 first-time packer (~15.5 GB resident). Validated as a cross-architecture Target-Attractor OT transfer recipient from Qwen 4 (−0.0124 ΔNLL, zero Cascade teacher traces).',
      kernel: 'Hybrid Mamba-2 + NoPE GQA + ReLU² 128-exp top-6 MoE',
      quant: 'NVFP4 Packed (~15.5 GB) · FP8 KV',
      caps: ['Native HF Packer', 'Control-Brane', 'Target-Attractor OT', 'Unified Tap v1'],
      ctl: './build/apps/pack/autobrane-pack --repo nvidia/Nemotron-Labs-Cascade-3-30B-A3B'
    },
    {
      id: 'daughter',
      idx: '8',
      code: 'EIM1',
      name: 'Daughter (EIM-1)',
      key: 'daughter',
      port: ':8020 (Legacy)',
      logo: 'assets/models/logo_daughter.svg',
      colorVar: '--m-eim1',
      summary: 'Compact host-FP64 mechanistic interpretability backend (Sauers/daughter-eim1) with factored word + meaning @ descriptor embeddings and unembeddings. Useful as a lightweight, exact-precision laboratory model for geometry inspection, logit/Jacobian experiments, and Unified Tap v1 verification with minimal VRAM footprint.',
      kernel: 'Exact Host FP64 · Factored Descriptor Embeddings',
      quant: 'FP64 / FP32 · V=384, H=128 (default)',
      caps: ['Exact FP64', 'Unified Tap v1', 'Lightest Footprint', 'Studio Tab 8'],
      ctl: 'autobrane-ctl load daughter'
    }
  ];

  const GALLERY_SHOTS = [
    {
      src: 'assets/thick_brane/01_thick_brane_hero_slab.png',
      cat: 'new',
      tag: 'Thick Brane · Slab',
      title: 'Thick Brane Flat Slab (Qwen 4 · L29)',
      desc: 'Signed bipolar decomposition of OOB 86.2% in native R^2048: 60.9% above-crust (+y xeno/op/dense bulk, eRank⊥ 37.4), 25.6% verbal crust (y=0), and 13.5% machinery keel (−y).'
    },
    {
      src: 'assets/control_branes/cb_flow_daylight.png',
      cat: 'new',
      tag: 'Control-Brane · Light',
      title: 'Control-Brane 3D Flow Quiver — Daylight Matte Stone',
      desc: 'Optimal-Transport flow field rendered over the 256D cortical terrain in Studio’s default Daylight Stone wireframe. Amber arrows mark active drift gating (g > 0.52).'
    },
    {
      src: 'assets/control_branes/cb_flow_dark.png',
      cat: 'new',
      tag: 'Control-Brane · Dark',
      title: 'Control-Brane 3D Flow Quiver — Obsidian Dark',
      desc: 'Same live Bures-Wasserstein OT Control-Brane operator toggled to Obsidian Dark mode (#050507) with surgical amber/cyan quiver vectors and CB α slider.'
    },
    {
      src: 'assets/thick_brane/03_thick_brane_planet_cutaway.png',
      cat: 'new',
      tag: 'Thick Brane · Planet',
      title: '3D Planet Cutaway (Atmosphere vs Mantle)',
      desc: 'Wraps the 120 × 60 verbal crust into a translucent shell exposing the inner −y machinery mantle and outer +y orbit of Living Library ξ atoms.'
    },
    {
      src: 'assets/thick_brane/04_thick_brane_bulk_pca.png',
      cat: 'new',
      tag: 'Thick Brane · PCA',
      title: 'Bulk PCA Unfolding of Orthogonal Complement',
      desc: 'Real-time Jacobi eigendecomposition unfolds stacked verbal-peak trajectories into the top-2 principal directions of h⊥ inside R^2048.'
    },
    {
      src: 'assets/thick_brane/05_flightB_xeno_above.png',
      cat: 'new',
      tag: 'Flight B · +y Xeno',
      title: 'Token "ical" Elevated Above Crust (y = +0.37)',
      desc: 'Legacy OOB 84.6%: 8.0% of total residual variance concentrates in causal xeno atom xi_0016 (145.44× knockout ratio) with 54.8% total variance above the crust.'
    },
    {
      src: 'assets/thick_brane/06_flightB_machinery_below.png',
      cat: 'new',
      tag: 'Flight B · −y Mach',
      title: 'Token "committee" Sunk Into Machinery Keel (y = −0.15)',
      desc: 'Higher legacy OOB (86.5%), opposite sign: 39.0% sits below the crust in the always-on machinery bus above xi_0001 (97.5% firing, 182.46× causal ratio).'
    },
    {
      src: 'assets/thick_brane/02_thick_brane_drawer_xeno.png',
      cat: 'new',
      tag: 'Space Reps Drawer',
      title: 'Synced Space Representations Drawer (+y / 0 / −y)',
      desc: 'Filter 34 live representations across upper bulk, verbal crust landmarks, and below-crust plumbing with synchronized 3D diamond highlighting and AUROC/KL telemetry.'
    },
    {
      src: 'assets/screenshots/autobrane_causal_arcs.png',
      cat: 'core',
      tag: 'Causal Arcs · Light',
      title: '3D Autobrane + Thought Chain Causal Arcs',
      desc: 'Loom lineage flight overlaid with verified Thought Chain causal arcs and locked Sculpt pins in Daylight Matte Stone wireframe UI.'
    },
    {
      src: 'assets/screenshots/xenobrane_observatory.png',
      cat: 'core',
      tag: 'Xenobrane · Light',
      title: 'Xenobrane Cross-Model Observatory — Daylight Stone',
      desc: 'Multi-model Procrustes alignment flight comparing architectures side by side with concept pin porting across models.'
    },
    {
      src: 'assets/screenshots/xenobrane_observatory_dark.png',
      cat: 'core',
      tag: 'Xenobrane · Dark',
      title: 'Xenobrane Cross-Model Observatory — Obsidian Dark',
      desc: 'Obsidian Dark view with pinned cross-model concepts and live QWN4 / DSK4 pin porting controls.'
    },
    {
      src: 'assets/screenshots/activation_loom.png',
      cat: 'core',
      tag: 'Loom · Light',
      title: 'Activation-Guided Loom & 5-Lane Ribbon',
      desc: 'Branching counterfactual DAG, clickable transcript navigation, and Sparse Stratified Activation Ribbon (L0 Emitted → L4 Epistemic OOB Split).'
    },
    {
      src: 'assets/screenshots/lens_swap_brane.png',
      cat: 'core',
      tag: 'Lens · Swap',
      title: 'Swap × 256D Brane Interchange Patching',
      desc: 'Contrastive (layer × token) recovery heatmap with FULL Δh / 256D BRANE / OOB h⊥ subspace isolation and 1-click Sculpt pin arming.'
    },
    {
      src: 'assets/screenshots/lens_logit_race.png',
      cat: 'core',
      tag: 'Lens · Race',
      title: 'Logit Race Exact Linear Residual Ledger',
      desc: '2D margin walk decomposed layer-by-layer into 256D Brane, OOB h⊥, and ξ atom contributions.'
    },
    {
      src: 'assets/screenshots/lens_thought_chain.png',
      cat: 'core',
      tag: 'Lens · Chain',
      title: 'Thought Chain Causal Graph & Random Controls',
      desc: 'Multi-layer stream knockouts with same-position geometry subtraction, hover-to-lesion sparklines, and 2× matched-norm random controls.'
    },
    {
      src: 'assets/screenshots/logit_3d_volume.png',
      cat: 'core',
      tag: 'Lens · J-Volume',
      title: 'Logit Lens 3D J-Volume',
      desc: 'Orbitable pos × layer × rank probability landscape with golden target probability spine.'
    },
    {
      src: 'assets/screenshots/space_xi_elevation.png',
      cat: 'core',
      tag: 'Space · View C',
      title: 'Vocabulary Space View C (ξ Elevation)',
      desc: 'Non-verbal ξ atoms lifted above the 2D UMAP vocabulary floor by their exact cosine distance (1 − max cos(ξ, w)) to the nearest word.'
    },
    {
      src: 'assets/screenshots/decision_lab_pmi.png',
      cat: 'core',
      tag: 'Decisions · PMI',
      title: 'Decision Lab (Zero Output Tokens)',
      desc: 'Batch rubric classification with surface-variant LogSumExp pooling, null-context PMI debiasing, and full-vocab valid_mass guardrails.'
    },
    {
      src: 'assets/screenshots/autothink_router.png',
      cat: 'core',
      tag: 'Auto-Think',
      title: 'Continuous Auto-Think Router Studio',
      desc: '5-tier effort rubric mapped continuously to a thinking-token budget with live curve simulation.'
    }
  ];

  // ── Theme Switcher ────────────────────────────────────────────────────────
  function getTheme() {
    const saved = localStorage.getItem(THEME_KEY);
    return saved === 'dark' ? 'dark' : 'light';
  }

  function applyTheme(theme) {
    document.documentElement.setAttribute('data-theme', theme);
    try { localStorage.setItem(THEME_KEY, theme); } catch (_) {}

    const btnLabel = document.getElementById('themeLabel');
    if (btnLabel) btnLabel.textContent = theme === 'dark' ? 'Daylight' : 'Obsidian';

    const cbImg = document.getElementById('cbFlowImg');
    const cbMode = document.getElementById('cbFlowMode');
    if (cbImg) {
      cbImg.src = theme === 'dark'
        ? 'assets/control_branes/cb_flow_dark.png'
        : 'assets/control_branes/cb_flow_daylight.png';
    }
    if (cbMode) {
      cbMode.textContent = theme === 'dark' ? 'OBSIDIAN DARK' : 'DAYLIGHT STONE';
    }

    drawBraneFrame();
  }

  function initTheme() {
    applyTheme(getTheme());
    const btn = document.getElementById('themeToggle');
    if (btn) {
      btn.addEventListener('click', () => {
        const cur = document.documentElement.getAttribute('data-theme') || 'light';
        applyTheme(cur === 'dark' ? 'light' : 'dark');
      });
    }
  }

  // ── Interactive Model Registry Tabs ───────────────────────────────────────
  function renderModelDetail(m) {
    const detail = document.getElementById('modelDetail');
    if (!detail) return;
    const tagsHtml = m.caps.map((c, idx) => {
      const cls = idx === 0 ? 'tag accent' : (idx === 1 ? 'tag emerald' : 'tag');
      return `<span class="${cls}">${c}</span>`;
    }).join('');

    detail.innerHTML = `
      <div class="model-detail-main">
        <div class="model-detail-head">
          <div class="model-detail-logo" style="border-left: 3px solid var(${m.colorVar});">
            <img src="${m.logo}" alt="${m.name} mark" />
          </div>
          <div>
            <h3 class="model-detail-title">${m.name}</h3>
            <div class="model-detail-sub">TAB ${m.idx} · KEY: <code>${m.key}</code> · ${m.port}</div>
          </div>
        </div>
        <p class="model-detail-desc">${m.summary}</p>
        <div class="tag-row">${tagsHtml}</div>
      </div>
      <div class="model-detail-specs">
        <div class="spec-box full">
          <div class="spec-k">Kernel &amp; Architecture Stack</div>
          <div class="spec-v">${m.kernel}</div>
        </div>
        <div class="spec-box">
          <div class="spec-k">Quant / KV Format</div>
          <div class="spec-v">${m.quant}</div>
        </div>
        <div class="spec-box">
          <div class="spec-k">Default Port</div>
          <div class="spec-v">${m.port}</div>
        </div>
        <div class="spec-box full">
          <div class="spec-k">Quick Command</div>
          <div class="spec-v" style="color: var(${m.colorVar});">${m.ctl}</div>
        </div>
      </div>
    `;
  }

  function initModelTabs() {
    const bar = document.getElementById('modelTabs');
    if (!bar) return;
    bar.innerHTML = MODELS.map((m, i) => `
      <button type="button" class="model-tab ${i === 1 ? 'active' : ''}" data-model="${m.id}" style="--tab-accent: var(${m.colorVar});" role="tab" aria-selected="${i === 1 ? 'true' : 'false'}">
        <img src="${m.logo}" alt="" />
        <span>
          <span class="model-tab-code">${m.code}</span>
          <span class="model-tab-idx">TAB ${m.idx}</span>
        </span>
      </button>
    `).join('');

    renderModelDetail(MODELS[1]);

    bar.addEventListener('click', (e) => {
      const btn = e.target.closest('.model-tab');
      if (!btn) return;
      const m = MODELS.find((x) => x.id === btn.dataset.model);
      if (!m) return;
      bar.querySelectorAll('.model-tab').forEach((b) => {
        const active = b === btn;
        b.classList.toggle('active', active);
        b.setAttribute('aria-selected', active ? 'true' : 'false');
      });
      renderModelDetail(m);
    });
  }

  // ── Capability Category Tabs ──────────────────────────────────────────────
  function initCapTabs() {
    const tabs = document.querySelectorAll('.cap-tab');
    const panels = document.querySelectorAll('.cap-panel');
    tabs.forEach((tab) => {
      tab.addEventListener('click', () => {
        const target = tab.dataset.capTab;
        tabs.forEach((t) => {
          const on = t === tab;
          t.classList.toggle('active', on);
          t.setAttribute('aria-selected', on ? 'true' : 'false');
        });
        panels.forEach((p) => {
          p.hidden = p.dataset.capPanel !== target;
        });
      });
    });
  }

  // ── Gallery + Lightbox ────────────────────────────────────────────────────
  let currentFilter = 'all';
  let visibleShots = [...GALLERY_SHOTS];
  let lbIndex = 0;

  function renderGallery() {
    const grid = document.getElementById('galleryGrid');
    if (!grid) return;
    visibleShots = currentFilter === 'all'
      ? GALLERY_SHOTS
      : GALLERY_SHOTS.filter((s) => s.cat === currentFilter);

    grid.innerHTML = visibleShots.map((s, idx) => `
      <button type="button" class="shot-card" data-shot-idx="${idx}">
        <div class="shot-img-wrap">
          <img src="${s.src}" alt="${s.title}" loading="lazy" />
          <span class="shot-tag">${s.tag}</span>
        </div>
        <div class="shot-meta">
          <div class="shot-title">${s.title}</div>
          <p class="shot-desc">${s.desc}</p>
        </div>
      </button>
    `).join('');
  }

  function openLightbox(idx) {
    const lb = document.getElementById('lightbox');
    if (!lb || !visibleShots.length) return;
    lbIndex = (idx + visibleShots.length) % visibleShots.length;
    const s = visibleShots[lbIndex];
    document.getElementById('lbTitle').textContent = `[${lbIndex + 1}/${visibleShots.length}] ${s.title}`;
    const img = document.getElementById('lbImg');
    img.src = s.src;
    img.alt = s.title;
    document.getElementById('lbCap').textContent = s.desc;
    lb.classList.add('open');
    document.body.style.overflow = 'hidden';
  }

  function closeLightbox() {
    const lb = document.getElementById('lightbox');
    if (!lb) return;
    lb.classList.remove('open');
    document.body.style.overflow = '';
  }

  function initGallery() {
    renderGallery();

    document.querySelectorAll('[data-gallery-filter]').forEach((btn) => {
      btn.addEventListener('click', () => {
        currentFilter = btn.dataset.galleryFilter;
        document.querySelectorAll('[data-gallery-filter]').forEach((b) => {
          b.classList.toggle('active', b === btn);
        });
        renderGallery();
      });
    });

    const grid = document.getElementById('galleryGrid');
    if (grid) {
      grid.addEventListener('click', (e) => {
        const card = e.target.closest('.shot-card');
        if (card) openLightbox(Number(card.dataset.shotIdx));
      });
    }

    document.getElementById('lbClose')?.addEventListener('click', closeLightbox);
    document.getElementById('lbPrev')?.addEventListener('click', () => openLightbox(lbIndex - 1));
    document.getElementById('lbNext')?.addEventListener('click', () => openLightbox(lbIndex + 1));
    document.getElementById('lightbox')?.addEventListener('click', (e) => {
      if (e.target.id === 'lightbox') closeLightbox();
    });
    document.addEventListener('keydown', (e) => {
      const lb = document.getElementById('lightbox');
      if (!lb || !lb.classList.contains('open')) return;
      if (e.key === 'Escape') closeLightbox();
      else if (e.key === 'ArrowLeft') openLightbox(lbIndex - 1);
      else if (e.key === 'ArrowRight') openLightbox(lbIndex + 1);
    });
  }

  // ── Copy Buttons ──────────────────────────────────────────────────────────
  function initCopyButtons() {
    document.querySelectorAll('.copy-btn').forEach((btn) => {
      btn.addEventListener('click', async () => {
        const pre = btn.closest('.code-panel')?.querySelector('pre');
        if (!pre) return;
        const text = pre.innerText.trim();
        try {
          await navigator.clipboard.writeText(text);
        } catch (_) {
          const ta = document.createElement('textarea');
          ta.value = text;
          document.body.appendChild(ta);
          ta.select();
          document.execCommand('copy');
          ta.remove();
        }
        const old = btn.textContent;
        btn.textContent = 'Copied';
        btn.classList.add('copied');
        setTimeout(() => {
          btn.textContent = old;
          btn.classList.remove('copied');
        }, 1400);
      });
    });
  }

  // ── Interactive 3D Thick-Brane Wireframe Canvas ───────────────────────────
  const state = {
    yaw: -0.58,
    pitch: 0.44,
    spin: !window.matchMedia('(prefers-reduced-motion: reduce)').matches,
    planet: false,
    showXeno: true,
    showCrust: true,
    showMach: true,
    showFlow: true,
    dragging: false,
    lastX: 0,
    lastY: 0,
    phase: 0
  };

  function hCrust(u, v) {
    const p1 = 0.96 * Math.exp(-(((u + 0.25) ** 2) / 0.14 + ((v + 0.1) ** 2) / 0.18));
    const p2 = 0.72 * Math.exp(-(((u - 0.42) ** 2) / 0.11 + ((v - 0.22) ** 2) / 0.16));
    const p3 = 0.56 * Math.exp(-(((u + 0.55) ** 2) / 0.16 + ((v - 0.42) ** 2) / 0.14));
    const p4 = 0.46 * Math.exp(-(((u - 0.12) ** 2) / 0.09 + ((v + 0.52) ** 2) / 0.11));
    const ridge = 0.12 * Math.sin(u * 4.4) * Math.cos(v * 3.6) * Math.exp(-(u * u + v * v) * 0.55);
    return (p1 + p2 + p3 + p4 + ridge);
  }

  function hXeno(u, v, t) {
    const pulse = 1 + 0.08 * Math.sin(t * 1.4 + u * 2.2 - v * 1.7);
    const a = 0.80 * Math.exp(-(((u + 0.12) ** 2) / 0.15 + ((v - 0.12) ** 2) / 0.16));
    const b = 0.52 * Math.exp(-(((u - 0.48) ** 2) / 0.14 + ((v + 0.18) ** 2) / 0.15));
    const c = 0.42 * Math.exp(-(((u + 0.50) ** 2) / 0.18 + ((v + 0.34) ** 2) / 0.15));
    return (0.28 + a + b + c) * pulse;
  }

  function hMach(u, v) {
    const a = 0.48 * Math.exp(-(((u - 0.18) ** 2) / 0.20 + ((v - 0.04) ** 2) / 0.22));
    const b = 0.30 * Math.exp(-(((u + 0.34) ** 2) / 0.22 + ((v - 0.30) ** 2) / 0.18));
    return -(0.24 + a + b);
  }

  let canvas, ctx;

  function projectPoint(u, v, y, w, h) {
    let x3, y3, z3;
    if (state.planet) {
      // Wrap [-1, 1] x [-1, 1] into a cutaway sphere (leaving a front window open)
      const lon = u * Math.PI * 0.82;
      const lat = v * Math.PI * 0.44;
      const R = 0.72 + y * 0.24;
      x3 = R * Math.cos(lat) * Math.sin(lon);
      y3 = R * Math.sin(lat);
      z3 = R * Math.cos(lat) * Math.cos(lon);
    } else {
      x3 = u;
      y3 = y * 0.62 - 0.22;
      z3 = v;
    }

    const cy = Math.cos(state.yaw), sy = Math.sin(state.yaw);
    const cp = Math.cos(state.pitch), sp = Math.sin(state.pitch);
    const rx = x3 * cy - z3 * sy;
    const rz = x3 * sy + z3 * cy;
    const ry = y3 * cp - rz * sp;
    const dz = y3 * sp + rz * cp;

    const scale = Math.min(w, h) * (state.planet ? 0.56 : 0.44);
    const persp = 3.2 / (3.2 + dz * 0.65);
    return {
      x: w * 0.5 + rx * scale * persp,
      y: h * 0.54 - ry * scale * persp,
      z: dz
    };
  }

  function getPal() {
    const dark = document.documentElement.getAttribute('data-theme') === 'dark';
    return dark
      ? {
          bg: '#030304',
          crustWire: 'rgba(210, 210, 224, 0.58)',
          crustFill: 'rgba(168, 85, 247, 0.14)',
          xeno: '#10B981',
          mach: '#818CF8',
          amber: '#F59E0B',
          cyan: '#38BDF8',
          text: '#F2F2F5',
          panel: '#09090C',
          border: '#26262E'
        }
      : {
          bg: '#DAD9D2',
          crustWire: 'rgba(20, 20, 22, 0.60)',
          crustFill: 'rgba(126, 34, 206, 0.13)',
          xeno: '#047857',
          mach: '#4F46E5',
          amber: '#C97A00',
          cyan: '#0284C7',
          text: '#141416',
          panel: '#E8E7E1',
          border: '#B0AFA7'
        };
  }

  function drawBraneFrame() {
    if (!canvas || !ctx) return;
    const rect = canvas.parentElement.getBoundingClientRect();
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const w = Math.max(240, Math.floor(rect.width));
    const h = Math.max(240, Math.floor(rect.height));
    if (canvas.width !== w * dpr || canvas.height !== h * dpr) {
      canvas.width = w * dpr;
      canvas.height = h * dpr;
      canvas.style.width = w + 'px';
      canvas.style.height = h + 'px';
    }
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);

    const pal = getPal();
    ctx.fillStyle = pal.bg;
    ctx.fillRect(0, 0, w, h);

    // Subtle internal 32px technical crosshair grid
    ctx.strokeStyle = pal.border;
    ctx.globalAlpha = 0.25;
    ctx.lineWidth = 0.7;
    ctx.beginPath();
    for (let x = 32; x < w; x += 32) { ctx.moveTo(x, 0); ctx.lineTo(x, h); }
    for (let y = 32; y < h; y += 32) { ctx.moveTo(0, y); ctx.lineTo(w, y); }
    ctx.stroke();
    ctx.globalAlpha = 1;

    const N = 17;
    const us = Array.from({ length: N }, (_, i) => -1 + (2 * i) / (N - 1));
    const vs = Array.from({ length: N }, (_, j) => -1 + (2 * j) / (N - 1));

    const drawGrid = (heightFn, color, lineWidth, alpha, stride = 1) => {
      ctx.strokeStyle = color;
      ctx.lineWidth = lineWidth;
      ctx.globalAlpha = alpha;
      for (let i = 0; i < N; i += stride) {
        ctx.beginPath();
        for (let j = 0; j < N; j++) {
          const p = projectPoint(us[i], vs[j], heightFn(us[i], vs[j]), w, h);
          if (j === 0) ctx.moveTo(p.x, p.y);
          else ctx.lineTo(p.x, p.y);
        }
        ctx.stroke();
      }
      for (let j = 0; j < N; j += stride) {
        ctx.beginPath();
        for (let i = 0; i < N; i++) {
          const p = projectPoint(us[i], vs[j], heightFn(us[i], vs[j]), w, h);
          if (i === 0) ctx.moveTo(p.x, p.y);
          else ctx.lineTo(p.x, p.y);
        }
        ctx.stroke();
      }
      ctx.globalAlpha = 1;
    };

    if (state.showMach) {
      drawGrid((u, v) => hMach(u, v), pal.mach, 0.85, 0.48, 2);
    }

    if (state.showCrust) {
      // Soft crust facets
      ctx.fillStyle = pal.crustFill;
      for (let i = 0; i < N - 1; i += 2) {
        for (let j = 0; j < N - 1; j += 2) {
          const u0 = us[i], u1 = us[i + 2] ?? us[N - 1];
          const v0 = vs[j], v1 = vs[j + 2] ?? vs[N - 1];
          const a = projectPoint(u0, v0, hCrust(u0, v0), w, h);
          const b = projectPoint(u1, v0, hCrust(u1, v0), w, h);
          const c = projectPoint(u1, v1, hCrust(u1, v1), w, h);
          const d = projectPoint(u0, v1, hCrust(u0, v1), w, h);
          ctx.beginPath();
          ctx.moveTo(a.x, a.y); ctx.lineTo(b.x, b.y);
          ctx.lineTo(c.x, c.y); ctx.lineTo(d.x, d.y);
          ctx.closePath();
          ctx.fill();
        }
      }
      drawGrid((u, v) => hCrust(u, v), pal.crustWire, 0.9, 0.78, 1);
    }

    if (state.showFlow) {
      const arrows = [
        [-0.72, -0.35, 0.16, 0.08, false],
        [-0.54, -0.10, 0.18, 0.02, true],
        [-0.38, 0.25, 0.16, -0.14, true],
        [-0.14, 0.46, 0.14, -0.18, false],
        [0.08, 0.34, 0.15, -0.10, true],
        [0.32, -0.40, -0.14, 0.16, false],
        [0.54, -0.04, -0.15, 0.10, false],
        [0.62, 0.36, -0.16, -0.08, true],
        [-0.08, -0.58, -0.10, 0.18, false]
      ];
      arrows.forEach(([u, v, du, dv, hot]) => {
        const p0 = projectPoint(u, v, hCrust(u, v) + 0.04, w, h);
        const p1 = projectPoint(u + du, v + dv, hCrust(u + du, v + dv) + 0.05, w, h);
        const col = hot ? pal.amber : pal.cyan;
        ctx.strokeStyle = col;
        ctx.fillStyle = col;
        ctx.lineWidth = 1.65;
        ctx.beginPath();
        ctx.moveTo(p0.x, p0.y);
        ctx.lineTo(p1.x, p1.y);
        ctx.stroke();

        const ang = Math.atan2(p1.y - p0.y, p1.x - p0.x);
        const hl = 6;
        ctx.beginPath();
        ctx.moveTo(p1.x, p1.y);
        ctx.lineTo(p1.x - hl * Math.cos(ang - 0.5), p1.y - hl * Math.sin(ang - 0.5));
        ctx.lineTo(p1.x - hl * Math.cos(ang + 0.5), p1.y - hl * Math.sin(ang + 0.5));
        ctx.closePath();
        ctx.fill();
      });
    }

    if (state.showXeno) {
      drawGrid((u, v) => hCrust(u, v) + hXeno(u, v, state.phase), pal.xeno, 0.95, 0.65, 2);

      // Floating xi atoms with dashed stalks
      const atoms = [
        [0.05, -0.24, 0.18, 'ξ_0014 190×', pal.xeno],
        [0.54, 0.24, 0.16, 'ξ_0016 145×', pal.xeno],
        [-0.50, -0.18, 0.14, 'ξ_0007 41×', pal.amber]
      ];
      ctx.font = '600 10px ui-monospace, SFMono-Regular, Menlo, monospace';
      atoms.forEach(([u, v, extra, label, col]) => {
        const pc = projectPoint(u, v, hCrust(u, v), w, h);
        const pa = projectPoint(u, v, hCrust(u, v) + hXeno(u, v, state.phase) + extra, w, h);
        ctx.strokeStyle = col;
        ctx.lineWidth = 0.9;
        ctx.setLineDash([2, 2]);
        ctx.beginPath(); ctx.moveTo(pc.x, pc.y); ctx.lineTo(pa.x, pa.y); ctx.stroke();
        ctx.setLineDash([]);

        ctx.fillStyle = pal.bg;
        ctx.lineWidth = 1.6;
        ctx.beginPath();
        ctx.moveTo(pa.x, pa.y - 5); ctx.lineTo(pa.x + 5, pa.y);
        ctx.lineTo(pa.x, pa.y + 5); ctx.lineTo(pa.x - 5, pa.y);
        ctx.closePath();
        ctx.fill(); ctx.stroke();

        const tw = ctx.measureText(label).width + 10;
        const tx = pa.x + 8;
        const ty = pa.y - 8;
        ctx.fillStyle = pal.panel;
        ctx.fillRect(tx, ty, tw, 16);
        ctx.strokeStyle = col;
        ctx.lineWidth = 0.9;
        ctx.strokeRect(tx, ty, tw, 16);
        ctx.fillStyle = pal.text;
        ctx.fillText(label, tx + 5, ty + 11.5);
      });
    }

    if (state.showMach) {
      const pc = projectPoint(0.22, 0.22, hCrust(0.22, 0.22), w, h);
      const pm = projectPoint(0.22, 0.22, hMach(0.22, 0.22) - 0.12, w, h);
      ctx.strokeStyle = pal.mach;
      ctx.lineWidth = 0.85;
      ctx.setLineDash([2, 2]);
      ctx.beginPath(); ctx.moveTo(pc.x, pc.y); ctx.lineTo(pm.x, pm.y); ctx.stroke();
      ctx.setLineDash([]);
      ctx.fillStyle = pal.bg;
      ctx.fillRect(pm.x - 4, pm.y - 4, 8, 8);
      ctx.strokeRect(pm.x - 4, pm.y - 4, 8, 8);
    }

    const readout = document.getElementById('vpCoords');
    if (readout) {
      const degY = Math.round(((state.yaw * 180) / Math.PI) % 360);
      const degP = Math.round((state.pitch * 180) / Math.PI);
      readout.textContent = `${state.planet ? 'PLANET' : 'SLAB'} · YAW ${degY}° · PITCH ${degP}°`;
    }
  }

  function initBraneCanvas() {
    canvas = document.getElementById('braneCanvas');
    if (!canvas) return;
    ctx = canvas.getContext('2d');

    const wrap = canvas.parentElement;
    wrap.addEventListener('pointerdown', (e) => {
      state.dragging = true;
      state.lastX = e.clientX;
      state.lastY = e.clientY;
      wrap.setPointerCapture(e.pointerId);
    });
    wrap.addEventListener('pointermove', (e) => {
      if (!state.dragging) return;
      const dx = e.clientX - state.lastX;
      const dy = e.clientY - state.lastY;
      state.lastX = e.clientX;
      state.lastY = e.clientY;
      state.yaw += dx * 0.008;
      state.pitch = Math.max(-0.2, Math.min(1.25, state.pitch + dy * 0.007));
      drawBraneFrame();
    });
    wrap.addEventListener('pointerup', () => { state.dragging = false; });
    wrap.addEventListener('pointercancel', () => { state.dragging = false; });

    document.querySelectorAll('[data-vp-toggle]').forEach((btn) => {
      btn.addEventListener('click', () => {
        const k = btn.dataset.vpToggle;
        state[k] = !state[k];
        btn.classList.toggle('active', state[k]);
        drawBraneFrame();
      });
    });

    document.querySelectorAll('[data-vp-mode]').forEach((btn) => {
      btn.addEventListener('click', () => {
        state.planet = btn.dataset.vpMode === 'planet';
        document.querySelectorAll('[data-vp-mode]').forEach((b) => {
          b.classList.toggle('active', b === btn);
        });
        drawBraneFrame();
      });
    });

    window.addEventListener('resize', drawBraneFrame);

    let lastTs = 0;
    function tick(ts) {
      const dt = Math.min(0.05, (ts - lastTs) / 1000 || 0.016);
      lastTs = ts;
      if (state.spin && !state.dragging) {
        state.yaw += dt * 0.14;
        state.phase += dt;
        drawBraneFrame();
      }
      requestAnimationFrame(tick);
    }
    drawBraneFrame();
    requestAnimationFrame(tick);
  }

  document.addEventListener('DOMContentLoaded', () => {
    initTheme();
    initModelTabs();
    initCapTabs();
    initGallery();
    initCopyButtons();
    initBraneCanvas();
  });
})();
