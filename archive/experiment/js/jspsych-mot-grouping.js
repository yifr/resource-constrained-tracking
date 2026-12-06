/**
 * jsPsych plugin for Multiple Object Tracking & Perceptual Grouping (MOT-Grouping)
 *
 * Implements:
 *   1. Smooth HTML5 Canvas playback of hierarchical MOT trajectories (Raw observations: NO trails)
 *   2. Motion observation phase matching model's unlabeled detections
 *   3. Interactive post-motion grouping phase:
 *      - Dragging net / Lasso selection to group multiple dots in one stroke
 *      - Single-dot click for precision adjustment (closest-dot hit testing with overlap resolution)
 *      - Spacebar shortcut to intuitively advance/create the next group
 *      - Visual palette of Okabe-Ito colorblind-friendly colors
 *   4. Replay motion capability (preserves in-progress assignments & logs count)
 *   5. Real-time metric computation: ARI, NMI, Pairwise Agreement, inferred K
 *   6. Practice trial feedback mode
 *
 * Compatible with jsPsych v7/v8.
 */

(function (global) {
  'use strict';

  // Okabe-Ito colorblind-friendly palette (matching Julia visualize.jl)
  const GROUP_COLORS = [
    '#E69F00', // Group 1: Orange
    '#56B4E9', // Group 2: Sky Blue
    '#009E73', // Group 3: Bluish Green
    '#F0E442', // Group 4: Yellow
    '#0072B2', // Group 5: Blue
    '#D55E00', // Group 6: Vermilion
    '#CC79A7', // Group 7: Reddish Purple
    '#999999', // Group 8: Slate Gray
  ];

  // Helper: Convert HEX to RGBA string
  function hexToRgba(hex, alpha) {
    const c = hex.replace('#', '');
    const r = parseInt(c.substring(0, 2), 16);
    const g = parseInt(c.substring(2, 4), 16);
    const b = parseInt(c.substring(4, 6), 16);
    return `rgba(${r}, ${g}, ${b}, ${alpha})`;
  }

  // Point in polygon test (Ray casting algorithm)
  function isPointInPolygon(px, py, poly) {
    if (!poly || poly.length < 3) return false;
    let inside = false;
    for (let i = 0, j = poly.length - 1; i < poly.length; j = i++) {
      const xi = poly[i].x, yi = poly[i].y;
      const xj = poly[j].x, yj = poly[j].y;
      const intersect = ((yi > py) !== (yj > py)) &&
        (px < (xj - xi) * (py - yi) / (yj - yi) + xi);
      if (intersect) inside = !inside;
    }
    return inside;
  }

  // Distance from point to line segment
  function distToSegment(px, py, x1, y1, x2, y2) {
    const l2 = (x2 - x1) * (x2 - x1) + (y2 - y1) * (y2 - y1);
    if (l2 === 0) return Math.hypot(px - x1, py - y1);
    let t = ((px - x1) * (x2 - x1) + (py - y1) * (y2 - y1)) / l2;
    t = Math.max(0, Math.min(1, t));
    return Math.hypot(px - (x1 + t * (x2 - x1)), py - (y1 + t * (y2 - y1)));
  }

  // Adjusted Rand Index (ARI) computation
  function computeARI(labelsTrue, labelsPred) {
    const n = labelsTrue.length;
    if (n <= 1) return 1.0;

    const contingency = {};
    const a = {};
    const b = {};

    for (let i = 0; i < n; i++) {
      const t = labelsTrue[i];
      const p = labelsPred[i];
      contingency[t] = contingency[t] || {};
      contingency[t][p] = (contingency[t][p] || 0) + 1;
      a[t] = (a[t] || 0) + 1;
      b[p] = (b[p] || 0) + 1;
    }

    const comb2 = (k) => (k * (k - 1)) / 2;

    let sumCombContingency = 0;
    for (const t in contingency) {
      for (const p in contingency[t]) {
        sumCombContingency += comb2(contingency[t][p]);
      }
    }

    let sumCombA = 0;
    for (const t in a) sumCombA += comb2(a[t]);

    let sumCombB = 0;
    for (const p in b) sumCombB += comb2(b[p]);

    const combN = comb2(n);
    const expectedIndex = (sumCombA * sumCombB) / combN;
    const maxIndex = 0.5 * (sumCombA + sumCombB);
    const denominator = maxIndex - expectedIndex;

    if (denominator === 0) return 1.0;
    return (sumCombContingency - expectedIndex) / denominator;
  }

  // Canonicalize partition labels to 1..K based on order of appearance
  function canonicalize(labels) {
    const map = new Map();
    let nextId = 1;
    return labels.map(l => {
      if (l === 0 || l === null || l === undefined) return 0;
      if (!map.has(l)) {
        map.set(l, nextId++);
      }
      return map.get(l);
    });
  }

  class MotGroupingPlugin {
    constructor(jsPsych) {
      this.jsPsych = jsPsych;
    }

    trial(display_element, trial) {
      // Resolve stimulus
      let stimulus = trial.stimulus;
      if (typeof stimulus === 'string' && window.PRELOADED_STIMULI && window.PRELOADED_STIMULI[stimulus]) {
        stimulus = window.PRELOADED_STIMULI[stimulus];
      }

      if (!stimulus || !stimulus.positions) {
        display_element.innerHTML = `<div class="error-msg">Error: Stimulus data missing or invalid.</div>`;
        setTimeout(() => this.jsPsych.finishTrial({ error: 'Missing stimulus' }), 1000);
        return;
      }

      // Configuration parameters
      const arenaWidth = trial.arena_width || 580;
      const arenaHeight = trial.arena_height || 580;
      // Adjusted dotRadius to prevent overlapping visual clutter
      const dotRadius = trial.dot_radius || 6.5;
      const playbackSpeed = trial.playback_speed || 1.5;
      const maxGroups = trial.max_groups || 8;
      const isPractice = trial.is_practice || false;
      const prompt = trial.prompt || 'Watch how the dots move, then group the dots that belong together.';

      const positions = stimulus.positions; // [T][N][2]
      const velocities = stimulus.velocities || [];
      const numFrames = positions.length;
      const numObjects = positions[0].length;
      const trueGroupOf = stimulus.group_of || [];
      const stimConfig = stimulus.config || {};
      const arenaW = stimConfig.width || 20.0;
      const arenaH = stimConfig.height || 20.0;
      const fps = stimConfig.fps || 30;

      // Interaction State
      let currentFrame = 0;
      let phase = 'playing'; // 'playing', 'grouping', 'feedback'
      let activeGroup = 1;
      let assignments = new Array(numObjects).fill(0); // 0 = unassigned, 1..maxGroups
      let hoveredDot = -1;
      let replayCount = 0;
      let observationStartTime = performance.now();
      let groupingStartTime = 0;
      let animFrameId = null;
      let lastTimestamp = 0;
      let accumTime = 0;
      const frameDuration = (1000 / fps) / playbackSpeed;

      // Ellipse Dragging Selection State
      let isMouseDown = false;
      let isDraggingEllipse = false;
      let dragStart = { x: 0, y: 0 };
      let dragCurrent = { x: 0, y: 0 };
      let ellipseHighlightedDots = new Set();
      let toastTimeout = null;

      // Coordinate mapping: from [-W/2, W/2] to [0, arenaWidth]
      const halfW = arenaW / 2;
      const halfH = arenaH / 2;

      function toCanvasX(x, width) {
        return ((x + halfW) / arenaW) * width;
      }
      function toCanvasY(y, height) {
        // Invert Y so +Y is upwards matching math/Makie
        return (1.0 - (y + halfH) / arenaH) * height;
      }

      // Render trial UI shell
      display_element.innerHTML = `
        <div class="mot-container">
          <div class="mot-header">
            <h3 class="mot-title">${isPractice ? '🎯 Practice Trial' : 'Experiment Trial'}</h3>
            <div class="mot-prompt" id="mot-prompt">${prompt}</div>
          </div>

          <div class="mot-stage-layout">
            <!-- Canvas viewport -->
            <div class="mot-canvas-wrapper" style="width: ${arenaWidth}px; height: ${arenaHeight}px;">
              <canvas id="mot-canvas" width="${arenaWidth}" height="${arenaHeight}"></canvas>
              <!-- Floating on-canvas toast notification -->
              <div id="mot-toast" class="mot-toast"></div>
            </div>

            <!-- Response control panel -->
            <div class="mot-controls" id="mot-controls" style="display: none;">
              <div class="palette-panel">
                <div class="palette-header-row">
                  <div class="palette-title">Group Palette</div>
                  <button class="btn-new-group" id="btn-space-group" title="Shortcut: Press Spacebar">
                    + New Group <kbd>Space</kbd>
                  </button>
                </div>
                <div class="palette-chips" id="palette-chips"></div>
              </div>

              <div class="status-panel">
                <div class="status-metric">
                  <span class="metric-label">Assigned:</span>
                  <span class="metric-val" id="count-assigned">0 / ${numObjects}</span>
                </div>
                <div class="status-metric">
                  <span class="metric-label">Groups Created:</span>
                  <span class="metric-val" id="count-groups">0</span>
                </div>
              </div>

              <div class="action-buttons">
                <button class="mot-btn secondary" id="btn-clear" title="Reset all dot assignments">
                  ⟲ Clear All
                </button>
                <button class="mot-btn primary" id="btn-submit" disabled title="Confirm your grouping">
                  Confirm & Submit
                </button>
              </div>

              <div class="mot-tips">
                <span>✨ <strong>Ellipse Drag:</strong> Drag diagonally across a cluster to draw an ellipse around multiple dots!</span>
                <br><br>
                <span>⌨️ Press <kbd>Space</kbd> to add a new group, or keys <kbd>1</kbd>–<kbd>${Math.min(maxGroups, 8)}</kbd> to jump.</span>
              </div>
            </div>
          </div>

          <!-- Bottom progress & observation bar -->
          <div class="mot-bottom-status" id="bottom-status">
            <div class="progress-bar-container">
              <div class="progress-bar-fill" id="mot-progress-fill"></div>
            </div>
            <div class="progress-label" id="progress-text">Observing motion...</div>
          </div>
        </div>
      `;

      const canvas = display_element.querySelector('#mot-canvas');
      const ctx = canvas.getContext('2d');
      const controlsEl = display_element.querySelector('#mot-controls');
      const paletteChipsEl = display_element.querySelector('#palette-chips');
      const btnSpaceGroup = display_element.querySelector('#btn-space-group');
      const countAssignedEl = display_element.querySelector('#count-assigned');
      const countGroupsEl = display_element.querySelector('#count-groups');
      const btnClear = display_element.querySelector('#btn-clear');
      const btnSubmit = display_element.querySelector('#btn-submit');
      const progressFillEl = display_element.querySelector('#mot-progress-fill');
      const progressTextEl = display_element.querySelector('#progress-text');
      const promptEl = display_element.querySelector('#mot-prompt');
      const toastEl = display_element.querySelector('#mot-toast');

      // High DPI scaling
      const dpr = window.devicePixelRatio || 1;
      canvas.width = arenaWidth * dpr;
      canvas.height = arenaHeight * dpr;
      ctx.scale(dpr, dpr);

      // Toast notification helper
      function showToast(message, color = null) {
        if (!toastEl) return;
        toastEl.textContent = message;
        if (color) {
          toastEl.style.borderLeft = `4px solid ${color}`;
        } else {
          toastEl.style.borderLeft = `4px solid #3b82f6`;
        }
        toastEl.classList.add('visible');
        if (toastTimeout) clearTimeout(toastTimeout);
        toastTimeout = setTimeout(() => {
          toastEl.classList.remove('visible');
        }, 1600);
      }

      // Cycle to the next group or create new group
      function advanceToNextGroup() {
        // Find next group
        let nextG = activeGroup + 1;
        if (nextG > maxGroups) {
          // Wrap around to the first group with 0 dots, or 1
          const emptyG = [1, 2, 3, 4, 5, 6, 7, 8].slice(0, maxGroups).find(g => !assignments.includes(g));
          nextG = emptyG || 1;
        }
        activeGroup = nextG;
        renderPalette();
        const color = GROUP_COLORS[activeGroup - 1];
        showToast(`Active: Group ${activeGroup} (Color: ${getGroupName(activeGroup)})`, color);
        drawFrame(numFrames - 1, true);
      }

      function getGroupName(g) {
        const names = ['Orange', 'Sky Blue', 'Green', 'Yellow', 'Blue', 'Vermilion', 'Purple', 'Gray'];
        return names[g - 1] || `Group ${g}`;
      }

      // Initialize Palette UI
      function renderPalette() {
        paletteChipsEl.innerHTML = '';
        for (let g = 1; g <= Math.min(maxGroups, GROUP_COLORS.length); g++) {
          const color = GROUP_COLORS[g - 1];
          const assignedInGroup = assignments.filter(a => a === g).length;
          const chip = document.createElement('div');
          chip.className = `palette-chip ${g === activeGroup ? 'active' : ''}`;
          chip.dataset.group = g;
          chip.innerHTML = `
            <span class="chip-color" style="background: ${color};"></span>
            <span class="chip-label">Group ${g}</span>
            <span class="chip-key">[${g}]</span>
            <span class="chip-count" id="chip-count-${g}">(${assignedInGroup})</span>
          `;
          chip.addEventListener('click', () => {
            activeGroup = g;
            renderPalette();
            drawFrame(numFrames - 1, true);
          });
          paletteChipsEl.appendChild(chip);
        }
      }

      function updateStatus() {
        const assignedCount = assignments.filter(a => a > 0).length;
        const distinctGroups = new Set(assignments.filter(a => a > 0)).size;
        countAssignedEl.textContent = `${assignedCount} / ${numObjects}`;
        countGroupsEl.textContent = `${distinctGroups}`;

        for (let g = 1; g <= maxGroups; g++) {
          const el = display_element.querySelector(`#chip-count-${g}`);
          if (el) {
            const count = assignments.filter(a => a === g).length;
            el.textContent = `(${count})`;
          }
        }

        const canSubmit = assignedCount === numObjects || (!trial.require_all_assigned && assignedCount > 0);
        btnSubmit.disabled = !canSubmit;
        if (canSubmit) {
          btnSubmit.classList.add('pulse');
        } else {
          btnSubmit.classList.remove('pulse');
        }
      }

      // Test which dots fall inside the dragged ellipse selection
      function getDotsInEllipse(cx, cy, rx, ry) {
        if (rx < 4 && ry < 4) return new Set();
        const curPos = positions[numFrames - 1];
        const enclosed = new Set();
        const margin = dotRadius + 3;
        const effRx = Math.max(1, rx + margin);
        const effRy = Math.max(1, ry + margin);

        for (let i = 0; i < numObjects; i++) {
          const px = toCanvasX(curPos[i][0], arenaWidth);
          const py = toCanvasY(curPos[i][1], arenaHeight);
          const normDist = ((px - cx) * (px - cx)) / (effRx * effRx) + ((py - cy) * (py - cy)) / (effRy * effRy);
          if (normDist <= 1.0) {
            enclosed.add(i);
          }
        }
        return enclosed;
      }

      // Drawing routine
      function drawFrame(fIdx, isResponsePhase = false) {
        ctx.clearRect(0, 0, arenaWidth, arenaHeight);

        // Arena background (clean neutral dark slate)
        ctx.fillStyle = '#16171d';
        ctx.fillRect(0, 0, arenaWidth, arenaHeight);

        // Subtle arena center crosshair
        ctx.strokeStyle = 'rgba(255, 255, 255, 0.04)';
        ctx.lineWidth = 1;
        ctx.beginPath();
        ctx.moveTo(arenaWidth / 2, 0); ctx.lineTo(arenaWidth / 2, arenaHeight);
        ctx.moveTo(0, arenaHeight / 2); ctx.lineTo(arenaWidth, arenaHeight / 2);
        ctx.stroke();

        const currentPos = positions[fIdx];

        // --- RAW OBSERVATIONS: NO TRAILS during motion playback! ---
        // (Exact match to model's unlabeled position observations)

        // Draw dots with proper Z-ordering to eliminate overlapping glitches
        // Layer 1: Unassigned dots
        // Layer 2: Assigned dots
        // Layer 3: Lasso-highlighted & hovered dots (drawn on top with highlight ring)
        const dotIndices = Array.from({ length: numObjects }, (_, i) => i);

        // Sort so assigned dots draw over unassigned, and hovered/ellipse selected draw last
        dotIndices.sort((a, b) => {
          const aActive = (hoveredDot === a || ellipseHighlightedDots.has(a)) ? 2 : (assignments[a] > 0 ? 1 : 0);
          const bActive = (hoveredDot === b || ellipseHighlightedDots.has(b)) ? 2 : (assignments[b] > 0 ? 1 : 0);
          return aActive - bActive;
        });

        for (const i of dotIndices) {
          const cx = toCanvasX(currentPos[i][0], arenaWidth);
          const cy = toCanvasY(currentPos[i][1], arenaHeight);
          const assignedG = assignments[i];
          const isEllipseSelected = isResponsePhase && ellipseHighlightedDots.has(i);
          const isHovered = (isResponsePhase && hoveredDot === i && !isDraggingEllipse);

          ctx.save();

          // Selection highlight halo (for hovered or ellipse-selected dots)
          if (isHovered || isEllipseSelected) {
            ctx.beginPath();
            ctx.arc(cx, cy, dotRadius + 5, 0, Math.PI * 2);
            ctx.strokeStyle = isEllipseSelected ? GROUP_COLORS[activeGroup - 1] : '#ffffff';
            ctx.lineWidth = 2;
            ctx.setLineDash(isEllipseSelected ? [] : [3, 3]);
            ctx.stroke();
            ctx.setLineDash([]);
          }

          // Dot body
          ctx.beginPath();
          ctx.arc(cx, cy, dotRadius, 0, Math.PI * 2);

          if (!isResponsePhase || assignedG === 0) {
            // Unassigned: Clean white circle with subtle dark outline
            if (isEllipseSelected) {
              // Ellipse preview: fill with active group color
              ctx.fillStyle = GROUP_COLORS[activeGroup - 1];
              ctx.fill();
              ctx.strokeStyle = '#ffffff';
              ctx.lineWidth = 2;
              ctx.stroke();
            } else {
              ctx.fillStyle = '#f0f2f8';
              ctx.fill();
              ctx.strokeStyle = '#22232e';
              ctx.lineWidth = 1.5;
              ctx.stroke();
            }
          } else {
            // Assigned: Group color fill
            const color = GROUP_COLORS[assignedG - 1] || '#aaaaaa';
            ctx.fillStyle = color;
            ctx.fill();
            ctx.strokeStyle = '#000000';
            ctx.lineWidth = 1.8;
            ctx.stroke();

            // Centered group badge / number
            ctx.fillStyle = '#ffffff';
            ctx.font = 'bold 9px Inter, system-ui, sans-serif';
            ctx.textAlign = 'center';
            ctx.textBaseline = 'middle';
            ctx.shadowColor = 'rgba(0,0,0,0.9)';
            ctx.shadowBlur = 3;
            ctx.fillText(String(assignedG), cx, cy + 0.5);
          }

          ctx.restore();
        }

        // Draw the Dragged Ellipse if active
        if (isResponsePhase && isDraggingEllipse && (Math.abs(dragCurrent.x - dragStart.x) > 5 || Math.abs(dragCurrent.y - dragStart.y) > 5)) {
          ctx.save();
          const activeColor = GROUP_COLORS[activeGroup - 1];
          const x1 = dragStart.x, y1 = dragStart.y;
          const x2 = dragCurrent.x, y2 = dragCurrent.y;
          const cx = (x1 + x2) / 2;
          const cy = (y1 + y2) / 2;
          const rx = Math.max(1, Math.abs(x2 - x1) / 2);
          const ry = Math.max(1, Math.abs(y2 - y1) / 2);

          // 1. Subtle bounding box guide
          ctx.strokeStyle = 'rgba(255, 255, 255, 0.08)';
          ctx.lineWidth = 1;
          ctx.setLineDash([3, 3]);
          const minX = Math.min(x1, x2), minY = Math.min(y1, y2);
          ctx.strokeRect(minX, minY, Math.abs(x2 - x1), Math.abs(y2 - y1));

          // 2. Translucent ellipse disk
          ctx.beginPath();
          ctx.ellipse(cx, cy, rx, ry, 0, 0, Math.PI * 2);
          ctx.fillStyle = hexToRgba(activeColor, 0.16);
          ctx.fill();

          // 3. Crisp dashed boundary ring
          ctx.strokeStyle = activeColor;
          ctx.lineWidth = 2;
          ctx.setLineDash([6, 4]);
          ctx.stroke();

          // 4. Drag corner anchors
          ctx.fillStyle = '#ffffff';
          ctx.beginPath(); ctx.arc(x1, y1, 3.5, 0, Math.PI * 2); ctx.fill();
          ctx.beginPath(); ctx.arc(x2, y2, 3.5, 0, Math.PI * 2); ctx.fill();

          // 5. Selected count badge above ellipse
          if (ellipseHighlightedDots.size > 0) {
            ctx.fillStyle = '#ffffff';
            ctx.font = 'bold 11px Inter, system-ui, sans-serif';
            ctx.textAlign = 'center';
            ctx.textBaseline = 'bottom';
            ctx.shadowColor = 'rgba(0,0,0,0.9)';
            ctx.shadowBlur = 4;
            ctx.fillText(`${ellipseHighlightedDots.size} selected`, cx, Math.min(y1, y2) - 6);
          }

          ctx.restore();
        }
      }

      // Animation playback loop (Motion Phase)
      function animate(timestamp) {
        if (!lastTimestamp) lastTimestamp = timestamp;
        const delta = timestamp - lastTimestamp;
        lastTimestamp = timestamp;
        accumTime += delta;

        while (accumTime >= frameDuration) {
          currentFrame++;
          accumTime -= frameDuration;
        }

        const progress = Math.min(1.0, currentFrame / (numFrames - 1));
        progressFillEl.style.width = `${(progress * 100).toFixed(1)}%`;

        if (currentFrame >= numFrames - 1) {
          currentFrame = numFrames - 1;
          drawFrame(currentFrame, true);
          enterGroupingPhase();
          return;
        }

        drawFrame(currentFrame, false);
        animFrameId = requestAnimationFrame(animate);
      }

      function startPlayback() {
        phase = 'playing';
        currentFrame = 0;
        accumTime = 0;
        lastTimestamp = 0;
        controlsEl.style.display = 'none';
        progressTextEl.textContent = replayCount > 0 ? 'Replaying motion...' : 'Observing motion...';
        promptEl.textContent = 'Observe the motion carefully. Identify dots that move together.';
        animFrameId = requestAnimationFrame(animate);
      }

      function enterGroupingPhase() {
        phase = 'grouping';
        if (groupingStartTime === 0) {
          groupingStartTime = performance.now();
        }
        controlsEl.style.display = 'flex';
        progressTextEl.textContent = 'Motion complete. Drag an ellipse around dots to group them, or click individual dots.';
        promptEl.textContent = 'Group the dots by shared motion. Drag an ellipse around groups or click to assign.';
        renderPalette();
        updateStatus();
        drawFrame(numFrames - 1, true);
      }

      // Accurate Closest-Dot Hit Testing (Resolves overlapping ambiguity)
      function getClosestDotAtMouse(mx, my) {
        const lastPos = positions[numFrames - 1];
        let closestIdx = -1;
        let closestDist = Infinity;
        const maxHitDist = Math.max(dotRadius * 2.2, 16); // generous tolerance

        for (let i = 0; i < numObjects; i++) {
          const cx = toCanvasX(lastPos[i][0], arenaWidth);
          const cy = toCanvasY(lastPos[i][1], arenaHeight);
          const dist = Math.hypot(mx - cx, my - cy);
          if (dist < closestDist) {
            closestDist = dist;
            closestIdx = i;
          }
        }
        return closestDist <= maxHitDist ? closestIdx : -1;
      }

      function getCanvasCoords(e) {
        const rect = canvas.getBoundingClientRect();
        return {
          x: e.clientX - rect.left,
          y: e.clientY - rect.top
        };
      }

      // Mouse Listeners for Ellipse Drag Selection & Precision Clicking
      canvas.addEventListener('mousedown', (e) => {
        if (phase !== 'grouping' || e.button !== 0) return;
        const pos = getCanvasCoords(e);
        isMouseDown = true;
        isDraggingEllipse = false;
        dragStart = pos;
        dragCurrent = pos;
        ellipseHighlightedDots.clear();
      });

      window.addEventListener('mousemove', (e) => {
        if (phase !== 'grouping') return;
        const pos = getCanvasCoords(e);

        if (isMouseDown) {
          dragCurrent = pos;
          const x1 = dragStart.x, y1 = dragStart.y;
          const x2 = dragCurrent.x, y2 = dragCurrent.y;
          const cx = (x1 + x2) / 2;
          const cy = (y1 + y2) / 2;
          const rx = Math.abs(x2 - x1) / 2;
          const ry = Math.abs(y2 - y1) / 2;

          if (Math.max(rx, ry) > 4) {
            isDraggingEllipse = true;
            canvas.style.cursor = 'crosshair';
            ellipseHighlightedDots = getDotsInEllipse(cx, cy, rx, ry);
            drawFrame(numFrames - 1, true);
          }
        } else {
          // Hover update
          const dotIdx = getClosestDotAtMouse(pos.x, pos.y);
          if (dotIdx !== hoveredDot) {
            hoveredDot = dotIdx;
            canvas.style.cursor = hoveredDot >= 0 ? 'pointer' : 'default';
            drawFrame(numFrames - 1, true);
          }
        }
      });

      window.addEventListener('mouseup', (e) => {
        if (phase !== 'grouping' || !isMouseDown) return;
        const pos = getCanvasCoords(e);
        isMouseDown = false;

        const x1 = dragStart.x, y1 = dragStart.y;
        const x2 = pos.x, y2 = pos.y;
        const rx = Math.abs(x2 - x1) / 2;
        const ry = Math.abs(y2 - y1) / 2;

        if (isDraggingEllipse && Math.max(rx, ry) > 6) {
          isDraggingEllipse = false;
          canvas.style.cursor = 'default';
          const cx = (x1 + x2) / 2;
          const cy = (y1 + y2) / 2;
          const enclosed = getDotsInEllipse(cx, cy, rx, ry);

          if (enclosed.size > 0) {
            for (const idx of enclosed) {
              assignments[idx] = activeGroup;
            }
            showToast(`Assigned ${enclosed.size} dot${enclosed.size > 1 ? 's' : ''} to Group ${activeGroup}!`, GROUP_COLORS[activeGroup - 1]);
            updateStatus();
          }

          ellipseHighlightedDots.clear();
          drawFrame(numFrames - 1, true);
        } else {
          // Single Click (if drag was small, <= 6px)
          isDraggingEllipse = false;
          canvas.style.cursor = 'default';
          ellipseHighlightedDots.clear();
          const dotIdx = getClosestDotAtMouse(pos.x, pos.y);
          if (dotIdx >= 0) {
            if (assignments[dotIdx] === activeGroup) {
              assignments[dotIdx] = 0; // Toggle unassign
            } else {
              assignments[dotIdx] = activeGroup;
            }
            updateStatus();
            drawFrame(numFrames - 1, true);
          }
        }
      });

      // Spacebar Button in Palette
      btnSpaceGroup.addEventListener('click', () => {
        if (phase !== 'grouping') return;
        advanceToNextGroup();
      });

      // Keyboard shortcuts: Space for Next Group, 1..8 for Direct Group
      const keyHandler = (e) => {
        if (phase !== 'grouping') return;

        // Spacebar: Advance to next group
        if (e.code === 'Space' || e.key === ' ') {
          e.preventDefault();
          advanceToNextGroup();
          return;
        }

        // Keys 1..8: Select group
        const num = parseInt(e.key);
        if (!isNaN(num) && num >= 1 && num <= Math.min(maxGroups, 8)) {
          activeGroup = num;
          renderPalette();
          const color = GROUP_COLORS[activeGroup - 1];
          showToast(`Active: Group ${activeGroup}`, color);
          drawFrame(numFrames - 1, true);
        }
      };
      window.addEventListener('keydown', keyHandler);

      // Action buttons
      btnClear.addEventListener('click', () => {
        if (phase !== 'grouping') return;
        assignments.fill(0);
        updateStatus();
        showToast('Cleared all assignments');
        drawFrame(numFrames - 1, true);
      });

      btnSubmit.addEventListener('click', () => {
        if (phase !== 'grouping') return;

        // Auto-assign any remaining unassigned dots as singleton individual groups
        const unassigned = assignments.map((a, idx) => a === 0 ? idx : -1).filter(idx => idx >= 0);
        if (unassigned.length > 0) {
          let highestGroup = Math.max(0, ...assignments);
          for (const idx of unassigned) {
            highestGroup++;
            assignments[idx] = highestGroup;
          }
        }

        const groupingEndTime = performance.now();
        const rtGrouping = Math.round(groupingEndTime - groupingStartTime);
        const rtObservation = Math.round(groupingStartTime - observationStartTime);
        const rtTotal = Math.round(groupingEndTime - observationStartTime);

        const canonicalPred = canonicalize(assignments);
        const canonicalTrue = canonicalize(trueGroupOf);
        const ari = computeARI(canonicalTrue, canonicalPred);
        const inferredK = new Set(canonicalPred).size;
        const trueK = new Set(canonicalTrue).size;

        // Compute full pairwise co-assignment matrix
        const pairwiseMatrix = [];
        for (let i = 0; i < numObjects; i++) {
          const row = [];
          for (let j = 0; j < numObjects; j++) {
            row.push(canonicalPred[i] === canonicalPred[j] ? 1 : 0);
          }
          pairwiseMatrix.push(row);
        }

        // Cleanup
        window.removeEventListener('keydown', keyHandler);
        if (animFrameId) cancelAnimationFrame(animFrameId);
        if (toastTimeout) clearTimeout(toastTimeout);

        const trialData = {
          trial_type: 'mot-grouping',
          is_practice: isPractice,
          condition: (trial.data && trial.data.condition) || trial.condition || 'test',
          scenario_title: (stimulus.config && stimulus.config.title) || (trial.data && trial.data.scenario_title) || 'Trial',
          stimulus_key: (trial.data && trial.data.stimulus_key) || (typeof trial.stimulus === 'string' ? trial.stimulus : 'custom'),
          stimulus_seed: stimulus.seed || 0,
          n_objects: numObjects,
          true_n_groups: trueK,
          true_group_of: trueGroupOf,
          human_n_groups: inferredK,
          human_group_of: canonicalPred,
          human_raw_assignments: assignments.slice(),
          human_pairwise_matrix: pairwiseMatrix,
          ari: parseFloat(ari.toFixed(4)),
          k_mismatch: inferredK - trueK,
          rt_observation_ms: rtObservation,
          rt_grouping_ms: rtGrouping,
          rt_total_ms: rtTotal,
          replay_count: replayCount,
          final_positions: positions[numFrames - 1],
          final_velocities: velocities.length > 0 ? velocities[numFrames - 1] : []
        };

        if (isPractice) {
          showPracticeFeedback(trialData, () => {
            this.jsPsych.finishTrial(trialData);
          });
        } else {
          display_element.innerHTML = '';
          this.jsPsych.finishTrial(trialData);
        }
      });

      // Practice feedback viewer
      function showPracticeFeedback(data, onContinue) {
        phase = 'feedback';
        const ariPct = Math.max(0, Math.round(data.ari * 100));
        display_element.innerHTML = `
          <div class="feedback-wrapper">
            <h3>Practice Trial Complete!</h3>
            <div class="feedback-score-card">
              <div class="score-item">
                <span class="score-val">${data.human_n_groups}</span>
                <span class="score-lbl">Groups You Found</span>
              </div>
              <div class="score-divider">vs</div>
              <div class="score-item">
                <span class="score-val">${data.true_n_groups}</span>
                <span class="score-lbl">True Groups</span>
              </div>
              <div class="score-divider">|</div>
              <div class="score-item">
                <span class="score-val">${ariPct}%</span>
                <span class="score-lbl">Grouping Agreement (ARI)</span>
              </div>
            </div>

            <p class="feedback-msg">
              ${data.ari > 0.8
                ? '🌟 Excellent! You accurately grouped the dots by their common motion.'
                : 'Notice how dots moving with the same general speed and direction form cohesive groups.'}
            </p>

            <button class="mot-btn primary" id="btn-feedback-continue">Continue</button>
          </div>
        `;
        display_element.querySelector('#btn-feedback-continue').onclick = onContinue;
      }

      // Launch trial
      startPlayback();
    }
  }

  MotGroupingPlugin.info = {
    name: 'mot-grouping',
    parameters: {
      stimulus: { type: 'object', default: null },
      arena_width: { type: 'int', default: 580 },
      arena_height: { type: 'int', default: 580 },
      dot_radius: { type: 'float', default: 6.5 },
      playback_speed: { type: 'float', default: 1.5 },
      max_groups: { type: 'int', default: 8 },
      is_practice: { type: 'bool', default: false },
      require_all_assigned: { type: 'bool', default: true },
      prompt: { type: 'string', default: null }
    }
  };

  global.jsPsychMotGrouping = MotGroupingPlugin;
})(window);
