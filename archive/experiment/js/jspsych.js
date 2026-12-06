/**
 * Standalone jsPsych v7 compatible core.
 * Provides a lightweight, dependency-free implementation of the jsPsych timeline runner
 * and core data collection utilities so the experiment runs 100% offline out-of-the-box.
 * Compatible with official jsPsych v7 plugin architecture.
 */

(function (global) {
  'use strict';

  class JsPsychData {
    constructor() {
      this.trials = [];
    }

    push(trialData) {
      this.trials.push(Object.assign({}, trialData, { recorded_at: new Date().toISOString() }));
    }

    values() {
      return this.trials;
    }

    get() {
      return this;
    }

    count() {
      return this.trials.length;
    }

    filter(predicate) {
      const res = new JsPsychData();
      res.trials = this.trials.filter(predicate);
      return res;
    }

    json(pretty = true) {
      return JSON.stringify(this.trials, null, pretty ? 2 : 0);
    }

    csv() {
      if (this.trials.length === 0) return '';
      const allKeys = Array.from(new Set(this.trials.flatMap(t => Object.keys(t))));
      const header = allKeys.map(k => JSON.stringify(k)).join(',');
      const rows = this.trials.map(t => {
        return allKeys.map(k => {
          const val = t[k];
          if (val === undefined || val === null) return '""';
          if (typeof val === 'object') return JSON.stringify(JSON.stringify(val));
          return JSON.stringify(String(val));
        }).join(',');
      });
      return [header, ...rows].join('\n');
    }

    localSave(format, filename) {
      const content = format === 'csv' ? this.csv() : this.json(true);
      const mime = format === 'csv' ? 'text/csv' : 'application/json';
      const blob = new Blob([content], { type: mime });
      const url = URL.createObjectURL(blob);
      const a = document.createElement('a');
      a.href = url;
      a.download = filename;
      document.body.appendChild(a);
      a.click();
      document.body.removeChild(a);
      URL.revokeObjectURL(url);
    }
  }

  class JsPsychInstance {
    constructor(options = {}) {
      this.options = Object.assign({
        display_element: undefined,
        on_finish: function () { },
        on_trial_finish: function () { },
        on_trial_start: function () { },
      }, options);

      this.data = new JsPsychData();
      this.timelineIndex = 0;
      this.flattenedTimeline = [];
      this.currentTrial = null;

      if (this.options.display_element) {
        if (typeof this.options.display_element === 'string') {
          this.displayElement = document.getElementById(this.options.display_element);
        } else {
          this.displayElement = this.options.display_element;
        }
      } else {
        let el = document.getElementById('jspsych-target');
        if (!el) {
          el = document.createElement('div');
          el.id = 'jspsych-target';
          el.className = 'jspsych-display-element';
          document.body.appendChild(el);
        }
        this.displayElement = el;
      }
    }

    getDisplayElement() {
      return this.displayElement;
    }

    finishTrial(trialData = {}) {
      if (this.currentTrial) {
        const pluginName = (this.currentTrial.type && this.currentTrial.type.info && this.currentTrial.type.info.name) || 'trial';
        const fullData = Object.assign({ trial_type: pluginName }, this.currentTrial.data || {}, trialData);
        this.data.push(fullData);
        if (typeof this.options.on_trial_finish === 'function') {
          this.options.on_trial_finish(fullData);
        }
      }
      this.currentTrial = null;
      this.timelineIndex++;
      this.step();
    }

    step() {
      if (this.timelineIndex >= this.flattenedTimeline.length) {
        this.finish();
        return;
      }

      const rawTrial = this.flattenedTimeline[this.timelineIndex];

      // Dynamically evaluate functional parameters (official jsPsych behavior)
      const trial = {};
      for (const key of Object.keys(rawTrial)) {
        if (typeof rawTrial[key] === 'function' && !key.startsWith('on_') && key !== 'type') {
          try {
            trial[key] = rawTrial[key]();
          } catch (err) {
            console.error(`Error evaluating dynamic parameter '${key}':`, err);
            trial[key] = rawTrial[key];
          }
        } else {
          trial[key] = rawTrial[key];
        }
      }

      this.currentTrial = trial;

      if (typeof this.options.on_trial_start === 'function') {
        this.options.on_trial_start(trial);
      }

      this.displayElement.innerHTML = '';

      const PluginClass = trial.type;
      if (!PluginClass) {
        console.error('Trial missing "type" parameter:', trial);
        this.finishTrial({});
        return;
      }

      try {
        if (typeof PluginClass === 'function' && PluginClass.prototype && PluginClass.prototype.trial) {
          const pluginInstance = new PluginClass(this);
          pluginInstance.trial(this.displayElement, trial);
        } else if (typeof PluginClass.trial === 'function') {
          PluginClass.trial(this.displayElement, trial, this);
        } else if (typeof PluginClass === 'function') {
          PluginClass(this.displayElement, trial, this);
        } else {
          console.error('Unknown plugin format for trial:', trial);
          this.finishTrial({});
        }
      } catch (err) {
        console.error('Error executing trial:', err);
        this.displayElement.innerHTML = `<div class="jspsych-error"><h3>Error running trial</h3><pre>${err.stack || err.message}</pre><button id="btn-skip">Skip Trial</button></div>`;
        const skipBtn = document.getElementById('btn-skip');
        if (skipBtn) skipBtn.onclick = () => this.finishTrial({ error: err.message });
      }
    }

    flatten(timeline) {
      const flat = [];
      const traverse = (node) => {
        if (Array.isArray(node)) {
          for (const item of node) traverse(item);
        } else if (node && typeof node === 'object') {
          if (node.timeline && Array.isArray(node.timeline)) {
            const reps = node.repetitions || 1;
            const vars = node.timeline_variables || [{}];
            for (let r = 0; r < reps; r++) {
              for (const v of vars) {
                for (const sub of node.timeline) {
                  const resolved = Object.assign({}, node, sub);
                  delete resolved.timeline;
                  delete resolved.timeline_variables;
                  delete resolved.repetitions;
                  traverse(resolved);
                }
              }
            }
          } else {
            flat.push(node);
          }
        }
      };
      traverse(timeline);
      return flat;
    }

    run(timeline) {
      this.flattenedTimeline = this.flatten(timeline);
      this.timelineIndex = 0;
      this.step();
    }

    finish() {
      this.displayElement.innerHTML = '';
      if (typeof this.options.on_finish === 'function') {
        this.options.on_finish(this.data);
      }
    }
  }

  // Built-in standard plugins
  class HtmlButtonResponsePlugin {
    constructor(jsPsych) {
      this.jsPsych = jsPsych;
    }
    trial(display_element, trial) {
      const stimulus = typeof trial.stimulus === 'function' ? trial.stimulus() : (trial.stimulus || '');
      const choices = typeof trial.choices === 'function' ? trial.choices() : (trial.choices || ['Continue']);
      const html = `
        <div class="jspsych-content-wrapper">
          <div class="jspsych-stimulus">${stimulus}</div>
          <div class="jspsych-btn-group">
            ${choices.map((choice, i) => `
              <button class="jspsych-btn" id="jspsych-btn-${i}" data-choice="${i}">${choice}</button>
            `).join('')}
          </div>
        </div>
      `;
      display_element.innerHTML = html;
      const startTime = performance.now();
      const buttons = display_element.querySelectorAll('.jspsych-btn');
      buttons.forEach(btn => {
        btn.addEventListener('click', (e) => {
          const choice = parseInt(e.currentTarget.getAttribute('data-choice'));
          const rt = Math.round(performance.now() - startTime);
          display_element.innerHTML = '';
          this.jsPsych.finishTrial({
            rt: rt,
            response: choice,
            response_label: choices[choice] || 'Continue'
          });
        });
      });
    }
  }

  class InstructionsPlugin {
    constructor(jsPsych) {
      this.jsPsych = jsPsych;
    }
    trial(display_element, trial) {
      const pages = trial.pages || [];
      let currentPage = 0;
      const startTime = performance.now();

      const showPage = (idx) => {
        const isFirst = idx === 0;
        const isLast = idx === pages.length - 1;
        display_element.innerHTML = `
          <div class="jspsych-content-wrapper jspsych-instructions-wrapper">
            <div class="jspsych-instructions-page">${pages[idx]}</div>
            <div class="jspsych-instructions-nav">
              ${!isFirst && (trial.show_clickable_nav !== false) ? `<button class="jspsych-btn secondary" id="instr-prev">Previous</button>` : ''}
              <button class="jspsych-btn primary" id="instr-next">${isLast ? (trial.button_label_finish || 'Begin') : (trial.button_label_next || 'Next')}</button>
            </div>
            <div class="jspsych-instructions-progress">Page ${idx + 1} of ${pages.length}</div>
          </div>
        `;

        const prevBtn = display_element.querySelector('#instr-prev');
        if (prevBtn) {
          prevBtn.onclick = () => {
            if (currentPage > 0) {
              currentPage--;
              showPage(currentPage);
            }
          };
        }
        const nextBtn = display_element.querySelector('#instr-next');
        if (nextBtn) {
          nextBtn.onclick = () => {
            if (currentPage < pages.length - 1) {
              currentPage++;
              showPage(currentPage);
            } else {
              display_element.innerHTML = '';
              this.jsPsych.finishTrial({
                rt: Math.round(performance.now() - startTime),
                pages_viewed: pages.length
              });
            }
          };
        }
      };

      showPage(currentPage);
    }
  }

  // Dedicated Debrief & Export Plugin
  class DebriefPlugin {
    constructor(jsPsych) {
      this.jsPsych = jsPsych;
    }

    trial(display_element, trial) {
      const allTrials = this.jsPsych.data.get().values();
      const testTrials = allTrials.filter(t => (t.trial_type === 'mot-grouping' || t.n_objects !== undefined) && !t.is_practice && t.trial_phase !== 'practice');

      const meanARI = testTrials.length > 0
        ? (testTrials.reduce((sum, t) => sum + (t.ari || 0), 0) / testTrials.length)
        : 0;

      const meanRT = testTrials.length > 0
        ? (testTrials.reduce((sum, t) => sum + (t.rt_grouping_ms || 0), 0) / testTrials.length / 1000)
        : 0;

      const rows = testTrials.map((t, idx) => {
        const ariPct = Math.max(0, Math.round((t.ari || 0) * 100));
        let badgeColor = '#10b981';
        if (ariPct < 50) badgeColor = '#ef4444';
        else if (ariPct < 80) badgeColor = '#f59e0b';

        const condLabel = t.scenario_title || (t.condition || `Trial ${idx + 1}`).replace(/_/g, ' ');
        return `
          <tr>
            <td><strong>${condLabel}</strong></td>
            <td>${t.n_objects || 0}</td>
            <td>${t.true_n_groups || 0}</td>
            <td>${t.human_n_groups || 0}</td>
            <td><span class="ari-pill" style="background: ${badgeColor}22; color: ${badgeColor}; border: 1px solid ${badgeColor}66;">${ariPct}%</span></td>
            <td>${((t.rt_grouping_ms || 0) / 1000).toFixed(1)}s</td>
          </tr>
        `;
      }).join('');

      display_element.innerHTML = `
        <div class="debrief-container">
          <div class="debrief-card">
            <div class="debrief-header">
              <h2>Experiment Complete! 🎉</h2>
              <p>Thank you for participating. Your perceptual grouping data has been recorded.</p>
            </div>

            <div class="debrief-summary-metrics">
              <div class="metric-box">
                <span class="metric-num">${(meanARI * 100).toFixed(1)}%</span>
                <span class="metric-lbl">Mean Agreement (ARI)</span>
              </div>
              <div class="metric-box">
                <span class="metric-num">${testTrials.length}</span>
                <span class="metric-lbl">Trials Completed</span>
              </div>
              <div class="metric-box">
                <span class="metric-num">${meanRT.toFixed(1)}s</span>
                <span class="metric-lbl">Avg Response Time</span>
              </div>
            </div>

            <div class="table-responsive">
              <table class="debrief-table">
                <thead>
                  <tr>
                    <th>Condition</th>
                    <th>Dots</th>
                    <th>True Groups</th>
                    <th>Your Groups</th>
                    <th>Agreement (ARI)</th>
                    <th>Time</th>
                  </tr>
                </thead>
                <tbody>
                  ${rows || '<tr><td colspan="7">No test trials recorded.</td></tr>'}
                </tbody>
              </table>
            </div>

            <div class="export-section">
              <div class="export-title">Export Experimental Data for Analysis (Julia / Python):</div>
              <div class="export-buttons">
                <button class="mot-btn primary" id="btn-dl-json">⬇ Download Data (JSON)</button>
                <button class="mot-btn secondary" id="btn-dl-csv">⬇ Download Data (CSV)</button>
              </div>
              <div id="dl-toast" class="dl-toast" style="display: none;"></div>
            </div>

            ${trial.prolific_code ? `
              <div class="prolific-box">
                <span>Prolific Completion Code:</span>
                <code>${trial.prolific_code}</code>
              </div>
            ` : ''}

            <div class="debrief-footer">
              <button class="jspsych-btn primary" id="btn-finish-exp">Finish Session</button>
            </div>
          </div>
        </div>
      `;

      const btnJson = display_element.querySelector('#btn-dl-json');
      const btnCsv = display_element.querySelector('#btn-dl-csv');
      const toast = display_element.querySelector('#dl-toast');
      const finishBtn = display_element.querySelector('#btn-finish-exp');

      const showDlToast = (name) => {
        if (toast) {
          toast.textContent = `✓ Saved ${name}`;
          toast.style.display = 'inline-block';
          setTimeout(() => { toast.style.display = 'none'; }, 2500);
        }
      };

      if (btnJson) {
        btnJson.onclick = () => {
          this.jsPsych.data.localSave('json', 'mot_grouping_data.json');
          showDlToast('mot_grouping_data.json');
        };
      }
      if (btnCsv) {
        btnCsv.onclick = () => {
          this.jsPsych.data.localSave('csv', 'mot_grouping_data.csv');
          showDlToast('mot_grouping_data.csv');
        };
      }
      if (finishBtn) {
        finishBtn.onclick = () => {
          display_element.innerHTML = `
            <div class="jspsych-content-wrapper" style="text-align: center; padding: 48px;">
              <h2>Session Complete</h2>
              <p style="color: #10b981; font-size: 17px; margin-top: 12px;">Data has been recorded. You may now safely close this window.</p>
            </div>
          `;
          this.jsPsych.finishTrial({ finished_at: new Date().toISOString() });
        };
      }
    }
  }

  function initJsPsych(options) {
    return new JsPsychInstance(options);
  }

  // Export to window
  global.initJsPsych = initJsPsych;
  global.jsPsychHtmlButtonResponse = HtmlButtonResponsePlugin;
  global.jsPsychInstructions = InstructionsPlugin;
  global.jsPsychDebrief = DebriefPlugin;
})(window);
