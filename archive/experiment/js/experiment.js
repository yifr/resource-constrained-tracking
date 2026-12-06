/**
 * Experiment timeline configuration for Multiple Object Tracking Perceptual Grouping
 * Course final project: MIT 15.C57 (Optimization Methods)
 *
 * Implements a clean, Prolific-ready psychophysics behavioral experiment:
 *   1. Welcome & Study Consent
 *   2. Comprehensive Instructions:
 *      - Ellipse drag multi-selection
 *      - Spacebar shortcut for intuitive new group creation
 *      - Single-pass online observation matching Kalman filter input
 *   3. Interactive Practice Trial with immediate ARI feedback
 *   4. Main Experimental Battery:
 *      - Pedestrian Crosswalk Crossing (Pure Common Fate - crossing paths)
 *      - Coordinated Drone Swarms (3 curved boid banking flocks)
 *      - Convoy Branching (Group splitting / capacity decision)
 *      - Dense Urban Crowd (Super-capacity test G=5 > K=3..4)
 *      - Milestone Baseline Benchmark (Seed 1, 4 groups, 13 dots)
 *   5. Comprehensive Debriefing with real-time performance table & data export
 */

document.addEventListener('DOMContentLoaded', () => {
  // Initialize jsPsych runner
  const jsPsych = initJsPsych({
    on_finish: function (data) {
      console.log('Experiment complete. Data count:', data.count());
    }
  });

  const timeline = [];

  // 1. Welcome & Consent Screen
  const welcomeTrial = {
    type: jsPsychHtmlButtonResponse,
    stimulus: `
      <h2>Visual Motion & Perceptual Grouping Study</h2>
      <p>
        Welcome! In this experiment, you will watch short animations of moving dots on a screen.
        When objects move together (like pedestrians at a crosswalk, bird flocks, or drones in formation),
        our visual system naturally groups them into shared representations (Gestalt Common Fate).
      </p>
      <p>
        Your task is to watch each display and identify <strong>which dots belong together in the same group</strong>.
      </p>
      <p style="font-size: 13px; color: #9da3ba; margin-top: 18px;">
        This study takes approximately 5–8 minutes. Your responses are anonymous and contribute to computational perception research for MIT 15.C57.
      </p>
    `,
    choices: ['Start Instructions']
  };
  timeline.push(welcomeTrial);

  // 2. Instructions Screen
  const instructionsTrial = {
    type: jsPsychInstructions,
    pages: [
      `
        <h2>How the Task Works</h2>
        <p>1. On each trial, you will see a field of white moving dots for about 4–5 seconds.</p>
        <p>2. <strong>Watch carefully:</strong> each animation plays only once, just like tracking objects in real life!</p>
        <p>3. At the end of the motion, the dots freeze in place so you can group them.</p>
        <p style="color: #60a5fa; font-weight: 500;">
          💡 <em>Important:</em> In busy scenes, dots may cross paths or interweave in space. Always rely on which dots moved in the same direction, rather than where they happen to stop!
        </p>
      `,
      `
        <h2>Fast & Intuitive Grouping Controls</h2>
        <p>When the dots freeze, you can group them quickly using your mouse and keyboard:</p>
        <ul style="text-align: left; margin: 16px auto; max-width: 560px; line-height: 1.8; color: #cbd5e1;">
          <li>✨ <strong>Ellipse Drag:</strong> Click and drag diagonally across any cluster to draw an ellipse and group multiple dots at once!</li>
          <li>⌨️ <strong>New Group:</strong> Press <kbd>Space</kbd> on your keyboard (or click <kbd>+ New Group</kbd>) to advance to the next group color.</li>
          <li>🖱️ <strong>Single Dot Adjustments:</strong> Click individual dots to add or remove them from the active group.</li>
          <li>Once all dots are assigned, click <strong>Confirm & Submit</strong>.</li>
        </ul>
      `,
      `
        <h2>Ready for a Quick Practice?</h2>
        <p>We'll start with a simple practice trial so you can try dragging an ellipse around dots and pressing <kbd>Space</kbd>.</p>
        <p>Click <strong>Begin Practice</strong> when you're ready.</p>
      `
    ],
    show_clickable_nav: true,
    button_label_next: 'Next',
    button_label_finish: 'Begin Practice'
  };
  timeline.push(instructionsTrial);

  // 3. Practice Trial (2 groups, 6 dots, immediate feedback)
  const practiceTrial = {
    type: jsPsychMotGrouping,
    stimulus: 'practice',
    arena_width: 560,
    arena_height: 560,
    playback_speed: 1.5,
    dot_radius: 6.5,
    is_practice: true,
    prompt: 'Practice: Drag an ellipse around dots to group them. Press Space for a new group.',
    data: {
      trial_phase: 'practice',
      condition: 'practice_2groups',
      scenario_title: 'Practice: Two Moving Clusters'
    }
  };
  timeline.push(practiceTrial);

  // 4. Pre-Experiment Transition Screen
  const preTestScreen = {
    type: jsPsychHtmlButtonResponse,
    stimulus: `
      <h2>Great Job! You're ready for the main experiment.</h2>
      <p>In the main experiment, you will see 5 different scenes depicting realistic coordinated motion.</p>
      <p>Some scenes will feature crossing pedestrian flows, curved drone swarms, branching convoys, or dense crowds.</p>
      <p>Remember: Drag an ellipse to group dots quickly, and press <kbd>Space</kbd> to add a new group!</p>
    `,
    choices: ['Start Main Experiment']
  };
  timeline.push(preTestScreen);

  // 5. Main Experimental Battery (5 Structurally Diverse & Relevant Scenarios)
  const mainTrials = [
    {
      stimulus_key: 'pedestrian',
      condition: 'pedestrian_crosswalk_crossing',
      scenario_title: 'Pedestrian Crosswalk Crossing',
      description: 'Two flows of pedestrians crossing perpendicularly at an intersection, continuing through to East and South.',
      playback_speed: 1.5
    },
    {
      stimulus_key: 'flock',
      condition: 'coordinated_drone_flocks',
      scenario_title: 'Coordinated Drone Swarms',
      description: '3 swarms executing smooth curved banking trajectories across distinct sectors.',
      playback_speed: 1.5
    },
    {
      stimulus_key: 'split',
      condition: 'convoy_branching',
      scenario_title: 'Convoy Branching / Group Splitting',
      description: 'Convoy moving East that branches into Northeast and Southeast trajectories.',
      playback_speed: 1.5
    },
    {
      stimulus_key: 'crowd',
      condition: 'urban_plaza_flow',
      scenario_title: 'Urban Plaza Multi-Target Flow',
      description: '4 distinct pedestrian groups crossing an urban plaza into 4 distinct quadrants.',
      playback_speed: 1.5
    },
    {
      stimulus_key: 'benchmark',
      condition: 'milestone_report_benchmark_seed1',
      scenario_title: 'Milestone Baseline Benchmark (Seed 1)',
      description: 'Exact 4-group, 13-object milestone benchmark for direct comparison with project optimization results.',
      playback_speed: 1.8
    }
  ];

  mainTrials.forEach((cfg, idx) => {
    timeline.push({
      type: jsPsychMotGrouping,
      stimulus: cfg.stimulus_key,
      arena_width: 580,
      arena_height: 580,
      dot_radius: 6.5,
      playback_speed: cfg.playback_speed,
      is_practice: false,
      prompt: `Trial ${idx + 1} of ${mainTrials.length}: ${cfg.scenario_title}`,
      data: {
        trial_phase: 'test',
        trial_index: idx + 1,
        condition: cfg.condition,
        scenario_title: cfg.scenario_title,
        stimulus_key: cfg.stimulus_key
      }
    });
  });

  // 6. Post-Experiment Debrief & Data Download Screen
  const debriefTrial = {
    type: jsPsychDebrief,
    prolific_code: 'C57_MOT_PILOT'
  };
  timeline.push(debriefTrial);

  // Run experiment
  jsPsych.run(timeline);
});
