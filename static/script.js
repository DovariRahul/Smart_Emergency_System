/* ══════════════════════════════════════════════════════════════
   AI Road Accident Detection — Real-time Dashboard Controller
   ══════════════════════════════════════════════════════════════ */

// ── State ──
let previousAccident = false;
let alertSoundEnabled = true;
let alarmAudio = null;
let alarmPlaying = false;

// ── DOM Elements ──
const $ = (sel) => document.querySelector(sel);
const $$ = (sel) => document.querySelectorAll(sel);

// ── Alarm Sound (using alarm.wav file) ──
function initAlarmAudio() {
    if (!alarmAudio) {
        alarmAudio = new Audio('/alarm_sound');
        alarmAudio.loop = true;   // Loop continuously during accident
        alarmAudio.volume = 0.8;
        alarmAudio.preload = 'auto';
    }
}

function startAlarm() {
    if (!alertSoundEnabled || alarmPlaying) return;
    try {
        initAlarmAudio();
        alarmAudio.currentTime = 0;
        alarmAudio.play().then(() => {
            alarmPlaying = true;
            console.log('[Alarm] 🔊 Alarm started');
        }).catch(e => {
            console.warn('[Alarm] Playback blocked (user interaction needed):', e);
        });
    } catch (e) {
        console.warn('[Alarm] Failed to start:', e);
    }
}

function stopAlarm() {
    if (!alarmAudio || !alarmPlaying) return;
    try {
        alarmAudio.pause();
        alarmAudio.currentTime = 0;
        alarmPlaying = false;
        console.log('[Alarm] 🔇 Alarm stopped');
    } catch (e) {
        console.warn('[Alarm] Failed to stop:', e);
    }
}

// ── Gauge Update ──
function updateGauge(percent, isAccident) {
    const circle = $('.gauge-fill');
    const text = $('.gauge-percent');
    if (!circle || !text) return;

    const radius = 58;
    const circumference = 2 * Math.PI * radius;
    const offset = circumference - (percent / 100) * circumference;

    circle.style.strokeDasharray = `${circumference}`;
    circle.style.strokeDashoffset = `${offset}`;

    circle.classList.toggle('safe', !isAccident);
    circle.classList.toggle('danger', isAccident);

    text.textContent = `${percent}%`;
    text.classList.toggle('safe', !isAccident);
    text.classList.toggle('danger', isAccident);
}

// ── Stat Counter Animation ──
function animateValue(element, newValue) {
    if (!element) return;
    element.textContent = newValue;
}

// ── Probability Bars ──
function updateProbBars(allProbs) {
    const container = $('.probs-list');
    if (!container) return;

    let html = '';
    for (const [name, prob] of Object.entries(allProbs)) {
        const isAccident = name.toLowerCase().includes('accident');
        const barClass = isAccident ? 'accident' : 'normal';
        html += `
            <div class="prob-item">
                <div class="prob-header">
                    <span class="prob-name">${name}</span>
                    <span class="prob-value">${prob.toFixed(1)}%</span>
                </div>
                <div class="prob-bar-bg">
                    <div class="prob-bar-fill ${barClass}" style="width: ${prob}%"></div>
                </div>
            </div>
        `;
    }
    container.innerHTML = html;
}

// ── Alert Log ──
function updateAlertLog(alerts) {
    const container = $('.alert-list');
    if (!container) return;

    if (!alerts || alerts.length === 0) {
        container.innerHTML = `
            <div class="empty-alerts">
                <div class="icon">🛡️</div>
                <p>No accidents detected</p>
            </div>
        `;
        return;
    }

    let html = '';
    alerts.slice(0, 15).forEach((alert) => {
        html += `
            <div class="alert-item">
                <div class="alert-dot"></div>
                <span class="alert-time">${alert.timestamp}</span>
                <span class="alert-msg">Accident detected</span>
                <span class="alert-conf">${alert.confidence}%</span>
            </div>
        `;
    });
    container.innerHTML = html;
}

// ── Status Banner ──
function updateStatusBanner(data) {
    const banner = $('.status-banner');
    const icon = $('.status-icon');
    const label = $('.status-label');
    const sublabel = $('.status-sublabel');
    const confValue = $('.confidence-value');

    if (!banner) return;

    if (data.is_accident) {
        banner.className = 'status-banner danger';
        icon.textContent = '⚠️';
        label.textContent = 'ACCIDENT DETECTED';
        sublabel.textContent = `Class: ${data.label} — Immediate attention required`;
        confValue.textContent = `${data.confidence}%`;
    } else {
        banner.className = 'status-banner safe';
        icon.textContent = '✅';
        label.textContent = 'ALL CLEAR — NO ACCIDENT';
        sublabel.textContent = `Class: ${data.label} — Traffic is normal`;
        confValue.textContent = `${data.confidence}%`;
    }
}

// ── Emergency Overlay ──
function updateEmergencyOverlay(isAccident) {
    const overlay = $('.emergency-overlay');
    if (overlay) {
        overlay.classList.toggle('active', isAccident);
    }
}

// ── Main Poll Loop ──
async function pollStatus() {
    try {
        const response = await fetch('/status');
        if (!response.ok) throw new Error(`HTTP ${response.status}`);
        const data = await response.json();

        // Update banner
        updateStatusBanner(data);

        // Update gauge
        updateGauge(data.confidence, data.is_accident);

        // Update stats
        animateValue($('#stat-total'), data.total_frames.toLocaleString());
        animateValue($('#stat-accidents'), data.accident_frames.toLocaleString());
        animateValue($('#stat-fps'), `${data.fps}`);
        animateValue($('#stat-uptime'), data.uptime);

        // Update accident percentage
        const accPctEl = $('#stat-acc-pct');
        if (accPctEl) accPctEl.textContent = `${data.accident_pct}%`;

        const normPctEl = $('#stat-norm-pct');
        if (normPctEl) normPctEl.textContent = `${data.normal_pct}%`;

        // Update prob bars
        updateProbBars(data.all_probs);

        // Update alert log
        updateAlertLog(data.alerts);

        // Update alert count badge
        const alertCountEl = $('#alert-count');
        if (alertCountEl) {
            const count = data.alerts ? data.alerts.length : 0;
            alertCountEl.textContent = `${count} alert${count !== 1 ? 's' : ''}`;
        }

        // Emergency overlay
        updateEmergencyOverlay(data.is_accident);

        // Play/stop alarm sound based on accident state
        if (data.is_accident && !previousAccident) {
            // Accident just started — begin alarm
            startAlarm();
        } else if (!data.is_accident && previousAccident) {
            // Accident ended — stop alarm
            stopAlarm();
        }
        previousAccident = data.is_accident;

        // Update header stats
        const fpsHeader = $('#header-fps');
        if (fpsHeader) fpsHeader.textContent = `${data.fps} FPS`;

        const framesHeader = $('#header-frames');
        if (framesHeader) framesHeader.textContent = `${data.total_frames.toLocaleString()} frames`;

    } catch (err) {
        console.warn('Status poll failed:', err);
    }
}

// ── Sound Toggle ──
function toggleSound() {
    alertSoundEnabled = !alertSoundEnabled;
    const btn = $('#sound-toggle');
    if (btn) {
        btn.textContent = alertSoundEnabled ? '🔊' : '🔇';
        btn.title = alertSoundEnabled ? 'Sound On' : 'Sound Off';
    }
    // Stop alarm immediately when muting
    if (!alertSoundEnabled) {
        stopAlarm();
    }
}

// ── Initialize ──
document.addEventListener('DOMContentLoaded', () => {
    // Start polling
    pollStatus();
    setInterval(pollStatus, 500);

    // Sound toggle
    const soundBtn = $('#sound-toggle');
    if (soundBtn) {
        soundBtn.addEventListener('click', toggleSound);
    }

    console.log('[AccidentDetection] Dashboard initialized');
});
